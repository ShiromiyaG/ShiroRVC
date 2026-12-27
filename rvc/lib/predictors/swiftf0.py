"""Lightweight ONNX SwiftF0 pitch predictor and RMVPE + SwiftF0 hybrid fusion."""

from __future__ import annotations

import os
import shutil
import tempfile
import urllib.request
from typing import Tuple

import numpy as np

SAMPLE_RATE = 16000
HOP = 256
FRAME_PERIOD = HOP / SAMPLE_RATE  # 16 ms
FMIN = 46.875
FMAX = 2093.75
LOOKAHEAD_FRAMES = 10
LEFT_FRAMES = 11
WINDOW_FRAMES = 1875
SILENCE_PEAK = 1e-3
SWIFTF0_URL = "https://huggingface.co/IAHispano/Applio/resolve/main/Resources/predictors/swift.onnx"


def ensure_swiftf0_model(model_path: str) -> str:
    """Ensure the SwiftF0 ONNX weights exist at ``model_path``, downloading them if absent."""
    if os.path.isfile(model_path):
        return model_path
    parent = os.path.dirname(os.path.abspath(model_path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix="swiftf0_", suffix=".onnx", dir=parent)
    os.close(fd)
    try:
        urllib.request.urlretrieve(SWIFTF0_URL, tmp_path)
        try:
            os.replace(tmp_path, model_path)
        except OSError:
            if not os.path.isfile(model_path):
                raise
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    return model_path


class SwiftF0Predictor:
    """Fast ~14k-param ONNX pitch predictor returning aligned 100 Hz ``(f0, vuv_conf)``."""

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        threads: int = 2,
    ):
        import onnxruntime as ort

        resolved = ensure_swiftf0_model(model_path)
        self.model_path = resolved
        self.device = str(device).lower()

        opts = ort.SessionOptions()
        if threads > 0:
            opts.intra_op_num_threads = int(threads)
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")

        providers = ["CPUExecutionProvider"]
        if "cuda" in self.device and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")

        self.session = ort.InferenceSession(resolved, opts, providers=providers)

    def _run_window(self, audio: np.ndarray, fmin: float, fmax: float) -> Tuple[np.ndarray, np.ndarray]:
        pitch, conf = self.session.run(
            ["pitch", "confidence"],
            {
                "audio": audio[None, :].astype(np.float32, copy=False),
                "fmin": np.asarray(fmin, dtype=np.float32),
                "fmax": np.asarray(fmax, dtype=np.float32),
            },
        )
        pitch = np.asarray(pitch[0], dtype=np.float64)
        conf = np.asarray(conf[0], dtype=np.float64)
        n = len(conf)
        if n > 0 and len(audio) >= n * HOP:
            hops = audio[: n * HOP].reshape(n, HOP)
            conf[np.abs(hops).max(axis=1) < SILENCE_PEAK] = 0.0
        return pitch, conf

    @staticmethod
    def _repair_subharmonics(pitch: np.ndarray, conf: np.ndarray) -> np.ndarray:
        """Repair isolated octave/subharmonic dips bounded by confident upper-register anchors."""
        corrected = pitch.copy()
        n = len(pitch)
        i = 1
        while i < n - 1:
            if not np.isfinite(pitch[i - 1 : i + 1]).all() or np.any(pitch[i - 1 : i + 1] <= 0):
                i += 1
                continue
            if conf[i - 1] < 0.5 or not (0.3 <= conf[i] < 0.95):
                i += 1
                continue
            ratio = pitch[i - 1] / pitch[i]
            factor = min((2.0, 3.0), key=lambda v: abs(np.log2(max(ratio / v, 1e-6))))
            if abs(1200.0 * np.log2(max(ratio / factor, 1e-6))) > 100.0:
                i += 1
                continue
            j = i
            while j < n and (j - i) * FRAME_PERIOD < 1.0:
                if not np.isfinite(pitch[j]) or pitch[j] <= 0 or not (0.3 <= conf[j] < 0.95):
                    break
                prev = pitch[i - 1] if j == i else pitch[j - 1] * factor
                if abs(1200.0 * np.log2(max((pitch[j] * factor) / prev, 1e-6))) > 100.0:
                    break
                j += 1
            if j > i and j < n and np.isfinite(pitch[j]) and pitch[j] > 0 and conf[j] >= 0.5:
                ret_err = abs(1200.0 * np.log2(max(pitch[j] / (pitch[j - 1] * factor), 1e-6)))
                anc_err = abs(1200.0 * np.log2(max(pitch[j] / pitch[i - 1], 1e-6)))
                if ret_err <= 100.0 and anc_err <= 150.0:
                    corrected[i:j] *= factor
                    i = j + 1
                    continue
            i += 1
        return corrected

    def infer_100hz(
        self,
        wav_16k: np.ndarray,
        n_frames: int | None = None,
        f0_min: float = 50.0,
        f0_max: float = 2000.0,
        threshold: float = 0.5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return aligned 100 Hz ``(f0_100hz, vuv_conf)`` for a 16 kHz mono float32 waveform."""
        wav = np.ascontiguousarray(wav_16k, dtype=np.float32)
        if n_frames is None:
            n_frames = len(wav) // 160 + 1
        if wav.size == 0 or n_frames <= 0:
            return np.zeros(max(0, n_frames), dtype=np.float32), np.zeros(max(0, n_frames), dtype=np.float32)

        fmin = max(FMIN, float(f0_min))
        fmax = min(FMAX, float(f0_max))
        if fmax <= fmin:
            fmin, fmax = FMIN, FMAX

        n = max(1, len(wav) // HOP)
        p_parts = []
        c_parts = []
        for start in range(0, n, WINDOW_FRAMES):
            end = min(start + WINDOW_FRAMES, n)
            left = max(0, start - LEFT_FRAMES)
            window = wav[left * HOP : (end + LOOKAHEAD_FRAMES) * HOP] if end < n else wav[left * HOP :]
            pw, cw = self._run_window(window, fmin, fmax)
            p_parts.append(pw[start - left : end - left])
            c_parts.append(cw[start - left : end - left])

        pitch = np.concatenate(p_parts) if p_parts else np.zeros(1, dtype=np.float64)
        conf = np.concatenate(c_parts) if c_parts else np.zeros(1, dtype=np.float64)
        pitch = self._repair_subharmonics(pitch, conf)

        src_t = np.arange(len(pitch), dtype=np.float64) * FRAME_PERIOD
        dst_t = np.arange(n_frames, dtype=np.float64) * 0.01
        vuv_100 = np.interp(dst_t, src_t, np.clip(conf, 0.0, 1.0)).astype(np.float32)

        voiced_src = (conf >= threshold) & (pitch >= fmin) & (pitch <= fmax)
        f0_100 = np.zeros(n_frames, dtype=np.float32)
        if np.any(voiced_src):
            idx_nearest = np.clip(np.round(dst_t / FRAME_PERIOD).astype(int), 0, len(pitch) - 1)
            v_dst = voiced_src[idx_nearest] & (vuv_100 >= threshold)
            if np.any(v_dst):
                log_p = np.log2(np.maximum(pitch[voiced_src], 1.0))
                log_interp = np.interp(dst_t[v_dst], src_t[voiced_src], log_p)
                f0_100[v_dst] = np.power(2.0, log_interp).astype(np.float32)
        return f0_100, vuv_100


def fuse_hybrid_pitch(
    f0_rmvpe: np.ndarray,
    vuv_rmvpe: np.ndarray,
    f0_swift: np.ndarray,
    vuv_swift: np.ndarray,
    agree_cents: float = 100.0,
    voicing_thresh: float = 0.42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Soft-consensus RMVPE + SwiftF0 pitch fusion calibrated for clean onsets and high registers."""
    r_f0 = np.asarray(f0_rmvpe, dtype=np.float64)
    r_v = np.clip(np.asarray(vuv_rmvpe, dtype=np.float32), 0.0, 1.0)
    s_f0 = np.asarray(f0_swift, dtype=np.float64)
    s_v = np.clip(np.asarray(vuv_swift, dtype=np.float32), 0.0, 1.0)

    both_pos = (r_f0 > 1.0) & (s_f0 > 1.0)
    cents = np.full_like(r_f0, 1e9)
    cents[both_pos] = np.abs(1200.0 * np.log2(r_f0[both_pos] / s_f0[both_pos]))
    agree = both_pos & (cents <= agree_cents)

    high_swift = (s_f0 >= 950.0) & (~agree) & (s_v >= voicing_thresh)

    w_r = np.maximum(r_v.astype(np.float64), 1e-4)
    w_s = np.maximum(s_v.astype(np.float64), 1e-4)
    fused_agree_f0 = np.power(
        2.0,
        (w_r * np.log2(np.maximum(r_f0, 1.0)) + w_s * np.log2(np.maximum(s_f0, 1.0))) / (w_r + w_s),
    )

    voiced_agree = agree & (np.maximum(r_v, s_v) >= 0.08)
    voiced_r_only = (~agree) & (~high_swift) & (r_f0 > 1.0) & (r_v >= 0.12)
    voiced_s_only = (~agree) & (~high_swift) & (~voiced_r_only) & (s_f0 > 1.0) & (s_v >= 0.70)

    cand_f0 = np.where(
        voiced_agree,
        fused_agree_f0,
        np.where(high_swift | voiced_s_only, s_f0, np.where(voiced_r_only, r_f0, 0.0)),
    )
    out_vuv = np.where(
        voiced_agree,
        0.5 * (r_v + s_v),
        np.where(
            high_swift | voiced_s_only,
            s_v,
            np.where(voiced_r_only, r_v, 0.55 * np.minimum(r_v, s_v)),
        ),
    )
    out_vuv = np.clip(out_vuv, 0.0, 1.0)
    out_f0 = np.where(cand_f0 > 1.0, cand_f0, 0.0)
    return out_f0.astype(np.float32), out_vuv.astype(np.float32)
