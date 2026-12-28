"""Standalone ONNX HSPE (offline flagship) pitch predictor for ShiroRVC.

Native 100 Hz (``hop = 160`` @ ``16 kHz`` = ``10 ms``) fundamental frequency
(F0) and calibrated voicing-confidence estimation across 6 octaves
(``32.7–2134 Hz``), using the non-causal offline model (``hspe_offline.onnx``).
"""

from __future__ import annotations

import os
import tempfile
import urllib.request
from typing import Tuple

import numpy as np

SAMPLE_RATE = 16000
HOP = 160
FRAME_PERIOD = HOP / SAMPLE_RATE  # 0.010 s = 100 Hz
FMIN = 32.70319566257483
FMAX = 2134.0
SILENCE_PEAK = 1e-3

# Offline receptive field: FiLM + confidence convolutions + 6 centered STFT frames.
OFFLINE_LEFT_FRAMES = 54 + 6
OFFLINE_RIGHT_FRAMES = 54 + 6
OFFLINE_WINDOW_FRAMES = 3000

HSPE_MODEL_NAME = "hspe_offline.onnx"
HSPE_URL = "https://huggingface.co/IAHispano/HSPE/resolve/main/hspe_offline.onnx"


def ensure_hspe_model(model_path: str) -> str:
    """Ensure the offline HSPE ONNX weights exist at ``model_path``, downloading if absent."""
    if os.path.isfile(model_path):
        return model_path
    parent = os.path.dirname(os.path.abspath(model_path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix="hspe_offline_", suffix=".onnx", dir=parent)
    os.close(fd)
    try:
        urllib.request.urlretrieve(HSPE_URL, tmp_path)
        try:
            os.replace(tmp_path, model_path)
        except OSError:
            if not os.path.isfile(model_path):
                raise
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    return model_path


class HSPEPredictor:
    """Self-contained ONNX offline HSPE pitch predictor returning aligned 100 Hz ``(f0, conf)``."""

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        threads: int = 2,
    ):
        # On Windows, importing onnxruntime before torch can break torch's c10.dll
        # initialization (WinError 1114); ensure torch is loaded first when present.
        try:
            import torch  # noqa: F401
        except ImportError:
            pass
        import onnxruntime as ort

        resolved = ensure_hspe_model(model_path)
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
        meta = self.session.get_modelmeta().custom_metadata_map or {}
        self.hop = int(meta.get("hop_size", HOP))
        self.sample_rate = int(meta.get("sample_rate", SAMPLE_RATE))
        self.model_fmin = float(meta.get("fmin", FMIN))
        self.model_fmax = float(meta.get("fmax", FMAX))

    def _run_chunk(self, audio: np.ndarray, fmin: float, fmax: float) -> Tuple[np.ndarray, np.ndarray]:
        # Offline phase differences need at least two frames even for sub-hop inputs.
        frames = max(1, len(audio) // self.hop)
        if len(audio) < 2 * self.hop:
            audio = np.pad(audio, (0, 2 * self.hop - len(audio)))
        pitch, conf = self.session.run(
            ["pitch", "confidence"],
            {
                "audio": audio[None, :].astype(np.float32, copy=False),
                "fmin": np.asarray(fmin, dtype=np.float32),
                "fmax": np.asarray(fmax, dtype=np.float32),
            },
        )
        pitch = np.asarray(pitch[0, :frames], dtype=np.float64)
        conf = np.asarray(conf[0, :frames], dtype=np.float64)
        n = len(conf)
        if n > 0 and len(audio) >= n * self.hop:
            hops = audio[: n * self.hop].reshape(n, self.hop)
            conf[np.abs(hops).max(axis=1) < SILENCE_PEAK] = 0.0
        return pitch, conf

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
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if n_frames is None:
            n_frames = len(wav) // self.hop + 1
        if wav.size == 0 or n_frames <= 0:
            z = np.zeros(max(0, n_frames), dtype=np.float32)
            return z, z.copy()

        lo = max(self.model_fmin, float(f0_min))
        hi = min(self.model_fmax, float(f0_max))
        if hi <= lo:
            lo, hi = self.model_fmin, self.model_fmax

        n = max(1, len(wav) // self.hop)
        if n <= OFFLINE_WINDOW_FRAMES:
            pitch, conf = self._run_chunk(wav, lo, hi)
        else:
            p_parts = []
            c_parts = []
            for start in range(0, n, OFFLINE_WINDOW_FRAMES):
                end = min(start + OFFLINE_WINDOW_FRAMES, n)
                left = max(0, start - OFFLINE_LEFT_FRAMES)
                right = min(len(wav), (end + OFFLINE_RIGHT_FRAMES) * self.hop) if end < n else len(wav)
                pw, cw = self._run_chunk(wav[left * self.hop : right], lo, hi)
                p_parts.append(pw[start - left : end - left])
                c_parts.append(cw[start - left : end - left])
            pitch = np.concatenate(p_parts)
            conf = np.concatenate(c_parts)

        conf_out = np.clip(conf, 0.0, 1.0).astype(np.float32)
        voiced = (conf_out >= threshold) & (pitch >= lo) & (pitch <= hi)
        f0_out = np.where(voiced, pitch, 0.0).astype(np.float32)

        if len(f0_out) < n_frames:
            pad = n_frames - len(f0_out)
            f0_out = np.pad(f0_out, (0, pad))
            conf_out = np.pad(conf_out, (0, pad))
        elif len(f0_out) > n_frames:
            f0_out = f0_out[:n_frames]
            conf_out = conf_out[:n_frames]
        return f0_out, conf_out
