"""Speech encoders and F0 predictors for so-vits-svc 4.1 powered by ShiroRVC.

Reuses ShiroRVC's HuggingFace ContentVec / Spin v2 embedders (no ``fairseq``
required) and ShiroRVC's F0 predictors (RMVPE, FCPE, CREPE, SwiftF0, Hybrid),
matching upstream so-vits-svc 4.1 tensor shapes and conventions.
"""

from __future__ import annotations

import librosa
import numpy as np
import torch
import torch.nn.functional as F

from rvc.lib.utils import extract_features, load_embedder_model


class ShiroSpeechEncoder:
    """ContentVec layer-12 encoder (``vec768l12`` at 50 Hz, ``vec768l12_tta2x`` at 100 Hz)."""

    def __init__(self, name: str = "vec768l12_tta2x", device=None):
        self.name = name
        self.dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        if name == "vec768l12_tta2x":
            embedder_key, self._version, self.hidden_dim, tta2x = "contentvec_tta2x", "v2", 768, True
        elif name == "vec768l12":
            embedder_key, self._version, self.hidden_dim, tta2x = "contentvec", "v2", 768, False
        elif name == "vec256l9":
            # Read-only legacy compatibility for external 256-dim checkpoints
            embedder_key, self._version, self.hidden_dim, tta2x = "contentvec", "v1", 256, False
        else:
            raise ValueError(
                f"Unsupported speech encoder {name!r}. Supported: vec768l12_tta2x, vec768l12."
            )
        model, self.do_normalize = load_embedder_model(embedder_key)
        model.tta2x = tta2x
        self.model = model.to(self.dev).float().eval()

    @torch.no_grad()
    def encoder(self, wav: torch.Tensor) -> torch.Tensor:
        """``wav`` [T] or [1, T] at 16 kHz -> ``[1, C, frames]``."""
        feats = wav
        if not isinstance(feats, torch.Tensor):
            feats = torch.from_numpy(np.asarray(feats, dtype=np.float32))
        if feats.dim() == 2:
            feats = feats.mean(-1) if feats.shape[-1] <= 2 else feats.squeeze(0)
        feats = feats.float().to(self.dev).view(1, -1)
        out = extract_features(self.model, feats, self._version, do_normalize=self.do_normalize)
        return out.transpose(1, 2)


def get_speech_encoder(speech_encoder: str, device=None, **_kwargs) -> ShiroSpeechEncoder:
    return ShiroSpeechEncoder(speech_encoder, device=device)


def _interpolate_f0(f0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate unvoiced zeros linearly and return ``(f0_interp, uv)`` like so-vits-svc."""
    f0 = np.asarray(f0, dtype=np.float32).copy()
    uv = (f0 > 0).astype(np.float32)
    voiced_idx = np.nonzero(f0 > 0)[0]
    if voiced_idx.size == 0:
        return np.zeros_like(f0), uv
    if voiced_idx.size == 1:
        f0[:] = f0[voiced_idx[0]]
        return f0, uv
    interp = np.interp(np.arange(len(f0), dtype=np.float32), voiced_idx.astype(np.float32), f0[voiced_idx])
    return interp.astype(np.float32), uv


class ShiroF0Predictor:
    """Wraps ShiroRVC's F0 predictors to expose so-vits-svc's ``compute_f0_uv`` API."""

    def __init__(self, method: str = "rmvpe", hop_length: int = 512, sampling_rate: int = 44100, device=None, threshold: float = 0.05):
        self.name = method
        self.hop_length = int(hop_length)
        self.sampling_rate = int(sampling_rate)
        self.device = str(device) if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        self.threshold = float(threshold)
        self._predictor = None

    def _get_predictor(self):
        if self._predictor is None:
            from rvc.lib.predictors.f0 import CREPE, FCPE, HSPE, HybridF0, RMVPE, SwiftF0

            m = self.name.lower()
            if m == "rmvpe":
                self._predictor = RMVPE(device=self.device, sample_rate=16000, hop_size=160)
            elif m == "fcpe":
                self._predictor = FCPE(device=self.device, sample_rate=16000, hop_size=160)
            elif m == "crepe":
                self._predictor = CREPE(device=self.device, sample_rate=16000, hop_size=160)
            elif m == "crepe-tiny":
                self._predictor = CREPE(device=self.device, sample_rate=16000, hop_size=160)
            elif m == "swiftf0":
                self._predictor = SwiftF0(device=self.device, sample_rate=16000, hop_size=160)
            elif m == "hspe":
                self._predictor = HSPE(device=self.device, sample_rate=16000, hop_size=160)
            elif m == "hybrid":
                self._predictor = HybridF0(device=self.device, sample_rate=16000, hop_size=160)
            else:
                raise ValueError(
                    f"Unsupported F0 predictor {self.name!r}. Supported: rmvpe, fcpe, crepe, crepe-tiny, swiftf0, hspe, hybrid."
                )
        return self._predictor

    def compute_f0_uv(self, wav: np.ndarray, p_len: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        wav = np.asarray(wav, dtype=np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if p_len is None:
            p_len = wav.shape[0] // self.hop_length
        wav16k = (
            librosa.resample(wav, orig_sr=self.sampling_rate, target_sr=16000)
            if self.sampling_rate != 16000
            else wav
        )
        p_len_16k = max(1, wav16k.shape[0] // 160)
        pred = self._get_predictor()
        m = self.name.lower()
        if m == "crepe":
            f0_16k = pred.get_f0(wav16k, f0_min=50.0, f0_max=1100.0, p_len=p_len_16k, model="full")
        elif m == "crepe-tiny":
            f0_16k = pred.get_f0(wav16k, f0_min=50.0, f0_max=1100.0, p_len=p_len_16k, model="tiny")
        elif m == "rmvpe":
            f0_16k = pred.get_f0(wav16k, filter_radius=self.threshold)
        elif m == "fcpe":
            f0_16k = pred.get_f0(wav16k, p_len=p_len_16k)
        elif m == "swiftf0":
            f0_16k = pred.get_f0(wav16k, p_len=p_len_16k)
        elif m == "hspe":
            f0_16k = pred.get_f0(wav16k, p_len=p_len_16k)
        elif m == "hybrid":
            f0_16k = pred.get_f0(wav16k, p_len=p_len_16k, filter_radius=self.threshold)
        else:
            f0_16k = pred.get_f0(wav16k, p_len=p_len_16k)
        f0_16k = np.asarray(f0_16k, dtype=np.float32).reshape(-1)
        if p_len <= 0:
            return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
        if len(f0_16k) == 0:
            return np.zeros(p_len, dtype=np.float32), np.zeros(p_len, dtype=np.float32)
        # Resample 100 Hz f0 curve to target hop_length rate, preserving voiced/unvoiced boundaries.
        src_x = np.linspace(0.0, 1.0, len(f0_16k), dtype=np.float64)
        dst_x = np.linspace(0.0, 1.0, p_len, dtype=np.float64)
        voiced_src = (f0_16k > 0).astype(np.float32)
        f0_interp_src, _ = _interpolate_f0(f0_16k)
        f0_target = np.interp(dst_x, src_x, f0_interp_src).astype(np.float32)
        uv_target = (np.interp(dst_x, src_x, voiced_src) >= 0.5).astype(np.float32)
        f0_raw = f0_target * uv_target
        return _interpolate_f0(f0_raw)

    def compute_f0(self, wav: np.ndarray, p_len: int | None = None) -> np.ndarray:
        return self.compute_f0_uv(wav, p_len=p_len)[0]


def get_f0_predictor(f0_predictor: str, hop_length: int, sampling_rate: int, device=None, threshold: float = 0.05):
    return ShiroF0Predictor(
        method=f0_predictor,
        hop_length=hop_length,
        sampling_rate=sampling_rate,
        device=device,
        threshold=threshold,
    )
