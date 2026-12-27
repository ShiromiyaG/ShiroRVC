"""Vocoder wrapper for so-vits-svc 4.1 Diffusion and Enhancer.

Supports both:
- ShiroRVC's rectified OpenVPI exports (``pc_nsf_hifigan_44.1k_hop512_128bin_vocoder.pth``)
- Standard OpenVPI ``nsf_hifigan`` checkpoints (``model`` + ``config.json``)
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import torch
from torchaudio.transforms import Resample

from rvc.sovits.common import default_nsf_hifigan_path, resolve_path
from rvc.sovits.vdecoder.nsf_hifigan.models import load_config, load_model
from rvc.sovits.vdecoder.nsf_hifigan.nvSTFT import STFT


def _is_shiro_openvpi_export(model_path: str) -> bool:
    if not model_path or not os.path.isfile(model_path) or not model_path.lower().endswith(".pth"):
        return False
    try:
        ckpt = torch.load(model_path, map_location="cpu", weights_only=True, mmap=True)
        return (
            isinstance(ckpt, dict)
            and ckpt.get("kind") == "rectified_vocoder"
            and ckpt.get("architecture") in ("nsf_hifigan", "openvpi_nsf_hifigan")
        )
    except Exception:
        return False


class Vocoder:
    def __init__(self, vocoder_type: str, vocoder_ckpt: str, device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        ckpt = resolve_path(vocoder_ckpt) if vocoder_ckpt else ""
        if not ckpt or not os.path.isfile(ckpt):
            fallback = resolve_path(default_nsf_hifigan_path())
            if not os.path.isfile(fallback):
                from rvc.lib.extras.prerequisites_download import download_sovits_pretraineds

                download_sovits_pretraineds("vocoder")
                fallback = resolve_path(default_nsf_hifigan_path())
            if os.path.isfile(fallback):
                ckpt = fallback
            else:
                raise FileNotFoundError(
                    f"NSF-HiFiGAN vocoder not found at {vocoder_ckpt!r} (or fallback {fallback!r})."
                )

        if vocoder_type == "nsf-hifigan":
            self.vocoder = NsfHifiGAN(ckpt, device=device)
        elif vocoder_type == "nsf-hifigan-log10":
            self.vocoder = NsfHifiGANLog10(ckpt, device=device)
        else:
            raise ValueError(f"Unknown vocoder: {vocoder_type}")

        self.resample_kernel = {}
        self.vocoder_sample_rate = self.vocoder.sample_rate()
        self.vocoder_hop_size = self.vocoder.hop_size()
        self.dimension = self.vocoder.dimension()

    def extract(self, audio, sample_rate, keyshift=0):
        if sample_rate == self.vocoder_sample_rate:
            audio_res = audio
        else:
            key_str = str(sample_rate)
            if key_str not in self.resample_kernel:
                self.resample_kernel[key_str] = Resample(
                    sample_rate, self.vocoder_sample_rate, lowpass_filter_width=128
                ).to(self.device)
            audio_res = self.resample_kernel[key_str](audio)
        return self.vocoder.extract(audio_res, keyshift=keyshift)

    def infer(self, mel, f0):
        f0 = f0[:, : mel.size(1), 0]
        return self.vocoder(mel, f0)


class NsfHifiGAN(torch.nn.Module):
    def __init__(self, model_path: str, device=None):
        super().__init__()
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model_path = model_path
        self.model = None
        self._shiro_export = _is_shiro_openvpi_export(model_path)
        if self._shiro_export:
            ckpt = torch.load(model_path, map_location="cpu", weights_only=True, mmap=True)
            data = ckpt["config"]["data"]
            self.h = SimpleNamespace(
                sampling_rate=int(data["sample_rate"]),
                num_mels=int(data["n_mels"]),
                n_fft=int(data["n_fft"]),
                win_size=int(data["win_length"]),
                hop_size=int(data["hop_length"]),
                fmin=float(data["mel_fmin"]),
                fmax=float(data["mel_fmax"]),
            )
        else:
            self.h = load_config(model_path)
        self.stft = STFT(
            self.h.sampling_rate,
            self.h.num_mels,
            self.h.n_fft,
            self.h.win_size,
            self.h.hop_size,
            self.h.fmin,
            self.h.fmax,
        )

    def sample_rate(self):
        return self.h.sampling_rate

    def hop_size(self):
        return self.h.hop_size

    def dimension(self):
        return self.h.num_mels

    def extract(self, audio, keyshift=0):
        return self.stft.get_mel(audio, keyshift=keyshift).transpose(1, 2)

    def _ensure_loaded(self):
        if self.model is not None:
            return
        if self._shiro_export:
            from rvc.rectified.openvpi import NSFHiFiGAN as OpenVPINSFHiFiGAN

            ckpt = torch.load(self.model_path, map_location="cpu", weights_only=True)
            gen = OpenVPINSFHiFiGAN(**ckpt["config"]["vocoder"]["model"])
            gen.load_state_dict(ckpt["model"])
            self.model = gen.to(self.device).eval()
        else:
            self.model, self.h = load_model(self.model_path, device=self.device)

    def forward(self, mel, f0):
        self._ensure_loaded()
        with torch.no_grad():
            c = mel.transpose(1, 2)
            audio = self.model(c, f0)
            if audio.dim() == 3:
                audio = audio.squeeze(1)
            return audio


class NsfHifiGANLog10(NsfHifiGAN):
    def forward(self, mel, f0):
        self._ensure_loaded()
        with torch.no_grad():
            c = 0.434294 * mel.transpose(1, 2)
            audio = self.model(c, f0)
            if audio.dim() == 3:
                audio = audio.squeeze(1)
            return audio
