"""NSF-HiFiGAN audio enhancer for so-vits-svc 4.1."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torchaudio.transforms import Resample

from rvc.sovits.diffusion.vocoder import Vocoder


class Enhancer:
    def __init__(self, enhancer_type: str, enhancer_ckpt: str, device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.enhancer = Vocoder(enhancer_type, enhancer_ckpt, device=self.device)
        self.resample_kernel = {}
        self.enhancer_sample_rate = self.enhancer.vocoder_sample_rate
        self.enhancer_hop_size = self.enhancer.vocoder_hop_size

    def enhance(
        self,
        audio,
        sample_rate,
        f0,
        hop_size,
        adaptive_key=0,
        silence_front=0,
    ):
        start_frame = int(silence_front * sample_rate / hop_size)
        real_silence_front = start_frame * hop_size / sample_rate
        audio = audio[:, int(np.round(real_silence_front * sample_rate)) :]
        f0 = f0[:, start_frame:, :]

        adaptive_factor = 2 ** (-adaptive_key / 12)
        adaptive_sample_rate = 100 * int(np.round(self.enhancer_sample_rate / adaptive_factor / 100))
        real_factor = self.enhancer_sample_rate / adaptive_sample_rate

        if sample_rate == adaptive_sample_rate:
            audio_res = audio
        else:
            key_str = f"{sample_rate}_{adaptive_sample_rate}"
            if key_str not in self.resample_kernel:
                self.resample_kernel[key_str] = Resample(
                    sample_rate, adaptive_sample_rate, lowpass_filter_width=128
                ).to(self.device)
            audio_res = self.resample_kernel[key_str](audio)

        n_frames = int(audio_res.size(-1) // self.enhancer_hop_size + 1)
        f0_np = f0.squeeze(0).squeeze(-1).cpu().numpy() * real_factor
        time_org = (hop_size / sample_rate) * np.arange(len(f0_np)) / real_factor
        time_frame = (self.enhancer_hop_size / self.enhancer_sample_rate) * np.arange(n_frames)
        f0_res = np.interp(time_frame, time_org, f0_np, left=f0_np[0], right=f0_np[-1])
        f0_res = torch.from_numpy(f0_res).unsqueeze(0).unsqueeze(-1).float().to(self.device)

        with torch.no_grad():
            mel = self.enhancer.vocoder.extract(audio_res)
            enhanced_audio = self.enhancer.infer(mel, f0_res).view(-1)

        if adaptive_sample_rate != self.enhancer_sample_rate:
            key_str = f"{adaptive_sample_rate}_{self.enhancer_sample_rate}"
            if key_str not in self.resample_kernel:
                self.resample_kernel[key_str] = Resample(
                    adaptive_sample_rate, self.enhancer_sample_rate, lowpass_filter_width=128
                ).to(self.device)
            enhanced_audio = self.resample_kernel[key_str](enhanced_audio.unsqueeze(0)).squeeze(0)

        if start_frame > 0:
            enhanced_audio = F.pad(
                enhanced_audio, (int(np.round(self.enhancer_sample_rate * real_silence_front)), 0)
            )
        return enhanced_audio, self.enhancer_sample_rate
