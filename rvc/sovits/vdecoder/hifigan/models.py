"""NSF-HiFiGAN Generator used by so-vits-svc 4.1 SynthesizerTrn.

Cleaned up from upstream ``vdecoder/hifigan/models.py`` while keeping exact
``state_dict`` compatibility with upstream so-vits-svc 4.1 checkpoints, and
wired to :mod:`rvc.lib.algorithm.vits_triton` for fused ResBlock/stage ops.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Conv1d, ConvTranspose1d
from torch.nn.utils import remove_weight_norm, weight_norm

from rvc.lib.algorithm import vits_triton
from rvc.sovits.modules.commons import get_padding, init_weights

LRELU_SLOPE = 0.1


class ResBlock1(torch.nn.Module):
    def __init__(self, h, channels, kernel_size=3, dilation=(1, 3, 5)):
        super().__init__()
        self.h = h
        self.convs1 = nn.ModuleList([
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=dilation[0], padding=get_padding(kernel_size, dilation[0]))),
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=dilation[1], padding=get_padding(kernel_size, dilation[1]))),
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=dilation[2], padding=get_padding(kernel_size, dilation[2]))),
        ])
        self.convs1.apply(init_weights)

        self.convs2 = nn.ModuleList([
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=1, padding=get_padding(kernel_size, 1))),
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=1, padding=get_padding(kernel_size, 1))),
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=1, padding=get_padding(kernel_size, 1))),
        ])
        self.convs2.apply(init_weights)

    def forward(self, x, activated=None):
        n = len(self.convs1)
        use_fused = vits_triton.can_use_triton(x)
        for idx, (c1, c2) in enumerate(zip(self.convs1, self.convs2)):
            xt = F.leaky_relu(x, LRELU_SLOPE) if activated is None else activated
            activated = None
            xt = c1(xt)
            xt = F.leaky_relu(xt, LRELU_SLOPE, inplace=True)
            out = c2(xt)
            if use_fused and idx + 1 < n:
                x, activated = vits_triton.resblock_add_lrelu(x, out, LRELU_SLOPE)
            else:
                x = out + x
        return x

    def remove_weight_norm(self):
        for layer in self.convs1:
            remove_weight_norm(layer)
        for layer in self.convs2:
            remove_weight_norm(layer)


class ResBlock2(torch.nn.Module):
    def __init__(self, h, channels, kernel_size=3, dilation=(1, 3)):
        super().__init__()
        self.h = h
        self.convs = nn.ModuleList([
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=dilation[0], padding=get_padding(kernel_size, dilation[0]))),
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=dilation[1], padding=get_padding(kernel_size, dilation[1]))),
        ])
        self.convs.apply(init_weights)

    def forward(self, x, activated=None):
        n = len(self.convs)
        use_fused = vits_triton.can_use_triton(x)
        for idx, c in enumerate(self.convs):
            xt = F.leaky_relu(x, LRELU_SLOPE) if activated is None else activated
            activated = None
            out = c(xt)
            if use_fused and idx + 1 < n:
                x, activated = vits_triton.resblock_add_lrelu(x, out, LRELU_SLOPE)
            else:
                x = out + x
        return x

    def remove_weight_norm(self):
        for layer in self.convs:
            remove_weight_norm(layer)


def _pad_diff(x: torch.Tensor) -> torch.Tensor:
    return F.pad(F.pad(x, (0, 0, -1, 1), "constant", 0) - x, (0, 0, 0, -1), "constant", 0)


class SineGen(torch.nn.Module):
    """Harmonic sine + noise excitation source (upstream so-vits-svc 4.1)."""

    def __init__(
        self,
        samp_rate,
        harmonic_num=0,
        sine_amp=0.1,
        noise_std=0.003,
        voiced_threshold=0,
        flag_for_pulse=False,
    ):
        super().__init__()
        self.sine_amp = sine_amp
        self.noise_std = noise_std
        self.harmonic_num = harmonic_num
        self.dim = self.harmonic_num + 1
        self.sampling_rate = samp_rate
        self.voiced_threshold = voiced_threshold
        self.flag_for_pulse = flag_for_pulse
        self.onnx = False

    def _f02uv(self, f0: torch.Tensor) -> torch.Tensor:
        return (f0 > self.voiced_threshold).to(torch.float32)

    def _f02sine(self, f0_values: torch.Tensor) -> torch.Tensor:
        rad_values = (f0_values / self.sampling_rate) % 1
        rand_ini = torch.rand(f0_values.shape[0], f0_values.shape[2], device=f0_values.device)
        rand_ini[:, 0] = 0
        rad_values[:, 0, :] = rad_values[:, 0, :] + rand_ini

        if not self.flag_for_pulse:
            tmp_over_one = torch.cumsum(rad_values, 1) % 1
            tmp_over_one_idx = _pad_diff(tmp_over_one) < 0
            cumsum_shift = torch.zeros_like(rad_values)
            cumsum_shift[:, 1:, :] = tmp_over_one_idx * -1.0
            return torch.sin(torch.cumsum(rad_values + cumsum_shift, dim=1) * 2 * np.pi)

        uv = self._f02uv(f0_values)
        uv_1 = torch.roll(uv, shifts=-1, dims=1)
        uv_1[:, -1, :] = 1
        u_loc = (uv < 1) * (uv_1 > 0)
        tmp_cumsum = torch.cumsum(rad_values, dim=1)
        for idx in range(f0_values.shape[0]):
            temp_sum = tmp_cumsum[idx, u_loc[idx, :, 0], :]
            temp_sum[1:, :] = temp_sum[1:, :] - temp_sum[0:-1, :]
            tmp_cumsum[idx, :, :] = 0
            tmp_cumsum[idx, u_loc[idx, :, 0], :] = temp_sum
        i_phase = torch.cumsum(rad_values - tmp_cumsum, dim=1)
        return torch.cos(i_phase * 2 * np.pi)

    def forward(self, f0: torch.Tensor, upp=None):
        with torch.autocast(device_type=f0.device.type, enabled=False), torch.no_grad():
            f0 = f0.float()
            f0_buf = torch.zeros(f0.shape[0], f0.shape[1], self.dim, device=f0.device)
            f0_buf[:, :, 0] = f0[:, :, 0]
            for idx in range(self.harmonic_num):
                f0_buf[:, :, idx + 1] = f0_buf[:, :, 0] * (idx + 2)
            sine_waves = self._f02sine(f0_buf) * self.sine_amp
            uv = self._f02uv(f0)
            noise_amp = uv * self.noise_std + (1 - uv) * self.sine_amp / 3
            noise = noise_amp * torch.randn_like(sine_waves)
            sine_waves = sine_waves * uv + noise
        return sine_waves, uv, noise


class SourceModuleHnNSF(torch.nn.Module):
    def __init__(self, sampling_rate, harmonic_num=0, sine_amp=0.1, add_noise_std=0.003, voiced_threshod=0):
        super().__init__()
        self.sine_amp = sine_amp
        self.noise_std = add_noise_std
        self.l_sin_gen = SineGen(sampling_rate, harmonic_num, sine_amp, add_noise_std, voiced_threshod)
        self.l_linear = torch.nn.Linear(harmonic_num + 1, 1)
        self.l_tanh = torch.nn.Tanh()

    def forward(self, x: torch.Tensor, upp=None):
        if (
            upp is not None
            and x.dim() == 2
            and not self.l_sin_gen.onnx
            and not self.l_sin_gen.flag_for_pulse
            and vits_triton.can_use_triton(x)
        ):
            sine_wavs, uv = vits_triton.sine_gen_harmonic_fused(
                x,
                int(upp),
                int(self.l_sin_gen.sampling_rate),
                harmonic_num=int(self.l_sin_gen.harmonic_num),
                sine_amplitude=float(self.sine_amp),
                noise_stddev=float(self.noise_std),
                voiced_threshold=float(self.l_sin_gen.voiced_threshold),
            )
        else:
            sine_wavs, uv, _ = self.l_sin_gen(x, upp)
        sine_merge = self.l_tanh(self.l_linear(sine_wavs.to(self.l_linear.weight.dtype)))
        noise = torch.randn_like(uv) * self.sine_amp / 3
        return sine_merge, noise, uv


class Generator(torch.nn.Module):
    def __init__(self, h):
        super().__init__()
        self.h = h
        self.num_kernels = len(h["resblock_kernel_sizes"])
        self.num_upsamples = len(h["upsample_rates"])
        self.upp = int(np.prod(h["upsample_rates"]))
        self.f0_upsamp = torch.nn.Upsample(scale_factor=self.upp)
        self.m_source = SourceModuleHnNSF(sampling_rate=h["sampling_rate"], harmonic_num=8)
        self.noise_convs = nn.ModuleList()
        self.conv_pre = weight_norm(Conv1d(h["inter_channels"], h["upsample_initial_channel"], 7, 1, padding=3))
        resblock = ResBlock1 if h["resblock"] == "1" else ResBlock2
        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(h["upsample_rates"], h["upsample_kernel_sizes"])):
            c_cur = h["upsample_initial_channel"] // (2 ** (i + 1))
            self.ups.append(
                weight_norm(
                    ConvTranspose1d(
                        h["upsample_initial_channel"] // (2**i),
                        c_cur,
                        k,
                        u,
                        padding=(k - u + 1) // 2,
                    )
                )
            )
            if i + 1 < self.num_upsamples:
                stride_f0 = int(np.prod(h["upsample_rates"][i + 1 :]))
                self.noise_convs.append(
                    Conv1d(1, c_cur, kernel_size=stride_f0 * 2, stride=stride_f0, padding=(stride_f0 + 1) // 2)
                )
            else:
                self.noise_convs.append(Conv1d(1, c_cur, kernel_size=1))
        self.resblocks = nn.ModuleList()
        for i in range(self.num_upsamples):
            ch = h["upsample_initial_channel"] // (2 ** (i + 1))
            for k, d in zip(h["resblock_kernel_sizes"], h["resblock_dilation_sizes"]):
                self.resblocks.append(resblock(h, ch, k, d))

        self.conv_post = weight_norm(Conv1d(ch, 1, 7, 1, padding=3))
        self.ups.apply(init_weights)
        self.conv_post.apply(init_weights)
        self.cond = nn.Conv1d(h["gin_channels"], h["upsample_initial_channel"], 1)
        self.onnx = False

    def OnnxExport(self):
        self.onnx = True
        self.m_source.l_sin_gen.onnx = True

    def forward(self, x: torch.Tensor, f0: torch.Tensor, g=None):
        use_fused_sine = (
            not self.onnx
            and not self.m_source.l_sin_gen.flag_for_pulse
            and vits_triton.can_use_triton(f0)
            and f0.dim() == 2
        )
        if not self.onnx and not use_fused_sine:
            f0 = self.f0_upsamp(f0[:, None]).transpose(1, 2)
        har_source, _noi_source, _uv = self.m_source(f0, self.upp)
        har_source = har_source.transpose(1, 2)
        x = self.conv_pre(x)
        if g is not None:
            x = x + self.cond(g)
        x = F.leaky_relu(x, LRELU_SLOPE)
        for i in range(self.num_upsamples):
            x = self.ups[i](x)
            x = x + self.noise_convs[i](har_source)
            activated = F.leaky_relu(x, LRELU_SLOPE)
            branches = [
                self.resblocks[i * self.num_kernels + j](x, activated=activated)
                for j in range(self.num_kernels)
            ]
            next_slope = LRELU_SLOPE if i + 1 < self.num_upsamples else 0.01
            x = vits_triton.stage_merge_lrelu(branches, next_slope)
        return torch.tanh(self.conv_post(x))

    def remove_weight_norm(self):
        for layer in self.ups:
            remove_weight_norm(layer)
        for layer in self.resblocks:
            layer.remove_weight_norm()
        remove_weight_norm(self.conv_pre)
        remove_weight_norm(self.conv_post)
