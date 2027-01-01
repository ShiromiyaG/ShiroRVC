"""Nagi-STFT v2: Higher-fidelity, faster ERB-domain complex STFT vocoder.

Upgrades Nagi-STFT v1 across both quality and throughput while keeping the exact
multi-SR (``ref_sample_rate=48000``) and Rectified Flow compatibility:

Quality upgrades:
  - Training-time fundamental phase lock (``target`` -> ``locked_turns``) +
    ``aux["harmonic"]`` export, enabling direct ``LockedSpectralLoss`` and
    ``SyncEnvelopeLoss`` (glottal-cycle breath modulation) at zero inference cost.
  - Explicit harmonic-relative frequency coordinates ``(sin(2pi f/f0), cos(2pi f/f0),
    log(f/f0))`` fed into ``Refiner2DERB`` so every ERB band knows whether it sits
    on a harmonic peak or an inter-harmonic valley.
  - Smooth voiced sub-F0 suppression (``< 0.85 * f0`` for ``f0 > 180 Hz``) on both
    DDSP noise and the additive complex residual, eliminating high-register rumble.
  - Singularity-free 1-channel angle phase rotation (``theta = pi * tanh(o1)``) and
    vocal-band (300-4000 Hz) RMS silence gating.
  - Optional causal streaming mode (``causal=True``) with persistent phase state.

Speed upgrades:
  - ``Refiner2DERB`` operates on a fixed 128-band ERB/Mel frequency grid instead of
    481 linear bins (~3x fewer 2D FLOPs and VRAM, zero odd-bin padding, octave-uniform
    receptive field across low and high frequencies).
  - Tensor-Core-aligned channels (32 / 64) in ``channels_last`` (NHWC) layout.
  - Transpose-free 1D backbone (``RMSNorm1d`` directly on ``[B, C, T]``).
  - Power-of-two ``n_fft=1024`` (@ 48 kHz) and ``noise_harmonics=2`` (8 source STFTs
    instead of 12) plus grouped DDSP GEMMs and fused Triton output kernel.
"""

from __future__ import annotations

import math

import torch
from librosa import mel_frequencies
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from rvc.rectified.chouwagan import (
    CONTRAST_SCALE,
    SOURCE_F0_FLOOR,
    STFT,
    BandContrast,
    band_centers,
    band_matrix,
    continuous_f0,
    interpolation_matrix,
    known_contrast,
    minimum_phase_basis,
    to_steps,
)
from rvc.rectified.nagi import (
    LOG_GAIN_RANGE,
    MEL_F0_FRAMES,
    MEL_F0_FULL,
    MEL_F0_HARMONICS,
    MEL_F0_IGNORE,
    MEL_F0_MEDIAN,
    MEL_F0_SPAN,
    MEL_F0_STEP,
    MEL_F0_TOP_HZ,
    NOISE_GAIN_BIAS,
    PULSE_GAIN_BIAS,
    SCATTER_DRIFT_HZ,
    SCATTER_HZ,
    SCATTER_INIT_LOGIT,
    SCATTER_SEED,
    UNVOICED_DROP,
    chunked_pulse,
    locked_turns,
)
from rvc.rectified.nagi2 import (
    ALTERNATION_AMP,
    ALTERNATION_PERIOD,
    IRREGULAR_INIT_LOGIT,
    PEAK_FRAMES,
    PEAK_REACH,
    PEAK_SHORTCUT_OFFSET,
    ROUGHNESS_AM,
    ROUGHNESS_CENTS,
    band_mean_levels,
    band_mean_matrix,
    roughness,
)
from rvc.rectified.nagi_rf import RMSNorm2d
from rvc.rectified.nagi_stft import NagiPriorHead

try:
    from rvc.rectified import nagi_stft_triton
except ImportError:
    nagi_stft_triton = None

#: ``architecture`` of a Nagi-STFT v2 rectified vocoder export, and of its runs.
ARCHITECTURE = "nagi_stft_v2"

#: Voiced frames above this F0 apply smooth sub-F0 attenuation below ``SUB_F0_RATIO * f0``.
SUB_F0_MIN_HZ = 180.0
SUB_F0_RATIO = 0.85
SUB_F0_TRANSITION_HZ = 30.0
#: Vocal core band (Hz) used for the silence gate's RMS energy estimate.
VOCAL_GATE_BAND = (300.0, 4000.0)


def _erb_analysis_matrix(erb_centers: torch.Tensor, bin_freqs: torch.Tensor) -> torch.Tensor:
    """Row-normalized triangular analysis matrix ``[E, F]`` projecting STFT bins to ERB bands.

    Each row sums to 1 over active bins (and 0 for ERB bands strictly above the
    current sample rate's Nyquist so multi-SR checkpoints behave cleanly).
    """
    interp = interpolation_matrix(erb_centers, bin_freqs)  # [E, F]
    row_sum = interp.sum(dim=1, keepdim=True)
    return torch.where(row_sum > 1e-8, interp / row_sum.clamp_min(1e-8), torch.zeros_like(interp))


class RMSNorm1d(nn.Module):
    """Channel-wise RMSNorm directly on ``[B, C, T]`` without transposing."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(1, int(channels), 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv_rms = torch.rsqrt(x.float().square().mean(dim=1, keepdim=True) + self.eps).to(x.dtype)
        return x * inv_rms * self.weight.to(x.dtype)


class RMSConvNeXtBlock1d(nn.Module):
    """Transpose-free 1D ConvNeXt block with optional causal left-padding."""

    def __init__(self, dim: int, intermediate_dim: int, kernel_size: int, layer_scale: float, causal: bool = False):
        super().__init__()
        self.causal = bool(causal)
        self.kernel_size = int(kernel_size)
        pad = 0 if self.causal else self.kernel_size // 2
        self.dwconv = nn.Conv1d(dim, dim, self.kernel_size, padding=pad, groups=dim)
        self.norm = RMSNorm1d(dim)
        self.pwconv1 = nn.Conv1d(dim, intermediate_dim, 1)
        self.pwconv2 = nn.Conv1d(intermediate_dim, dim, 1)
        self.gamma = nn.Parameter(layer_scale * torch.ones(1, dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.pad(x, (self.kernel_size - 1, 0)) if self.causal else x
        h = self.dwconv(h)
        h = self.norm(h)
        h = self.pwconv2(F.gelu(self.pwconv1(h)))
        return x + self.gamma.to(h.dtype) * h


class SeparableConvNeXtBlock2dV2(nn.Module):
    """Depthwise-separable 2D ConvNeXt block supporting both symmetric reflect and causal streaming."""

    def __init__(self, channels: int, mult_channels: int, kernel_size, layer_scale: float, causal: bool = False):
        super().__init__()
        kf, kt = tuple(kernel_size)
        self.causal = bool(causal)
        self.kt = int(kt)
        self.dwconv_f = nn.Conv2d(
            channels,
            channels,
            (kf, 1),
            padding=(kf // 2, 0),
            groups=channels,
            bias=False,
            padding_mode="reflect",
        )
        self.dwconv_t = nn.Conv2d(
            channels,
            channels,
            (1, kt),
            padding=(0, 0 if self.causal else kt // 2),
            groups=channels,
            bias=False,
            padding_mode="zeros" if self.causal else "reflect",
        )
        self.norm = RMSNorm2d(channels)
        self.pwconv1 = nn.Conv2d(channels, channels * mult_channels, 1)
        self.pwconv2 = nn.Conv2d(channels * mult_channels, channels, 1)
        self.gamma = nn.Parameter(layer_scale * torch.ones(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.causal:
            h = self.dwconv_f(x)
            h = self.dwconv_t(F.pad(h, (self.kt - 1, 0, 0, 0)))
            return x + self.gamma.to(h.dtype) * self.pwconv2(F.gelu(self.pwconv1(self.norm(h))))

        if (
            nagi_stft_triton is not None
            and x.is_cuda
            and x.shape[2] > self.dwconv_f.kernel_size[0] // 2
            and x.shape[3] > self.dwconv_t.kernel_size[1] // 2
        ):
            # Triton kernels expect contiguous NCHW; convert cheaply when input is channels_last.
            x_nchw = x.contiguous()
            h = nagi_stft_triton.dwconv_f_reflect(x_nchw, self.dwconv_f.weight)
            h = nagi_stft_triton.dwconv_t_reflect(h, self.dwconv_t.weight)
            y = self.pwconv2(F.gelu(self.pwconv1(self.norm(h))))
            return nagi_stft_triton.residual_scale(x_nchw, y, self.gamma)

        h = self.dwconv_t(self.dwconv_f(x))
        return x + self.gamma.to(h.dtype) * self.pwconv2(F.gelu(self.pwconv1(self.norm(h))))


class Refiner2DERB(nn.Module):
    """ERB-domain 2D complex spectrogram refiner with harmonic ``f / f0`` coordinates.

    Operates on a fixed ``erb_bands`` (default 128) frequency grid calibrated to
    ``ref_sample_rate`` (~3x fewer 2D FLOPs than 481 linear STFT bins, zero odd-bin
    padding, and octave-uniform receptive field), then projects its 4 control planes
    ``(log_scale, phase_angle, res_re, res_im)`` back to the linear STFT bins.
    """

    def __init__(
        self,
        dim: int,
        bins: int,
        sample_rate: int,
        erb_bands: int = 128,
        channels: int = 32,
        mult_channels: int = 2,
        num_blocks: int = 6,
        kernel_size=(11, 7),
        pool: int = 2,
        cond_planes: int = 4,
        max_log_scale: float = 4.0,
        compression: float = 0.3,
        max_residual: float = 1.0,
        contrast_band_edges=None,
        checkpoint_2d: bool = False,
        ref_sample_rate: int | None = None,
        hidden_channels: int | None = None,
        causal: bool = False,
    ):
        super().__init__()
        self.bins = int(bins)
        self.erb_bands = int(erb_bands)
        self.pool = int(pool)
        self.cond_planes = int(cond_planes)
        self.max_log_scale = float(max_log_scale)
        self.compression = float(compression)
        self.max_residual = float(max_residual)
        self.checkpoint_2d = bool(checkpoint_2d)
        self.causal = bool(causal)

        nyquist = float(sample_rate) / 2.0
        ref_nyquist = float(ref_sample_rate or sample_rate) / 2.0
        bin_freqs = torch.linspace(0.0, nyquist, self.bins, dtype=torch.float64)
        erb_centers = torch.from_numpy(
            mel_frequencies(n_mels=self.erb_bands + 2, fmin=0.0, fmax=ref_nyquist)[1:-1]
        ).double()

        # Analysis [E, F] and synthesis [E, F] matrices sliced cleanly to active bins.
        bins_to_erb = _erb_analysis_matrix(erb_centers, bin_freqs)
        erb_to_bins = interpolation_matrix(erb_centers, bin_freqs)
        self.register_buffer("bins_to_erb", bins_to_erb.float().contiguous(), persistent=False)
        self.register_buffer("erb_to_bins", erb_to_bins.float().contiguous(), persistent=False)
        self.register_buffer("erb_centers", erb_centers.float().view(1, self.erb_bands, 1), persistent=False)
        # Smooth rolloff for sin/cos(2pi f/f0) above ~10 kHz where adjacent harmonics merge.
        harm_fade = (1.0 - ((erb_centers.float() - 8000.0) / 4000.0).clamp(0.0, 1.0)).view(1, self.erb_bands, 1)
        self.register_buffer("harm_fade", harm_fade, persistent=False)

        f_lin = (erb_centers.float() / ref_nyquist) * 2.0 - 1.0
        f_log = (torch.log1p(erb_centers.float() / 200.0) / math.log1p(ref_nyquist / 200.0)) * 2.0 - 1.0
        self.register_buffer(
            "freq_coords",
            torch.stack((f_lin, f_log), dim=0).view(1, 2, self.erb_bands, 1),
            persistent=False,
        )

        # H (re, im) + N (re, im) + log|prior| (5) + cond_planes + freq_coords (2) + harm_coords (3)
        planes = 5 + self.cond_planes + 2 + 3
        self.contrast_bands = 0
        if contrast_band_edges:
            edges = torch.tensor([float(hz) for hz in contrast_band_edges], dtype=torch.float32)
            members = F.one_hot(torch.bucketize(erb_centers.float(), edges), len(edges) + 1).T.float()
            self.register_buffer("contrast_members", members.contiguous(), persistent=False)
            self.contrast_bands = len(edges) + 1
            planes += 2

        self.cond_proj = nn.Conv1d(int(dim), self.cond_planes * self.erb_bands, 1)
        self.input_proj = nn.Conv2d(planes, int(channels), 1, bias=False)
        self.input_norm = RMSNorm2d(int(channels))

        scale = 1.0 / (num_blocks + 2)
        self.stem = SeparableConvNeXtBlock2dV2(int(channels), mult_channels, kernel_size, scale, causal=self.causal)
        if self.pool > 1:
            hidden = int(hidden_channels) if hidden_channels is not None else int(channels) * self.pool
            self.hidden_channels = hidden
            self.down = nn.Conv2d(int(channels), hidden, (self.pool, 1), stride=(self.pool, 1))
            self.blocks = nn.ModuleList(
                SeparableConvNeXtBlock2dV2(hidden, mult_channels, kernel_size, scale, causal=self.causal)
                for _ in range(num_blocks)
            )
            self.up = nn.Conv2d(hidden, int(channels) * self.pool, 1)
        else:
            self.hidden_channels = int(channels)
            self.down = None
            self.blocks = nn.ModuleList(
                SeparableConvNeXtBlock2dV2(int(channels), mult_channels, kernel_size, scale, causal=self.causal)
                for _ in range(num_blocks)
            )
            self.up = None
        self.last = SeparableConvNeXtBlock2dV2(int(channels), mult_channels, kernel_size, scale, causal=self.causal)
        self.output_norm = RMSNorm2d(int(channels))
        # 4 channels: log_scale, phase_angle, res_re, res_im
        self.output_proj = nn.Conv2d(int(channels), 4, 1)

        with torch.no_grad():
            self.output_proj.weight.mul_(0.01)
            self.output_proj.bias.zero_()

    def forward(self, h_spec, n_spec, prior_spec, features_stft, cf0_stft, voiced_stft, sub_f0_mask, contrast_stft=None):
        batch, _, frames = prior_spec.shape
        device = prior_spec.device.type
        with torch.autocast(device, enabled=False):
            h_spec = h_spec.to(torch.complex64)
            n_spec = n_spec.to(torch.complex64)
            prior_spec = prior_spec.to(torch.complex64)

            if nagi_stft_triton is not None and prior_spec.is_cuda:
                spec_planes = nagi_stft_triton.refiner_input_planes(h_spec, n_spec, prior_spec, self.compression)
            else:
                h_in = h_spec * h_spec.abs().clamp(min=1e-7).pow(self.compression - 1.0)
                n_in = n_spec * n_spec.abs().clamp(min=1e-7).pow(self.compression - 1.0)
                log_mag = torch.log(prior_spec.abs().clamp(min=1e-5))
                spec_planes = torch.stack(
                    (h_in.real, h_in.imag, n_in.real, n_in.imag, log_mag), dim=1
                )

            # Project 5 spectral planes from linear STFT bins [B, 5, F, T] -> ERB grid [B, 5, E, T].
            spec_erb = torch.einsum("bcft,ef->bcet", spec_planes, self.bins_to_erb)

            # Direct 1D conditioning on the 128-band ERB grid.
            cond_erb = self.cond_proj(features_stft.float()).view(batch, self.cond_planes, self.erb_bands, frames)
            coords = self.freq_coords.expand(batch, -1, -1, frames)

            # Explicit harmonic-relative coordinates: sin/cos(2pi f/f0) + log(f/f0).
            f0_safe = cf0_stft.float().clamp(min=SOURCE_F0_FLOOR).unsqueeze(1)  # [B, 1, T]
            ratio = self.erb_centers / f0_safe  # [B, E, T]
            v_gate = voiced_stft.float() * self.harm_fade  # [B, E, T]
            angle = 2.0 * math.pi * torch.remainder(ratio, 1.0)
            harm_sin = (torch.sin(angle) * v_gate).unsqueeze(1)
            harm_cos = (torch.cos(angle) * v_gate).unsqueeze(1)
            harm_log = (torch.log(ratio.clamp(0.25, 64.0)) * 0.25).unsqueeze(1)

            planes = [spec_erb, cond_erb, coords, harm_sin, harm_cos, harm_log]
            if self.contrast_bands:
                if contrast_stft is None:
                    contrast_stft = cond_erb.new_zeros(batch, self.contrast_bands + 1, frames)
                else:
                    contrast_stft = contrast_stft.float()
                spread = torch.einsum("bnt,ne->bet", contrast_stft[:, :self.contrast_bands], self.contrast_members)
                known = contrast_stft[:, self.contrast_bands:].unsqueeze(2).expand(-1, -1, self.erb_bands, -1)
                planes += [spread.unsqueeze(1), known]
            x = self.input_proj(torch.cat(planes, dim=1))

        # Run the 2D ERB ConvNeXt trunk under caller autocast (BF16/FP16 on CUDA).
        x = self.input_norm(x)
        x = self.stem(x)
        if self.pool > 1:
            rows = -(-self.erb_bands // self.pool)
            pad_f = rows * self.pool - self.erb_bands
            low = self.down(F.pad(x, (0, 0, 0, pad_f)) if pad_f else x)
            for block in self.blocks:
                if self.checkpoint_2d and self.training:
                    low = grad_checkpoint(block, low, use_reentrant=False)
                else:
                    low = block(low)
            up = self.up(low).unflatten(1, (-1, self.pool)).transpose(2, 3).flatten(2, 3)
            x = x + up[:, :, :self.erb_bands]
        else:
            for block in self.blocks:
                if self.checkpoint_2d and self.training:
                    x = grad_checkpoint(block, x, use_reentrant=False)
                else:
                    x = block(x)
        x = self.last(x)
        x = self.output_norm(x)

        with torch.autocast(device, enabled=False):
            out_erb = self.output_proj(x.float())  # [B, 4, E, T]
            out_bins = torch.einsum("bcet,ef->bcft", out_erb, self.erb_to_bins)  # [B, 4, F, T]
            if nagi_stft_triton is not None and out_bins.is_cuda:
                return nagi_stft_triton.refiner_v2_output(
                    prior_spec, out_bins, sub_f0_mask, self.max_log_scale, self.max_residual
                )
            log_scale = self.max_log_scale * torch.tanh(out_bins[:, 0])
            theta = math.pi * torch.tanh(out_bins[:, 1])
            rotation = torch.complex(torch.cos(theta), torch.sin(theta))
            res_scale = (prior_spec.abs() + 1e-4) * self.max_residual * sub_f0_mask
            residual = torch.complex(
                res_scale * torch.tanh(out_bins[:, 2]),
                res_scale * torch.tanh(out_bins[:, 3]),
            )
            return prior_spec * torch.exp(log_scale) * rotation + residual


class NagiSTFTv2(nn.Module):
    """Nagi-STFT v2 generator: ERB-domain 2D complex refiner + phase-lockable DDSP prior.

    Interface matches :class:`NagiSTFT`:
      ``forward(mel, f0, contrast=None, return_aux=False, target=None)``
      -> ``audio [B, 1, T * hop_length]`` (or ``(audio, {"ddsp": ..., "harmonic": ...})``).
    """

    def __init__(
        self,
        sample_rate: int,
        num_mels: int,
        hop_length: int,
        dim: int = 256,
        intermediate_dim: int = 768,
        num_blocks: int = 6,
        kernel_size: int = 7,
        stft_hop_ratio: int = 2,
        n_fft: int | None = 1024,
        band_min_hz: float = 100.0,
        band_ratio: float = 0.04,
        noise_band_min_hz: float = 300.0,
        noise_band_ratio: float = 0.08,
        noise_harmonics: int = 2,
        top_margin_hz: float = 1000.0,
        taper_hz: float = 1000.0,
        phase_classes: int = 32,
        scatter_drift: float = 1.0,
        irregular_source: bool = True,
        peak_shortcut: bool = True,
        mel_f0: bool = False,
        erb_bands: int = 128,
        channels: int = 32,
        hidden_channels: int = 64,
        mult_channels: int = 2,
        refiner_blocks: int = 6,
        refiner_kernel_size=(11, 7),
        pool: int = 2,
        cond_planes: int = 4,
        max_log_scale: float = 4.0,
        compression: float = 0.3,
        max_residual: float = 1.0,
        silence_thresh_log: float = -9.0,
        silence_slope_log: float = 0.35,
        sub_f0_mask: bool = True,
        causal: bool = False,
        checkpoint_2d: bool = False,
        contrast_band_edges=None,
        mel_fmin: float = 0.0,
        mel_fmax: float | None = None,
        mel_mean: float = 0.0,
        mel_std: float = 1.0,
        ref_sample_rate: int | None = None,
    ):
        super().__init__()
        if hop_length % stft_hop_ratio:
            raise ValueError(f"stft_hop_ratio {stft_hop_ratio} must divide hop_length {hop_length}.")
        self.sample_rate = int(sample_rate)
        self.ref_sample_rate = int(ref_sample_rate or sample_rate)
        self.sr_gain = math.sqrt(float(self.sample_rate) / float(self.ref_sample_rate))
        self.hop_length = int(hop_length)
        self.stft_hop_ratio = int(stft_hop_ratio)
        self.stft_hop = self.hop_length // self.stft_hop_ratio
        self.n_fft = int(n_fft or 4 * self.stft_hop)
        self.bins = self.n_fft // 2 + 1
        ref_n_fft = (
            int(round(self.n_fft * float(self.ref_sample_rate) / float(self.sample_rate) / 2.0)) * 2
            if self.ref_sample_rate != self.sample_rate
            else self.n_fft
        )
        self.noise_harmonics = int(noise_harmonics)
        self.taper_hz = float(taper_hz)
        self.pulse_top = self.sample_rate / 2.0 - float(top_margin_hz)
        self.scatter_drift = float(scatter_drift)
        self.irregular_source = bool(irregular_source)
        self.peak_shortcut = bool(peak_shortcut)
        self.mel_f0 = bool(mel_f0)
        self.mel_mean = float(mel_mean)
        self.mel_std = float(mel_std)
        self.silence_thresh_log = float(silence_thresh_log)
        self.silence_slope_log = float(silence_slope_log)
        self.use_sub_f0_mask = bool(sub_f0_mask)
        self.causal = bool(causal)
        self.erb_bands = int(erb_bands)
        self.channels = int(channels)
        self.pool = int(pool)
        self.checkpoint_2d = bool(checkpoint_2d)
        self.lock_turns = None

        self.stft = STFT(self.n_fft, self.stft_hop)

        mel_fmax = mel_fmax or (self.ref_sample_rate / 2.0)
        mel_centers = torch.from_numpy(
            mel_frequencies(n_mels=num_mels + 2, fmin=mel_fmin, fmax=mel_fmax)[1:-1]
        ).double()
        if self.mel_f0:
            self.register_buffer("f0_mels", mel_centers.float(), persistent=False)
            ratios = torch.arange(1 - MEL_F0_SPAN, 1 + MEL_F0_SPAN + MEL_F0_STEP / 2, MEL_F0_STEP)
            self.register_buffer("f0_ratios", ratios.float(), persistent=False)

        # Normalized vocal-core (300-4000 Hz) mel weights for robust RMS silence gating.
        vocal_mask = ((mel_centers >= VOCAL_GATE_BAND[0]) & (mel_centers <= VOCAL_GATE_BAND[1])).float()
        if vocal_mask.sum() < 1:
            vocal_mask = torch.ones_like(vocal_mask)
        self.register_buffer(
            "vocal_mel_weights", (vocal_mask / vocal_mask.sum()).view(1, -1, 1), persistent=False
        )
        bin_freqs = torch.linspace(0.0, self.sample_rate / 2.0, self.bins, dtype=torch.float32)
        self.register_buffer("bin_freqs", bin_freqs.view(1, self.bins, 1), persistent=False)

        self.contrast = BandContrast(sample_rate, hop_length, contrast_band_edges) if contrast_band_edges else None
        contrast_inputs = self.contrast.bands + 1 if self.contrast is not None else 0

        centers = band_centers(self.ref_sample_rate, band_min_hz, band_ratio)
        noise_centers = band_centers(self.ref_sample_rate, noise_band_min_hz, noise_band_ratio)
        self.bands = len(centers)
        self.noise_bands = len(noise_centers)

        to_bins_ref = band_matrix(centers, ref_n_fft, self.ref_sample_rate)
        self.register_buffer("band_bins", to_bins_ref[:, :self.bins].float().contiguous(), persistent=False)
        self.register_buffer(
            "phase_bins",
            minimum_phase_basis(to_bins_ref, ref_n_fft).imag[:, :self.bins].float().contiguous(),
            persistent=False,
        )
        self.register_buffer(
            "noise_bins",
            band_matrix(noise_centers, ref_n_fft, self.ref_sample_rate)[:, :self.bins].float().contiguous(),
            persistent=False,
        )
        self.register_buffer("mel_shortcut", interpolation_matrix(mel_centers, centers).float(), persistent=False)
        self.register_buffer("breath_shortcut", band_mean_matrix(centers, mel_centers).float(), persistent=False)
        if self.peak_shortcut:
            self.register_buffer("peak_centers", centers.float(), persistent=False)
            self.register_buffer("peak_mels", mel_centers.float(), persistent=False)

        generator = torch.Generator().manual_seed(SCATTER_SEED)
        self.register_buffer(
            "scatter_phases",
            2 * math.pi * torch.rand(int(phase_classes), generator=generator),
            persistent=False,
        )
        self.register_buffer("aligned_phases", torch.zeros(1), persistent=False)

        # Transpose-free 1D RMSConvNeXt backbone (optionally causal).
        embed_pad = 0 if self.causal else kernel_size // 2
        self._embed_kernel = int(kernel_size)
        self.embed = nn.Conv1d(num_mels + 2 + contrast_inputs, dim, kernel_size, padding=embed_pad)
        self.input_norm = RMSNorm1d(dim)
        self.blocks = nn.ModuleList(
            RMSConvNeXtBlock1d(dim, intermediate_dim, kernel_size, 1.0 / num_blocks, causal=self.causal)
            for _ in range(num_blocks)
        )
        self.output_norm = RMSNorm1d(dim)

        self.apply(self._init_weights)

        self.ddsp = NagiPriorHead(
            dim,
            centers,
            self.noise_bands,
            noise_harmonics=self.noise_harmonics,
            irregular_source=self.irregular_source,
            peak_shortcut=self.peak_shortcut,
        )
        self.refiner = Refiner2DERB(
            dim,
            self.bins,
            sample_rate,
            erb_bands=self.erb_bands,
            channels=channels,
            hidden_channels=hidden_channels,
            mult_channels=mult_channels,
            num_blocks=refiner_blocks,
            kernel_size=refiner_kernel_size,
            pool=pool,
            cond_planes=cond_planes,
            max_log_scale=max_log_scale,
            compression=compression,
            max_residual=max_residual,
            contrast_band_edges=contrast_band_edges,
            checkpoint_2d=checkpoint_2d,
            ref_sample_rate=self.ref_sample_rate,
            causal=self.causal,
        )

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def compile_blocks(self) -> None:
        for block in self.blocks:
            block.compile()
        if not self.checkpoint_2d:
            self.refiner.stem.compile()
            for block in self.refiner.blocks:
                block.compile()
            self.refiner.last.compile()

    def measure_contrast(self, audio, f0):
        """The ``contrast`` input from the audio itself ([B, 1, T] or [B, T])."""
        return known_contrast(self.contrast(audio, f0) / CONTRAST_SCALE)

    def _refine_f0(self, level, f0):
        ratio = torch.cat(
            [
                self._f0_ratio(level[..., a : a + MEL_F0_FRAMES], f0[:, a : a + MEL_F0_FRAMES])
                for a in range(0, f0.shape[-1], MEL_F0_FRAMES)
            ],
            dim=-1,
        )
        ratio = torch.where(f0 > 0, ratio, torch.ones_like(f0))
        half = MEL_F0_MEDIAN // 2
        ratio = F.pad(ratio.unsqueeze(1), (half, half), mode="replicate").squeeze(1)
        off = ratio.unfold(-1, MEL_F0_MEDIAN, 1).median(-1).values - 1
        share = ((off.abs() - MEL_F0_IGNORE) / (MEL_F0_FULL - MEL_F0_IGNORE)).clamp(0, 1)
        return f0 * (1 + share * off)

    def _f0_ratio(self, level, f0):
        mels = self.f0_mels
        harmonics = torch.arange(1, MEL_F0_HARMONICS + 1, device=f0.device, dtype=f0.dtype).view(1, 1, -1, 1)
        hz = self.f0_ratios.view(-1, 1, 1, 1) * f0.unsqueeze(0).unsqueeze(2) * harmonics
        upper = torch.searchsorted(mels, hz.clamp(mels[0], mels[-1]).contiguous()).clamp(1, len(mels) - 1)
        lower = upper - 1
        t = ((hz - mels[lower]) / (mels[upper] - mels[lower])).clamp(0, 1)
        source = level.unsqueeze(0).expand(hz.shape[0], -1, -1, -1)
        read = torch.lerp(source.gather(2, lower), source.gather(2, upper), t)
        weight = (hz < MEL_F0_TOP_HZ).to(read.dtype) / harmonics
        score = (read * weight).sum(2) / weight.sum(2).clamp(min=1e-6)
        best = score.argmax(0, keepdim=True)
        middle = best.clamp(1, len(score) - 2)
        below, at, above = (score.gather(0, middle + step) for step in (-1, 0, 1))
        offset = (0.5 * (below - above) / (below - 2 * at + above).clamp(max=-1e-6)).clamp(-0.5, 0.5)
        offset = torch.where(best == middle, offset, 0.0)
        return (self.f0_ratios[best] + offset * MEL_F0_STEP).squeeze(0)

    def _peak_levels(self, level, cf0, centre):
        return torch.cat(
            [
                self._peak_chunk(level[..., a : a + PEAK_FRAMES], cf0[:, a : a + PEAK_FRAMES], centre[..., a : a + PEAK_FRAMES])
                for a in range(0, level.shape[-1], PEAK_FRAMES)
            ],
            dim=-1,
        )

    def _peak_chunk(self, level, cf0, centre):
        f0 = cf0.clamp(min=SOURCE_F0_FLOOR).unsqueeze(1).unsqueeze(1)
        centers = self.peak_centers.view(1, -1, 1, 1)
        mels = self.peak_mels.view(1, 1, -1, 1)
        ratio = centers / f0
        weight = (ratio - ratio.floor()).squeeze(2)
        level = level.unsqueeze(1)
        peaks, found = [], []
        for harmonic in (ratio.floor().clamp(min=1), ratio.ceil().clamp(min=1)):
            near = (mels - harmonic * f0).abs() <= PEAK_REACH * f0
            found.append(near.any(2))
            peaks.append(torch.where(found[-1], level.masked_fill(~near, -torch.inf).amax(2), 0.0))
        (below, above), (has_below, has_above) = peaks, found
        peak = torch.where(
            has_below & has_above,
            below + weight * (above - below),
            torch.where(has_below, below, above),
        )
        around = (mels - centers).abs() <= 0.5 * f0
        wide = level.masked_fill(~around, -torch.inf).amax(2)
        return torch.where(has_below | has_above, peak, torch.where(around.any(2), wide, centre))

    def _sources(self, cf0, samples, target=None, start_turn=None):
        """Continuous-time band-limited pulse trains and cycle-modulated white noise.

        When ``target`` is supplied during training, locks ``turns`` onto the target's
        fundamental cycle via ``locked_turns`` and stores ``self.lock_turns``.
        """
        f0 = F.interpolate(cf0.unsqueeze(1), size=samples, mode="linear", align_corners=False).squeeze(1)
        f0 = f0.clamp(min=SOURCE_F0_FLOOR)
        increment = f0.double() / self.sample_rate
        if start_turn is None:
            start_turn = torch.zeros(f0.shape[0], 1, device=f0.device, dtype=torch.float64)
            if self.training and target is None:
                start_turn = torch.rand_like(start_turn)
        else:
            start_turn = start_turn.to(device=f0.device, dtype=torch.float64).view(f0.shape[0], 1)
        turns = torch.remainder(torch.cumsum(increment, dim=-1) + start_turn, 1.0)
        if target is not None:
            tgt_wave = target.squeeze(1) if target.ndim == 3 else target
            turns, _ = locked_turns(turns, tgt_wave, self.sample_rate)
            self.lock_turns = turns
        else:
            self.lock_turns = None
        end_turn = turns[:, -1:]

        start = self.pulse_top - self.taper_hz
        knots = None
        if self.scatter_drift > 0:
            count = math.ceil(samples * SCATTER_DRIFT_HZ / self.sample_rate) + 2
            knots = torch.randn(f0.shape[0], len(self.scatter_phases), count, device=f0.device)
        pulses = [
            chunked_pulse(turns, f0, self.aligned_phases, start, self.taper_hz, samples),
            chunked_pulse(
                turns, f0, self.scatter_phases, start, self.taper_hz, samples,
                knots=knots, drift=self.scatter_drift,
            ),
        ]
        if self.irregular_source:
            rough = roughness(f0.shape[0], samples, self.sample_rate, f0.device)
            wander = torch.exp2(ROUGHNESS_CENTS / 1200 * rough.clamp(-4.0, 4.0))
            cycles = torch.remainder(torch.cumsum(increment * wander.double(), dim=-1) + start_turn, 2.0)
            half = torch.cos(math.pi * cycles)
            warped = torch.remainder(cycles - 0.5 * ALTERNATION_PERIOD * half, 1.0)
            top_f0 = f0 * (1 + 0.5 * math.pi * ALTERNATION_PERIOD) * 2 ** (4 * ROUGHNESS_CENTS / 1200)
            gain = (1 + ALTERNATION_AMP * half.float()) * (1 + ROUGHNESS_AM * rough).clamp(min=0)
            norm = math.sqrt((1 + ALTERNATION_AMP ** 2) * (1 + ROUGHNESS_AM ** 2))
            pulses.append(
                chunked_pulse(warped, top_f0, self.aligned_phases, start, self.taper_hz, samples) * gain / norm
            )

        white = torch.randn_like(f0)
        if nagi_stft_triton is not None and white.is_cuda and self.noise_harmonics > 0:
            noises_t = nagi_stft_triton.cycle_noise(white, turns, self.noise_harmonics)
        else:
            noises = [white]
            for harmonic in range(1, self.noise_harmonics + 1):
                theta = (2 * math.pi * torch.remainder(harmonic * turns, 1.0)).float()
                noises += [white * torch.cos(theta), white * torch.sin(theta)]
            noises_t = torch.stack(noises, dim=1)
        return torch.stack(pulses, dim=1) * self.sr_gain, noises_t * self.sr_gain, end_turn

    def _to_stft(self, x, stft_frames, mode="linear"):
        offset = (self.hop_length - self.stft_hop) // 2
        return to_steps(x, stft_frames, self.stft_hop, self.hop_length, offset, mode)

    def _sub_f0_mask(self, cf0_stft: torch.Tensor, voiced_stft: torch.Tensor) -> torch.Tensor:
        """Smooth [B, F, T] mask attenuating noise/residual below 0.85 * f0 on high voiced notes."""
        if not self.use_sub_f0_mask:
            return cf0_stft.new_ones(cf0_stft.shape[0], self.bins, cf0_stft.shape[-1], dtype=torch.float32)
        f0_u = cf0_stft.float().unsqueeze(1)  # [B, 1, T]
        high_voiced = voiced_stft.float() * torch.sigmoid((f0_u - SUB_F0_MIN_HZ) / 20.0)
        cutoff = SUB_F0_RATIO * f0_u
        passband = torch.sigmoid((self.bin_freqs - cutoff) / SUB_F0_TRANSITION_HZ)
        # Blend between 1.0 (unvoiced/low F0) and passband (high voiced notes).
        return 1.0 - high_voiced * (1.0 - passband)

    def forward(self, mel, f0, contrast=None, return_aux=False, target=None, start_turn=None):
        f0 = f0.float()
        device = mel.device.type
        if self.mel_f0:
            with torch.no_grad(), torch.autocast(device, enabled=False):
                f0 = self._refine_f0(mel.float() * self.mel_std + self.mel_mean, f0)
        batch, _, frames = mel.shape
        samples = frames * self.hop_length
        stft_frames = frames * self.stft_hop_ratio
        voiced = f0 > 0
        cf0 = continuous_f0(f0)

        with torch.no_grad(), torch.autocast(device, enabled=False):
            pulses, noises, end_turn = self._sources(cf0, samples, target=target, start_turn=start_turn)
            self._last_turn = end_turn
            n_pulses = pulses.shape[1]
            sources = torch.cat((pulses, noises), dim=1)
            specs = self.stft(sources.flatten(0, 1)).view(batch, sources.shape[1], self.bins, stft_frames)
            pulse_specs = specs[:, :n_pulses]
            noise_specs = specs[:, n_pulses:]

        inputs = [
            mel,
            torch.log(cf0.clamp(min=SOURCE_F0_FLOOR) / 200.0).unsqueeze(1),
            voiced.unsqueeze(1).to(mel.dtype),
        ]
        if self.contrast is not None:
            if contrast is None:
                contrast = mel.new_zeros(batch, self.contrast.bands + 1, frames)
            inputs.append(contrast.to(mel.dtype))
        x = torch.cat(inputs, dim=1)
        if self.causal:
            x = F.pad(x, (self._embed_kernel - 1, 0))
        x = self.embed(x)
        x = self.input_norm(x)
        for block in self.blocks:
            x = block(x)
        x = self.output_norm(x)

        features_stft = self._to_stft(x, stft_frames, "cubic") if self.stft_hop_ratio > 1 else x
        tract, scatter, irregular, noise, modulation = self.ddsp(features_stft)

        with torch.autocast(device, enabled=False):
            level = mel.float() * self.mel_std + self.mel_mean
            centre_level = torch.einsum("bmt,mr->brt", level, self.mel_shortcut)
            pulse_level = self._peak_levels(level, cf0, centre_level) if self.peak_shortcut else centre_level
            noise_level = band_mean_levels(level, self.breath_shortcut)
            voiced_f = voiced.unsqueeze(1).float()
            if self.stft_hop_ratio > 1:
                pulse_level = self._to_stft(pulse_level, stft_frames, "linear")
                noise_level = self._to_stft(noise_level, stft_frames, "linear")
                voiced_stft = self._to_stft(voiced_f, stft_frames, "linear")
                cf0_stft = self._to_stft(cf0.unsqueeze(1), stft_frames, "linear").squeeze(1)
            else:
                voiced_stft = voiced_f
                cf0_stft = cf0

            log_pulse = (pulse_level + tract - UNVOICED_DROP * (1.0 - voiced_stft)).clamp(*LOG_GAIN_RANGE)
            log_noise = (noise_level + noise).clamp(*LOG_GAIN_RANGE)
            scatter_s = torch.sigmoid(scatter)

            # Grouped DDSP projection: 2 dense GEMMs instead of 6 separate einsums.
            if self.irregular_source:
                irreg_s = torch.sigmoid(irregular)
                band_stack = torch.stack((log_pulse, scatter_s, irreg_s, log_noise), dim=1)
                band_out = torch.einsum("bkrt,rf->bkft", band_stack, self.band_bins)
                log_mag_h, angle_raw, share, log_mag_n = band_out.unbind(dim=1)
            else:
                band_stack = torch.stack((log_pulse, scatter_s, log_noise), dim=1)
                band_out = torch.einsum("bkrt,rf->bkft", band_stack, self.band_bins)
                log_mag_h, angle_raw, log_mag_n = band_out.unbind(dim=1)
                share = None
            angle = 0.5 * math.pi * angle_raw

            phase_stack = torch.stack((log_pulse, log_noise), dim=1)
            phase_out = torch.einsum("bkrt,rf->bkft", phase_stack, self.phase_bins)
            phase, n_phase = phase_out.unbind(dim=1)

            base_noise = noise_specs[:, 0]
            if self.noise_harmonics > 0:
                mod = torch.tanh(modulation).view(batch, 2 * self.noise_harmonics, self.noise_bands, stft_frames)
                depth = torch.einsum("bnrt,rf->bnft", mod, self.noise_bins)
                mod_noise = base_noise + (noise_specs[:, 1:] * depth).sum(1)
            else:
                mod_noise = base_noise

            sub_mask = self._sub_f0_mask(cf0_stft, voiced_stft)
            mod_noise = mod_noise * sub_mask

            if nagi_stft_triton is not None and log_mag_h.is_cuda:
                h_spec, n_spec, prior_spec = nagi_stft_triton.ddsp_mix(
                    log_mag_h, phase, angle, share, log_mag_n, n_phase, pulse_specs, mod_noise
                )
            else:
                magnitude = torch.exp(log_mag_h)
                if self.irregular_source:
                    regular = magnitude * (1.0 - share).clamp(min=0.0).sqrt()
                    weights = torch.stack(
                        (
                            regular * torch.cos(angle),
                            regular * torch.sin(angle),
                            magnitude * share.sqrt(),
                        ),
                        dim=1,
                    )
                else:
                    weights = torch.stack((magnitude * torch.cos(angle), magnitude * torch.sin(angle)), dim=1)
                h_spec = (pulse_specs * torch.polar(weights, phase.unsqueeze(1))).sum(1)
                n_mag = torch.exp(log_mag_n)
                n_spec = mod_noise * torch.polar(n_mag, n_phase)
                prior_spec = h_spec + n_spec

        contrast_stft = None
        if self.contrast is not None:
            if contrast is None:
                contrast = mel.new_zeros(batch, self.contrast.bands + 1, frames)
            contrast_stft = self._to_stft(contrast.float(), stft_frames, "linear") if self.stft_hop_ratio > 1 else contrast

        refined_spec = self.refiner(
            h_spec, n_spec, prior_spec, features_stft, cf0_stft, voiced_stft, sub_mask, contrast_stft
        )

        with torch.autocast(device, enabled=False):
            # Vocal-band (300-4000 Hz) RMS energy gate in log-mel domain.
            vocal_energy = (level * self.vocal_mel_weights).sum(dim=1, keepdim=True)
            sil_frame = torch.sigmoid(
                (vocal_energy - self.silence_thresh_log) / self.silence_slope_log
            )
            sil_sr = F.interpolate(sil_frame, size=samples, mode="linear", align_corners=False)
            audio = self.stft.inverse(refined_spec.real, refined_spec.imag) * sil_sr
            if return_aux:
                ddsp_audio = self.stft.inverse(prior_spec.real, prior_spec.imag) * sil_sr
                aux = {"ddsp": ddsp_audio}
                if target is not None:
                    aux["harmonic"] = self.stft.inverse(h_spec.real, h_spec.imag) * sil_sr
                return audio, aux
        return audio
