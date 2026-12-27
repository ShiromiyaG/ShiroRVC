"""Nagi-STFT: Nagi 2's zero-aliasing continuous-time DDSP prior refined by a
compact, frequency-pooled 2D ConvNeXt in the complex STFT domain.

The continuous-time sources (aligned, scattered with drifting phases, and
optional irregular pulse trains plus glottal-cycle modulated white noise) are
synthesized with ``float64`` phase accumulation so harmonic phase coherence is
consistent across both frequency and time before any neural layer sees them.
Their STFTs are shaped with minimum-phase band envelopes predicted at the STFT
hop rate (typically half the mel hop) by ``NagiPriorHead``. ``Refiner2D`` then
applies a bounded multiplicative gain, a smooth unit-complex phase rotation
(centered at ``1 + 0j`` with no wrap discontinuity), and an additive complex
residual for transients, sibilance, and fine timbre.
"""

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
    ConvNeXtBlock,
    band_centers,
    band_matrix,
    continuous_f0,
    interpolation_matrix,
    known_contrast,
    minimum_phase_basis,
    to_steps,
)
from rvc.rectified.nagi_rf import RMSNorm2d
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

try:
    from rvc.rectified import nagi_stft_triton
except ImportError:
    nagi_stft_triton = None

#: ``architecture`` of a Nagi-STFT rectified vocoder export, and of its runs.
ARCHITECTURE = "nagi_stft"


class NagiPriorHead(nn.Module):
    """Per-STFT-frame DDSP control head for ``NagiSTFT``.

    Predicts band log-gain corrections, scattered/irregular power shares, and
    glottal-cycle noise modulation weights from the upsampled 1D features.
    Exposes ``bands`` so the trainer summary panel can report the prior width.
    """

    def __init__(self, dim, centers, noise_bands, noise_harmonics=2,
                 irregular_source=True, peak_shortcut=True):
        super().__init__()
        self.bands = len(centers)
        self.noise_bands = int(noise_bands)
        self.noise_harmonics = int(noise_harmonics)
        self.irregular_source = bool(irregular_source)
        self.splits = [
            self.bands,
            self.bands,
            self.bands if self.irregular_source else 0,
            self.bands,
            2 * self.noise_harmonics * self.noise_bands,
        ]
        self.proj = nn.Linear(int(dim), sum(self.splits))
        with torch.no_grad():
            nn.init.trunc_normal_(self.proj.weight, std=0.02)
            tract, scatter, irregular, noise, modulation = self.proj.bias.split(self.splits)
            tract.fill_(PULSE_GAIN_BIAS + (PEAK_SHORTCUT_OFFSET if peak_shortcut else 0.0))
            ramp = ((centers - SCATTER_HZ[0]) / (SCATTER_HZ[1] - SCATTER_HZ[0])).clamp(0, 1).float()
            scatter.copy_(SCATTER_INIT_LOGIT * (2 * ramp - 1))
            if self.irregular_source:
                irregular.fill_(IRREGULAR_INIT_LOGIT)
            noise.fill_(NOISE_GAIN_BIAS)
            modulation.zero_()

    def forward(self, features_stft):
        """[B, dim, T_stft] -> ``(tract, scatter, irregular, noise, modulation)`` in FP32."""
        raw = self.proj(features_stft.transpose(1, 2)).transpose(1, 2).float()
        tract, scatter, irregular, noise, modulation = raw.split(self.splits, dim=1)
        return tract, scatter, (irregular if self.irregular_source else None), noise, modulation


class SeparableConvNeXtBlock2d(nn.Module):
    """Depthwise-separable 2D ConvNeXt block with fast RMSNorm2d."""

    def __init__(self, channels, mult_channels, kernel_size, layer_scale):
        super().__init__()
        kf, kt = tuple(kernel_size)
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
            padding=(0, kt // 2),
            groups=channels,
            bias=False,
            padding_mode="reflect",
        )
        self.norm = RMSNorm2d(channels)
        self.pwconv1 = nn.Conv2d(channels, channels * mult_channels, 1)
        self.pwconv2 = nn.Conv2d(channels * mult_channels, channels, 1)
        self.gamma = nn.Parameter(layer_scale * torch.ones(1, channels, 1, 1))

    def forward(self, x):
        if (
            nagi_stft_triton is not None
            and x.is_cuda
            and x.shape[2] > self.dwconv_f.kernel_size[0] // 2
            and x.shape[3] > self.dwconv_t.kernel_size[1] // 2
        ):
            h = nagi_stft_triton.dwconv_f_reflect(x, self.dwconv_f.weight)
            h = nagi_stft_triton.dwconv_t_reflect(h, self.dwconv_t.weight)
            y = self.pwconv2(F.gelu(self.pwconv1(self.norm(h))))
            return nagi_stft_triton.residual_scale(x, y, self.gamma)
        h = self.dwconv_t(self.dwconv_f(x))
        return x + self.gamma * self.pwconv2(F.gelu(self.pwconv1(self.norm(h))))


class Refiner2D(nn.Module):
    """2-level frequency-pooled separable ConvNeXt2D complex spectrogram refiner.

    Reads compressed harmonic and noise prior STFTs, the log magnitude of their
    sum, band-projected 1D conditioning planes, fixed linear/log frequency
    coordinates, and optional harmonic band-contrast planes. Outputs a bounded
    log-gain scale, a unit-complex phase rotation centered at ``1 + 0j``, and a
    magnitude-anchored complex residual for transients, sibilance, and timbre.
    """

    def __init__(self, dim, bins, sample_rate, band_bins, channels=24, mult_channels=2,
                 num_blocks=6, kernel_size=(13, 7), pool=2, cond_planes=4,
                 max_log_scale=4.0, compression=0.3, max_residual=1.0,
                 contrast_band_edges=None, checkpoint_2d=False, ref_sample_rate=None,
                 hidden_channels=None):
        super().__init__()
        self.bins = int(bins)
        self.pool = int(pool)
        self.cond_planes = int(cond_planes)
        self.bands = int(band_bins.shape[0])
        self.max_log_scale = float(max_log_scale)
        self.compression = float(compression)
        self.max_residual = float(max_residual)
        self.checkpoint_2d = bool(checkpoint_2d)

        self.register_buffer("band_bins", band_bins.float().contiguous(), persistent=False)
        nyquist = float(sample_rate) / 2.0
        ref_nyquist = float(ref_sample_rate or sample_rate) / 2.0
        freqs = torch.linspace(0.0, nyquist, self.bins, dtype=torch.float32)
        f_lin = (freqs / ref_nyquist) * 2.0 - 1.0
        f_log = (torch.log1p(freqs / 200.0) / math.log1p(ref_nyquist / 200.0)) * 2.0 - 1.0
        self.register_buffer("freq_coords", torch.stack((f_lin, f_log), dim=0).view(1, 2, self.bins, 1), persistent=False)

        # H (re, im) + N (re, im) + log|prior| + cond_planes + freq_coords (2) (+ optional contrast & known)
        planes = 5 + self.cond_planes + 2
        self.contrast_bands = 0
        if contrast_band_edges:
            edge_freqs = torch.linspace(0, sample_rate / 2, self.bins)
            edges = torch.tensor([float(hz) for hz in contrast_band_edges])
            members = F.one_hot(torch.bucketize(edge_freqs, edges), len(edges) + 1).T.float()
            self.register_buffer("contrast_members", members, persistent=False)
            self.contrast_bands = len(edges) + 1
            planes += 2

        self.cond_proj = nn.Conv1d(int(dim), self.cond_planes * self.bands, 1)
        self.input_proj = nn.Conv2d(planes, int(channels), 1, bias=False)
        self.input_norm = RMSNorm2d(int(channels))

        scale = 1.0 / (num_blocks + 2)
        self.stem = SeparableConvNeXtBlock2d(int(channels), mult_channels, kernel_size, scale)
        if self.pool > 1:
            hidden = int(hidden_channels) if hidden_channels is not None else int(channels) * self.pool
            self.hidden_channels = hidden
            self.down = nn.Conv2d(int(channels), hidden, (self.pool, 1), stride=(self.pool, 1))
            self.blocks = nn.ModuleList(
                SeparableConvNeXtBlock2d(hidden, mult_channels, kernel_size, scale) for _ in range(num_blocks)
            )
            self.up = nn.Conv2d(hidden, int(channels) * self.pool, 1)
        else:
            self.hidden_channels = int(channels)
            self.down = None
            self.blocks = nn.ModuleList(
                SeparableConvNeXtBlock2d(int(channels), mult_channels, kernel_size, scale) for _ in range(num_blocks)
            )
            self.up = None
        self.last = SeparableConvNeXtBlock2d(int(channels), mult_channels, kernel_size, scale)
        self.output_norm = RMSNorm2d(int(channels))
        self.output_proj = nn.Conv2d(int(channels), 5, 1)

        with torch.no_grad():
            self.output_proj.weight.mul_(0.01)
            self.output_proj.bias.zero_()

    def forward(self, h_spec, n_spec, prior_spec, features_stft, contrast_stft=None):
        batch, _, frames = prior_spec.shape
        device = prior_spec.device.type
        with torch.autocast(device, enabled=False):
            h_spec = h_spec.to(torch.complex64)
            n_spec = n_spec.to(torch.complex64)
            prior_spec = prior_spec.to(torch.complex64)
            cond_band = self.cond_proj(features_stft.float()).view(batch, self.cond_planes, self.bands, frames)
            cond = torch.einsum("bcrt,rf->bcft", cond_band, self.band_bins)
            coords = self.freq_coords.expand(batch, -1, -1, frames)
            if nagi_stft_triton is not None and prior_spec.is_cuda:
                spec_planes = nagi_stft_triton.refiner_input_planes(h_spec, n_spec, prior_spec, self.compression)
                planes = [spec_planes, cond, coords]
            else:
                h_in = h_spec * h_spec.abs().clamp(min=1e-7).pow(self.compression - 1.0)
                n_in = n_spec * n_spec.abs().clamp(min=1e-7).pow(self.compression - 1.0)
                log_mag = torch.log(prior_spec.abs().clamp(min=1e-5))
                planes = [
                    h_in.real.unsqueeze(1),
                    h_in.imag.unsqueeze(1),
                    n_in.real.unsqueeze(1),
                    n_in.imag.unsqueeze(1),
                    log_mag.unsqueeze(1),
                    cond,
                    coords,
                ]
            if self.contrast_bands:
                if contrast_stft is None:
                    contrast_stft = cond.new_zeros(batch, self.contrast_bands + 1, frames)
                else:
                    contrast_stft = contrast_stft.float()
                spread = torch.einsum("bnt,nf->bft", contrast_stft[:, :self.contrast_bands], self.contrast_members)
                known = contrast_stft[:, self.contrast_bands:].unsqueeze(2).expand(-1, -1, self.bins, -1)
                planes += [spread.unsqueeze(1), known]
            x = self.input_proj(torch.cat(planes, dim=1))

        x = self.input_norm(x)
        x = self.stem(x)
        if self.pool > 1:
            rows = -(-self.bins // self.pool)
            pad_f = rows * self.pool - self.bins
            low = self.down(F.pad(x, (0, 0, 0, pad_f)) if pad_f else x)
            for block in self.blocks:
                if self.checkpoint_2d and self.training:
                    low = grad_checkpoint(block, low, use_reentrant=False)
                else:
                    low = block(low)
            up = self.up(low).unflatten(1, (-1, self.pool)).transpose(2, 3).flatten(2, 3)
            x = x + up[:, :, :self.bins]
        else:
            for block in self.blocks:
                if self.checkpoint_2d and self.training:
                    x = grad_checkpoint(block, x, use_reentrant=False)
                else:
                    x = block(x)
        x = self.last(x)
        x = self.output_norm(x)

        with torch.autocast(device, enabled=False):
            out = self.output_proj(x.float())
            if nagi_stft_triton is not None and out.is_cuda:
                return nagi_stft_triton.refiner_output(prior_spec, out, self.max_log_scale, self.max_residual)
            log_scale = self.max_log_scale * torch.tanh(out[:, 0])
            rot_re = 1.0 + out[:, 1]
            rot_im = out[:, 2]
            rot_norm = torch.hypot(rot_re, rot_im).clamp(min=1e-6)
            rotation = torch.complex(rot_re / rot_norm, rot_im / rot_norm)
            res_scale = (prior_spec.abs() + 1e-4) * self.max_residual
            residual = torch.complex(res_scale * torch.tanh(out[:, 3]), res_scale * torch.tanh(out[:, 4]))
            return prior_spec * torch.exp(log_scale) * rotation + residual


class NagiSTFT(nn.Module):
    """Normalised log mel [B, n_mels, T], f0 [B, T] (0 unvoiced) and, with
    ``contrast_band_edges``, optionally ``measure_contrast``'s [B, bands + 1, T]
    -> [B, 1, T * hop_length].

    With ``return_aux=True``, also returns ``{"ddsp": ddsp_audio}`` so the
    trainer can supervise the DDSP prior directly (``c_ddsp`` / ``c_ddsp_guard``).
    """

    def __init__(
        self,
        sample_rate,
        num_mels,
        hop_length,
        dim=256,
        intermediate_dim=768,
        num_blocks=6,
        kernel_size=7,
        stft_hop_ratio=2,
        n_fft=None,
        band_min_hz=100.0,
        band_ratio=0.04,
        noise_band_min_hz=300.0,
        noise_band_ratio=0.08,
        noise_harmonics=2,
        top_margin_hz=1000.0,
        taper_hz=1000.0,
        phase_classes=32,
        scatter_drift=1.0,
        irregular_source=True,
        peak_shortcut=True,
        mel_f0=True,
        channels=24,
        mult_channels=2,
        refiner_blocks=6,
        refiner_kernel_size=(13, 7),
        pool=2,
        cond_planes=4,
        max_log_scale=4.0,
        compression=0.3,
        max_residual=1.0,
        silence_thresh_log=-9.0,
        silence_slope_log=0.5,
        checkpoint_2d=False,
        contrast_band_edges=None,
        mel_fmin=0.0,
        mel_fmax=None,
        mel_mean=0.0,
        mel_std=1.0,
        ref_sample_rate=None,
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
        self.pulse_top = self.sample_rate / 2 - float(top_margin_hz)
        self.scatter_drift = float(scatter_drift)
        self.irregular_source = bool(irregular_source)
        self.peak_shortcut = bool(peak_shortcut)
        self.mel_f0 = bool(mel_f0)
        self.mel_mean = float(mel_mean)
        self.mel_std = float(mel_std)
        self.silence_thresh_log = float(silence_thresh_log)
        self.silence_slope_log = float(silence_slope_log)
        self.channels = int(channels)
        self.pool = int(pool)
        self.checkpoint_2d = bool(checkpoint_2d)

        self.stft = STFT(self.n_fft, self.stft_hop)

        mel_fmax = mel_fmax or (self.ref_sample_rate / 2.0)
        mel_centers = torch.from_numpy(
            mel_frequencies(n_mels=num_mels + 2, fmin=mel_fmin, fmax=mel_fmax)[1:-1]
        ).double()
        if self.mel_f0:
            self.register_buffer("f0_mels", mel_centers.float(), persistent=False)
            ratios = torch.arange(1 - MEL_F0_SPAN, 1 + MEL_F0_SPAN + MEL_F0_STEP / 2, MEL_F0_STEP)
            self.register_buffer("f0_ratios", ratios.float(), persistent=False)

        self.contrast = BandContrast(sample_rate, hop_length, contrast_band_edges) if contrast_band_edges else None
        contrast_inputs = self.contrast.bands + 1 if self.contrast is not None else 0

        centers = band_centers(self.ref_sample_rate, band_min_hz, band_ratio)
        noise_centers = band_centers(self.ref_sample_rate, noise_band_min_hz, noise_band_ratio)
        self.bands = len(centers)
        self.noise_bands = len(noise_centers)

        to_bins_ref = band_matrix(centers, ref_n_fft, self.ref_sample_rate)
        self.register_buffer("band_bins", to_bins_ref[:, :self.bins].float().contiguous(), persistent=False)
        self.register_buffer("phase_bins", minimum_phase_basis(to_bins_ref, ref_n_fft).imag[:, :self.bins].float().contiguous(), persistent=False)
        self.register_buffer("noise_bins", band_matrix(noise_centers, ref_n_fft, self.ref_sample_rate)[:, :self.bins].float().contiguous(),
                             persistent=False)
        self.register_buffer("mel_shortcut", interpolation_matrix(mel_centers, centers).float(), persistent=False)
        self.register_buffer("breath_shortcut", band_mean_matrix(centers, mel_centers).float(), persistent=False)
        if self.peak_shortcut:
            self.register_buffer("peak_centers", centers.float(), persistent=False)
            self.register_buffer("peak_mels", mel_centers.float(), persistent=False)

        generator = torch.Generator().manual_seed(SCATTER_SEED)
        self.register_buffer("scatter_phases", 2 * math.pi * torch.rand(int(phase_classes), generator=generator),
                             persistent=False)
        self.register_buffer("aligned_phases", torch.zeros(1), persistent=False)

        # 1D frame-rate ConvNeXt backbone.
        self.embed = nn.Conv1d(num_mels + 2 + contrast_inputs, dim, kernel_size, padding=kernel_size // 2)
        self.input_norm = nn.LayerNorm(dim, eps=1e-6)
        self.blocks = nn.ModuleList(
            ConvNeXtBlock(dim, intermediate_dim, kernel_size, 1 / num_blocks) for _ in range(num_blocks)
        )
        self.output_norm = nn.LayerNorm(dim, eps=1e-6)

        self.apply(self._init_weights)

        # Prior head and 2D complex spectrogram refiner (own initialization).
        self.ddsp = NagiPriorHead(
            dim, centers, self.noise_bands,
            noise_harmonics=self.noise_harmonics,
            irregular_source=self.irregular_source,
            peak_shortcut=self.peak_shortcut,
        )
        self.refiner = Refiner2D(
            dim, self.bins, sample_rate,
            band_bins=self.band_bins,
            channels=channels, mult_channels=mult_channels,
            num_blocks=refiner_blocks, kernel_size=refiner_kernel_size,
            pool=pool, cond_planes=cond_planes,
            max_log_scale=max_log_scale,
            compression=compression,
            max_residual=max_residual,
            contrast_band_edges=contrast_band_edges,
            checkpoint_2d=checkpoint_2d,
            ref_sample_rate=self.ref_sample_rate,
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
        """Move ``f0`` clearly off the mel's harmonic comb back onto it."""
        ratio = torch.cat([
            self._f0_ratio(level[..., a:a + MEL_F0_FRAMES], f0[:, a:a + MEL_F0_FRAMES])
            for a in range(0, f0.shape[-1], MEL_F0_FRAMES)
        ], dim=-1)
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
        return torch.cat([
            self._peak_chunk(level[..., a:a + PEAK_FRAMES], cf0[:, a:a + PEAK_FRAMES], centre[..., a:a + PEAK_FRAMES])
            for a in range(0, level.shape[-1], PEAK_FRAMES)
        ], dim=-1)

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
        peak = torch.where(has_below & has_above, below + weight * (above - below),
                           torch.where(has_below, below, above))
        around = (mels - centers).abs() <= 0.5 * f0
        wide = level.masked_fill(~around, -torch.inf).amax(2)
        return torch.where(has_below | has_above, peak, torch.where(around.any(2), wide, centre))

    def _sources(self, cf0, samples):
        """Continuous-time band-limited pulse trains and cycle-modulated white noise."""
        f0 = F.interpolate(cf0.unsqueeze(1), size=samples, mode="linear", align_corners=False).squeeze(1)
        f0 = f0.clamp(min=SOURCE_F0_FLOOR)
        increment = f0.double() / self.sample_rate
        start_turn = torch.zeros(f0.shape[0], 1, device=f0.device, dtype=torch.float64)
        if self.training:
            start_turn = torch.rand_like(start_turn)
        turns = torch.remainder(torch.cumsum(increment, dim=-1) + start_turn, 1.0)
        start = self.pulse_top - self.taper_hz
        knots = None
        if self.scatter_drift > 0:
            count = math.ceil(samples * SCATTER_DRIFT_HZ / self.sample_rate) + 2
            knots = torch.randn(f0.shape[0], len(self.scatter_phases), count, device=f0.device)
        pulses = [
            chunked_pulse(turns, f0, self.aligned_phases, start, self.taper_hz, samples),
            chunked_pulse(turns, f0, self.scatter_phases, start, self.taper_hz, samples,
                          knots=knots, drift=self.scatter_drift),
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
        if nagi_stft_triton is not None and white.is_cuda:
            noises_t = nagi_stft_triton.cycle_noise(white, turns, self.noise_harmonics)
        else:
            noises = [white]
            for harmonic in range(1, self.noise_harmonics + 1):
                theta = (2 * math.pi * torch.remainder(harmonic * turns, 1.0)).float()
                noises += [white * torch.cos(theta), white * torch.sin(theta)]
            noises_t = torch.stack(noises, dim=1)
        return torch.stack(pulses, dim=1) * self.sr_gain, noises_t * self.sr_gain

    def _to_stft(self, x, stft_frames, mode="linear"):
        offset = (self.hop_length - self.stft_hop) // 2
        return to_steps(x, stft_frames, self.stft_hop, self.hop_length, offset, mode)

    def forward(self, mel, f0, contrast=None, return_aux=False):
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
            pulses, noises = self._sources(cf0, samples)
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
        x = self.embed(torch.cat(inputs, dim=1))
        x = self.input_norm(x.transpose(1, 2)).transpose(1, 2)
        for block in self.blocks:
            x = block(x)
        x = self.output_norm(x.transpose(1, 2)).transpose(1, 2)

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
            else:
                voiced_stft = voiced_f

            log_pulse = (pulse_level + tract - UNVOICED_DROP * (1 - voiced_stft)).clamp(*LOG_GAIN_RANGE)
            log_mag_h = torch.einsum("brt,rf->bft", log_pulse, self.band_bins)
            phase = torch.einsum("brt,rf->bft", log_pulse, self.phase_bins)
            angle = 0.5 * math.pi * torch.einsum("brt,rf->bft", torch.sigmoid(scatter), self.band_bins)
            share = (
                torch.einsum("brt,rf->bft", torch.sigmoid(irregular), self.band_bins)
                if self.irregular_source
                else None
            )

            log_noise = (noise_level + noise).clamp(*LOG_GAIN_RANGE)
            log_mag_n = torch.einsum("brt,rf->bft", log_noise, self.band_bins)
            n_phase = torch.einsum("brt,rf->bft", log_noise, self.phase_bins)
            base_noise = noise_specs[:, 0]
            if self.noise_harmonics > 0:
                mod = torch.tanh(modulation).view(batch, 2 * self.noise_harmonics, self.noise_bands, stft_frames)
                depth = torch.einsum("bnrt,rf->bnft", mod, self.noise_bins)
                mod_noise = base_noise + (noise_specs[:, 1:] * depth).sum(1)
            else:
                mod_noise = base_noise

            if nagi_stft_triton is not None and log_mag_h.is_cuda:
                h_spec, n_spec, prior_spec = nagi_stft_triton.ddsp_mix(
                    log_mag_h, phase, angle, share, log_mag_n, n_phase, pulse_specs, mod_noise
                )
            else:
                magnitude = torch.exp(log_mag_h)
                if self.irregular_source:
                    regular = magnitude * (1 - share).clamp(min=0).sqrt()
                    weights = torch.stack((
                        regular * torch.cos(angle),
                        regular * torch.sin(angle),
                        magnitude * share.sqrt(),
                    ), dim=1)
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

        refined_spec = self.refiner(h_spec, n_spec, prior_spec, features_stft, contrast_stft)
        with torch.autocast(device, enabled=False):
            sil_frame = torch.sigmoid(
                (level.amax(dim=1, keepdim=True) - self.silence_thresh_log) / self.silence_slope_log
            )
            sil_sr = F.interpolate(sil_frame, size=samples, mode="linear", align_corners=False)
            audio = self.stft.inverse(refined_spec.real, refined_spec.imag) * sil_sr
            if return_aux:
                ddsp_audio = self.stft.inverse(prior_spec.real, prior_spec.imag) * sil_sr
                return audio, {"ddsp": ddsp_audio}
        return audio
