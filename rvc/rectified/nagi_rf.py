"""Nagi-RF: a Rectified Flow + AlphaFlow MeanFlow + GAN vocoder operating in
the compressed complex STFT domain, conditioned on mel features and raw
zero-aliasing band-limited excitation from Nagi (no DDSP filter bottleneck,
no ``locked_turns``).

During training:
- Pure Gaussian noise ``x0`` is transported linearly toward the compressed
  complex target STFT ``x1`` (``|X|^p * exp(j*angle(X)) / spec_scale``).
- The velocity field ``VelocityNet2D`` reads ``x_t``, the timestep ``t``, the
  MeanFlow step ``span``, the upsampled 1D mel features, the compressed STFTs
  of the band-limited pulse trains (aligned, scattered with drifting phases,
  and optional irregular), and optional band contrast planes.
- A share of each batch trains the MeanFlow average velocity using
  AlphaFlow's objective (``adaptive_weight`` + cosine-annealed ``alpha`` from
  ``1.0`` down to ``alpha_min``), enabling 1-2 step sampling without losing
  multi-step accuracy.
- Optional Stage 2 GAN fine-tuning runs a differentiable ``rf_gan_steps``-step
  MeanFlow sample through MPD/MRD discriminators while keeping the flow loss
  as an anchor.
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
    continuous_f0,
    known_contrast,
    to_steps,
)
from rvc.rectified.flow.layers import timestep_embedding
from rvc.rectified.flow.model import adaptive_weight
from rvc.rectified.nagi import (
    MEL_F0_FRAMES,
    MEL_F0_FULL,
    MEL_F0_HARMONICS,
    MEL_F0_IGNORE,
    MEL_F0_MEDIAN,
    MEL_F0_SPAN,
    MEL_F0_STEP,
    MEL_F0_TOP_HZ,
    SCATTER_DRIFT_HZ,
    SCATTER_SEED,
    chunked_pulse,
)
from rvc.rectified.nagi2 import (
    ALTERNATION_AMP,
    ALTERNATION_PERIOD,
    ROUGHNESS_AM,
    ROUGHNESS_CENTS,
    roughness,
)

try:
    from rvc.rectified import nagi_stft_triton
except ImportError:
    nagi_stft_triton = None

#: ``architecture`` of a Nagi-RF rectified vocoder export, and of its runs.
ARCHITECTURE = "nagi_rf"
#: Share of MeanFlow items trained at ``span = 0`` (boundary condition).
BOUNDARY_SHARE = 0.25
#: Lower clamp on AlphaFlow's ``alpha`` to keep division well-conditioned.
MIN_ALPHA = 1e-4


def mean_flow_alpha(progress: float, share: float, alpha_min: float) -> float:
    """AlphaFlow schedule: cosine from ``1.0`` down to ``alpha_min`` by
    ``share`` of training ``progress``, then held at ``alpha_min``."""
    alpha_min = max(MIN_ALPHA, float(alpha_min))
    if share <= 0.0 or progress >= share:
        return alpha_min
    eased = max(0.0, min(1.0, progress / share))
    return alpha_min + (1.0 - alpha_min) * 0.5 * (1.0 + math.cos(math.pi * eased))


class RMSNorm2d(nn.Module):
    """Fast per-channel RMSNorm over ``dim=1`` (avoids global 3-axis reductions)."""

    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(channels))

    def forward(self, x):
        if nagi_stft_triton is not None and x.is_cuda and x.shape[1] <= 64:
            return nagi_stft_triton.rmsnorm2d(x, self.gamma, self.eps)
        xf = x.float()
        rms = xf.square().mean(dim=1, keepdim=True).add(self.eps).rsqrt()
        return (xf * rms * self.gamma.view(1, -1, 1, 1)).to(x.dtype)


class AdaConvNeXtBlock2d(nn.Module):
    """Separable 2D ConvNeXt block modulated by a time/span embedding via AdaLN."""

    def __init__(self, channels, mult_channels, kernel_size, time_dim, layer_scale):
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
        self.mod = nn.Linear(time_dim, 2 * channels)
        nn.init.zeros_(self.mod.weight)
        nn.init.zeros_(self.mod.bias)
        self.pwconv1 = nn.Conv2d(channels, channels * mult_channels, 1)
        self.pwconv2 = nn.Conv2d(channels * mult_channels, channels, 1)
        self.gamma = nn.Parameter(layer_scale * torch.ones(1, channels, 1, 1))

    def forward(self, x, t_emb):
        y = self.norm(self.dwconv_t(self.dwconv_f(x)))
        shift, scale = self.mod(t_emb).chunk(2, dim=-1)
        y = y + y * scale[:, :, None, None] + shift[:, :, None, None]
        y = self.pwconv2(F.gelu(self.pwconv1(y)))
        return x + self.gamma * y


class VelocityNet2D(nn.Module):
    """2-level frequency-pooled AdaLN ConvNeXt2D velocity field."""

    def __init__(
        self,
        dim,
        bins,
        sample_rate,
        exc_planes,
        channels=24,
        mult_channels=2,
        num_blocks=8,
        kernel_size=(13, 7),
        pool=2,
        hidden_channels=48,
        cond_planes=2,
        time_dim=128,
        time_scale=1.0,
        contrast_band_edges=None,
        checkpoint_2d=False,
    ):
        super().__init__()
        self.bins = int(bins)
        self.pool = int(pool)
        self.cond_planes = int(cond_planes)
        self.time_dim = int(time_dim)
        self.time_scale = float(time_scale)
        self.checkpoint_2d = bool(checkpoint_2d)

        # x_t (2) + excitation STFT planes + cond_planes (+ optional contrast & known)
        in_planes = 2 + int(exc_planes) + self.cond_planes
        self.contrast_bands = 0
        if contrast_band_edges:
            freqs = torch.linspace(0, sample_rate / 2, self.bins)
            edges = torch.tensor([float(hz) for hz in contrast_band_edges])
            members = F.one_hot(torch.bucketize(freqs, edges), len(edges) + 1).T.float()
            self.register_buffer("contrast_members", members, persistent=False)
            self.contrast_bands = len(edges) + 1
            in_planes += 2

        self.cond_proj = nn.Conv1d(int(dim), self.cond_planes * self.bins, 1)

        self.time_mlp = nn.Sequential(
            nn.Linear(self.time_dim, self.time_dim),
            nn.SiLU(),
            nn.Linear(self.time_dim, self.time_dim),
        )
        self.span_mlp = nn.Sequential(
            nn.Linear(self.time_dim, self.time_dim),
            nn.SiLU(),
            nn.Linear(self.time_dim, self.time_dim),
        )
        # Zero-init final span projection so span=0 adds exactly nothing.
        nn.init.zeros_(self.span_mlp[-1].weight)
        nn.init.zeros_(self.span_mlp[-1].bias)

        self.input_proj = nn.Conv2d(in_planes, int(channels), 1, bias=False)
        self.input_norm = RMSNorm2d(int(channels))

        scale = 1.0 / (num_blocks + 2)
        self.stem = AdaConvNeXtBlock2d(int(channels), mult_channels, kernel_size, self.time_dim, scale)
        if self.pool > 1:
            hidden = int(hidden_channels or int(channels) * self.pool)
            self.down = nn.Conv2d(int(channels), hidden, (self.pool, 1), stride=(self.pool, 1))
            self.blocks = nn.ModuleList(
                AdaConvNeXtBlock2d(hidden, mult_channels, kernel_size, self.time_dim, scale)
                for _ in range(num_blocks)
            )
            self.up = nn.Conv2d(hidden, int(channels) * self.pool, 1)
        else:
            self.down = None
            self.blocks = nn.ModuleList(
                AdaConvNeXtBlock2d(int(channels), mult_channels, kernel_size, self.time_dim, scale)
                for _ in range(num_blocks)
            )
            self.up = None
        self.last = AdaConvNeXtBlock2d(int(channels), mult_channels, kernel_size, self.time_dim, scale)
        self.output_norm = RMSNorm2d(int(channels))
        self.output_proj = nn.Conv2d(int(channels), 2, 1)

    def prepare_cond(self, exc_planes, features_stft, contrast_stft=None):
        """Build static conditioning planes [B, C_cond, bins, T_stft] once per batch."""
        batch, _, frames = features_stft.shape
        device = features_stft.device.type
        with torch.autocast(device, enabled=False):
            exc = exc_planes.float()
            exc = exc * exc.square().mean(dim=(2, 3), keepdim=True).clamp(min=1e-6).rsqrt()
            cond = self.cond_proj(features_stft.float()).view(batch, self.cond_planes, self.bins, frames)
            planes = [exc, cond]
            if self.contrast_bands:
                if contrast_stft is None:
                    contrast_stft = cond.new_zeros(batch, self.contrast_bands + 1, frames)
                else:
                    contrast_stft = contrast_stft.float()
                spread = torch.einsum("bnt,nf->bft", contrast_stft[:, :self.contrast_bands], self.contrast_members)
                known = contrast_stft[:, self.contrast_bands:].unsqueeze(2).expand(-1, -1, self.bins, -1)
                planes += [spread.unsqueeze(1), known]
            return torch.cat(planes, dim=1)

    def forward(self, x_t, t, span, cond_planes):
        """Predict velocity [B, 2, bins, T_stft] at time ``t`` [B] and ``span`` [B]."""
        device = x_t.device.type
        t_emb = self.time_mlp(timestep_embedding(t, self.time_dim, self.time_scale))
        if span is not None:
            t_emb = t_emb + self.span_mlp(timestep_embedding(span, self.time_dim, self.time_scale))
        with torch.autocast(device, enabled=False):
            x = self.input_proj(torch.cat((x_t.float(), cond_planes.float()), dim=1))
        x = self.input_norm(x)
        x = self.stem(x, t_emb)
        if self.pool > 1:
            rows = -(-self.bins // self.pool)
            pad_f = rows * self.pool - self.bins
            low = self.down(F.pad(x, (0, 0, 0, pad_f)) if pad_f else x)
            for block in self.blocks:
                if self.checkpoint_2d and self.training:
                    low = grad_checkpoint(block, low, t_emb, use_reentrant=False)
                else:
                    low = block(low, t_emb)
            up = self.up(low).unflatten(1, (-1, self.pool)).transpose(2, 3).flatten(2, 3)
            x = x + up[:, :, :self.bins]
        else:
            for block in self.blocks:
                if self.checkpoint_2d and self.training:
                    x = grad_checkpoint(block, x, t_emb, use_reentrant=False)
                else:
                    x = block(x, t_emb)
        x = self.last(x, t_emb)
        x = self.output_norm(x)
        with torch.autocast(device, enabled=False):
            return self.output_proj(x.float())


class NagiRF(nn.Module):
    """Normalised log mel [B, n_mels, T], f0 [B, T] (0 unvoiced) and optional
    ``contrast`` -> [B, 1, T * hop_length].

    During training, passing ``rf_target`` [B, 1, T * hop_length] runs the
    Rectified Flow + AlphaFlow MeanFlow step inside ``forward`` (so DDP stays
    synchronized) and returns ``(audio, {"loss_rf": ..., "rf_diag": ..., ...})``.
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
        compression=0.3,
        spec_scale=0.5,
        top_margin_hz=1000.0,
        taper_hz=1000.0,
        phase_classes=32,
        scatter_drift=1.0,
        irregular_source=True,
        mel_f0=True,
        channels=24,
        mult_channels=2,
        velocity_blocks=8,
        velocity_kernel_size=(13, 7),
        pool=2,
        hidden_channels=48,
        cond_planes=2,
        time_dim=128,
        time_scale=1.0,
        sample_steps=2,
        checkpoint_2d=False,
        contrast_band_edges=None,
        mel_fmin=0.0,
        mel_fmax=None,
        mel_mean=0.0,
        mel_std=1.0,
    ):
        super().__init__()
        if hop_length % stft_hop_ratio:
            raise ValueError(f"stft_hop_ratio {stft_hop_ratio} must divide hop_length {hop_length}.")
        self.sample_rate = int(sample_rate)
        self.hop_length = int(hop_length)
        self.stft_hop_ratio = int(stft_hop_ratio)
        self.stft_hop = self.hop_length // self.stft_hop_ratio
        self.n_fft = int(n_fft or 4 * self.stft_hop)
        self.bins = self.n_fft // 2 + 1
        self.compression = float(compression)
        self.spec_scale = float(spec_scale)
        self.taper_hz = float(taper_hz)
        self.pulse_top = self.sample_rate / 2 - float(top_margin_hz)
        self.scatter_drift = float(scatter_drift)
        self.irregular_source = bool(irregular_source)
        self.mel_f0 = bool(mel_f0)
        self.channels = int(channels)
        self.pool = int(pool)
        self.sample_steps = max(1, int(sample_steps))
        self.checkpoint_2d = bool(checkpoint_2d)
        self.mel_mean = float(mel_mean)
        self.mel_std = float(mel_std)

        self.stft = STFT(self.n_fft, self.stft_hop)

        mel_fmax = mel_fmax or self.sample_rate / 2
        if self.mel_f0:
            f0_mels = mel_frequencies(n_mels=num_mels + 2, fmin=mel_fmin, fmax=mel_fmax)[1:-1]
            self.register_buffer("f0_mels", torch.from_numpy(f0_mels).float(), persistent=False)
            ratios = torch.arange(1 - MEL_F0_SPAN, 1 + MEL_F0_SPAN + MEL_F0_STEP / 2, MEL_F0_STEP)
            self.register_buffer("f0_ratios", ratios.float(), persistent=False)

        self.contrast = BandContrast(sample_rate, hop_length, contrast_band_edges) if contrast_band_edges else None
        contrast_inputs = self.contrast.bands + 1 if self.contrast is not None else 0

        generator = torch.Generator().manual_seed(SCATTER_SEED)
        self.register_buffer(
            "scatter_phases",
            2 * math.pi * torch.rand(int(phase_classes), generator=generator),
            persistent=False,
        )
        self.register_buffer("aligned_phases", torch.zeros(1), persistent=False)

        # 1D frame-rate ConvNeXt backbone.
        self.embed = nn.Conv1d(num_mels + 2 + contrast_inputs, dim, kernel_size, padding=kernel_size // 2)
        self.input_norm = nn.LayerNorm(dim, eps=1e-6)
        self.blocks = nn.ModuleList(
            ConvNeXtBlock(dim, intermediate_dim, kernel_size, 1 / num_blocks) for _ in range(num_blocks)
        )
        self.output_norm = nn.LayerNorm(dim, eps=1e-6)

        n_pulses = 3 if self.irregular_source else 2
        self.velocity_net = VelocityNet2D(
            dim=dim,
            bins=self.bins,
            sample_rate=sample_rate,
            exc_planes=2 * n_pulses + 1,
            channels=channels,
            mult_channels=mult_channels,
            num_blocks=velocity_blocks,
            kernel_size=velocity_kernel_size,
            pool=pool,
            hidden_channels=hidden_channels,
            cond_planes=cond_planes,
            time_dim=time_dim,
            time_scale=time_scale,
            contrast_band_edges=contrast_band_edges,
            checkpoint_2d=checkpoint_2d,
        )

        self.apply(self._init_weights)
        # Re-apply exact zero inits after trunc_normal_.
        with torch.no_grad():
            nn.init.zeros_(self.velocity_net.span_mlp[-1].weight)
            nn.init.zeros_(self.velocity_net.span_mlp[-1].bias)
            for block in (self.velocity_net.stem, *self.velocity_net.blocks, self.velocity_net.last):
                nn.init.zeros_(block.mod.weight)
                nn.init.zeros_(block.mod.bias)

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
            self.velocity_net.compile()

    def measure_contrast(self, audio, f0):
        """The ``contrast`` input from the audio itself ([B, 1, T] or [B, T])."""
        return known_contrast(self.contrast(audio, f0) / CONTRAST_SCALE)

    def _refine_f0(self, level, f0):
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

    def _pulses(self, cf0, samples):
        """Continuous-time band-limited pulse trains [B, 2 or 3, samples]."""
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
        return torch.stack(pulses, dim=1)

    def _compress(self, spec):
        """Complex STFT [..., bins, T] -> magnitude-compressed [..., bins, T] complex."""
        mag = spec.abs()
        factor = mag.clamp(min=1e-7).pow(self.compression - 1.0)
        return spec * factor / self.spec_scale

    @torch.no_grad()
    def _encode_spec(self, audio):
        """Waveform [B, 1, T] or [B, T] -> compressed real/imag [B, 2, bins, T_stft]."""
        with torch.autocast(audio.device.type, enabled=False):
            spec = self.stft(audio.reshape(audio.shape[0], -1).float())
            comp = self._compress(spec)
            return torch.stack((comp.real, comp.imag), dim=1)

    def _decode_spec(self, x):
        """Compressed real/imag [B, 2, bins, T_stft] -> waveform [B, 1, T]."""
        with torch.autocast(x.device.type, enabled=False):
            x = x.float() * self.spec_scale
            re, im = x[:, 0], x[:, 1]
            mag_c = torch.sqrt(re.square() + im.square() + 1e-10)
            mag = mag_c.clamp(max=10.0).pow(1.0 / self.compression)
            scale = mag / mag_c
            return self.stft.inverse(re * scale, im * scale)

    def _to_stft(self, x, stft_frames, mode="linear"):
        offset = (self.hop_length - self.stft_hop) // 2
        return to_steps(x, stft_frames, self.stft_hop, self.hop_length, offset, mode)

    def encode_conditioning(self, mel, f0, contrast=None):
        """Compute static 2D conditioning planes [B, C_cond, bins, T_stft] once."""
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
            pulses = self._pulses(cf0, samples)
            n_pulses = pulses.shape[1]
            pulse_specs = self.stft(pulses.flatten(0, 1)).view(batch, n_pulses, self.bins, stft_frames)
            comp = self._compress(pulse_specs)
            exc_planes = torch.cat((comp.real, comp.imag, comp[:, :1].abs()), dim=1)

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
        contrast_stft = None
        if self.contrast is not None:
            if contrast is None:
                contrast = mel.new_zeros(batch, self.contrast.bands + 1, frames)
            contrast_stft = self._to_stft(contrast.float(), stft_frames, "linear") if self.stft_hop_ratio > 1 else contrast
        return self.velocity_net.prepare_cond(exc_planes, features_stft, contrast_stft)

    def sample_from_cond(self, cond_planes, steps=None, noise=None):
        """Integrate the MeanFlow ODE from ``t=0`` to ``t=1`` in ``steps`` steps."""
        batch, _, bins, stft_frames = cond_planes.shape
        device = cond_planes.device
        steps = max(1, int(self.sample_steps if steps is None else steps))
        if noise is None:
            x = torch.randn((batch, 2, bins, stft_frames), device=device, dtype=torch.float32)
        else:
            x = noise.float()
        h = 1.0 / steps
        span = torch.full((batch,), h, device=device, dtype=torch.float32)
        for index in range(steps):
            now = torch.full((batch,), index * h, device=device, dtype=torch.float32)
            v = self.velocity_net(x, now, span, cond_planes)
            x = x + h * v.float()
        return self._decode_spec(x)

    @staticmethod
    def _stratified_times(batch, device):
        u = (torch.arange(batch, device=device, dtype=torch.float32) + torch.rand(batch, device=device)) / batch
        return u[torch.randperm(batch, device=device)]

    def flow_step(self, y, cond_planes, mean_ratio=0.5, alpha=1.0, noise=None):
        """Compute Rectified Flow + AlphaFlow MeanFlow loss and 1-step estimate."""
        x1 = self._encode_spec(y)
        x0 = torch.randn_like(x1) if noise is None else noise.float()
        batch = x1.shape[0]
        device = x1.device

        if batch > 1:
            mean_items = min(batch - 1, max(0, int(round(float(mean_ratio) * batch))))
        else:
            mean_items = 1 if float(mean_ratio) >= 0.5 else 0
        head = slice(0, mean_items)
        rest = slice(mean_items, None)

        xs, ts, spans, targets = [], [], [], []
        share = None
        if mean_items > 0:
            with torch.no_grad():
                first = self._stratified_times(mean_items, device)
                second = self._stratified_times(mean_items, device)
                t_m = torch.minimum(first, second)
                span_m = (first - second).abs()
                span_m = span_m * (torch.rand(mean_items, device=device) >= BOUNDARY_SHARE)
                mix_m = t_m[:, None, None, None]
                x_m = (1.0 - mix_m) * x0[head] + mix_m * x1[head]
                vel_m = x1[head] - x0[head]
                alpha_clamped = max(MIN_ALPHA, float(alpha))
                share = torch.where(span_m > 0, torch.full_like(span_m, alpha_clamped), torch.ones_like(span_m))
                target_m = vel_m
                if alpha_clamped < 1.0:
                    ahead = share * span_m
                    later = self.velocity_net(
                        x_m + ahead[:, None, None, None] * vel_m,
                        t_m + ahead,
                        span_m - ahead,
                        cond_planes[head],
                    ).float()
                    s4 = share[:, None, None, None]
                    target_m = s4 * vel_m + (1.0 - s4) * later
            xs.append(x_m)
            ts.append(t_m)
            spans.append(span_m)
            targets.append(target_m)

        flow_items = batch - mean_items
        if flow_items > 0:
            # Logit-normal focuses instantaneous flow training on the mid-trajectory.
            t_f = torch.sigmoid(torch.randn(flow_items, device=device, dtype=torch.float32))
            mix_f = t_f[:, None, None, None]
            x_f = (1.0 - mix_f) * x0[rest] + mix_f * x1[rest]
            span_f = torch.zeros(flow_items, device=device, dtype=torch.float32)
            target_f = x1[rest] - x0[rest]
            xs.append(x_f)
            ts.append(t_f)
            spans.append(span_f)
            targets.append(target_f)

        x_all = torch.cat(xs, dim=0)
        t_all = torch.cat(ts, dim=0)
        span_all = torch.cat(spans, dim=0)
        target_all = torch.cat(targets, dim=0)

        pred = self.velocity_net(x_all, t_all, span_all, cond_planes).float()
        error = (pred - target_all).square().mean(dim=(1, 2, 3))

        loss_total = error.new_zeros(())
        raw_flow = error.new_zeros(())
        raw_mean = error.new_zeros(())
        if flow_items > 0:
            err_f = error[mean_items:]
            raw_flow = err_f.mean().detach()
            loss_total = loss_total + (adaptive_weight(err_f) * err_f).mean() * (flow_items / batch)
        if mean_items > 0:
            residual = error[:mean_items] / share.square()
            raw_mean = residual.mean().detach()
            loss_mean = (adaptive_weight(residual) * residual * share).mean()
            loss_total = loss_total + loss_mean * (mean_items / batch)

        x1_hat = x_all + (1.0 - t_all[:, None, None, None]) * pred
        x1_hat_audio = self._decode_spec(x1_hat)
        t_weight = t_all.square().detach()
        return loss_total, {"loss_flow": raw_flow, "loss_mean_flow": raw_mean}, x1_hat_audio, t_weight

    def forward(
        self,
        mel,
        f0,
        contrast=None,
        steps=None,
        noise=None,
        rf_target=None,
        rf_aux_only=False,
        rf_mean_ratio=0.5,
        rf_alpha=1.0,
        rf_gan_steps=None,
    ):
        cond_planes = self.encode_conditioning(mel, f0, contrast)
        if rf_target is None:
            return self.sample_from_cond(cond_planes, steps=steps, noise=noise)
        loss_rf, rf_diag, x1_hat_audio, t_weight = self.flow_step(
            rf_target, cond_planes, mean_ratio=rf_mean_ratio, alpha=rf_alpha, noise=noise
        )
        if rf_aux_only:
            return x1_hat_audio, {"loss_rf": loss_rf, "rf_diag": rf_diag, "t_weight": t_weight}
        y_hat = self.sample_from_cond(cond_planes, steps=rf_gan_steps or self.sample_steps)
        return y_hat, {"loss_rf": loss_rf, "rf_diag": rf_diag, "x1_hat": x1_hat_audio, "t_weight": t_weight}
