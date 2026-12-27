"""Nagi-STFT-VAE: multi-sample-rate F0-conditioned audio VAE built on
Nagi-STFT's continuous-time DDSP prior and complex-STFT 2D ConvNeXt refiner.

The encoder compresses phase-invariant STFT band features (log magnitude,
compressed magnitude, and intra-band spectral contrast) projected onto the
fixed ``ref_sample_rate`` band grid into a continuous Gaussian latent ``z`` at
the mel frame rate (86–100 Hz). Because both the encoder band projection (with
above-Nyquist masking) and the decoder DDSP/refiner operate on the
``ref_sample_rate=48000`` grid sliced to the target sample rate's Nyquist
bins, one 48 kHz checkpoint renders and encodes 32, 40, 44.1 (hop 440) and
48 kHz audio natively.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from rvc.rectified.chouwagan import (
    SOURCE_F0_FLOOR,
    STFT,
    ConvNeXtBlock,
    band_centers,
    band_matrix,
    continuous_f0,
    minimum_phase_basis,
    to_steps,
)
from rvc.rectified.nagi import (
    LOG_GAIN_RANGE,
    SCATTER_DRIFT_HZ,
    SCATTER_SEED,
    UNVOICED_DROP,
    chunked_pulse,
)
from rvc.rectified.nagi2 import (
    ALTERNATION_AMP,
    ALTERNATION_PERIOD,
    ROUGHNESS_AM,
    ROUGHNESS_CENTS,
    roughness,
)
from rvc.rectified.nagi_stft import NagiPriorHead, Refiner2D

try:
    from rvc.rectified import nagi_stft_triton
except ImportError:
    nagi_stft_triton = None

#: ``architecture`` of a Nagi-STFT-VAE rectified vocoder export, and of its runs.
ARCHITECTURE = "nagi_stft_vae"
#: Clamping bounds for the encoder's posterior log-variance (min std ~0.082 keeps
#: the decoder robust to residual sampling error from the rectified flow).
LOGVAR_RANGE = (-5.0, 2.0)
#: Silence floor in log-magnitude space, also used for above-Nyquist bands in cross-SR encoding.
LOG_MAG_FLOOR = math.log(1e-5)


class STFTLatentEncoder(nn.Module):
    """Phase-invariant STFT encoder producing frame-rate Gaussian latent stats.

    Projects log magnitude, compressed magnitude, and intra-band spectral
    contrast (``log_rms - mean_log_mag``, scale- and phase-invariant tonality)
    onto the fixed ``bands`` grid from ``ref_sample_rate``, keeping the input
    width and silence floor consistent across 32, 40, 44.1, and 48 kHz.
    """

    def __init__(
        self,
        bands: int,
        latent_dim: int = 48,
        stft_hop_ratio: int = 2,
        dim: int = 256,
        intermediate_dim: int = 768,
        num_blocks: int = 4,
        kernel_size: int = 7,
        compression: float = 0.3,
    ):
        super().__init__()
        self.bands = int(bands)
        self.latent_dim = int(latent_dim)
        self.stft_hop_ratio = int(stft_hop_ratio)
        self.compression = float(compression)

        self.embed = nn.Conv1d(3 * self.bands, dim, kernel_size, padding=kernel_size // 2)
        self.input_norm = nn.LayerNorm(dim, eps=1e-6)
        n_blocks = int(num_blocks)
        layer_scale = 1.0 / max(1, n_blocks)
        # Keep 1 block at sub-frame STFT rate for transients/onsets, then downsample
        # so the remaining blocks run 2x cheaper with 2x wider temporal context.
        pre_count = 1 if self.stft_hop_ratio > 1 and n_blocks >= 2 else 0
        post_count = n_blocks - pre_count
        self.pre_blocks = nn.ModuleList(
            ConvNeXtBlock(dim, intermediate_dim, kernel_size, layer_scale)
            for _ in range(pre_count)
        )
        if self.stft_hop_ratio > 1:
            self.downsample = nn.Conv1d(
                dim,
                dim,
                kernel_size=self.stft_hop_ratio * 2,
                stride=self.stft_hop_ratio,
                padding=self.stft_hop_ratio // 2,
            )
        else:
            self.downsample = None
        self.blocks = nn.ModuleList(
            ConvNeXtBlock(dim, intermediate_dim, kernel_size, layer_scale)
            for _ in range(post_count)
        )
        self.output_norm = nn.LayerNorm(dim, eps=1e-6)
        self.to_stats = nn.Conv1d(dim, self.latent_dim * 2, 1)

    def forward(
        self,
        spec: torch.Tensor,
        band_proj: torch.Tensor,
        band_active: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``spec`` [B, bins, T_stft] complex, ``band_proj`` [bands, bins]
        -> ``(mean, logvar)`` each [B, latent_dim, T_stft // stft_hop_ratio]."""
        stft_frames = spec.shape[-1]
        frames = stft_frames // self.stft_hop_ratio
        with torch.autocast(spec.device.type, enabled=False):
            mag = spec.to(torch.complex64).abs()
            log_mag = torch.log(mag.clamp(min=1e-5))
            comp_mag = mag.clamp(min=1e-7).pow(self.compression)
            power = mag.square()
            proj = band_proj.float()
            lm_b = torch.einsum("bft,rf->brt", log_mag, proj)
            cm_b = torch.einsum("bft,rf->brt", comp_mag, proj)
            log_rms_b = 0.5 * torch.log(torch.einsum("bft,rf->brt", power, proj).clamp(min=1e-10))
            ct_b = (log_rms_b - lm_b).clamp(min=0.0, max=6.0)
            if band_active is not None:
                active = band_active.view(1, -1, 1)
                lm_b = torch.where(active, lm_b, lm_b.new_full((), LOG_MAG_FLOOR))
                ct_b = torch.where(active, ct_b, ct_b.new_zeros(()))
            x = torch.cat((lm_b, cm_b, ct_b), dim=1)

        x = self.embed(x.to(self.embed.weight.dtype))
        x = self.input_norm(x.transpose(1, 2)).transpose(1, 2)
        for block in self.pre_blocks:
            x = block(x)
        if self.downsample is not None:
            x = self.downsample(x)
        x = x[:, :, :frames]
        for block in self.blocks:
            x = block(x)
        x = self.output_norm(x.transpose(1, 2)).transpose(1, 2)
        stats = self.to_stats(x).float()
        mean, logvar = stats.chunk(2, dim=1)
        return mean, logvar.clamp(*LOGVAR_RANGE)


class NagiSTFTVAE(nn.Module):
    """Multi-sample-rate F0-conditioned audio VAE.

    In training (with ``audio`` provided), encodes ``audio`` into a continuous
    frame-rate latent ``z`` and decodes ``(z, f0)`` through Nagi-STFT's DDSP
    prior and complex-STFT 2D refiner. At inference (``audio=None``), decodes
    a latent ``z`` [B, latent_dim, T] produced by the rectified flow directly.
    """

    def __init__(
        self,
        sample_rate,
        hop_length,
        num_mels=None,  # accepted & ignored for build_networks compatibility
        latent_dim=48,
        enc_dim=256,
        enc_intermediate_dim=768,
        enc_blocks=4,
        enc_kernel_size=7,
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
        noise_harmonics=4,
        top_margin_hz=1000.0,
        taper_hz=1000.0,
        phase_classes=32,
        scatter_drift=1.0,
        irregular_source=True,
        channels=24,
        refiner_hidden_channels=None,
        mult_channels=2,
        refiner_blocks=6,
        refiner_kernel_size=(13, 7),
        pool=2,
        cond_planes=4,
        max_log_scale=4.0,
        compression=0.3,
        max_residual=1.0,
        checkpoint_2d=False,
        ref_sample_rate=None,
        **ignored,
    ):
        super().__init__()
        del num_mels, ignored
        if hop_length % stft_hop_ratio:
            raise ValueError(f"stft_hop_ratio {stft_hop_ratio} must divide hop_length {hop_length}.")
        self.is_vae = True
        self.contrast = None
        self.latent_dim = int(latent_dim)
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
        self.ref_n_fft = int(ref_n_fft)
        # Keep STFT magnitude / log_mag invariant across 32k/40k/44.1k/48k (torch.stft is unnormalized).
        self.stft_scale = float(self.ref_n_fft) / float(self.n_fft)
        self.noise_harmonics = int(noise_harmonics)
        self.taper_hz = float(taper_hz)
        self.pulse_top = self.sample_rate / 2 - float(top_margin_hz)
        self.scatter_drift = float(scatter_drift)
        self.irregular_source = bool(irregular_source)
        self.channels = int(channels)
        self.pool = int(pool)
        self.checkpoint_2d = bool(checkpoint_2d)

        self.stft = STFT(self.n_fft, self.stft_hop)

        centers = band_centers(self.ref_sample_rate, band_min_hz, band_ratio)
        noise_centers = band_centers(self.ref_sample_rate, noise_band_min_hz, noise_band_ratio)
        self.bands = len(centers)
        self.noise_bands = len(noise_centers)

        to_bins_ref = band_matrix(centers, ref_n_fft, self.ref_sample_rate)
        band_bins = to_bins_ref[:, :self.bins].float().contiguous()
        band_sum = band_bins.sum(dim=1, keepdim=True)
        band_proj = band_bins / band_sum.clamp_min(1e-6)
        self.register_buffer("band_bins", band_bins, persistent=False)
        self.register_buffer("band_proj", band_proj.contiguous(), persistent=False)
        self.register_buffer("band_active", (band_sum.squeeze(1) > 0.0).contiguous(), persistent=False)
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

        generator = torch.Generator().manual_seed(SCATTER_SEED)
        self.register_buffer(
            "scatter_phases",
            2 * math.pi * torch.rand(int(phase_classes), generator=generator),
            persistent=False,
        )
        self.register_buffer("aligned_phases", torch.zeros(1), persistent=False)

        # Encoder: complex STFT -> Gaussian latent stats at mel frame rate.
        self.encoder = STFTLatentEncoder(
            bands=self.bands,
            latent_dim=self.latent_dim,
            stft_hop_ratio=self.stft_hop_ratio,
            dim=enc_dim,
            intermediate_dim=enc_intermediate_dim,
            num_blocks=enc_blocks,
            kernel_size=enc_kernel_size,
            compression=compression,
        )

        # Decoder 1D frame-rate ConvNeXt backbone.
        self.embed = nn.Conv1d(self.latent_dim + 2, dim, kernel_size, padding=kernel_size // 2)
        self.input_norm = nn.LayerNorm(dim, eps=1e-6)
        self.blocks = nn.ModuleList(
            ConvNeXtBlock(dim, intermediate_dim, kernel_size, 1 / num_blocks) for _ in range(num_blocks)
        )
        self.output_norm = nn.LayerNorm(dim, eps=1e-6)

        self.apply(self._init_weights)

        # Base DDSP levels & silence gate predicted from decoder trunk (replaces mel shortcuts).
        self.latent_level_head = nn.Conv1d(dim, 2 * self.bands + 1, 1)
        with torch.no_grad():
            nn.init.normal_(self.latent_level_head.weight, std=0.01)
            pulse_bias, noise_bias, sil_bias = self.latent_level_head.bias.split([self.bands, self.bands, 1])
            pulse_bias.fill_(-5.5)
            noise_bias.fill_(-6.5)
            sil_bias.fill_(3.0)

        # Prior head and 2D complex spectrogram refiner (own initialization).
        self.ddsp = NagiPriorHead(
            dim,
            centers,
            self.noise_bands,
            noise_harmonics=self.noise_harmonics,
            irregular_source=self.irregular_source,
            peak_shortcut=False,
        )
        self.refiner = Refiner2D(
            dim,
            self.bins,
            sample_rate,
            band_bins=self.band_bins,
            channels=channels,
            hidden_channels=refiner_hidden_channels,
            mult_channels=mult_channels,
            num_blocks=refiner_blocks,
            kernel_size=refiner_kernel_size,
            pool=pool,
            cond_planes=cond_planes,
            max_log_scale=max_log_scale,
            compression=compression,
            max_residual=max_residual,
            contrast_band_edges=None,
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
        for block in self.encoder.pre_blocks:
            block.compile()
        for block in self.encoder.blocks:
            block.compile()
        for block in self.blocks:
            block.compile()
        if not self.checkpoint_2d:
            self.refiner.stem.compile()
            for block in self.refiner.blocks:
                block.compile()
            self.refiner.last.compile()

    def encode(
        self, audio: torch.Tensor, sample: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode ``audio`` [B, T] or [B, 1, T] -> ``(z, mean, logvar)`` [B, latent_dim, frames]."""
        if audio.dim() == 3:
            audio = audio.squeeze(1)
        elif audio.dim() == 1:
            audio = audio.unsqueeze(0)
        rem = audio.shape[-1] % self.hop_length
        if rem:
            pad = self.hop_length - rem
            audio = F.pad(audio, (0, pad))
        with torch.autocast(audio.device.type, enabled=False):
            spec = self.stft(audio.float()) * self.stft_scale
        mean, logvar = self.encoder(spec, self.band_proj, self.band_active)
        if sample:
            std = torch.exp(0.5 * logvar)
            z = mean + std * torch.randn_like(mean)
        else:
            z = mean
        return z, mean, logvar

    @staticmethod
    def kl_loss(mean: torch.Tensor, logvar: torch.Tensor, free_bits: float = 0.0) -> torch.Tensor:
        """Mean KL divergence D_KL(N(mean, exp(logvar)) || N(0, I))."""
        kl = 0.5 * (mean.float().square() + logvar.float().exp() - 1.0 - logvar.float())
        if free_bits > 0.0:
            kl = kl.clamp_min(free_bits)
        return kl.mean()

    def _sources(self, cf0: torch.Tensor, samples: int):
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
        if nagi_stft_triton is not None and white.is_cuda:
            noises_t = nagi_stft_triton.cycle_noise(white, turns, self.noise_harmonics)
        else:
            noises = [white]
            for harmonic in range(1, self.noise_harmonics + 1):
                theta = (2 * math.pi * torch.remainder(harmonic * turns, 1.0)).float()
                noises += [white * torch.cos(theta), white * torch.sin(theta)]
            noises_t = torch.stack(noises, dim=1)
        return torch.stack(pulses, dim=1) * self.sr_gain, noises_t * self.sr_gain

    def _to_stft(self, x: torch.Tensor, stft_frames: int, mode: str = "linear") -> torch.Tensor:
        offset = (self.hop_length - self.stft_hop) // 2
        return to_steps(x, stft_frames, self.stft_hop, self.hop_length, offset, mode)

    def decode(self, z: torch.Tensor, f0: torch.Tensor, return_aux: bool = False):
        """Decode latent ``z`` [B, latent_dim, T] and ``f0`` [B, T] -> [B, 1, T * hop_length]."""
        f0 = f0.float()
        device = z.device.type
        batch, _, frames = z.shape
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
            z,
            torch.log(cf0.clamp(min=SOURCE_F0_FLOOR) / 200.0).unsqueeze(1).to(z.dtype),
            voiced.unsqueeze(1).to(z.dtype),
        ]
        x = self.embed(torch.cat(inputs, dim=1))
        x = self.input_norm(x.transpose(1, 2)).transpose(1, 2)
        for block in self.blocks:
            x = block(x)
        x = self.output_norm(x.transpose(1, 2)).transpose(1, 2)

        base_raw = self.latent_level_head(x).float()
        pulse_level, noise_level, sil_logit = base_raw.split([self.bands, self.bands, 1], dim=1)

        features_stft = self._to_stft(x, stft_frames, "cubic") if self.stft_hop_ratio > 1 else x
        tract, scatter, irregular, noise, modulation = self.ddsp(features_stft)

        with torch.autocast(device, enabled=False):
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

        refined_spec = self.refiner(h_spec, n_spec, prior_spec, features_stft, contrast_stft=None)
        with torch.autocast(device, enabled=False):
            sil_frame = torch.sigmoid(sil_logit)
            sil_sr = F.interpolate(sil_frame, size=samples, mode="linear", align_corners=False)
            audio = self.stft.inverse(refined_spec.real, refined_spec.imag) * sil_sr
            if return_aux:
                ddsp_audio = self.stft.inverse(prior_spec.real, prior_spec.imag) * sil_sr
                return audio, {"ddsp": ddsp_audio}
        return audio

    def forward(self, mel_or_z, f0, *args, audio=None, return_aux=False, kl_free_bits: float = 0.0):
        del args
        if audio is not None:
            z, mean, logvar = self.encode(audio, sample=self.training)
            if return_aux:
                y_hat, aux = self.decode(z, f0, return_aux=True)
                aux["kl"] = self.kl_loss(mean, logvar, free_bits=float(kl_free_bits))
                aux["mean"] = mean
                aux["logvar"] = logvar
                return y_hat, aux
            return self.decode(z, f0, return_aux=False)
        return self.decode(mel_or_z, f0, return_aux=return_aux)
