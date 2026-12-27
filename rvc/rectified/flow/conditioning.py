"""What the flow is conditioned on, and the encoder that turns it into
per-frame conditioning."""

import math
from typing import NamedTuple, Optional

import torch
from librosa.filters import mel as librosa_mel_fn
from torch import nn
from torch.nn import functional as F

from rvc.rectified.flow.layers import ConvNeXtBlock

#: Centre and spread of log f0, so the normalised pitch sits roughly in [-2, 2].
LOG_F0_CENTER = math.log(200.0)
LOG_F0_SCALE = 0.7


class Conditioning(NamedTuple):
    """What the flow is conditioned on: ``content`` [B, T, C]; ``f0`` in Hz,
    ``energy``, ``breathiness`` and ``tension`` [B, T]; ``speaker``,
    ``key_shift`` and ``speed`` [B]; ``mask`` [B, 1, T].

    ``key_shift`` is the formant shift in semitones: training shifts the mel's
    whole spectrum with the pitch, so 0 keeps the voice's own formants at any
    pitch. ``speed`` is the time stretch training applied, 1 at inference.
    Missing ``breathiness``, ``tension``, ``key_shift`` and ``speed`` read as
    fully aperiodic, 0, 0 and 1.
    """

    content: torch.Tensor
    f0: torch.Tensor
    energy: torch.Tensor
    speaker: torch.Tensor
    mask: torch.Tensor
    breathiness: Optional[torch.Tensor] = None
    key_shift: Optional[torch.Tensor] = None
    speed: Optional[torch.Tensor] = None
    tension: Optional[torch.Tensor] = None
    ref_mel: Optional[torch.Tensor] = None
    ref_mask: Optional[torch.Tensor] = None

    def map(self, function) -> "Conditioning":
        """``function`` of every input that is there."""
        return Conditioning(*(None if value is None else function(value) for value in self))

    def to(self, device, non_blocking: bool = False) -> "Conditioning":
        return self.map(lambda value: value.to(device, non_blocking=non_blocking))

    def crop(self, start: int, stop: int) -> "Conditioning":
        """Frames ``start`` to ``stop`` of the per-frame inputs."""

        def cut(value):
            return None if value is None else value[:, start:stop]

        return self._replace(
            content=cut(self.content), f0=cut(self.f0), energy=cut(self.energy),
            mask=self.mask[..., start:stop],
            breathiness=cut(self.breathiness), tension=cut(self.tension),
            ref_mel=self.ref_mel, ref_mask=self.ref_mask,
        )


def pitch_features(f0: torch.Tensor, fourier: int = 0, include_delta: bool = False) -> torch.Tensor:
    """``f0`` [batch, frames] in Hz -> [batch, 2 + 2 * fourier (+ 1), frames]:
    normalised log f0 and the voiced flag, then sines and cosines of the log
    f0 at ``fourier`` octave-spaced frequencies, all 0 where unvoiced. The
    finest of 6 resolves under a semitone, which a linear map of one scalar
    does not. With ``include_delta``, appends the first temporal difference of
    the normalised log f0 masked to voiced frames."""
    voiced = (f0 > 0).float()
    log_f0 = (torch.log(f0.clamp_min(1.0)) - LOG_F0_CENTER) / LOG_F0_SCALE
    features = [log_f0 * voiced, voiced]
    for index in range(fourier):
        angle = (2.0**index * math.pi) * log_f0
        features += [torch.sin(angle) * voiced, torch.cos(angle) * voiced]
    if include_delta:
        delta = F.pad(log_f0[:, 1:] - log_f0[:, :-1], (1, 0)) * voiced
        features.append(delta)
    return torch.stack(features, dim=1)


class HarmonicPrior(nn.Module):
    """Where f0's harmonics fall in the mel, [batch, n_mels, frames].

    Each bin is the share of its filter covered by a flat harmonic comb, so a
    resolved harmonic reads near 1 and the gaps near 0, while bins wider than
    the harmonic spacing read the comb's mean density. 0 where unvoiced.
    """

    def __init__(self, sample_rate, n_fft, n_mels, fmin, fmax):
        super().__init__()
        basis = torch.from_numpy(
            librosa_mel_fn(sr=sample_rate, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax)
        ).float()
        basis = basis / basis.sum(1, keepdim=True).clamp_min(1e-8)
        self.register_buffer("basis", basis, persistent=False)
        self.register_buffer(
            "freqs", torch.fft.rfftfreq(n_fft, 1.0 / sample_rate).float(), persistent=False
        )
        # One STFT bin: half the Hann window's main lobe.
        self.sigma = sample_rate / n_fft

    def forward(self, f0: torch.Tensor) -> torch.Tensor:
        f0 = f0.float()
        ratio = self.freqs[None, :, None] / f0.clamp_min(1.0)[:, None, :]
        nearest = ratio.round()
        distance = (ratio - nearest).abs() * f0[:, None, :]
        comb = torch.exp(-0.5 * (distance / self.sigma).square()) * (nearest >= 1)
        with torch.autocast(f0.device.type, enabled=False):
            prior = torch.matmul(self.basis, comb)
        return prior * (f0 > 0).float()[:, None, :]


class ConditionEncoder(nn.Module):
    """Content, pitch, loudness, breathiness, tension, key shift and speaker
    -> per-frame conditioning.

    Speaker row ``speaker_count`` is the null speaker used for classifier-free
    guidance. The boolean arguments say which of ``Conditioning``'s optional
    inputs the model takes; the others are ignored.
    """

    def __init__(
        self,
        content_channels: int,
        hidden_channels: int,
        speaker_count: int,
        speaker_channels: int,
        layers: int,
        pitch_fourier: int = 0,
        harmonic_prior: Optional[HarmonicPrior] = None,
        breathiness: bool = False,
        key_shift: bool = False,
        speed: bool = False,
        tension: bool = False,
        content_bottleneck: int = 0,
        content_dropout: float = 0.0,
        prosody_deltas: bool = False,
        relative_pitch: bool = False,
        timbre_prototypes: int = 0,
        timbre_dropout: float = 0.1,
        content_noise_std: float = 0.0,
    ):
        super().__init__()
        self.speaker_count = int(speaker_count)
        self.content_bottleneck = int(content_bottleneck)
        self.content_dropout = float(content_dropout)
        self.content_noise_std = float(content_noise_std)
        self.prosody_deltas = bool(prosody_deltas)
        self.relative_pitch = bool(relative_pitch)
        self.timbre_prototypes = int(timbre_prototypes)
        self.timbre_dropout = float(timbre_dropout)

        if self.content_bottleneck > 0:
            self.content = None
            self.content_norm = nn.LayerNorm(content_channels)
            self.content_down = nn.Sequential(
                nn.Linear(content_channels, self.content_bottleneck),
                nn.LayerNorm(self.content_bottleneck),
            )
            self.content_up = nn.Linear(self.content_bottleneck, hidden_channels)
        else:
            self.content = nn.Linear(content_channels, hidden_channels)
            self.content_norm = self.content_down = self.content_up = None

        self.pitch_fourier = int(pitch_fourier)
        pitch_channels = 2 + 2 * self.pitch_fourier + (1 if self.prosody_deltas else 0)
        self.pitch = nn.Conv1d(pitch_channels, hidden_channels, 3, padding=1)
        self.harmonic_prior = harmonic_prior
        if harmonic_prior is not None:
            self.harmonics = nn.Conv1d(harmonic_prior.basis.shape[0], hidden_channels, 1)
        self.energy = nn.Conv1d(2 if self.prosody_deltas else 1, hidden_channels, 3, padding=1)
        self.breathiness = nn.Conv1d(1, hidden_channels, 3, padding=1) if breathiness else None
        self.tension = None
        if tension:
            # From zero, so a checkpoint without the input starts unchanged.
            self.tension = nn.Conv1d(1, hidden_channels, 3, padding=1)
            nn.init.zeros_(self.tension.weight)
            nn.init.zeros_(self.tension.bias)
        self.key_shift = nn.Linear(1, hidden_channels) if key_shift else None
        self.speed = nn.Linear(1, hidden_channels) if speed else None
        self.speaker = nn.Embedding(self.speaker_count + 1, speaker_channels)
        self.speaker_proj = nn.Linear(speaker_channels, hidden_channels)

        self.speaker_f0 = self.rel_pitch = None
        if self.relative_pitch:
            self.speaker_f0 = nn.Embedding(self.speaker_count + 1, 1)
            nn.init.zeros_(self.speaker_f0.weight)
            self.rel_pitch = nn.Conv1d(1, hidden_channels, 3, padding=1)
            nn.init.zeros_(self.rel_pitch.weight)
            nn.init.zeros_(self.rel_pitch.bias)

        self.timbre_bank = self.timbre_query = self.timbre_proj = None
        if self.timbre_prototypes > 0:
            self.timbre_bank = nn.Embedding(self.speaker_count + 1, self.timbre_prototypes * speaker_channels)
            with torch.no_grad():
                self.timbre_bank.weight.normal_(0.0, 0.2)
                self.timbre_bank.weight[-1].zero_()
            self.timbre_query = nn.Linear(hidden_channels, speaker_channels)
            self.timbre_proj = nn.Linear(speaker_channels, hidden_channels)
            nn.init.zeros_(self.timbre_proj.weight)
            nn.init.zeros_(self.timbre_proj.bias)

        self.blocks = nn.ModuleList([ConvNeXtBlock(hidden_channels) for _ in range(layers)])

    def voice(self, speaker: torch.Tensor) -> torch.Tensor:
        """The speaker's embedding, [B, hidden]; the null row for guidance."""
        return self.speaker_proj(self.speaker(speaker))

    def _local_timbre(self, speaker: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """Attention-weighted prototype embedding [B, T, hidden] per frame."""
        bank = self.timbre_bank(speaker).view(speaker.shape[0], self.timbre_prototypes, -1)  # [B, P, C_spk]
        query = self.timbre_query(features.transpose(1, 2))  # [B, T, C_spk]
        scale = bank.shape[-1] ** -0.5
        scores = torch.matmul(query, bank.transpose(-1, -2)) * scale
        weights = torch.softmax(scores.float(), dim=-1).to(bank.dtype)
        local = torch.matmul(weights, bank)  # [B, T, C_spk]
        out = self.timbre_proj(local)
        if self.training and self.timbre_dropout > 0.0:
            out = F.dropout(out, p=self.timbre_dropout, training=True)
        return out

    def frame_voice(self, speaker: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Per-item voice ``[B, hidden]`` in v1, or per-frame voice
        ``[B, T, hidden]`` when ``timbre_prototypes > 0``."""
        base = self.voice(speaker)
        if self.timbre_bank is None:
            return base
        return base[:, None, :] + self._local_timbre(speaker, cond)

    def content_features(self, content: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Projected content features ``[B, hidden, T]`` (with optional bottleneck,
        dropout, and training noise for Pillar 4 diction cleanup)."""
        if self.content_down is not None:
            z = self.content_down(self.content_norm(content))
            if self.training and self.content_noise_std > 0.0:
                z = z + torch.randn_like(z) * self.content_noise_std
            if self.training and self.content_dropout > 0.0:
                z = F.dropout(z, p=self.content_dropout, training=True)
            x = self.content_up(z).transpose(1, 2)
        else:
            x = self.content(content).transpose(1, 2)
        return x if mask is None else x * mask

    def forward(self, inputs: Conditioning) -> torch.Tensor:
        """The per-frame conditioning, [B, hidden, T]."""
        content, f0, energy, speaker, mask, breathiness, key_shift, speed, tension = inputs[:9]
        x = self.content_features(content)
        x = x + self.pitch(pitch_features(f0, self.pitch_fourier, include_delta=self.prosody_deltas))
        if self.rel_pitch is not None:
            voiced = (f0 > 0).float()
            log_f0 = (torch.log(f0.clamp_min(1.0)) - LOG_F0_CENTER) / LOG_F0_SCALE
            rel = ((log_f0 - self.speaker_f0(speaker)) * voiced).unsqueeze(1)
            x = x + self.rel_pitch(rel)
        if self.harmonic_prior is not None:
            x = x + self.harmonics(self.harmonic_prior(f0))
        if self.prosody_deltas:
            d_energy = F.pad(energy[:, 1:] - energy[:, :-1], (1, 0))
            x = x + self.energy(torch.stack((energy, d_energy), dim=1))
        else:
            x = x + self.energy(energy.unsqueeze(1))
        if self.breathiness is not None:
            if breathiness is None:
                breathiness = torch.ones_like(energy)
            x = x + self.breathiness(breathiness.unsqueeze(1))
        if self.tension is not None:
            if tension is None:
                tension = torch.zeros_like(energy)
            x = x + self.tension(tension.unsqueeze(1))
        if self.key_shift is not None:
            if key_shift is None:
                key_shift = torch.zeros(content.shape[0], device=content.device)
            x = x + self.key_shift(key_shift.float().view(-1, 1) / 12.0).unsqueeze(-1)
        if self.speed is not None:
            if speed is None:
                speed = torch.ones(content.shape[0], device=content.device)
            x = x + self.speed(speed.float().view(-1, 1)).unsqueeze(-1)
        x = x + self.voice(speaker).unsqueeze(-1)
        if self.timbre_bank is not None:
            x = x + self._local_timbre(speaker, x * mask).transpose(1, 2)
        x = x * mask
        for block in self.blocks:
            x = block(x, mask)
        return x
