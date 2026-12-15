"""Nagi 2: Nagi with three more sources of what a periodic pulse train and
coarse noise cannot make, its audio path still linear in the audio.

- ``irregular_source``: a third pulse train whose alternate cycles differ in
  gain and length (vocal fry, subharmonics) and whose gain and pitch wander
  with a 20-120 Hz noise (rasp, growl, the edge of a scream). Per band, the
  network gives this pulse a share of the filter's power (a sigmoid) and the
  rest to the aligned and the scattered pulse as Nagi does, so with its share
  at zero the kernels are Nagi's.
- ``breath_noise``: white noise through a filter at the pulses' resolution
  (bands ``band_min_hz`` apart, ``pulse_taps`` long) with the minimum phase
  of its envelope, so nothing rings before an onset. Nagi's noise has bands
  ``noise_band_min_hz`` apart under 6 ms filters: on unvoiced frames under
  3 kHz (whisper, breath, laughter) it was the error Nagi lost on to NSF-HiFiGAN.
  Its gains start from the mel's mean over each band's span (in power, weighted
  as the band's own interpolation), not from the mel at its centre: on EARS's
  unvoiced frames under 2.8 kHz the filter so made was 14% nearer the target's
  spectrum. (For the coarse noise the same mean did no better; the mel
  interpolated in power, not in log, about 1-2%: neither is used.)
- ``peak_shortcut``: the pulses' filter starts, at each band centre, from
  the mel's peak around the harmonic nearest it, not from the mel there.
  Under 3 kHz the mel resolves the harmonics, and read at fixed centres the
  comb falls between them: on EARS the harmonics' levels were 24-35% further
  from it (most on high voices), and its offset moved with the pitch.
- ``mel_f0``: the pitch, within 4%, at which the harmonics best meet the
  mel's comb under 4 kHz (the nearer ones weighing more), median over five
  frames. Nagi's harmonics sit at exact multiples of the f0 it is given: an
  f0 one or two percent off (RMVPE's was, against the fundamental's own,
  by 1.5-3% on EARS) puts the upper ones beside the mel's peaks, which no
  filter can mend. In copy-synthesis, Nagi's voiced frames' mel error fell
  0.290 -> 0.260 on laughter and crying, 0.306 -> 0.295 on high voices, and
  1-2% on every other category; an f0 taken from the audio itself would
  bring it to 0.249 and 0.281.
- ``free_headroom``: per free band, a learnt raise of the free branch's
  ceiling on unvoiced frames only (none at first), where the branch fills
  in transients and whisper and was pinned at its ceiling 7 times as often.
- ``cycle_controls``: the control network reads the cosine and sine of the
  pulses' first two harmonics at each control step, so the filters can move
  inside the glottal cycle (open and closed phase), not only between frames.
"""

import inspect
import math

import torch
from librosa import mel_frequencies
from torch import nn
from torch.nn import functional as F

from rvc.rectified.chouwagan import SOURCE_F0_FLOOR, band_centers, continuous_f0, interpolation_matrix
from rvc.rectified.nagi import (
    LOG_GAIN_RANGE,
    PULSE_GAIN_BIAS,
    UNVOICED_DROP,
    Nagi,
    chunked_pulse,
    locked_turns,
)

#: ``architecture`` of a Nagi 2 rectified vocoder export, and of its runs.
ARCHITECTURE = "nagi2"
#: The irregular pulse: alternate cycles this much louder or quieter, and
#: this share of a period longer or shorter (as ChouwaGAN's cycle alternation
#: at its usual depths); gain and pitch modulated this much by unit-RMS noise
#: in ``ROUGHNESS_HZ``.
ALTERNATION_AMP = 0.5
ALTERNATION_PERIOD = 0.1
ROUGHNESS_AM = 0.3
ROUGHNESS_CENTS = 40.0
ROUGHNESS_HZ = (20.0, 120.0)
ROUGHNESS_SECONDS = 0.5
#: Initial logit of the irregular pulse's share of the power: a sigmoid, about 2%.
IRREGULAR_INIT_LOGIT = -4.0
#: Where the breath noise's log gains start over the mel's value: under the
#: coarse noise (``NOISE_GAIN_BIAS``), which keeps the bulk until trained.
BREATH_GAIN_BIAS = -2.5
#: How far the mel's peak around a band centre sits over its value there, in
#: the median (nepers, measured on EARS): the pulses' gains start that much lower.
PEAK_SHORTCUT_OFFSET = -0.4
#: How far from a harmonic its peak is looked for, in f0: one harmonic, never
#: its neighbour. On EARS, read at the harmonic nearest each centre, 3-5%
#: nearer the harmonics' levels than the peak within half an f0 of the centre
#: (0.15 to 0.25 alike); read at the two either side and interpolated, as
#: near (within 3%), with 30-35% smaller jumps where the nearest changes.
PEAK_REACH = 0.2
PEAK_FRAMES = 256
#: The pitch's search, as a ratio of the f0 given, and how far up and how many
#: harmonics are read; the median's length in frames.
MEL_F0_SPAN, MEL_F0_STEP = 0.04, 0.0025
MEL_F0_TOP_HZ, MEL_F0_HARMONICS = 4000.0, 40
MEL_F0_MEDIAN = 5
#: How far over the free branch's ceiling it may learn to go on unvoiced
#: frames, in nepers: Nagi's free branch was at over 90% of it 7% of the
#: time there (1% on voiced ones).
FREE_HEADROOM = 2.0


def band_mean_matrix(centers, mel_centers):
    """[mels, bands]: each band's mean of the mel's values, weighted as the
    band's own interpolation (a hat from the centre below to the one above)
    and normalised; a band whose hat holds fewer than two mel centres reads
    the mel interpolated at its centre."""
    hats = interpolation_matrix(centers, mel_centers)
    point = interpolation_matrix(mel_centers, centers).T
    few = (hats > 0).sum(1) < 2
    hats = hats / hats.sum(1, keepdim=True).clamp(min=1e-12)
    hats[few] = point[few]
    return hats.T


def band_mean_levels(level, matrix):
    """Log mel ``level`` [B, mels, T] -> the log of ``matrix``'s means of
    its power [B, bands, T]."""
    top = level.amax(1, keepdim=True)
    mean = torch.einsum("bmt,mr->brt", torch.exp(level - top), matrix)
    return torch.log(mean.clamp(min=1e-30)) + top


def roughness(batch, samples, sample_rate, device):
    """[B, T] unit-RMS noise band-limited to ``ROUGHNESS_HZ``; drawn over at
    least ``ROUGHNESS_SECONDS`` and cut, so a short clip still has a band of
    bins (under ~400 samples at 48 kHz, none would fall in it). The length
    is rounded up to a power of two: an inference pass runs to millions of
    samples, and cuFFT plans such a length with large prime factors in a
    workspace it often cannot allocate (CUFFT_ALLOC_FAILED or
    CUFFT_INTERNAL_ERROR)."""
    length = max(samples, int(ROUGHNESS_SECONDS * sample_rate))
    length = 1 << (length - 1).bit_length()
    spectrum = torch.fft.rfft(torch.randn(batch, length, device=device))
    freqs = torch.fft.rfftfreq(length, 1 / sample_rate, device=device)
    band = (freqs >= ROUGHNESS_HZ[0]) & (freqs <= ROUGHNESS_HZ[1])
    modulation = torch.fft.irfft(spectrum * band, n=length)
    modulation = modulation * modulation.square().mean(-1, keepdim=True).clamp(min=1e-12).rsqrt()
    return modulation[:, :samples]


class Nagi2(Nagi):
    """Nagi (``Nagi``'s arguments) with ``irregular_source``,
    ``breath_noise``, ``peak_shortcut``, ``cycle_controls``,
    ``free_headroom`` and ``mel_f0``, each on by default.

    ``return_harmonic`` gives the aligned and scattered pulses with the whole
    filter between them: the loss on the pulses locked to the target, which
    asks for a deterministic pulse, then has no say in the irregular one's share."""

    def __init__(self, *args, irregular_source=True, breath_noise=True, cycle_controls=True, peak_shortcut=True,
                 free_headroom=True, mel_f0=True, **kwargs):
        super().__init__(*args, **kwargs)
        given = inspect.signature(Nagi.__init__).bind(self, *args, **kwargs)
        given.apply_defaults()
        config = given.arguments
        centers = band_centers(config["sample_rate"], config["band_min_hz"], config["band_ratio"])
        mels = torch.from_numpy(mel_frequencies(n_mels=config["num_mels"] + 2, fmin=config["mel_fmin"],
                                                fmax=config["mel_fmax"] or config["sample_rate"] / 2)[1:-1]).double()
        self.peak_shortcut = bool(peak_shortcut)
        self.mel_f0 = bool(mel_f0)
        if self.mel_f0:
            self.register_buffer("f0_mels", mels.float(), persistent=False)
            ratios = torch.arange(1 - MEL_F0_SPAN, 1 + MEL_F0_SPAN + MEL_F0_STEP / 2, MEL_F0_STEP)
            self.register_buffer("f0_ratios", ratios.float(), persistent=False)
        if self.peak_shortcut:
            self.register_buffer("peak_centers", centers.float(), persistent=False)
            self.register_buffer("peak_mels", mels.float(), persistent=False)
        self.irregular_source = bool(irregular_source)
        self.breath_noise = bool(breath_noise)
        if self.breath_noise:
            self.register_buffer("breath_shortcut", band_mean_matrix(centers, mels).float(), persistent=False)
        self.cycle_controls = bool(cycle_controls)
        control_dim = self.project.out_features
        # Per pulse band the irregular pulse's share logit and the breath's log gain.
        self.extra_splits = [self.bands if self.irregular_source else 0, self.bands if self.breath_noise else 0]
        self.extra_head = nn.Linear(control_dim, sum(self.extra_splits)) if sum(self.extra_splits) else None
        # Per free band, how far over its ceiling it may go on unvoiced frames: none at first.
        self.free_headroom = (nn.Parameter(torch.zeros(self.free_bands))
                              if free_headroom and self.free_head is not None else None)
        # Starts as Nagi: no say of the cycle until trained.
        self.cycle_input = nn.Conv1d(4, control_dim, 1) if self.cycle_controls else None
        with torch.no_grad():
            if self.extra_head is not None:
                nn.init.trunc_normal_(self.extra_head.weight, std=0.02)
                irregular, breath = self.extra_head.bias.split(self.extra_splits)
                irregular.fill_(IRREGULAR_INIT_LOGIT)
                breath.fill_(BREATH_GAIN_BIAS - PULSE_GAIN_BIAS)
            if self.peak_shortcut:
                self.head.bias[:self.bands].add_(PEAK_SHORTCUT_OFFSET)
            if self.cycle_input is not None:
                nn.init.zeros_(self.cycle_input.weight)
                nn.init.zeros_(self.cycle_input.bias)

    def _sources(self, cf0, samples, target=None):
        """The pulses [B, 2 or 3, T] (aligned, scattered, irregular), the
        noises as Nagi's, and the breath's white noise [B, 1, T]; the cycle,
        locked when ``target`` is given, kept in ``cycle_turns`` (and the
        irregular pulse's, over two cycles, in ``irregular_cycles``)."""
        f0 = F.interpolate(cf0.unsqueeze(1), size=samples, mode="linear", align_corners=False).squeeze(1)
        f0 = f0.clamp(min=SOURCE_F0_FLOOR)
        increment = f0.double() / self.sample_rate
        start_turn = torch.zeros(f0.shape[0], 1, device=f0.device, dtype=torch.float64)
        if self.training:
            start_turn = torch.rand_like(start_turn)
        turns = torch.remainder(torch.cumsum(increment, dim=-1) + start_turn, 1.0)
        self.lock_level = self.lock_turns = None
        offset = 0.0
        if target is not None:
            locked, self.lock_level = locked_turns(turns, target, self.sample_rate)
            # The lock's own turn, in [-1/2, 1/2): the difference of two wrapped cycles jumps by one where
            # only one of them wraps, which the irregular pulse's two-cycle period would read as a
            # swap of its alternate cycles.
            offset = torch.remainder(locked - turns + 0.5, 1.0) - 0.5
            turns = self.lock_turns = locked
        self.cycle_turns = turns
        start = self.pulse_top - self.taper_hz
        pulses = [
            chunked_pulse(turns, f0, self.aligned_phases, start, self.taper_hz, samples),
            self._scattered(turns, f0, start, samples),
        ]
        if self.irregular_source:
            rough = roughness(f0.shape[0], samples, self.sample_rate, f0.device)
            # Bounded where it moves the pitch, so ``top_f0``'s margin holds (unit-RMS noise passes 4
            # somewhere in about one 10 s clip in seven).
            wander = torch.exp2(ROUGHNESS_CENTS / 1200 * rough.clamp(-4.0, 4.0))
            # From the same start as the cycle, not one the wander scales: under the lock, the
            # same place as the target's.
            cycles = torch.cumsum(increment * wander.double(), dim=-1) + start_turn + offset
            cycles = torch.remainder(cycles, 2.0)
            self.irregular_cycles = cycles
            # +-1 at the pulses of alternate cycles (a cosine at f0 / 2 between them): pulse k moves by
            # -+ALTERNATION_PERIOD / 2 of a period, so the periods alternate 1 -+ ALTERNATION_PERIOD.
            half = torch.cos(math.pi * cycles)
            warped = torch.remainder(cycles - 0.5 * ALTERNATION_PERIOD * half, 1.0)
            # The warp and the wander raise the pitch by up to this much: no harmonic past the top. (The
            # warped cycle's own rate at each sample, as tight as it gets, left 24-33 dB under the whole
            # in the top margin; the wander's at each sample with the warp's peak, 53-75 dB.)
            top_f0 = f0 * (1 + 0.5 * math.pi * ALTERNATION_PERIOD) * 2 ** (4 * ROUGHNESS_CENTS / 1200)
            gain = (1 + ALTERNATION_AMP * half.float()) * (1 + ROUGHNESS_AM * rough).clamp(min=0)
            # At the pulses, where it counts, ``half`` is +-1.
            norm = math.sqrt((1 + ALTERNATION_AMP ** 2) * (1 + ROUGHNESS_AM ** 2))
            pulses.append(
                chunked_pulse(warped, top_f0, self.aligned_phases, start, self.taper_hz, samples) * gain / norm
            )
        white = torch.randn_like(f0)
        noises = [white]
        for harmonic in range(1, self.noise_harmonics + 1):
            theta = (2 * math.pi * torch.remainder(harmonic * turns, 1.0)).float()
            noises += [white * torch.cos(theta), white * torch.sin(theta)]
        breath = torch.randn_like(f0).unsqueeze(1) if self.breath_noise else None
        return torch.stack(pulses, dim=1), torch.stack(noises, dim=1), breath

    def _refine_f0(self, level, f0):
        """``f0`` [B, T] (0 unvoiced) moved, where voiced, to the ratio of it
        whose harmonics read the most of the log mel ``level`` [B, mels, T]
        (``MEL_F0_*``), ``PEAK_FRAMES`` frames at a time."""
        ratio = torch.cat([self._f0_ratio(level[..., a:a + PEAK_FRAMES], f0[:, a:a + PEAK_FRAMES])
                           for a in range(0, f0.shape[-1], PEAK_FRAMES)], dim=-1)
        ratio = torch.where(f0 > 0, ratio, torch.ones_like(f0))
        half = MEL_F0_MEDIAN // 2
        ratio = F.pad(ratio.unsqueeze(1), (half, half), mode="replicate").squeeze(1)
        return f0 * ratio.unfold(-1, MEL_F0_MEDIAN, 1).median(-1).values

    def _f0_ratio(self, level, f0):
        mels = self.f0_mels
        harmonics = torch.arange(1, MEL_F0_HARMONICS + 1, device=f0.device, dtype=f0.dtype).view(1, 1, -1, 1)
        hz = self.f0_ratios.view(-1, 1, 1, 1) * f0.unsqueeze(0).unsqueeze(2) * harmonics  # [R, B, K, T]
        upper = torch.searchsorted(mels, hz.clamp(mels[0], mels[-1]).contiguous()).clamp(1, len(mels) - 1)
        lower = upper - 1
        t = ((hz - mels[lower]) / (mels[upper] - mels[lower])).clamp(0, 1)
        source = level.unsqueeze(0).expand(hz.shape[0], -1, -1, -1)
        read = torch.lerp(source.gather(2, lower), source.gather(2, upper), t)
        weight = (hz < MEL_F0_TOP_HZ).to(read.dtype) / harmonics
        score = (read * weight).sum(2) / weight.sum(2).clamp(min=1e-6)  # [R, B, T]
        return self.f0_ratios[score.argmax(0)]

    def _peak_levels(self, level, cf0, centre):
        """The log mel ``level`` [B, mels, T] at its peaks within
        ``PEAK_REACH`` of ``cf0`` [B, T] of the two harmonics either side of
        each band centre, interpolated to it -> [B, bands, T]: as the pitch
        moves, no jump from one harmonic to the next. Where no mel band is
        that close to either, its peak within half of ``cf0`` of the centre,
        and where none is either (a wide high band) ``centre`` [B, bands, T]. ``PEAK_FRAMES`` frames at
        a time: whole, a long clip's [bands, mels, frames] took 450 MB."""
        return torch.cat([
            self._peak_chunk(level[..., a:a + PEAK_FRAMES], cf0[:, a:a + PEAK_FRAMES], centre[..., a:a + PEAK_FRAMES])
            for a in range(0, level.shape[-1], PEAK_FRAMES)
        ], dim=-1)

    def _peak_chunk(self, level, cf0, centre):
        f0 = cf0.clamp(min=SOURCE_F0_FLOOR).unsqueeze(1).unsqueeze(1)  # [B, 1, 1, T]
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

    def _cycle_steps(self, steps, samples, voiced):
        """[B, 4, steps]: the cosine and sine of the cycle and of its double at
        each control step's centre, zero outside voiced frames."""
        centre = ((torch.arange(steps, device=voiced.device) - self.margin) * self.control_hop).clamp(0, samples - 1)
        theta = 2 * math.pi * self.cycle_turns[:, centre].float()
        gate = self._to_steps(voiced.float().unsqueeze(1), steps)
        return torch.stack((theta.cos(), theta.sin(), (2 * theta).cos(), (2 * theta).sin()), dim=1) * gate

    def _controls(self, mel, cf0, voiced, contrast, steps, cycle=None):
        """Nagi's head outputs and features, and the extra head's [B,
        sum(extra_splits), steps] (None without one), in FP32."""
        inputs = [mel, torch.log(cf0.clamp(min=SOURCE_F0_FLOOR) / 200.0).unsqueeze(1),
                  voiced.unsqueeze(1).to(mel.dtype)]
        if self.contrast is not None:
            if contrast is None:
                contrast = mel.new_zeros(mel.shape[0], self.contrast.bands + 1, mel.shape[-1])
            inputs.append(contrast.to(mel.dtype))
        x = self.embed(torch.cat(inputs, dim=1))
        x = self.input_norm(x.transpose(1, 2)).transpose(1, 2)
        for block in self.blocks:
            x = block(x)
        x = self.project(self.output_norm(x.transpose(1, 2))).transpose(1, 2)
        x = self._to_steps(x, steps, "cubic")
        if self.cycle_input is not None:
            x = x + self.cycle_input(cycle.to(x.dtype))
        for block in self.control_blocks:
            x = block(x)
        x_norm = self.control_norm(x.transpose(1, 2))
        controls = self.head(x_norm).transpose(1, 2).float()
        extra = self.extra_head(x_norm).transpose(1, 2).float() if self.extra_head is not None else None
        return controls, x, extra

    def _pulse_kernels(self, log_gain, scatter, turn, irregular=None, regular_only=False):
        """Band values [B, bands, L] -> each pulse's taps [B, L, 2 or 3,
        pulse_taps], from lag ``-pulse_pre`` on; their powers add up to the
        filter's: the irregular pulse takes a sigmoid of ``irregular`` of it
        per frequency, the aligned and the scattered the rest as Nagi shares
        it. Without ``irregular``, or ``regular_only`` (the aligned and the
        scattered pulse sharing the whole of it), Nagi's kernels."""
        if irregular is None or regular_only:
            return super()._pulse_kernels(log_gain, scatter, turn)
        magnitude = torch.exp(torch.einsum("brl,rf->blf", log_gain, self.band_bins))
        phase = torch.einsum("brl,rf->blf", log_gain, self.phase_bins)
        phase = phase + torch.einsum("brl,rf->blf", turn, self.band_bins)
        angle = 0.5 * math.pi * torch.einsum("brl,rf->blf", torch.sigmoid(scatter), self.band_bins)
        share = torch.einsum("brl,rf->blf", torch.sigmoid(irregular), self.band_bins)
        regular = magnitude * (1 - share).clamp(min=0).sqrt()
        response = torch.polar(
            torch.stack((regular * torch.cos(angle), regular * torch.sin(angle), magnitude * share.sqrt()), dim=2),
            phase.unsqueeze(2).expand(-1, -1, 3, -1),
        )
        return self._taps(torch.fft.irfft(response, n=self.pulse_fft))

    def _breath_kernels(self, log_gain):
        """Band gains [B, bands, L] -> minimum-phase taps [B, L, 1, pulse_taps]."""
        magnitude = torch.exp(torch.einsum("brl,rf->blf", log_gain, self.band_bins))
        phase = torch.einsum("brl,rf->blf", log_gain, self.phase_bins)
        return self._taps(torch.fft.irfft(torch.polar(magnitude, phase), n=self.pulse_fft).unsqueeze(2))

    def _taps(self, response):
        taps = torch.cat((response[..., -self.pulse_pre:], response[..., :self.pulse_taps - self.pulse_pre]), dim=-1)
        return taps * self.pulse_fade

    def forward(self, mel, f0, contrast=None, target=None, return_harmonic=False):
        """As ``Nagi.forward``; ``return_harmonic`` gives the regular pulses
        (see the class), without the irregular one or the breath."""
        f0 = f0.float()
        if self.mel_f0:
            with torch.no_grad(), torch.autocast(mel.device.type, enabled=False):
                f0 = self._refine_f0(mel.float() * self.mel_std + self.mel_mean, f0)
        samples = f0.shape[-1] * self.hop_length
        hop, margin = self.control_hop, self.margin
        steps = samples // hop + 2 * margin + 1
        voiced = f0 > 0
        cf0 = continuous_f0(f0)
        device = mel.device.type
        with torch.no_grad(), torch.autocast(device, enabled=False):
            pulses, noises, breath = self._sources(
                cf0, samples, None if target is None else target.reshape(len(f0), -1)
            )
            cycle = self._cycle_steps(steps, samples, voiced) if self.cycle_input is not None else None
        controls, features, extra = self._controls(mel, cf0, voiced, contrast, steps, cycle)
        with torch.autocast(device, enabled=False):
            level = mel.float() * self.mel_std + self.mel_mean
            frames = torch.cat((torch.einsum("bmt,mr->brt", level, self.mel_shortcut),
                                voiced.unsqueeze(1).float()), dim=1)
            shortcut = self._to_steps(frames, steps)
            if self.breath_noise:
                breath_level = self._to_steps(band_mean_levels(level, self.breath_shortcut), steps)
            pulse_level = shortcut[:, :self.bands]
            if self.peak_shortcut:
                pulse_level = self._to_steps(self._peak_levels(level, cf0, frames[:, :self.bands]), steps)
            tract, scatter, turn, noise, modulation = controls.split(self.splits, dim=1)
            irregular = breath_gain = None
            if extra is not None:
                irregular, breath_gain = extra.split(self.extra_splits, dim=1)
            log_pulse = (
                pulse_level + tract - UNVOICED_DROP * (1 - shortcut[:, -1:])
            ).clamp(*LOG_GAIN_RANGE)
            blocks = slice(margin - 1, steps - margin + 1)
            log_pulse, scatter, turn = log_pulse[..., blocks], scatter[..., blocks], turn[..., blocks]
            irregular = irregular[..., blocks] if self.irregular_source else None

            def pulse_design(regular_only=False):
                return lambda a, b: self._pulse_kernels(
                    log_pulse[..., a:b], scatter[..., a:b], turn[..., a:b],
                    None if irregular is None else irregular[..., a:b], regular_only,
                )
            ratio, noise_hop = self.noise_ratio, self.noise_hop
            noise_level = self._to_steps(frames[:, self.bands:self.bands + self.noise_bands], steps * ratio,
                                         hop=noise_hop)
            log_noise = (noise_level + self._noise_steps(noise)).clamp(*LOG_GAIN_RANGE)
            modulation = self._noise_steps(modulation).reshape(
                mel.shape[0], 2 * self.noise_harmonics, self.noise_bands, steps * ratio
            )
            noise_blocks = slice(margin * ratio - 1, margin * ratio + samples // noise_hop + 2)
            log_noise, modulation = log_noise[..., noise_blocks], modulation[..., noise_blocks]
            count = log_pulse.shape[-1]
            harmonic = self._overlap_add(self._filtered(
                pulses, pulse_design(), count, self.pulse_taps, self.pulse_pre, hop,
            ), self.window, hop, samples)
            regular = harmonic
            if return_harmonic and self.irregular_source:
                regular = self._overlap_add(self._filtered(
                    pulses[:, :2], pulse_design(True), count, self.pulse_taps, self.pulse_pre, hop,
                ), self.window, hop, samples)
            audio = harmonic + self._overlap_add(self._filtered(
                noises, lambda a, b: self._noise_kernels(log_noise[..., a:b], modulation[..., a:b]),
                log_noise.shape[-1], self.noise_taps, self.noise_taps // 2, noise_hop,
            ), self.noise_window, noise_hop, samples)
            if self.breath_noise:
                # Over the mel at every frame, voiced or not: aspiration rides on voicing too.
                log_breath = (breath_level + PULSE_GAIN_BIAS + breath_gain).clamp(*LOG_GAIN_RANGE)
                log_breath = log_breath[..., blocks]
                audio = audio + self._overlap_add(self._filtered(
                    breath, lambda a, b: self._breath_kernels(log_breath[..., a:b]), count, self.pulse_taps,
                    self.pulse_pre, hop,
                ), self.window, hop, samples)
        if self.free_head is not None:
            log_bound = shortcut[:, self.bands + self.noise_bands:-1] + self.free_log_bound
            if self.free_headroom is not None:
                log_bound = log_bound + FREE_HEADROOM * torch.tanh(self.free_headroom).view(1, -1, 1) * (
                    1 - shortcut[:, -1:])
            with torch.no_grad(), torch.autocast(device, enabled=False):
                carriers = self._carriers(steps)
                analysis = torch.cat((
                    self._analysis(noises[:, 0]) / self.atom_norm, self._heard(audio, log_bound, carriers),
                ), dim=1)
            free = self._free_controls(features, analysis)
            with torch.autocast(device, enabled=False):
                extra_audio = self._free(free, log_bound, carriers, samples)
                if self.free_keep is not None:
                    extra_audio = extra_audio * self.free_keep.to(extra_audio.dtype)
                audio = audio + extra_audio
        if return_harmonic:
            return audio.unsqueeze(1), regular.unsqueeze(1)
        return audio.unsqueeze(1)
