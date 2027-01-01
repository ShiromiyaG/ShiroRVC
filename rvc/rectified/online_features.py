"""Batched GPU feature extraction for on-the-fly rectified-flow training.

DataLoader workers return lightweight cropped ``RawFlowItem``s (raw audio with
boundary-exact reflection margin, content, pitch, and optional pre-extracted
1D curves). ``collate_raw_flow`` packs them into a ``RawFlowBatch`` with CPU
group metadata so ``OnlineFlowFeaturizer`` runs ``LogMel``, ``BandContrast``,
and (when not pre-extracted) ``frame_energy`` / ``aperiodicity`` / ``tension``
in batched FP32 on the training device with zero host-device synchronisations.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from rvc.lib.algorithm.energy import frame_energy
from rvc.rectified.aperiodicity import aperiodicity_and_tension
from rvc.rectified.chouwagan import CONTRAST_SCALE, BandContrast
from rvc.rectified.common import (
    FEATURE_RATE,
    SMOOTH_SECONDS,
    TENSION_SMOOTH_SECONDS,
    smooth_curve,
)
from rvc.rectified.flow import Conditioning
from rvc.rectified.mel import LogMel


def stft_margin_samples(config: dict) -> int:
    """Samples of audio context needed on each side of a cropped segment so
    batched ``LogMel`` and ``BandContrast`` match full-clip STFT bit-for-bit."""
    data = config["data"]
    flow = config.get("flow", {})
    hop = int(data["hop_length"])
    win_length = int(data["win_length"])
    key_shift_range = float(flow.get("key_shift_range", 0.0))
    low_stretch = float(flow.get("time_stretch_range", (1.0, 1.0))[0])
    min_hop = max(1, int(round(hop * min(1.0, low_stretch))))
    max_win = int(round(win_length * (2.0 ** (abs(key_shift_range) / 12.0))))
    mel_half = max(0, (max_win - min_hop + 1) // 2)
    # BandContrast uses fft_size = 4 * hop_length, so pad = 2 * hop_length - hop // 2.
    contrast_half = 2 * hop
    return max(mel_half, contrast_half) + 4


def curve_margin_samples(config: dict) -> int:
    """Extra samples on each side when computing 1D curves on GPU without cache."""
    sr = int(config["data"]["sample_rate"])
    tension = bool(config.get("flow", {}).get("model", {}).get("tension", False))
    smooth_s = TENSION_SMOOTH_SECONDS if tension else SMOOTH_SECONDS
    # Half the smoothing window + half the 40 ms STFT window + 1 feature frame safety.
    return int(math.ceil((0.5 * smooth_s + 0.02 + 2.0 / FEATURE_RATE) * sr))


class RawFlowItem(NamedTuple):
    """Lightweight worker output for GPU batched featurization."""

    audio: torch.Tensor          # [length * hop + 2 * margin], float32
    zero_left: int               # samples at start of ``audio`` outside [0, clip_len)
    valid_end: int               # sample index in ``audio`` where real clip ends
    length: int                  # target mel frames L
    content: torch.Tensor        # [L, C], float16 or float32
    own_f0: torch.Tensor         # [L], unshifted pitch at mel rate, float32
    key_shift: float
    speed: float
    hop: int
    speaker: int
    # Pre-extracted 1D curves at mel rate [L] (None when computed on GPU).
    energy: torch.Tensor | None = None
    breathiness: torch.Tensor | None = None
    tension: torch.Tensor | None = None
    # Fallback metadata when curves are computed on GPU (None when pre-extracted).
    source_f0: torch.Tensor | None = None          # [feat_T], float32 at FEATURE_RATE
    curve_audio_offset: int = 0                    # sample offset in ``audio`` for feat frame 0
    curve_feat_frames: int = 0                     # number of FEATURE_RATE frames covered
    curve_pos_origin: float = 0.0                  # mel frame 0 position in local FEATURE_RATE frames


class RawFlowBatch(NamedTuple):
    """Collated batch of ``RawFlowItem``s ready for ``OnlineFlowFeaturizer``."""

    audio: torch.Tensor                 # [B, max_samples], float32
    zero_left: torch.Tensor             # [B], int64
    valid_end: torch.Tensor             # [B], int64
    lengths: torch.Tensor               # [B], int64
    content: torch.Tensor               # [B, T, C], float16 or float32
    own_f0: torch.Tensor                # [B, T], float32
    key_shift: torch.Tensor             # [B], float32
    speed: torch.Tensor                 # [B], float32
    speaker: torch.Tensor               # [B], int64
    mask: torch.Tensor                  # [B, 1, T], float32
    # CPU metadata for zero-sync grouping on GPU:
    # mel_groups: tuple of (key_shift_float, hop_int, item_indices_tuple, max_frames_in_group)
    # hop_groups: tuple of (hop_int, item_indices_tuple, max_frames_in_group) for BandContrast
    groups: tuple[tuple[float, int, tuple[int, ...], int], ...]
    hop_groups: tuple[tuple[int, tuple[int, ...], int], ...]
    # Pre-extracted curves [B, T] or None:
    energy: torch.Tensor | None
    breathiness: torch.Tensor | None
    tension: torch.Tensor | None
    # Fallback GPU curve inputs (None when pre-extracted):
    source_f0: torch.Tensor | None
    curve_audio_offset: torch.Tensor | None
    curve_feat_frames: int
    curve_pos_left: torch.Tensor | None
    curve_pos_right: torch.Tensor | None
    curve_pos_weight: torch.Tensor | None

    def to(self, device, non_blocking: bool = False) -> "RawFlowBatch":
        def mv(x):
            return x.to(device, non_blocking=non_blocking) if torch.is_tensor(x) else x

        return RawFlowBatch(
            audio=mv(self.audio),
            zero_left=mv(self.zero_left),
            valid_end=mv(self.valid_end),
            lengths=mv(self.lengths),
            content=mv(self.content),
            own_f0=mv(self.own_f0),
            key_shift=mv(self.key_shift),
            speed=mv(self.speed),
            speaker=mv(self.speaker),
            mask=mv(self.mask),
            groups=self.groups,
            hop_groups=self.hop_groups,
            energy=mv(self.energy),
            breathiness=mv(self.breathiness),
            tension=mv(self.tension),
            source_f0=mv(self.source_f0),
            curve_audio_offset=mv(self.curve_audio_offset),
            curve_feat_frames=self.curve_feat_frames,
            curve_pos_left=mv(self.curve_pos_left),
            curve_pos_right=mv(self.curve_pos_right),
            curve_pos_weight=mv(self.curve_pos_weight),
        )


def collate_raw_flow(
    batch: list[RawFlowItem],
    frames: int | None = None,
    multiple: int = 1,
    sample_rate: int = 48000,
    content_scale: torch.Tensor | None = None,
) -> RawFlowBatch:
    """Collate ``RawFlowItem``s into a ``RawFlowBatch``."""
    size = len(batch)
    lengths = [item.length for item in batch]
    T = frames or -(-max(lengths) // multiple) * multiple
    max_samples = max(item.audio.shape[0] for item in batch)

    audio = torch.zeros((size, max_samples), dtype=torch.float32)
    zero_left = torch.empty(size, dtype=torch.long)
    valid_end = torch.empty(size, dtype=torch.long)
    c_dtypes = {item.content.dtype for item in batch}
    if len(c_dtypes) == 1:
        content_dtype = batch[0].content.dtype
    elif torch.float32 in c_dtypes:
        content_dtype = torch.float32
    else:
        content_dtype = torch.float16
    scale_t = (
        torch.as_tensor(content_scale, dtype=torch.float32).view(1, -1)
        if content_scale is not None
        else None
    )
    content = torch.zeros((size, T, batch[0].content.shape[-1]), dtype=content_dtype)
    own_f0 = torch.zeros((size, T), dtype=torch.float32)
    mask = torch.zeros((size, 1, T), dtype=torch.float32)

    has_curves = batch[0].energy is not None
    if has_curves:
        energy = torch.full((size, T), -1.0, dtype=torch.float32)
        breathiness = torch.ones((size, T), dtype=torch.float32)
        tension = torch.zeros((size, T), dtype=torch.float32)
        source_f0 = None
        curve_audio_offset = None
        max_feat_frames = 0
        curve_pos_left = curve_pos_right = curve_pos_weight = None
    else:
        energy = breathiness = tension = None
        max_feat_frames = max(item.curve_feat_frames for item in batch)
        source_f0 = torch.zeros((size, max_feat_frames), dtype=torch.float32)
        curve_audio_offset = torch.zeros(size, dtype=torch.long)
        curve_pos_left = torch.zeros((size, T), dtype=torch.long)
        curve_pos_right = torch.zeros((size, T), dtype=torch.long)
        curve_pos_weight = torch.zeros((size, T), dtype=torch.float32)

    grouped: dict[tuple[float, int], list[int]] = {}
    hop_grouped: dict[int, list[int]] = {}
    for i, item in enumerate(batch):
        n = item.length
        a_len = item.audio.shape[0]
        audio[i, :a_len] = item.audio
        zero_left[i] = item.zero_left
        valid_end[i] = item.valid_end
        item_c = item.content
        if item_c.dtype == torch.int8 and content_dtype != torch.int8:
            if scale_t is None:
                raise ValueError("Mixed int8/float batch requires content_scale to dequantize.")
            item_c = (item_c.float() * scale_t).to(content_dtype)
        elif item_c.dtype != content_dtype:
            item_c = item_c.to(content_dtype)
        content[i, :n] = item_c
        own_f0[i, :n] = item.own_f0
        mask[i, :, :n] = 1.0

        # Group exact (key_shift, hop) pairs for LogMel and hop-only for BandContrast.
        key = (round(float(item.key_shift), 6), int(item.hop))
        grouped.setdefault(key, []).append(i)
        hop_grouped.setdefault(int(item.hop), []).append(i)

        if has_curves:
            energy[i, :n] = item.energy
            breathiness[i, :n] = item.breathiness
            tension[i, :n] = item.tension
        else:
            ft = item.curve_feat_frames
            sf0 = item.source_f0
            copy_ft = min(ft, sf0.shape[0])
            source_f0[i, :copy_ft] = sf0[:copy_ft]
            curve_audio_offset[i] = item.curve_audio_offset
            pos = (
                torch.arange(n, dtype=torch.float64) * item.hop * FEATURE_RATE / sample_rate
                + item.curve_pos_origin
            ).clamp(min=0.0, max=max(0, ft - 1))
            left_i = pos.floor().long()
            right_i = (left_i + 1).clamp(max=max(0, ft - 1))
            curve_pos_left[i, :n] = left_i
            curve_pos_right[i, :n] = right_i
            curve_pos_weight[i, :n] = (pos - left_i).float()

    groups = tuple(
        (ks, hop, tuple(idxs), max(lengths[j] for j in idxs))
        for (ks, hop), idxs in grouped.items()
    )
    hop_groups = tuple(
        (hop, tuple(idxs), max(lengths[j] for j in idxs))
        for hop, idxs in hop_grouped.items()
    )
    return RawFlowBatch(
        audio=audio,
        zero_left=zero_left,
        valid_end=valid_end,
        lengths=torch.tensor(lengths, dtype=torch.long),
        content=content,
        own_f0=own_f0,
        key_shift=torch.tensor([item.key_shift for item in batch], dtype=torch.float32),
        speed=torch.tensor([item.speed for item in batch], dtype=torch.float32),
        speaker=torch.tensor([item.speaker for item in batch], dtype=torch.long),
        mask=mask,
        groups=groups,
        hop_groups=hop_groups,
        energy=energy,
        breathiness=breathiness,
        tension=tension,
        source_f0=source_f0,
        curve_audio_offset=curve_audio_offset,
        curve_feat_frames=max_feat_frames,
        curve_pos_left=curve_pos_left,
        curve_pos_right=curve_pos_right,
        curve_pos_weight=curve_pos_weight,
    )


#: Fixed chunk size for ``torch.fft.rfft`` on CUDA so cuFFT reuses a single
#: cached plan per ``n_fft`` regardless of varying batch/frame counts.
RFFT_CHUNK = 512


def _chunked_rfft_abs(frames_2d: torch.Tensor, n_fft: int, chunk: int = RFFT_CHUNK) -> torch.Tensor:
    """Magnitude of 1D real FFT on ``[N, win_length]`` in fixed ``chunk``-row
    slices so CUDA cuFFT never recompiles plans as ``N = G * T`` varies."""
    n = frames_2d.shape[0]
    if frames_2d.device.type != "cuda" or n == 0:
        return torch.fft.rfft(frames_2d, n=n_fft, dim=-1).abs()
    rem = n % chunk
    work = F.pad(frames_2d, (0, 0, 0, chunk - rem)) if rem else frames_2d
    out = torch.empty((work.shape[0], n_fft // 2 + 1), device=frames_2d.device, dtype=torch.float32)
    for start in range(0, work.shape[0], chunk):
        out[start : start + chunk] = torch.fft.rfft(work[start : start + chunk], n=n_fft, dim=-1).abs()
    return out[:n]


class OnlineFlowFeaturizer(nn.Module):
    """Computes log-mel, optional ``BandContrast``, and fallback 1D curves in
    batched FP32 on the training device from a ``RawFlowBatch``."""

    def __init__(self, config: dict, margin: int, content_scale=None):
        super().__init__()
        self.data = config["data"]
        self.sample_rate = int(self.data["sample_rate"])
        self.hop = int(self.data["hop_length"])
        self.margin = int(margin)
        self.mel = LogMel.from_config(self.data)
        flow_model = config["flow"]["model"]
        self.tension = bool(flow_model.get("tension", False))
        edges = flow_model.get("contrast_band_edges")
        self.contrast = BandContrast(self.sample_rate, self.hop, edges) if edges else None
        self.out_channels = int(self.data["n_mels"]) + (self.contrast.bands if self.contrast is not None else 0)
        if content_scale is not None:
            self.register_buffer(
                "content_scale",
                torch.as_tensor(content_scale, dtype=torch.float32).view(1, 1, -1),
                persistent=False,
            )
        else:
            self.content_scale = None
        self._window_cache: dict[tuple[int, str, int | None], torch.Tensor] = {}

    def _hann(self, win_length: int, device: torch.device) -> torch.Tensor:
        if win_length == self.mel.win_length and self.mel.window.device == device:
            return self.mel.window
        key = (win_length, device.type, device.index)
        win = self._window_cache.get(key)
        if win is None:
            win = torch.hann_window(win_length, device=device, dtype=torch.float32)
            self._window_cache[key] = win
        return win

    def _group_mel(self, audio_g: torch.Tensor, key_shift: float, hop: int, frames: int) -> torch.Tensor:
        """Compute ``LogMel`` on pre-reflect-padded ``audio_g`` [G, samples] -> [G, n_mels, frames]."""
        factor = 2.0 ** (key_shift / 12.0)
        n_fft = int(round(self.mel.n_fft * factor))
        win_length = int(round(self.mel.win_length * factor))
        window = self._hann(win_length, audio_g.device)
        pad = win_length - hop
        pad_l = pad // 2
        pad_r = pad - pad_l
        start_s = self.margin - pad_l
        end_s = self.margin + frames * hop + pad_r
        if start_s < 0:
            x = F.pad(audio_g, (-start_s, max(0, end_s - audio_g.shape[-1])))
            x = x[:, : end_s - start_s]
        else:
            if end_s > audio_g.shape[-1]:
                x = F.pad(audio_g[:, start_s:], (0, end_s - audio_g.shape[-1]))
            else:
                x = audio_g[:, start_s:end_s]
        # Frame with unfold + fixed-chunk rfft so cuFFT never re-plans for varying G*T.
        frames_w = x.float().unfold(-1, win_length, hop)  # [G, T_avail, win_length]
        if frames_w.shape[1] < frames:
            frames_w = F.pad(frames_w, (0, 0, 0, frames - frames_w.shape[1]))
        else:
            frames_w = frames_w[:, :frames]
        frames_w = frames_w * window
        g_size = frames_w.shape[0]
        spec = _chunked_rfft_abs(frames_w.reshape(g_size * frames, win_length), n_fft)
        spec = spec.view(g_size, frames, n_fft // 2 + 1).transpose(1, 2)  # [G, bins, frames]
        if n_fft != self.mel.n_fft:
            bins = self.mel.n_fft // 2 + 1
            spec = F.pad(spec, (0, 0, 0, max(0, bins - spec.shape[1])))[:, :bins]
            spec = spec * (self.mel.win_length / win_length)
        return torch.log(torch.clamp(self.mel.basis @ spec.float(), min=1e-5))

    def _group_contrast(
        self,
        audio_g: torch.Tensor,
        zero_left_g: torch.Tensor,
        valid_end_g: torch.Tensor,
        own_f0_g: torch.Tensor,
        hop: int,
        scales_g: torch.Tensor,
    ) -> torch.Tensor:
        """Compute ``BandContrast`` / ``CONTRAST_SCALE`` on ``audio_g`` [G, samples]
        for a whole hop-group with per-item ``scales_g`` [G], masking out-of-clip
        samples to zero, using chunked ``rfft`` and bin-centric ``scatter_reduce_``."""
        G, frames = own_f0_g.shape
        own_f0_g = own_f0_g.float()
        voiced = own_f0_g > 0
        if not voiced.any():
            return own_f0_g.new_zeros((G, self.contrast.bands, frames))
        fft_size = self.contrast.fft_size
        pad = fft_size // 2 - hop // 2
        start_s = self.margin - pad
        end_s = self.margin + frames * hop + pad
        if start_s < 0:
            pad_pre = -start_s
            work = F.pad(audio_g, (pad_pre, max(0, end_s - audio_g.shape[-1])))
            seg = work[:, : end_s - start_s]
            pos = torch.arange(start_s, end_s, device=audio_g.device)
        else:
            if end_s > audio_g.shape[-1]:
                seg = F.pad(audio_g[:, start_s:], (0, end_s - audio_g.shape[-1]))
            else:
                seg = audio_g[:, start_s:end_s]
            pos = torch.arange(start_s, end_s, device=audio_g.device)
        in_clip = (pos.unsqueeze(0) >= zero_left_g.unsqueeze(1)) & (pos.unsqueeze(0) < valid_end_g.unsqueeze(1))
        seg = torch.where(in_clip, seg, 0.0).float()

        frames_w = seg.unfold(-1, fft_size, hop)
        if frames_w.shape[1] < frames:
            frames_w = F.pad(frames_w, (0, 0, 0, frames - frames_w.shape[1]))
        else:
            frames_w = frames_w[:, :frames]
        frames_w = frames_w * self.contrast.window
        spec = _chunked_rfft_abs(frames_w.reshape(G * frames, fft_size), fft_size)
        log_spec = torch.log(spec.view(G, frames, fft_size // 2 + 1) + 1e-5)  # [G, frames, bins]

        # Bin-centric scatter_reduce amax for harmonic peaks (O(1) in f0.max(), no width loop).
        device = own_f0_g.device
        size = log_spec.shape[-1]
        bin_hz = self.contrast.bin_hz
        scales_g = scales_g.float()
        top_b = self.contrast.top / scales_g  # [G]
        low = float(own_f0_g[voiced].min().clamp(min=50.0 / float(scales_g.max().item())).item())
        max_h = max(1, int(float(top_b.max().item()) / low))

        f0_safe = own_f0_g.clamp_min(1.0)
        bins_idx = torch.arange(size, device=device, dtype=torch.float32)  # [bins]
        freqs = bins_idx * bin_hz
        nearest_h = torch.round(freqs[None, None, :] / f0_safe.unsqueeze(-1)).long()
        centre_bin = torch.round(nearest_h.float() * f0_safe.unsqueeze(-1) / bin_hz)
        half_w = (0.25 * f0_safe / bin_hz).unsqueeze(-1)
        in_peak = (
            voiced.unsqueeze(-1)
            & (nearest_h >= 1)
            & (nearest_h <= max_h)
            & ((bins_idx[None, None, :] - centre_bin).abs() <= half_w)
        )
        h_idx = torch.where(in_peak, nearest_h, 0)
        peak_buf = torch.full((G, frames, max_h + 1), -1e4, device=device, dtype=torch.float32)
        peak_buf.scatter_reduce_(2, h_idx, log_spec, reduce="amax", include_self=True)
        peak_val = peak_buf[:, :, 1:]  # [G, frames, max_h]

        harmonics = torch.arange(1, max_h + 1, device=device, dtype=torch.float32)
        peaks_hz = own_f0_g.unsqueeze(-1) * harmonics
        valid = voiced.unsqueeze(-1) & (peaks_hz + 0.5 * own_f0_g.unsqueeze(-1) < top_b[:, None, None])

        # Ensure every valid harmonic's own centre bin is always included even if f0 < bin_hz.
        exact_centre = torch.round(peaks_hz / bin_hz).long().clamp(0, size - 1)
        peak_val = torch.maximum(peak_val, log_spec.gather(-1, exact_centre))

        v_pos = ((peaks_hz + 0.5 * own_f0_g.unsqueeze(-1)) / bin_hz).clamp(0, size - 1)
        lower = v_pos.floor().long().clamp(max=size - 2)
        weight = v_pos - lower
        valley_val = log_spec.gather(-1, lower) * (1.0 - weight) + log_spec.gather(-1, lower + 1) * weight

        band_idx = torch.bucketize(peaks_hz * scales_g[:, None, None], self.contrast.band_edges)
        diff = (peak_val - valley_val).masked_fill(~valid, 0.0)
        sum_b = own_f0_g.new_zeros((G, frames, self.contrast.bands))
        cnt_b = own_f0_g.new_zeros((G, frames, self.contrast.bands))
        sum_b.scatter_add_(2, band_idx, diff)
        cnt_b.scatter_add_(2, band_idx, valid.to(torch.float32))
        return (sum_b / cnt_b.clamp(min=1.0)).transpose(1, 2) / CONTRAST_SCALE

    def _batch_curves(self, batch: RawFlowBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute ``(energy, breathiness, tension)`` [B, T] on GPU when not pre-extracted."""
        device = batch.audio.device
        B, T = batch.own_f0.shape
        feat_hop = self.sample_rate // FEATURE_RATE
        feat_frames = batch.curve_feat_frames
        need_samples = feat_frames * feat_hop

        # Gather aligned curve audio [B, need_samples] from batch.audio without CPU syncs.
        max_audio = batch.audio.shape[1]
        pos = torch.arange(need_samples, device=device).unsqueeze(0) + batch.curve_audio_offset.unsqueeze(1)
        in_bounds = (pos >= batch.zero_left.unsqueeze(1)) & (pos < batch.valid_end.unsqueeze(1)) & (pos < max_audio)
        gathered = batch.audio.gather(1, pos.clamp(0, max_audio - 1))
        curve_audio = torch.where(in_bounds, gathered, 0.0)

        energy_100 = smooth_curve(frame_energy(curve_audio, self.sample_rate, feat_frames))
        ap_100, tr_100 = aperiodicity_and_tension(
            curve_audio, self.sample_rate, batch.source_f0, feat_frames, need_tension=self.tension
        )
        breath_100 = smooth_curve(ap_100)
        strain_100 = (
            smooth_curve(tr_100, TENSION_SMOOTH_SECONDS)
            if self.tension
            else torch.zeros_like(breath_100)
        )

        left_i = batch.curve_pos_left
        right_i = batch.curve_pos_right
        w = batch.curve_pos_weight
        mask_2d = batch.mask.squeeze(1) > 0.5

        def _interp(c100: torch.Tensor, pad_val: float) -> torch.Tensor:
            vals = c100.gather(1, left_i) * (1.0 - w) + c100.gather(1, right_i) * w
            return torch.where(mask_2d, vals, pad_val)

        return _interp(energy_100, -1.0), _interp(breath_100, 1.0), _interp(strain_100, 0.0)

    @torch.no_grad()
    def forward(self, batch: RawFlowBatch) -> tuple[torch.Tensor, Conditioning]:
        device = batch.audio.device
        B, T = batch.own_f0.shape
        n_mels = int(self.data["n_mels"])
        with torch.autocast(device.type, enabled=False):
            mel_out = torch.zeros((B, self.out_channels, T), device=device, dtype=torch.float32)
            for ks, hop, idxs, max_frames in batch.groups:
                idx = torch.tensor(idxs, device=device, dtype=torch.long)
                audio_g = batch.audio.index_select(0, idx)
                mel_out[idx, :n_mels, :max_frames] = self._group_mel(audio_g, ks, hop, max_frames)

            if self.contrast is not None:
                scales_all = torch.pow(2.0, batch.key_shift / 12.0)
                for hop, idxs, max_frames in batch.hop_groups:
                    idx = torch.tensor(idxs, device=device, dtype=torch.long)
                    mel_out[idx, n_mels:, :max_frames] = self._group_contrast(
                        batch.audio.index_select(0, idx),
                        batch.zero_left.index_select(0, idx),
                        batch.valid_end.index_select(0, idx),
                        batch.own_f0.index_select(0, idx)[:, :max_frames],
                        hop,
                        scales_all.index_select(0, idx),
                    )

            mel_out = mel_out * batch.mask
            f0 = batch.own_f0 * (2.0 ** (batch.key_shift / 12.0)).unsqueeze(-1) * batch.mask.squeeze(1)

            if batch.energy is not None:
                energy, breathiness, tension = batch.energy, batch.breathiness, batch.tension
            else:
                energy, breathiness, tension = self._batch_curves(batch)

            content = batch.content.float()
            if batch.content.dtype == torch.int8:
                if self.content_scale is None:
                    raise ValueError(
                        "OnlineFlowFeaturizer received int8 content without content_scale."
                    )
                content = content * self.content_scale

            inputs = Conditioning(
                content=content,
                f0=f0,
                energy=energy,
                speaker=batch.speaker,
                mask=batch.mask,
                breathiness=breathiness,
                key_shift=batch.key_shift,
                speed=batch.speed,
                tension=tension,
            )
            return mel_out, inputs
