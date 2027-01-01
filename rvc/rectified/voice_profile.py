"""Single-speaker Multi-Register Bank & F0-Band Physiological Style Profile.

Replaces the need for brittle content-FAISS retrieval or heavy reference encoders
in single-speaker Rectified Flow v3/v4 fine-tunes by providing two lightweight,
pure-PyTorch/NumPy mechanisms embedded directly into the exported checkpoint:

1. **Multi-Register Speaker Bank** (``register_bank``):
   Clusters a single speaker's clips into ``K`` vocal registers (e.g. chest /
   mid / mix / belt-head) using ``(log_f0, energy, tension)`` so each register
   learns its own ``speaker`` embedding, ``timbre_bank`` prototypes, and
   ``speaker_f0`` offset during fine-tuning. At inference, frames are smoothly
   routed across all ``K`` registers with continuous softmax weights — zero
   phonetic degradation and zero dependence on ``RefEncoderV4``.

2. **F0-Band Physiological Style Profile** (``style_profile``):
   Records the target singer's empirical quantile distributions of
   ``breathiness`` and ``tension`` across log-F0 bands. At inference, voiced
   frames are smoothly quantile-mapped from the source's distribution to the
   target singer's register-appropriate phonation profile while preserving
   phrasing, dynamics, and unvoiced consonants.
"""

from __future__ import annotations

import math
import os
from typing import Optional

import numpy as np
import torch
from torch.nn import functional as F

#: Minimum F0 (Hz) treated as voiced when extracting register and style stats.
MIN_VOICED_HZ = 40.0
#: Quantile probabilities stored per F0 band for piecewise-linear style mapping.
QUANTILE_PROBS = (0.10, 0.25, 0.50, 0.75, 0.90)
#: Default feature weights in standardized register space: pitch leads, loudness/drive split registers.
DEFAULT_WEIGHTS_3D = (1.5, 0.7, 0.7)
DEFAULT_WEIGHTS_2D = (1.5, 0.8)


def _kmeans_pp(x: np.ndarray, k: int, seed: int = 1234, iters: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic seeded k-means++ in pure NumPy. Returns ``(centroids, labels)``."""
    rng = np.random.default_rng(seed)
    n, d = x.shape
    centroids = np.empty((k, d), dtype=np.float64)
    first = int(rng.integers(0, n))
    centroids[0] = x[first]
    dist_sq = np.sum((x - centroids[0]) ** 2, axis=1)
    for c in range(1, k):
        total = float(dist_sq.sum())
        if total <= 1e-12:
            centroids[c] = x[int(rng.integers(0, n))]
        else:
            probs = dist_sq / total
            idx = int(rng.choice(n, p=probs))
            centroids[c] = x[idx]
        new_dist = np.sum((x - centroids[c]) ** 2, axis=1)
        dist_sq = np.minimum(dist_sq, new_dist)

    labels = np.zeros(n, dtype=np.int64)
    for _ in range(iters):
        dists = np.sum((x[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(dists, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k):
            members = x[labels == c]
            if len(members) > 0:
                centroids[c] = members.mean(axis=0)
    return centroids, labels


def _clip_curve_iterator(dataset, cached_dataset=None, max_clips: Optional[int] = None):
    """Yield ``(clip_idx, f0, energy, breathiness, tension)`` as 1D float32 NumPy arrays."""
    from rvc.rectified.feature_cache import item_path

    n = len(dataset.entries)
    indices = list(range(n))
    if max_clips is not None and n > max_clips:
        pick = np.linspace(0, n - 1, max_clips, dtype=int)
        indices = [int(i) for i in pick]

    # Fast path 1: read unaugmented .npz items from CachedFlowDataset
    if cached_dataset is not None:
        base_item_for_clip = {}
        for number, (clip, _frames, key_shift, speed) in enumerate(cached_dataset.items):
            if clip not in base_item_for_clip and abs(float(key_shift)) < 1e-6 and abs(float(speed) - 1.0) < 1e-4:
                base_item_for_clip[int(clip)] = number
        for clip in indices:
            number = base_item_for_clip.get(clip)
            if number is None:
                continue
            path = item_path(cached_dataset.folder, number)
            if not os.path.exists(path):
                continue
            with np.load(path) as saved:
                f0 = saved["f0"].astype(np.float32)
                energy = saved["energy"].astype(np.float32)
                breathiness = saved["breathiness"].astype(np.float32)
                tension = saved["tension"].astype(np.float32)
            yield clip, f0, energy, breathiness, tension
        return

    # General path: compute directly via RectifiedDataset (fast for single-speaker datasets)
    for clip in indices:
        audio, source_f0, _content, _sid = dataset.source(clip)
        hop = dataset.hop
        frames = min(audio.shape[0] // hop, max(1, int(round(source_f0.shape[0] * dataset.sample_rate / (100.0 * hop)))))
        if frames < 4:
            yield clip, np.zeros(1, dtype=np.float32), np.zeros(1, dtype=np.float32), np.ones(1, dtype=np.float32), np.zeros(1, dtype=np.float32)
            continue
        from rvc.rectified.common import f0_to_mel_rate

        audio_seg = audio[: frames * hop]
        f0 = f0_to_mel_rate(source_f0, frames, dataset.sample_rate, hop).numpy().astype(np.float32)
        energy = dataset._energy(audio_seg.unsqueeze(0), frames, hop)[0].numpy().astype(np.float32)
        breathiness, strain = dataset._breathiness_and_tension(
            audio_seg.unsqueeze(0), source_f0.unsqueeze(0), frames, hop
        )
        yield (
            clip,
            f0,
            energy,
            breathiness[0].numpy().astype(np.float32),
            strain[0].numpy().astype(np.float32),
        )


def fit_voice_profile(
    dataset,
    cached_dataset=None,
    n_registers: int = 4,
    min_clips_per_register: int = 16,
    n_f0_bands: int = 6,
    has_tension: bool = True,
    seed: int = 1234,
) -> tuple[dict, list[int]]:
    """Fit a ``voice_profile`` dict (``register_bank`` + ``style_profile``) on a
    single-speaker dataset and return ``(voice_profile, clip_register_ids)``.

    Every value inside ``voice_profile`` is a plain Python scalar/list/dict so
    checkpoints stay 100% compatible with ``torch.load(..., weights_only=True)``.
    """
    n_clips = len(dataset.entries)
    clip_feats = {}  # clip_idx -> (log_f0_med, energy_med, tension_med)
    frame_log_f0 = []
    frame_breath = []
    frame_tension = []

    for clip, f0, energy, breathiness, tension in _clip_curve_iterator(dataset, cached_dataset=cached_dataset):
        t_len = min(len(f0), len(energy), len(breathiness), len(tension))
        if t_len == 0:
            continue
        f0_c = f0[:t_len]
        en_c = energy[:t_len]
        br_c = breathiness[:t_len]
        te_c = tension[:t_len]
        voiced = f0_c > MIN_VOICED_HZ
        if int(voiced.sum()) < 8:
            continue
        lf0 = np.log(f0_c[voiced])
        clip_feats[clip] = (
            float(np.median(lf0)),
            float(np.median(en_c[voiced])),
            float(np.median(te_c[voiced])),
        )
        # Subsample frames slightly if a clip is very long to keep memory bounded
        stride = max(1, int(voiced.sum()) // 200)
        frame_log_f0.append(lf0[::stride])
        frame_breath.append(br_c[voiced][::stride])
        frame_tension.append(te_c[voiced][::stride])

    # ---- 1. Multi-Register Bank ----
    voiced_clips = sorted(clip_feats.keys())
    clip_register_ids = [0] * n_clips
    register_bank = None

    max_k = min(int(n_registers), len(voiced_clips) // max(1, int(min_clips_per_register)))
    if int(n_registers) > 1 and max_k >= 2:
        raw = np.array([clip_feats[c] for c in voiced_clips], dtype=np.float64)
        use_tension = bool(has_tension) and float(raw[:, 2].std()) > 1e-4
        if not use_tension:
            raw = raw[:, :2]
            feat_names = ["log_f0", "energy"]
            weights = np.array(DEFAULT_WEIGHTS_2D, dtype=np.float64)
        else:
            feat_names = ["log_f0", "energy", "tension"]
            weights = np.array(DEFAULT_WEIGHTS_3D, dtype=np.float64)

        mean = raw.mean(axis=0)
        std = np.maximum(raw.std(axis=0), 1e-3)
        x_w = ((raw - mean) / std) * weights

        centroids_w, labels = _kmeans_pp(x_w, max_k, seed=seed)
        counts = np.bincount(labels, minlength=max_k)
        min_required = max(6, int(min_clips_per_register) // 2)
        if int(counts.min()) < min_required:
            # Fallback to balanced quantile pitch registers when k-means produces a tiny outlier cluster
            edges = np.quantile(raw[:, 0], np.linspace(0.0, 1.0, max_k + 1))
            labels = np.clip(np.searchsorted(edges[1:-1], raw[:, 0], side="right"), 0, max_k - 1)
            centroids_w = np.stack(
                [x_w[labels == c].mean(axis=0) if (labels == c).any() else x_w.mean(axis=0) for c in range(max_k)],
                axis=0,
            )

        # Sort registers by ascending centroid log_f0 (0 = lowest register, K-1 = highest)
        order = np.argsort(centroids_w[:, 0])
        inv_order = np.empty_like(order)
        inv_order[order] = np.arange(max_k)
        centroids_w = centroids_w[order]
        labels = inv_order[labels]
        counts = np.bincount(labels, minlength=max_k)

        for clip_idx, reg_id in zip(voiced_clips, labels.tolist()):
            clip_register_ids[clip_idx] = int(reg_id)

        # Unvoiced / mute clips get the lowest-energy register (typically 0)
        low_energy_reg = int(np.argmin(centroids_w[:, 1]))
        for c in range(n_clips):
            if c not in clip_feats:
                clip_register_ids[c] = low_energy_reg

        # Convert standardized weighted centroids back to standardized unweighted space for storage
        centroids_std = centroids_w / weights[None, :]
        median_f0_hz = [
            float(math.exp(float(centroids_std[r, 0] * std[0] + mean[0]))) for r in range(max_k)
        ]
        register_bank = {
            "version": 1,
            "n_registers": int(max_k),
            "features": feat_names,
            "mean": [float(v) for v in mean],
            "std": [float(v) for v in std],
            "weights": [float(v) for v in weights],
            "centroids": [[float(v) for v in row] for row in centroids_std],
            "temperature": 1.0,
            "counts": [int(v) for v in counts],
            "median_f0_hz": [round(v, 1) for v in median_f0_hz],
        }

    # ---- 2. F0-Band Physiological Style Profile ----
    style_profile = None
    if frame_log_f0:
        all_lf0 = np.concatenate(frame_log_f0)
        all_br = np.concatenate(frame_breath)
        all_te = np.concatenate(frame_tension)
        if len(all_lf0) >= 64:
            lo, hi = float(np.quantile(all_lf0, 0.02)), float(np.quantile(all_lf0, 0.98))
            m_bands = int(n_f0_bands) if (hi - lo) >= 0.15 else 1
            global_br_q = [float(v) for v in np.quantile(all_br, QUANTILE_PROBS)]
            has_te_profile = bool(has_tension) and float(all_te.std()) > 1e-4
            global_te_q = [float(v) for v in np.quantile(all_te, QUANTILE_PROBS)] if has_te_profile else None

            edges = np.linspace(lo, hi, m_bands + 1)
            band_centers = []
            breath_q = []
            tension_q = [] if has_te_profile else None
            band_counts = []
            for b in range(m_bands):
                if m_bands == 1:
                    sel = np.ones_like(all_lf0, dtype=bool)
                elif b == 0:
                    sel = all_lf0 <= edges[1]
                elif b == m_bands - 1:
                    sel = all_lf0 >= edges[-2]
                else:
                    sel = (all_lf0 >= edges[b]) & (all_lf0 < edges[b + 1])
                cnt = int(sel.sum())
                band_counts.append(cnt)
                band_centers.append(float(0.5 * (edges[b] + edges[b + 1])))
                if cnt >= 32:
                    breath_q.append([float(v) for v in np.quantile(all_br[sel], QUANTILE_PROBS)])
                    if has_te_profile:
                        tension_q.append([float(v) for v in np.quantile(all_te[sel], QUANTILE_PROBS)])
                else:
                    breath_q.append(list(global_br_q))
                    if has_te_profile:
                        tension_q.append(list(global_te_q))

            style_profile = {
                "version": 1,
                "quantile_probs": [float(p) for p in QUANTILE_PROBS],
                "band_centers_log_f0": band_centers,
                "breathiness_quantiles": breath_q,
                "tension_quantiles": tension_q,
                "global_breathiness_quantiles": global_br_q,
                "global_tension_quantiles": global_te_q,
                "f0_hz_quantiles": [
                    round(float(math.exp(np.quantile(all_lf0, q))), 1) for q in (0.10, 0.50, 0.90)
                ],
                "band_counts": band_counts,
            }

    voice_profile = {
        "version": 1,
        "register_bank": register_bank,
        "style_profile": style_profile,
    }
    return voice_profile, clip_register_ids


def assign_register_ids(register_bank: dict, dataset, cached_dataset=None) -> list[int]:
    """Assign each clip in ``dataset`` to its nearest register centroid (e.g. for holdout clips)."""
    n_clips = len(dataset.entries)
    if not register_bank:
        return [0] * n_clips
    mean = np.array(register_bank["mean"], dtype=np.float64)
    std = np.array(register_bank["std"], dtype=np.float64)
    weights = np.array(register_bank["weights"], dtype=np.float64)
    centroids_w = np.array(register_bank["centroids"], dtype=np.float64) * weights[None, :]
    use_tension = len(register_bank["features"]) == 3
    low_energy_reg = int(np.argmin(centroids_w[:, 1]))
    out = [low_energy_reg] * n_clips
    for clip, f0, energy, _breath, tension in _clip_curve_iterator(dataset, cached_dataset=cached_dataset):
        t_len = min(len(f0), len(energy), len(tension))
        if t_len == 0:
            continue
        voiced = f0[:t_len] > MIN_VOICED_HZ
        if int(voiced.sum()) < 4:
            continue
        vec = [float(np.median(np.log(f0[:t_len][voiced]))), float(np.median(energy[:t_len][voiced]))]
        if use_tension:
            vec.append(float(np.median(tension[:t_len][voiced])))
        xw = ((np.array(vec, dtype=np.float64) - mean) / std) * weights
        dists = np.sum((centroids_w - xw[None, :]) ** 2, axis=1)
        out[clip] = int(np.argmin(dists))
    return out


def _interp_unvoiced_1d(values: torch.Tensor, voiced: torch.Tensor, fallback: float) -> torch.Tensor:
    """Linearly interpolate ``values`` [B, T] across unvoiced gaps using nearest voiced neighbors."""
    batch, frames = values.shape
    device = values.device
    idx = torch.arange(frames, device=device).expand(batch, frames)
    has_any = voiced.any(dim=-1, keepdim=True)

    last_idx = torch.where(voiced, idx, -1).cummax(dim=-1).values
    next_idx = torch.where(voiced, idx, frames).flip(-1).cummin(dim=-1).values.flip(-1)

    left_clamped = last_idx.clamp(0, frames - 1)
    right_clamped = next_idx.clamp(0, frames - 1)
    left_val = values.gather(1, left_clamped)
    right_val = values.gather(1, right_clamped)

    only_left = next_idx >= frames
    only_right = last_idx < 0
    span = (next_idx - last_idx).clamp_min(1).float()
    alpha = ((idx - last_idx).float() / span).clamp(0.0, 1.0)
    interp = left_val * (1.0 - alpha) + right_val * alpha
    interp = torch.where(only_left, left_val, interp)
    interp = torch.where(only_right, right_val, interp)
    return torch.where(has_any, interp, torch.full_like(values, float(fallback)))


def _smooth_1d_reflect(x: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """Temporal moving average on ``x`` [B, T] with replicate edge padding."""
    k = int(kernel_size)
    if k <= 1 or x.shape[-1] <= 1:
        return x
    if k % 2 == 0:
        k += 1
    k = min(k, x.shape[-1] if x.shape[-1] % 2 == 1 else max(1, x.shape[-1] - 1))
    if k <= 1:
        return x
    pad = k // 2
    padded = F.pad(x.unsqueeze(1), (pad, pad), mode="replicate")
    return F.avg_pool1d(padded, kernel_size=k, stride=1).squeeze(1)


@torch.no_grad()
def compute_register_weights(
    register_bank: dict,
    f0: torch.Tensor,
    energy: torch.Tensor,
    tension: Optional[torch.Tensor] = None,
    mask: Optional[torch.Tensor] = None,
    smooth_frames: int = 41,
    temperature: Optional[float] = None,
) -> torch.Tensor:
    """Compute smooth per-frame soft register weights ``[B, T, K]`` for a
    multi-register single-speaker model from its acoustic conditioning curves."""
    device = f0.device
    f0_f = f0.float()
    en_f = energy.float()
    voiced = f0_f > MIN_VOICED_HZ
    if mask is not None:
        voiced = voiced & (mask.squeeze(1) > 0.5)

    mean = torch.tensor(register_bank["mean"], device=device, dtype=torch.float32)
    std = torch.tensor(register_bank["std"], device=device, dtype=torch.float32).clamp_min(1e-3)
    weights = torch.tensor(register_bank["weights"], device=device, dtype=torch.float32)
    centroids_w = torch.tensor(register_bank["centroids"], device=device, dtype=torch.float32) * weights[None, :]
    temp = float(register_bank.get("temperature", 1.0) if temperature is None else temperature)
    temp = max(temp, 1e-3)

    lf0 = _interp_unvoiced_1d(torch.log(f0_f.clamp_min(MIN_VOICED_HZ)), voiced, float(mean[0].item()))
    en_v = _interp_unvoiced_1d(en_f, voiced, float(mean[1].item()))
    lf0 = _smooth_1d_reflect(lf0, smooth_frames)
    en_v = _smooth_1d_reflect(en_v, smooth_frames)

    feats = [lf0, en_v]
    if len(register_bank["features"]) == 3:
        te_src = torch.zeros_like(en_f) if tension is None else tension.float()
        te_v = _interp_unvoiced_1d(te_src, voiced, float(mean[2].item()))
        te_v = _smooth_1d_reflect(te_v, smooth_frames)
        feats.append(te_v)

    x = torch.stack(feats, dim=-1)  # [B, T, D]
    xw = ((x - mean[None, None, :]) / std[None, None, :]) * weights[None, None, :]
    # Squared Euclidean distance to each centroid: [B, T, K]
    diff = xw.unsqueeze(-2) - centroids_w[None, None, :, :]
    dist_sq = diff.square().sum(dim=-1)
    return F.softmax(-dist_sq / temp, dim=-1)


def _piecewise_quantile_map(
    src_vals: torch.Tensor,
    src_knots: torch.Tensor,
    tgt_knots: torch.Tensor,
    probs: torch.Tensor,
) -> torch.Tensor:
    """Monotone piecewise-linear quantile map from ``src_vals`` [N] (with source
    quantile knots ``src_knots`` [Q]) onto per-frame target knots ``tgt_knots`` [N, Q]."""
    q_len = probs.shape[0]
    # 1. Invert src_knots -> smooth empirical rank u in [probs[0], probs[-1]] (linear extrapolation at tails)
    # Clamp strictly increasing slope to avoid division by zero on flat signals.
    gaps = (src_knots[1:] - src_knots[:-1]).clamp_min(1e-5)
    p_gaps = probs[1:] - probs[:-1]
    # Find upper segment index in [1, Q-1]
    idx = torch.searchsorted(src_knots, src_vals, right=False).clamp(1, q_len - 1)
    lo_x = src_knots[idx - 1]
    lo_p = probs[idx - 1]
    slope = p_gaps[idx - 1] / gaps[idx - 1]
    # Allow gentle bounded extrapolation into [0.02, 0.98] for extreme peaks
    u = (lo_p + (src_vals - lo_x) * slope).clamp(0.02, 0.98)

    # 2. Evaluate tgt_knots [N, Q] at rank u [N]
    p_idx = torch.searchsorted(probs, u, right=False).clamp(1, q_len - 1)
    p_lo = probs[p_idx - 1]
    p_span = (probs[p_idx] - p_lo).clamp_min(1e-5)
    frac = (u - p_lo) / p_span
    n_arange = torch.arange(src_vals.shape[0], device=src_vals.device)
    t_lo = tgt_knots[n_arange, p_idx - 1]
    t_hi = tgt_knots[n_arange, p_idx]
    return t_lo + frac * (t_hi - t_lo)


@torch.no_grad()
def apply_style_profile(
    style_profile: Optional[dict],
    f0: torch.Tensor,
    breathiness: Optional[torch.Tensor],
    tension: Optional[torch.Tensor] = None,
    strength: float = 0.0,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Remap voiced ``breathiness`` and ``tension`` [B, T] toward the target
    singer's F0-band quantile distributions by ``strength`` in ``[0, 1]``.

    Unvoiced frames (consonants/silences) are left strictly untouched.
    """
    s = float(max(0.0, min(1.0, strength)))
    if not style_profile or s <= 0.0:
        return breathiness, tension

    device = f0.device
    probs = torch.tensor(style_profile["quantile_probs"], device=device, dtype=torch.float32)
    centers = torch.tensor(style_profile["band_centers_log_f0"], device=device, dtype=torch.float32)
    br_table = torch.tensor(style_profile["breathiness_quantiles"], device=device, dtype=torch.float32)  # [M, Q]
    te_raw = style_profile.get("tension_quantiles")
    te_table = torch.tensor(te_raw, device=device, dtype=torch.float32) if te_raw is not None else None
    m_bands = centers.shape[0]

    out_br = None if breathiness is None else breathiness.clone()
    out_te = None if tension is None else tension.clone()

    for b in range(f0.shape[0]):
        voiced = f0[b] > MIN_VOICED_HZ
        if int(voiced.sum().item()) < 16:
            continue
        lf0_v = torch.log(f0[b, voiced].float().clamp_min(MIN_VOICED_HZ))

        # Smoothly interpolate target quantile knots between adjacent F0 band centers
        if m_bands == 1:
            idx_lo = torch.zeros(lf0_v.shape[0], device=device, dtype=torch.long)
            idx_hi = idx_lo
            w_hi = torch.zeros_like(lf0_v)
        else:
            hi_i = torch.searchsorted(centers, lf0_v, right=False).clamp(1, m_bands - 1)
            lo_i = hi_i - 1
            c_lo = centers[lo_i]
            c_hi = centers[hi_i]
            w_hi = ((lf0_v - c_lo) / (c_hi - c_lo).clamp_min(1e-5)).clamp(0.0, 1.0)
            idx_lo, idx_hi = lo_i, hi_i

        if out_br is not None:
            src_v = out_br[b, voiced].float()
            src_q = torch.quantile(src_v, probs)
            tgt_q = br_table[idx_lo] * (1.0 - w_hi[:, None]) + br_table[idx_hi] * w_hi[:, None]
            mapped = _piecewise_quantile_map(src_v, src_q, tgt_q, probs).clamp(0.0, 1.0)
            blended = (1.0 - s) * src_v + s * mapped
            out_br[b, voiced] = blended.to(out_br.dtype)

        if out_te is not None and te_table is not None:
            src_v = out_te[b, voiced].float()
            src_q = torch.quantile(src_v, probs)
            tgt_q = te_table[idx_lo] * (1.0 - w_hi[:, None]) + te_table[idx_hi] * w_hi[:, None]
            mapped = _piecewise_quantile_map(src_v, src_q, tgt_q, probs).clamp(-2.0, 2.0)
            blended = (1.0 - s) * src_v + s * mapped
            out_te[b, voiced] = blended.to(out_te.dtype)

    return out_br, out_te
