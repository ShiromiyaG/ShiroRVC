"""Adaptive RMS-based audio cutter ("Smart Automatic") with zero neural-VAD overhead.

Decides per voiced segment between three actions:
1. Keep whole (0 cuts, 0 overlap) when duration <= ``max_len_s`` (default 8.0 s).
2. Cut cleanly at an internal breath/energy valley with 0 overlap when duration > ``max_len_s``
   and a clear dip exists inside the target window.
3. Fall back to balanced overlap cutting (``forced_overlap_s`` = 0.3 s) ONLY when
   a segment > ``max_len_s`` is genuinely continuous voice with no internal pause.
"""

from __future__ import annotations

import math

import numpy as np

DEFAULT_MAX_LEN_S = 8.0
DEFAULT_TARGET_MIN_S = 4.0
DEFAULT_MIN_LEN_S = 1.0
DEFAULT_MIN_SIL_MS = 300.0
DEFAULT_KEEP_SIL_MS = 300.0
DEFAULT_HOP_MS = 20.0
DEFAULT_WIN_MS = 40.0
DEFAULT_VALLEY_DROP_DB = 18.0
DEFAULT_FORCED_OVERLAP_S = 0.3
DEFAULT_ABS_FLOOR_DB = -45.0
DEFAULT_REL_THRESH_DB = 35.0
DEFAULT_MIN_CLIP_S = 0.35


def _rms_db_envelope(mono: np.ndarray, sr: int, win_samples: int, hop_samples: int) -> np.ndarray:
    """Fast O(N) RMS energy envelope in dBFS via cumulative sum of squares."""
    n = mono.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float32)
    pad = win_samples // 2
    sq = np.pad(mono.astype(np.float64) ** 2, (pad, pad), mode="constant")
    cs = np.concatenate(([0.0], np.cumsum(sq)))
    starts = np.arange(0, n, hop_samples, dtype=np.int64)
    ends = np.minimum(starts + win_samples, sq.shape[0])
    lengths = np.maximum(1, ends - starts)
    mean_sq = (cs[ends] - cs[starts]) / lengths
    return (10.0 * np.log10(np.maximum(mean_sq, 1e-12))).astype(np.float32)


def _voiced_spans_rms(
    rms_db: np.ndarray,
    total_samples: int,
    hop_samples: int,
    min_sil_frames: int,
    keep_sil_frames: int,
    min_clip_samples: int,
    abs_floor_db: float,
    rel_thresh_db: float,
) -> tuple[list[tuple[int, int]], float]:
    """Return ``(spans_in_samples, adaptive_thresh_db)``."""
    num_frames = rms_db.shape[0]
    if num_frames == 0 or total_samples == 0:
        return [], abs_floor_db

    p95_db = float(np.percentile(rms_db, 95))
    if p95_db < -65.0:
        return [], abs_floor_db

    thresh_db = min(-20.0, max(abs_floor_db, p95_db - rel_thresh_db))
    active = rms_db >= thresh_db
    if not active.any():
        return [], thresh_db

    # Close silent gaps shorter than ``min_sil_frames`` so brief consonants/stops stay intact.
    idx = np.flatnonzero(active)
    runs: list[list[int]] = []
    run_start = int(idx[0])
    prev = int(idx[0])
    for cur in idx[1:].tolist():
        if cur - prev - 1 < min_sil_frames:
            prev = cur
        else:
            runs.append([run_start, prev + 1])
            run_start = cur
            prev = cur
    runs.append([run_start, prev + 1])

    # Expand each run by up to ``keep_sil_frames`` without crossing into neighbouring runs.
    spans_frames: list[list[int]] = []
    for k, (s, e) in enumerate(runs):
        left = max(0, s - keep_sil_frames)
        right = min(num_frames, e + keep_sil_frames)
        if k > 0:
            prev_e = runs[k - 1][1]
            # Split shared gap at its quietest RMS frame.
            gap_lo = prev_e
            gap_hi = s
            if left < spans_frames[-1][1] and gap_hi > gap_lo:
                mid = gap_lo + int(np.argmin(rms_db[gap_lo:gap_hi]))
                spans_frames[-1][1] = min(spans_frames[-1][1], mid)
                left = max(left, mid)
        spans_frames.append([left, right])

    spans: list[tuple[int, int]] = []
    for s_f, e_f in spans_frames:
        s_smp = max(0, s_f * hop_samples)
        e_smp = min(total_samples, e_f * hop_samples)
        if e_smp - s_smp >= min_clip_samples:
            spans.append((s_smp, e_smp))

    if not spans and total_samples >= min_clip_samples:
        spans = [(0, total_samples)]
    return spans, thresh_db


def _split_long_span(
    seg_start: int,
    seg_end: int,
    rms_db: np.ndarray,
    sr: int,
    hop_samples: int,
    thresh_db: float,
    max_len_s: float,
    target_min_s: float,
    min_len_s: float,
    valley_drop_db: float,
    forced_overlap_s: float,
    min_clip_samples: int,
) -> list[tuple[int, int]]:
    """Split a span > ``max_len_s`` using valley cuts (0 overlap) when possible,
    falling back to balanced overlap cuts ONLY for uninterrupted voice."""
    max_smp = int(round(max_len_s * sr))
    target_min_smp = int(round(target_min_s * sr))
    min_len_smp = int(round(min_len_s * sr))
    overlap_smp = int(round(forced_overlap_s * sr))
    num_frames = rms_db.shape[0]

    if seg_end - seg_start <= max_smp:
        return [(seg_start, seg_end)]

    f_lo = max(0, seg_start // hop_samples)
    f_hi = min(num_frames, max(f_lo + 1, seg_end // hop_samples))
    seg_rms = rms_db[f_lo:f_hi]
    active_vals = seg_rms[seg_rms >= thresh_db]
    vocal_ref_db = float(np.percentile(active_vals if active_vals.size else seg_rms, 75))
    valley_ceiling_db = max(thresh_db + 3.0, vocal_ref_db - valley_drop_db)

    out: list[tuple[int, int]] = []
    cur = seg_start
    while seg_end - cur > max_smp:
        rem = seg_end - cur
        # Prefer balanced cuts when only ~1-2 chunks remain so we avoid leaving a tiny tail.
        if rem <= max_smp + min_len_smp:
            win_lo_smp = cur + max(min_len_smp, rem // 2 - int(0.75 * sr))
            win_hi_smp = cur + min(max_smp, rem - min_len_smp)
        else:
            win_lo_smp = cur + min(target_min_smp, max_smp - min_len_smp)
            win_hi_smp = cur + max_smp
            if seg_end - win_hi_smp < min_len_smp:
                win_hi_smp = max(win_lo_smp, seg_end - min_len_smp)

        wf_lo = max(0, min(num_frames - 1, win_lo_smp // hop_samples))
        wf_hi = max(wf_lo + 1, min(num_frames, win_hi_smp // hop_samples + 1))
        local_idx = int(np.argmin(rms_db[wf_lo:wf_hi]))
        best_frame = wf_lo + local_idx
        best_db = float(rms_db[best_frame])

        if best_db <= valley_ceiling_db:
            # Case 2: clean internal breath/pause -> cut with ZERO overlap.
            cut = min(seg_end - min_len_smp, max(cur + min_clip_samples, best_frame * hop_samples))
            if cut > cur and cut < seg_end:
                out.append((cur, cut))
                cur = cut
                continue

        # Case 3: truly continuous voice -> balanced split WITH overlap.
        usable = max(1, max_smp - overlap_smp)
        n_chunks = max(2, int(math.ceil((rem - overlap_smp) / usable)))
        step = max(min_clip_samples, (rem - overlap_smp) // n_chunks)
        end = min(seg_end, cur + step + overlap_smp)
        out.append((cur, end))
        next_cur = end - overlap_smp
        if next_cur <= cur:
            break
        cur = next_cur

    if seg_end - cur >= min_clip_samples or not out:
        out.append((cur, seg_end))
    return out


def smart_slice_spans(
    audio: np.ndarray,
    sr: int,
    max_len_s: float = DEFAULT_MAX_LEN_S,
    target_min_s: float = DEFAULT_TARGET_MIN_S,
    min_len_s: float = DEFAULT_MIN_LEN_S,
    min_sil_ms: float = DEFAULT_MIN_SIL_MS,
    keep_sil_ms: float = DEFAULT_KEEP_SIL_MS,
    valley_drop_db: float = DEFAULT_VALLEY_DROP_DB,
    forced_overlap_s: float = DEFAULT_FORCED_OVERLAP_S,
    abs_floor_db: float = DEFAULT_ABS_FLOOR_DB,
    rel_thresh_db: float = DEFAULT_REL_THRESH_DB,
) -> list[tuple[int, int]]:
    """Compute adaptive ``(start_sample, end_sample)`` spans for ``audio``."""
    mono = audio.mean(axis=0) if audio.ndim == 2 else audio
    total = int(mono.shape[0])
    if total == 0:
        return []

    hop_samples = max(1, int(round(sr * DEFAULT_HOP_MS / 1000.0)))
    win_samples = max(hop_samples, int(round(sr * DEFAULT_WIN_MS / 1000.0)))
    min_sil_frames = max(1, int(round(min_sil_ms / DEFAULT_HOP_MS)))
    keep_sil_frames = max(0, int(round(keep_sil_ms / DEFAULT_HOP_MS)))
    min_clip_samples = max(1, int(round(DEFAULT_MIN_CLIP_S * sr)))

    rms_db = _rms_db_envelope(mono, sr, win_samples, hop_samples)
    voiced, thresh_db = _voiced_spans_rms(
        rms_db,
        total,
        hop_samples,
        min_sil_frames,
        keep_sil_frames,
        min_clip_samples,
        abs_floor_db,
        rel_thresh_db,
    )

    spans: list[tuple[int, int]] = []
    for s, e in voiced:
        spans.extend(
            _split_long_span(
                s,
                e,
                rms_db,
                sr,
                hop_samples,
                thresh_db,
                max_len_s=max_len_s,
                target_min_s=target_min_s,
                min_len_s=min_len_s,
                valley_drop_db=valley_drop_db,
                forced_overlap_s=forced_overlap_s,
                min_clip_samples=min_clip_samples,
            )
        )
    return spans
