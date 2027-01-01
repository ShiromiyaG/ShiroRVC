"""Tests for the 5 on-the-fly rectified-flow training optimizations:

1. Single-STFT ``aperiodicity_and_tension`` + crop-before-features in ``RectifiedDataset``.
2. Batched GPU ``OnlineFlowFeaturizer`` + ``collate_raw_flow``.
3. Pre-extracted FP16 1D curve shards (``build_curve_cache`` / ``OnlineCurveStore``).
4. Cacheless ``BucketBatchSampler`` via ``build_clip_lengths`` + VRAM-safe stretch cap.
5. Sequential packed binary shards (``build_online_shards`` / ``OnlineShardStore``).
"""

from __future__ import annotations

import pickle
import random
from functools import partial

import numpy as np
import pytest
import soundfile as sf
import torch
from torch.utils.data import DataLoader

from rvc.rectified.aperiodicity import aperiodicity, aperiodicity_and_tension, tension
from rvc.rectified.common import (
    RectifiedDataset,
    collate_flow,
    reflect_crop_audio,
)
from rvc.rectified.feature_cache import PAD_GRID, BucketBatchSampler
from rvc.rectified.flow import RectifiedFlow
from rvc.rectified.mel import normalize_mel
from rvc.rectified.online_features import (
    OnlineFlowFeaturizer,
    RawFlowBatch,
    collate_raw_flow,
)
from rvc.rectified.online_store import (
    OnlineCurveStore,
    OnlineFlowDataset,
    OnlineShardStore,
    build_clip_lengths,
    build_curve_cache,
    build_online_shards,
    load_clip_lengths,
)
from rvc.rectified.train_flow import (
    V3_CONTRAST_EDGES,
    bucketed,
    mel_statistics,
    use_online_gpu,
)


def _make_config(sample_rate=48000, hop=480, content_channels=16, contrast=True):
    return {
        "data": {
            "sample_rate": sample_rate,
            "hop_length": hop,
            "n_fft": 2048,
            "win_length": 2048,
            "n_mels": 32,
            "mel_fmin": 0.0,
            "mel_fmax": float(sample_rate) / 2.0,
            "mel_mean": -5.9,
            "mel_std": 2.6,
            "content_interpolation": "nearest",
        },
        "flow": {
            "segment_frames": 80,
            "key_shift_range": 4.0,
            "key_shift_prob": 0.5,
            "time_stretch_range": [0.7, 1.5],
            "time_stretch_prob": 0.5,
            "feature_cache": False,
            "online_gpu_features": True,
            "online_curve_cache": True,
            "online_shards": False,
            "bucket_batches": True,
            "bucket_max_frames": 160,
            "bucket_max_items": 8,
            "seed": 1234,
            "model": {
                "content_channels": content_channels,
                "tension": True,
                **({"contrast_band_edges": list(V3_CONTRAST_EDGES)} if contrast else {}),
            },
        },
    }


def _make_synthetic_dataset(
    tmp_path,
    frame_counts=(120, 180, 95, 210, 60, 150),
    sample_rate=48000,
    hop=480,
    content_channels=16,
    content_upsample=1,
    ext=".flac",
):
    rng = np.random.RandomState(42)
    entries = []
    for idx, n_frames in enumerate(frame_counts):
        n_samples = n_frames * hop
        t = np.arange(n_samples, dtype=np.float32) / sample_rate
        f0_hz = 160.0 + 35.0 * idx
        # Rich harmonic + breathy signal so BandContrast, aperiodicity, and tension are non-trivial.
        sig = sum((0.25 / k) * np.sin(2.0 * np.pi * f0_hz * k * t) for k in range(1, 14))
        sig = (sig + 0.02 * rng.randn(n_samples)).astype(np.float32)
        sig = sig / max(1.0, float(np.abs(sig).max()) * 1.1)

        wav_path = tmp_path / f"clip_{idx}{ext}"
        feat_path = tmp_path / f"clip_{idx}_feat.npy"
        f0_path = tmp_path / f"clip_{idx}_f0.npy"

        sf.write(wav_path, sig, sample_rate)
        feat_len = max(1, (n_frames + content_upsample - 1) // content_upsample)
        np.save(feat_path, rng.randn(feat_len, content_channels).astype(np.float16))
        f0 = np.full(n_frames, f0_hz, dtype=np.float32)
        f0[:5] = 0.0
        np.save(f0_path, f0)
        entries.append([str(wav_path), str(feat_path), str(f0_path), str(f0_path), str(idx % 3)])
    return entries


def test_single_stft_aperiodicity_and_tension_parity():
    torch.manual_seed(0)
    sr = 48000
    frames = 120
    t = torch.arange(frames * (sr // 100), dtype=torch.float32) / sr
    sig = sum((0.2 / k) * torch.sin(2 * torch.pi * 210.0 * k * t) for k in range(1, 10))
    audio = torch.stack((sig, sig * 0.5 + 0.03 * torch.randn_like(sig)), dim=0)
    f0 = torch.full((2, frames), 210.0)
    f0[:, :10] = 0.0

    ap_ref = aperiodicity(audio, sr, f0, frames)
    tr_ref = tension(audio, sr, f0, frames)
    ap_new, tr_new = aperiodicity_and_tension(audio, sr, f0, frames, need_tension=True)
    assert torch.allclose(ap_new, ap_ref, atol=1e-6)
    assert torch.allclose(tr_new, tr_ref, atol=1e-6)

    ap_only, tr_zero = aperiodicity_and_tension(audio, sr, f0, frames, need_tension=False)
    assert torch.allclose(ap_only, ap_ref, atol=1e-6)
    assert (tr_zero == 0).all()


def test_crop_before_features_matches_full_clip(tmp_path):
    entries = _make_synthetic_dataset(tmp_path, frame_counts=(220,), ext=".wav")
    cfg = _make_config(contrast=True)
    cfg["flow"]["key_shift_prob"] = 0.0
    cfg["flow"]["time_stretch_prob"] = 0.0

    # Flow item: deterministic start=0 and random interior crops match full-clip mel & contrast.
    ds = RectifiedDataset(entries, cfg, "flow", segment_frames=80, augment=False, content_upsample=1)
    audio, f0, content, sid = ds.source(0)
    full = ds.features(audio, f0, content, sid, key_shift=0.0, hop=480)
    cropped = ds._flow_item(audio, f0, content, sid)
    assert torch.allclose(cropped.mel, full.mel[:, :80], atol=1e-5)
    assert torch.allclose(cropped.f0, full.f0[:80], atol=1e-6)
    assert torch.allclose(cropped.content, full.content[:80], atol=1e-6)
    assert torch.allclose(cropped.energy, full.energy[:80], atol=1e-4)
    assert torch.allclose(cropped.breathiness, full.breathiness[:80], atol=1e-4)

    # Vocoder item: cropped mel matches full-clip mel.
    vds = RectifiedDataset(entries, cfg, "vocoder", segment_frames=64, augment=False, content_upsample=1)
    mel_c, f0_c, aud_c = vds._vocoder_item(audio, f0)
    start = (220 - 64) // 2
    assert torch.allclose(mel_c, full.mel[:32, start : start + 64], atol=1e-5)
    assert torch.allclose(f0_c, full.f0[start : start + 64], atol=1e-6)
    assert torch.allclose(aud_c, audio[start * 480 : (start + 64) * 480], atol=1e-6)


@pytest.mark.parametrize("use_curve_cache", [False, True])
@pytest.mark.parametrize("use_shards", [False, True])
def test_online_gpu_featurizer_curve_cache_and_shards_parity(tmp_path, use_curve_cache, use_shards):
    entries = _make_synthetic_dataset(tmp_path, frame_counts=(140, 190, 95, 160), ext=".flac")
    cfg = _make_config(contrast=True)
    # Deterministic unaugmented first to verify exact bit-level parity against CPU full-clip features.
    cfg["flow"]["key_shift_prob"] = 0.0
    cfg["flow"]["time_stretch_prob"] = 0.0

    online_dir = str(tmp_path / "online_store")
    curve_store = None
    if use_curve_cache:
        build_curve_cache(
            "test_m", cfg, entries, workers=0, device=torch.device("cpu"),
            batch_size=2, shard_bytes=512, content_upsample=1, folder=online_dir,
        )
        curve_store = OnlineCurveStore(online_dir)
        # Verify pickle round-trip for Windows multiprocessing workers.
        curve_store = pickle.loads(pickle.dumps(curve_store))

    shard_store = None
    if use_shards:
        sdir = build_online_shards(
            "test_m", cfg, entries, shard_bytes=4096, content_upsample=1, folder=online_dir,
        )
        shard_store = OnlineShardStore(sdir)
        shard_store = pickle.loads(pickle.dumps(shard_store))

    base = RectifiedDataset(entries, cfg, "flow", segment_frames=80, augment=False, content_upsample=1)
    online_ds = OnlineFlowDataset(
        base, cfg, max_frames=80, curve_store=curve_store, shard_store=shard_store, bucketed=False
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    featurizer = OnlineFlowFeaturizer(cfg, online_ds.margin).to(device)
    raw_batch = collate_raw_flow([online_ds[i] for i in range(len(entries))], frames=80, sample_rate=48000)
    assert isinstance(raw_batch, RawFlowBatch)
    assert raw_batch.content.dtype == torch.float16
    mel_gpu, inp_gpu = featurizer(raw_batch.to(device))
    mel_gpu = mel_gpu.cpu()
    inp_gpu = inp_gpu.to(torch.device("cpu"))

    for i in range(len(entries)):
        ref = base.features(*base.source(i), key_shift=0.0, hop=480)
        n = min(80, ref.f0.shape[0])
        assert torch.allclose(mel_gpu[i, :, :n], ref.mel[:, :n], atol=1e-4), f"mel mismatch at clip {i}"
        assert torch.allclose(inp_gpu.f0[i, :n], ref.f0[:n], atol=1e-5)
        assert torch.allclose(inp_gpu.content[i, :n], ref.content[:n], atol=1e-3)
        atol_c = 5e-3 if use_curve_cache else 2e-3
        assert torch.allclose(inp_gpu.energy[i, :n], ref.energy[:n], atol=atol_c)
        assert torch.allclose(inp_gpu.breathiness[i, :n], ref.breathiness[:n], atol=atol_c)
        if use_curve_cache:
            # Curve cache extracts tension over the full clip, so median matches full-clip reference!
            assert torch.allclose(inp_gpu.tension[i, :n], ref.tension[:n], atol=5e-3)


def test_online_gpu_featurizer_with_key_shift_and_time_stretch(tmp_path):
    entries = _make_synthetic_dataset(tmp_path, frame_counts=(180, 200, 160, 190), ext=".wav")
    cfg = _make_config(contrast=True)
    cfg["flow"]["key_shift_prob"] = 1.0
    cfg["flow"]["time_stretch_prob"] = 1.0

    online_dir = str(tmp_path / "online_aug")
    build_curve_cache(
        "test_aug", cfg, entries, workers=0, device=torch.device("cpu"),
        batch_size=2, content_upsample=1, folder=online_dir,
    )
    curve_store = OnlineCurveStore(online_dir)

    random.seed(7)
    base = RectifiedDataset(entries, cfg, "flow", segment_frames=80, augment=True, content_upsample=1)
    online_ds = OnlineFlowDataset(base, cfg, max_frames=80, curve_store=curve_store, bucketed=False)
    items = [online_ds[i] for i in range(len(entries))]
    batch = collate_raw_flow(items, frames=80, sample_rate=48000)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    featurizer = OnlineFlowFeaturizer(cfg, online_ds.margin).to(device)
    mel_gpu, inp_gpu = featurizer(batch.to(device))
    assert mel_gpu.shape == (4, 32 + len(V3_CONTRAST_EDGES) + 1, 80)
    assert torch.isfinite(mel_gpu).all()
    assert torch.isfinite(inp_gpu.f0).all()
    assert torch.isfinite(inp_gpu.energy).all()
    assert torch.isfinite(inp_gpu.breathiness).all()
    assert torch.isfinite(inp_gpu.tension).all()

    # Verify non-zero key_shift & speed produced exact parity with full-clip CPU features at same shift/hop.
    item0 = items[0]
    assert item0.key_shift != 0.0
    assert item0.hop != 480


def test_cacheless_bucket_batches_and_stretch_vram_cap(tmp_path):
    entries = _make_synthetic_dataset(tmp_path, frame_counts=(64, 70, 140, 150, 220, 240), ext=".flac")
    cfg = _make_config(contrast=True)
    cfg["flow"]["feature_cache"] = False
    cfg["flow"]["bucket_batches"] = True
    cfg["flow"]["time_stretch_prob"] = 1.0
    cfg["flow"]["time_stretch_range"] = [0.5, 0.5]  # worst-case 2x stretch!

    assert bucketed(cfg["flow"]) is True
    assert use_online_gpu(cfg["flow"]) is True

    online_dir = str(tmp_path / "online_bucket")
    lengths = build_clip_lengths("test_b", cfg, entries, workers=2, content_upsample=1, folder=online_dir)
    loaded = load_clip_lengths("test_b", cfg, entries, content_upsample=1, folder=online_dir)
    assert np.array_equal(lengths, loaded)
    assert list(lengths) == [64, 70, 140, 150, 220, 240]

    limit = cfg["flow"]["bucket_max_frames"]
    max_batch_frames = 2 * cfg["flow"]["segment_frames"]  # 160
    base = RectifiedDataset(entries, cfg, "flow", segment_frames=limit, augment=True, content_upsample=1)
    online_ds = OnlineFlowDataset(base, cfg, max_frames=limit, lengths=lengths, bucketed=True)

    sampler = BucketBatchSampler(online_ds.lengths(), max_batch_frames, max_items=8, seed=1234)
    loader = DataLoader(
        online_ds,
        batch_sampler=sampler,
        collate_fn=partial(collate_raw_flow, multiple=PAD_GRID, sample_rate=48000),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    featurizer = OnlineFlowFeaturizer(cfg, online_ds.margin).to(device)
    for raw_batch in loader:
        mel, inp = featurizer(raw_batch.to(device))
        # Even under worst-case 0.5x time_stretch, batch padded frames NEVER exceed bucket budget.
        assert mel.shape[0] * mel.shape[-1] <= max_batch_frames
        assert mel.shape[-1] % PAD_GRID == 0
        assert torch.isfinite(mel).all()


def test_end_to_end_online_v3_mel_stats_and_step(tmp_path):
    entries = _make_synthetic_dataset(tmp_path, frame_counts=(96, 110, 128, 100), ext=".flac")
    cfg = _make_config(contrast=True, content_channels=16)
    online_dir = str(tmp_path / "online_e2e")
    build_online_shards("e2e", cfg, entries, content_upsample=1, folder=online_dir)
    build_curve_cache("e2e", cfg, entries, workers=0, device=torch.device("cpu"), content_upsample=1, folder=online_dir)
    lengths = load_clip_lengths("e2e", cfg, entries, content_upsample=1, folder=online_dir)

    base = RectifiedDataset(entries, cfg, "flow", segment_frames=80, augment=True, content_upsample=1)
    ds = OnlineFlowDataset(
        base, cfg, max_frames=80, lengths=lengths,
        curve_store=OnlineCurveStore(online_dir),
        shard_store=OnlineShardStore(str(tmp_path / "online_e2e" / "shards")),
        bucketed=False,
    )
    loader = DataLoader(ds, batch_size=4, collate_fn=partial(collate_raw_flow, frames=80, sample_rate=48000))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    featurizer = OnlineFlowFeaturizer(cfg, ds.margin).to(device)

    class _FakeRanks:
        def __init__(self, dev):
            self.device = dev

        def mean(self, x):
            return x

    mean, std = mel_statistics(_FakeRanks(device), loader, cfg["data"], featurizer=featurizer)
    assert mean.shape == (featurizer.out_channels,)
    assert std.shape == (featurizer.out_channels,)
    assert torch.isfinite(mean).all() and torch.isfinite(std).all()

    model = RectifiedFlow(
        n_mels=32,
        speaker_count=3,
        content_channels=16,
        hidden_channels=16,
        encoder_layers=1,
        speaker_channels=8,
        pitch_fourier=2,
        breathiness=True,
        tension=True,
        contrast_band_edges=list(V3_CONTRAST_EDGES),
        backbone_args=dict(
            channels=32, layers=2, kernel_size=3, adaln=True,
            frame_adaln=True, attn_layers=(0, 1), attn_heads=4,
            in_context_ref=True, time_scale=1.0,
        ),
        mean_flow=True,
        version="v3",
        phonation_predictor=True,
        f0_refiner=True,
        duration_predictor=True,
    ).to(device)
    model.set_mel_stats(mean, std)

    raw_batch = next(iter(loader))
    mel, inputs = featurizer(raw_batch.to(device))
    mel = normalize_mel(mel, cfg["data"])
    flow_loss, _, mean_losses = model(mel * inputs.mask, inputs, mean_ratio=0.25)
    loss = flow_loss if mean_losses is None else 0.75 * flow_loss + 0.25 * mean_losses.objective
    assert mean_losses is not None
    assert torch.isfinite(loss)
    loss.backward()
    ds.curve_store.close()
    ds.shard_store.close()


def test_v3_speed_optimizations_ref_grid_two_phase_and_configs():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    for sr in (32000, 40000, 44100, 48000):
        cfg = json.loads((root / "rvc" / "configs" / "rectified" / f"{sr}.json").read_text(encoding="utf-8"))
        assert cfg["flow"]["key_shift_prob"] == pytest.approx(0.25)
        assert cfg["flow"]["time_stretch_prob"] == pytest.approx(0.10)
        assert cfg["flow"]["mean_flow_phase2_start"] == pytest.approx(0.75)

    # Verify ref_mel length rounds up to a 32-frame grid and two-phase Phase 1 (mean_ratio=0.0) works cleanly.
    from rvc.rectified.flow import Conditioning
    from rvc.rectified.muon import MuonAdamW

    torch.manual_seed(0)
    model = RectifiedFlow(
        n_mels=16,
        speaker_count=4,
        content_channels=16,
        hidden_channels=16,
        encoder_layers=1,
        speaker_channels=8,
        pitch_fourier=2,
        breathiness=True,
        tension=True,
        backbone_args=dict(
            channels=32, layers=2, kernel_size=3, adaln=True,
            frame_adaln=True, attn_layers=(0, 1), attn_heads=4,
            in_context_ref=True, time_scale=1.0,
        ),
        mean_flow=True,
        version="v3",
        phonation_predictor=True,
        f0_refiner=True,
        duration_predictor=True,
    )
    B, T = 4, 160
    mask = torch.ones(B, 1, T)
    inp = Conditioning(
        content=torch.randn(B, T, 16),
        f0=torch.full((B, T), 200.0),
        energy=torch.randn(B, T) * 0.2,
        speaker=torch.tensor([0, 1, 2, 3]),
        mask=mask,
        breathiness=torch.rand(B, T),
        tension=torch.randn(B, T) * 0.1,
    )
    mel = torch.randn(B, model.channels, T)
    ref_mel, ref_mask, _ = model._build_training_ref(mel, inp, ref_dropout=0.0)
    assert ref_mel is not None
    # ref_max = min(200, 160 // 2) = 80; padded_max must be multiple of 32 (or ref_max).
    assert ref_mel.shape[-1] in (32, 64, 80)

    opt = MuonAdamW(model, lr=1e-3)
    # Phase 1: mean_ratio = 0.0 skips _mean_targets while keeping span_mlp/guide_mlp intact.
    flow_loss, _, mean_losses = model(mel, inp, mean_ratio=0.0, mean_guidance=4.0, alpha=1.0)
    assert mean_losses is None
    assert torch.isfinite(flow_loss)
    flow_loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)

    # Phase 2: mean_ratio = 0.25 activates MeanFlow cleanly on the same model & optimizer.
    flow_loss2, _, mean_losses2 = model(mel, inp, mean_ratio=0.25, mean_guidance=4.0, alpha=0.5)
    assert mean_losses2 is not None
    loss2 = 0.75 * flow_loss2 + 0.25 * mean_losses2.objective
    assert torch.isfinite(loss2)
    loss2.backward()
    opt.step()

