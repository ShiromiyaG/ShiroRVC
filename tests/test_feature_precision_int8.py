"""Tests for per-channel symmetric int8 feature_precision across RVC, Rectified
(including OnlineShardStore & OnlineFlowFeaturizer), retrieval index, and
so-vits-svc 4.1."""

from __future__ import annotations

import os

import numpy as np
import soundfile as sf
import torch

from gui.services import catalog
from rvc.lib.feature_io import (
    FEATURE_PRECISIONS,
    clear_scale_cache,
    compute_channel_scale,
    encode_soft_tensor,
    find_scale_for_feature,
    load_feature_npy,
    load_soft_tensor,
    save_channel_scale,
    save_feature_npy,
)
from rvc.rectified.common import RectifiedDataset
from rvc.rectified.online_features import OnlineFlowFeaturizer, collate_raw_flow
from rvc.rectified.online_store import (
    OnlineCurveStore,
    OnlineFlowDataset,
    OnlineShardStore,
    build_curve_cache,
    build_online_shards,
)
from rvc.train.extract.extract import FEATURE_PRECISIONS as EXTRACT_PRECISIONS
from rvc.train.process.extract_index import _load_features


def test_feature_precisions_catalog_and_extract_parity():
    assert tuple(catalog.FEATURE_PRECISIONS) == FEATURE_PRECISIONS == ("fp32", "fp16", "int8")
    assert set(EXTRACT_PRECISIONS.keys()) == {"fp32", "fp16", "int8"}


def test_npy_int8_roundtrip_mutes_lookup_and_size(tmp_path):
    clear_scale_cache()
    exp_dir = tmp_path / "exp"
    ext_dir = exp_dir / "extracted"
    mute_ext = exp_dir / "mutes" / "extracted"
    ext_dir.mkdir(parents=True)
    mute_ext.mkdir(parents=True)

    rng = np.random.RandomState(0)
    # Realistic per-channel spread (median ~0.7, a few channels up to ~4.0).
    ch_amp = np.exp(rng.normal(0.0, 0.5, size=(1, 768))).astype(np.float32) * 0.7
    feats = (rng.randn(200, 768).astype(np.float32) * ch_amp)
    scale = compute_channel_scale(np.abs(feats).max(axis=0))
    save_channel_scale(str(exp_dir), scale)

    p32 = str(ext_dir / "0_0_0_fp32.npy")
    p16 = str(ext_dir / "0_0_0_fp16.npy")
    p8 = str(ext_dir / "0_0_0_int8.npy")
    pmute = str(mute_ext / "mute_0.npy")

    save_feature_npy(p32, feats, "fp32")
    save_feature_npy(p16, feats, "fp16")
    save_feature_npy(p8, feats, "int8", scale=scale)
    save_feature_npy(pmute, feats[:20], "int8", scale=scale)

    # Exact disk savings: int8 is ~50% of fp16 and ~25% of fp32.
    sz32, sz16, sz8 = os.path.getsize(p32), os.path.getsize(p16), os.path.getsize(p8)
    assert sz8 < sz16 * 0.52
    assert sz8 < sz32 * 0.27

    assert find_scale_for_feature(p8) is not None
    assert find_scale_for_feature(pmute) is not None

    loaded8 = load_feature_npy(p8)
    assert loaded8.dtype == np.float32
    assert loaded8.shape == feats.shape
    cos = float(
        ((feats * loaded8).sum(-1) / (np.linalg.norm(feats, axis=-1) * np.linalg.norm(loaded8, axis=-1) + 1e-8)).mean()
    )
    assert cos > 0.9999
    assert np.allclose(load_feature_npy(pmute), loaded8[:20], atol=1e-6)


def test_extract_index_loads_int8_features(tmp_path):
    clear_scale_cache()
    exp_dir = tmp_path / "exp_idx"
    ext_dir = exp_dir / "extracted"
    ext_dir.mkdir(parents=True)
    rng = np.random.RandomState(1)
    feats = rng.randn(50, 32).astype(np.float32)
    scale = compute_channel_scale(np.abs(feats).max(axis=0))
    save_channel_scale(str(exp_dir), scale)
    save_feature_npy(str(ext_dir / "0_0_0.npy"), feats, "int8", scale=scale)

    loaded, utts, pos = _load_features(str(ext_dir), audio_dir=None, speaker_id=0)
    assert loaded.dtype == np.float32
    assert loaded.shape == (50, 32)
    assert len(utts) == 50 and len(pos) == 50
    assert np.allclose(loaded, feats, atol=0.05)


def test_rectified_online_gpu_and_shards_with_int8(tmp_path):
    clear_scale_cache()
    exp_dir = tmp_path / "exp_rect"
    ext_dir = exp_dir / "extracted"
    ext_dir.mkdir(parents=True)

    sr, hop, C = 48000, 480, 16
    rng = np.random.RandomState(2)
    raw_feats = [rng.randn(100, C).astype(np.float32) for _ in range(3)]
    ch_max = np.maximum.reduce([np.abs(f).max(axis=0) for f in raw_feats])
    scale = compute_channel_scale(ch_max)
    save_channel_scale(str(exp_dir), scale)

    entries = []
    for idx in range(3):
        wav_path = exp_dir / f"0_0_{idx}.wav"
        f0_path = exp_dir / f"0_0_{idx}_f0.npy"
        feat_path = ext_dir / f"0_0_{idx}.npy"
        t = np.arange(100 * hop, dtype=np.float32) / sr
        sig = (0.3 * np.sin(2 * np.pi * (180 + 30 * idx) * t)).astype(np.float32)
        sf.write(wav_path, sig, sr)
        np.save(f0_path, np.full(100, 180.0 + 30.0 * idx, dtype=np.float32))
        # Mix two int8 clips + one fp32 mute clip to verify mixed-dtype handling!
        if idx < 2:
            save_feature_npy(str(feat_path), raw_feats[idx], "int8", scale=scale)
        else:
            save_feature_npy(str(feat_path), raw_feats[idx], "fp32")
        entries.append([str(wav_path), str(feat_path), str(f0_path), str(f0_path), "0"])

    cfg = {
        "data": {
            "sample_rate": sr,
            "hop_length": hop,
            "n_fft": 2048,
            "win_length": 2048,
            "n_mels": 32,
            "mel_fmin": 0.0,
            "mel_fmax": 24000.0,
            "mel_mean": -5.9,
            "mel_std": 2.6,
            "content_interpolation": "nearest",
        },
        "flow": {
            "segment_frames": 64,
            "key_shift_range": 4.0,
            "key_shift_prob": 0.0,
            "time_stretch_range": [0.7, 1.5],
            "time_stretch_prob": 0.0,
            "model": {"content_channels": C, "tension": True},
        },
    }

    online_dir = str(tmp_path / "online_int8")
    shard_dir = build_online_shards("rect_int8", cfg, entries, content_upsample=1, folder=online_dir)
    build_curve_cache(
        "rect_int8", cfg, entries, workers=0, device=torch.device("cpu"),
        content_upsample=1, folder=online_dir,
    )
    shard_store = OnlineShardStore(shard_dir)
    curve_store = OnlineCurveStore(online_dir)
    assert shard_store.content_dtype == np.int8
    assert shard_store.content_scale is not None

    base = RectifiedDataset(entries, cfg, "flow", segment_frames=64, augment=False, content_upsample=1)
    # 1) Sharded all-int8 batch stays torch.int8 until GPU featurizer dequantizes it.
    ds_sharded = OnlineFlowDataset(
        base, cfg, max_frames=64, curve_store=curve_store, shard_store=shard_store
    )
    batch_s = collate_raw_flow(
        [ds_sharded[i] for i in range(3)], frames=64, sample_rate=sr, content_scale=ds_sharded.content_scale
    )
    assert batch_s.content.dtype == torch.int8

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    featurizer = OnlineFlowFeaturizer(cfg, ds_sharded.margin, content_scale=ds_sharded.content_scale).to(device)
    _, inp_s = featurizer(batch_s.to(device))
    inp_s = inp_s.to(torch.device("cpu"))
    for i in range(2):
        ref = base.content(i)[:64]
        assert torch.allclose(inp_s.content[i], ref, atol=1e-5)

    # 2) Unsharded mixed batch (int8 + fp32 mute) promotes cleanly during collate.
    ds_unsharded = OnlineFlowDataset(base, cfg, max_frames=64, curve_store=curve_store, shard_store=None)
    batch_u = collate_raw_flow(
        [ds_unsharded[i] for i in range(3)], frames=64, sample_rate=sr, content_scale=ds_unsharded.content_scale
    )
    assert batch_u.content.dtype == torch.float32
    _, inp_u = featurizer(batch_u.to(device))
    inp_u = inp_u.to(torch.device("cpu"))
    for i in range(3):
        ref = base.content(i)[:64]
        assert torch.allclose(inp_u.content[i], ref, atol=1e-5)

    shard_store.close()
    curve_store.close()


def test_sovits_soft_pt_int8_roundtrip_and_size(tmp_path):
    torch.manual_seed(0)
    x = torch.randn(1, 768, 200, dtype=torch.float32) * torch.linspace(0.3, 3.0, 768).view(1, 768, 1)

    p32 = str(tmp_path / "a_fp32.soft.pt")
    p16 = str(tmp_path / "a_fp16.soft.pt")
    p8 = str(tmp_path / "a_int8.soft.pt")
    torch.save(encode_soft_tensor(x, "fp32"), p32)
    torch.save(encode_soft_tensor(x, "fp16"), p16)
    torch.save(encode_soft_tensor(x, "int8"), p8)

    assert os.path.getsize(p8) < os.path.getsize(p16) * 0.55

    y32 = load_soft_tensor(p32)
    y16 = load_soft_tensor(p16)
    y8 = load_soft_tensor(p8)
    assert y32.dtype == y16.dtype == y8.dtype == torch.float32
    assert y8.shape == x.shape
    cos = torch.nn.functional.cosine_similarity(x[0].T, y8[0].T, dim=-1).mean().item()
    assert cos > 0.9999


def test_coarse_f0_on_the_fly_without_f0_dir(tmp_path):
    from rvc.lib.feature_io import coarse_f0, load_coarse_f0
    from rvc.train.extract.noise_mutes import generated_mutes, prepare_noise_mutes
    from rvc.train.extract.preparing_files import generate_filelist

    # 1. Bit-exact match to legacy FeatureInput.coarse_f0 formula across voiced + unvoiced.
    f0 = np.array([0.0, 40.0, 50.0, 120.5, 220.0, 440.0, 1100.0, 1500.0], dtype=np.float32)
    mel_min = 1127.0 * np.log(1.0 + 50.0 / 700.0)
    mel_max = 1127.0 * np.log(1.0 + 1100.0 / 700.0)
    expected = np.rint(
        np.clip((1127.0 * np.log(1.0 + f0 / 700.0) - mel_min) * 254.0 / (mel_max - mel_min) + 1.0, 1.0, 255.0)
    ).astype(np.uint8)
    got = coarse_f0(f0)
    assert got.dtype == np.uint8
    assert np.array_equal(got, expected)

    # 2. load_coarse_f0 handles (a) same f0_voiced path, (b) deleted legacy f0/ path, (c) existing legacy f0/.
    exp_dir = tmp_path / "exp_nof0"
    (exp_dir / "sliced_audios").mkdir(parents=True)
    (exp_dir / "extracted").mkdir(parents=True)
    (exp_dir / "f0_voiced").mkdir(parents=True)
    wav_p = exp_dir / "sliced_audios" / "0_0_0.wav"
    sf.write(wav_p, np.zeros(4800, dtype=np.float32), 48000)
    np.save(exp_dir / "extracted" / "0_0_0.npy", np.zeros((10, 16), dtype=np.float16))
    f0v_p = exp_dir / "f0_voiced" / "0_0_0.wav.npy"
    np.save(f0v_p, f0)

    # (a) Same path (new extraction format)
    assert np.array_equal(load_coarse_f0(str(f0v_p), str(f0v_p)), expected)
    # (b) Missing legacy f0/ path (user deleted f0/ on an older experiment)
    missing_legacy = str(exp_dir / "f0" / "0_0_0.wav.npy")
    assert np.array_equal(load_coarse_f0(missing_legacy, str(f0v_p)), expected)

    # 3. Noise mutes & generate_filelist work with NO f0/ directory created.
    clips, pending = prepare_noise_mutes(str(exp_dir), 48000, "contentvec_tta2x", 2)
    assert len(clips) == 2 and len(pending) == 2
    assert not (exp_dir / "mutes" / "f0").exists()
    for _, feat_p, f0_col, f0v_col in clips:
        assert f0_col == f0v_col
        np.save(feat_p, np.zeros((10, 16), dtype=np.float16))
    assert len(generated_mutes(str(exp_dir), features=True)) == 2

    generate_filelist(str(exp_dir), 48000, include_mutes=2, embedder_model="contentvec_tta2x", vocoder_arch="rectified")
    assert not (exp_dir / "f0").exists()
    lines = (exp_dir / "filelist.txt").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3  # 1 real clip + 2 mutes
    for line in lines:
        cols = line.split("|")
        assert len(cols) == 5
        assert cols[2] == cols[3]  # column 2 points to f0_voiced, no redundant f0/


def test_preprocess_flac16_mode_and_post_norm_preservation(tmp_path):
    from rvc.train.preprocess.preprocess import (
        _apply_source_gain_worker,
        _apply_source_peak_rvc_worker,
        _process_and_save_worker,
        save_audio,
    )

    assert catalog.DATASET_FORMATS == ["WAV", "FLAC", "FLAC16"]

    sr = 48000
    t = np.arange(sr, dtype=np.float32) / sr
    rng = np.random.RandomState(0)
    audio = (0.3 * np.sin(2 * np.pi * 220.0 * t) + 0.005 * rng.randn(sr)).astype(np.float32)

    save_audio(str(tmp_path), "clip_wav", sr, "WAV", audio)
    save_audio(str(tmp_path), "clip_flac24", sr, "FLAC", audio)
    save_audio(str(tmp_path), "clip_flac16", sr, "FLAC16", audio)

    info_wav = sf.info(str(tmp_path / "clip_wav.wav"))
    info_24 = sf.info(str(tmp_path / "clip_flac24.flac"))
    info_16 = sf.info(str(tmp_path / "clip_flac16.flac"))

    assert info_wav.format == "WAV" and info_wav.subtype == "FLOAT"
    assert info_24.format == "FLAC" and info_24.subtype == "PCM_24"
    assert info_16.format == "FLAC" and info_16.subtype == "PCM_16"
    assert os.path.getsize(tmp_path / "clip_flac16.flac") < os.path.getsize(tmp_path / "clip_flac24.flac") * 0.65

    # All Stage-2 normalization workers must keep FLAC16 as PCM_16 instead of rewriting to PCM_24.
    _apply_source_peak_rvc_worker(("0_0", ["clip_flac16.flac"], str(tmp_path), "FLAC16"))
    assert sf.info(str(tmp_path / "clip_flac16.flac")).subtype == "PCM_16"

    _apply_source_gain_worker(("0_0", ["clip_flac16.flac"], str(tmp_path), -0.5, -18.0, "FLAC16"))
    assert sf.info(str(tmp_path / "clip_flac16.flac")).subtype == "PCM_16"

    _process_and_save_worker(("clip_flac16.flac", str(tmp_path), "post_peak", -18.0, "FLAC16"))
    assert sf.info(str(tmp_path / "clip_flac16.flac")).subtype == "PCM_16"


