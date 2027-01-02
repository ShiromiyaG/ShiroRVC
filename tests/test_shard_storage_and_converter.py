"""Tests for optional sharded audio/feature/F0 storage and tools/convert_shards.py."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from rvc.lib.audio_io import (
    AudioShardWriter,
    audio_exists,
    audio_info,
    clear_audio_shard_cache,
    consolidate_audio_shards,
    list_audio_files,
    load_audio_16k,
    open_audio_sf,
    read_audio_raw_bytes,
    read_audio_sf,
    scan_audio_entries,
)
from rvc.lib.feature_io import (
    ExtractedShardWriter,
    F0ShardWriter,
    clear_scale_cache,
    compute_channel_scale,
    consolidate_f0_shards,
    consolidate_feature_shards,
    f0_exists,
    f0_shape_and_dtype,
    feature_exists,
    feature_shape_and_dtype,
    list_f0_files,
    list_feature_stems,
    load_f0_npy,
    load_feature_npy,
    load_feature_raw,
    open_f0_mmap,
    open_feature_mmap,
    save_channel_scale,
)
from rvc.rectified.common import RectifiedDataset
from rvc.rectified.online_store import (
    OnlineFlowDataset,
    build_clip_lengths,
    build_curve_cache,
    build_online_shards,
)
from rvc.train.extract.preparing_files import generate_filelist
from rvc.train.preprocess import preprocess
from rvc.train.process.extract_index import _load_features
from tools.convert_shards import convert_experiment


def _harmonic_voice(seconds: float, sr: int, freq: float = 220.0, amp: float = 0.25) -> np.ndarray:
    t = np.arange(int(round(seconds * sr)), dtype=np.float32) / float(sr)
    sig = amp * (0.6 * np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(4 * np.pi * freq * t))
    return sig.astype(np.float32)


@pytest.mark.parametrize("norm_mode", ["pre_peak_rvc", "post_peak"])
def test_preprocess_shard_audios_matches_loose_files(tmp_path, norm_mode):
    clear_audio_shard_cache()
    sr = 48000
    in_root = tmp_path / "dataset"
    (in_root / "0_spkA").mkdir(parents=True)
    (in_root / "1_spkB").mkdir(parents=True)

    sf.write(in_root / "0_spkA" / "a.flac", _harmonic_voice(1.5, sr, 220.0, 0.2), sr, format="FLAC", subtype="PCM_24")
    sf.write(in_root / "1_spkB" / "b.flac", _harmonic_voice(1.5, sr, 330.0, 0.1), sr, format="FLAC", subtype="PCM_24")

    exp_loose = tmp_path / "exp_loose"
    exp_shard = tmp_path / "exp_shard"
    exp_loose.mkdir()
    exp_shard.mkdir()

    common = dict(
        input_root=str(in_root),
        sr=sr,
        num_processes=2,
        cut_preprocess="Skip",
        process_effects=True,
        noise_reduction=False,
        reduction_strength=0.5,
        chunk_len=3.0,
        overlap_len=0.3,
        normalization_mode=norm_mode,
        loading_resampling="ffmpeg",
        dataset_format="flac16",
        rms_norm_db=-18.0,
    )
    preprocess.preprocess_training_set(exp_dir=str(exp_loose), shard_audios=False, **common)
    preprocess.preprocess_training_set(exp_dir=str(exp_shard), shard_audios=True, **common)

    loose_dir = exp_loose / "sliced_audios"
    shard_dir = exp_shard / "sliced_audios"

    # Loose mode writes .flac files and no shards; sharded mode writes shards and zero loose .flac files.
    loose_files = sorted(f for f in os.listdir(loose_dir) if f.endswith(".flac"))
    assert len(loose_files) == 2
    assert not (loose_dir / "shard_index.npz").exists()

    assert [f for f in os.listdir(shard_dir) if f.endswith((".flac", ".wav"))] == []
    assert (shard_dir / "shard_index.npz").is_file()
    assert (shard_dir / "shard_meta.json").is_file()
    assert sorted(list_audio_files(str(shard_dir)).values()) == loose_files
    assert len(scan_audio_entries(str(shard_dir))) == 2

    for fname in loose_files:
        p_loose = str(loose_dir / fname)
        p_shard = str(shard_dir / fname)
        assert audio_exists(p_shard)
        assert audio_info(p_shard) == audio_info(p_loose)
        a_loose, sr_loose = read_audio_sf(p_loose, dtype="float32")
        a_shard, sr_shard = read_audio_sf(p_shard, dtype="float32")
        assert sr_loose == sr_shard == sr
        assert np.allclose(a_shard, a_loose, atol=1e-6)
        assert np.allclose(load_audio_16k(p_shard), load_audio_16k(p_loose), atol=1e-5)

        with open_audio_sf(p_shard) as handle:
            handle.seek(1000)
            part = handle.read(512, dtype="float32")
        assert np.allclose(part, a_loose[1000:1512], atol=1e-6)

    clear_audio_shard_cache()


def test_fully_sharded_experiment_works_with_rectified_flow_vocoder_and_index(tmp_path):
    clear_audio_shard_cache()
    clear_scale_cache()

    exp_dir = tmp_path / "logs" / "exp_all_shards"
    wav_dir = exp_dir / "sliced_audios"
    f0_dir = exp_dir / "f0_voiced"
    ext_dir = exp_dir / "extracted"
    for d in (wav_dir, f0_dir, ext_dir):
        d.mkdir(parents=True)

    sr = 48000
    rng = np.random.RandomState(42)
    raw_feats = {
        f"{sid}_0_{k}": rng.randn(100, 32).astype(np.float32) * 0.5
        for sid in (0, 1)
        for k in range(2)
    }
    max_abs = np.max([np.abs(a).max(axis=0) for a in raw_feats.values()], axis=0)
    scale = compute_channel_scale(max_abs)
    save_channel_scale(str(exp_dir), scale)

    with (
        AudioShardWriter(str(wav_dir), worker_id=0) as aw,
        F0ShardWriter(str(f0_dir), worker_id=0) as fw,
        ExtractedShardWriter(str(ext_dir), worker_id=0, precision="int8", scale=scale) as ew,
    ):
        for sid in (0, 1):
            for k in range(2):
                stem = f"{sid}_0_{k}"
                sig = _harmonic_voice(1.0, sr, freq=180.0 + 30.0 * sid + 10.0 * k, amp=0.25)
                aw.write_audio(stem, sig, sr, "flac16")
                fw.write(f"{stem}.flac.npy", np.full(100, 200.0 + 20.0 * sid, dtype=np.float32))
                ew.write(stem, raw_feats[stem])

    assert consolidate_audio_shards(str(wav_dir)) == 4
    assert consolidate_f0_shards(str(f0_dir)) == 4
    assert consolidate_feature_shards(str(ext_dir)) == 4

    # Zero loose files in all three directories.
    assert [f for f in os.listdir(wav_dir) if f.endswith((".wav", ".flac"))] == []
    assert [f for f in os.listdir(f0_dir) if f.endswith(".npy")] == []
    assert [f for f in os.listdir(ext_dir) if f.endswith(".npy")] == []

    # Filelist generation works transparently.
    generate_filelist(str(exp_dir), sr, include_mutes=0, embedder_model="kotovec", vocoder_arch="rectified")
    lines = (exp_dir / "filelist.txt").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 4

    entries = [line.split("|") for line in lines]
    cfg = {
        "data": {
            "sample_rate": sr,
            "hop_length": 480,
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
            "model": {"content_channels": 32, "tension": True},
        },
    }

    # Rectified Vocoder dataset reads sharded audio + sharded F0.
    voc_ds = RectifiedDataset(entries, cfg, "vocoder", segment_frames=64, augment=False, content_upsample=1)
    mel, f0, wav = voc_ds[0]
    assert mel.shape == (32, 64)
    assert f0.shape == (64,)
    assert wav.shape == (64 * 480,)

    # Rectified Flow dataset + OnlineFlowDataset + online_store helpers.
    flow_ds = RectifiedDataset(entries, cfg, "flow", segment_frames=64, augment=False, content_upsample=1)
    assert flow_ds.content(0).shape == (100, 32)
    online_dir = str(tmp_path / "online")
    lengths = build_clip_lengths("exp_all_shards", cfg, entries, workers=1, content_upsample=1, folder=online_dir)
    assert lengths.shape == (4,) and (lengths == 100).all()
    build_curve_cache("exp_all_shards", cfg, entries, workers=0, device=torch.device("cpu"), content_upsample=1, folder=online_dir)
    ods = OnlineFlowDataset(flow_ds, cfg, max_frames=64)
    item = ods[0]
    assert item.content.shape == (64, 32)
    shard_out = build_online_shards("exp_all_shards", cfg, entries, content_upsample=1, folder=online_dir)
    assert os.path.isfile(os.path.join(shard_out, "manifest.npz"))

    # Index extraction with silence filtering over sharded audio + sharded features.
    feats, utts, pos = _load_features(str(ext_dir), audio_dir=str(wav_dir), speaker_id=0, feature_hop_16k=160)
    assert feats.shape[1] == 32 and len(utts) == feats.shape[0] and len(pos) == feats.shape[0]

    clear_audio_shard_cache()
    clear_scale_cache()


def test_convert_shards_roundtrip_bit_exact(tmp_path):
    clear_audio_shard_cache()
    clear_scale_cache()

    logs_dir = tmp_path / "logs"
    exp_dir = logs_dir / "demo_exp"
    wav_dir = exp_dir / "sliced_audios"
    f0_dir = exp_dir / "f0_voiced"
    ext_dir = exp_dir / "extracted"
    for d in (wav_dir, f0_dir, ext_dir):
        d.mkdir(parents=True)

    sr = 48000
    rng = np.random.RandomState(7)
    scale = np.full(16, 0.02, dtype=np.float32)
    save_channel_scale(str(exp_dir), scale)

    orig_audio_bytes = {}
    orig_feats_raw = {}
    orig_f0 = {}

    for k in range(3):
        stem = f"0_0_{k}"
        sig = _harmonic_voice(0.5, sr, freq=200.0 + 25.0 * k, amp=0.2)
        ap = wav_dir / f"{stem}.flac"
        sf.write(ap, sig, sr, format="FLAC", subtype="PCM_16")
        orig_audio_bytes[f"{stem}.flac"] = ap.read_bytes()

        # Store already-quantized int8 feature to verify bit-exact packing (no re-quantization).
        q = rng.randint(-120, 121, size=(50, 16), dtype=np.int8)
        np.save(ext_dir / f"{stem}.npy", q, allow_pickle=False)
        orig_feats_raw[stem] = q

        f0 = np.linspace(150.0, 250.0, 50, dtype=np.float32) + k
        np.save(f0_dir / f"{stem}.flac.npy", f0, allow_pickle=False)
        orig_f0[f"{stem}.flac.npy"] = f0

    # Dry-run does not modify anything.
    dry = convert_experiment("demo_exp", to="shards", dry_run=True, logs_dir=logs_dir)
    assert all(r["count"] == 3 for r in dry)
    assert not (wav_dir / "shard_index.npz").exists()

    # 1) Convert files -> shards (removing loose files).
    res_to_shards = convert_experiment("demo_exp", to="shards", shard_mb=1, logs_dir=logs_dir)
    assert {r["target"]: r["count"] for r in res_to_shards} == {"audios": 3, "features": 3, "f0": 3}

    assert [f for f in os.listdir(wav_dir) if f.endswith(".flac")] == []
    assert [f for f in os.listdir(ext_dir) if f.endswith(".npy")] == []
    assert [f for f in os.listdir(f0_dir) if f.endswith(".npy")] == []
    assert (wav_dir / "shard_index.npz").is_file()
    assert (ext_dir / "shard_index.npz").is_file()
    assert (f0_dir / "shard_index.npz").is_file()

    # Verify bit-exact reads from shards.
    for fname, expected_bytes in orig_audio_bytes.items():
        assert read_audio_raw_bytes(str(wav_dir / fname)) == expected_bytes
    for stem, expected_q in orig_feats_raw.items():
        raw = load_feature_raw(str(ext_dir / f"{stem}.npy"))
        assert raw.dtype == np.int8 and np.array_equal(raw, expected_q)
        assert np.allclose(load_feature_npy(str(ext_dir / f"{stem}.npy")), expected_q.astype(np.float32) * scale)
    for fname, expected_f0 in orig_f0.items():
        assert np.array_equal(load_f0_npy(str(f0_dir / fname)), expected_f0)
        assert f0_exists(str(f0_dir / fname))
        assert f0_shape_and_dtype(str(f0_dir / fname)) == ((50,), np.dtype("float32"))
        assert np.array_equal(open_f0_mmap(str(f0_dir / fname)), expected_f0)

    # 2) Convert shards -> files (removing shards).
    res_to_files = convert_experiment("demo_exp", to="files", logs_dir=logs_dir)
    assert {r["target"]: r["count"] for r in res_to_files} == {"audios": 3, "features": 3, "f0": 3}

    assert not (wav_dir / "shard_index.npz").exists()
    assert not (ext_dir / "shard_index.npz").exists()
    assert not (f0_dir / "shard_index.npz").exists()
    assert sorted(f for f in os.listdir(wav_dir) if f.endswith(".flac")) == sorted(orig_audio_bytes)
    assert sorted(f for f in os.listdir(ext_dir) if f.endswith(".npy")) == sorted(f"{s}.npy" for s in orig_feats_raw)
    assert sorted(f for f in os.listdir(f0_dir) if f.endswith(".npy")) == sorted(orig_f0)

    for fname, expected_bytes in orig_audio_bytes.items():
        assert (wav_dir / fname).read_bytes() == expected_bytes
    for stem, expected_q in orig_feats_raw.items():
        loaded = np.load(ext_dir / f"{stem}.npy", allow_pickle=False)
        assert loaded.dtype == np.int8 and np.array_equal(loaded, expected_q)
    for fname, expected_f0 in orig_f0.items():
        assert np.array_equal(np.load(f0_dir / fname, allow_pickle=False), expected_f0)

    # 3) Subset target + --keep-source leaves both loose files and shards intact.
    res_partial = convert_experiment(
        "demo_exp", to="shards", targets=["audios"], keep_source=True, logs_dir=logs_dir
    )
    assert res_partial == [{"target": "audios", "status": "files -> shards", "count": 3}]
    assert (wav_dir / "shard_index.npz").is_file()
    assert len([f for f in os.listdir(wav_dir) if f.endswith(".flac")]) == 3
    assert not (ext_dir / "shard_index.npz").exists()

    clear_audio_shard_cache()
    clear_scale_cache()
