"""Integration and numerical-parity tests for the KotoVec 100 Hz content embedder."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from rvc.lib import catalog
from rvc.lib.inference_presets import EMBEDDER_MODELS
from rvc.lib.utils import (
    embedder_feature_dim,
    extract_features,
    extract_features_varlen,
    load_embedder_model,
)
from rvc.rectified.flow import Conditioning, build_flow
from rvc.rectified.infer import RectifiedConverter
from rvc.train.extract.preparing_files import apply_embedder_width
from rvc.train.process.extract_index import _load_features, available_speakers

KOTOVEC_CKPT = Path(__file__).resolve().parents[1] / "rvc" / "models" / "embedders" / "kotovec" / "kotovec.pth"


def test_kotovec_catalog_and_metadata():
    assert "kotovec" in EMBEDDER_MODELS
    assert catalog.embedder_upsample_factor("kotovec") == 1
    assert catalog.embedder_hop_16k("kotovec") == 160
    assert catalog.embedder_family("kotovec") == "kotovec"
    assert embedder_feature_dim("kotovec") == 256
    assert catalog.flow_pretrain_filename("kotovec", "v4") == "flow_v4_kotovec_pretrain.pth"
    assert catalog.flow_pretrain_filename("kotovec", "v3") == "flow_v3_kotovec_pretrain.pth"


def test_apply_embedder_width_sets_256(tmp_path):
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({"model": {"text_enc_hidden_dim": 768}}), encoding="utf-8")
    apply_embedder_width(str(cfg_path), "kotovec")
    updated = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert updated["model"]["text_enc_hidden_dim"] == 256


@pytest.mark.skipif(not KOTOVEC_CKPT.is_file(), reason="kotovec.pth weights not installed")
def test_kotovec_load_and_single_clip_shape():
    model, do_norm = load_embedder_model("kotovec")
    assert do_norm is False
    assert getattr(model, "is_kotovec", False) is True
    assert getattr(model, "tta2x", False) is False
    assert getattr(model, "upsample_factor", 2) == 1

    wav = torch.randn(1, 16000) * 0.1
    with torch.inference_mode():
        z = extract_features(model, wav, "v2", do_normalize=do_norm)
    assert z.shape == (1, 100, 256)
    assert torch.isfinite(z).all()


@pytest.mark.skipif(not KOTOVEC_CKPT.is_file(), reason="kotovec.pth weights not installed")
def test_kotovec_varlen_exact_parity_with_single_clip():
    model, do_norm = load_embedder_model("kotovec")
    torch.manual_seed(7)
    # Mix odd and even frame counts: 100, 75, 133 frames
    wavs = [
        torch.randn(16000) * 0.1,
        torch.randn(12000) * 0.1,
        torch.randn(21280) * 0.1,
    ]
    with torch.inference_mode():
        singles = [extract_features(model, w.unsqueeze(0), "v2", do_normalize=do_norm).squeeze(0) for w in wavs]
        batched = extract_features_varlen(model, wavs, "v2", do_normalize=do_norm)

    assert len(batched) == len(singles)
    for s, b in zip(singles, batched):
        assert s.shape == b.shape
        max_diff = (s - b).abs().max().item()
        cos = torch.nn.functional.cosine_similarity(s, b, dim=-1).mean().item()
        assert max_diff < 1e-4, f"max_diff too large: {max_diff}"
        assert cos > 0.99999, f"cosine too low: {cos}"


@pytest.mark.skipif(not KOTOVEC_CKPT.is_file(), reason="kotovec.pth weights not installed")
def test_kotovec_rectified_chunked_content_alignment():
    model, do_norm = load_embedder_model("kotovec")
    conv = RectifiedConverter()
    conv.device = "cpu"
    conv.embedder = model
    conv.embedder_name = "kotovec"
    conv.embedder_normalize = do_norm

    torch.manual_seed(11)
    wav = torch.randn(1, 32000) * 0.1  # 2.0 s -> 200 frames
    with torch.inference_mode():
        direct = extract_features(model, wav, "v2", do_normalize=False)
        chunked = conv._content(wav, context_seconds=0.5)
    assert chunked.shape == direct.shape == (1, 200, 256)
    assert (chunked - direct).abs().max().item() < 1e-5


@pytest.mark.skipif(not KOTOVEC_CKPT.is_file(), reason="kotovec.pth weights not installed")
def test_kotovec_parity_with_upstream_repo():
    upstream = Path(r"D:\Applio-Rectified\KotoVec")
    if not upstream.is_dir():
        pytest.skip("Upstream KotoVec repo not present")
    sys.path.insert(0, str(upstream))
    try:
        from kotovec.export import load_inference_checkpoint
    finally:
        sys.path.remove(str(upstream))

    sh_model, _ = load_embedder_model("kotovec")
    up_model = load_inference_checkpoint(KOTOVEC_CKPT, device="cpu")
    torch.manual_seed(42)
    wav = torch.randn(1, 24000) * 0.1
    with torch.inference_mode():
        z_sh = extract_features(sh_model, wav, "v2", do_normalize=False)
        z_up = up_model(wav)
    assert z_sh.shape == z_up.shape == (1, 150, 256)
    assert (z_sh - z_up).abs().max().item() < 1e-5


def test_rectified_flow_v4_accepts_256_dim_kotovec():
    config = {
        "data": {
            "sample_rate": 48000,
            "hop_length": 480,
            "n_fft": 2048,
            "win_length": 2048,
            "n_mels": 128,
            "mel_fmin": 0.0,
            "mel_fmax": 24000.0,
        },
        "flow": {
            "model": {
                "version": "v4",
                "backbone": "hourglass_dit",
                "content_channels": embedder_feature_dim("kotovec"),
                "hidden_channels": 128,
                "encoder_layers": 2,
                "speaker_channels": 64,
                "content_bottleneck": 128,
                "backbone_args": {
                    "channels": 128,
                    "layers": 2,
                    "expansion": 1.5,
                    "kernel_size": 7,
                    "attn_layers": [0],
                    "attn_heads": 4,
                    "ref_layers": [1],
                    "ref_heads": 4,
                    "ref_dim": 64,
                    "ref_max_tokens": 16,
                    "repa_layer": 0,
                },
                "repa_weight": 0.25,
                "mean_flow": True,
            }
        },
    }
    flow = build_flow(config, speaker_count=4).train()
    B, T = 2, 40
    inputs = Conditioning(
        content=torch.randn(B, T, 256),
        f0=torch.full((B, T), 220.0),
        energy=torch.randn(B, T),
        speaker=torch.tensor([0, 1]),
        mask=torch.ones(B, 1, T),
    )
    mel = torch.randn(B, 128, T)
    flow_loss, _aux, _mean = flow(mel, inputs)
    assert torch.isfinite(flow_loss)
    flow_loss.backward()
    flow.eval()
    with torch.inference_mode():
        sampled = flow.sample(inputs, steps=2)
    assert sampled.shape == (B, 128, T)
    assert torch.isfinite(sampled).all()


@pytest.mark.skipif(not KOTOVEC_CKPT.is_file(), reason="kotovec.pth weights not installed")
def test_resolve_int8_scale_recalibrates_on_stale_768_scale(tmp_path):
    import soundfile as sf

    from rvc.lib.feature_io import save_channel_scale
    from rvc.train.extract.extract import _resolve_int8_scale

    exp_dir = tmp_path / "exp_swap"
    (exp_dir / "extracted").mkdir(parents=True)
    # Simulate leftover 768-dim ContentVec/SpinV2 scale in the experiment directory.
    save_channel_scale(str(exp_dir), np.ones(768, dtype=np.float32))
    wav_path = exp_dir / "0_0_0.wav"
    sf.write(wav_path, (0.1 * np.random.RandomState(0).randn(16000)).astype(np.float32), 16000)

    files = [[str(wav_path), "", "", str(exp_dir / "extracted" / "0_0_0.npy")]]
    scale = _resolve_int8_scale(files, "kotovec", "cpu", 1, str(exp_dir))
    assert scale.shape == (256,)
    assert np.isfinite(scale).all() and (scale > 0).all()


def test_windowed_size_order_preserves_disk_locality():
    from rvc.train.extract.extract import _windowed_size_order

    items = [(f"p{i}", f"f{i}", i % 17) for i in range(1200)]
    ordered = _windowed_size_order(items, window=256)
    assert len(ordered) == len(items)
    # First window must contain only elements from indices 0..255, sorted descending by size.
    w0 = ordered[:256]
    assert {x[0] for x in w0} == {f"p{i}" for i in range(256)}
    assert [x[2] for x in w0] == sorted((x[2] for x in w0), reverse=True)
    # Second window stays strictly within 256..511.
    w1 = ordered[256:512]
    assert {x[0] for x in w1} == {f"p{i}" for i in range(256, 512)}


@pytest.mark.skipif(not KOTOVEC_CKPT.is_file(), reason="kotovec.pth weights not installed")
def test_kotovec_sharded_extraction_resume_and_all_readers(tmp_path):
    import soundfile as sf

    from rvc.lib import catalog as rvc_catalog
    from rvc.lib.feature_io import (
        ExtractedShardWriter,
        clear_scale_cache,
        consolidate_feature_shards,
        feature_shape_and_dtype,
        list_feature_stems,
        load_feature_npy,
        open_feature_mmap,
    )
    from rvc.rectified.common import RectifiedDataset
    from rvc.rectified.online_store import (
        OnlineFlowDataset,
        build_clip_lengths,
        build_curve_cache,
        build_online_shards,
    )
    from rvc.train.extract.extract import _resolve_int8_scale, process_file_embedding
    from rvc.train.extract.noise_mutes import generated_mutes, prepare_noise_mutes
    from rvc.train.extract.preparing_files import generate_filelist

    clear_scale_cache()
    logs_dir = tmp_path / "logs"
    exp_dir = logs_dir / "exp_koto_shard"
    wav_dir = exp_dir / "sliced_audios"
    f0_dir = exp_dir / "f0_voiced"
    ext_dir = exp_dir / "extracted"
    for d in (wav_dir, f0_dir, ext_dir):
        d.mkdir(parents=True)

    sr = 48000
    rng = np.random.RandomState(123)
    work = []
    for sid in (0, 1):
        for k in range(2):
            stem = f"{sid}_0_{k}"
            wp = wav_dir / f"{stem}.wav"
            fp = f0_dir / f"{stem}.wav.npy"
            ep = ext_dir / f"{stem}.npy"
            t = np.arange(sr, dtype=np.float32) / sr
            sig = (0.25 * np.sin(2 * np.pi * (180 + 40 * sid + 10 * k) * t) + 0.01 * rng.randn(sr)).astype(np.float32)
            sf.write(wp, sig, sr)
            np.save(fp, np.full(100, 180.0 + 40.0 * sid, dtype=np.float32))
            work.append([str(wp), str(fp), str(fp), str(ep)])

    # Include 1 noise mute targeting exp_dir/mutes/extracted/ to verify mutes still write .npy.
    _, mute_work = prepare_noise_mutes(str(exp_dir), sr, "kotovec", 1)
    scale = _resolve_int8_scale(work, "kotovec", "cpu", 1, str(exp_dir))

    # Pass 1: extract first 2 clips + mute into direct shards.
    process_file_embedding(
        work[:2] + mute_work,
        "kotovec",
        0,
        "cpu",
        1,
        feature_precision="int8",
        int8_scale=scale,
        shard_dir=str(ext_dir),
        skip_exists=True,
    )
    # Simulate a killed run with a truncated trailing JSONL line before consolidation!
    with open(ext_dir / "index_w0.jsonl", "a", encoding="utf-8") as fh:
        fh.write('{"stem":"corrupt_partial"')
    clear_scale_cache()
    assert list_feature_stems(str(ext_dir)) == {"0_0_0", "0_0_1"}
    assert len(list(ext_dir.glob("*.npy"))) == 0  # ZERO loose .npy files in extracted/!
    assert len(generated_mutes(str(exp_dir), features=True)) == 1

    # Pass 2 (resume): extract remaining 2 clips into next shard seq, then consolidate.
    process_file_embedding(
        work[2:],
        "kotovec",
        0,
        "cpu",
        1,
        feature_precision="int8",
        int8_scale=scale,
        shard_dir=str(ext_dir),
        skip_exists=True,
    )
    n_total = consolidate_feature_shards(str(ext_dir))
    assert n_total == 4
    assert (ext_dir / "shard_index.npz").is_file()
    assert (ext_dir / "shard_meta.json").is_file()
    assert not (ext_dir / "index_w0.jsonl").exists()
    assert list_feature_stems(str(ext_dir)) == {"0_0_0", "0_0_1", "1_0_0", "1_0_1"}

    # Verify catalog, extract_index, preparing_files, and feature_io readers.
    assert rvc_catalog.list_experiment_speakers("exp_koto_shard", logs_dir=logs_dir) == [0, 1]
    assert available_speakers(str(exp_dir)) == [0, 1]

    sample_path = str(ext_dir / "0_0_0.npy")
    shape, dt = feature_shape_and_dtype(sample_path)
    assert shape == (100, 256) and dt == np.int8
    mm = open_feature_mmap(sample_path)
    assert mm.shape == (100, 256) and mm.dtype == np.int8
    f32 = load_feature_npy(sample_path)
    assert f32.shape == (100, 256) and f32.dtype == np.float32 and np.isfinite(f32).all()

    idx_feats, utts, pos = _load_features(str(ext_dir), audio_dir=None, speaker_id=1)
    assert idx_feats.shape == (200, 256) and len(utts) == 200 and len(pos) == 200

    generate_filelist(str(exp_dir), sr, include_mutes=1, embedder_model="kotovec", vocoder_arch="rectified")
    lines = (exp_dir / "filelist.txt").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 6  # 4 real clips + 1 mute * 2 speakers

    # Verify RectifiedDataset + OnlineFlowDataset + build_clip_lengths + build_curve_cache + build_online_shards!
    entries = [[w, e, f, f, str(int(os.path.basename(w).split("_")[0]))] for w, _, f, e in work]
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
            "model": {"content_channels": 256, "tension": True},
        },
    }
    online_dir = str(tmp_path / "online_koto")
    lengths = build_clip_lengths("exp_koto_shard", cfg, entries, workers=1, content_upsample=1, folder=online_dir)
    assert lengths.shape == (4,) and (lengths == 100).all()
    build_curve_cache("exp_koto_shard", cfg, entries, workers=0, device=torch.device("cpu"), content_upsample=1, folder=online_dir)
    base = RectifiedDataset(entries, cfg, "flow", segment_frames=64, augment=False, content_upsample=1)
    assert base.content(0).shape == (100, 256)
    ds = OnlineFlowDataset(base, cfg, max_frames=64)
    item = ds[0]
    assert item.content.shape == (64, 256)
    shard_out = build_online_shards("exp_koto_shard", cfg, entries, content_upsample=1, folder=online_dir)
    assert os.path.isfile(os.path.join(shard_out, "manifest.npz"))


