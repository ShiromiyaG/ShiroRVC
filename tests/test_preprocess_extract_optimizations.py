"""Tests for preprocess and extract throughput & numerical-parity optimizations."""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent.parent


def _harmonic_voice(seconds: float, sr: int, freq: float = 220.0, amp: float = 0.25) -> np.ndarray:
    t = np.arange(int(round(seconds * sr)), dtype=np.float32) / float(sr)
    f0 = freq + 20.0 * np.sin(2.0 * np.pi * 1.5 * t)
    phase = np.cumsum(2.0 * np.pi * f0 / float(sr))
    sig = amp * (0.6 * np.sin(phase) + 0.3 * np.sin(2.0 * phase) + 0.1 * np.sin(3.0 * phase))
    # Add short 0.15 s silence margins so clips resemble Smart Automatic output
    pad = int(0.15 * sr)
    return np.pad(sig.astype(np.float32), (pad, pad))


def test_load_audio_ffmpeg_skips_subprocess_when_sr_matches(tmp_path, monkeypatch):
    from rvc.lib import audio_io

    sr = 48000
    mono = _harmonic_voice(0.5, sr)
    mono_path = tmp_path / "mono48k.flac"
    sf.write(mono_path, mono, sr, format="FLAC", subtype="PCM_24")

    stereo = np.stack([mono, mono * 0.5], axis=1)
    stereo_path = tmp_path / "stereo48k.wav"
    sf.write(stereo_path, stereo, sr, subtype="FLOAT")

    def explode(*args, **kwargs):
        raise AssertionError("ffmpeg subprocess should not be spawned when sr matches")

    monkeypatch.setattr(audio_io.ffmpeg, "input", explode)

    loaded_mono = audio_io.load_audio_ffmpeg(str(mono_path), sr)
    assert loaded_mono.dtype == np.float32
    assert loaded_mono.shape == mono.shape
    assert np.allclose(loaded_mono, mono, atol=1e-4)

    loaded_stereo = audio_io.load_audio_ffmpeg(str(stereo_path), sr)
    assert loaded_stereo.dtype == np.float32
    assert loaded_stereo.shape == mono.shape
    assert np.allclose(loaded_stereo, stereo.mean(axis=1), atol=1e-5)


@pytest.mark.parametrize("norm_mode", ["pre_peak_rvc", "pre_loudness"])
def test_preprocess_single_pass_recording_norm_matches_stage2(tmp_path, norm_mode):
    from rvc.train.preprocess import preprocess

    sr = 48000
    in_root = tmp_path / "dataset"
    (in_root / "0_spkA").mkdir(parents=True)
    (in_root / "1_spkB").mkdir(parents=True)

    # Two speakers, each with a recording containing two phrases separated by silence
    sil = np.zeros(int(0.8 * sr), dtype=np.float32)
    phrase1 = _harmonic_voice(1.2, sr, freq=220.0, amp=0.12)
    phrase2 = _harmonic_voice(1.2, sr, freq=330.0, amp=0.04)
    rec0 = np.concatenate([phrase1, sil, phrase2])
    rec1 = np.concatenate([phrase2 * 0.5, sil, phrase1 * 0.5])

    sf.write(in_root / "0_spkA" / "a.flac", rec0, sr, format="FLAC", subtype="PCM_24")
    sf.write(in_root / "1_spkB" / "b.flac", rec1, sr, format="FLAC", subtype="PCM_24")

    exp_inline = tmp_path / "exp_inline"
    exp_ref = tmp_path / "exp_ref"
    exp_inline.mkdir()
    exp_ref.mkdir()

    # Single-pass in-RAM recording normalization
    preprocess.preprocess_training_set(
        input_root=str(in_root),
        sr=sr,
        num_processes=2,
        exp_dir=str(exp_inline),
        cut_preprocess="Smart Automatic",
        process_effects=True,
        noise_reduction=False,
        reduction_strength=0.7,
        chunk_len=3.0,
        overlap_len=0.3,
        normalization_mode=norm_mode,
        loading_resampling="ffmpeg",
        dataset_format="flac16",
        rms_norm_db=-18.0,
    )

    # Reference: run with normalization_mode="none" then legacy Stage-2 worker
    preprocess.preprocess_training_set(
        input_root=str(in_root),
        sr=sr,
        num_processes=2,
        exp_dir=str(exp_ref),
        cut_preprocess="Smart Automatic",
        process_effects=True,
        noise_reduction=False,
        reduction_strength=0.7,
        chunk_len=3.0,
        overlap_len=0.3,
        normalization_mode="none",
        loading_resampling="ffmpeg",
        dataset_format="wav",
        rms_norm_db=-18.0,
    )
    ref_dir = exp_ref / "sliced_audios"
    by_src = {}
    for name in sorted(os.listdir(ref_dir)):
        by_src.setdefault(preprocess.source_key(name), []).append(name)
    for key, names in sorted(by_src.items()):
        if norm_mode == "pre_peak_rvc":
            preprocess._apply_source_peak_rvc_worker((key, sorted(names), str(ref_dir), "flac16"))
        else:
            preprocess._apply_source_gain_worker((key, sorted(names), str(ref_dir), preprocess.CEILING_DB, -18.0, "flac16"))

    inline_files = sorted(f for f in os.listdir(exp_inline / "sliced_audios") if f.endswith(".flac"))
    ref_files = sorted(f for f in os.listdir(ref_dir) if f.endswith(".flac"))
    assert inline_files == ref_files and len(inline_files) >= 2

    for name in inline_files:
        info = sf.info(exp_inline / "sliced_audios" / name)
        assert info.subtype == "PCM_16"
        a_in, sr_in = sf.read(exp_inline / "sliced_audios" / name, dtype="float32")
        a_ref, sr_ref = sf.read(ref_dir / name, dtype="float32")
        assert sr_in == sr_ref == sr
        assert a_in.shape == a_ref.shape
        assert np.allclose(a_in, a_ref, atol=2e-4)


def test_worker_preprocess_cache_reuses_instance(tmp_path):
    from rvc.train.preprocess import preprocess

    pp1 = preprocess._get_worker_preprocess(48000, str(tmp_path))
    pp2 = preprocess._get_worker_preprocess(48000, str(tmp_path))
    pp3 = preprocess._get_worker_preprocess(32000, str(tmp_path))
    assert pp1 is pp2
    assert pp1 is not pp3


@pytest.mark.parametrize("tta2x", [False, True])
@pytest.mark.parametrize("do_normalize", [False, True])
def test_extract_features_varlen_matches_single_hubert(tta2x, do_normalize):
    from transformers import HubertConfig
    from rvc.lib.utils import HubertModelWithFinalProj, extract_features, extract_features_varlen

    torch.manual_seed(0)
    cfg = HubertConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        conv_dim=(16, 16, 16, 16, 16, 16, 16),
        conv_stride=(5, 2, 2, 2, 2, 2, 2),
        conv_kernel=(10, 3, 3, 3, 3, 2, 2),
        feat_extract_norm="group",
        num_conv_pos_embeddings=16,
        num_conv_pos_embedding_groups=4,
        classifier_proj_size=16,
    )
    model = HubertModelWithFinalProj(cfg).eval()
    model.tta2x = tta2x

    lengths = [16000, 21344, 27520, 33600]
    wavs = [torch.randn(L) * (0.1 + 0.5 * i) for i, L in enumerate(lengths)]

    with torch.inference_mode():
        refs = [
            extract_features(model, w.unsqueeze(0), "v2", do_normalize=do_normalize).squeeze(0)
            for w in wavs
        ]
        batched = extract_features_varlen(model, wavs, "v2", do_normalize=do_normalize)

    assert len(batched) == len(refs)
    for ref, pred in zip(refs, batched):
        assert pred.shape == ref.shape
        assert torch.allclose(pred, ref, atol=1e-4), f"max diff={(pred - ref).abs().max()}"


def test_varlen_groups_keeps_exact_batches_and_isolates_unreadable(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    from rvc.train.extract import extract

    infos = []
    # 4 exact-length clips (full batch of 4), 3 varied clips, 1 unreadable clip
    for i, frames in enumerate([48000, 48000, 48000, 48000, 36000, 29000, 21000]):
        p = tmp_path / f"c{i}.wav"
        sf.write(p, np.zeros(frames, dtype=np.float32), 16000)
        infos.append([str(p), "c", "f", "e"])
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"corrupt")
    infos.append([str(bad), "c", "f", "e"])

    groups = list(extract._varlen_groups(infos, None, lambda _: False, batch_size=4))
    assert [len(g) for g, _ in groups] == [4, 3, 1]
    assert groups[2][0][0][0] == str(bad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_gpu_resampler_matches_soxr_vhq_snr():
    import librosa
    from rvc.train.extract.extract import _GPUResampler

    sr = 48000
    sig = _harmonic_voice(2.0, sr)
    ref = librosa.resample(sig, orig_sr=sr, target_sr=16000, res_type="soxr_vhq")

    resampler = _GPUResampler("cuda:0")
    out_single = resampler.to_16k_tensors([(sig, sr)])[0].cpu().numpy()
    out_batch = resampler.to_16k_tensors([(sig, sr), (sig, sr)])

    assert out_single.shape == ref.shape
    assert torch.allclose(out_batch[0], out_batch[1], atol=1e-6)
    diff = out_single[200:-200] - ref[200:-200]
    snr = 20.0 * math.log10(np.sqrt(np.mean(ref[200:-200] ** 2)) / (np.sqrt(np.mean(diff ** 2)) + 1e-12))
    assert snr > 90.0


@pytest.mark.skipif(
    not (ROOT / "rvc" / "models" / "predictors" / "rmvpe.pt").is_file(),
    reason="rmvpe.pt not downloaded",
)
def test_rmvpe_varlen_batch_parity(monkeypatch):
    monkeypatch.chdir(ROOT)
    from rvc.lib.predictors.rmvpe import RMVPE0Predictor

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    rmvpe = RMVPE0Predictor(str(ROOT / "rvc" / "models" / "predictors" / "rmvpe.pt"), device=device)
    wavs = [
        _harmonic_voice(1.2, 16000, freq=220.0),
        _harmonic_voice(1.5, 16000, freq=300.0),
        _harmonic_voice(1.8, 16000, freq=260.0),
    ]
    refs = [rmvpe.infer_from_audio(w, thred=0.03) for w in wavs]
    preds = rmvpe.infer_from_audio_varlen_batch(wavs, thred=0.03)

    assert len(preds) == len(refs)
    for ref, pred in zip(refs, preds):
        assert pred.shape == ref.shape
        both = (ref > 0) & (pred > 0)
        assert both.sum() > 50
        median_cents = float(np.median(np.abs(1200.0 * np.log2(pred[both] / ref[both]))))
        assert median_cents < 1.0


@pytest.mark.skipif(
    not (
        (ROOT / "rvc" / "models" / "predictors" / "rmvpe.pt").is_file()
        and (ROOT / "rvc" / "models" / "embedders" / "contentvec" / "pytorch_model.bin").is_file()
    ),
    reason="rmvpe.pt or contentvec not downloaded",
)
def test_unified_extraction_end_to_end_int8(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    from rvc.lib.feature_io import load_feature_npy, save_channel_scale
    from rvc.train.extract import extract

    exp_dir = tmp_path / "exp"
    wav_dir = exp_dir / "sliced_audios"
    f0_dir = exp_dir / "f0_voiced"
    ext_dir = exp_dir / "extracted"
    wav_dir.mkdir(parents=True)
    f0_dir.mkdir(parents=True)
    ext_dir.mkdir(parents=True)

    files = []
    for i, dur in enumerate([1.1, 1.4, 1.7, 2.0]):
        wav_path = wav_dir / f"0_{i}_0.flac"
        sf.write(wav_path, _harmonic_voice(dur, 48000, freq=200.0 + 30.0 * i), 48000, format="FLAC", subtype="PCM_16")
        f0_path = f0_dir / f"0_{i}_0.flac.npy"
        emb_path = ext_dir / f"0_{i}_0.npy"
        files.append([str(wav_path), str(f0_path), str(f0_path), str(emb_path)])

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    scale = extract._calibrate_int8_scale(files, "contentvec_tta2x", device, 2)
    save_channel_scale(str(exp_dir), scale)

    extract.process_unified(
        files,
        f0_method="rmvpe",
        embedder_model="contentvec_tta2x",
        device=device,
        n_threads=2,
        feature_precision="int8",
        lengths=extract.scan_lengths([f[0] for f in files]),
        int8_scale=scale,
    )

    for wav_p, _, f0_p, emb_p in files:
        assert os.path.isfile(f0_p)
        assert os.path.isfile(emb_p)
        f0 = np.load(f0_p)
        emb = load_feature_npy(emb_p)
        assert f0.dtype == np.float32 and np.isfinite(f0).all() and (f0 > 0).sum() > 50
        assert emb.dtype == np.float32 and emb.shape[1] == 768 and np.isfinite(emb).all()
        assert abs(emb.shape[0] - f0.shape[0]) <= 4


def test_discover_speakers_fast_path_skips_subdir_walk(tmp_path, monkeypatch):
    from rvc.train.preprocess import preprocess

    root = tmp_path / "ds"
    for sid in range(5):
        d = root / f"{sid}_spk{sid}"
        d.mkdir(parents=True)
        (d / "clip.flac").write_bytes(b"")

    real_scandir = os.scandir
    scanned_paths = []

    def tracking_scandir(path):
        scanned_paths.append(os.path.abspath(str(path)))
        return real_scandir(path)

    monkeypatch.setattr(preprocess.os, "scandir", tracking_scandir)
    entries, total_files = preprocess._discover_speakers(str(root))

    assert [sid for sid, _, _ in entries] == [0, 1, 2, 3, 4]
    assert total_files is None
    assert all(pre is None for _, _, pre in entries)
    # Fast path scans ONLY input_root (zero subdirectory walks before Stage 1).
    assert scanned_paths == [os.path.abspath(str(root))]


def test_discover_speakers_rejects_non_contiguous_and_handles_helper_dir(tmp_path):
    from rvc.train.preprocess import preprocess

    # Missing speaker ID 1 -> SystemExit(1)
    bad = tmp_path / "bad"
    for name in ("0_a", "2_c"):
        d = bad / name
        d.mkdir(parents=True)
        (d / "x.wav").write_bytes(b"")
    with pytest.raises(SystemExit):
        preprocess._discover_speakers(str(bad))

    # Non-audio helper folder next to contiguous speakers -> still takes fast path without walking speakers
    with_helper = tmp_path / "helper"
    (with_helper / "old").mkdir(parents=True)
    (with_helper / "old" / "script.ps1").write_text("echo hi", encoding="utf-8")
    for sid in (0, 1):
        d = with_helper / f"{sid}_spk"
        d.mkdir(parents=True)
        (d / "x.wav").write_bytes(b"")
    entries, total_files = preprocess._discover_speakers(str(with_helper))
    assert [sid for sid, _, _ in entries] == [0, 1]
    assert total_files is None


def test_preprocess_skips_empty_and_corrupt_files_without_aborting(tmp_path):
    from rvc.train.preprocess import preprocess

    sr = 48000
    in_root = tmp_path / "ds"
    (in_root / "0_spkA").mkdir(parents=True)
    (in_root / "1_spkB").mkdir(parents=True)

    valid = _harmonic_voice(1.5, sr)
    sf.write(in_root / "0_spkA" / "good.flac", valid, sr, format="FLAC", subtype="PCM_16")
    (in_root / "0_spkA" / "empty.flac").write_bytes(b"")
    (in_root / "1_spkB" / "corrupt.flac").write_bytes(b"not a real flac header")
    sf.write(in_root / "1_spkB" / "good2.flac", valid, sr, format="FLAC", subtype="PCM_16")

    exp_dir = tmp_path / "exp"
    exp_dir.mkdir()
    preprocess.preprocess_training_set(
        input_root=str(in_root),
        sr=sr,
        num_processes=2,
        exp_dir=str(exp_dir),
        cut_preprocess="Smart Automatic",
        process_effects=True,
        noise_reduction=False,
        reduction_strength=0.7,
        chunk_len=3.0,
        overlap_len=0.3,
        normalization_mode="pre_peak_rvc",
        loading_resampling="ffmpeg",
        dataset_format="flac16",
        rms_norm_db=-18.0,
    )

    slices = sorted(os.listdir(exp_dir / "sliced_audios"))
    assert any(name.startswith("0_") for name in slices)
    assert any(name.startswith("1_") for name in slices)


def test_chunk_pending_skips_header_reads_for_large_corpora(monkeypatch):
    from rvc.train.extract import extract

    def explode(_source):
        raise AssertionError("sf.info / _clip_length must not be called in presorted fast path")

    monkeypatch.setattr(extract, "_clip_length", explode)
    files = [[f"clip_{i}.flac", "c", f"f_{i}", f"e_{i}"] for i in range(10)]
    groups = list(extract._chunk_pending(files, lambda _info: False, batch_size=4))
    assert [size for _, size in groups] == [4, 4, 2]
    assert [item[0] for g, _ in groups for item in g] == [f"clip_{i}.flac" for i in range(10)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_hspe_gpu_pytorch_parity_and_unified_extraction(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    from rvc.lib.predictors.hspe import HSPEPredictor
    from rvc.train.extract import extract

    model_path = ROOT / "rvc" / "models" / "predictors" / "hspe_offline.onnx"
    if not model_path.is_file():
        pytest.skip("hspe_offline.onnx not downloaded")

    cpu_pred = HSPEPredictor(str(model_path), device="cpu", threads=2)
    gpu_pred = HSPEPredictor(str(model_path), device="cuda:0")
    assert gpu_pred._torch_net is not None

    wavs = [_harmonic_voice(d, 16000, freq=220.0 + 40.0 * i) for i, d in enumerate([1.2, 1.5, 1.8])]
    ref = [cpu_pred.infer_100hz(w)[0] for w in wavs]
    gpu_batch = gpu_pred.infer_from_audio_batch([torch.from_numpy(w).cuda() for w in wavs])
    for f_c, f_g in zip(ref, gpu_batch):
        assert f_c.shape == f_g.shape
        both = (f_c > 0) & (f_g > 0)
        assert both.sum() > 50
        assert float(np.max(np.abs(f_c[both] - f_g[both]))) < 2.5
        vuv_match = float(((f_c > 0) == (f_g > 0)).mean())
        assert vuv_match > 0.98

    # End-to-end unified extraction (HSPE GPU + ContentVec GPU in one pass)
    exp_dir = tmp_path / "exp_hspe"
    wav_dir = exp_dir / "sliced_audios"
    f0_dir = exp_dir / "f0_voiced"
    ext_dir = exp_dir / "extracted"
    wav_dir.mkdir(parents=True)
    f0_dir.mkdir(parents=True)
    ext_dir.mkdir(parents=True)

    files = []
    for i, dur in enumerate([1.2, 1.5, 1.8]):
        wp = wav_dir / f"0_{i}_0.flac"
        sf.write(wp, _harmonic_voice(dur, 48000, freq=220.0 + 40.0 * i), 48000, format="FLAC", subtype="PCM_16")
        f0_p = f0_dir / f"0_{i}_0.flac.npy"
        emb_p = ext_dir / f"0_{i}_0.npy"
        files.append([str(wp), str(f0_p), str(f0_p), str(emb_p)])

    assert extract._is_cpu_onnx_f0("hspe", ["cuda:0"]) is False
    extract.process_unified(
        files,
        f0_method="hspe",
        embedder_model="contentvec_tta2x",
        device="cuda:0",
        n_threads=2,
        feature_precision="fp16",
        lengths=None,
    )
    for _, _, f0_p, emb_p in files:
        assert os.path.isfile(f0_p) and os.path.isfile(emb_p)
        f0 = np.load(f0_p)
        assert f0.dtype == np.float32 and np.isfinite(f0).all() and (f0 > 0).sum() > 50
