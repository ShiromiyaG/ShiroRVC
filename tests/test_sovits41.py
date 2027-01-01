"""End-to-end tests for the integrated so-vits-svc 4.1 pipeline:
preprocessing, feature extraction, GAN & Diffusion training steps,
GAN / Shallow Diffusion / Pure Diffusion inference, retrieval index / KMeans,
and Gradio + PySide6 GUI construction."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
import yaml

from rvc.lib import catalog as rvc_catalog
from rvc.sovits import common as sovits_common
from rvc.sovits.diffusion.unit2mel import Unit2Mel
from rvc.sovits.diffusion.vocoder import Vocoder
from rvc.sovits.infer import SoVitsConverter
from rvc.sovits.models import MultiPeriodDiscriminator, SynthesizerTrn
from rvc.sovits.modules import commons as sovits_commons
from rvc.sovits.modules.losses import discriminator_loss, feature_loss, generator_loss, kl_loss
from rvc.sovits.modules.mel_processing import mel_spectrogram_torch, spec_to_mel_torch
from rvc.sovits.preprocess import preprocess_dataset
from rvc.sovits.train_index import build_feature_index, build_kmeans_cluster
from rvc.sovits import utils as sovits_utils


def _make_sine_wav(path: Path, sr: int = 44100, seconds: float = 2.5, freq: float = 220.0):
    t = np.arange(int(sr * seconds), dtype=np.float32) / sr
    wav = 0.25 * np.sin(2.0 * np.pi * freq * t)
    sf.write(str(path), wav, sr, subtype="PCM_16")


def test_sovits_preprocess_and_catalog_isolation(tmp_path, monkeypatch):
    logs_root = tmp_path / "logs"
    monkeypatch.setattr(sovits_common, "SOVITS_LOGS_DIR", logs_root)

    ds = tmp_path / "raw_ds" / "alice"
    ds.mkdir(parents=True)
    for i in range(3):
        _make_sine_wav(ds / f"clip_{i}.wav", seconds=1.5, freq=200.0 + 30.0 * i)

    res = preprocess_dataset(
        model_name="demo_sovits",
        dataset_path=str(tmp_path / "raw_ds"),
        cut_preprocess="Simple",
        loading_resampling="librosa",
        normalization_mode="pre_peak_rvc",
        vol_aug=True,
        cpu_threads=1,
    )
    assert res["train_count"] >= 2
    assert res["val_count"] >= 1
    assert res["speakers"] == {"alice": 0}
    # Must create logs/<model_name>/sovits (like Rectified's logs/<model_name>/flow), NOT logs/sovits/<model_name>
    assert (logs_root / "demo_sovits" / "sovits").is_dir()
    assert not (logs_root / "sovits").exists()
    assert Path(res["gan_config"]) == logs_root / "demo_sovits" / "sovits" / "config.json"
    assert Path(res["diffusion_config"]) == logs_root / "demo_sovits" / "sovits" / "diffusion" / "config.yaml"
    assert sovits_common.list_experiments(logs_root) == ["demo_sovits"]
    assert Path(res["gan_config"]).is_file()
    assert Path(res["diffusion_config"]).is_file()
    gan_written = json.loads(Path(res["gan_config"]).read_text(encoding="utf-8"))
    diff_written = yaml.safe_load(Path(res["diffusion_config"]).read_text(encoding="utf-8"))
    assert gan_written["model"]["speech_encoder"] == "vec768l12_tta2x"
    assert diff_written["data"]["encoder"] == "vec768l12_tta2x"
    assert diff_written["data"]["encoder_hop_size"] == 160

    # Test batched Classic-RVC-backed extract_features (mocking F0 & ContentVec for fast CPU run)
    from rvc.sovits import extract as sovits_extract

    class _DummyF0:
        def __init__(self, f0_method="rmvpe", device="cpu"):
            self.model = None

        def compute_f0(self, x, p_len=None):
            return np.full(max(4, len(x) // 160), 220.0, dtype=np.float32)

    class _DummyEmbedder(torch.nn.Module):
        def forward(self, input_values, output_hidden_states=False, return_dict=True):
            frames = max(1, (input_values.shape[-1] - 400) // 320 + 1)
            out = torch.ones((input_values.shape[0], frames, 768), dtype=torch.float32)
            return type("Out", (), {"last_hidden_state": out})()

    monkeypatch.setattr(sovits_extract, "FeatureInput", _DummyF0)
    monkeypatch.setattr(sovits_extract, "load_embedder_model", lambda _k: (_DummyEmbedder(), False))

    n_ext = sovits_extract.extract_features(
        model_name="demo_sovits",
        f0_predictor="rmvpe",
        speech_encoder="vec768l12_tta2x",
        use_diff=False,
        gpu="-",
        cpu_threads=1,
        feature_precision="fp16",
    )
    assert n_ext >= 3
    wavs = sorted((logs_root / "demo_sovits" / "sovits" / "dataset" / "44k" / "alice").glob("*.wav"))
    assert wavs
    sample = wavs[0]
    assert Path(str(sample) + ".f0.npy").is_file()
    assert Path(str(sample) + ".soft.pt").is_file()
    assert not Path(str(sample).replace(".wav", ".spec.pt")).exists()
    assert Path(str(sample) + ".vol.npy").is_file()
    # Verify TextAudioSpeakerLoader computes spec on-the-fly without writing .spec.pt
    from rvc.sovits.data_utils import TextAudioSpeakerLoader

    hps_loaded = sovits_utils.get_hparams_from_file(res["gan_config"])
    loader = TextAudioSpeakerLoader(hps_loaded.data.training_files, hps_loaded, all_in_mem=False)
    c_item, f0_item, spec_item, wav_item, spk_item, uv_item, vol_item = loader[0]
    assert spec_item.shape[0] == hps_loaded.data.filter_length // 2 + 1
    assert spec_item.shape[1] == c_item.shape[1] == f0_item.shape[0]
    assert not Path(str(sample).replace(".wav", ".spec.pt")).exists()
    soft = torch.load(str(sample) + ".soft.pt", weights_only=False)
    assert soft.dtype == torch.float16 and soft.shape[0] == 1 and soft.shape[1] == 768
    # Guard against torch.save serialising an entire batch's shared storage (16x disk bloat):
    expected_bytes = soft.numel() * soft.element_size()
    actual_bytes = Path(str(sample) + ".soft.pt").stat().st_size
    assert actual_bytes < expected_bytes + 8192, f".soft.pt bloated: {actual_bytes} vs {expected_bytes}"
    # Also verify fp32 extraction does not share batch storage across multiple equal-length clips:
    sovits_extract.extract_features(
        model_name="demo_sovits",
        f0_predictor="rmvpe",
        speech_encoder="vec768l12_tta2x",
        use_diff=False,
        gpu="-",
        cpu_threads=1,
        feature_precision="fp32",
        overwrite=True,
    )
    soft32 = torch.load(str(sample) + ".soft.pt", weights_only=False)
    assert soft32.dtype == torch.float32
    assert Path(str(sample) + ".soft.pt").stat().st_size < soft32.numel() * 4 + 8192

    # Classic RVC catalog must ignore files inside logs/<model>/sovits
    assert "sovits" not in rvc_catalog.list_training_models(logs_root)
    assert rvc_catalog.list_models(logs_root) == []


def test_sovits_gan_and_diffusion_train_and_all_infer_modes(tmp_path, monkeypatch):
    """Verify GAN step, Diffusion step, retrieval index, and GAN / Shallow Diffusion / Pure Diffusion inference."""
    voc_path = sovits_common.resolve_path(sovits_common.default_nsf_hifigan_path())
    if not os.path.isfile(voc_path):
        pytest.skip("pc_nsf_hifigan_ft_44.1k_hop512_128bin_vocoder.pth not present")

    torch.manual_seed(0)
    sr = 44100
    hop = 512
    n_fft = 2048
    ssl_dim = 32
    frames = 40
    seg_frames = 16
    seg_size = seg_frames * hop

    # 1) Tiny GAN train step
    gan_cfg = {
        "train": {
            "log_interval": 10,
            "eval_interval": 100,
            "seed": 1234,
            "epochs": 2,
            "learning_rate": 1e-4,
            "betas": [0.8, 0.99],
            "eps": 1e-9,
            "batch_size": 2,
            "fp16_run": False,
            "half_type": "fp16",
            "lr_decay": 0.999,
            "segment_size": seg_size,
            "init_lr_ratio": 1,
            "warmup_epochs": 0,
            "c_mel": 45,
            "c_kl": 1.0,
            "use_sr": True,
            "max_speclen": 512,
            "keep_ckpts": 2,
            "all_in_mem": False,
            "vol_aug": False,
        },
        "data": {
            "training_files": "",
            "validation_files": "",
            "max_wav_value": 32768.0,
            "sampling_rate": sr,
            "filter_length": n_fft,
            "hop_length": hop,
            "win_length": n_fft,
            "n_mel_channels": 80,
            "mel_fmin": 0.0,
            "mel_fmax": 22050,
            "unit_interpolate_mode": "nearest",
        },
        "model": {
            "inter_channels": 32,
            "hidden_channels": 32,
            "filter_channels": 64,
            "n_heads": 2,
            "n_layers": 2,
            "kernel_size": 3,
            "p_dropout": 0.0,
            "resblock": "1",
            "resblock_kernel_sizes": [3, 7],
            "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5]],
            "upsample_rates": [8, 8, 2, 2, 2],
            "upsample_initial_channel": 64,
            "upsample_kernel_sizes": [16, 16, 4, 4, 4],
            "n_layers_q": 2,
            "n_layers_trans_flow": 2,
            "n_flow_layer": 2,
            "use_spectral_norm": False,
            "gin_channels": ssl_dim,
            "ssl_dim": ssl_dim,
            "n_speakers": 2,
            "vocoder_name": "nsf-hifigan",
            "speech_encoder": "vec768l12",
            "speaker_embedding": False,
            "vol_embedding": False,
            "use_depthwise_conv": False,
            "flow_share_parameter": False,
            "use_automatic_f0_prediction": True,
            "use_transformer_flow": False,
        },
        "spk": {"alice": 0, "bob": 1},
    }
    hps = sovits_utils.HParams(**gan_cfg)
    net_g = SynthesizerTrn(n_fft // 2 + 1, seg_frames, **hps.model)
    net_d = MultiPeriodDiscriminator(False)
    opt_g = torch.optim.AdamW(net_g.parameters(), lr=1e-4)
    opt_d = torch.optim.AdamW(net_d.parameters(), lr=1e-4)

    c = torch.randn(2, ssl_dim, frames)
    f0 = torch.full((2, frames), 220.0)
    uv = torch.ones(2, frames)
    y = torch.randn(2, 1, frames * hop) * 0.1
    spec = torch.abs(torch.randn(2, n_fft // 2 + 1, frames)) + 1e-3
    g = torch.tensor([[0], [1]], dtype=torch.long)
    lengths = torch.tensor([frames, frames], dtype=torch.long)

    mel = spec_to_mel_torch(spec, n_fft, 80, sr, 0.0, 22050)
    y_hat, ids_slice, z_mask, (z, z_p, m_p, logs_p, m_q, logs_q), pred_lf0, _norm_lf0, lf0 = net_g(
        c, f0, uv, spec, g=g, c_lengths=lengths, spec_lengths=lengths, vol=None
    )
    y_mel = sovits_commons.slice_segments(mel, ids_slice, seg_frames)
    y_hat_mel = mel_spectrogram_torch(y_hat.squeeze(1), n_fft, 80, sr, hop, n_fft, 0.0, 22050)
    y_slice = sovits_commons.slice_segments(y, ids_slice * hop, seg_size)

    y_dr, y_dg, _, _ = net_d(y_slice, y_hat.detach())
    loss_d, _, _ = discriminator_loss(y_dr, y_dg)
    opt_d.zero_grad()
    loss_d.backward()
    opt_d.step()

    y_dr, y_dg, fm_r, fm_g = net_d(y_slice, y_hat)
    loss_g = (
        generator_loss(y_dg)[0]
        + feature_loss(fm_r, fm_g)
        + torch.nn.functional.l1_loss(y_mel, y_hat_mel) * 45.0
        + kl_loss(z_p, logs_q, m_p, logs_p, z_mask)
        + torch.nn.functional.mse_loss(pred_lf0, lf0)
    )
    opt_g.zero_grad()
    loss_g.backward()
    opt_g.step()
    assert torch.isfinite(loss_d) and torch.isfinite(loss_g)

    exp_dir = tmp_path / "exp"
    diff_dir = exp_dir / "diffusion"
    diff_dir.mkdir(parents=True)
    gan_ckpt = exp_dir / "G_10.pth"
    gan_cfg_path = exp_dir / "config.json"
    gan_cfg_path.write_text(json.dumps(gan_cfg, indent=2), encoding="utf-8")
    sovits_utils.save_checkpoint(net_g, opt_g, 1e-4, 1, str(gan_ckpt), config=gan_cfg)

    # 2) Tiny Diffusion (Unit2Mel + GaussianDiffusion) train step + save
    vocoder = Vocoder("nsf-hifigan", voc_path, device="cpu")
    assert vocoder.dimension == 128
    diff_model = Unit2Mel(
        input_channel=ssl_dim,
        n_spk=2,
        use_pitch_aug=True,
        out_dims=vocoder.dimension,
        n_layers=2,
        n_chans=32,
        n_hidden=32,
        timesteps=20,
        k_step_max=20,
    )
    opt_diff = torch.optim.AdamW(diff_model.parameters(), lr=1e-4)
    units_d = torch.randn(2, frames, ssl_dim)
    f0_d = torch.full((2, frames, 1), 220.0)
    vol_d = torch.rand(2, frames, 1) * 0.2
    gt_mel = vocoder.extract(y.squeeze(1), sr)[:, :frames, :]
    loss_diff = diff_model(
        units_d, f0_d, vol_d, g, aug_shift=torch.zeros(2, 1, 1), gt_spec=gt_mel, infer=False, k_step=20
    )
    opt_diff.zero_grad()
    loss_diff.backward()
    opt_diff.step()
    assert torch.isfinite(loss_diff)

    diff_ckpt = diff_dir / "model_10.pt"
    diff_cfg = {
        "data": {
            "sampling_rate": sr,
            "block_size": hop,
            "duration": 1.0,
            "encoder": "vec768l12",
            "encoder_sample_rate": 16000,
            "encoder_hop_size": 320,
            "encoder_out_channels": ssl_dim,
            "unit_interpolate_mode": "nearest",
        },
        "model": {
            "type": "Diffusion",
            "n_layers": 2,
            "n_chans": 32,
            "n_hidden": 32,
            "use_pitch_aug": True,
            "timesteps": 20,
            "k_step_max": 20,
            "n_spk": 2,
        },
        "device": "cpu",
        "vocoder": {"type": "nsf-hifigan", "ckpt": voc_path},
        "infer": {"speedup": 5, "method": "dpm-solver++"},
        "env": {"expdir": str(diff_dir), "gpu_id": 0},
        "spk": {"alice": 0, "bob": 1},
    }
    torch.save({"global_step": 10, "model": diff_model.state_dict(), "config": diff_cfg}, diff_ckpt)
    diff_cfg_path = diff_dir / "config.yaml"
    with open(diff_cfg_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(diff_cfg, fh)

    # 3) Retrieval index + KMeans cluster build
    spk_ds = exp_dir / "dataset" / "44k" / "alice"
    spk_ds.mkdir(parents=True)
    for idx in range(2):
        torch.save(torch.randn(1, ssl_dim, 60), spk_ds / f"u{idx}.wav.soft.pt")
    monkeypatch.setattr("rvc.sovits.train_index.gan_config_path", lambda _n: gan_cfg_path)
    monkeypatch.setattr("rvc.sovits.train_index.dataset_dir", lambda _n: exp_dir / "dataset" / "44k")
    monkeypatch.setattr("rvc.sovits.train_index.experiment_dir", lambda _n: exp_dir)
    # Single speaker config for index build (bob has no files)
    gan_cfg_idx = json.loads(gan_cfg_path.read_text(encoding="utf-8"))
    gan_cfg_idx["spk"] = {"alice": 0}
    gan_cfg_path.write_text(json.dumps(gan_cfg_idx, indent=2), encoding="utf-8")
    idx_file = build_feature_index("demo")
    km_file = build_kmeans_cluster("demo", n_clusters=8)
    assert Path(idx_file).is_file() and Path(km_file).is_file()
    # Restore 2-speaker config
    gan_cfg_path.write_text(json.dumps(gan_cfg, indent=2), encoding="utf-8")

    # 4) Inference in all 3 modes (mocking encoder + f0 to keep CPU test fast & deterministic)
    class _DummyEncoder:
        def encoder(self, wav16k):
            t = max(4, wav16k.shape[-1] // 320)
            return torch.randn(1, ssl_dim, t, device=wav16k.device)

    class _DummyF0:
        def compute_f0_uv(self, wav):
            n = max(4, len(wav) // hop)
            return np.full(n, 220.0, dtype=np.float32), np.ones(n, dtype=np.float32)

    seen_encoders = []

    def _capture_encoder(name, *a, **kw):
        seen_encoders.append(name)
        return _DummyEncoder()

    monkeypatch.setattr("rvc.sovits.infer.get_speech_encoder", _capture_encoder)
    monkeypatch.setattr("rvc.sovits.infer.get_f0_predictor", lambda *a, **kw: _DummyF0())

    # Remove external config.json and config.yaml to verify embedded configs work standalone!
    gan_cfg_path.unlink()
    diff_cfg_path.unlink()
    assert sovits_common.read_speakers_for_model(str(gan_ckpt), "gan") == ["alice", "bob"]
    assert sovits_common.read_speakers_for_model(str(diff_ckpt), "diffusion") == ["alice", "bob"]

    in_wav = tmp_path / "input.wav"
    _make_sine_wav(in_wav, sr=sr, seconds=0.8)

    conv = SoVitsConverter()
    conv.device = torch.device("cpu")
    for mode in ("gan", "shallow_diffusion", "only_diffusion"):
        out_wav = tmp_path / f"out_{mode}.wav"
        written = conv.convert(
            input_path=str(in_wav),
            output_path=str(out_wav),
            model_path=str(gan_ckpt),
            config_path="",
            speaker="alice",
            pitch=0,
            f0_method="rmvpe",
            mode=mode,
            diffusion_model_path=str(diff_ckpt),
            diffusion_config_path="",
            k_step=10,
            diff_method="dpm-solver++",
            diff_speedup=5,
            cluster_model_path=idx_file if mode == "gan" else "",
            cluster_infer_ratio=0.5 if mode == "gan" else 0.0,
            feature_retrieval=True,
            pad_seconds=0.1,
            export_format="WAV",
        )
        assert written is not None and Path(written).is_file()
        audio, out_sr = sf.read(written)
        assert out_sr == sr and len(audio) > 0 and np.isfinite(audio).all()
    assert seen_encoders[-1] == "vec768l12"
    # Explicit speech_encoder override at inference time
    out_override = tmp_path / "out_override.wav"
    written_ov = conv.convert(
        input_path=str(in_wav),
        output_path=str(out_override),
        model_path=str(gan_ckpt),
        speaker="alice",
        speech_encoder="vec768l12_tta2x",
        mode="gan",
    )
    assert written_ov is not None and Path(written_ov).is_file()
    assert seen_encoders[-1] == "vec768l12_tta2x"
    conv.unload()


def test_sovits_gradio_and_qt_views_construct():
    import gradio as gr
    from tabs.download.download import download_tab
    from tabs.sovits.sovits import sovits_tab

    with gr.Blocks():
        with gr.Tab("so-vits-svc 4.1") as tab:
            sovits_tab(tab)
        with gr.Tab("Download"):
            download_tab()

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from gui.views.sovits import SoVitsPage

    app = QApplication.instance() or QApplication([])
    page = SoVitsPage()
    assert page.tabs.count() == 2
    assert page.mode.combo.count() == 3
    assert not hasattr(page, "gan_config")
    assert not hasattr(page, "diff_config")
    assert page.speech_encoder.text() == "vec768l12_tta2x"
    assert [page.speech_encoder.combo.itemText(i) for i in range(page.speech_encoder.combo.count())] == [
        "vec768l12_tta2x",
        "vec768l12",
    ]
    assert page.infer_speech_encoder.text() == "auto"
    assert [page.infer_speech_encoder.combo.itemText(i) for i in range(page.infer_speech_encoder.combo.count())] == [
        "auto",
        "vec768l12_tta2x",
        "vec768l12",
    ]
    assert page.cut_preprocess.text() == "Smart Automatic"
    assert page.normalization.text() == "pre_peak_rvc"
    assert page.resampling.text() == "ffmpeg"
    assert page.feature_precision.text() == "fp32"
    assert page.gan_pretrained.isChecked() is True
    assert page.gan_custom_pretrained.isChecked() is False
    assert page.diff_pretrained.isChecked() is True
    assert page.diff_custom_pretrained.isChecked() is False
    page.deleteLater()
    app.processEvents()


def test_sovits_vec768l12_tta2x_doubles_frame_rate(monkeypatch):
    from rvc.sovits.encoders import ShiroSpeechEncoder

    class _DummyContentVec(torch.nn.Module):
        def forward(self, input_values, output_hidden_states=False, return_dict=True):
            frames = max(1, (input_values.shape[-1] - 400) // 320 + 1)
            out = torch.arange(frames, dtype=torch.float32).view(1, frames, 1).expand(1, frames, 768)
            return type("Out", (), {"last_hidden_state": out})()

    monkeypatch.setattr("rvc.sovits.encoders.load_embedder_model", lambda _k: (_DummyContentVec(), False))
    enc_1x = ShiroSpeechEncoder("vec768l12", device="cpu")
    enc_2x = ShiroSpeechEncoder("vec768l12_tta2x", device="cpu")
    wav16k = torch.zeros(16000)
    out_1x = enc_1x.encoder(wav16k)
    out_2x = enc_2x.encoder(wav16k)
    assert out_1x.shape[0] == 1 and out_1x.shape[1] == 768
    assert out_2x.shape[0] == 1 and out_2x.shape[1] == 768
    assert out_2x.shape[2] >= 2 * out_1x.shape[2] - 2


def test_sovits_default_pretrain_downloads_and_routing(monkeypatch):
    import core
    from rvc.lib.extras import prerequisites_download as pdl

    # Verify exact HF URLs & destinations when files are missing
    monkeypatch.setattr(pdl.os.path, "exists", lambda _p: False)
    missing = list(pdl._missing(pdl.sovits_pretrains_list))
    assert missing == [
        (
            "https://huggingface.co/shiromiya/ShiroRVC-Resources/resolve/main/so-vits-svc-4-1/G_0.pth",
            os.path.join("rvc/models/pretraineds/sovits/", "G_0.pth"),
        ),
        (
            "https://huggingface.co/shiromiya/ShiroRVC-Resources/resolve/main/so-vits-svc-4-1/D_0.pth",
            os.path.join("rvc/models/pretraineds/sovits/", "D_0.pth"),
        ),
        (
            "https://huggingface.co/shiromiya/ShiroRVC-Resources/resolve/main/so-vits-svc-4-1/model_0.pt",
            os.path.join("rvc/models/pretraineds/sovits/", "model_0.pt"),
        ),
        (
            "https://huggingface.co/shiromiya/ShiroRVC-Resources/resolve/main/vocoders/pc_nsf_hifigan_44.1k_hop512_128bin_vocoder.pth",
            os.path.join("rvc/models/vocoders/", "pc_nsf_hifigan_44.1k_hop512_128bin_vocoder.pth"),
        ),
    ]

    # Verify download_sovits_pretraineds scopes GAN vs Diffusion vs Vocoder
    seen_downloads = []
    monkeypatch.setattr(pdl, "_download", lambda entries, desc: seen_downloads.append((entries, desc)))
    pdl.download_sovits_pretraineds("gan")
    pdl.download_sovits_pretraineds("diffusion")
    pdl.download_sovits_pretraineds("vocoder")
    pdl.prequisites_download_pipeline(pretraineds_hifigan=True, models=False, exe=False)
    assert seen_downloads[0][0] == [("so-vits-svc-4-1/", ["G_0.pth", "D_0.pth"])]
    assert seen_downloads[1][0] == [
        ("so-vits-svc-4-1/", ["model_0.pt"]),
        ("vocoders/", ["pc_nsf_hifigan_44.1k_hop512_128bin_vocoder.pth"]),
    ]
    assert seen_downloads[2][0] == [("vocoders/", ["pc_nsf_hifigan_44.1k_hop512_128bin_vocoder.pth"])]
    assert ("so-vits-svc-4-1/", ["G_0.pth", "D_0.pth", "model_0.pt"]) in seen_downloads[3][0]
    assert ("vocoders/", ["pc_nsf_hifigan_44.1k_hop512_128bin_vocoder.pth"]) in seen_downloads[3][0]

    # Verify core.py defaults to downloaded G_0/D_0/model_0 when pretrained=True
    dl_calls = []
    specs = []
    monkeypatch.setattr(core, "download_sovits_pretraineds", lambda kind=None: dl_calls.append(kind))
    monkeypatch.setattr(core, "_run_sovits_trainer", lambda script, spec: specs.append((script, spec)) or "ok")

    core.run_sovits_gan_train_script("demo_m", pretrained=True, custom_pretrained=False)
    core.run_sovits_gan_train_script("demo_m", pretrained=False)
    core.run_sovits_gan_train_script("demo_m", pretrained=True, custom_pretrained=True, pretrained_g="customG.pth", pretrained_d="customD.pth")
    core.run_sovits_diffusion_train_script("demo_m", pretrained=True, custom_pretrained=False, vocoder_ckpt=__file__)
    core.run_sovits_diffusion_train_script("demo_m", pretrained=False, vocoder_ckpt=__file__)
    core.run_sovits_diffusion_train_script("demo_m", pretrained=False, vocoder_ckpt="")

    assert dl_calls[:2] == ["gan", "diffusion"]
    assert specs[0][1]["pretrained"] is True
    assert specs[0][1]["pretrained_g"].replace("\\", "/").endswith("rvc/models/pretraineds/sovits/G_0.pth")
    assert specs[0][1]["pretrained_d"].replace("\\", "/").endswith("rvc/models/pretraineds/sovits/D_0.pth")
    assert specs[1][1]["pretrained"] is False
    assert specs[1][1]["pretrained_g"] == "" and specs[1][1]["pretrained_d"] == ""
    assert specs[2][1]["pretrained_g"] == "customG.pth" and specs[2][1]["pretrained_d"] == "customD.pth"
    assert specs[3][1]["pretrained"] is True
    assert specs[3][1]["pretrained_diffusion"].replace("\\", "/").endswith("rvc/models/pretraineds/sovits/model_0.pt")
    assert specs[4][1]["pretrained"] is False and specs[4][1]["pretrained_diffusion"] == ""


def test_sovits_eager_speed_optimizations_numerical_equivalence():
    from rvc.sovits.data_utils import BucketBatchSampler
    from rvc.sovits.models import DiscriminatorS, MultiPeriodDiscriminator, _fast_grouped_conv1d
    from rvc.sovits.modules import commons
    from rvc.sovits.utils import f0_to_coarse

    # 1. Vectorized slice_segments & slice_pitch_segments match reference loop
    torch.manual_seed(0)
    x = torch.randn(4, 16, 40)
    pitch = torch.randn(4, 40)
    ids = torch.tensor([0, 5, 12, 23], dtype=torch.long)
    seg = 10
    got_x = commons.slice_segments(x, ids, seg)
    got_p = commons.slice_pitch_segments(pitch, ids, seg)
    for i in range(4):
        assert torch.equal(got_x[i], x[i, :, ids[i] : ids[i] + seg])
        assert torch.equal(got_p[i], pitch[i, ids[i] : ids[i] + seg])

    # 2. Simplified f0_to_coarse matches upstream boundaries (including unvoiced 0 Hz)
    f0 = torch.tensor([0.0, 49.0, 50.0, 220.0, 1100.0, 2000.0])
    coarse = f0_to_coarse(f0)
    assert coarse.dtype == torch.long
    assert int(coarse[0]) == 1
    assert int(coarse[-1]) == 255
    assert int(coarse[3]) > 1 and int(coarse[3]) < 255

    # 3. _fast_grouped_conv1d matches nn.Conv1d exactly (and preserves state_dict)
    ds = DiscriminatorS()
    h = torch.randn(2, 1, 2048)
    with torch.no_grad():
        for layer in ds.convs:
            ref = layer(h)
            if layer.groups > 1:
                got = _fast_grouped_conv1d(layer, h)
                assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4)
            h = ref

    # 4. MultiPeriodDiscriminator batched vs detach_real parity
    mpd = MultiPeriodDiscriminator()
    y = torch.randn(2, 1, 2048)
    y_hat = torch.randn(2, 1, 2048, requires_grad=True)
    with torch.no_grad():
        r1, g1, fr1, fg1 = mpd(y, y_hat, detach_real=False)
        r2, g2, fr2, fg2 = mpd(y, y_hat, detach_real=True)
    for a, b in zip(r1, r2):
        assert torch.allclose(a, b, atol=1e-4, rtol=1e-4)
    for a, b in zip(g1, g2):
        assert torch.allclose(a, b, atol=1e-4, rtol=1e-4)
    for dr1, dr2 in zip(fr1, fr2):
        for a, b in zip(dr1, dr2):
            assert torch.allclose(a, b, atol=1e-4, rtol=1e-4)
    for dg1, dg2 in zip(fg1, fg2):
        for a, b in zip(dg1, dg2):
            assert torch.allclose(a, b, atol=1e-4, rtol=1e-4)

    # 5. BucketBatchSampler covers lengths without crashing on single/DDP/tiny
    lengths = [50, 55, 60, 62, 250, 255, 258, 260, 120, 130, 135, 140]
    sampler = BucketBatchSampler(lengths, batch_size=4, shuffle=True, drop_last=True)
    batches = list(sampler)
    assert len(batches) == 3
    assert sorted(idx for b in batches for idx in b) == list(range(len(lengths)))
    tiny_sampler = BucketBatchSampler([100, 120], batch_size=8, drop_last=False)
    assert len(list(tiny_sampler)) == 1


def test_sovits_final_lr_ratio_defaults_and_schedules(monkeypatch):
    import core
    from rvc.train.schedules import prepare_schedulers

    # 1. core.py defaults use_lr_final_ratio=True with 0.25 (GAN) and 0.1 (Diffusion)
    specs = []
    monkeypatch.setattr(core, "download_sovits_pretraineds", lambda kind=None: None)
    monkeypatch.setattr(core, "_run_sovits_trainer", lambda script, spec: specs.append((script, spec)) or "ok")

    core.run_sovits_gan_train_script("demo_lr", pretrained=False)
    core.run_sovits_gan_train_script("demo_lr", pretrained=False, use_lr_final_ratio=False, lr_final_ratio=0.5)
    core.run_sovits_diffusion_train_script("demo_lr", pretrained=False, vocoder_ckpt=__file__)
    core.run_sovits_diffusion_train_script(
        "demo_lr", pretrained=False, vocoder_ckpt=__file__, use_lr_final_ratio=False, lr_final_ratio=0.2
    )

    assert specs[0][1]["use_lr_final_ratio"] is True and specs[0][1]["lr_final_ratio"] == 0.25
    assert specs[1][1]["use_lr_final_ratio"] is False and specs[1][1]["lr_final_ratio"] == 0.5
    assert specs[2][1]["use_lr_final_ratio"] is True and specs[2][1]["lr_final_ratio"] == 0.1
    assert specs[3][1]["use_lr_final_ratio"] is False and specs[3][1]["lr_final_ratio"] == 0.2

    # 2. GAN exp-decay horizon reaches base_lr * 0.25 at end of run
    p_g = torch.nn.Parameter(torch.zeros(2))
    p_d = torch.nn.Parameter(torch.zeros(2))
    opt_g = torch.optim.AdamW([p_g], lr=1e-4)
    opt_d = torch.optim.AdamW([p_d], lr=1e-4)
    dummy_loader = [None] * 4
    sch_g, sch_d = prepare_schedulers(
        opt_g, opt_d, "exp decay epoch", "exp decay epoch", 0.999875,
        total_epoch_count=10, epoch_str=1, global_step=0, train_loader=dummy_loader,
        fresh_start=True, lr_final_ratio=0.25,
    )
    assert abs(opt_g.param_groups[0]["lr"] - 1e-4) < 1e-10
    for _ in range(10):
        opt_g.step(); opt_d.step()
        sch_g.step(); sch_d.step()
    assert abs(opt_g.param_groups[0]["lr"] - 0.25e-4) < 1e-8
    assert abs(opt_d.param_groups[0]["lr"] - 0.25e-4) < 1e-8

    # 3. Diffusion cosine-step horizon reaches base_lr * 0.1 at end of run & resumes smoothly
    p = torch.nn.Parameter(torch.zeros(2))
    opt = torch.optim.AdamW([p], lr=1e-4)
    sch, _ = prepare_schedulers(
        opt, opt, "cosine annealing step", "none", 0.5,
        total_epoch_count=5, epoch_str=1, global_step=0, train_loader=dummy_loader,
        fresh_start=True, lr_final_ratio=0.1,
    )
    for _ in range(20):
        opt.step(); sch.step()
    assert abs(opt.param_groups[0]["lr"] - 0.1e-4) < 1e-8

    # Resumed diffusion anchored at half LR continues smoothly to 0.1x without jumping
    p2 = torch.nn.Parameter(torch.zeros(2))
    opt2 = torch.optim.AdamW([p2], lr=1e-4)
    opt2.param_groups[0]["initial_lr"] = 1e-4
    opt2.param_groups[0]["lr"] = 0.5e-4
    sch2, _ = prepare_schedulers(
        opt2, opt2, "cosine annealing step", "none", 0.5,
        total_epoch_count=5, epoch_str=1, global_step=10, train_loader=dummy_loader,
        fresh_start=False, lr_final_ratio=0.1, horizon_start_step=9,
    )
    assert abs(opt2.param_groups[0]["lr"] - 0.5e-4) < 1e-8
    for _ in range(19):
        opt2.step(); sch2.step()
    assert abs(opt2.param_groups[0]["lr"] - 0.1e-4) < 1e-7


def test_sovits_small_inference_models_export_and_load(tmp_path, monkeypatch):
    import core
    from rvc.sovits import common as sv_common
    from rvc.sovits.diffusion.unit2mel import Unit2Mel
    from rvc.sovits.infer import SoVitsConverter
    from rvc.sovits.models import SynthesizerTrn
    from rvc.sovits.train_diff import _save_small_diffusion_model
    from rvc.sovits.train_gan import _save_small_gan_model

    # 1. Verify core.py defaults save_weight_models=True and passes False through
    specs = []
    monkeypatch.setattr(core, "download_sovits_pretraineds", lambda kind=None: None)
    monkeypatch.setattr(core, "_run_sovits_trainer", lambda script, spec: specs.append((script, spec)) or "ok")
    core.run_sovits_gan_train_script("demo_sm", pretrained=False)
    core.run_sovits_gan_train_script("demo_sm", pretrained=False, save_weight_models=False)
    core.run_sovits_diffusion_train_script("demo_sm", pretrained=False, vocoder_ckpt=__file__)
    core.run_sovits_diffusion_train_script("demo_sm", pretrained=False, vocoder_ckpt=__file__, save_weight_models=False)
    assert specs[0][1]["save_weight_models"] is True
    assert specs[1][1]["save_weight_models"] is False
    assert specs[2][1]["save_weight_models"] is True
    assert specs[3][1]["save_weight_models"] is False

    # 2. Export small GAN model (FP16, no enc_q, no optimizer, embedded config)
    exp_dir = tmp_path / "demo_sm" / "sovits"
    diff_dir = exp_dir / "diffusion"
    diff_dir.mkdir(parents=True)
    gan_cfg = {
        "train": {"segment_size": 1024},
        "data": {"filter_length": 256, "hop_length": 64, "win_length": 256, "sampling_rate": 44100, "n_mel_channels": 80, "mel_fmin": 0.0, "mel_fmax": 22050, "unit_interpolate_mode": "nearest"},
        "model": {
            "inter_channels": 32, "hidden_channels": 32, "filter_channels": 64, "n_heads": 2,
            "n_layers": 2, "kernel_size": 3, "p_dropout": 0.0, "resblock": "1",
            "resblock_kernel_sizes": [3], "resblock_dilation_sizes": [[1, 3, 5]],
            "upsample_rates": [8, 8], "upsample_initial_channel": 64, "upsample_kernel_sizes": [16, 16],
            "gin_channels": 32, "ssl_dim": 768, "n_speakers": 1, "sampling_rate": 44100,
            "vol_embedding": False, "vocoder_name": "nsf-hifigan", "speech_encoder": "vec768l12_tta2x",
            "use_automatic_f0_prediction": True, "n_flow_layer": 2,
        },
        "spk": {"alice": 0},
    }
    net_g = SynthesizerTrn(129, 16, **gan_cfg["model"])
    fname = _save_small_gan_model(str(exp_dir), "demo_sm", net_g, epoch=5, step=200, config=gan_cfg)
    assert fname == "demo_sm_5e_200s.pth"
    gan_small_path = exp_dir / fname
    payload = torch.load(gan_small_path, map_location="cpu", weights_only=False)
    assert payload["inference_only"] is True
    assert "optimizer" not in payload
    assert not any("enc_q" in k for k in payload["model"])
    assert all(v.dtype == torch.float16 for v in payload["model"].values() if v.is_floating_point())
    assert payload["config"]["spk"] == {"alice": 0}

    # Standalone inference load without any config.json on disk
    conv = SoVitsConverter()
    conv.device = torch.device("cpu")
    conv._load_gan(str(gan_small_path))
    assert conv.net_g is not None
    c = torch.randn(1, 768, 12)
    f0 = torch.full((1, 12), 220.0)
    uv = torch.ones(1, 12)
    out, _ = conv.net_g.infer(c, f0, uv, g=torch.zeros(1, dtype=torch.long))
    assert out.shape[0] == 1 and out.shape[-1] == 12 * 64

    # 3. Export small Diffusion model (FP16, no optimizer, embedded config)
    diff_cfg = {
        "data": {"encoder": "vec768l12_tta2x", "encoder_out_channels": 768, "sampling_rate": 44100, "block_size": 512},
        "model": {"n_spk": 1, "use_pitch_aug": True, "n_layers": 2, "n_chans": 32, "n_hidden": 32, "timesteps": 20, "k_step_max": 20},
        "infer": {"speedup": 5, "method": "dpm-solver++"},
        "spk": {"alice": 0},
    }
    diff_model = Unit2Mel(768, 1, True, 128, 2, 32, 32, 20, 20)
    dfname = _save_small_diffusion_model(str(diff_dir), "demo_sm", diff_model, epoch=5, step=200, config=diff_cfg)
    assert dfname == "demo_sm_diff_5e_200s.pt"
    diff_small_path = diff_dir / dfname
    dpayload = torch.load(diff_small_path, map_location="cpu", weights_only=False)
    assert dpayload["inference_only"] is True
    assert "optimizer" not in dpayload
    assert all(v.dtype == torch.float16 for v in dpayload["model"].values() if v.is_floating_point())
    assert dpayload["config"]["spk"] == {"alice": 0}
    # Load FP16 weights back into FP32 Unit2Mel cleanly
    reloaded = Unit2Mel(768, 1, True, 128, 2, 32, 32, 20, 20)
    reloaded.load_state_dict(dpayload["model"])

    # 4. Catalog discovery finds both small models under logs/<exp>/sovits
    monkeypatch.setattr(sv_common, "SOVITS_LOGS_DIR", tmp_path)
    assert any(p.endswith("demo_sm_5e_200s.pth") for p in sv_common.list_gan_models())
    assert any(p.endswith("demo_sm_diff_5e_200s.pt") for p in sv_common.list_diffusion_models())
    guessed_diff, _ = sv_common.guess_diffusion_for(str(gan_small_path))
    assert guessed_diff.endswith("demo_sm_diff_5e_200s.pt")


def test_sovits_experiment_root_and_subdir_discovery(tmp_path, monkeypatch):
    """Inference discovery accepts models in both logs/<exp>/sovits and logs/<exp>/,
    while keeping Classic RVC and Rectified catalogs isolated."""
    from gui.services import catalog as gui_catalog, paths as gui_paths
    from rvc.lib.model_bundle import (
        RECTIFIED_KIND,
        RVC_KIND,
        SOVITS_DIFFUSION_KIND,
        SOVITS_GAN_KIND,
        stored_kind,
        wrong_kind_message,
    )

    logs_root = tmp_path / "logs"
    monkeypatch.setattr(sovits_common, "SOVITS_LOGS_DIR", logs_root)
    monkeypatch.setattr(gui_paths, "LOGS_DIR", logs_root)
    monkeypatch.setattr(gui_paths, "SOVITS_LOGS_DIR", logs_root)

    # 1) Experiment stored in new standard layout: logs/alice/sovits/
    alice_sovits = logs_root / "alice" / "sovits"
    alice_diff = alice_sovits / "diffusion"
    alice_diff.mkdir(parents=True)
    # Minimal GAN & Diffusion checkpoints (with explicit kind)
    torch.save({"kind": SOVITS_GAN_KIND, "model": {"emb_uv.weight": torch.zeros(2, 4)}}, alice_sovits / "G_200.pth")
    torch.save({"model": {"disc.weight": torch.zeros(2, 2)}}, alice_sovits / "D_200.pth")
    torch.save(
        {"kind": SOVITS_DIFFUSION_KIND, "model": {"unit_embed.weight": torch.zeros(4, 4), "f0_embed.weight": torch.zeros(4, 1)}},
        alice_diff / "model_200.pt",
    )
    (alice_sovits / "config.json").write_text(json.dumps({"spk": {"alice": 0}, "model": {"ssl_dim": 768}}), encoding="utf-8")
    (alice_diff / "config.yaml").write_text(yaml.safe_dump({"spk": {"alice": 0}}), encoding="utf-8")
    (alice_sovits / "feature_and_index.pkl").write_bytes(b"idx")
    # Classic RVC config at logs/alice/config.json must NOT be confused with a so-vits config
    (logs_root / "alice" / "config.json").write_text(json.dumps({"model": {"spk_embed_dim": 109}}), encoding="utf-8")
    # TensorBoard event files under logs/alice/sovits/eval and logs/alice/sovits/diffusion/eval
    (alice_sovits / "eval").mkdir()
    (alice_sovits / "eval" / "events.out.tfevents.1").write_bytes(b"ev")
    (alice_diff / "eval").mkdir()
    (alice_diff / "eval" / "events.out.tfevents.2").write_bytes(b"ev")

    # 2) Experiment with models placed directly in logs/bob/ (experiment root),
    # including a legacy upstream GAN checkpoint without a "kind" key, plus RVC and Flow siblings
    bob_root = logs_root / "bob"
    bob_root.mkdir(parents=True)
    bob_gan_small = bob_root / "bob_50e_1000s.pth"
    bob_gan_legacy = bob_root / "G_1000.pth"
    bob_diff_root = bob_root / "bob_diff_50e_1000s.pt"
    bob_rvc = bob_root / "bob_rvc_100e_2000s.pth"
    bob_flow = bob_root / "bob_flow_50e_1500s.pth"
    bob_kmeans = bob_root / "kmeans_1000.pt"
    torch.save({"kind": SOVITS_GAN_KIND, "model": {"emb_uv.weight": torch.zeros(2, 4)}}, bob_gan_small)
    # Upstream/legacy checkpoint: no "kind" field, only SynthesizerTrn's emb_uv.weight
    torch.save({"model": {"emb_uv.weight": torch.zeros(2, 4)}, "iteration": 10}, bob_gan_legacy)
    # Legacy diffusion checkpoint: no "kind" field, only Unit2Mel's unit_embed + f0_embed
    torch.save(
        {"model": {"unit_embed.weight": torch.zeros(4, 4), "f0_embed.weight": torch.zeros(4, 1)}},
        bob_diff_root,
    )
    torch.save({"weight": {"emb_g.weight": torch.zeros(2, 4)}, "config": [1, 2, 3]}, bob_rvc)
    torch.save({"kind": RECTIFIED_KIND, "model": {"backbone.w": torch.zeros(2, 2)}}, bob_flow)
    torch.save({"bob": {"cluster_centers_": np.zeros((2, 4), dtype=np.float32)}}, bob_kmeans)
    (bob_root / "config.json").write_text(json.dumps({"spk": {"bob": 0}, "model": {"speech_encoder": "vec768l12"}}), encoding="utf-8")

    # stored_kind distinguishes every checkpoint type without loading weights
    assert stored_kind(bob_gan_small) == SOVITS_GAN_KIND
    assert stored_kind(bob_gan_legacy) == SOVITS_GAN_KIND
    assert stored_kind(bob_diff_root) == SOVITS_DIFFUSION_KIND
    assert stored_kind(bob_flow) == RECTIFIED_KIND
    assert stored_kind(bob_rvc) is None
    assert stored_kind(bob_kmeans) is None
    assert wrong_kind_message(bob_gan_small, RVC_KIND) is not None

    # so-vits GAN & Diffusion discovery sees BOTH logs/<exp>/sovits and logs/<exp>/
    gans = sovits_common.list_gan_models(logs_root)
    diffs = sovits_common.list_diffusion_models(logs_root)
    retrievals = sovits_common.list_cluster_or_index(logs_root)
    assert any(p.replace("\\", "/").endswith("alice/sovits/G_200.pth") for p in gans)
    assert any(p.replace("\\", "/").endswith("bob/bob_50e_1000s.pth") for p in gans)
    assert any(p.replace("\\", "/").endswith("bob/G_1000.pth") for p in gans)
    assert not any("D_200.pth" in p for p in gans)
    assert not any("bob_rvc_" in p for p in gans)
    assert not any("bob_flow_" in p for p in gans)

    assert any(p.replace("\\", "/").endswith("alice/sovits/diffusion/model_200.pt") for p in diffs)
    assert any(p.replace("\\", "/").endswith("bob/bob_diff_50e_1000s.pt") for p in diffs)
    assert not any("kmeans_" in p for p in diffs)

    assert any(p.replace("\\", "/").endswith("alice/sovits/feature_and_index.pkl") for p in retrievals)
    assert any(p.replace("\\", "/").endswith("bob/kmeans_1000.pt") for p in retrievals)

    # Sibling guessing works for both layouts and ignores Classic RVC config.json
    assert sovits_common.guess_config_for(str(bob_gan_small), "gan").replace("\\", "/").endswith("bob/config.json")
    assert sovits_common.guess_diffusion_for(str(bob_gan_small))[0].replace("\\", "/").endswith("bob/bob_diff_50e_1000s.pt")
    assert sovits_common.guess_retrieval_for(str(bob_gan_small)) == (
        rvc_catalog.relative(bob_kmeans),
        False,
    )
    (alice_sovits / "config.json").unlink()
    assert sovits_common.guess_config_for(str(alice_sovits / "G_200.pth"), "gan") == ""

    # Classic RVC & Rectified catalogs stay cleanly isolated from so-vits checkpoints at root & sovits/
    rvc_models = rvc_catalog.list_models(logs_root)
    assert any("bob_rvc_100e_2000s.pth" in p for p in rvc_models)
    assert not any("bob_50e_1000s.pth" in p for p in rvc_models)
    assert not any("G_1000.pth" in p for p in rvc_models)
    assert not any("G_200.pth" in p for p in rvc_models)
    root_flows = rvc_catalog.list_root_flows(logs_root)
    assert [Path(p).name for p in root_flows] == ["bob_flow_50e_1500s.pth"]

    # Qt GUI catalog mirrors rvc.sovits.common and finds TensorBoard runs under logs/<exp>/sovits/eval
    assert gui_catalog.list_sovits_experiments() == ["alice"]
    assert gui_catalog.list_sovits_gan_models() == gans
    assert gui_catalog.list_sovits_diffusion_models() == diffs
    assert gui_catalog.list_sovits_cluster_or_index() == retrievals
    run_labels = {label for label, _path, _stamp in gui_catalog.list_runs()}
    assert "alice/sovits (GAN)" in run_labels
    assert "alice/sovits (Diffusion)" in run_labels


def test_sovits_rvc_slicing_and_silence_gate(monkeypatch):
    from rvc.sovits.infer import SoVitsConverter, _find_rvc_split_points

    sr = 44100
    hop = 512

    # 1. Quiet split point discovery on audio longer than t_max
    t_center = sr * 4
    t_query = sr * 1
    t_max = sr * 5
    t = np.arange(sr * 7, dtype=np.float32) / sr
    wave = 0.5 * np.sin(2 * np.pi * 220 * t).astype(np.float32)
    # Place a quiet dip at 4.3s (inside [3s, 5s] around t_center=4s)
    wave[int(4.25 * sr) : int(4.45 * sr)] = 0.0
    pts = _find_rvc_split_points(wave, hop, t_center, t_query, t_max)
    assert len(pts) == 1
    assert int(4.2 * sr) <= pts[0] <= int(4.5 * sr)
    assert _find_rvc_split_points(wave[: sr * 2], hop, t_center, t_query, t_max) == []

    # 2. Sliding-window conversion + silence gate muting hiss in silent region
    conv = SoVitsConverter()
    # Stub _infer_chunk to emit constant broadband hiss everywhere (simulating encoder noise in silence)
    monkeypatch.setattr(
        conv,
        "_infer_chunk",
        lambda wav, *_a, **_kw: np.full(len(wav), 0.1, dtype=np.float32),
    )

    # First 1.0s voiced tone, last 1.0s digital silence
    seg = np.zeros(sr * 2, dtype=np.float32)
    tt = np.arange(sr, dtype=np.float32) / sr
    seg[:sr] = 0.5 * np.sin(2 * np.pi * 300 * tt)

    gated = conv._convert_segment(
        seg, sr, hop, x_pad=1, x_query=1, x_center=4, x_max=5,
        loudness_envelope_adjustment=1.0, silence_gate_db=-60.0, infer_kwargs={},
    )
    ungated = conv._convert_segment(
        seg, sr, hop, x_pad=1, x_query=1, x_center=4, x_max=5,
        loudness_envelope_adjustment=1.0, silence_gate_db=-120.0, infer_kwargs={},
    )
    assert len(gated) == len(seg)
    assert len(ungated) == len(seg)
    # Voiced middle stays untouched
    assert float(np.abs(gated[int(0.3 * sr) : int(0.7 * sr)]).mean()) > 0.09
    # Silent tail (after hold+release) is muted by the gate, whereas -120 leaves it unmuted
    assert float(np.abs(gated[int(1.6 * sr) :]).max()) < 1e-3
    assert float(np.abs(ungated[int(1.6 * sr) :]).mean()) > 0.09

    # Multi-window pass preserves exact sample count across split boundaries
    multi = conv._convert_segment(
        wave, sr, hop, x_pad=1, x_query=1, x_center=4, x_max=5,
        loudness_envelope_adjustment=1.0, silence_gate_db=-120.0, infer_kwargs={},
    )
    assert len(multi) == len(wave)
