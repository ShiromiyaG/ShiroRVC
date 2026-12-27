import json
from pathlib import Path

import pytest
import torch

from rvc.rectified import nagi_stft_vae, vocoder
from rvc.rectified.feature_cache import cache_folder
from rvc.rectified.flow import Conditioning, RectifiedFlow
from rvc.rectified.train_flow import adopt_vocoder_latent
from rvc.rectified.train_vocoder import generator_gradient_metrics, measured_conditions
from rvc.rectified.vocoder import GENERATORS, LatentVocoder, generator_architecture

RECIPES = Path(__file__).resolve().parents[1] / "rvc" / "configs" / "rectified" / "nagi_stft_vae"
HOPS = {32000: 320, 40000: 400, 44100: 440, 48000: 480}


def _recipe(rate=48000):
    return json.loads((RECIPES / f"{rate}.json").read_text(encoding="utf-8"))


def _build(rate=48000, **overrides):
    recipe = _recipe(rate)
    model = dict(recipe["model"])
    model.update(overrides)
    return nagi_stft_vae.NagiSTFTVAE(rate, HOPS[rate], **model)


def _data(rate=48000):
    hop = HOPS[rate]
    return {
        "sample_rate": rate,
        "hop_length": hop,
        "n_fft": 4 * hop,
        "win_length": 4 * hop,
        "n_mels": 128,
        "mel_fmin": 0.0,
        "mel_fmax": rate / 2,
        "mel_mean": -5.9,
        "mel_std": 2.6,
    }


def test_registered_as_its_own_architecture():
    assert GENERATORS[nagi_stft_vae.ARCHITECTURE] is nagi_stft_vae.NagiSTFTVAE
    generator = _build()
    assert generator_architecture(generator) == nagi_stft_vae.ARCHITECTURE
    assert generator.contrast is None
    assert measured_conditions(generator, torch.zeros(1, 1, HOPS[48000] * 4), torch.zeros(1, 4)) == ()


@pytest.mark.parametrize("rate", sorted(HOPS))
def test_recipe_encodes_decodes_and_trains(rate):
    torch.manual_seed(0)
    generator = _build(rate).train()
    frames = 8
    y = torch.randn(2, 1, frames * HOPS[rate]) * 0.1
    f0 = torch.full((2, frames), 180.0)
    f0[:, 6:] = 0.0
    mel_placeholder = torch.zeros(2, 128, frames)

    audio, aux = generator(mel_placeholder, f0, audio=y, return_aux=True)
    expected = (2, 1, frames * HOPS[rate])
    assert audio.shape == aux["ddsp"].shape == expected
    assert torch.isfinite(audio).all()
    assert torch.isfinite(aux["ddsp"]).all()
    assert aux["kl"].ndim == 0 and torch.isfinite(aux["kl"]) and aux["kl"] >= 0

    loss = audio.square().mean() + aux["ddsp"].square().mean() + 0.01 * aux["kl"]
    loss.backward()

    metrics = generator_gradient_metrics(generator)
    assert metrics["grad_norm_encoder"] > 0
    assert metrics["grad_norm_decoder"] > 0
    assert metrics["grad_norm_ddsp"] > 0
    assert metrics["grad_norm_refiner"] > 0


@pytest.mark.parametrize("target_rate", sorted(HOPS))
def test_cross_sample_rate_loading_from_48k(tmp_path, target_rate):
    torch.manual_seed(0)
    recipe_48 = _recipe(48000)
    model_cfg = dict(recipe_48["model"])
    gen_48 = nagi_stft_vae.NagiSTFTVAE(48000, HOPS[48000], **model_cfg).eval()
    ckpt_path = tmp_path / "vae_48k.pth"
    torch.save(
        {
            "kind": "rectified_vocoder",
            "architecture": nagi_stft_vae.ARCHITECTURE,
            "recipe": nagi_stft_vae.ARCHITECTURE,
            "config": {
                "data": _data(48000),
                "vocoder": {"model": model_cfg},
            },
            "model": gen_48.state_dict(),
        },
        ckpt_path,
    )

    loaded, meta = vocoder.load_vocoder(str(ckpt_path), _data(target_rate))
    assert isinstance(loaded, LatentVocoder)
    assert loaded.is_vae is True
    assert loaded.latent_dim == model_cfg["latent_dim"]
    assert meta["sample_rate"] == target_rate
    assert meta["hop_length"] == HOPS[target_rate]
    assert meta["is_vae"] is True

    frames = 6
    y = torch.randn(1, 1, frames * HOPS[target_rate]) * 0.1
    f0 = torch.full((1, frames), 220.0)
    with torch.no_grad():
        z = loaded.encode(y)
        assert z.shape == (1, model_cfg["latent_dim"], frames)
        assert torch.isfinite(z).all()
        rec = loaded(z, f0)
        assert rec.shape == y.shape
        assert torch.isfinite(rec).all()


def test_v3_latent_flow_end_to_end_with_vae():
    torch.manual_seed(0)
    latent_dim = 16
    vae = _build(
        44100,
        latent_dim=latent_dim,
        enc_dim=32,
        enc_intermediate_dim=64,
        enc_blocks=1,
        dim=32,
        intermediate_dim=64,
        num_blocks=1,
        channels=8,
        refiner_blocks=1,
    ).eval()
    wrapped = LatentVocoder(vae)

    flow = RectifiedFlow(
        n_mels=128,
        speaker_count=2,
        content_channels=16,
        hidden_channels=16,
        encoder_layers=1,
        speaker_channels=8,
        pitch_fourier=2,
        breathiness=True,
        tension=True,
        backbone_args=dict(
            channels=32,
            layers=4,
            kernel_size=3,
            adaln=True,
            frame_adaln=True,
            attn_layers=(1, 3),
            attn_heads=4,
            ref_layers=(2, 3),
            ref_heads=4,
            ref_slots=4,
        ),
        version="v3",
        t_sampling="logit_normal",
        mel_delta_weight=0.25,
        content_bottleneck=8,
        content_dropout=0.05,
        content_noise_std=0.01,
        prosody_deltas=True,
        relative_pitch=True,
        timbre_prototypes=4,
        phonation_predictor=True,
        f0_refiner=True,
        duration_predictor=True,
        latent_dim=latent_dim,
    ).train()

    assert flow.is_latent is True
    assert flow.channels == latent_dim
    assert flow.contrast_band_edges == []

    batch, frames = 2, 12
    mask = torch.ones(batch, 1, frames)
    z_target = torch.randn(batch, latent_dim, frames) * mask
    inputs = Conditioning(
        content=torch.randn(batch, frames, 16),
        f0=torch.full((batch, frames), 200.0),
        energy=torch.randn(batch, frames) * 0.2,
        speaker=torch.randint(0, 2, (batch,)),
        mask=mask,
        breathiness=torch.rand(batch, frames),
        tension=torch.randn(batch, frames) * 0.1,
    )
    loss, _, _ = flow(z_target, inputs, speaker_dropout=0.1, tension_dropout=0.25, breathiness_dropout=0.25)
    assert torch.isfinite(loss)
    loss.backward()

    flow.eval()
    with torch.no_grad():
        z_gen = flow.sample(inputs.crop(0, frames), steps=2)
        assert z_gen.shape == (batch, latent_dim, frames)
        wav = wrapped(z_gen[:1], inputs.f0[:1])
        assert wav.shape == (1, 1, frames * HOPS[44100])
        assert torch.isfinite(wav).all()


def test_stft_scale_invariance_across_sample_rates(tmp_path):
    torch.manual_seed(0)
    recipe_48 = _recipe(48000)
    model_cfg = dict(recipe_48["model"])
    gen_48 = nagi_stft_vae.NagiSTFTVAE(48000, HOPS[48000], **model_cfg).eval()
    ckpt_path = tmp_path / "vae_48k.pth"
    torch.save(
        {
            "kind": "rectified_vocoder",
            "architecture": nagi_stft_vae.ARCHITECTURE,
            "recipe": nagi_stft_vae.ARCHITECTURE,
            "config": {"data": _data(48000), "vocoder": {"model": model_cfg}},
            "model": gen_48.state_dict(),
        },
        ckpt_path,
    )
    vae_48, _ = vocoder.load_vocoder(str(ckpt_path), _data(48000))
    vae_32, _ = vocoder.load_vocoder(str(ckpt_path), _data(32000))
    assert vae_48.vocoder.stft_scale == pytest.approx(1.0)
    assert vae_32.vocoder.stft_scale == pytest.approx(960.0 / 640.0)

    frames = 10
    t48 = torch.arange(frames * HOPS[48000], dtype=torch.float32) / 48000.0
    t32 = torch.arange(frames * HOPS[32000], dtype=torch.float32) / 32000.0
    y48 = 0.5 * torch.sin(2.0 * torch.pi * 440.0 * t48).unsqueeze(0)
    y32 = 0.5 * torch.sin(2.0 * torch.pi * 440.0 * t32).unsqueeze(0)
    with torch.no_grad():
        mag48 = (vae_48.vocoder.stft(y48) * vae_48.vocoder.stft_scale).abs()[:, :, 4:-4].max()
        mag32 = (vae_32.vocoder.stft(y32) * vae_32.vocoder.stft_scale).abs()[:, :, 4:-4].max()
        assert torch.allclose(mag48, mag32, rtol=0.05)
        z48 = vae_48.encode(y48)[:, :, 2:-2]
        z32 = vae_32.encode(y32)[:, :, 2:-2]
    cos = torch.nn.functional.cosine_similarity(z48.flatten(1), z32.flatten(1), dim=1).item()
    assert cos > 0.9


def test_kl_free_bits_floor():
    mean = torch.zeros(2, 16, 8)
    logvar = torch.zeros(2, 16, 8)
    assert nagi_stft_vae.NagiSTFTVAE.kl_loss(mean, logvar, free_bits=0.0).item() == pytest.approx(0.0)
    assert nagi_stft_vae.NagiSTFTVAE.kl_loss(mean, logvar, free_bits=0.05).item() == pytest.approx(0.05)


def test_adopt_vocoder_latent_fingerprint_and_mel_pretrain_guard(tmp_path):
    vae_path = tmp_path / "vae.pth"
    torch.save(
        {
            "kind": "rectified_vocoder",
            "architecture": nagi_stft_vae.ARCHITECTURE,
            "config": {"data": _data(48000), "vocoder": {"model": {"latent_dim": 64}}},
            "model": {},
        },
        vae_path,
    )
    settings = {
        "feature_cache": False,
        "key_shift_scale": 0.75,
        "time_stretch_scale": 0.75,
        "key_shift_prob": 0.43,
        "time_stretch_prob": 0.43,
        "model": {},
    }
    assert adopt_vocoder_latent({"vocoder": str(vae_path), "feature_cache": False}, settings) is True
    assert settings["model"]["latent_dim"] == 64
    assert settings["model"]["latent_vocoder"].startswith("vae.pth:")
    assert settings["feature_cache"] is False
    assert settings["key_shift_scale"] == 0.0
    assert settings["time_stretch_scale"] == 0.0
    assert settings["key_shift_prob"] == 0.0
    assert settings["time_stretch_prob"] == 0.0

    # When feature_cache is enabled in both config and spec, keep it enabled.
    settings_cached = {"feature_cache": True, "key_shift_scale": 0.75, "time_stretch_scale": 0.75, "model": {}}
    assert adopt_vocoder_latent({"vocoder": str(vae_path), "feature_cache": True}, settings_cached) is True
    assert settings_cached["feature_cache"] is True

    # Unchecking feature_cache in spec disables it even when the config enables it.
    settings_unchecked = {"feature_cache": True, "key_shift_scale": 0.75, "time_stretch_scale": 0.75, "model": {}}
    assert adopt_vocoder_latent({"vocoder": str(vae_path), "feature_cache": False}, settings_unchecked) is True
    assert settings_unchecked["feature_cache"] is False

    # build_flow must accept configs after adopt_vocoder_latent (ignoring latent_vocoder metadata).
    from rvc.rectified.flow import build_flow
    from rvc.rectified.train_flow import apply_spec, configure_model

    shipped = json.loads(
        (Path(__file__).resolve().parents[1] / "rvc" / "configs" / "rectified" / "48000.json").read_text(encoding="utf-8")
    )
    run_spec = {
        "vocoder": str(vae_path),
        "feature_cache": False,
        "flow_version": "v3",
        "mean_flow": True,
    }
    apply_spec(run_spec, shipped["flow"], 48000, speakers=1)
    assert adopt_vocoder_latent(run_spec, shipped["flow"]) is True
    assert shipped["flow"]["feature_cache"] is False
    configure_model(run_spec, shipped["flow"], state=None, main_rank=False, sample_rate=48000)
    built = build_flow(shipped, speaker_count=1)
    assert built.is_latent is True
    assert built.latent_dim == 64
    assert built.backbone.span_mlp is not None

    # Cache folder must change when the latent_vocoder fingerprint changes.
    cfg_a = {"data": _data(48000), "flow": {"seed": 1234, "model": {"latent_dim": 64, "latent_vocoder": "a:1:1"}}}
    cfg_b = {"data": _data(48000), "flow": {"seed": 1234, "model": {"latent_dim": 64, "latent_vocoder": "a:1:2"}}}
    assert cache_folder("m", cfg_a, [], 1234) != cache_folder("m", cfg_b, [], 1234)

    # Incompatible Mel pretrain + VAE vocoder must raise ValueError.
    mel_pretrain = tmp_path / "mel_flow.pth"
    torch.save({"kind": "rectified_flow", "config": {"flow": {"model": {"version": "v3"}}}, "model": {}}, mel_pretrain)
    with pytest.raises(ValueError, match="Incompatible pretrain"):
        adopt_vocoder_latent({"vocoder": str(vae_path), "pretrained_flow": str(mel_pretrain)}, {"model": {}})


def test_encoder_phase_shift_invariance_and_nyquist_masking():
    torch.manual_seed(0)
    vae_48 = _build(48000).eval()
    t = torch.arange(9600, dtype=torch.float32) / 48000.0
    sig = sum((1.0 / k) * torch.sin(2.0 * torch.pi * 200.0 * k * t) for k in range(1, 50))
    sig = (sig / sig.abs().max() * 0.5).unsqueeze(0)
    sig_shifted = torch.roll(sig, shifts=72, dims=-1)  # 1.5 ms shift (< 1/6 of a mel frame)
    with torch.no_grad():
        z1, _, logvar1 = vae_48.encode(sig)
        z2, _, _ = vae_48.encode(sig_shifted)
    cos = torch.nn.functional.cosine_similarity(z1[:, :, 4:-4].flatten(1), z2[:, :, 4:-4].flatten(1), dim=1).item()
    assert cos > 0.98
    assert logvar1.min().item() >= nagi_stft_vae.LOGVAR_RANGE[0] - 1e-6

    # Cross-SR encoding at 32 kHz masks above-Nyquist bands to the log-mag floor rather than 0.0.
    vae_32 = _build(32000).eval()
    assert not vae_32.band_active.all()
    assert vae_48.band_active.all()
    assert vae_48.refiner.hidden_channels == 32


@pytest.mark.parametrize("rate", sorted(HOPS))
def test_recipes_have_light_discriminators_and_no_compile(rate):
    recipe = _recipe(rate)
    assert recipe["adv_balance"] == pytest.approx(0.5)
    assert recipe["c_kl"] == pytest.approx(0.05)
    assert recipe["kl_free_bits"] == pytest.approx(0.2)
    assert recipe["compile_generator"] is False
    assert recipe["compile_discriminator"] is False
    assert recipe["model"]["latent_dim"] == 48
    assert recipe["model"]["refiner_hidden_channels"] == 32
    disc = recipe["discriminator"]
    assert disc["mpd_max_channels"] == 128
    assert disc["phase_fft_sizes"] == [256, 1024]
    assert disc["phase_min_hz"] == 1500
    assert disc["envelope_downsample"] == 8
    assert disc["envelope_modulation_hz"] > 0.0


def test_online_latent_flow_without_feature_cache(tmp_path):
    from functools import partial

    import numpy as np
    import soundfile as sf
    from torch.utils.data import DataLoader

    from rvc.rectified.common import RectifiedDataset, collate_flow
    from rvc.rectified.flow_validation import evaluate
    from rvc.rectified.train_flow import mel_statistics
    from rvc.train.ema import WeightEMA

    torch.manual_seed(0)
    rate, hop = 44100, HOPS[44100]
    latent_dim = 16
    content_channels = 16
    segment = 12
    data = {**_data(rate), "content_interpolation": "nearest"}
    config = {
        "data": data,
        "flow": {
            "key_shift_range": 5.0,
            "key_shift_prob": 0.5,
            "time_stretch_range": [0.5, 2.0],
            "time_stretch_prob": 0.5,
            "model": {
                "content_channels": content_channels,
                "tension": True,
                "latent_dim": latent_dim,
            },
        },
    }

    entries = []
    for idx, n_frames in enumerate((10, 16)):
        wav_path = tmp_path / f"clip_{idx}.wav"
        feat_path = tmp_path / f"clip_{idx}_feat.npy"
        f0_path = tmp_path / f"clip_{idx}_f0.npy"
        t = np.arange(n_frames * hop, dtype=np.float32) / rate
        wav = 0.25 * np.sin(2.0 * np.pi * (180.0 + 40.0 * idx) * t)
        sf.write(wav_path, wav, rate)
        np.save(feat_path, np.random.RandomState(idx).randn(max(1, n_frames // 2 + 1), content_channels).astype(np.float32))
        np.save(f0_path, np.full(n_frames + 1, 180.0 + 40.0 * idx, dtype=np.float32))
        entries.append([str(wav_path), str(feat_path), str(f0_path), str(f0_path), str(idx % 2)])

    dataset = RectifiedDataset(entries, config, "flow", segment, augment=True, raw_audio=True)
    loader = DataLoader(dataset, batch_size=2, collate_fn=partial(collate_flow, frames=segment))
    raw_batch, inputs = next(iter(loader))
    assert raw_batch.shape == (2, segment * hop)
    assert inputs.mask.shape == (2, 1, segment)
    assert inputs.mask[0, 0, :10].eq(1.0).all()
    assert inputs.mask[0, 0, 10:].eq(0.0).all()
    assert raw_batch[0, 10 * hop :].eq(0.0).all()

    vae = _build(
        rate,
        latent_dim=latent_dim,
        enc_dim=32,
        enc_intermediate_dim=64,
        enc_blocks=1,
        dim=32,
        intermediate_dim=64,
        num_blocks=1,
        channels=8,
        refiner_blocks=1,
    ).eval()
    wrapped = LatentVocoder(vae).eval()
    wrapped.requires_grad_(False)

    class _DummyRanks:
        device = torch.device("cpu")

        @staticmethod
        def mean(value):
            return value

    mean, std = mel_statistics(_DummyRanks(), loader, data, is_latent=True, latent_encoder=wrapped)
    assert mean.shape == (latent_dim,)
    assert std.shape == (latent_dim,)
    assert torch.isfinite(mean).all() and torch.isfinite(std).all()

    flow = RectifiedFlow(
        n_mels=128,
        speaker_count=2,
        content_channels=content_channels,
        hidden_channels=16,
        encoder_layers=1,
        speaker_channels=8,
        pitch_fourier=2,
        breathiness=True,
        tension=True,
        backbone_args=dict(
            channels=32,
            layers=4,
            kernel_size=3,
            adaln=True,
            frame_adaln=True,
            attn_layers=(1, 3),
            attn_heads=4,
            ref_layers=(2, 3),
            ref_heads=4,
            ref_slots=4,
        ),
        version="v3",
        t_sampling="logit_normal",
        mel_delta_weight=0.25,
        content_bottleneck=8,
        content_dropout=0.05,
        content_noise_std=0.01,
        prosody_deltas=True,
        relative_pitch=True,
        timbre_prototypes=4,
        phonation_predictor=True,
        f0_refiner=True,
        duration_predictor=True,
        latent_dim=latent_dim,
    ).train()
    flow.set_mel_stats(mean, std)
    ema = WeightEMA(flow, 0.99)

    with torch.no_grad():
        z = wrapped.encode(raw_batch)[:, :, : inputs.mask.shape[-1]]
    loss, _, _ = flow(z * inputs.mask, inputs)
    assert torch.isfinite(loss)
    loss.backward()

    logged = {}

    class _DummyWriter:
        def add_scalar(self, tag, value, step):
            logged[tag] = (value, step)

    evaluate(flow, ema, loader, data, torch.device("cpu"), None, _DummyWriter(), step=10, vocoder=wrapped)
    assert "holdout/flow" in logged and np.isfinite(logged["holdout/flow"][0])
