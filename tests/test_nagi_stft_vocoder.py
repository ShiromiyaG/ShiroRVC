import json
from pathlib import Path

import pytest
import torch

from rvc.rectified import chouwagan, nagi_stft, vocoder
from rvc.rectified.train_vocoder import Adversary, Discriminators, SpectralLoss, generator_gradient_metrics
from rvc.rectified.vocoder import GENERATORS, generator_architecture

RECIPES = Path(__file__).resolve().parents[1] / "rvc" / "configs" / "rectified" / "nagi_stft"
HOPS = {32000: 320, 40000: 400, 44100: 440, 48000: 480}


def _recipe(rate=48000):
    return json.loads((RECIPES / f"{rate}.json").read_text(encoding="utf-8"))


def _build(rate=48000, **overrides):
    recipe = _recipe(rate)
    model = dict(recipe["model"])
    model.update(overrides)
    return nagi_stft.NagiSTFT(rate, 128, HOPS[rate], mel_fmax=rate / 2, **model)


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
    assert GENERATORS[nagi_stft.ARCHITECTURE] is nagi_stft.NagiSTFT
    assert generator_architecture(_build()) == nagi_stft.ARCHITECTURE


@pytest.mark.parametrize("rate", sorted(HOPS))
def test_recipe_renders_and_trains(rate):
    torch.manual_seed(0)
    generator = _build(rate).train()
    frames = 8
    mel = torch.randn(2, 128, frames) * 0.5
    f0 = torch.full((2, frames), 180.0)
    f0[:, 6:] = 0
    audio, aux = generator(mel, f0, return_aux=True)
    expected = (2, 1, frames * HOPS[rate])
    assert audio.shape == aux["ddsp"].shape == expected
    assert torch.isfinite(audio).all()
    assert torch.isfinite(aux["ddsp"]).all()

    loss = audio.square().mean() + aux["ddsp"].square().mean()
    loss.backward()

    metrics = generator_gradient_metrics(generator)
    assert metrics["grad_norm_decoder"] > 0
    assert metrics["grad_norm_ddsp"] > 0
    assert metrics["grad_norm_refiner"] > 0


def test_near_identity_initialization():
    torch.manual_seed(0)
    generator = _build(48000).eval()
    frames = 8
    mel = torch.randn(1, 128, frames) * 0.5
    f0 = torch.full((1, frames), 180.0)
    with torch.no_grad():
        torch.manual_seed(7)
        audio, aux = generator(mel, f0, return_aux=True)
    ddsp = aux["ddsp"]
    rel = (audio - ddsp).norm() / ddsp.norm().clamp(min=1e-6)
    assert rel < 0.2


def test_silence_gate_suppresses_silent_frames():
    torch.manual_seed(0)
    data = _data(44100)
    recipe = _recipe(44100)
    model = dict(recipe["model"])
    generator = nagi_stft.NagiSTFT(
        44100, 128, HOPS[44100],
        mel_fmax=22050.0, mel_mean=data["mel_mean"], mel_std=data["mel_std"], **model
    ).eval()
    frames = 8
    mel_silent = torch.full((1, 128, frames), (-11.5 - data["mel_mean"]) / data["mel_std"])
    mel_loud = torch.full((1, 128, frames), (-4.0 - data["mel_mean"]) / data["mel_std"])
    f0 = torch.full((1, frames), 200.0)
    with torch.no_grad():
        out_silent = generator(mel_silent, f0)
        out_loud = generator(mel_loud, f0)
    assert out_silent.abs().max() < out_loud.abs().max() * 0.05
    assert out_silent.abs().max() < 1e-3


def test_contrast_and_ablation_options():
    frames = 6
    mel = torch.randn(2, 128, frames) * 0.5
    f0 = torch.full((2, frames), 200.0)
    y = torch.randn(2, 1, frames * 480) * 0.1

    g_full = _build(48000).eval()
    contrast = g_full.measure_contrast(y, f0)
    out_with = g_full(mel, f0, contrast)
    out_none = g_full(mel, f0)
    assert out_with.shape == out_none.shape == (2, 1, frames * 480)
    assert torch.isfinite(out_with).all() and torch.isfinite(out_none).all()

    for overrides in (
        {"irregular_source": False},
        {"mel_f0": False},
        {"pool": 1, "refiner_blocks": 2, "channels": 8},
        {"contrast_band_edges": None},
    ):
        g = _build(48000, **overrides).eval()
        out = g(mel, f0)
        assert out.shape == (2, 1, frames * 480)
        assert torch.isfinite(out).all()


def test_checkpoint_2d_matches_eager():
    frames = 6
    mel = torch.randn(1, 128, frames) * 0.5
    f0 = torch.full((1, frames), 180.0)

    torch.manual_seed(1)
    g_eager = _build(48000, checkpoint_2d=False, refiner_blocks=2, channels=8).train()
    torch.manual_seed(1)
    g_ckpt = _build(48000, checkpoint_2d=True, refiner_blocks=2, channels=8).train()
    g_ckpt.load_state_dict(g_eager.state_dict())

    torch.manual_seed(42)
    y_eager = g_eager(mel, f0)
    y_eager.square().mean().backward()

    torch.manual_seed(42)
    y_ckpt = g_ckpt(mel, f0)
    y_ckpt.square().mean().backward()

    assert torch.allclose(y_eager, y_ckpt, atol=1e-5)
    for (n1, p1), (n2, p2) in zip(g_eager.named_parameters(), g_ckpt.named_parameters()):
        assert n1 == n2
        if p1.grad is not None:
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5)


def test_export_load_roundtrip(tmp_path):
    recipe = _recipe(48000)
    data = _data(48000)
    hparams = dict(
        sample_rate=48000,
        num_mels=128,
        hop_length=480,
        mel_fmin=data["mel_fmin"],
        mel_fmax=data["mel_fmax"],
        mel_mean=data["mel_mean"],
        mel_std=data["mel_std"],
        **recipe["model"],
    )
    generator = nagi_stft.NagiSTFT(**hparams).eval()
    path = tmp_path / "nagi_stft_export.pth"
    torch.save(
        {
            "kind": "rectified_vocoder",
            "architecture": nagi_stft.ARCHITECTURE,
            "recipe": nagi_stft.ARCHITECTURE,
            "config": {"data": data, "vocoder": {"model": hparams}},
            "model": generator.state_dict(),
        },
        path,
    )
    loaded, vocoder_data = vocoder.load_vocoder(str(path), data)
    assert isinstance(loaded, vocoder.FlowFeatures)
    assert loaded.diffuser is None
    assert vocoder_data["sample_rate"] == 48000
    mel = torch.randn(1, 128, 6) * 0.5
    f0 = torch.full((1, 6), 180.0)
    with torch.no_grad():
        out = loaded(mel, f0)
    assert out.shape == (1, 1, 6 * 480)
    assert torch.isfinite(out).all()


def test_spectral_loss_multiscale():
    recipe = _recipe(48000)
    data = _data(48000)
    loss_ms = SpectralLoss({"data": data, "vocoder": recipe}, torch.device("cpu"))
    assert len(loss_ms.mel_scales) == 3
    assert "ms-mel (3)" in loss_ms.label

    single_cfg = dict(recipe)
    single_cfg.pop("loss_mel_scales", None)
    loss_single = SpectralLoss({"data": data, "vocoder": single_cfg}, torch.device("cpu"))
    assert len(loss_single.mel_scales) == 0
    assert loss_single.label.startswith("mel x")

    y = torch.randn(2, 1, 4800) * 0.1
    y_hat = y + 0.01 * torch.randn_like(y)
    val_ms = loss_ms(y, y_hat)
    val_single = loss_single(y, y_hat)
    assert torch.isfinite(val_ms) and val_ms > 0
    assert torch.isfinite(val_single) and val_single > 0
    assert loss_ms.mel_l1(y, y_hat).shape == ()


def test_multi_sr_48k_pretrain_loads_across_rates():
    torch.manual_seed(0)
    src = _build(48000).eval()
    sd = src.state_dict()
    frames = 6
    mel = torch.randn(1, 128, frames) * 0.5
    f0 = torch.full((1, frames), 220.0)
    for rate in (32000, 40000, 44100, 48000):
        recipe = _recipe(rate)
        model = dict(recipe["model"])
        dst = nagi_stft.NagiSTFT(rate, 128, HOPS[rate], mel_fmax=24000.0, **model).eval()
        dst.load_state_dict(sd)
        with torch.no_grad():
            out = dst(mel, f0)
        assert out.shape == (1, 1, frames * HOPS[rate])
        assert torch.isfinite(out).all()


def test_multi_sr_export_load_renormalizes_mel_stats(tmp_path):
    recipe = _recipe(48000)
    voc_data = _data(48000)
    hparams = dict(
        sample_rate=48000,
        num_mels=128,
        hop_length=480,
        mel_fmin=voc_data["mel_fmin"],
        mel_fmax=voc_data["mel_fmax"],
        mel_mean=voc_data["mel_mean"],
        mel_std=voc_data["mel_std"],
        **recipe["model"],
    )
    generator = nagi_stft.NagiSTFT(**hparams).eval()
    path = tmp_path / "nagi_stft_48k.pth"
    torch.save(
        {
            "kind": "rectified_vocoder",
            "architecture": nagi_stft.ARCHITECTURE,
            "recipe": nagi_stft.ARCHITECTURE,
            "config": {"data": voc_data, "vocoder": {"model": hparams}},
            "model": generator.state_dict(),
        },
        path,
    )
    flow_data = {
        "sample_rate": 44100,
        "hop_length": 440,
        "n_fft": 1920,
        "win_length": 1920,
        "n_mels": 128,
        "mel_fmin": 0.0,
        "mel_fmax": 24000.0,
        "mel_mean": -5.7,
        "mel_std": 2.5,
    }
    loaded, adapted_data = vocoder.load_vocoder(str(path), flow_data)
    assert vocoder.mel_mismatch(flow_data, adapted_data) is None
    raw = torch.randn(1, 128, 6) * 2.0 - 5.5
    mel_flow = (raw - flow_data["mel_mean"]) / flow_data["mel_std"]
    mel_voc = (raw - voc_data["mel_mean"]) / voc_data["mel_std"]
    assert torch.allclose(loaded._adapt_mel(mel_flow), mel_voc, atol=1e-6)
    f0 = torch.full((1, 6), 180.0)
    with torch.no_grad():
        out = loaded(mel_flow, f0)
    assert out.shape == (1, 1, 6 * 440)
    assert torch.isfinite(out).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_bf16_vram_budget():
    device = torch.device("cuda")
    recipe = _recipe(48000)
    data = _data(48000)
    hparams = dict(
        sample_rate=48000,
        num_mels=128,
        hop_length=480,
        mel_fmin=data["mel_fmin"],
        mel_fmax=data["mel_fmax"],
        mel_mean=data["mel_mean"],
        mel_std=data["mel_std"],
        **recipe["model"],
    )
    net_g = nagi_stft.NagiSTFT(**hparams).to(device).train()
    net_d = Discriminators(chouwagan.build_families(recipe["discriminator"], 48000)).to(device).train()
    optim_g = torch.optim.AdamW(net_g.parameters(), lr=2e-4)
    optim_d = torch.optim.AdamW(net_d.parameters(), lr=2e-4)
    adversary = Adversary(net_d, net_d, recipe, 48000)
    spectral_loss = SpectralLoss({"data": data, "vocoder": recipe}, device)

    batch = 4
    seg = recipe["segment_size"]
    frames = seg // 480
    mel = torch.randn(batch, 128, frames, device=device) * 0.5
    f0 = torch.full((batch, frames), 180.0, device=device)
    y = torch.randn(batch, 1, seg, device=device) * 0.1

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    with autocast():
        y_hat, aux = net_g(mel, f0, return_aux=True)

    optim_d.zero_grad(set_to_none=True)
    adversary.discriminator_step(y, y_hat, scaler=None, autocast=autocast)
    optim_d.step()

    net_d.requires_grad_(False)
    leaf = y_hat.detach().float().requires_grad_(True)
    with autocast():
        loss_rec = spectral_loss(y, leaf)
    (grad,) = torch.autograd.grad(loss_rec, leaf)
    with autocast():
        _, _, grad_d = adversary.generator_gradient(y, leaf, 1.0, 1.0)
    loss_g = (y_hat.float() * (grad + grad_d)).sum() + spectral_loss.mel_l1(y, aux["ddsp"]) * 15.0
    optim_g.zero_grad(set_to_none=True)
    loss_g.backward()
    optim_g.step()
    net_d.requires_grad_(True)

    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    print(f"\nNagi-STFT 48kHz B={batch} seg={seg} BF16 peak VRAM: {peak_gb:.2f} GB")
    assert peak_gb < 8.0
