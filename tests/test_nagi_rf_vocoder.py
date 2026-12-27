import json
from pathlib import Path

import pytest
import torch

from rvc.rectified import chouwagan, nagi_rf, vocoder
from rvc.rectified.train_vocoder import Adversary, Discriminators, SpectralLoss, generator_gradient_metrics
from rvc.rectified.vocoder import GENERATORS, generator_architecture

RECIPES = Path(__file__).resolve().parents[1] / "rvc" / "configs" / "rectified" / "nagi_rf"
HOPS = {32000: 320, 40000: 400, 44100: 512, 48000: 480}


def _recipe(rate=48000):
    return json.loads((RECIPES / f"{rate}.json").read_text(encoding="utf-8"))


def _build(rate=48000, **overrides):
    recipe = _recipe(rate)
    model = dict(recipe["model"])
    model.update(overrides)
    return nagi_rf.NagiRF(rate, 128, HOPS[rate], mel_fmax=rate / 2, **model)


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
    assert GENERATORS[nagi_rf.ARCHITECTURE] is nagi_rf.NagiRF
    g = _build()
    assert generator_architecture(g) == nagi_rf.ARCHITECTURE
    assert not hasattr(g, "ddsp")


def test_compressed_stft_roundtrip():
    generator = _build(48000).eval()
    t = torch.arange(4800, dtype=torch.float32) / 48000
    y = (0.2 * torch.sin(2 * torch.pi * 220.0 * t) + 0.05 * torch.sin(2 * torch.pi * 1320.0 * t)).view(1, 1, -1)
    reconstructed = generator._decode_spec(generator._encode_spec(y))
    # Ignore very edges where Hann window envelope tapers.
    err = (reconstructed[..., 500:-500] - y[..., 500:-500]).abs().max()
    assert err < 1e-3


def test_mean_flow_alpha_schedule():
    assert nagi_rf.mean_flow_alpha(0.0, 0.5, 0.05) == pytest.approx(1.0)
    assert nagi_rf.mean_flow_alpha(0.5, 0.5, 0.05) == pytest.approx(0.05)
    assert nagi_rf.mean_flow_alpha(0.9, 0.5, 0.05) == pytest.approx(0.05)
    mid = nagi_rf.mean_flow_alpha(0.25, 0.5, 0.05)
    assert 0.05 < mid < 1.0
    assert nagi_rf.mean_flow_alpha(0.1, 0.5, 0.05) > mid > nagi_rf.mean_flow_alpha(0.4, 0.5, 0.05)


@pytest.mark.parametrize("rate", sorted(HOPS))
def test_recipe_inference_and_two_stage_training(rate):
    torch.manual_seed(0)
    generator = _build(rate).train()
    frames = 8
    mel = torch.randn(2, 128, frames) * 0.5
    f0 = torch.full((2, frames), 180.0)
    f0[:, 6:] = 0
    y = torch.randn(2, 1, frames * HOPS[rate]) * 0.1
    expected = (2, 1, frames * HOPS[rate])

    # Inference across 1, 2, 4 steps.
    generator.eval()
    with torch.no_grad():
        for steps in (1, 2, 4):
            out = generator(mel, f0, steps=steps)
            assert out.shape == expected
            assert torch.isfinite(out).all()

    # Stage 1: pure Rectified Flow + AlphaFlow MeanFlow (alpha < 1 activates span_mlp).
    generator.train()
    x1_hat, aux1 = generator(mel, f0, rf_target=y, rf_aux_only=True, rf_mean_ratio=0.5, rf_alpha=0.25)
    assert x1_hat.shape == expected
    assert torch.isfinite(aux1["loss_rf"])
    assert torch.isfinite(aux1["rf_diag"]["loss_flow"])
    assert torch.isfinite(aux1["rf_diag"]["loss_mean_flow"])
    (aux1["loss_rf"] + aux1["t_weight"].mean() * x1_hat.square().mean()).backward()
    metrics1 = generator_gradient_metrics(generator)
    assert metrics1["grad_norm_decoder"] > 0
    assert metrics1["grad_norm_velocity"] > 0

    # Stage 2: RF + AlphaFlow + differentiable 2-step GAN sample.
    generator.zero_grad(set_to_none=True)
    y_hat, aux2 = generator(mel, f0, rf_target=y, rf_aux_only=False, rf_mean_ratio=0.5, rf_alpha=0.25, rf_gan_steps=2)
    assert y_hat.shape == expected
    assert torch.isfinite(y_hat).all()
    assert torch.isfinite(aux2["loss_rf"])
    (aux2["loss_rf"] + y_hat.square().mean()).backward()
    metrics2 = generator_gradient_metrics(generator)
    assert metrics2["grad_norm_decoder"] > 0
    assert metrics2["grad_norm_velocity"] > 0
    assert generator.velocity_net.span_mlp[-1].weight.grad is not None


def test_checkpoint_2d_matches_eager():
    frames = 6
    mel = torch.randn(2, 128, frames) * 0.5
    f0 = torch.full((2, frames), 180.0)
    y = torch.randn(2, 1, frames * 480) * 0.1

    torch.manual_seed(1)
    g_eager = _build(48000, checkpoint_2d=False, velocity_blocks=2, channels=8).train()
    torch.manual_seed(1)
    g_ckpt = _build(48000, checkpoint_2d=True, velocity_blocks=2, channels=8).train()
    g_ckpt.load_state_dict(g_eager.state_dict())

    noise = torch.randn(2, 2, g_eager.bins, frames * g_eager.stft_hop_ratio)
    torch.manual_seed(42)
    x_eager, aux_eager = g_eager(mel, f0, noise=noise, rf_target=y, rf_aux_only=True, rf_alpha=0.5)
    (aux_eager["loss_rf"] + x_eager.square().mean()).backward()

    torch.manual_seed(42)
    x_ckpt, aux_ckpt = g_ckpt(mel, f0, noise=noise, rf_target=y, rf_aux_only=True, rf_alpha=0.5)
    (aux_ckpt["loss_rf"] + x_ckpt.square().mean()).backward()

    assert torch.allclose(x_eager, x_ckpt, atol=1e-5)
    assert torch.allclose(aux_eager["loss_rf"], aux_ckpt["loss_rf"], atol=1e-5)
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
    generator = nagi_rf.NagiRF(**hparams).eval()
    path = tmp_path / "nagi_rf_export.pth"
    torch.save(
        {
            "kind": "rectified_vocoder",
            "architecture": nagi_rf.ARCHITECTURE,
            "recipe": nagi_rf.ARCHITECTURE,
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
    net_g = nagi_rf.NagiRF(**hparams).to(device).train()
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
    autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16)

    # Stage 1: pure RF + AlphaFlow MeanFlow
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    with autocast():
        x1_hat, aux1 = net_g(mel, f0, rf_target=y, rf_aux_only=True, rf_mean_ratio=0.5, rf_alpha=0.25)
    loss_s1 = aux1["loss_rf"] * 10.0 + spectral_loss(y, x1_hat) * aux1["t_weight"].mean()
    optim_g.zero_grad(set_to_none=True)
    loss_s1.backward()
    optim_g.step()
    peak_s1 = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

    # Stage 2: RF + AlphaFlow + 2-step differentiable GAN + branchwise D
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    with autocast():
        y_hat, aux2 = net_g(mel, f0, rf_target=y, rf_aux_only=False, rf_mean_ratio=0.5, rf_alpha=0.25, rf_gan_steps=2)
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
    loss_g = (y_hat.float() * (grad + grad_d)).sum() + aux2["loss_rf"] * 10.0
    optim_g.zero_grad(set_to_none=True)
    loss_g.backward()
    optim_g.step()
    net_d.requires_grad_(True)
    peak_s2 = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

    print(f"\nNagi-RF 48kHz B={batch} seg={seg} BF16 peak VRAM — Stage 1: {peak_s1:.2f} GB, Stage 2: {peak_s2:.2f} GB")
    assert peak_s1 < 8.0
    assert peak_s2 < 8.0
