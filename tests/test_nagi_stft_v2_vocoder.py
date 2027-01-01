"""Unit, Triton parity, multi-SR, and cross-repo export tests for Nagi-STFT v2."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
import torch

from rvc.rectified import nagi_stft_triton, nagi_stft_v2, vocoder
from rvc.rectified.train_vocoder import (
    LockedSpectralLoss,
    SyncEnvelopeLoss,
    generator_gradient_metrics,
)
from rvc.rectified.vocoder import GENERATORS, generator_architecture

ROOT = Path(__file__).resolve().parents[1]
RECIPES = ROOT / "rvc" / "configs" / "rectified" / "nagi_stft_v2"
STANDALONE = ROOT.parent / "Nagi-STFT"
HOPS = {32000: 320, 40000: 400, 44100: 440, 48000: 480}


def _recipe(rate=48000):
    return json.loads((RECIPES / f"{rate}.json").read_text(encoding="utf-8"))


def _build(rate=48000, **overrides):
    recipe = _recipe(rate)
    model = dict(recipe["model"])
    model.update(overrides)
    return nagi_stft_v2.NagiSTFTv2(rate, 128, HOPS[rate], mel_fmax=rate / 2, **model)


def _data(rate=48000):
    hop = HOPS[rate]
    n_fft = 1536 if rate == 32000 else 2048
    return {
        "sample_rate": rate,
        "hop_length": hop,
        "n_fft": n_fft,
        "win_length": n_fft,
        "n_mels": 128,
        "mel_fmin": 0.0,
        "mel_fmax": rate / 2,
        "mel_mean": -5.9,
        "mel_std": 2.6,
    }


def test_registered_as_its_own_architecture():
    assert GENERATORS[nagi_stft_v2.ARCHITECTURE] is nagi_stft_v2.NagiSTFTv2
    assert generator_architecture(_build()) == nagi_stft_v2.ARCHITECTURE


@pytest.mark.parametrize("rate", sorted(HOPS))
def test_recipe_renders_and_trains_with_phase_lock_losses(rate):
    torch.manual_seed(0)
    recipe = _recipe(rate)
    generator = _build(rate).train()
    frames = 12
    mel = torch.randn(2, 128, frames) * 0.5
    f0 = torch.full((2, frames), 220.0)
    f0[:, 9:] = 0
    target = torch.randn(2, 1, frames * HOPS[rate]) * 0.1

    audio, aux = generator(mel, f0, return_aux=True, target=target)
    expected = (2, 1, frames * HOPS[rate])
    assert audio.shape == aux["ddsp"].shape == aux["harmonic"].shape == expected
    assert generator.lock_turns is not None and generator.lock_turns.shape == (2, frames * HOPS[rate])
    assert torch.isfinite(audio).all()
    assert torch.isfinite(aux["ddsp"]).all()
    assert torch.isfinite(aux["harmonic"]).all()

    locked = LockedSpectralLoss(
        rate,
        HOPS[rate],
        recipe["loss_fft_sizes"],
        recipe["loss_hop_sizes"],
        recipe["loss_win_lengths"],
        recipe["locked_max_hz"],
    )
    sync = SyncEnvelopeLoss(rate, HOPS[rate], recipe["sync_loss_bands_hz"])
    loss = (
        audio.square().mean()
        + aux["ddsp"].square().mean()
        + locked(aux["harmonic"], target, f0)
        + sync(audio, target, generator.lock_turns, f0)
    )
    assert torch.isfinite(loss)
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
    f0 = torch.full((1, frames), 200.0)
    with torch.no_grad():
        torch.manual_seed(7)
        audio, aux = generator(mel, f0, return_aux=True)
    ddsp = aux["ddsp"]
    rel = (audio - ddsp).norm() / ddsp.norm().clamp(min=1e-6)
    assert rel < 0.25


def test_silence_gate_suppresses_silent_frames():
    torch.manual_seed(0)
    data = _data(48000)
    recipe = _recipe(48000)
    model = dict(recipe["model"])
    generator = nagi_stft_v2.NagiSTFTv2(
        48000,
        128,
        HOPS[48000],
        mel_fmax=24000.0,
        mel_mean=data["mel_mean"],
        mel_std=data["mel_std"],
        **model,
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


def test_causal_and_ablation_options():
    frames = 6
    mel = torch.randn(2, 128, frames) * 0.5
    f0 = torch.full((2, frames), 260.0)
    y = torch.randn(2, 1, frames * 480) * 0.1

    g_full = _build(48000).eval()
    contrast = g_full.measure_contrast(y, f0)
    out_with = g_full(mel, f0, contrast)
    out_none = g_full(mel, f0)
    assert out_with.shape == out_none.shape == (2, 1, frames * 480)
    assert torch.isfinite(out_with).all() and torch.isfinite(out_none).all()

    for overrides in (
        {"causal": True, "refiner_blocks": 2, "channels": 16, "hidden_channels": 32},
        {"sub_f0_mask": False},
        {"irregular_source": False},
        {"mel_f0": True},
        {"pool": 1, "refiner_blocks": 2, "channels": 16},
        {"contrast_band_edges": None},
    ):
        g = _build(48000, **overrides).eval()
        out = g(mel, f0)
        assert out.shape == (2, 1, frames * 480)
        assert torch.isfinite(out).all()


def test_checkpoint_2d_matches_eager():
    frames = 6
    mel = torch.randn(1, 128, frames) * 0.5
    f0 = torch.full((1, frames), 200.0)

    torch.manual_seed(1)
    g_eager = _build(48000, checkpoint_2d=False, refiner_blocks=2, channels=16, hidden_channels=32).train()
    torch.manual_seed(1)
    g_ckpt = _build(48000, checkpoint_2d=True, refiner_blocks=2, channels=16, hidden_channels=32).train()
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


@pytest.mark.parametrize("target_rate", [32000, 40000, 44100, 48000])
def test_multi_sr_export_roundtrip(tmp_path, target_rate):
    recipe = _recipe(48000)
    data_48 = _data(48000)
    hparams = dict(
        sample_rate=48000,
        num_mels=128,
        hop_length=480,
        mel_fmin=data_48["mel_fmin"],
        mel_fmax=data_48["mel_fmax"],
        mel_mean=data_48["mel_mean"],
        mel_std=data_48["mel_std"],
        **recipe["model"],
    )
    generator = nagi_stft_v2.NagiSTFTv2(**hparams).eval()
    export_path = tmp_path / "nagi_stft_v2_48k.pth"
    torch.save(
        {
            "kind": "rectified_vocoder",
            "architecture": nagi_stft_v2.ARCHITECTURE,
            "recipe": nagi_stft_v2.ARCHITECTURE,
            "config": {"data": data_48, "vocoder": {"model": hparams}},
            "model": generator.state_dict(),
        },
        export_path,
    )

    target_data = _data(target_rate)
    loaded, adapted = vocoder.load_vocoder(str(export_path), target_data)
    assert isinstance(loaded, vocoder.FlowFeatures)
    assert int(adapted["sample_rate"]) == target_rate
    frames = 6
    mel = torch.randn(1, 128, frames) * 0.5
    f0 = torch.full((1, frames), 220.0)
    with torch.no_grad():
        audio = loaded(mel, f0)
    assert audio.shape == (1, 1, frames * HOPS[target_rate])
    assert torch.isfinite(audio).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA for Triton")
def test_triton_refiner_v2_output_matches_pytorch_fwd_and_bwd():
    torch.manual_seed(0)
    b, f_dim, t_dim = 2, 513, 32
    pr = torch.randn(b, f_dim, t_dim, device="cuda", dtype=torch.float32, requires_grad=True)
    pi = torch.randn(b, f_dim, t_dim, device="cuda", dtype=torch.float32, requires_grad=True)
    out = torch.randn(b, 4, f_dim, t_dim, device="cuda", dtype=torch.float32, requires_grad=True)
    mask = torch.rand(b, f_dim, t_dim, device="cuda", dtype=torch.float32)

    pr2 = pr.detach().clone().requires_grad_(True)
    pi2 = pi.detach().clone().requires_grad_(True)
    out2 = out.detach().clone().requires_grad_(True)

    # Triton
    y_triton = nagi_stft_triton.refiner_v2_output(torch.complex(pr, pi), out, mask, 4.0, 1.0)
    grad_out = torch.complex(torch.randn_like(pr), torch.randn_like(pi))
    (y_triton.real * grad_out.real + y_triton.imag * grad_out.imag).sum().backward()

    # PyTorch reference
    prior2 = torch.complex(pr2, pi2)
    log_scale = 4.0 * torch.tanh(out2[:, 0])
    theta = math.pi * torch.tanh(out2[:, 1])
    rot = torch.complex(torch.cos(theta), torch.sin(theta))
    res_scale = (prior2.abs() + 1e-4) * 1.0 * mask
    res = torch.complex(res_scale * torch.tanh(out2[:, 2]), res_scale * torch.tanh(out2[:, 3]))
    y_ref = prior2 * torch.exp(log_scale) * rot + res
    (y_ref.real * grad_out.real + y_ref.imag * grad_out.imag).sum().backward()

    assert torch.allclose(y_triton.real, y_ref.real, atol=1e-4, rtol=1e-4)
    assert torch.allclose(y_triton.imag, y_ref.imag, atol=1e-4, rtol=1e-4)
    assert torch.allclose(pr.grad, pr2.grad, atol=1e-3, rtol=1e-3)
    assert torch.allclose(pi.grad, pi2.grad, atol=1e-3, rtol=1e-3)
    assert torch.allclose(out.grad, out2.grad, atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not STANDALONE.is_dir(), reason="standalone Nagi-STFT repo not present")
def test_cross_repo_nagi_stft_v2_export_compatibility(tmp_path):
    """Exports from standalone Nagi-STFT v2 load in ShiroRVC and vice versa."""
    sys.path.insert(0, str(STANDALONE))
    try:
        from nagi import inference as st_infer
        from nagi import model as st_model
        from nagi import train as st_train

        cfg = json.loads((STANDALONE / "configs" / "v2" / "48000.json").read_text(encoding="utf-8"))
        assert cfg["architecture"] == "nagi_stft_v2"
        hparams = st_train.generator_hparams(cfg)
        gen = st_model.build_generator("nagi_stft_v2", **hparams).eval()
        ema = st_train.WeightEMA(gen, 0.999)
        export_path = st_train.export(str(tmp_path), "cross_v2", cfg, ema, epoch=1, step=10)

        # 1. Load in standalone Nagi-STFT (both 48k and multi-SR 32k)
        v48 = st_infer.load_export(export_path)
        v32 = st_infer.load_export(export_path, sample_rate=32000)
        mel = torch.randn(1, 128, 6) * 0.5
        f0 = torch.full((1, 6), 220.0)
        with torch.no_grad():
            assert v48(mel, f0).shape == (1, 1, 6 * 480)
            assert v32(mel, f0).shape == (1, 1, 6 * 320)

        # 2. Load the exact same export in ShiroRVC (both 48k and multi-SR 44.1k)
        s48, _ = vocoder.load_vocoder(export_path, _data(48000))
        s44, _ = vocoder.load_vocoder(export_path, _data(44100))
        with torch.no_grad():
            out48 = s48(mel, f0)
            out44 = s44(mel, f0)
            assert out48.shape == (1, 1, 6 * 480)
            assert out44.shape == (1, 1, 6 * 440)
            assert torch.isfinite(out48).all() and torch.isfinite(out44).all()
    finally:
        if str(STANDALONE) in sys.path:
            sys.path.remove(str(STANDALONE))


def test_nagi_stft_v2_configs_have_speed_and_quality_upgrades():
    for sr in (32000, 40000, 44100, 48000):
        cfg = _recipe(sr)
        assert len(cfg["loss_mel_scales"]) == 4
        assert cfg["f0_jitter_cents"] == 6.0
        disc = cfg["discriminator"]
        assert disc["periods"] == [2, 3, 5, 7]
        assert disc["mpd_max_channels"] == 192
        assert "envelope_bands_hz" not in disc


def test_shared_stft_locked_loss_and_decimated_sync_parity():
    from rvc.rectified.train_vocoder import LockedSpectralLoss, SpectralLoss, SyncEnvelopeLoss

    torch.manual_seed(0)
    sr, hop = 48000, 480
    cfg = {
        "data": _data(sr),
        "vocoder": _recipe(sr),
    }
    spec_loss = SpectralLoss(cfg, torch.device("cpu"))
    locked = LockedSpectralLoss(
        sr, hop,
        cfg["vocoder"]["loss_fft_sizes"],
        cfg["vocoder"]["loss_hop_sizes"],
        cfg["vocoder"]["loss_win_lengths"],
        6000.0,
    )
    t = torch.arange(9600, dtype=torch.float32) / sr
    y = (0.3 * torch.sin(2 * math.pi * 220.0 * t) + 0.05 * torch.randn_like(t)).view(1, 1, -1)
    y_hat = (y + 0.02 * torch.randn_like(y)).requires_grad_(True)
    pulses = (y + 0.03 * torch.randn_like(y)).requires_grad_(True)
    f0 = torch.full((1, 9600 // hop), 220.0)

    s_val = spec_loss(y, y_hat)
    assert torch.isfinite(s_val)
    assert spec_loss._last_y_specs is not None

    l_shared = locked(pulses, y, f0, target_specs=spec_loss._last_y_specs)
    l_direct = locked(pulses, y, f0, target_specs=None)
    assert torch.allclose(l_shared, l_direct, atol=1e-5, rtol=1e-5)

    turns = torch.remainder(torch.cumsum(torch.full((1, 9600), 220.0 / sr, dtype=torch.float64), dim=-1), 1.0)
    sync_fast = SyncEnvelopeLoss(sr, hop, [3000, 6000, 12000, 24000], decim=8)
    sync_ref = SyncEnvelopeLoss(sr, hop, [3000, 6000, 12000, 24000], decim=1)
    v_fast = sync_fast(y_hat, y, turns, f0)
    v_ref = sync_ref(y_hat, y, turns, f0)
    assert torch.isfinite(v_fast) and torch.isfinite(v_ref)
    assert abs(v_fast.item() - v_ref.item()) < 0.02 * max(1.0, abs(v_ref.item()))


def test_unified_generator_gradient_matches_branchwise():
    from rvc.rectified import chouwagan
    from rvc.rectified.train_vocoder import Adversary, Discriminators

    torch.manual_seed(7)
    d_cfg = {
        "periods": [2, 3],
        "mpd_max_channels": 32,
        "mrd_fft_sizes": [256],
        "mrd_hop_sizes": [64],
        "mrd_win_lengths": [256],
        "mrd_compression": 0.3,
        "mrd_floor": 0.001,
        "mrd_first_channels": 8,
        "use_san": True,
        "d_highpass_hz": 50.0,
    }
    net_d = Discriminators(chouwagan.build_families(d_cfg, 48000)).eval()
    base_settings = {"san_loss": "bigvsan", "fm_relative": True, "adv_balance": 2.0, "discriminator": d_cfg}
    adv_unified = Adversary(net_d, net_d, {**base_settings, "branchwise_discriminator": False}, sample_rate=48000)
    adv_branch = Adversary(net_d, net_d, {**base_settings, "branchwise_discriminator": True}, sample_rate=48000)

    y = torch.randn(2, 1, 2400) * 0.2
    leaf1 = (y + 0.05 * torch.randn_like(y)).detach().requires_grad_(True)
    leaf2 = leaf1.detach().clone().requires_grad_(True)

    # Seed real fmaps cache identically via discriminator_losses.
    adv_unified.discriminator_losses(y, leaf1)
    adv_branch.discriminator_losses(y, leaf2)

    la1, lf1, g1 = adv_unified.generator_gradient(y, leaf1, adv_scale=1.0, grad_scale=1.0)
    la2, lf2, g2 = adv_branch.generator_gradient(y, leaf2, adv_scale=1.0, grad_scale=1.0)
    assert torch.allclose(la1, la2, atol=1e-5, rtol=1e-5)
    assert torch.allclose(lf1, lf2, atol=1e-5, rtol=1e-5)
    assert torch.allclose(g1, g2, atol=1e-5, rtol=1e-5)


def test_mel_degradation_curriculum_resume_and_tilt():
    from rvc.rectified.mel import degrade_mel
    from rvc.rectified.train_vocoder import (
        build_mel_degradation_schedule,
        scheduled_mel_degradation,
    )

    cfg = _recipe(48000)
    assert cfg["mel_degradation"] == 0.4
    assert cfg["mel_degradation_start"] == 0.7
    assert cfg["mel_degradation_ramp"] == 0.1

    # 1. Scratch run with default CLI/UI mel_degradation=0.0 picks up automatic curriculum.
    sched = build_mel_degradation_schedule({"mel_degradation": 0.0}, cfg, total_steps=10000)
    assert sched == {"target": 0.4, "start_step": 7000, "ramp_steps": 1000}
    assert scheduled_mel_degradation(0, sched) == 0.0
    assert scheduled_mel_degradation(6999, sched) == 0.0
    assert scheduled_mel_degradation(7000, sched) == 0.0
    assert abs(scheduled_mel_degradation(7500, sched) - 0.2) < 1e-6
    assert abs(scheduled_mel_degradation(8000, sched) - 0.4) < 1e-6
    assert abs(scheduled_mel_degradation(10000, sched) - 0.4) < 1e-6

    # 2. Resume keeps exact persisted schedule even if total_epochs changes and CLI passes 0.0.
    resumed = build_mel_degradation_schedule(
        {"mel_degradation": 0.0}, cfg, total_steps=20000, saved_schedule=sched
    )
    assert resumed == sched

    # 3. Resume with explicit new target updates target while preserving start/ramp anchor.
    resumed_override = build_mel_degradation_schedule(
        {"mel_degradation": 0.55}, cfg, total_steps=20000, saved_schedule=sched
    )
    assert resumed_override == {"target": 0.55, "start_step": 7000, "ramp_steps": 1000}

    # 4. Pretrained fine-tune with explicit mel_degradation starts immediately (5% ramp).
    ft = build_mel_degradation_schedule(
        {"mel_degradation": 0.45, "pretrained_g": "foo.pth"}, cfg, total_steps=2000
    )
    assert ft == {"target": 0.45, "start_step": 0, "ramp_steps": 100}

    # 5. Upgraded degrade_mel (with smooth 2-mode tilt) keeps ~50% items clean and stays finite.
    torch.manual_seed(0)
    mel = torch.randn(32, 128, 50)
    deg = degrade_mel(mel, 0.4)
    assert deg.shape == mel.shape and torch.isfinite(deg).all()
    clean_count = int((deg == mel).all(dim=(1, 2)).sum().item())
    assert 6 <= clean_count <= 26


