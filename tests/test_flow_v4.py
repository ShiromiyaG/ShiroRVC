"""Tests for Rectified Flow v4 (Hourglass-DiT, KV-cached RefEncoderV4, Shared AdaLN-Zero,
FP16/BF16/FP32 safety, REPA, stratified logit-normal t, EMA MeanFlow teacher, and compile)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch

from rvc.rectified.flow.backbone_v4 import HourglassDiTBackbone
from rvc.rectified.flow.conditioning import Conditioning
from rvc.rectified.flow.model import build_flow
from rvc.rectified.muon import MuonAdamW
from rvc.rectified.train_flow import (
    _apply_v4_defaults,
    adopt_pretrain,
    conditioning_norms,
    configure_model,
    optimizer_step,
)

ROOT = Path(__file__).resolve().parents[1]


def _v4_config(sample_rate: int = 48000, channels: int = 256, layers: int = 4, mean_flow: bool = False) -> dict:
    cfg = json.loads((ROOT / "rvc" / "configs" / "rectified" / f"{sample_rate}.json").read_text(encoding="utf-8"))
    _apply_v4_defaults(cfg["flow"], sample_rate)
    cfg["flow"]["model"]["hidden_channels"] = 128
    cfg["flow"]["model"]["encoder_layers"] = 2
    cfg["flow"]["model"]["speaker_channels"] = 64
    cfg["flow"]["model"]["content_bottleneck"] = 64
    cfg["flow"]["model"]["mean_flow"] = mean_flow
    bb = cfg["flow"]["model"]["backbone_args"]
    bb["channels"] = channels
    bb["layers"] = layers
    bb["attn_layers"] = [1, layers - 1]
    bb["ref_layers"] = [1, layers - 1]
    bb["ref_dim"] = 64
    bb["time_scale"] = 1.0 if mean_flow else 1000.0
    return cfg


def _dummy_batch(batch: int, frames: int, n_channels: int, speakers: int, device: torch.device):
    mel = torch.randn(batch, n_channels, frames, device=device)
    content = torch.randn(batch, frames, 768, device=device)
    f0 = torch.full((batch, frames), 220.0, device=device)
    f0[:, -5:] = 0.0
    energy = torch.randn(batch, frames, device=device) * 0.5
    speaker = torch.arange(batch, device=device) % max(1, speakers)
    mask = torch.ones(batch, 1, frames, device=device)
    mask[-1, :, -3:] = 0.0
    breathiness = torch.rand(batch, frames, device=device)
    tension = torch.randn(batch, frames, device=device) * 0.2
    key_shift = torch.zeros(batch, device=device)
    speed = torch.ones(batch, device=device)
    inputs = Conditioning(
        content=content, f0=f0, energy=energy, speaker=speaker, mask=mask,
        breathiness=breathiness, key_shift=key_shift, speed=speed, tension=tension,
    )
    return mel, inputs


@pytest.mark.parametrize("frames", [63, 64])
def test_v4_builds_and_trains_fp32_odd_and_even_lengths(frames):
    torch.manual_seed(0)
    cfg = _v4_config(48000, mean_flow=True)
    cfg["flow"]["model"]["repa_weight"] = 0.05  # exercise optional REPA head too
    model = build_flow(cfg, speaker_count=4).train()
    assert isinstance(model.backbone, HourglassDiTBackbone)
    assert model.version == "v4"
    assert model.t_sampling == "stratified_logit_normal"
    assert model.contrast_delta_weight > 0.0
    assert model.encoder.content_instance_norm is True
    assert model.encoder.speaker_norm is False

    mel, inputs = _dummy_batch(4, frames, model.channels, speakers=4, device=torch.device("cpu"))
    ema_teacher = copy.deepcopy(model.backbone).eval()
    for p in ema_teacher.parameters():
        p.requires_grad_(False)

    flow_loss, aux_loss, mean_losses = model(
        mel * inputs.mask, inputs,
        speaker_dropout=0.1, mean_ratio=0.25, mean_guidance=2.0, alpha=0.5,
        teacher_backbone=ema_teacher,
    )
    assert torch.isfinite(flow_loss)
    assert mean_losses is not None and torch.isfinite(mean_losses.objective)
    total = 0.75 * flow_loss + 0.25 * mean_losses.objective
    total.backward()

    assert model.backbone.repa_proj.weight.grad is not None
    assert model.backbone.entry_block.modulation.proj.weight.grad is not None
    assert model.backbone.layers[0].modulation.proj.weight.grad is not None
    assert model.backbone.exit_block.modulation.proj.weight.grad is not None
    assert model.backbone.ref_encoder.in_proj.weight.grad is not None
    norms = conditioning_norms(model)
    assert "diag/adaln_norm_max" in norms


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("precision", ["fp16", "bf16", "fp32"])
def test_v4_fp16_bf16_fp32_training_and_gradscaler_stability(precision):
    """Explicitly guards non-BF16 GPUs (FP16 + GradScaler) as well as BF16 and FP32."""
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        pytest.skip("GPU does not support BF16")
    torch.manual_seed(42)
    device = torch.device("cuda")
    cfg = _v4_config(48000, channels=256, layers=4, mean_flow=True)
    model = build_flow(cfg, speaker_count=4).to(device).train()
    ema_teacher = copy.deepcopy(model.backbone).eval()
    for p in ema_teacher.parameters():
        p.requires_grad_(False)

    optim = MuonAdamW(model, lr=3e-4, betas=(0.9, 0.98))
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": None}[precision]
    scaler = torch.amp.GradScaler("cuda") if precision == "fp16" else None

    for step in range(3):
        mel, inputs = _dummy_batch(4, 65 if step == 1 else 64, model.channels, speakers=4, device=device)
        with torch.autocast("cuda", dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
            flow_loss, _, mean_losses = model(
                mel * inputs.mask, inputs,
                speaker_dropout=0.1, mean_ratio=0.25, mean_guidance=2.0, alpha=0.5,
                teacher_backbone=ema_teacher,
            )
            loss = 0.75 * flow_loss + 0.25 * mean_losses.objective
        assert torch.isfinite(loss), f"{precision} step {step} produced non-finite loss"
        grad_norm, skipped = optimizer_step(loss, model, optim, scaler, grad_clip=1.0)
        assert not skipped, f"{precision} step {step} skipped due to non-finite gradient"
        assert torch.isfinite(grad_norm)
        for name, p in model.named_parameters():
            assert torch.isfinite(p).all(), f"{precision}: parameter {name} became non-finite"


def test_v4_kv_cached_sample_matches_uncached_and_handles_null_ref():
    torch.manual_seed(0)
    cfg = _v4_config(48000, mean_flow=True)
    model = build_flow(cfg, speaker_count=4).eval()
    mel, inputs = _dummy_batch(2, 48, model.channels, speakers=4, device=torch.device("cpu"))

    ref_mel = mel[:, : model.n_mels, :32]
    ref_mask = torch.ones(2, 1, 32)
    ref_mask[1, :, :] = 0.0  # item 1 has no reference -> must stay finite
    inputs_ref = inputs._replace(ref_mel=ref_mel, ref_mask=ref_mask)

    with torch.no_grad():
        cond = model.encoder(inputs_ref)
        voice = model.encoder.frame_voice(inputs_ref.speaker, cond)
        x = torch.randn_like(mel)
        t = torch.tensor([0.3, 0.7])
        ref_cache = model.backbone.encode_reference(2, x.device, cond.dtype, ref_mel, ref_mask)
        y_cached = model.backbone(x, t, cond, inputs_ref.mask, voice, ref_cache=ref_cache)
        y_uncached = model.backbone(x, t, cond, inputs_ref.mask, voice, ref_mel=ref_mel, ref_mask=ref_mask)
        assert torch.allclose(y_cached, y_uncached, atol=1e-5)
        assert torch.isfinite(y_cached).all()

        # ODE sampling (midpoint CFG + MeanFlow 2-step)
        noise = torch.randn_like(mel)
        out_ode = model.sample(inputs_ref, steps=4, cfg_scale=2.0, noise=noise, midpoint=True)
        out_mf = model.sample(inputs_ref, steps=2, cfg_scale=2.0, noise=noise, midpoint=False)
        out_noref = model.sample(inputs, steps=2, cfg_scale=1.5, noise=noise, midpoint=True)
        for out in (out_ode, out_mf, out_noref):
            assert out.shape == mel.shape
            assert torch.isfinite(out).all()


def test_v4_pretrain_adopt_and_resume_roundtrip(tmp_path):
    cfg = _v4_config(48000, mean_flow=False)
    model = build_flow(cfg, speaker_count=8).eval()
    pretrain_path = tmp_path / "flow_v4_pretrain.pth"
    torch.save(
        {
            "kind": "rectified_flow",
            "config": cfg,
            "speaker_count": 8,
            "embedder_model": "contentvec_tta2x",
            "model": model.state_dict(),
        },
        pretrain_path,
    )

    # 1. Adopt pretrain into a 32 kHz single-speaker fine-tune
    ft_cfg = json.loads((ROOT / "rvc" / "configs" / "rectified" / "32000.json").read_text(encoding="utf-8"))
    spec = {"pretrained_flow": str(pretrain_path), "flow_version": "v4", "mean_flow": False}
    warmstart = adopt_pretrain(spec, ft_cfg["flow"], sample_rate=32000)
    assert warmstart is False
    assert ft_cfg["flow"]["model"]["version"] == "v4"
    assert ft_cfg["flow"]["model"]["backbone"] == "hourglass_dit"
    assert ft_cfg["flow"]["model"]["ref_sample_rate"] == 48000

    # 2. Resume detection in configure_model
    res_cfg = json.loads((ROOT / "rvc" / "configs" / "rectified" / "48000.json").read_text(encoding="utf-8"))
    configure_model({"flow_version": "v2", "mean_flow": False}, res_cfg["flow"], {"model": model.state_dict()}, True, 48000)
    assert res_cfg["flow"]["model"]["version"] == "v4"
    assert res_cfg["flow"]["model"]["backbone"] == "hourglass_dit"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_v4_backbone_zero_graph_breaks_under_dynamo():
    device = torch.device("cuda")
    cfg = _v4_config(48000, channels=256, layers=4, mean_flow=False)
    model = build_flow(cfg, speaker_count=4).to(device).eval()
    mel, inputs = _dummy_batch(2, 64, model.channels, speakers=4, device=device)
    ref_mel = mel[:, : model.n_mels, :32]
    ref_mask = torch.ones(2, 1, 32, device=device)
    cond = model.encoder(inputs)
    voice = model.encoder.frame_voice(inputs.speaker, cond)
    t = torch.tensor([0.4, 0.7], device=device)
    exp = torch._dynamo.explain(model.backbone)(
        mel, t, cond, inputs.mask, voice, ref_mel=ref_mel, ref_mask=ref_mask, return_repa=True
    )
    assert exp.graph_count == 1, f"Expected 1 graph, got {exp.graph_count}: {exp.break_reasons}"
    assert exp.graph_break_count == 0, f"Graph breaks: {exp.break_reasons}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_v4_triton_ops_match_eager_forward_and_backward(dtype):
    from rvc.rectified.flow import triton_ops

    torch.manual_seed(7)
    device = torch.device("cuda")
    B, T, C = 2, 33, 256
    atol = 1e-4 if dtype == torch.float32 else 5e-3
    rtol = 1e-4 if dtype == torch.float32 else 5e-3

    # 1. swiglu
    x1 = torch.randn(B, T, 2 * C, device=device, dtype=dtype, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    a, b = x1.chunk(2, dim=-1)
    y_ref = torch.nn.functional.silu(a.float()) * b.float()
    y_ref = y_ref.to(dtype)
    y_tri = triton_ops.swiglu(x2)
    assert torch.allclose(y_tri, y_ref, atol=atol, rtol=rtol)
    g = torch.randn_like(y_ref)
    y_ref.backward(g)
    y_tri.backward(g)
    assert torch.allclose(x2.grad, x1.grad, atol=atol * 2, rtol=rtol * 2)

    # 2. rms_adaln_bounded
    x = torch.randn(B, T, C, device=device, dtype=dtype)
    mod = torch.randn(B, T, 3 * C, device=device, dtype=dtype)
    off = torch.randn(3 * C, device=device, dtype=dtype)
    x_r, m_r, o_r = x.clone().requires_grad_(True), mod.clone().requires_grad_(True), off.clone().requires_grad_(True)
    x_t, m_t, o_t = x.clone().requires_grad_(True), mod.clone().requires_grad_(True), off.clone().requires_grad_(True)

    sh_r, sc_r, _ = (m_r + o_r.view(1, 1, -1)).chunk(3, dim=-1)
    xn = torch.nn.functional.rms_norm(x_r.float(), (C,), None, 1e-6)
    yr = (xn + xn * (2.0 * torch.tanh(0.5 * sc_r.float())) + 4.0 * torch.tanh(0.25 * sh_r.float())).to(dtype)
    yt = triton_ops.rms_adaln_bounded(x_t, m_t[..., :C], m_t[..., C : 2 * C], o_t[:C], o_t[C : 2 * C], 1e-6)
    assert torch.allclose(yt, yr, atol=atol, rtol=rtol)
    g2 = torch.randn_like(yr)
    yr.backward(g2)
    yt.backward(g2)
    assert torch.allclose(x_t.grad, x_r.grad, atol=atol * 4, rtol=rtol * 4)
    assert torch.allclose(m_t.grad[..., : 2 * C], m_r.grad[..., : 2 * C], atol=atol * 4, rtol=rtol * 4)
    assert torch.allclose(o_t.grad[: 2 * C], o_r.grad[: 2 * C], atol=atol * 8, rtol=rtol * 8)

    # 3. gate_residual_mask_bounded
    y = torch.randn(B, T, C, device=device, dtype=dtype)
    mask = (torch.rand(B, T, 1, device=device) > 0.2).to(dtype)
    x_r, y_r, g_r, og_r = (
        x.clone().requires_grad_(True),
        y.clone().requires_grad_(True),
        mod[..., 2 * C :].clone().requires_grad_(True),
        off[2 * C :].clone().requires_grad_(True),
    )
    x_t, y_t, g_t, og_t = (
        x.clone().requires_grad_(True),
        y.clone().requires_grad_(True),
        mod[..., 2 * C :].clone().requires_grad_(True),
        off[2 * C :].clone().requires_grad_(True),
    )
    gb = torch.tanh(g_r.float() + og_r.float().view(1, 1, -1))
    or_ = ((x_r.float() + y_r.float() * (1.0 + gb)) * mask.float()).to(dtype)
    ot = triton_ops.gate_residual_mask_bounded(x_t, y_t, g_t, og_t, mask)
    assert torch.allclose(ot, or_, atol=atol, rtol=rtol)
    g3 = torch.randn_like(or_)
    or_.backward(g3)
    ot.backward(g3)
    assert torch.allclose(x_t.grad, x_r.grad, atol=atol * 4, rtol=rtol * 4)
    assert torch.allclose(y_t.grad, y_r.grad, atol=atol * 4, rtol=rtol * 4)
    assert torch.allclose(g_t.grad, g_r.grad, atol=atol * 4, rtol=rtol * 4)
    assert torch.allclose(og_t.grad, og_r.grad, atol=atol * 8, rtol=rtol * 8)


def test_v4_run_style_cadence_skips_style_heads_cleanly():
    from rvc.rectified.muon import MuonAdamW

    torch.manual_seed(123)
    cfg = _v4_config(48000, mean_flow=False)
    assert cfg["flow"]["style_loss_interval"] == 4
    model = build_flow(cfg, speaker_count=4).train()
    opt = MuonAdamW(model, lr=1e-4)
    mel, inputs = _dummy_batch(2, 48, model.channels, speakers=4, device=torch.device("cpu"))

    # Step with run_style=False: main backbone gets grads, style heads stay untouched.
    opt.zero_grad(set_to_none=True)
    flow_loss, _, _ = model(mel * inputs.mask, inputs, run_style=False)
    assert torch.isfinite(flow_loss)
    flow_loss.backward()
    assert model.backbone.layers[0].modulation.proj.weight.grad is not None
    assert all(p.grad is None for p in model.phonation_predictor.parameters())
    assert all(p.grad is None for p in model.f0_refiner.parameters())
    assert all(p.grad is None for p in model.duration_predictor.parameters())
    opt.step()

    # Step with run_style=True: style heads receive finite grads and step cleanly.
    opt.zero_grad(set_to_none=True)
    flow_loss2, _, _ = model(mel * inputs.mask, inputs, run_style=True)
    assert torch.isfinite(flow_loss2)
    flow_loss2.backward()
    assert any(p.grad is not None for p in model.phonation_predictor.parameters())
    assert any(p.grad is not None for p in model.f0_refiner.parameters())
    assert any(p.grad is not None for p in model.duration_predictor.parameters())
    opt.step()


def test_v4_adopt_pretrain_sets_finetune_voice_lr_ref_dropout_and_mel_stats(tmp_path):
    from rvc.rectified.train_flow import adopt_pretrain, apply_spec, build_optimizer

    pre_cfg = _v4_config(48000, mean_flow=True)
    pre_cfg["data"]["mel_mean"] = -5.9
    pre_cfg["data"]["mel_std"] = 2.6
    pre_path = tmp_path / "pretrain_v4_48k.pth"
    torch.save({"kind": "rectified_flow", "config": pre_cfg, "speaker_count": 16, "model": {}}, pre_path)

    # Simulate an existing 44.1 kHz single-speaker fine-tune config (with legacy
    # finetune_ema_decay=0.999) loading the 48 kHz v4 pretrain.
    ft_data = {"sample_rate": 44100, "mel_mean": -5.7, "mel_std": 2.5}
    ft_settings = {
        "model": {"backbone_args": {}},
        "finetune_freeze_voice": True,
        "finetune_ema_decay": 0.999,
    }
    spec = {"pretrained_flow": str(pre_path), "flow_version": "v4"}

    apply_spec(spec, ft_settings, sample_rate=44100, speakers=1)
    adopt_pretrain(spec, ft_settings, sample_rate=44100, data=ft_data)

    assert ft_settings["model"]["version"] == "v4"
    assert ft_settings["model"]["speaker_norm"] is False
    assert ft_settings["finetune_voice_lr_scale"] == 0.1
    assert ft_settings["finetune_speaker_emb_lr_scale"] == 10.0
    assert ft_settings["finetune_ref_dropout"] == 0.85
    assert ft_settings["finetune_ema_decay"] == 0.995
    assert ft_data["mel_mean"] == -5.9
    assert ft_data["mel_std"] == 2.6

    # Verify MuonAdamW places the 3 speaker embeddings at 10x (AdamW, zero weight decay),
    # voice/per-block AdaLN 2D weights at 0.1x (AdamW with decoupled weight decay) and
    # biases at zero weight decay, and main backbone matrices at 1.0x (Muon).
    model = build_flow(_v4_config(48000, mean_flow=True), speaker_count=1)
    param_lr_scales = {}
    for module in filter(None, [model.backbone.time_mlp, *model.speaker_layers()]):
        for p in module.parameters():
            param_lr_scales[id(p)] = 0.1
    for emb in filter(None, (model.encoder.speaker, model.encoder.timbre_bank, model.encoder.speaker_f0)):
        for p in emb.parameters():
            param_lr_scales[id(p)] = 10.0
    opt = build_optimizer(
        model,
        {"optimizer": "muon", "weight_decay": 0.1, "betas": (0.9, 0.99)},
        base_lr=1e-4,
        param_lr_scales=param_lr_scales,
    )
    group_by_param = {id(p): g for g in opt.param_groups for p in g["params"]}
    for emb in (model.encoder.speaker, model.encoder.timbre_bank, model.encoder.speaker_f0):
        g = group_by_param[id(emb.weight)]
        assert g["muon"] is False
        assert g["lr_scale"] == 10.0
        assert g["weight_decay"] == 0.0
    for mod_p in (
        model.backbone.entry_block.modulation.proj.weight,
        model.backbone.entry_block.modulation.bias,
        model.backbone.layers[0].modulation.proj.weight,
        model.backbone.layers[0].modulation.bias,
        model.backbone.exit_block.modulation.proj.weight,
        model.backbone.attn_blocks["1"].modulation.proj.weight,
        model.backbone.ref_blocks["1"].modulation.proj.weight,
        model.encoder.speaker_proj.weight,
        model.backbone.voice.weight,
    ):
        g = group_by_param[id(mod_p)]
        assert g["muon"] is False
        assert g["weight_decay"] == (0.1 if mod_p.dim() >= 2 else 0.0)
        assert g["lr_scale"] == 0.1
    assert group_by_param[id(model.backbone.layers[0].w12.weight)]["lr_scale"] == 1.0
    assert group_by_param[id(model.backbone.layers[0].w12.weight)]["muon"] is True
    assert group_by_param[id(model.backbone.layers[0].w3.weight)]["lr_scale"] == 1.0
    assert group_by_param[id(model.backbone.layers[0].w3.weight)]["muon"] is True


def test_v4_content_instance_norm_masked_parity():
    """Zero-padded frames in bucketed training batches must not perturb
    content_instance_norm statistics of valid frames."""
    torch.manual_seed(0)
    cfg = _v4_config(48000, channels=128, layers=2, mean_flow=False)
    model = build_flow(cfg, speaker_count=2).eval()
    _, inp_short = _dummy_batch(1, 32, model.channels, speakers=2, device=torch.device("cpu"))
    inp_short = inp_short._replace(mask=torch.ones(1, 1, 32))

    # Pad to 64 frames with zeros in content and 0 in mask
    pad_c = torch.cat((inp_short.content, torch.zeros(1, 32, inp_short.content.shape[-1])), dim=1)
    pad_m = torch.cat((inp_short.mask, torch.zeros(1, 1, 32)), dim=-1)
    with torch.no_grad():
        c_short = model.encoder.content_features(inp_short.content, mask=inp_short.mask)
        c_padded = model.encoder.content_features(pad_c, mask=pad_m)
    assert torch.allclose(c_short, c_padded[..., :32], atol=1e-5)
    assert (c_padded[..., 32:] == 0).all()


def test_v4_learns_strong_speaker_timbre_and_finetunes_cleanly():
    """End-to-end regression guard for the v4 HourglassDiT AdaLN / rank-1
    collapse bugs: verifies high-rank speaker projections, balanced Hourglass
    skip vs core, rapid multi-speaker timbre disentanglement, and clean
    resize_speakers without pretrain-mean amplification."""
    from rvc.rectified.flow.model import resize_speakers

    torch.manual_seed(7)
    cfg = _v4_config(48000, channels=128, layers=4, mean_flow=False)
    cfg["flow"]["model"]["hidden_channels"] = 64
    cfg["flow"]["model"]["encoder_layers"] = 1
    cfg["flow"]["model"]["speaker_channels"] = 32
    cfg["flow"]["model"]["content_bottleneck"] = 32
    cfg["flow"]["model"]["content_channels"] = 64
    cfg["flow"]["model"]["backbone_args"]["ref_dim"] = 32
    assert cfg["flow"]["model"]["speaker_norm"] is False
    assert cfg["flow"]["model"]["repa_weight"] == 0.0
    assert cfg["flow"]["model"]["ref_id_dropout"] == 0.0

    model = build_flow(cfg, speaker_count=4).train()
    param_lr_scales = {}
    for emb in (model.encoder.speaker, model.encoder.timbre_bank, model.encoder.speaker_f0):
        for p in emb.parameters():
            param_lr_scales[id(p)] = 3.0
    opt = MuonAdamW(model, lr=1e-3, muon_weight_decay=0.1, betas=(0.9, 0.98), param_lr_scales=param_lr_scales)

    # 4 speakers with distinct spectral envelopes on identical random content/F0
    C_mel = model.channels
    half = model.n_mels // 2
    spk_envelopes = torch.zeros(4, C_mel, 1)
    spk_envelopes[0, :half] = 1.5
    spk_envelopes[0, half : model.n_mels] = -1.5
    spk_envelopes[1, :half] = -1.5
    spk_envelopes[1, half : model.n_mels] = 1.5
    spk_envelopes[2, : model.n_mels] = 1.0
    spk_envelopes[3, : model.n_mels] = -1.0

    for _ in range(35):
        B, T = 4, 32
        sids = torch.arange(4)
        content = torch.randn(B, T, 64)
        f0 = torch.full((B, T), 240.0)
        en = torch.zeros(B, T)
        br = torch.full((B, T), 0.2)
        te = torch.zeros(B, T)
        mask = torch.ones(B, 1, T)
        mel = spk_envelopes[sids].expand(B, C_mel, T) + 0.1 * torch.randn(B, C_mel, T)
        inp = Conditioning(
            content=content, f0=f0, energy=en, speaker=sids, mask=mask,
            breathiness=br, tension=te, key_shift=torch.zeros(B), speed=torch.ones(B),
        )
        opt.zero_grad(set_to_none=True)
        loss, _, _ = model(mel, inp, speaker_dropout=0.1, run_style=False)
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    with torch.no_grad():
        # 1. Verify per-block AdaLN opened up and speaker path did NOT collapse to rank-1
        assert model.backbone.layers[0].modulation.proj.weight.norm().item() > 0.1
        composed = model.backbone.voice.weight.float() @ model.encoder.speaker_proj.weight.float()
        sv = torch.linalg.svdvals(composed)
        eff_rank = ((sv**2).sum() ** 2 / (sv**4).sum()).item()
        assert eff_rank > 5.0, f"Speaker projection collapsed to low rank: {eff_rank:.2f}"

        T = 32
        c_test = torch.randn(1, T, 64)
        f0_t = torch.full((1, T), 240.0)
        mask_t = torch.ones(1, 1, T)
        base = Conditioning(
            content=c_test, f0=f0_t, energy=torch.zeros(1, T), speaker=torch.tensor([0]),
            mask=mask_t, breathiness=torch.full((1, T), 0.2), tension=torch.zeros(1, T),
            key_shift=torch.zeros(1), speed=torch.ones(1),
        )
        cond0 = model.encoder(base)
        fv0 = model.encoder.frame_voice(base.speaker, cond0)
        v_rms = model.backbone.voice(fv0).pow(2).mean().sqrt().item()
        fc_rms = model.backbone.frame_cond_norm(model.backbone.frame_cond(cond0).transpose(1, 2)).pow(2).mean().sqrt().item()
        assert fc_rms / max(v_rms, 1e-6) < 2.5

        # 2. Strong genuine speaker separation on unseen content
        noise = torch.randn(1, C_mel, T)
        o0 = model.sample(base._replace(speaker=torch.tensor([0])), steps=4, cfg_scale=1.0, noise=noise, midpoint=True)
        o1 = model.sample(base._replace(speaker=torch.tensor([1])), steps=4, cfg_scale=1.0, noise=noise, midpoint=True)
        sep = (o0[:, : model.n_mels] - o1[:, : model.n_mels]).abs().mean().item()
        assert sep > 0.5, f"Expected strong speaker separation > 0.5, got {sep:.4f}"
        # Speaker 0 should have higher low-band energy than Speaker 1, and vice versa for high-band
        assert o0[:, :half].mean().item() > o1[:, :half].mean().item() + 0.4
        assert o1[:, half : model.n_mels].mean().item() > o0[:, half : model.n_mels].mean().item() + 0.4

        # 3. resize_speakers initializes every fine-tune row cleanly to trained.mean(0)
        # without amplifying the pretrain-mean direction, and preserves the null row.
        big_sd = {
            "encoder.speaker.weight": torch.randn(620, 32),
            "encoder.timbre_bank.weight": torch.randn(620, 384) * 0.2,
            "encoder.speaker_f0.weight": torch.randn(620, 1) * 0.05,
        }
        res = resize_speakers(big_sd, speaker_count=4)
        assert torch.allclose(res["encoder.speaker.weight"][0], big_sd["encoder.speaker.weight"][:-1].mean(0))
        assert torch.allclose(res["encoder.timbre_bank.weight"][0], big_sd["encoder.timbre_bank.weight"][:-1].mean(0))
        assert torch.equal(res["encoder.speaker.weight"][-1], big_sd["encoder.speaker.weight"][-1])


@pytest.mark.parametrize("frames", [63, 64])
def test_v4_dual_timestep_is_patch_coherent_at_50hz(frames):
    """Under dual_timestep on HourglassDiT, every 2-frame 50 Hz patch (2k, 2k+1)
    must share one timestep so down_proj and 50 Hz time_pool never mix two noise levels."""
    torch.manual_seed(11)
    cfg = _v4_config(48000, channels=128, layers=2, mean_flow=False)
    cfg["flow"]["model"]["dual_timestep"] = True
    model = build_flow(cfg, speaker_count=4)
    t = model._train_times(batch=64, frames=frames, device=torch.device("cpu"))
    assert t.shape == (64, frames)
    even_len = (frames // 2) * 2
    assert torch.equal(t[:, 0:even_len:2], t[:, 1:even_len:2])
    # Across 64 items x ~32 patches, both swapped and unswapped patches must appear
    row_has_two_times = (t.max(dim=1).values - t.min(dim=1).values) > 1e-6
    assert row_has_two_times.any()


def test_v4_factored_3d_local_timbre_matches_explicit_contraction():
    """Factored 3D register-weighted _local_timbre must match the explicit 4D
    weighted prototype bank contraction without materializing [B, T, P, C]."""
    torch.manual_seed(19)
    cfg = _v4_config(48000, channels=128, layers=2, mean_flow=False)
    model = build_flow(cfg, speaker_count=4).eval()
    enc = model.encoder
    B, T, K = 2, 37, 4
    features = torch.randn(B, enc.timbre_query.in_features, T)
    speaker = torch.zeros(B, dtype=torch.long)
    w = torch.softmax(torch.randn(B, T, K), dim=-1)

    with torch.no_grad():
        actual = enc._local_timbre(speaker, features, speaker_weights=w)
        query = enc.timbre_query(features.transpose(1, 2))
        bank_all = enc.timbre_bank.weight[:K].view(K, enc.timbre_prototypes, -1)
        scale = bank_all.shape[-1] ** -0.5
        bank_4d = torch.einsum("btk,kpc->btpc", w, bank_all)
        scores_ref = torch.einsum("btc,btpc->btp", query, bank_4d) * scale
        weights_ref = torch.softmax(scores_ref.float(), dim=-1).to(bank_4d.dtype)
        local_ref = torch.einsum("btp,btpc->btc", weights_ref, bank_4d)
        expected = enc.timbre_proj(local_ref)
    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_v4_ref_none_short_circuit_and_100hz_anti_imaging_up_conv():
    """Verifies RefEncoderV4 / QKNormRefCrossAttention short-circuit cleanly
    when ref_mel is None, anti-imaging up_conv is initialized to [0.25, 0.5, 0.25],
    and entry/exit blocks receive native 100 Hz conditioning."""
    torch.manual_seed(23)
    cfg = _v4_config(48000, channels=128, layers=4, mean_flow=False)
    model = build_flow(cfg, speaker_count=4).eval()
    bb = model.backbone

    # Anti-imaging [0.25, 0.5, 0.25] initialization on up_conv
    expected_k = torch.tensor([0.25, 0.50, 0.25]).view(1, 1, 3).expand_as(bb.up_conv.weight)
    assert torch.allclose(bb.up_conv.weight, expected_k)

    mel, inputs = _dummy_batch(2, 32, model.channels, speakers=4, device=torch.device("cpu"))
    with torch.no_grad():
        cond = model.encoder(inputs)
        voice = model.encoder.frame_voice(inputs.speaker, cond)
        ref_cache = bb.encode_reference(2, mel.device, cond.dtype, None, None)
        assert ref_cache[0] is None
        assert ref_cache[1] is None
        assert (ref_cache[2] == 0).all()

        t = torch.tensor([0.25, 0.75])
        cond_cache = bb.encode_static_cond(cond, voice, ref_cache[2])
        y_cached = bb(mel, t, cond, inputs.mask, voice, ref_cache=ref_cache, cond_cache=cond_cache)
        y_direct = bb(mel, t, cond, inputs.mask, voice, ref_mel=None, ref_mask=None)
        assert torch.allclose(y_cached, y_direct, atol=1e-5)

        # Perturbing frame 11 alone in cond must change static100 at frame 11 without changing frame 10
        cond_perturbed = cond.clone()
        cond_perturbed[:, :, 11] += 2.0
        cond_cache_p = bb.encode_static_cond(cond_perturbed, voice, ref_cache[2])
        assert torch.allclose(cond_cache[0][:, 10], cond_cache_p[0][:, 10], atol=1e-6)
        assert not torch.allclose(cond_cache[0][:, 11], cond_cache_p[0][:, 11], atol=1e-3)


def test_rectified_converter_vocoder_cache_includes_sample_rate_and_hop(monkeypatch):
    """Switching between a 48 kHz pretrain and a 44.1 kHz fine-tune that adopted
    the pretrain's (mel_mean, mel_std) must reload the vocoder and reset Pipeline."""
    import rvc.rectified.infer as infer_mod

    calls = []

    class DummyVocoder:
        def to(self, device):
            return self

    def fake_load_vocoder(path, data):
        calls.append((path, int(data["sample_rate"]), int(data["hop_length"])))
        return DummyVocoder(), dict(data)

    monkeypatch.setattr(infer_mod, "load_vocoder", fake_load_vocoder)

    conv = infer_mod.RectifiedConverter.__new__(infer_mod.RectifiedConverter)
    conv.device = "cpu"
    conv.vocoder = None
    conv.vocoder_path = None
    conv.vocoder_config = None
    conv.vocoder_chunk = infer_mod.VOCODER_CHUNK
    conv.pipeline = object()

    data_48k = {"sample_rate": 48000, "hop_length": 480, "mel_mean": -5.9, "mel_std": 2.6}
    data_44k = {"sample_rate": 44100, "hop_length": 512, "mel_mean": -5.9, "mel_std": 2.6}

    conv._load_vocoder("nagi_stft.pth", data_48k)
    assert len(calls) == 1
    sentinel_pipeline = object()
    conv.pipeline = sentinel_pipeline

    # Same SR/hop/stats -> cache hit, pipeline preserved
    conv._load_vocoder("nagi_stft.pth", data_48k)
    assert len(calls) == 1
    assert conv.pipeline is sentinel_pipeline

    # Same path + mel_mean + mel_std, different SR/hop -> cache miss, pipeline invalidated
    conv._load_vocoder("nagi_stft.pth", data_44k)
    assert len(calls) == 2
    assert conv.vocoder_config["data"]["sample_rate"] == 44100
    assert conv.pipeline is None


def test_v4_muon_adamw_weight_decay_and_zero_init_stability():
    cfg = _v4_config(48000, channels=256, layers=4, mean_flow=False)
    model = build_flow(cfg, speaker_count=8).train()

    # SwiGLU output projection starts at zero so blocks act as identity residuals initially.
    assert torch.count_nonzero(model.backbone.entry_block.w3.weight) == 0
    assert torch.count_nonzero(model.backbone.layers[0].w3.weight) == 0
    assert torch.count_nonzero(model.backbone.exit_block.w3.weight) == 0

    opt = MuonAdamW(model, lr=3e-4, muon_weight_decay=0.1, adamw_weight_decay=0.1)
    wd_by_param = {
        id(p): (group["muon"], group["weight_decay"])
        for group in opt.param_groups
        for p in group["params"]
    }

    # 2D AdamW matrices (AdaLN projections, input/output heads) must receive decoupled weight decay.
    assert wd_by_param[id(model.backbone.layers[0].modulation.proj.weight)] == (False, 0.1)
    assert wd_by_param[id(model.backbone.input.weight)] == (False, 0.1)
    assert wd_by_param[id(model.backbone.output.weight)] == (False, 0.1)
    # 1D biases, norms, and embedding tables stay at zero weight decay.
    assert wd_by_param[id(model.backbone.layers[0].modulation.bias)] == (False, 0.0)
    assert wd_by_param[id(model.backbone.norm.weight)] == (False, 0.0)
    assert wd_by_param[id(model.encoder.speaker.weight)] == (False, 0.0)






