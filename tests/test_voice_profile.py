"""Tests for single-speaker Multi-Register Speaker Bank, F0-Band Physiological
Style Profile, continuous soft-register routing in RectifiedFlow, and
single-speaker CFG."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from rvc.rectified.common import describe_flow
from rvc.rectified.flow.conditioning import Conditioning
from rvc.rectified.flow.model import build_flow, resize_speakers
from rvc.rectified.infer import RectifiedConverter, SamplingOptions
from rvc.rectified.train_flow import _apply_v4_defaults, adopt_pretrain
from rvc.rectified.voice_profile import (
    apply_style_profile,
    assign_register_ids,
    compute_register_weights,
    fit_voice_profile,
)

ROOT = Path(__file__).resolve().parents[1]


def _v4_small_config(mean_flow: bool = False) -> dict:
    cfg = json.loads((ROOT / "rvc" / "configs" / "rectified" / "48000.json").read_text(encoding="utf-8"))
    _apply_v4_defaults(cfg["flow"], 48000)
    cfg["flow"]["model"]["hidden_channels"] = 64
    cfg["flow"]["model"]["encoder_layers"] = 1
    cfg["flow"]["model"]["speaker_channels"] = 32
    cfg["flow"]["model"]["content_bottleneck"] = 32
    cfg["flow"]["model"]["content_channels"] = 64
    cfg["flow"]["model"]["mean_flow"] = mean_flow
    bb = cfg["flow"]["model"]["backbone_args"]
    bb["channels"] = 128
    bb["layers"] = 4
    bb["attn_layers"] = [1, 3]
    bb["ref_layers"] = [1, 3]
    bb["ref_dim"] = 32
    bb["time_scale"] = 1.0 if mean_flow else 1000.0
    return cfg


class _FakeCachedDataset:
    """In-memory stub matching CachedFlowDataset's folder/items interface on tmp_path."""

    def __init__(self, tmp_path: Path, curves: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]):
        self.folder = str(tmp_path / "cache")
        self.items = []
        sub = tmp_path / "cache" / "00000"
        sub.mkdir(parents=True, exist_ok=True)
        for i, (f0, en, br, te) in enumerate(curves):
            np.savez(sub / f"{i:08d}.npz", f0=f0, energy=en, breathiness=br, tension=te)
            self.items.append([i, len(f0), 0.0, 1.0])


class _FakeDataset:
    def __init__(self, n: int):
        self.entries = [[f"clip_{i}.flac", f"feat_{i}.npy", "", f"f0_{i}.npy", "0"] for i in range(n)]


def _make_synthetic_singer_curves(rng: np.random.Generator, n_per_reg: int = 20):
    """4 distinct vocal registers + 4 mute clips."""
    specs = [
        (135.0, -0.35, 0.15, -0.10),  # low chest clean
        (225.0, -0.15, 0.20,  0.05),  # mid natural
        (360.0,  0.15, 0.12,  0.45),  # high belt / raspy tension
        (510.0, -0.05, 0.42, -0.15),  # high head / breathy
    ]
    curves = []
    true_regs = []
    for reg_idx, (f0_c, en_c, br_c, te_c) in enumerate(specs):
        for _ in range(n_per_reg):
            T = 120
            f0 = np.full(T, f0_c, dtype=np.float32) * np.exp(rng.normal(0.0, 0.05, size=T)).astype(np.float32)
            f0[:10] = 0.0
            f0[-10:] = 0.0
            en = (en_c + rng.normal(0.0, 0.05, size=T)).astype(np.float32)
            br = np.clip(br_c + rng.normal(0.0, 0.04, size=T), 0.01, 0.99).astype(np.float32)
            te = (te_c + rng.normal(0.0, 0.05, size=T)).astype(np.float32)
            curves.append((f0, en, br, te))
            true_regs.append(reg_idx)
    for _ in range(4):
        T = 80
        curves.append((
            np.zeros(T, dtype=np.float32),
            np.full(T, -1.0, dtype=np.float32),
            np.ones(T, dtype=np.float32),
            np.zeros(T, dtype=np.float32),
        ))
        true_regs.append(-1)
    return curves, true_regs


def test_fit_voice_profile_clusters_registers_and_f0_style_bands(tmp_path):
    rng = np.random.default_rng(42)
    curves, _ = _make_synthetic_singer_curves(rng, n_per_reg=20)
    ds = _FakeDataset(len(curves))
    cached = _FakeCachedDataset(tmp_path, curves)

    profile, clip_ids = fit_voice_profile(
        ds, cached_dataset=cached, n_registers=4, min_clips_per_register=16, n_f0_bands=6, has_tension=True
    )
    rb = profile["register_bank"]
    sp = profile["style_profile"]
    assert rb is not None
    assert rb["n_registers"] == 4
    assert len(clip_ids) == len(curves)
    assert set(clip_ids) == {0, 1, 2, 3}
    # Centroids are sorted by ascending F0
    assert rb["median_f0_hz"] == sorted(rb["median_f0_hz"])
    assert rb["median_f0_hz"][0] < 180.0 and rb["median_f0_hz"][-1] > 420.0
    assert sp is not None
    assert len(sp["band_centers_log_f0"]) == 6
    assert sp["tension_quantiles"] is not None

    # Holdout assignment matches the trained centroids
    reassigned = assign_register_ids(rb, ds, cached_dataset=cached)
    assert reassigned[:80] == clip_ids[:80]

    # Roundtrip through torch.save + torch.load(..., weights_only=True)
    ckpt_path = tmp_path / "export_multi_reg.pth"
    torch.save(
        {
            "kind": "rectified_flow",
            "speaker_count": 4,
            "embedder_model": "kotovec",
            "voice_profile": profile,
            "config": _v4_small_config(mean_flow=False),
            "model": {},
        },
        ckpt_path,
    )
    reloaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert reloaded["voice_profile"]["register_bank"]["n_registers"] == 4
    # describe_flow exposes a single auto-routed speaker [0] for multi-register single-speaker exports
    info = describe_flow(str(ckpt_path))
    assert info["speakers"] == [0]


def test_fit_voice_profile_tiny_dataset_falls_back_to_single_register(tmp_path):
    rng = np.random.default_rng(7)
    curves, _ = _make_synthetic_singer_curves(rng, n_per_reg=3)  # only 12 voiced clips
    ds = _FakeDataset(len(curves))
    cached = _FakeCachedDataset(tmp_path, curves)
    profile, clip_ids = fit_voice_profile(ds, cached_dataset=cached, n_registers=4, min_clips_per_register=16)
    assert profile["register_bank"] is None
    assert all(r == 0 for r in clip_ids)
    assert profile["style_profile"] is not None


def test_compute_register_weights_glides_smoothly_and_interpolates_unvoiced(tmp_path):
    rng = np.random.default_rng(123)
    curves, _ = _make_synthetic_singer_curves(rng, n_per_reg=20)
    ds = _FakeDataset(len(curves))
    cached = _FakeCachedDataset(tmp_path, curves)
    profile, _ = fit_voice_profile(ds, cached_dataset=cached, n_registers=4)
    rb = profile["register_bank"]

    # 160-frame pitch glide from low chest (135 Hz) to high head (510 Hz) with an unvoiced consonant gap
    T = 160
    f0 = torch.linspace(135.0, 510.0, T).unsqueeze(0)
    f0[:, 70:85] = 0.0  # unvoiced gap in the middle
    en = torch.linspace(-0.35, -0.05, T).unsqueeze(0)
    te = torch.zeros(1, T)
    mask = torch.ones(1, 1, T)

    w = compute_register_weights(rb, f0, en, te, mask)
    assert w.shape == (1, T, 4)
    assert torch.isfinite(w).all()
    assert torch.allclose(w.sum(dim=-1), torch.ones(1, T), atol=1e-5)
    # Low pitch starts dominated by register 0; high pitch ends dominated by register 3
    assert int(w[0, 5].argmax().item()) == 0
    assert int(w[0, -5].argmax().item()) == 3
    # Smooth across the unvoiced gap (no abrupt jump to 0 or NaN)
    max_step_jump = (w[0, 1:] - w[0, :-1]).abs().max().item()
    assert max_step_jump < 0.15


def test_apply_style_profile_maps_voiced_and_preserves_unvoiced(tmp_path):
    rng = np.random.default_rng(99)
    curves, _ = _make_synthetic_singer_curves(rng, n_per_reg=20)
    ds = _FakeDataset(len(curves))
    cached = _FakeCachedDataset(tmp_path, curves)
    profile, _ = fit_voice_profile(ds, cached_dataset=cached, n_registers=4)
    sp = profile["style_profile"]

    # Input: breathy, low-tension singer at belt pitch (360 Hz) where target has high tension (~0.45) & low breathiness (~0.12)
    T = 120
    f0 = torch.full((1, T), 360.0)
    f0[:, :20] = 0.0  # unvoiced consonants
    br = torch.linspace(0.45, 0.75, T).unsqueeze(0)
    br[:, :20] = 0.92
    te = torch.linspace(-0.35, -0.05, T).unsqueeze(0)
    te[:, :20] = 0.0

    # strength=0 is exact no-op
    br0, te0 = apply_style_profile(sp, f0, br, te, strength=0.0)
    assert torch.equal(br0, br) and torch.equal(te0, te)

    br1, te1 = apply_style_profile(sp, f0, br, te, strength=1.0)
    # Unvoiced frames strictly untouched
    assert torch.equal(br1[:, :20], br[:, :20])
    assert torch.equal(te1[:, :20], te[:, :20])
    # Voiced frames pulled sharply toward target belt register (lower breathiness, higher tension)
    assert br1[:, 20:].mean().item() < 0.25
    assert te1[:, 20:].mean().item() > 0.25
    # Relative phrasing (monotonic ordering) preserved
    assert br1[0, 110].item() > br1[0, 25].item()
    assert te1[0, 110].item() > te1[0, 25].item()


def test_soft_register_weights_match_onehot_and_support_cfg_and_styles():
    torch.manual_seed(0)
    cfg = _v4_small_config(mean_flow=False)
    model = build_flow(cfg, speaker_count=4).eval()
    with torch.no_grad():
        # Non-zero projections so timbre/speaker/cfg differences are clearly visible
        model.encoder.speaker.weight.normal_(0.0, 1.0)
        model.encoder.timbre_bank.weight.normal_(0.0, 0.3)
        model.encoder.timbre_proj.weight.normal_(0.0, 0.1)
        model.encoder.speaker_f0.weight.normal_(0.0, 0.2)
        model.backbone.output.weight.normal_(0.0, 0.1)

    B, T = 2, 32
    base = Conditioning(
        content=torch.randn(B, T, 64),
        f0=torch.full((B, T), 260.0),
        energy=torch.randn(B, T) * 0.2,
        speaker=torch.tensor([1, 3]),
        mask=torch.ones(B, 1, T),
        breathiness=torch.rand(B, T),
        tension=torch.randn(B, T) * 0.1,
    )
    onehot = torch.zeros(B, T, 4)
    onehot[0, :, 1] = 1.0
    onehot[1, :, 3] = 1.0
    soft_in = base._replace(speaker=torch.zeros(B, dtype=torch.long), speaker_weights=onehot)
    noise = torch.randn(B, model.channels, T)

    with torch.no_grad():
        # 1. Exact parity with integer speaker lookup (both cfg=1 and cfg=2)
        assert torch.allclose(model.encoder(base), model.encoder(soft_in), atol=1e-5)
        y_int = model.sample(base, steps=2, cfg_scale=1.0, noise=noise, midpoint=True)
        y_oh = model.sample(soft_in, steps=2, cfg_scale=1.0, noise=noise, midpoint=True)
        assert torch.allclose(y_int, y_oh, atol=1e-5)

        y_int_cfg = model.sample(base, steps=2, cfg_scale=2.0, noise=noise, midpoint=True)
        y_oh_cfg = model.sample(soft_in, steps=2, cfg_scale=2.0, noise=noise, midpoint=True)
        assert torch.allclose(y_int_cfg, y_oh_cfg, atol=1e-5)
        assert not torch.allclose(y_oh_cfg, y_oh, atol=1e-4)

        # 2. Continuous per-frame blend + crop + style predictors all stay finite
        blend = torch.softmax(torch.linspace(-2, 2, T)[None, :, None] * torch.tensor([[[1.0, 0.3, -0.3, -1.0]]]), dim=-1)
        blend = blend.expand(B, T, 4).contiguous()
        blend_in = base._replace(speaker=torch.zeros(B, dtype=torch.long), speaker_weights=blend)
        cropped = blend_in.crop(4, 20)
        assert cropped.speaker_weights.shape == (B, 16, 4)
        y_blend = model.sample(
            blend_in, steps=2, cfg_scale=1.8, noise=noise, midpoint=True,
            phonation_style=0.5, f0_style=0.5, duration_style=0.2,
        )
        assert y_blend.shape == (B, model.channels, T)
        assert torch.isfinite(y_blend).all()


@pytest.mark.parametrize("mean_flow", [False, True])
def test_single_speaker_cfg_is_active_in_rectified_converter(mean_flow):
    torch.manual_seed(11)
    cfg = _v4_small_config(mean_flow=mean_flow)
    # Build a 16-speaker pretrain, then resize_speakers down to speaker_count=1 (preserving null row)
    pre = build_flow(cfg, speaker_count=16).eval()
    with torch.no_grad():
        pre.encoder.speaker.weight.normal_(0.0, 1.0)
        pre.backbone.output.weight.normal_(0.0, 0.1)
    ft = build_flow(cfg, speaker_count=1).eval()
    ft.load_state_dict(resize_speakers(pre.state_dict(), speaker_count=1), strict=True)
    with torch.no_grad():
        # Push row 0 away from null row (simulating fine-tuning)
        ft.encoder.speaker.weight[0].normal_(0.5, 1.0)

    conv = RectifiedConverter()
    conv.device = torch.device("cpu")
    conv.flow = ft
    conv.flow_meta = {"speaker_count": 1, "config": cfg}

    T = 24
    inp = Conditioning(
        content=torch.randn(1, T, 64),
        f0=torch.full((1, T), 240.0),
        energy=torch.zeros(1, T),
        speaker=torch.tensor([0]),
        mask=torch.ones(1, 1, T),
        breathiness=torch.full((1, T), 0.2),
        tension=torch.zeros(1, T),
    )
    torch.manual_seed(5)
    out_cfg1 = conv._sample_mel(inp, SamplingOptions(steps=2, cfg_scale=1.0, midpoint=False))
    torch.manual_seed(5)
    out_cfg2 = conv._sample_mel(inp, SamplingOptions(steps=2, cfg_scale=2.0, midpoint=False))
    assert torch.isfinite(out_cfg2).all()
    # CFG > 1.0 on a single-speaker model must genuinely push the mel (never ignored!)
    assert (out_cfg2 - out_cfg1).abs().mean().item() > 1e-4


def test_adopt_pretrain_enables_multi_register_defaults(tmp_path):
    pre_cfg = _v4_small_config(mean_flow=True)
    pre_path = tmp_path / "pre_v4.pth"
    torch.save({"kind": "rectified_flow", "config": pre_cfg, "speaker_count": 16, "model": {}}, pre_path)
    ft_settings = {"model": {"backbone_args": {}}}
    adopt_pretrain({"pretrained_flow": str(pre_path), "flow_version": "v4"}, ft_settings, sample_rate=44100)
    assert ft_settings["finetune_multi_register"] is True
    assert ft_settings["finetune_registers"] == 4
