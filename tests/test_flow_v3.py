"""Tests for Rectified Flow v3 (all 4 style-cloning pillars), v2 default
training version, contentvec_tta2x default embedder, v2 vocoder compatibility,
and clean_rectified_pretrain.py support for v1/v2/v3."""

import importlib.util
from pathlib import Path

import torch

from rvc.rectified.flow import Conditioning, RectifiedFlow
from rvc.rectified.muon import muon_parameters
from rvc.rectified.nagi_stft import NagiSTFT
from rvc.rectified.train_flow import _apply_v3_defaults, apply_spec, adopt_pretrain, freeze_voice
from rvc.rectified.vocoder import FlowFeatures


def _load_clean_module():
    path = Path(__file__).resolve().parents[1] / "tools" / "pretrain" / "clean_rectified_pretrain.py"
    spec = importlib.util.spec_from_file_location("clean_rectified_pretrain", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _v3_flow(mean_flow=True, in_context_ref=True):
    torch.manual_seed(0)
    backbone_args = dict(
        channels=32,
        layers=4,
        kernel_size=3,
        adaln=True,
        frame_adaln=True,
        attn_layers=(0, 2, 3) if in_context_ref else (1, 3),
        attn_heads=4,
        in_context_ref=in_context_ref,
        time_scale=1.0,
    )
    if not in_context_ref:
        backbone_args.update(ref_layers=(2, 3), ref_heads=4, ref_slots=8)
    return RectifiedFlow(
        n_mels=8,
        speaker_count=3,
        content_channels=16,
        hidden_channels=16,
        encoder_layers=1,
        speaker_channels=8,
        pitch_fourier=2,
        breathiness=True,
        tension=True,
        contrast_band_edges=[2000, 6000],
        backbone_args=backbone_args,
        mean_flow=mean_flow,
        version="v3",
        t_sampling="logit_normal",
        mel_delta_weight=0.25,
        content_bottleneck=8,
        content_dropout=0.1,
        content_noise_std=0.05,
        prosody_deltas=True,
        relative_pitch=True,
        timbre_prototypes=6,
        phonation_predictor=True,
        phonation_loss_weight=0.15,
        f0_refiner=True,
        f0_style_loss_weight=0.15,
        duration_predictor=True,
        duration_loss_weight=0.05,
        ref_dropout=0.3,
    )


def _dummy_inputs(batch=2, frames=24, speakers=3):
    mask = torch.ones(batch, 1, frames)
    mask[0, :, -4:] = 0.0
    return Conditioning(
        content=torch.randn(batch, frames, 16),
        f0=torch.full((batch, frames), 200.0),
        energy=torch.randn(batch, frames) * 0.3,
        speaker=torch.randint(0, speakers, (batch,)),
        mask=mask,
        breathiness=torch.rand(batch, frames),
        tension=torch.randn(batch, frames) * 0.1,
    )


def test_apply_v3_defaults_is_v2_vocoder_compatible():
    settings = {"model": {"backbone_args": {"channels": 1024, "layers": 6}}}
    _apply_v3_defaults(settings, sample_rate=44100)
    m = settings["model"]
    assert m["version"] == "v3"
    assert m["ref_sample_rate"] == 48000
    assert m["nyquist_hz"] == 22050.0
    assert len(m["contrast_band_edges"]) == 9
    assert m["contrast_band_edges"][-1] == 20000
    assert settings["mel_bin_norm"] is True
    assert settings["breathiness_dropout"] >= 0.15
    assert settings["tension_dropout"] >= 0.15
    assert m["phonation_predictor"] is True
    assert m["f0_refiner"] is True
    assert m["duration_predictor"] is True
    assert m["content_bottleneck"] == 256
    assert m["content_dropout"] == 0.05
    assert m["content_noise_std"] == 0.01
    assert settings["finetune_voice_lr_scale"] == 0.1
    assert m["backbone_args"]["in_context_ref"] is True
    assert m["backbone_args"]["attn_layers"] == [0, 2, 4, 5]
    assert "ref_layers" not in m["backbone_args"]


def test_v3_forward_backward_and_gradients():
    for mean_flow in (False, True):
        model = _v3_flow(mean_flow=mean_flow, in_context_ref=True).train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        inputs = _dummy_inputs(batch=4, frames=32)
        mel = torch.randn(4, model.channels, 32) * inputs.mask
        # Run 3 optimizer steps so zero-initialized output / attention projections
        # open up and verify non-zero gradient flow all the way to ref_cond.
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            flow_loss, _, mean_losses = model(
                mel,
                inputs,
                speaker_dropout=0.1,
                tension_dropout=0.5,
                breathiness_dropout=0.5,
                mean_ratio=0.25 if mean_flow else 0.0,
                mean_guidance=2.0 if mean_flow else 1.0,
                alpha=0.5,
            )
            loss = flow_loss if mean_losses is None else 0.75 * flow_loss + 0.25 * mean_losses.objective
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()

        assert model.encoder.timbre_bank.weight.grad is not None
        assert model.encoder.timbre_bank.weight.grad.abs().sum() > 0
        assert model.phonation_predictor.out_proj.weight.grad.abs().sum() > 0
        assert model.f0_refiner.output.weight.grad.abs().sum() > 0
        assert model.duration_predictor.out_proj.weight.grad.abs().sum() > 0
        # In-context ref_cond and RoPE attention blocks receive real non-zero gradients
        # (unlike the old 0*0 refiner_scale bug).
        assert model.backbone.ref_cond.grad is not None
        assert model.backbone.ref_cond.grad.abs().sum() > 0
        assert model.backbone.attn_blocks["0"].proj.weight.grad.abs().sum() > 0
        assert model.backbone.attn_blocks["3"].proj.weight.grad.abs().sum() > 0

    # Legacy ref_layers path also gets non-zero gradients (0*0 saddle fixed).
    legacy = _v3_flow(mean_flow=False, in_context_ref=False).train()
    opt_leg = torch.optim.AdamW(legacy.parameters(), lr=1e-2)
    inputs = _dummy_inputs(batch=4, frames=32)
    mel = torch.randn(4, legacy.channels, 32) * inputs.mask
    for _ in range(3):
        opt_leg.zero_grad(set_to_none=True)
        flow_loss, _, _ = legacy(mel, inputs, speaker_dropout=0.0)
        flow_loss.backward()
        opt_leg.step()
    assert legacy.backbone.ref_blocks["2"].out_proj.weight.grad.abs().sum() > 0
    assert legacy.backbone.ref_blocks["3"].refiner_scale.grad.abs().sum() > 0
    assert legacy.backbone.ref_encoder.down.weight.grad.abs().sum() > 0


def test_v3_in_context_ref_disjoint_and_style_grad_isolation():
    # 1) Disjoint prefix/suffix split never overlaps with supervised target_mask.
    model = _v3_flow(mean_flow=False, in_context_ref=True).train()
    inputs = _dummy_inputs(batch=3, frames=40, speakers=3)
    # Distinct speakers in the batch force disjoint self-splitting.
    inputs = inputs._replace(speaker=torch.tensor([0, 1, 2]), mask=torch.ones(3, 1, 40))
    mel = torch.arange(40, dtype=torch.float32).view(1, 1, 40).expand(3, model.channels, 40).clone()
    ref_mel, ref_mask, target_mask = model._build_training_ref(mel, inputs, ref_dropout=0.0)
    assert ref_mel is not None and ref_mask is not None
    for i in range(3):
        ref_len = int(ref_mask[i].sum().item())
        assert ref_len >= 8
        ref_indices = set(ref_mel[i, 0, :ref_len].long().tolist())
        tgt_indices = set(torch.nonzero(target_mask[i, 0] > 0.5, as_tuple=False).flatten().tolist())
        assert ref_indices.isdisjoint(tgt_indices)
        assert len(tgt_indices) > 0

    # 2) Auxiliary style losses must NOT pollute encoder.speaker or encoder.content_down.
    model.zero_grad()
    # Zero out backbone output gradients by checking style-only backward directly:
    with torch.no_grad():
        mel_z = torch.randn(2, model.channels, 32)
    inp2 = _dummy_inputs(batch=2, frames=32, speakers=3)
    orig_mask = inp2.mask
    with torch.no_grad():
        ch = model.encoder.content_features(inp2.content, orig_mask)
        sv = model.encoder.voice(inp2.speaker)
    from rvc.rectified.flow.style import smooth_1d

    em = smooth_1d(inp2.energy, orig_mask, kernel_size=21)
    ed = (inp2.energy - em) * orig_mask.squeeze(1)
    s_loss = (
        model.phonation_predictor.loss(
            model.phonation_predictor(ch, inp2.f0, em, sv, orig_mask),
            inp2.breathiness, inp2.tension, ed, orig_mask,
        )
        + model.f0_refiner.loss(ch, inp2.f0, em, sv, orig_mask)
        + model.duration_predictor.loss(model.duration_predictor(ch, sv, orig_mask), inp2.content, orig_mask)
    )
    s_loss.backward()
    assert model.encoder.speaker.weight.grad is None
    assert model.encoder.content_down[0].weight.grad is None
    assert model.phonation_predictor.out_proj.weight.grad.abs().sum() > 0

    # 3) Different ref_mel prompts measurably change sampled output (non-zero effect).
    with torch.no_grad():
        for blk in model.backbone.attn_blocks.values():
            blk.proj.weight.normal_(0.0, 0.05)
        model.backbone.output.weight.normal_(0.0, 0.05)
    model.eval()
    base = _dummy_inputs(batch=1, frames=24)
    noise = torch.randn(1, model.channels, 24)
    ref_a = torch.randn(1, model.n_mels, 16)
    ref_b = torch.randn(1, model.n_mels, 16) * 2.0 + 3.0
    rm = torch.ones(1, 1, 16)
    out_none = model.sample(base, steps=1, noise=noise)
    out_a = model.sample(base._replace(ref_mel=ref_a, ref_mask=rm), steps=1, noise=noise)
    out_b = model.sample(base._replace(ref_mel=ref_b, ref_mask=rm), steps=1, noise=noise)
    assert not torch.allclose(out_a, out_none)
    assert not torch.allclose(out_a, out_b)


def test_v3_sampling_with_style_controls_and_ref_mel():
    model = _v3_flow(mean_flow=True).eval()
    base = _dummy_inputs(batch=1, frames=24)
    ref_mel = torch.randn(1, model.n_mels, 16)
    ref_mask = torch.ones(1, 1, 16)
    inputs = base._replace(ref_mel=ref_mel, ref_mask=ref_mask)

    for kwargs in (
        dict(steps=1, cfg_scale=1.0, phonation_style=0.5, f0_style=0.5, duration_style=0.0),
        dict(steps=1, cfg_scale=2.0, phonation_style=0.7, f0_style=0.4, duration_style=0.3),
        dict(steps=2, cfg_scale=2.0, midpoint=True, phonation_style=0.5, f0_style=0.5, duration_style=0.2),
    ):
        out = model.sample(inputs, **kwargs)
        assert out.shape == (1, model.channels, 24)
        assert bool(torch.isfinite(out).all())


def test_v3_muon_and_freeze_voice():
    model = _v3_flow(mean_flow=True)
    chosen = muon_parameters(model)
    assert id(model.phonation_predictor.out_proj.weight) not in chosen
    assert id(model.f0_refiner.output.weight) not in chosen
    assert id(model.duration_predictor.out_proj.weight) not in chosen

    frozen = freeze_voice(model)
    assert frozen > 0
    assert not model.f0_refiner.voice_proj.weight.requires_grad
    assert not model.backbone.attn_blocks["0"].modulation.weight.requires_grad
    assert model.encoder.timbre_bank.weight.requires_grad


def test_v3_compatible_with_v2_vocoder_features():
    model = _v3_flow(mean_flow=True).eval()
    inputs = _dummy_inputs(batch=1, frames=24)
    out = model.sample(inputs, steps=1)
    assert out.shape == (1, model.n_mels + 3, 24)  # 2 contrast edges -> 3 bands

    data = {"n_mels": model.n_mels, "mel_mean": -5.7, "mel_std": 2.5}
    voc = NagiSTFT(
        sample_rate=44100,
        hop_length=440,
        n_fft=256,
        num_mels=model.n_mels,
        dim=32,
        intermediate_dim=64,
        num_blocks=1,
        channels=8,
        refiner_blocks=1,
        contrast_band_edges=[2000, 6000],
    ).eval()
    wrapped = FlowFeatures(voc, data, diffuse=False)
    assert wrapped.n_mels == model.n_mels
    assert wrapped.contrast_bands == 3


def test_defaults_contentvec_tta2x_and_v2():
    import inspect

    import core
    from gui.services import catalog as gui_catalog
    from rvc.lib import inference_presets
    from rvc.train.extract import preparing_files

    assert inspect.signature(core.run_rectified_flow_train_script).parameters["flow_version"].default == "v2"
    assert inspect.signature(preparing_files.generate_config).parameters["embedder_model"].default == "contentvec_tta2x"
    assert inspect.signature(preparing_files.generate_filelist).parameters["embedder_model"].default == "contentvec_tta2x"
    assert inference_presets.EMBEDDER_MODELS[0] == "contentvec_tta2x"
    assert gui_catalog.EMBEDDER_MODELS[0] == "contentvec_tta2x"
    assert gui_catalog.TRAINING_EMBEDDER_MODELS[0] == "contentvec_tta2x"

    settings = {"model": {"backbone_args": {"channels": 1024, "layers": 6}}}
    apply_spec({"flow_version": "v2"}, settings, sample_rate=44100)
    assert settings["model"]["version"] == "v2"


def test_clean_rectified_pretrain_v1_v2_v3_and_vocoders(tmp_path):
    clean = _load_clean_module()

    # v3 flow: anonymize speaker, timbre_bank, speaker_f0
    v3_model = _v3_flow(mean_flow=True)
    v3_export = {
        "kind": "rectified_flow",
        "embedder_model": "contentvec_tta2x",
        "speaker_count": 3,
        "epoch": 5,
        "step": 1000,
        "vocoder": "logs/demo/vocoder.pth",
        "config": {
            "data": {"sample_rate": 44100, "n_mels": 8},
            "flow": {"learning_rate": 3e-4, "model": {"version": "v3", "ref_sample_rate": 48000}},
        },
        "model": v3_model.state_dict(),
    }
    cleaned_v3, lines_v3 = clean.clean_export(v3_export)
    assert cleaned_v3["speaker_count"] == 1
    assert cleaned_v3["embedder_model"] == "contentvec_tta2x"
    assert cleaned_v3["model"]["encoder.speaker.weight"].shape[0] == 2
    assert cleaned_v3["model"]["encoder.timbre_bank.weight"].shape[0] == 2
    assert cleaned_v3["model"]["encoder.speaker_f0.weight"].shape[0] == 2
    assert cleaned_v3["config"]["flow"]["model"]["version"] == "v3"
    assert "learning_rate" not in cleaned_v3["config"]["flow"]
    assert any("version: v3" in line for line in lines_v3)

    # adopt_pretrain preserves v3 keys
    pretrain_path = tmp_path / "v3_pretrain.pth"
    torch.save(cleaned_v3, pretrain_path)
    ft_settings = {"model": {"backbone_args": {}}}
    adopt_pretrain({"pretrained_flow": str(pretrain_path)}, ft_settings)
    assert ft_settings["model"]["version"] == "v3"
    assert ft_settings["model"]["ref_sample_rate"] == 48000

    # v2/v3-compatible nagi_stft vocoder export
    voc_export = {
        "kind": "rectified_vocoder",
        "architecture": "nagi_stft",
        "recipe": "nagi_stft",
        "version": "v2",
        "epoch": 10,
        "step": 2000,
        "config": {
            "data": {"sample_rate": 48000, "n_mels": 128},
            "vocoder": {"learning_rate": 2e-4, "model": {"ref_sample_rate": 48000, "num_mels": 128}},
        },
        "model": {"w": torch.zeros(4)},
    }
    cleaned_voc, lines_voc = clean.clean_export(voc_export)
    assert cleaned_voc["architecture"] == "nagi_stft"
    assert cleaned_voc["version"] == "v2"
    assert cleaned_voc["config"]["vocoder"]["model"]["ref_sample_rate"] == 48000
    assert any("multi-SR compatible" in line for line in lines_voc)


def test_v2_to_v3_warmstart_loads_all_v2_weights_and_trains(tmp_path):
    from rvc.rectified.common import pretrained_weights
    from rvc.rectified.flow import match_inputs, resize_speakers

    torch.manual_seed(0)
    v2_kwargs = dict(
        n_mels=8,
        speaker_count=5,
        content_channels=16,
        hidden_channels=16,
        encoder_layers=1,
        speaker_channels=8,
        pitch_fourier=2,
        breathiness=True,
        tension=True,
        contrast_band_edges=[2000, 6000],
        backbone_args=dict(
            channels=32,
            layers=4,
            kernel_size=3,
            adaln=True,
            frame_adaln=True,
            attn_layers=(1, 3),
            attn_heads=4,
            time_scale=1.0,
        ),
        mean_flow=True,
        version="v2",
        t_sampling="logit_normal",
        mel_delta_weight=0.25,
        content_bottleneck=12,
        content_dropout=0.05,
        prosody_deltas=True,
        relative_pitch=True,
        timbre_prototypes=6,
    )
    v2_model = RectifiedFlow(**v2_kwargs)
    v2_export = {
        "kind": "rectified_flow",
        "embedder_model": "contentvec_tta2x",
        "speaker_count": 5,
        "config": {
            "data": {"sample_rate": 44100, "n_mels": 8},
            "flow": {"model": v2_kwargs},
        },
        "model": v2_model.state_dict(),
    }
    path = tmp_path / "v2_pretrain.pth"
    torch.save(v2_export, path)

    settings = {"model": {"backbone_args": {"channels": 32, "layers": 4}}}
    warmstart = adopt_pretrain(
        {"pretrained_flow": str(path), "flow_version": "v3"}, settings, sample_rate=44100
    )
    assert warmstart is True
    m = settings["model"]
    assert m["version"] == "v3"
    assert m["content_bottleneck"] == 12  # preserved from v2
    assert m["phonation_predictor"] is True
    assert m["f0_refiner"] is True
    assert m["duration_predictor"] is True
    assert m["backbone_args"]["in_context_ref"] is True
    assert list(m["backbone_args"]["attn_layers"]) == [1, 3]

    v3_backbone = dict(v2_kwargs["backbone_args"], in_context_ref=True)
    v3_kwargs = dict(
        v2_kwargs,
        version="v3",
        backbone_args=v3_backbone,
        content_bottleneck=m["content_bottleneck"],
        content_dropout=m["content_dropout"],
        content_noise_std=m["content_noise_std"],
        phonation_predictor=True,
        f0_refiner=True,
        duration_predictor=True,
    )
    v3_model = RectifiedFlow(**v3_kwargs).train()
    weights = resize_speakers(pretrained_weights(str(path)), speaker_count=5)
    v3_model.load_state_dict(match_inputs(weights, v3_model), strict=True)
    assert torch.equal(v3_model.encoder.speaker.weight, v2_model.encoder.speaker.weight)

    opt = torch.optim.AdamW(v3_model.parameters(), lr=1e-2)
    inputs = _dummy_inputs(batch=4, frames=32, speakers=5)
    mel = torch.randn(4, v3_model.channels, 32) * inputs.mask
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        flow_loss, _, mean_losses = v3_model(
            mel, inputs, speaker_dropout=0.1, tension_dropout=0.5, breathiness_dropout=0.5,
            mean_ratio=0.25, mean_guidance=2.0, alpha=0.5,
        )
        loss = 0.75 * flow_loss + 0.25 * mean_losses.objective
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
    assert v3_model.phonation_predictor.out_proj.weight.grad.abs().sum() > 0
    assert v3_model.f0_refiner.output.weight.grad.abs().sum() > 0
    assert v3_model.duration_predictor.out_proj.weight.grad.abs().sum() > 0
    assert v3_model.backbone.ref_cond.grad is not None
    assert v3_model.backbone.ref_cond.grad.abs().sum() > 0


def test_spin_v2_tta2x_registry_and_tta():
    from rvc.lib import catalog, inference_presets, utils
    from gui.services import catalog as gui_catalog

    assert catalog.RECTIFIED_FLOW_PRETRAINS["spin_v2_tta2x"] == "pretrain_flow_spin_v2.pth"
    assert catalog.embedder_upsample_factor("spin_v2_tta2x") == 1
    assert catalog.embedder_hop_16k("spin_v2_tta2x") == 160
    assert catalog.embedder_family("spin_v2_tta2x") == "spin_v2"
    assert utils.embedder_feature_dim("spin_v2_tta2x") == 768
    assert "spin_v2_tta2x" in inference_presets.EMBEDDER_MODELS
    assert "spin_v2_tta2x" in gui_catalog.EMBEDDER_MODELS
    assert "spin_v2_tta2x" in gui_catalog.TRAINING_EMBEDDER_MODELS

    class _DummySpin(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tta2x = True

        def forward(self, input_values, output_hidden_states=False, return_dict=True):
            # Stride 320 -> 50 Hz frames with deterministic dim 8.
            frames = max(1, (input_values.shape[-1] - 400) // 320 + 1)
            out = torch.arange(frames, dtype=torch.float32).view(1, frames, 1).expand(1, frames, 8)
            return type("Out", (), {"last_hidden_state": out})()

    feats = utils.extract_features(_DummySpin(), torch.zeros(1, 16000), "v2", do_normalize=False)
    assert feats.shape[0] == 1 and feats.shape[2] == 8
    assert feats.shape[1] >= 90  # ~100 Hz interleaved


def test_multispeaker_embedder_swap_warmstart(tmp_path):
    import pytest

    from rvc.rectified.common import check_pretrain_embedder, pretrained_weights
    from rvc.rectified.flow import match_inputs, resize_speakers
    from rvc.rectified.flow.model import CONTENT_INPUT_KEYS, strip_content_inputs
    from rvc.rectified.train_flow import detect_embedder_swap

    cv_model = _v3_flow(mean_flow=True)
    export_path = tmp_path / "cv_pretrain.pth"
    torch.save(
        {
            "kind": "rectified_flow",
            "embedder_model": "contentvec_tta2x",
            "speaker_count": 3,
            "config": {"data": {"sample_rate": 44100, "n_mels": 8}, "flow": {"model": {"version": "v3"}}},
            "model": cv_model.state_dict(),
        },
        export_path,
    )

    is_swap, trained_on = detect_embedder_swap(str(export_path), "spin_v2_tta2x")
    assert is_swap is True and trained_on == "contentvec_tta2x"

    # Single-speaker fine-tune still refuses mismatched embedder family.
    with pytest.raises(ValueError, match="contentvec_tta2x"):
        check_pretrain_embedder(str(export_path), "spin_v2_tta2x")

    # Multi-speaker warm-start strips only encoder.content* and keeps everything else.
    torch.manual_seed(99)
    spin_model = _v3_flow(mean_flow=True).train()
    orig_content_down = spin_model.encoder.content_down[0].weight.detach().clone()
    weights = strip_content_inputs(resize_speakers(pretrained_weights(str(export_path)), speaker_count=3))
    spin_model.load_state_dict(
        match_inputs(weights, spin_model, allow_missing_prefixes=CONTENT_INPUT_KEYS),
        strict=True,
    )
    assert torch.equal(spin_model.encoder.speaker.weight, cv_model.encoder.speaker.weight)
    assert torch.equal(spin_model.encoder.content_down[0].weight, orig_content_down)

    inputs = _dummy_inputs(batch=4, frames=24, speakers=3)
    mel = torch.randn(4, spin_model.channels, 24) * inputs.mask
    flow_loss, _, mean_losses = spin_model(
        mel, inputs, speaker_dropout=0.1, mean_ratio=0.25, mean_guidance=2.0, alpha=0.5,
    )
    loss = 0.75 * flow_loss + 0.25 * mean_losses.objective
    assert torch.isfinite(loss)
    loss.backward()
    assert spin_model.encoder.content_down[0].weight.grad is not None


def test_resume_warmstarted_v3_and_v2_with_v3_spec():
    from rvc.rectified.train_flow import configure_model

    # Case 1: Resume a warm-started v3 checkpoint that kept content_bottleneck=256.
    v3_state = {
        "model": {
            "backbone.span_mlp.0.weight": torch.zeros(1),
            "encoder.timbre_bank.weight": torch.zeros(2, 8),
            "encoder.content_down.0.weight": torch.zeros(256, 768),
            "phonation_predictor.out_proj.weight": torch.zeros(3, 16, 1),
        }
    }
    settings_v3 = {"model": {"backbone_args": {"channels": 1024, "layers": 6}}}
    apply_spec({"flow_version": "v3"}, settings_v3, sample_rate=44100)
    configure_model({"flow_version": "v3", "mean_flow": True}, settings_v3, v3_state, main_rank=False)
    assert settings_v3["model"]["version"] == "v3"
    assert settings_v3["model"]["content_bottleneck"] == 256
    assert settings_v3["model"]["phonation_predictor"] is True

    # Case 2: Resume a v2 checkpoint when spec says flow_version="v3".
    v2_state = {
        "model": {
            "backbone.span_mlp.0.weight": torch.zeros(1),
            "encoder.timbre_bank.weight": torch.zeros(2, 8),
            "encoder.content_down.0.weight": torch.zeros(256, 768),
        }
    }
    settings_v2 = {"model": {"backbone_args": {"channels": 1024, "layers": 6}}}
    apply_spec({"flow_version": "v3"}, settings_v2, sample_rate=44100)
    configure_model({"flow_version": "v3", "mean_flow": True}, settings_v2, v2_state, main_rank=False)
    assert settings_v2["model"]["version"] == "v2"
    assert settings_v2["model"]["content_bottleneck"] == 256
    assert "phonation_predictor" not in settings_v2["model"]
    assert "ref_layers" not in settings_v2["model"]["backbone_args"]
    assert "in_context_ref" not in settings_v2["model"]["backbone_args"]

    # Case 3: Resume a legacy v3 checkpoint with backbone.ref_encoder.*
    legacy_v3_state = {
        "model": {
            "backbone.span_mlp.0.weight": torch.zeros(1),
            "encoder.timbre_bank.weight": torch.zeros(2, 8),
            "encoder.content_down.0.weight": torch.zeros(256, 768),
            "backbone.attn_blocks.1.proj.weight": torch.zeros(32, 32),
            "backbone.attn_blocks.4.proj.weight": torch.zeros(32, 32),
            "backbone.ref_encoder.null_ref_kv": torch.zeros(1, 16, 32),
            "backbone.ref_blocks.4.out_proj.weight": torch.zeros(32, 32),
            "backbone.ref_blocks.5.out_proj.weight": torch.zeros(32, 32),
        }
    }
    settings_legacy = {"model": {"backbone_args": {"channels": 1024, "layers": 6}}}
    apply_spec({"flow_version": "v3"}, settings_legacy, sample_rate=44100)
    configure_model({"flow_version": "v3", "mean_flow": True}, settings_legacy, legacy_v3_state, main_rank=False)
    assert settings_legacy["model"]["backbone_args"]["in_context_ref"] is False
    assert settings_legacy["model"]["backbone_args"]["ref_layers"] == [4, 5]
    assert settings_legacy["model"]["backbone_args"]["attn_layers"] == [1, 4]


def test_v3_defaults_to_nagi_stft_across_sample_rates(tmp_path):
    import json

    from rvc.lib import catalog
    from rvc.rectified import nagi_stft, vocoder
    from rvc.rectified.common import shipped_config
    from rvc.rectified.train_flow import V3_CONTRAST_EDGES, adopt_vocoder_latent

    assert catalog.RECTIFIED_DEFAULT_VOCODER == "nagi_stft_48k_hop480_128bin_vocoder.pth"

    # Build a tiny multi-SR Nagi-STFT export at 48 kHz and verify vocoder_data_for
    # matches every shipped rectified sample rate (32k, 40k, 44.1k, 48k).
    data_48 = json.loads(Path(shipped_config(48000)).read_text(encoding="utf-8"))["data"]
    voc_model_cfg = {
        "sample_rate": 48000,
        "num_mels": 128,
        "hop_length": 480,
        "ref_sample_rate": 48000,
        "dim": 32,
        "intermediate_dim": 64,
        "num_blocks": 1,
        "channels": 8,
        "refiner_blocks": 1,
        "contrast_band_edges": list(V3_CONTRAST_EDGES),
        "mel_fmin": 0.0,
        "mel_fmax": 24000.0,
        "mel_mean": data_48["mel_mean"],
        "mel_std": data_48["mel_std"],
    }
    gen = nagi_stft.NagiSTFT(**voc_model_cfg).eval()
    export_path = tmp_path / "nagi_stft_48k.pth"
    torch.save(
        {
            "kind": "rectified_vocoder",
            "architecture": "nagi_stft",
            "recipe": "nagi_stft",
            "config": {"data": data_48, "vocoder": {"model": voc_model_cfg}},
            "model": gen.state_dict(),
        },
        export_path,
    )

    for sr in (32000, 40000, 44100, 48000):
        flow_data = json.loads(Path(shipped_config(sr)).read_text(encoding="utf-8"))["data"]
        loaded, adapted = vocoder.load_vocoder(str(export_path), flow_data, diffuse=False)
        assert vocoder.mel_mismatch(flow_data, adapted) is None
        assert loaded.contrast_bands == len(V3_CONTRAST_EDGES) + 1

    # adopt_vocoder_latent keeps mel mode (returns False) and adopts nagi_stft's contrast edges
    settings = {"model": {"backbone_args": {"channels": 32, "layers": 4}}}
    _apply_v3_defaults(settings, sample_rate=44100)
    is_latent = adopt_vocoder_latent({"vocoder": str(export_path)}, settings)
    assert is_latent is False
    assert settings["model"].get("latent_dim", 0) == 0
    assert settings["model"]["contrast_band_edges"] == list(V3_CONTRAST_EDGES)


def test_rectified_v2_pretrain_and_nagi_stft_vocoder_downloads_and_routing(tmp_path, monkeypatch):
    import os

    import core
    from gui.services import catalog as gui_catalog
    from rvc.lib import catalog
    from rvc.lib.extras import prerequisites_download as pdl
    from rvc.rectified import common as rect_common

    # 1. Exact HF URLs in rectified_pretrains_list
    monkeypatch.setattr(pdl.os.path, "exists", lambda _p: False)
    missing = dict(pdl._missing(pdl.rectified_pretrains_list))
    v2_url = "https://huggingface.co/shiromiya/ShiroRVC-Resources/resolve/main/rectified_flow_pretrains/flow_v2_contentvec_pretrain.pth"
    v3_url = "https://huggingface.co/shiromiya/ShiroRVC-Resources/resolve/main/rectified_flow_pretrains/flow_v3_contentvec_pretrain.pth"
    voc_url = "https://huggingface.co/shiromiya/ShiroRVC-Resources/resolve/main/vocoders/nagi_stft_48k_hop480_128bin_vocoder.pth"
    assert missing[v2_url] == os.path.join("rvc/models/pretraineds/rectified/", "flow_v2_contentvec_pretrain.pth")
    assert missing[v3_url] == os.path.join("rvc/models/pretraineds/rectified/", "flow_v3_contentvec_pretrain.pth")
    assert missing[voc_url] == os.path.join("rvc/models/vocoders/", "nagi_stft_48k_hop480_128bin_vocoder.pth")

    # 2. Version-aware default flow pretrain lookup
    assert catalog.flow_pretrain_filename("contentvec", "v1") == "pretrain_flow_contentvec.pth"
    assert catalog.flow_pretrain_filename("contentvec", "v2") == "flow_v2_contentvec_pretrain.pth"
    assert catalog.flow_pretrain_filename("contentvec_tta2x", "v2") == "flow_v2_contentvec_pretrain.pth"
    assert catalog.flow_pretrain_filename("contentvec", "v3") == "flow_v3_contentvec_pretrain.pth"
    assert catalog.flow_pretrain_filename("contentvec_tta2x", "v3") == "flow_v3_contentvec_pretrain.pth"
    assert "flow_v3_contentvec_pretrain.pth" in catalog.PUBLISHED_RECTIFIED_FLOW_PRETRAINS

    pre_dir = tmp_path / "pretraineds" / "rectified"
    pre_dir.mkdir(parents=True)
    v2_file = pre_dir / "flow_v2_contentvec_pretrain.pth"
    v2_file.write_bytes(b"stub")
    v3_file = pre_dir / "flow_v3_contentvec_pretrain.pth"
    v3_file.write_bytes(b"stub")
    assert Path(catalog.default_flow_pretrain("contentvec_tta2x", root=pre_dir, flow_version="v2")) == v2_file
    assert Path(catalog.default_flow_pretrain("contentvec_tta2x", root=pre_dir, flow_version="v3")) == v3_file

    # 3. Discovery by list_pretrained("flow") in both backend and GUI catalog
    monkeypatch.setattr(rect_common, "PRETRAINED_DIR", str(pre_dir))
    monkeypatch.setattr(rect_common, "LOGS_DIR", str(tmp_path / "logs"))
    assert any(p.endswith("flow_v2_contentvec_pretrain.pth") for p in rect_common.list_pretrained("flow"))
    assert any(p.endswith("flow_v3_contentvec_pretrain.pth") for p in rect_common.list_pretrained("flow"))

    monkeypatch.setattr(gui_catalog.paths, "RECTIFIED_PRETRAINED_DIR", pre_dir)
    monkeypatch.setattr(gui_catalog.paths, "LOGS_DIR", tmp_path / "logs")
    assert any(p.endswith("flow_v2_contentvec_pretrain.pth") for p in gui_catalog.list_rectified_pretrained("flow"))
    assert any(p.endswith("flow_v3_contentvec_pretrain.pth") for p in gui_catalog.list_rectified_pretrained("flow"))

    # 4. core.run_rectified_flow_train_script auto-downloads missing v2 pretrain & nagi_stft vocoder
    dl_calls = []
    specs = []
    monkeypatch.setattr(
        core,
        "download_rectified_pretraineds",
        lambda flow_version=None, embedder=None, include_vocoder=True: dl_calls.append(
            (flow_version, embedder, include_vocoder)
        ),
    )
    monkeypatch.setattr(core, "_run_rectified_trainer", lambda script, spec: specs.append((script, spec)) or "ok")
    monkeypatch.setattr(catalog, "experiment_embedder", lambda _name: "contentvec_tta2x")
    monkeypatch.setattr(catalog, "default_flow_pretrain", lambda emb, flow_version="v2": "" if len(dl_calls) == 0 else str(v2_file))
    monkeypatch.setattr(rect_common, "VOCODER_DIR", str(tmp_path / "vocoders"))
    monkeypatch.setattr(rect_common, "load_run_config", lambda _name: {"data": {"sample_rate": 48000}})
    monkeypatch.setattr(rect_common, "default_pretrained", lambda kind, data=None: str(tmp_path / "vocoders" / catalog.RECTIFIED_DEFAULT_VOCODER))

    core.run_rectified_flow_train_script(
        model_name="demo",
        total_epochs=10,
        save_every=5,
        batch_size=4,
        pretrained_flow="auto",
        vocoder="",
        flow_version="v2",
    )
    assert dl_calls == [("v2", "contentvec_tta2x", False), (None, None, True)]
    assert specs[0][1]["pretrained_flow"] == str(v2_file)
    assert specs[0][1]["vocoder"].endswith("nagi_stft_48k_hop480_128bin_vocoder.pth")

    # 5. v3 auto-downloads and uses flow_v3_contentvec_pretrain.pth instead of v2
    dl_calls.clear()
    specs.clear()
    monkeypatch.setattr(
        catalog,
        "default_flow_pretrain",
        lambda emb, flow_version="v2": "" if len(dl_calls) == 0 else str(v3_file if flow_version == "v3" else v2_file),
    )
    core.run_rectified_flow_train_script(
        model_name="demo",
        total_epochs=10,
        save_every=5,
        batch_size=4,
        pretrained_flow="auto",
        vocoder="",
        flow_version="v3",
    )
    assert dl_calls == [("v3", "contentvec_tta2x", False), (None, None, True)]
    assert specs[0][1]["pretrained_flow"] == str(v3_file)

    # 6. download_rectified_pretraineds("v3", ...) targets flow_v3_contentvec_pretrain.pth
    seen_dl = []
    monkeypatch.setattr(pdl, "_download", lambda entries, desc: seen_dl.append((entries, desc)))
    pdl.download_rectified_pretraineds(flow_version="v3", embedder="contentvec_tta2x", include_vocoder=False)
    assert seen_dl == [([("rectified_flow_pretrains/", ["flow_v3_contentvec_pretrain.pth"])], "Downloading Rectified pretrained models")]
