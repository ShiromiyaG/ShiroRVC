"""Tests for Rectified Flow v2 while preserving v1 defaults and compatibility."""

import torch

from rvc.rectified.flow import Conditioning, RectifiedFlow, resize_speakers
from rvc.rectified.muon import muon_parameters
from rvc.rectified.train_flow import _apply_v2_defaults, freeze_voice


def _v1_flow(mean_flow=False):
    torch.manual_seed(0)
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
        backbone_args=dict(channels=32, layers=2, kernel_size=3, adaln=True),
        mean_flow=mean_flow,
    )


def _v2_flow(mean_flow=True):
    torch.manual_seed(0)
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
        mean_flow=mean_flow,
        version="v2",
        t_sampling="logit_normal",
        mel_delta_weight=0.25,
        content_bottleneck=12,
        content_dropout=0.05,
        prosody_deltas=True,
        relative_pitch=True,
        timbre_prototypes=6,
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


def test_v1_defaults_unchanged():
    model = _v1_flow()
    assert model.version == "v1"
    assert model.t_sampling == "uniform"
    assert model.mel_delta_weight == 0.0
    assert model.encoder.timbre_bank is None
    assert model.encoder.speaker_f0 is None
    assert model.encoder.content_down is None
    assert model.backbone.frame_cond is None
    assert model.backbone.attn_blocks is None


def test_v2_forward_backward_and_gradients():
    for mean_flow in (False, True):
        model = _v2_flow(mean_flow=mean_flow).train()
        inputs = _dummy_inputs(batch=4, frames=24)
        mel = torch.randn(4, model.channels, 24) * inputs.mask
        flow_loss, _, mean_losses = model(
            mel,
            inputs,
            speaker_dropout=0.1,
            tension_dropout=0.1,
            breathiness_dropout=0.1,
            mean_ratio=0.25 if mean_flow else 0.0,
            mean_guidance=2.0 if mean_flow else 1.0,
            alpha=0.5,
        )
        loss = flow_loss if mean_losses is None else 0.75 * flow_loss + 0.25 * mean_losses.objective
        assert torch.isfinite(loss)
        loss.backward()

        assert model.encoder.timbre_bank.weight.grad is not None
        assert model.encoder.speaker_f0.weight.grad is not None
        assert model.encoder.content_down[0].weight.grad is not None
        assert model.backbone.frame_cond.weight.grad is not None
        assert model.backbone.attn_blocks["1"].qkv.weight.grad is not None
        assert model.backbone.attn_blocks["3"].proj.weight.grad is not None


def test_v2_sampling_modes():
    model = _v2_flow(mean_flow=True).eval()
    inputs = _dummy_inputs(batch=1, frames=24)
    for kwargs in (
        dict(steps=1, cfg_scale=1.0),
        dict(steps=1, cfg_scale=2.0),
        dict(steps=3, cfg_scale=1.0, midpoint=True),
        dict(steps=2, cfg_scale=2.0, midpoint=True),
    ):
        out = model.sample(inputs, **kwargs)
        assert out.shape == (1, model.channels, 24)
        assert bool(torch.isfinite(out).all())


def test_v2_resize_speakers_and_freeze_voice():
    model = _v2_flow(mean_flow=True)
    chosen = muon_parameters(model)
    assert id(model.encoder.timbre_bank.weight) not in chosen
    assert id(model.encoder.speaker_f0.weight) not in chosen

    sd = model.state_dict()
    resized = resize_speakers(sd, speaker_count=1)
    assert resized["encoder.speaker.weight"].shape == (2, 8)
    assert resized["encoder.timbre_bank.weight"].shape == (2, 6 * 8)
    assert resized["encoder.speaker_f0.weight"].shape == (2, 1)
    assert torch.equal(resized["encoder.timbre_bank.weight"][-1], sd["encoder.timbre_bank.weight"][-1])
    assert torch.equal(resized["encoder.speaker_f0.weight"][-1], sd["encoder.speaker_f0.weight"][-1])

    frozen = freeze_voice(model)
    assert frozen > 0
    assert not model.backbone.frame_cond.weight.requires_grad
    assert not model.backbone.attn_blocks["1"].modulation.weight.requires_grad
    assert model.encoder.timbre_bank.weight.requires_grad


def test_apply_v2_defaults_respects_nyquist():
    settings = {"model": {"backbone_args": {"channels": 1024, "layers": 6}}}
    _apply_v2_defaults(settings, sample_rate=32000)
    assert settings["model"]["version"] == "v2"
    assert settings["model"]["ref_sample_rate"] == 48000
    assert settings["model"]["nyquist_hz"] == 16000.0
    assert len(settings["model"]["contrast_band_edges"]) == 8
    assert settings["mel_bin_norm"] is True
    assert settings["model"]["backbone_args"]["attn_layers"] == [1, 4]


def test_v2_multi_sr_channel_mask_and_48k_transfer():
    torch.manual_seed(0)
    common_kwargs = dict(
        n_mels=8,
        speaker_count=3,
        content_channels=16,
        hidden_channels=16,
        encoder_layers=1,
        speaker_channels=8,
        pitch_fourier=2,
        breathiness=True,
        tension=True,
        contrast_band_edges=[2000, 6000, 12000, 17000],
        backbone_args=dict(
            channels=32, layers=4, kernel_size=3, adaln=True,
            frame_adaln=True, attn_layers=(1, 3), attn_heads=4, time_scale=1.0,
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
    m48 = RectifiedFlow(ref_sample_rate=48000, nyquist_hz=24000.0, **common_kwargs)
    m32 = RectifiedFlow(ref_sample_rate=48000, nyquist_hz=16000.0, **common_kwargs)
    m32.load_state_dict(m48.state_dict())
    assert bool((m48.channel_mask == 1.0).all())
    assert bool((m32.channel_mask < 1.0).any())
    assert m32.channel_mask[-1, 0].item() == 0.0

    inputs = _dummy_inputs(batch=2, frames=16)
    mel = torch.randn(2, m32.channels, 16) * inputs.mask
    flow_loss, _, mean_losses = m32(mel, inputs, mean_ratio=0.5, mean_guidance=1.0, alpha=1.0)
    assert torch.isfinite(flow_loss) and torch.isfinite(mean_losses.objective)
