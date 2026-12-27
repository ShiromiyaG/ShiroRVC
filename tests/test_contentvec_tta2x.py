"""Unit tests for the ported ``contentvec_tta2x`` embedder (100 Hz, 2x TTA)."""

from __future__ import annotations

import types
import numpy as np
import pytest
import soundfile as sf
import torch
import torch.nn.functional as F


class _FakeHubert:
    """Lightweight stand-in with HuBERT's 400-sample receptive field and 320-sample stride."""

    def __init__(self, hidden_dim: int = 8, tta2x: bool = True):
        self.hidden_dim = hidden_dim
        self.tta2x = tta2x
        torch.manual_seed(0)
        self.conv = torch.nn.Conv1d(1, hidden_dim, kernel_size=400, stride=320)

    def __call__(self, input_values, output_hidden_states=False, return_dict=True):
        out = self.conv(input_values.unsqueeze(1)).transpose(1, 2)
        return types.SimpleNamespace(last_hidden_state=out, hidden_states=[out] * 10)


def _ddsp_tta2x_reference(model, audio):
    """Exact port of DDSP-SVC's ``Audio2ContentVec768L12TTA2X.__call__``."""
    with torch.no_grad():
        feats = model(audio).last_hidden_state
        audio = F.pad(audio, (160, 0))
        feats2 = model(audio).last_hidden_state
        n = feats2.shape[1] - feats.shape[1]
        if n > 0:
            feats = F.pad(feats, (0, 0, 0, 1))
        feats_tta = torch.cat((feats2, feats), dim=2).reshape(
            feats.shape[0], -1, feats.shape[-1]
        )
        feats_tta = feats_tta[:, 1:, :]
        if n > 0:
            feats_tta = feats_tta[:, :-1, :]
    return feats_tta


@pytest.mark.parametrize("length", [400, 560, 720, 16000 - 160, 16000])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_extract_features_tta2x_parity_and_frame_count(length, batch_size):
    from rvc.lib.utils import extract_features

    model = _FakeHubert(hidden_dim=8, tta2x=True)
    source = torch.randn(batch_size, length)

    expected = _ddsp_tta2x_reference(model, source)
    actual = extract_features(model, source, "v2", do_normalize=False)

    expected_frames = (length - 400) // 160 + 1
    assert actual.shape == (batch_size, expected_frames, 8)
    assert torch.allclose(actual, expected, atol=1e-6)


def test_extract_features_tta2x_normalizes_before_shift():
    from rvc.lib.utils import extract_features

    model = _FakeHubert(hidden_dim=8, tta2x=True)
    source = torch.randn(2, 16000) * torch.tensor([[0.1], [5.0]])

    normed = F.layer_norm(source, source.shape[-1:])
    expected = _ddsp_tta2x_reference(model, normed)
    actual = extract_features(model, source, "v2", do_normalize=True)

    assert torch.allclose(actual, expected, atol=1e-6)


def test_upsample_content_factor_one_is_noop():
    from rvc.lib.algorithm.commons import upsample_content

    x_2d = torch.randn(10, 16)
    x_3d = torch.randn(2, 10, 16)

    assert upsample_content(x_2d, "nearest", factor=1) is x_2d
    assert upsample_content(x_2d, "linear", factor=1) is x_2d
    assert upsample_content(x_3d, "nearest", factor=1) is x_3d
    assert upsample_content(x_2d, "nearest", factor=2).shape == (20, 16)
    assert upsample_content(x_3d, "linear", factor=2).shape == (2, 20, 16)


def test_catalog_helpers_and_pretrain_compatibility(tmp_path):
    from rvc.lib.catalog import (
        RECTIFIED_FLOW_PRETRAINS,
        embedder_family,
        embedder_hop_16k,
        embedder_upsample_factor,
    )
    from rvc.rectified.common import check_pretrain_embedder

    assert RECTIFIED_FLOW_PRETRAINS["contentvec_tta2x"] == "pretrain_flow_contentvec.pth"
    assert embedder_upsample_factor("contentvec_tta2x") == 1
    assert embedder_upsample_factor("contentvec") == 2
    assert embedder_upsample_factor("spin_v2") == 2
    assert embedder_hop_16k("contentvec_tta2x") == 160
    assert embedder_hop_16k("contentvec") == 320
    assert embedder_family("contentvec_tta2x") == "contentvec"
    assert embedder_family("contentvec") == "contentvec"
    assert embedder_family("spin_v2") == "spin_v2"

    cv_pretrain = tmp_path / "cv.pth"
    torch.save({"embedder_model": "contentvec"}, cv_pretrain)
    check_pretrain_embedder(str(cv_pretrain), "contentvec_tta2x")

    spin_pretrain = tmp_path / "spin.pth"
    torch.save({"embedder_model": "spin_v2"}, spin_pretrain)
    with pytest.raises(ValueError, match="spin_v2"):
        check_pretrain_embedder(str(spin_pretrain), "contentvec_tta2x")


def test_rectified_converter_content_chunked_tta2x_matches_unchunked(monkeypatch):
    from rvc.lib.utils import extract_features
    from rvc.rectified import infer as rectified_infer

    monkeypatch.setattr(rectified_infer, "EMBEDDER_CHUNK", 10)

    converter = object.__new__(rectified_infer.RectifiedConverter)
    converter.embedder = _FakeHubert(hidden_dim=8, tta2x=True)
    converter.embedder_name = "contentvec_tta2x"
    converter.embedder_normalize = False

    source = torch.randn(1, 16000)
    unchunked = extract_features(converter.embedder, source, "v2", do_normalize=False)
    chunked = converter._content(source, context_seconds=0.1)

    assert chunked.shape == unchunked.shape
    assert torch.allclose(chunked, unchunked, atol=1e-6)


def test_extract_index_frame_energy_mask_100hz(tmp_path):
    from rvc.train.process.extract_index import _frame_energy_mask

    sr = 16000
    # 0.5 s silence followed by 0.5 s loud sine -> 100 frames at hop 160
    audio = np.concatenate([
        np.zeros(sr // 2, dtype=np.float32),
        0.5 * np.sin(2 * np.pi * 440 * np.arange(sr // 2) / sr).astype(np.float32),
    ])
    wav = tmp_path / "clip.wav"
    sf.write(wav, audio, sr)

    mask = _frame_energy_mask(str(wav), frames=100, feature_hop_16k=160)
    assert mask is not None
    assert mask.shape == (100,)
    assert not mask[:50].any()
    assert mask[50:].all()
