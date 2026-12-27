"""Unit tests for SwiftF0 predictor helpers and RMVPE + SwiftF0 hybrid fusion."""

import numpy as np

from gui.services import catalog
from rvc.lib import inference_presets
from rvc.lib.predictors.swiftf0 import SwiftF0Predictor, fuse_hybrid_pitch


def test_registered_in_ui_and_presets():
    for method in ("swiftf0", "hybrid"):
        assert method in catalog.F0_METHODS
        assert method in inference_presets.F0_METHODS


def test_fuse_hybrid_pitch_behaviors():
    # 0: agree, 1: >950 Hz SwiftF0 override, 2: confident RMVPE only, 3: single-model low-conf blip
    f0_r = np.array([220.0, 520.0, 180.0, 300.0], dtype=np.float32)
    v_r = np.array([0.8, 0.4, 0.6, 0.05], dtype=np.float32)
    f0_s = np.array([222.0, 1040.0, 0.0, 0.0], dtype=np.float32)
    v_s = np.array([0.8, 0.85, 0.0, 0.0], dtype=np.float32)

    fused, vuv = fuse_hybrid_pitch(f0_r, v_r, f0_s, v_s)
    assert 220.0 <= fused[0] <= 222.0
    assert np.isclose(fused[1], 1040.0)
    assert np.isclose(fused[2], 180.0)
    assert fused[3] == 0.0
    assert np.all((vuv >= 0.0) & (vuv <= 1.0))


def test_repair_subharmonics():
    pitch = np.array([440.0, 440.0, 220.0, 220.0, 440.0, 440.0], dtype=np.float64)
    conf = np.array([0.9, 0.9, 0.6, 0.6, 0.9, 0.9], dtype=np.float64)
    repaired = SwiftF0Predictor._repair_subharmonics(pitch, conf)
    assert np.allclose(repaired, 440.0)
