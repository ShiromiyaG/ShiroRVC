"""Unit and integration tests for HSPE (offline flagship) pitch predictor in ShiroRVC."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from gui.services import catalog
from rvc.cli_options import EXTRACT_OWN, INFER_DEFAULTS, RECTIFIED_INFER_OWN, inference_options
from rvc.lib import inference_presets
from rvc.lib.extras import prerequisites_download
from rvc.lib.predictors import hspe as hspe_mod
from rvc.sovits import common as sovits_common

ROOT = Path(__file__).resolve().parent.parent
HSPE_WEIGHTS = ROOT / "rvc" / "models" / "predictors" / "hspe_offline.onnx"


def test_registered_everywhere():
    assert "hspe" in catalog.F0_METHODS
    assert "hspe" in inference_presets.F0_METHODS
    assert "hspe" in sovits_common.F0_PREDICTORS
    assert "hspe_fast" not in catalog.F0_METHODS

    # Prerequisites download includes hspe_offline.onnx (and not hspe_fast.onnx)
    downloaded_files = [
        (folder, fname, entry[2] if len(entry) > 2 else prerequisites_download.url_base)
        for entry in prerequisites_download.models_list
        for folder, files in [(entry[0], entry[1])]
        for fname in files
    ]
    assert ("predictors/", "hspe_offline.onnx", prerequisites_download.HSPE_BASE) in downloaded_files
    assert all("hspe_fast" not in fname for _, fname, _ in downloaded_files)

    # CLI click choices include hspe for infer, extract, and rectified_infer
    def _dummy(**_kwargs):
        pass

    for group in (inference_options(INFER_DEFAULTS), EXTRACT_OWN, RECTIFIED_INFER_OWN):
        fn = _dummy
        for opt in reversed(group):
            fn = opt(fn)
        f0_param = next(p for p in fn.__click_params__ if p.name == "f0_method")
        assert "hspe" in f0_param.type.choices


def _sine_440(seconds: float = 0.6, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    return (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)


@pytest.mark.skipif(not HSPE_WEIGHTS.is_file(), reason="hspe_offline.onnx not downloaded")
def test_hspe_offline_end_to_end(monkeypatch):
    monkeypatch.chdir(ROOT)
    wav16k = _sine_440(0.6, 16000)
    n_frames = len(wav16k) // 160

    # 1. Direct HSPEPredictor & HSPE wrapper (verify non-causal offline model)
    pred = hspe_mod.HSPEPredictor(str(HSPE_WEIGHTS), device="cpu")
    meta = pred.session.get_modelmeta().custom_metadata_map or {}
    assert meta.get("causal", "False").lower() == "false"

    f0, conf = pred.infer_100hz(wav16k, n_frames=n_frames, f0_min=50.0, f0_max=2000.0)
    assert f0.shape == (n_frames,) and conf.shape == (n_frames,)
    mid = f0[10:-10]
    assert np.all(mid > 0)
    assert abs(float(np.median(mid)) - 440.0) < 5.0

    # Silence returns zeros
    sil_f0, sil_conf = pred.infer_100hz(np.zeros(8000, dtype=np.float32), n_frames=50)
    assert np.all(sil_f0 == 0.0) and np.all(sil_conf == 0.0)

    # 2. Classic RVC & Rectified extraction (FeatureInput)
    from rvc.train.extract.extract import FeatureInput

    fe = FeatureInput(f0_method="hspe", device="cpu")
    ext_f0 = fe.compute_f0(wav16k)
    assert abs(float(np.median(ext_f0[10:-10])) - 440.0) < 5.0

    # 3. Classic RVC & Rectified inference (Pipeline.get_f0)
    from rvc.configs.config import Config
    from rvc.infer.pipeline import Pipeline

    cfg = Config()
    cfg.device = "cpu"
    pipe = Pipeline(48000, cfg)
    f0_coarse, f0_cont = pipe.get_f0(wav16k, n_frames, f0_method="hspe", pitch=0)
    assert f0_coarse.shape == (n_frames,) and f0_cont.shape == (n_frames,)
    assert abs(float(np.median(f0_cont[10:-10])) - 440.0) < 5.0

    # 4. so-vits-svc 4.1 extraction & inference (ShiroF0Predictor)
    from rvc.sovits.encoders import get_f0_predictor

    wav44k = _sine_440(0.6, 44100)
    sovits_pred = get_f0_predictor("hspe", hop_length=512, sampling_rate=44100, device="cpu")
    sv_f0, sv_uv = sovits_pred.compute_f0_uv(wav44k)
    assert sv_f0.shape == sv_uv.shape
    assert np.mean(sv_uv[5:-5]) > 0.9
    assert abs(float(np.median(sv_f0[5:-5])) - 440.0) < 5.0
