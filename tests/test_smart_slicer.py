"""Tests for the adaptive RMS-based 'Smart Automatic' audio cutter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from gui.services import catalog
from rvc.train.preprocess.preprocess import PreProcess
from rvc.train.preprocess.smart_slicer import smart_slice_spans

ROOT = Path(__file__).resolve().parent.parent


def _tone(seconds: float, sr: int, freq: float = 220.0, amp: float = 0.25) -> np.ndarray:
    t = np.arange(int(round(seconds * sr)), dtype=np.float32) / sr
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def test_smart_slicer_keeps_short_phrase_whole_with_zero_overlap():
    sr = 48000
    # 1.5 s leading silence + 5.0 s phrase + 1.5 s trailing silence -> 1 clean trimmed span, no cuts.
    audio = np.concatenate([
        np.zeros(int(1.5 * sr), dtype=np.float32),
        _tone(5.0, sr),
        np.zeros(int(1.5 * sr), dtype=np.float32),
    ])
    spans = smart_slice_spans(audio, sr)
    assert len(spans) == 1
    dur = (spans[0][1] - spans[0][0]) / sr
    assert 5.0 <= dur <= 6.0


def test_smart_slicer_cuts_long_phrase_at_valley_without_overlap():
    sr = 48000
    # 5.5 s tone + 0.12 s quiet breath (-30 dB dip, shorter than min_sil_ms=300ms so same voiced run) + 5.0 s tone = 10.62 s.
    audio = np.concatenate([
        _tone(5.5, sr, amp=0.3),
        _tone(0.12, sr, amp=0.005),
        _tone(5.0, sr, amp=0.3),
    ])
    spans = smart_slice_spans(audio, sr)
    assert len(spans) == 2
    # Exact zero overlap at the internal breath valley!
    assert spans[0][1] == spans[1][0]
    cut_sec = spans[0][1] / sr
    assert 5.35 <= cut_sec <= 5.75
    for s, e in spans:
        assert (e - s) / sr <= 8.0


def test_smart_slicer_uses_balanced_overlap_only_on_uninterrupted_long_voice():
    sr = 48000
    # 12.0 s of uninterrupted constant-level sustained voice -> balanced 2 pieces WITH ~0.3 s overlap.
    audio = _tone(12.0, sr, amp=0.3)
    spans = smart_slice_spans(audio, sr)
    assert len(spans) == 2
    overlap_sec = (spans[0][1] - spans[1][0]) / sr
    assert 0.25 <= overlap_sec <= 0.35
    durs = [(e - s) / sr for s, e in spans]
    assert all(4.5 <= d <= 8.0 for d in durs)
    assert abs(durs[0] - durs[1]) < 0.5


def test_smart_slicer_drops_pure_silence():
    sr = 48000
    assert smart_slice_spans(np.zeros(sr * 3, dtype=np.float32), sr) == []


def test_smart_automatic_preprocess_end_to_end_without_vad(tmp_path):
    sr = 48000
    src = tmp_path / "source.wav"
    exp = tmp_path / "exp"
    exp.mkdir()
    audio = np.concatenate([
        np.zeros(int(0.8 * sr), dtype=np.float32),
        _tone(4.5, sr, amp=0.3),
        np.zeros(int(0.8 * sr), dtype=np.float32),
        _tone(4.0, sr, amp=0.3),
        np.zeros(int(0.8 * sr), dtype=np.float32),
    ])
    sf.write(src, audio, sr)

    pp = PreProcess(sr, str(exp))
    pp.process_audio(
        path=str(src),
        idx0=0,
        sid=0,
        cut_preprocess="Smart Automatic",
        process_effects=False,
        noise_reduction=False,
        reduction_strength=0.0,
        chunk_len=3.0,
        overlap_len=0.3,
        loading_resampling="librosa",
        dataset_format="FLAC16",
    )
    out_files = sorted((exp / "sliced_audios").glob("*.flac"))
    assert len(out_files) == 2
    for f in out_files:
        info = sf.info(str(f))
        assert info.subtype == "PCM_16"
        assert 4.0 <= info.frames / sr <= 5.5


def test_smart_automatic_wired_across_interfaces():
    assert "Smart Automatic" in catalog.CUT_PREPROCESS
    for rel in (
        "tabs/train/train.py",
        "tabs/rectified/rectified.py",
        "tabs/sovits/sovits.py",
        "rvc/cli_options.py",
    ):
        assert "Smart Automatic" in (ROOT / rel).read_text(encoding="utf-8"), f"Missing in {rel}"
