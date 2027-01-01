"""Preprocess a dataset for so-vits-svc 4.1 using Classic RVC's preprocessing
pipeline (FireRedVAD / Automatic / Simple / Skip cutting, zero-phase 48 Hz
high-pass, noise reduction, and recording-scope peak/LUFS loudness normalization),
then arrange the 44.1 kHz slices into so-vits-svc's ``dataset/44k/<spk>/``
layout and write ``filelists/{train,val}.txt``, ``config.json``, and
``diffusion/config.yaml``.

Usage: ``python rvc/sovits/preprocess.py <spec.json>``
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
from pathlib import Path
from random import Random

sys.path.append(os.getcwd())

import soundfile as sf
import yaml

from rvc.lib.catalog import is_audio_file
from rvc.lib.terminal import DEFAULT_CPU_THREADS, info, success, warning
from rvc.sovits.common import (
    DEFAULT_SAMPLE_RATE,
    DEFAULT_SPEECH_ENCODER,
    ENCODER_DIMS,
    TEMPLATE_DIR,
    dataset_dir,
    default_nsf_hifigan_path,
    diffusion_config_path,
    diffusion_dir,
    experiment_dir,
    filelists_dir,
    gan_config_path,
)

TAG = "[SOVITS-PREPROCESS]"
MIN_CLIP_SECONDS = 0.35


def _discover_speakers(dataset_path: str, model_name: str) -> tuple[bool, list[tuple[int, str, Path]]]:
    """Inspect ``dataset_path`` and return ``(single_pass_compatible, [(sid, name, dir_path), ...])``.

    Classic RVC's ``preprocess_training_set`` accepts flat single-speaker folders,
    a single speaker subfolder, or multi-speaker subfolders prefixed with
    contiguous integers (``0_alice``, ``1_bob``, ...). For upstream so-vits-svc
    datasets whose multi-speaker subfolders are plain names (``alice/``, ``bob/``),
    we run ``preprocess_training_set`` once per speaker folder so every RVC
    cutting and normalization stage still runs identically.
    """
    root = Path(dataset_path)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {dataset_path}")

    root_files = [p for p in root.iterdir() if p.is_file() and is_audio_file(p.name)]
    subdirs = []
    for sub in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        if any(p.is_file() and is_audio_file(p.name) for p in sub.rglob("*")):
            subdirs.append(sub)

    if not root_files and not subdirs:
        raise ValueError(f"No audio files found in {dataset_path}.")

    # Flat single-speaker folder
    if root_files and not subdirs:
        return True, [(0, model_name, root)]

    # Single speaker subfolder (e.g. dataset/alice/*.wav)
    if len(subdirs) == 1 and not root_files:
        name = re.sub(r"^\d+_", "", subdirs[0].name) or subdirs[0].name
        return True, [(0, name, subdirs[0])]

    # Multi-speaker: check if folders already follow Classic RVC's contiguous 0_, 1_, ... scheme
    entries: list[tuple[int, str, Path]] = []
    numeric_ok = True
    sids_seen: set[int] = set()
    if root_files:
        entries.append((0, model_name, root))
        sids_seen.add(0)
    for sub in subdirs:
        parts = sub.name.split("_", 1)
        if parts[0].isdigit():
            sid = int(parts[0])
            sids_seen.add(sid)
            spk_name = parts[1] if len(parts) > 1 and parts[1] else sub.name
            entries.append((sid, spk_name, sub))
        else:
            numeric_ok = False
            entries.append((len(entries), sub.name, sub))

    if numeric_ok and sids_seen == set(range(len(entries))):
        entries.sort(key=lambda item: item[0])
        return True, entries

    # Plain named multi-speaker subfolders (so-vits style): assign deterministic sorted IDs
    plain_entries = [(idx, sub.name, sub) for idx, sub in enumerate(subdirs)]
    if root_files:
        plain_entries.insert(0, (0, model_name, root))
        plain_entries = [(idx, name, path) for idx, (_, name, path) in enumerate(plain_entries)]
    return False, plain_entries


def _move_slices_for_speaker(sliced_dir: Path, out_spk_dir: Path, sid_filter: int | None, sample_rate: int) -> list[str]:
    """Move preprocessed WAV slices from ``sliced_dir`` into ``out_spk_dir`` as compact PCM_16 WAV."""
    os.makedirs(out_spk_dir, exist_ok=True)
    min_samples = int(MIN_CLIP_SECONDS * sample_rate)
    written: list[str] = []
    for wav_path in sorted(sliced_dir.glob("*.wav")):
        if sid_filter is not None:
            prefix = wav_path.stem.split("_", 1)[0]
            if not prefix.isdigit() or int(prefix) != sid_filter:
                continue
        try:
            data, sr = sf.read(str(wav_path), dtype="float32")
            if data.shape[0] < min_samples:
                wav_path.unlink(missing_ok=True)
                continue
            dst = out_spk_dir / wav_path.name
            sf.write(str(dst), data.clip(-1.0, 1.0), sr, subtype="PCM_16")
            wav_path.unlink(missing_ok=True)
        except Exception:
            continue
        written.append(str(dst).replace("\\", "/"))
    return written


def preprocess_dataset(
    model_name: str,
    dataset_path: str,
    speech_encoder: str = DEFAULT_SPEECH_ENCODER,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    cut_preprocess: str = "Smart Automatic",
    process_effects: bool = True,
    noise_reduction: bool = False,
    clean_strength: float = 0.5,
    chunk_len: float = 3.0,
    overlap_len: float = 0.36,
    normalization_mode: str = "pre_peak_rvc",
    rms_norm_db: float = -16.0,
    loading_resampling: str = "ffmpeg",
    cpu_threads: int = DEFAULT_CPU_THREADS,
    vol_aug: bool = False,
    tiny: bool = False,
    vocoder_ckpt: str = "",
) -> dict:
    """Run Classic RVC preprocessing at 44.1 kHz and emit so-vits-svc 4.1 configs."""
    from rvc.train.preprocess.preprocess import preprocess_training_set

    exp_dir = experiment_dir(model_name)
    out_data = dataset_dir(model_name)
    flist_dir = filelists_dir(model_name)
    diff_dir = diffusion_dir(model_name)

    if out_data.is_dir():
        shutil.rmtree(out_data)
    os.makedirs(out_data, exist_ok=True)
    os.makedirs(flist_dir, exist_ok=True)
    os.makedirs(diff_dir, exist_ok=True)

    single_pass, speakers = _discover_speakers(dataset_path, model_name)
    info(
        f"Preprocessing {len(speakers)} speaker(s) with RVC pipeline "
        f"(cut={cut_preprocess}, norm={normalization_mode}, sr={sample_rate}) -> {out_data}",
        tag=TAG,
    )

    all_written_by_spk: dict[str, list[str]] = {}
    if single_pass:
        preprocess_training_set(
            input_root=str(dataset_path),
            sr=int(sample_rate),
            num_processes=max(1, int(cpu_threads)),
            exp_dir=str(exp_dir),
            cut_preprocess=str(cut_preprocess),
            process_effects=bool(process_effects),
            noise_reduction=bool(noise_reduction),
            reduction_strength=float(clean_strength),
            chunk_len=float(chunk_len),
            overlap_len=float(overlap_len),
            normalization_mode=str(normalization_mode),
            loading_resampling=str(loading_resampling),
            dataset_format="WAV",
            rms_norm_db=float(rms_norm_db),
        )
        sliced_dir = exp_dir / "sliced_audios"
        for sid, spk_name, _spk_path in speakers:
            all_written_by_spk[spk_name] = _move_slices_for_speaker(
                sliced_dir, out_data / spk_name, sid_filter=sid if len(speakers) > 1 else None, sample_rate=int(sample_rate)
            )
        if sliced_dir.is_dir():
            shutil.rmtree(sliced_dir, ignore_errors=True)
    else:
        for _sid, spk_name, spk_path in speakers:
            staging = exp_dir / "_staging_preprocess"
            os.makedirs(staging, exist_ok=True)
            try:
                preprocess_training_set(
                    input_root=str(spk_path),
                    sr=int(sample_rate),
                    num_processes=max(1, int(cpu_threads)),
                    exp_dir=str(staging),
                    cut_preprocess=str(cut_preprocess),
                    process_effects=bool(process_effects),
                    noise_reduction=bool(noise_reduction),
                    reduction_strength=float(clean_strength),
                    chunk_len=float(chunk_len),
                    overlap_len=float(overlap_len),
                    normalization_mode=str(normalization_mode),
                    loading_resampling=str(loading_resampling),
                    dataset_format="WAV",
                    rms_norm_db=float(rms_norm_db),
                )
                all_written_by_spk[spk_name] = _move_slices_for_speaker(
                    staging / "sliced_audios", out_data / spk_name, sid_filter=None, sample_rate=int(sample_rate)
                )
            finally:
                shutil.rmtree(staging, ignore_errors=True)

    rng = Random(1234)
    spk_dict: dict[str, int] = {}
    train_files: list[str] = []
    val_files: list[str] = []
    for spk, wavs in sorted(all_written_by_spk.items()):
        wavs = sorted(wavs)
        if not wavs:
            warning(f"Speaker {spk!r} has no valid clips after preprocessing.", tag=TAG)
            continue
        spk_dict[spk] = len(spk_dict)
        rng.shuffle(wavs)
        if len(wavs) <= 2:
            train_files.extend(wavs)
            val_files.extend(wavs[:1])
        else:
            n_val = min(2, max(1, len(wavs) // 10))
            val_files.extend(wavs[:n_val])
            train_files.extend(wavs[n_val:])

    if not train_files:
        raise ValueError("No valid audio clips (>= 0.35s) were produced during preprocessing.")

    rng.shuffle(train_files)
    rng.shuffle(val_files)

    train_list = (flist_dir / "train.txt").resolve()
    val_list = (flist_dir / "val.txt").resolve()
    train_list.write_text("\n".join(train_files) + "\n", encoding="utf-8")
    val_list.write_text("\n".join(val_files) + "\n", encoding="utf-8")

    template_name = "config_tiny_template.json" if tiny else "config_template.json"
    with open(TEMPLATE_DIR / template_name, encoding="utf-8") as fh:
        gan_cfg = json.load(fh)
    with open(TEMPLATE_DIR / "diffusion_template.yaml", encoding="utf-8") as fh:
        diff_cfg = yaml.safe_load(fh)

    enc_dim = ENCODER_DIMS.get(speech_encoder, 768)
    n_spk = len(spk_dict)

    gan_cfg["spk"] = spk_dict
    gan_cfg["data"]["training_files"] = str(train_list).replace("\\", "/")
    gan_cfg["data"]["validation_files"] = str(val_list).replace("\\", "/")
    gan_cfg["data"]["sampling_rate"] = int(sample_rate)
    gan_cfg["model"]["n_speakers"] = max(1, n_spk)
    gan_cfg["model"]["speech_encoder"] = speech_encoder
    gan_cfg["model"]["ssl_dim"] = enc_dim
    gan_cfg["model"]["gin_channels"] = enc_dim
    gan_cfg["model"]["filter_channels"] = 512 if tiny else (enc_dim if enc_dim >= 768 else 768)
    gan_cfg["train"]["vol_aug"] = bool(vol_aug)
    gan_cfg["model"]["vol_embedding"] = bool(vol_aug)

    diff_cfg["spk"] = spk_dict
    diff_cfg["data"]["training_files"] = str(train_list).replace("\\", "/")
    diff_cfg["data"]["validation_files"] = str(val_list).replace("\\", "/")
    diff_cfg["data"]["sampling_rate"] = int(sample_rate)
    diff_cfg["data"]["encoder"] = speech_encoder
    diff_cfg["data"]["encoder_hop_size"] = 160 if speech_encoder == "vec768l12_tta2x" else 320
    diff_cfg["data"]["encoder_out_channels"] = enc_dim
    diff_cfg["model"]["n_spk"] = max(1, n_spk)
    diff_cfg["env"]["expdir"] = str(diff_dir).replace("\\", "/")
    diff_cfg["vocoder"]["ckpt"] = (vocoder_ckpt or default_nsf_hifigan_path()).replace("\\", "/")

    gan_cfg_file = gan_config_path(model_name)
    diff_cfg_file = diffusion_config_path(model_name)
    gan_cfg_file.write_text(json.dumps(gan_cfg, indent=2), encoding="utf-8")
    with open(diff_cfg_file, "w", encoding="utf-8") as fh:
        yaml.safe_dump(diff_cfg, fh, sort_keys=False)

    success(
        f"Preprocessed {len(train_files)} train / {len(val_files)} val clips "
        f"({len(spk_dict)} speaker(s), encoder={speech_encoder}).",
        tag=TAG,
    )
    return {
        "train_count": len(train_files),
        "val_count": len(val_files),
        "speakers": spk_dict,
        "gan_config": str(gan_cfg_file),
        "diffusion_config": str(diff_cfg_file),
    }


def main(spec_path: str) -> None:
    with open(spec_path, encoding="utf-8") as fh:
        spec = json.load(fh)
    preprocess_dataset(**spec)


if __name__ == "__main__":
    main(sys.argv[1])
