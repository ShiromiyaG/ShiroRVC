"""Extract ContentVec (``vec768l12_tta2x`` / ``vec768l12``), F0, volume, and
diffusion mel features for a preprocessed so-vits-svc 4.1 experiment, reusing
Classic RVC's batched, length-bucketed, prefetched multi-GPU extraction
pipeline (``rvc.train.extract.extract``) with async disk writes and compact
single-clip tensor storage. Linear STFT spectrograms (``spec``) are computed
on-the-fly during training, matching Classic RVC (no ``.spec.pt`` on disk).

Usage: ``python rvc/sovits/extract.py <spec.json>``
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import random
import sys
import time
from collections import deque

sys.path.append(os.getcwd())

import librosa
import numpy as np
import soundfile as sf
import torch
import yaml

from rvc.lib.terminal import (
    DEFAULT_CPU_THREADS,
    error as print_error,
    info,
    progress_task,
    success,
    warning,
)
from rvc.lib.utils import extract_features as rvc_extract_features
from rvc.lib.utils import load_audio_16k, load_embedder_model
from rvc.sovits.common import (
    DEFAULT_SPEECH_ENCODER,
    ENCODER_DIMS,
    dataset_dir,
    default_nsf_hifigan_path,
    diffusion_config_path,
    gan_config_path,
    load_yaml_config,
    resolve_device,
)
from rvc.sovits.diffusion.vocoder import Vocoder
from rvc.sovits.encoders import _interpolate_f0
from rvc.sovits.utils import Volume_Extractor, get_hparams_from_file
from rvc.train.extract.extract import (
    FeatureInput,
    _lengths_for,
    _pending_groups,
    _prefetched,
    scan_lengths,
)

TAG = "[SOVITS-EXTRACT]"
_WRITE_QUEUE_MAX = 64


def _collect_wavs(root_dir: str) -> list[str]:
    wavs = []
    for root, _, files in os.walk(root_dir):
        for name in sorted(files):
            if name.lower().endswith(".wav") and not name.startswith("."):
                wavs.append(os.path.join(root, name))
    wavs.sort(key=os.path.getsize, reverse=True)
    return wavs


def _parse_devices(gpu: str) -> list[str]:
    g = str(gpu or "").strip()
    if not torch.cuda.is_available() or g in ("", "-"):
        return ["cpu"]
    ids = [part.strip() for part in g.replace(",", "-").split("-") if part.strip().isdigit()]
    return [f"cuda:{int(i)}" for i in ids] if ids else ["cpu"]


def _f0_100hz_to_sovits(
    f0_16k: np.ndarray,
    wav_path: str,
    sample_rate: int,
    hop_length: int,
    len_16k: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample 100 Hz F0 contour to so-vits's ``sample_rate / hop_length`` grid."""
    if len_16k is not None and len_16k > 0:
        frames_at_sr = int(round(len_16k * sample_rate / 16000.0))
    else:
        clip_info = sf.info(wav_path)
        frames_at_sr = int(round(clip_info.frames * sample_rate / clip_info.samplerate))
    p_len = max(1, frames_at_sr // hop_length)
    f0_16k = np.asarray(f0_16k, dtype=np.float32).reshape(-1)
    if len(f0_16k) == 0:
        return np.zeros(p_len, dtype=np.float32), np.zeros(p_len, dtype=np.float32)
    src_x = np.linspace(0.0, 1.0, len(f0_16k), dtype=np.float64)
    dst_x = np.linspace(0.0, 1.0, p_len, dtype=np.float64)
    voiced_src = (f0_16k > 0).astype(np.float32)
    f0_interp_src, _ = _interpolate_f0(f0_16k)
    f0_target = np.interp(dst_x, src_x, f0_interp_src).astype(np.float32)
    uv_target = (np.interp(dst_x, src_x, voiced_src) >= 0.5).astype(np.float32)
    return _interpolate_f0(f0_target * uv_target)


def _drain_writes(pending: deque, limit: int = 0) -> None:
    while len(pending) > limit:
        pending.popleft().result()


def _extract_f0_worker(
    files: list[tuple[str, str]],
    f0_method: str,
    device: str,
    threads: int,
    sample_rate: int,
    hop_length: int,
    lengths: dict | None,
    overwrite: bool,
) -> None:
    if device == "cpu":
        torch.set_num_threads(max(1, threads))
    fe = FeatureInput(f0_method=f0_method, device=device)
    batched = getattr(fe.model, "model", None)
    batched = batched if hasattr(batched, "infer_from_audio_batch") else None
    lengths_map = lengths or {}

    def write_f0(wav_path: str, out_path: str, contour: np.ndarray) -> None:
        f0, uv = _f0_100hz_to_sovits(contour, wav_path, sample_rate, hop_length, lengths_map.get(wav_path))
        np.save(out_path, np.asarray((f0, uv), dtype=object))

    done = (lambda _item: False) if overwrite else (lambda item: os.path.exists(item[1]))
    groups = _pending_groups(files, lengths, done)
    write_queue: deque = deque()

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as writer, progress_task(
        len(files), f"F0 {device}", leave=True
    ) as (progress, task_id):
        def submit_contour(wav_path: str, out_path: str, contour) -> None:
            write_queue.append(writer.submit(write_f0, wav_path, out_path, np.asarray(contour, dtype=np.float32)))
            _drain_writes(write_queue, _WRITE_QUEUE_MAX)

        def one(info_item, audio=None):
            wav_path, out_path = info_item
            if not overwrite and os.path.exists(out_path):
                return
            try:
                arr = load_audio_16k(wav_path) if audio is None else audio
                submit_contour(wav_path, out_path, fe.compute_f0(arr))
            except Exception as err:
                print_error(f"Could not extract F0 for {wav_path} on {device}: {err}", tag=TAG)

        for group, size, audio in _prefetched(groups, max(2, threads)):
            if batched is None or len(group) <= 1 or audio is None:
                for idx, item in enumerate(group):
                    one(item, None if audio is None else audio[idx])
            else:
                try:
                    contours = batched.infer_from_audio_batch(audio, thred=0.03)
                    for item, contour in zip(group, contours):
                        submit_contour(item[0], item[1], contour)
                except Exception as err:
                    print_error(f"F0 batch failed on {device} ({err}); retrying one by one.", tag=TAG)
                    for item in group:
                        one(item)
            progress.advance(task_id, size)
        _drain_writes(write_queue, 0)


def _extract_embed_worker(
    files: list[tuple[str, str]],
    speech_encoder: str,
    device: str,
    threads: int,
    feature_precision: str,
    lengths: dict | None,
    overwrite: bool,
) -> None:
    if speech_encoder == "vec768l12_tta2x":
        embedder_key, version, tta2x = "contentvec_tta2x", "v2", True
    elif speech_encoder == "vec768l12":
        embedder_key, version, tta2x = "contentvec", "v2", False
    elif speech_encoder == "vec256l9":
        embedder_key, version, tta2x = "contentvec", "v1", False
    else:
        raise ValueError(f"Unsupported speech encoder {speech_encoder!r}. Supported: vec768l12_tta2x, vec768l12.")

    save_dtype = torch.float16 if str(feature_precision).lower() == "fp16" else torch.float32
    model, do_normalize = load_embedder_model(embedder_key)
    model.tta2x = tta2x
    model = model.to(device).float().eval()
    if device == "cpu":
        torch.set_num_threads(max(1, threads))
    use_amp = str(device).startswith("cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    done = (lambda _item: False) if overwrite else (lambda item: os.path.exists(item[1]))
    groups = _pending_groups(files, lengths, done)
    write_queue: deque = deque()

    def write_tensor(wav_path: str, out_path: str, tensor_1ct: torch.Tensor) -> None:
        if torch.isfinite(tensor_1ct).all():
            # ``tensor_1ct`` already owns a standalone single-clip storage (cloned)
            # so torch.save never serialises the entire 16-clip batch buffer.
            torch.save(tensor_1ct, out_path)
        else:
            warning(f"{wav_path} produced NaN embeddings; skipping.", tag=TAG)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as writer, progress_task(
        len(files), f"Features {device}", leave=True
    ) as (progress, task_id):
        def submit_feat(wav_path: str, out_path: str, feat_1ct: torch.Tensor) -> None:
            standalone = feat_1ct.to(dtype=save_dtype).contiguous().clone()
            write_queue.append(writer.submit(write_tensor, wav_path, out_path, standalone))
            _drain_writes(write_queue, _WRITE_QUEUE_MAX)

        def one(item, audio=None):
            wav_path, out_path = item
            if not overwrite and os.path.exists(out_path):
                return
            arr = load_audio_16k(wav_path) if audio is None else audio
            feats = torch.from_numpy(arr).to(device).float().view(1, -1)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                out = rvc_extract_features(model, feats, version, do_normalize=do_normalize)
            submit_feat(wav_path, out_path, out.transpose(1, 2).to(dtype=save_dtype).cpu())

        def batch_run(group, audio):
            try:
                feats = torch.from_numpy(np.stack(audio)).to(device).float()
                with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                    out = rvc_extract_features(model, feats, version, do_normalize=do_normalize)
                out = out.transpose(1, 2).to(dtype=save_dtype).cpu()
            except Exception as err:
                print_error(f"Embedding batch failed on {device} ({err}); retrying one by one.", tag=TAG)
                for item in group:
                    one(item)
                return
            for idx, item in enumerate(group):
                submit_feat(item[0], item[1], out[idx : idx + 1])

        with torch.inference_mode():
            for group, size, audio in _prefetched(groups, max(2, threads)):
                if len(group) <= 1 or audio is None:
                    for idx, item in enumerate(group):
                        one(item, None if audio is None else audio[idx])
                else:
                    batch_run(group, audio)
                progress.advance(task_id, size)
        _drain_writes(write_queue, 0)


def _sync_encoder_in_configs(model_name: str, speech_encoder: str) -> None:
    """Persist an updated ``speech_encoder`` into ``config.json`` and ``diffusion/config.yaml``."""
    enc_dim = ENCODER_DIMS.get(speech_encoder, 768)
    gan_cfg_file = gan_config_path(model_name)
    if gan_cfg_file.is_file():
        data = json.loads(gan_cfg_file.read_text(encoding="utf-8"))
        if data.get("model", {}).get("speech_encoder") != speech_encoder:
            data["model"]["speech_encoder"] = speech_encoder
            data["model"]["ssl_dim"] = enc_dim
            data["model"]["gin_channels"] = enc_dim
            gan_cfg_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
    diff_cfg_file = diffusion_config_path(model_name)
    if diff_cfg_file.is_file():
        with open(diff_cfg_file, encoding="utf-8") as fh:
            ddata = yaml.safe_load(fh) or {}
        if ddata.get("data", {}).get("encoder") != speech_encoder:
            ddata.setdefault("data", {})["encoder"] = speech_encoder
            ddata["data"]["encoder_hop_size"] = 160 if speech_encoder == "vec768l12_tta2x" else 320
            ddata["data"]["encoder_out_channels"] = enc_dim
            with open(diff_cfg_file, "w", encoding="utf-8") as fh:
                yaml.safe_dump(ddata, fh, sort_keys=False)


def _extract_sovits_acoustic(
    wavs: list[str],
    hps,
    use_diff: bool,
    vol_embedding: bool,
    device: torch.device,
    mel_extractor: Vocoder | None,
    threads: int,
    overwrite: bool,
) -> None:
    """Extract so-vits-specific ``.vol.npy`` and diffusion mels on GPU with async I/O.

    Linear spectrograms (``.spec.pt``) are no longer written to disk: like Classic
    RVC, ``TextAudioSpeakerLoader`` computes them on-the-fly during GAN training.
    """
    if not use_diff and not vol_embedding:
        return

    sampling_rate = int(hps.data.sampling_rate)
    hop_length = int(hps.data.hop_length)
    volume_extractor = Volume_Extractor(hop_length)
    rng = random.Random(1234)

    def needs_work(filename: str) -> bool:
        if overwrite:
            return True
        if (use_diff or vol_embedding) and not os.path.exists(filename + ".vol.npy"):
            return True
        if use_diff and mel_extractor is not None:
            if not (
                os.path.exists(filename + ".mel.npy")
                and os.path.exists(filename + ".aug_mel.npy")
                and os.path.exists(filename + ".aug_vol.npy")
            ):
                return True
        return False

    pending = [w for w in wavs if needs_work(w)]
    if not pending:
        info("Volume and diffusion mels already extracted for every clip.", tag=TAG)
        return

    def read_wav(filename: str):
        wav, sr = sf.read(filename, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if sr != sampling_rate:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=sampling_rate).astype(np.float32)
        return filename, torch.from_numpy(wav).float().unsqueeze(0)

    def write_bundle(items: list[tuple[str, object]]) -> None:
        for path, data in items:
            np.save(path, data)

    workers = max(2, min(int(threads), 8))
    write_queue: deque = deque()
    with (
        concurrent.futures.ThreadPoolExecutor(max_workers=workers) as reader,
        concurrent.futures.ThreadPoolExecutor(max_workers=4) as writer,
        progress_task(len(pending), "Volume & Diffusion mels", leave=True) as (progress, task_id),
    ):
        queue = deque()
        it = iter(pending)

        def submit():
            fn = next(it, None)
            if fn is not None:
                queue.append(reader.submit(read_wav, fn))

        for _ in range(workers * 2):
            submit()

        with torch.no_grad():
            while queue:
                fut = queue.popleft()
                submit()
                filename, audio_norm = fut.result()
                audio_dev = audio_norm.to(device, non_blocking=True)
                to_write: list[tuple[str, object]] = []

                if use_diff or vol_embedding:
                    vol_path = filename + ".vol.npy"
                    if overwrite or not os.path.exists(vol_path):
                        vol = volume_extractor.extract(audio_dev)
                        to_write.append((vol_path, vol.cpu().numpy().astype(np.float32, copy=False)))

                if use_diff and mel_extractor is not None:
                    mel_path = filename + ".mel.npy"
                    if overwrite or not os.path.exists(mel_path):
                        mel = mel_extractor.extract(audio_dev, sampling_rate).squeeze(0).cpu().numpy()
                        to_write.append((mel_path, mel.astype(np.float16, copy=False)))

                    aug_mel_path = filename + ".aug_mel.npy"
                    aug_vol_path = filename + ".aug_vol.npy"
                    if overwrite or not os.path.exists(aug_mel_path) or not os.path.exists(aug_vol_path):
                        max_amp = float(torch.max(torch.abs(audio_dev)).item()) + 1e-5
                        max_shift = min(1.0, float(np.log10(1.0 / max_amp)))
                        log10_vol_shift = rng.uniform(-1.0, max_shift)
                        keyshift = rng.uniform(-5.0, 5.0)
                        shifted = audio_dev * (10.0**log10_vol_shift)
                        aug_mel = (
                            mel_extractor.extract(shifted, sampling_rate, keyshift=keyshift)
                            .squeeze(0)
                            .cpu()
                            .numpy()
                            .astype(np.float16, copy=False)
                        )
                        aug_vol = volume_extractor.extract(shifted).cpu().numpy().astype(np.float32, copy=False)
                        to_write.append((aug_mel_path, np.asarray((aug_mel, keyshift), dtype=object)))
                        to_write.append((aug_vol_path, aug_vol))

                if to_write:
                    write_queue.append(writer.submit(write_bundle, to_write))
                    _drain_writes(write_queue, _WRITE_QUEUE_MAX)

                progress.advance(task_id)
        _drain_writes(write_queue, 0)


def extract_features(
    model_name: str,
    f0_predictor: str = "rmvpe",
    speech_encoder: str = "",
    use_diff: bool = True,
    gpu: str = "0",
    cpu_threads: int = DEFAULT_CPU_THREADS,
    feature_precision: str = "fp32",
    vocoder_ckpt: str = "",
    overwrite: bool = False,
) -> int:
    """Extract all training features for ``model_name`` using RVC's batched pipeline."""
    cfg_path = gan_config_path(model_name)
    diff_cfg_path = diffusion_config_path(model_name)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing {cfg_path}; preprocess the dataset first.")

    if speech_encoder:
        _sync_encoder_in_configs(model_name, speech_encoder)

    hps = get_hparams_from_file(str(cfg_path))
    sampling_rate = int(hps.data.sampling_rate)
    hop_length = int(hps.data.hop_length)
    speech_encoder_name = str(speech_encoder or getattr(hps.model, "speech_encoder", DEFAULT_SPEECH_ENCODER))
    vol_embedding = bool(getattr(hps.model, "vol_embedding", False))

    wavs = _collect_wavs(str(dataset_dir(model_name)))
    if not wavs:
        raise FileNotFoundError(f"No preprocessed WAV files in {dataset_dir(model_name)}.")

    devices = _parse_devices(gpu)
    threads = max(1, int(cpu_threads))
    info(
        f"Extracting {len(wavs)} clip(s) on {', '.join(devices)} "
        f"(encoder={speech_encoder_name}, precision={feature_precision}, "
        f"f0={f0_predictor}, diffusion_mels={'on' if use_diff else 'off'}).",
        tag=TAG,
    )

    f0_items = [(w, w + ".f0.npy") for w in wavs]
    emb_items = [(w, w + ".soft.pt") for w in wavs]
    f0_pending = f0_items if overwrite else [it for it in f0_items if not os.path.exists(it[1])]
    emb_pending = emb_items if overwrite else [it for it in emb_items if not os.path.exists(it[1])]

    lengths = scan_lengths(sorted({it[0] for it in f0_pending + emb_pending})) if (f0_pending or emb_pending) else {}

    # Stage 1: Batched / multi-GPU F0 extraction (identical engine to Classic RVC)
    if f0_pending:
        if f0_predictor in ("swiftf0", "hybrid"):
            from rvc.lib.predictors.swiftf0 import ensure_swiftf0_model

            ensure_swiftf0_model(os.path.join("rvc", "models", "predictors", "swift.onnx"))
        elif f0_predictor == "hspe":
            from rvc.lib.predictors.hspe import ensure_hspe_model

            ensure_hspe_model(os.path.join("rvc", "models", "predictors", "hspe_offline.onnx"))
        t0 = time.time()
        if len(devices) == 1:
            _extract_f0_worker(
                f0_pending, f0_predictor, devices[0], threads, sampling_rate, hop_length, lengths, overwrite
            )
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=len(devices)) as pool:
                futs = [
                    pool.submit(
                        _extract_f0_worker,
                        f0_pending[i :: len(devices)],
                        f0_predictor,
                        devices[i],
                        max(1, threads // len(devices)),
                        sampling_rate,
                        hop_length,
                        _lengths_for(f0_pending[i :: len(devices)], lengths),
                        overwrite,
                    )
                    for i in range(len(devices))
                ]
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()
        success(f"Pitch extraction finished in {time.time() - t0:.2f}s.", tag=TAG)
    else:
        info("Pitch already extracted for every clip.", tag=TAG)

    # Stage 2: Batched / multi-GPU ContentVec (vec768l12 / vec768l12_tta2x) extraction
    if emb_pending:
        t0 = time.time()
        if len(devices) == 1:
            _extract_embed_worker(
                emb_pending, speech_encoder_name, devices[0], threads, feature_precision, lengths, overwrite
            )
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=len(devices)) as pool:
                futs = [
                    pool.submit(
                        _extract_embed_worker,
                        emb_pending[i :: len(devices)],
                        speech_encoder_name,
                        devices[i],
                        max(1, threads // len(devices)),
                        feature_precision,
                        _lengths_for(emb_pending[i :: len(devices)], lengths),
                        overwrite,
                    )
                    for i in range(len(devices))
                ]
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()
        success(f"Embedding extraction finished in {time.time() - t0:.2f}s.", tag=TAG)
    else:
        info("Content embeddings already extracted for every clip.", tag=TAG)

    # Stage 3: so-vits-specific spectrograms, volume, and Diffusion mels (GPU + async I/O)
    device = resolve_device(gpu)
    mel_extractor = None
    if use_diff:
        dconfig = load_yaml_config(diff_cfg_path) if diff_cfg_path.is_file() else None
        vtype = dconfig.vocoder.type if dconfig is not None else "nsf-hifigan"
        vckpt = vocoder_ckpt or (dconfig.vocoder.ckpt if dconfig is not None else default_nsf_hifigan_path())
        mel_extractor = Vocoder(vtype, vckpt, device=device)

    _extract_sovits_acoustic(
        wavs, hps, use_diff, vol_embedding, device, mel_extractor, threads, overwrite
    )
    success(f"Extracted features for {len(wavs)} clip(s) of {model_name}.", tag=TAG)
    return len(wavs)


def main(spec_path: str) -> None:
    with open(spec_path, encoding="utf-8") as fh:
        spec = json.load(fh)
    extract_features(**spec)


if __name__ == "__main__":
    main(sys.argv[1])
