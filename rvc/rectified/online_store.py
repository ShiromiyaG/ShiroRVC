"""Lightweight on-the-fly storage layers for rectified-flow training:

1. **Clip-lengths index** (``lengths.npy``): header-only scan of clip durations
   (~4 bytes/clip) so ``BucketBatchSampler`` works without ``feature_cache``.
2. **Pre-extracted 1D curves** (``curves_*.bin`` + ``curves_index.npz``):
   ``(energy, breathiness, tension)`` at ``FEATURE_RATE`` (100 Hz) in FP16
   (~600 B/s, ~1.6 GB for 756 h), independent of ``key_shift`` and resampled
   linearly for ``time_stretch``. Built once in batched GPU/CPU passes.
3. **Packed binary shards** (``shards/{audio,content,f0}_*.bin`` +
   ``shards/manifest.npz``): sequential ~1 GB memmap shards holding verbatim
   audio bytes, contiguous content features, and F0 arrays so random I/O over
   hundreds of thousands of small files becomes a handful of memmaps.
4. **``OnlineFlowDataset``**: reads cropped segments (using shards, curves, and
   partial audio decoding when available) and returns ``RawFlowItem``s for
   ``OnlineFlowFeaturizer``.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

from rvc.lib.algorithm.commons import upsample_content
from rvc.lib.algorithm.energy import frame_energy
from rvc.lib.audio_io import audio_info, open_audio_sf, read_audio_raw_bytes, read_audio_sf
from rvc.lib.catalog import embedder_upsample_factor
from rvc.lib.feature_io import (
    dequantize_feature_array,
    f0_shape_and_dtype,
    feature_shape_and_dtype,
    find_scale_for_feature,
    load_f0_npy,
    load_feature_raw,
    open_f0_mmap,
    open_feature_mmap,
    quantize_per_channel_int8,
)
from rvc.lib.paths import LOGS_DIR
from rvc.lib.terminal import info, progress_task
from rvc.rectified.aperiodicity import aperiodicity_and_tension
from rvc.rectified.common import (
    FEATURE_RATE,
    TENSION_SMOOTH_SECONDS,
    RectifiedDataset,
    embedder_of,
    mel_frames,
    reflect_crop_audio,
    smooth_curve,
)
from rvc.rectified.online_features import (
    RawFlowItem,
    curve_margin_samples,
    stft_margin_samples,
)

TAG = "[ONLINE]"
STORE_VERSION = 1
DEFAULT_SHARD_BYTES = 1024 * 1024 * 1024  # 1 GiB per shard file


def _npy_shape_and_dtype(path: str) -> tuple[tuple[int, ...], np.dtype]:
    """Read an ``.npy`` file's shape and dtype from its header only."""
    with open(path, "rb") as handle:
        version = np.lib.format.read_magic(handle)
        if version == (1, 0):
            shape, _, dtype = np.lib.format.read_array_header_1_0(handle)
        elif version == (2, 0):
            shape, _, dtype = np.lib.format.read_array_header_2_0(handle)
        else:
            shape, _, dtype = np.lib.format._read_array_header(handle, version)
    return tuple(int(d) for d in shape), dtype


def online_folder(name: str, config: dict, entries, content_upsample: int | None = None) -> str:
    """Folder under ``logs/<name>/flow_online/<fingerprint>`` keyed by clip list
    and sample rate / hop (independent of augmentation, mel layout, or seed)."""
    upsample = int(content_upsample if content_upsample is not None else embedder_upsample_factor(embedder_of(name)))
    recipe = {
        "version": STORE_VERSION,
        "sample_rate": int(config["data"]["sample_rate"]),
        "hop_length": int(config["data"]["hop_length"]),
        "content_upsample": upsample,
        "clips": hashlib.sha256("\n".join(f"{e[0]}|{e[4]}" for e in entries).encode()).hexdigest(),
    }
    fingerprint = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:16]
    return os.path.join(LOGS_DIR, name, "flow_online", fingerprint)


# ---------------------------------------------------------------------------
# 1. Cacheless clip-lengths index (for BucketBatchSampler without feature_cache)
# ---------------------------------------------------------------------------

def _clip_length_header(entry, sample_rate: int, hop: int, content_upsample: int) -> int:
    wav_path, content_path, _, f0_path, _ = entry
    wav_frames, wav_sr = audio_info(wav_path)
    if wav_sr != sample_rate:
        raise ValueError(
            f"{wav_path} is {wav_sr} Hz; the rectified models train at "
            f"{sample_rate} Hz. Preprocess the dataset at that rate."
        )
    content_shape, _ = feature_shape_and_dtype(content_path)
    f0_shape, _ = f0_shape_and_dtype(f0_path)
    return int(min(
        wav_frames // hop,
        mel_frames(f0_shape[0], sample_rate, hop),
        mel_frames(content_shape[0] * content_upsample, sample_rate, hop),
    ))


def build_clip_lengths(
    name: str,
    config: dict,
    entries,
    workers: int = 8,
    content_upsample: int | None = None,
    folder: str | None = None,
) -> np.ndarray:
    """Scan and cache base mel frame counts (``int32[N]``) from file headers."""
    upsample = int(content_upsample if content_upsample is not None else embedder_upsample_factor(embedder_of(name)))
    folder = folder or online_folder(name, config, entries, content_upsample=upsample)
    path = os.path.join(folder, "lengths.npy")
    if os.path.exists(path):
        arr = np.load(path, allow_pickle=False)
        if arr.shape == (len(entries),):
            return arr
    os.makedirs(folder, exist_ok=True)
    sr = int(config["data"]["sample_rate"])
    hop = int(config["data"]["hop_length"])
    info(f"Scanning clip lengths of {len(entries)} clips for bucketed on-the-fly batching.", tag=TAG)
    lengths = np.empty(len(entries), dtype=np.int32)
    pool_workers = max(1, min(int(workers or 2), 4))
    with ThreadPoolExecutor(max_workers=pool_workers) as pool, progress_task(len(entries), "Clip lengths") as (prog, task):
        def _measure(entry):
            return _clip_length_header(entry, sr, hop, upsample)

        for idx, count in enumerate(pool.map(_measure, entries, chunksize=64)):
            lengths[idx] = count
            if (idx + 1) % 256 == 0 or idx + 1 == len(entries):
                prog.update(task, completed=idx + 1)
    tmp = path + ".tmp.npy"
    np.save(tmp, lengths)
    os.replace(tmp, path)
    return lengths


def load_clip_lengths(
    name: str, config: dict, entries, content_upsample: int | None = None, folder: str | None = None
) -> np.ndarray:
    folder = folder or online_folder(name, config, entries, content_upsample=content_upsample)
    return np.load(os.path.join(folder, "lengths.npy"), allow_pickle=False)


# ---------------------------------------------------------------------------
# 2. Pre-extracted lightweight 1D curves (energy, breathiness, tension) in FP16
# ---------------------------------------------------------------------------

class _CurveSourceDataset(Dataset):
    """Reads raw audio + f0 for batched curve extraction."""

    def __init__(self, entries, sample_rate: int, hop: int, content_upsample: int):
        self.entries = entries
        self.sample_rate = int(sample_rate)
        self.hop = int(hop)
        self.content_upsample = int(content_upsample)

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        wav_path, content_path, _, f0_path, _ = self.entries[index]
        data, sr = read_audio_sf(wav_path, dtype="float32")
        if sr != self.sample_rate:
            raise ValueError(
                f"{wav_path} is {sr} Hz; the rectified models train at {self.sample_rate} Hz."
            )
        audio = torch.from_numpy(data)
        if audio.dim() == 2:
            audio = audio.mean(-1)
        f0 = torch.from_numpy(load_f0_npy(f0_path))
        content_shape, _ = feature_shape_and_dtype(content_path)
        clip_frames = int(min(
            audio.shape[0] // self.hop,
            mel_frames(f0.shape[0], self.sample_rate, self.hop),
            mel_frames(content_shape[0] * self.content_upsample, self.sample_rate, self.hop),
        ))
        feat_hop = self.sample_rate // FEATURE_RATE
        # Cover every FEATURE_RATE frame reachable by clip_frames * hop.
        audio_trimmed = audio[: clip_frames * self.hop]
        feat_frames = max(1, audio_trimmed.shape[0] // feat_hop)
        return index, audio_trimmed, f0[:feat_frames], feat_frames, clip_frames


def _collate_curve_batch(batch):
    indices = [b[0] for b in batch]
    feat_lens = [b[3] for b in batch]
    clip_lens = [b[4] for b in batch]
    max_samples = max(b[1].shape[0] for b in batch)
    max_feat = max(feat_lens)
    audio = torch.zeros((len(batch), max_samples), dtype=torch.float32)
    f0 = torch.zeros((len(batch), max_feat), dtype=torch.float32)
    for i, (_, a, f, _, _) in enumerate(batch):
        audio[i, : a.shape[0]] = a
        f0[i, : f.shape[0]] = f
    return indices, audio, f0, feat_lens, clip_lens


def build_curve_cache(
    name: str,
    config: dict,
    entries,
    workers: int = 4,
    device: torch.device | None = None,
    batch_size: int = 32,
    shard_bytes: int = DEFAULT_SHARD_BYTES,
    content_upsample: int | None = None,
    folder: str | None = None,
) -> str:
    """Pre-extract ``(energy, breathiness, tension)`` at 100 Hz in FP16 into
    compact memmap shards. Also writes ``lengths.npy`` in the same pass."""
    upsample = int(content_upsample if content_upsample is not None else embedder_upsample_factor(embedder_of(name)))
    folder = folder or online_folder(name, config, entries, content_upsample=upsample)
    index_path = os.path.join(folder, "curves_index.npz")
    lengths_path = os.path.join(folder, "lengths.npy")
    if os.path.exists(index_path):
        with np.load(index_path) as idx:
            if len(idx["frames"]) == len(entries):
                if not os.path.exists(lengths_path) and "clip_frames" in idx:
                    tmp_l = lengths_path + ".tmp.npy"
                    np.save(tmp_l, idx["clip_frames"])
                    os.replace(tmp_l, lengths_path)
                return folder

    os.makedirs(folder, exist_ok=True)
    sr = int(config["data"]["sample_rate"])
    hop = int(config["data"]["hop_length"])
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    info(
        f"Pre-extracting lightweight 1D curves (energy/breathiness/tension, FP16) for "
        f"{len(entries)} clips on {dev.type.upper()} to {folder}.",
        tag=TAG,
    )

    src = _CurveSourceDataset(entries, sr, hop, upsample)
    num_workers = max(0, int(workers))
    loader = DataLoader(
        src,
        batch_size=max(1, int(batch_size)),
        shuffle=False,
        num_workers=num_workers,
        collate_fn=_collate_curve_batch,
        pin_memory=(dev.type == "cuda"),
    )

    n = len(entries)
    shard_ids = np.empty(n, dtype=np.int32)
    offsets = np.empty(n, dtype=np.int64)
    feat_frames_arr = np.empty(n, dtype=np.int32)
    clip_frames_arr = np.empty(n, dtype=np.int32)

    cur_shard = 0
    cur_offset = 0
    shard_path = os.path.join(folder, f"curves_{cur_shard:03d}.bin")
    handle = open(shard_path, "wb")
    try:
        with progress_task(n, "Online curves") as (prog, task), torch.no_grad():
            for indices, audio_b, f0_b, feat_lens, clip_lens in loader:
                audio_dev = audio_b.to(dev, non_blocking=True)
                f0_dev = f0_b.to(dev, non_blocking=True)
                max_feat = f0_dev.shape[1]
                # Compute all 3 curves on device in FP32 with a single harmonics STFT.
                with torch.autocast(dev.type, enabled=False):
                    e_raw = frame_energy(audio_dev, sr, max_feat)
                    ap_raw, tr_raw = aperiodicity_and_tension(audio_dev, sr, f0_dev, max_feat, need_tension=True)
                # Smooth per valid length so trailing zeros do not bleed into the end of shorter clips.
                e_cpu = e_raw.cpu()
                ap_cpu = ap_raw.cpu()
                tr_cpu = tr_raw.cpu()
                for i, clip_idx in enumerate(indices):
                    fl = int(feat_lens[i])
                    e_s = smooth_curve(e_cpu[i : i + 1, :fl])[0]
                    ap_s = smooth_curve(ap_cpu[i : i + 1, :fl])[0]
                    tr_s = smooth_curve(tr_cpu[i : i + 1, :fl], TENSION_SMOOTH_SECONDS)[0]
                    packed = torch.stack((e_s, ap_s, tr_s), dim=-1).numpy().astype(np.float16)
                    raw_bytes = packed.tobytes()
                    if cur_offset > 0 and cur_offset + len(raw_bytes) > shard_bytes:
                        handle.close()
                        cur_shard += 1
                        cur_offset = 0
                        shard_path = os.path.join(folder, f"curves_{cur_shard:03d}.bin")
                        handle = open(shard_path, "wb")
                    handle.write(raw_bytes)
                    shard_ids[clip_idx] = cur_shard
                    offsets[clip_idx] = cur_offset
                    feat_frames_arr[clip_idx] = fl
                    clip_frames_arr[clip_idx] = int(clip_lens[i])
                    cur_offset += len(raw_bytes)
                prog.update(task, advance=len(indices))
    finally:
        handle.close()

    tmp_idx = index_path + ".tmp.npz"
    np.savez(
        tmp_idx,
        shard=shard_ids,
        offset=offsets,
        frames=feat_frames_arr,
        clip_frames=clip_frames_arr,
    )
    os.replace(tmp_idx, index_path)
    tmp_len = lengths_path + ".tmp.npy"
    np.save(tmp_len, clip_frames_arr)
    os.replace(tmp_len, lengths_path)
    return folder


class OnlineCurveStore:
    """Read-only memmap reader for pre-extracted 1D curves ``[T_100hz, 3]`` FP16.
    Memmaps are opened lazily per process so worker spawning stays pickle-safe."""

    def __init__(self, folder: str):
        self.folder = folder
        with np.load(os.path.join(folder, "curves_index.npz")) as idx:
            self.shard = idx["shard"].copy()
            self.offset = idx["offset"].copy()
            self.frames = idx["frames"].copy()
            self.clip_frames = idx["clip_frames"].copy()
        self._mmaps: dict[int, np.memmap] = {}

    def __getstate__(self):
        return {
            "folder": self.folder,
            "shard": self.shard,
            "offset": self.offset,
            "frames": self.frames,
            "clip_frames": self.clip_frames,
        }

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._mmaps = {}

    def close(self) -> None:
        for mm in self._mmaps.values():
            if getattr(mm, "_mmap", None) is not None:
                mm._mmap.close()
        self._mmaps.clear()

    def _mm(self, shard_id: int) -> np.memmap:
        mm = self._mmaps.get(shard_id)
        if mm is None:
            path = os.path.join(self.folder, f"curves_{shard_id:03d}.bin")
            mm = np.memmap(path, dtype=np.uint8, mode="r")
            self._mmaps[shard_id] = mm
        return mm

    def read(self, clip_index: int, start: int = 0, stop: int | None = None) -> np.ndarray:
        """Return ``[stop - start, 3]`` float32 array of ``(energy, breathiness, tension)``."""
        total = int(self.frames[clip_index])
        stop = total if stop is None else min(int(stop), total)
        start = max(0, min(int(start), stop))
        byte_off = int(self.offset[clip_index]) + start * 3 * 2
        count = (stop - start) * 3
        mm = self._mm(int(self.shard[clip_index]))
        view = np.frombuffer(mm, dtype=np.float16, count=count, offset=byte_off)
        return view.reshape(stop - start, 3).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Packed binary shards for audio + content + f0 (avoids NTFS tiny-file I/O)
# ---------------------------------------------------------------------------

class _ShardWriter:
    def __init__(self, folder: str, prefix: str, shard_bytes: int):
        self.folder = folder
        self.prefix = prefix
        self.shard_bytes = int(shard_bytes)
        self.shard_id = 0
        self.offset = 0
        self._handle = open(os.path.join(folder, f"{prefix}_{self.shard_id:03d}.bin"), "wb")

    def write(self, payload: bytes) -> tuple[int, int]:
        if self.offset > 0 and self.offset + len(payload) > self.shard_bytes:
            self._handle.close()
            self.shard_id += 1
            self.offset = 0
            self._handle = open(os.path.join(self.folder, f"{self.prefix}_{self.shard_id:03d}.bin"), "wb")
        off = self.offset
        self._handle.write(payload)
        self.offset += len(payload)
        return self.shard_id, off

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None


def build_online_shards(
    name: str,
    config: dict,
    entries,
    shard_bytes: int = DEFAULT_SHARD_BYTES,
    content_upsample: int | None = None,
    folder: str | None = None,
) -> str:
    """Pack raw audio bytes, contiguous content arrays, and F0 arrays into
    sequential ~1 GiB binary shards under ``flow_online/<fingerprint>/shards``."""
    upsample = int(content_upsample if content_upsample is not None else embedder_upsample_factor(embedder_of(name)))
    base = folder or online_folder(name, config, entries, content_upsample=upsample)
    shard_dir = os.path.join(base, "shards")
    manifest_path = os.path.join(shard_dir, "manifest.npz")
    lengths_path = os.path.join(base, "lengths.npy")
    if os.path.exists(manifest_path):
        with np.load(manifest_path) as m:
            if len(m["clip_frames"]) == len(entries):
                if not os.path.exists(lengths_path):
                    tmp_l = lengths_path + ".tmp.npy"
                    np.save(tmp_l, m["clip_frames"])
                    os.replace(tmp_l, lengths_path)
                return shard_dir

    os.makedirs(shard_dir, exist_ok=True)
    sr = int(config["data"]["sample_rate"])
    hop = int(config["data"]["hop_length"])
    n = len(entries)
    info(f"Packing {n} clips into sequential binary shards at {shard_dir}.", tag=TAG)

    audio_shard = np.empty(n, dtype=np.int32)
    audio_offset = np.empty(n, dtype=np.int64)
    audio_nbytes = np.empty(n, dtype=np.int64)
    audio_frames = np.empty(n, dtype=np.int32)

    content_shard = np.empty(n, dtype=np.int32)
    content_offset = np.empty(n, dtype=np.int64)
    content_frames = np.empty(n, dtype=np.int32)

    f0_shard = np.empty(n, dtype=np.int32)
    f0_offset = np.empty(n, dtype=np.int64)
    f0_frames = np.empty(n, dtype=np.int32)

    clip_frames = np.empty(n, dtype=np.int32)
    speaker_id = np.empty(n, dtype=np.int32)

    content_dim = 0
    content_dtype_str = "float16"
    content_scale: np.ndarray | None = None

    w_audio = _ShardWriter(shard_dir, "audio", shard_bytes)
    w_content = _ShardWriter(shard_dir, "content", shard_bytes)
    w_f0 = _ShardWriter(shard_dir, "f0", shard_bytes)
    try:
        with progress_task(n, "Packing shards") as (prog, task):
            for idx, entry in enumerate(entries):
                wav_path, content_path, _, f0_path, sid = entry
                raw_audio = read_audio_raw_bytes(wav_path)
                wav_info = sf.info(io.BytesIO(raw_audio))
                if wav_info.samplerate != sr:
                    raise ValueError(
                        f"{wav_path} is {wav_info.samplerate} Hz; expected {sr} Hz."
                    )
                c_arr = load_feature_raw(content_path)
                if idx == 0:
                    content_dim = int(c_arr.shape[-1])
                    content_dtype_str = str(c_arr.dtype)
                    if c_arr.dtype == np.int8:
                        content_scale = find_scale_for_feature(content_path)
                        if content_scale is None:
                            raise FileNotFoundError(
                                f"{content_path} is int8, but feature_scale.npy was not found."
                            )
                elif str(c_arr.dtype) != content_dtype_str:
                    if content_dtype_str == "int8":
                        c_arr = quantize_per_channel_int8(c_arr, content_scale)
                    elif c_arr.dtype == np.int8:
                        sc = find_scale_for_feature(content_path)
                        c_arr = dequantize_feature_array(c_arr, sc).astype(np.dtype(content_dtype_str), copy=False)
                    else:
                        c_arr = c_arr.astype(np.dtype(content_dtype_str), copy=False)
                c_arr = np.ascontiguousarray(c_arr)

                f0_arr = np.ascontiguousarray(load_f0_npy(f0_path))

                asid, aoff = w_audio.write(raw_audio)
                csid, coff = w_content.write(c_arr.tobytes())
                fsid, foff = w_f0.write(f0_arr.tobytes())

                audio_shard[idx] = asid
                audio_offset[idx] = aoff
                audio_nbytes[idx] = len(raw_audio)
                audio_frames[idx] = int(wav_info.frames)

                content_shard[idx] = csid
                content_offset[idx] = coff
                content_frames[idx] = int(c_arr.shape[0])

                f0_shard[idx] = fsid
                f0_offset[idx] = foff
                f0_frames[idx] = int(f0_arr.shape[0])

                clip_frames[idx] = int(min(
                    wav_info.frames // hop,
                    mel_frames(f0_arr.shape[0], sr, hop),
                    mel_frames(c_arr.shape[0] * upsample, sr, hop),
                ))
                speaker_id[idx] = int(sid)
                prog.update(task, advance=1)
    finally:
        w_audio.close()
        w_content.close()
        w_f0.close()

    tmp_manifest = manifest_path + ".tmp.npz"
    np.savez(
        tmp_manifest,
        audio_shard=audio_shard,
        audio_offset=audio_offset,
        audio_nbytes=audio_nbytes,
        audio_frames=audio_frames,
        content_shard=content_shard,
        content_offset=content_offset,
        content_frames=content_frames,
        content_dim=np.int32(content_dim),
        content_dtype=np.array(content_dtype_str),
        content_scale=(
            np.asarray(content_scale, dtype=np.float32)
            if content_scale is not None
            else np.empty((0,), dtype=np.float32)
        ),
        f0_shard=f0_shard,
        f0_offset=f0_offset,
        f0_frames=f0_frames,
        clip_frames=clip_frames,
        speaker_id=speaker_id,
    )
    os.replace(tmp_manifest, manifest_path)
    tmp_len = lengths_path + ".tmp.npy"
    np.save(tmp_len, clip_frames)
    os.replace(tmp_len, lengths_path)
    return shard_dir


class OnlineShardStore:
    """Zero-copy memmap reader for packed ``audio`` / ``content`` / ``f0`` shards."""

    def __init__(self, shard_dir: str):
        self.shard_dir = shard_dir
        with np.load(os.path.join(shard_dir, "manifest.npz")) as m:
            self.audio_shard = m["audio_shard"].copy()
            self.audio_offset = m["audio_offset"].copy()
            self.audio_nbytes = m["audio_nbytes"].copy()
            self.audio_frames = m["audio_frames"].copy()
            self.content_shard = m["content_shard"].copy()
            self.content_offset = m["content_offset"].copy()
            self.content_frames = m["content_frames"].copy()
            self.content_dim = int(m["content_dim"])
            self.content_dtype = np.dtype(str(m["content_dtype"]))
            raw_scale = m["content_scale"] if "content_scale" in m else np.empty((0,), dtype=np.float32)
            self.content_scale = raw_scale.astype(np.float32).copy() if raw_scale.size > 0 else None
            self.f0_shard = m["f0_shard"].copy()
            self.f0_offset = m["f0_offset"].copy()
            self.f0_frames = m["f0_frames"].copy()
            self.clip_frames = m["clip_frames"].copy()
            self.speaker_id = m["speaker_id"].copy()
        self._mmaps: dict[tuple[str, int], np.memmap] = {}

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k != "_mmaps"}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._mmaps = {}

    def close(self) -> None:
        for mm in self._mmaps.values():
            if getattr(mm, "_mmap", None) is not None:
                mm._mmap.close()
        self._mmaps.clear()

    def _mm(self, prefix: str, shard_id: int) -> np.memmap:
        key = (prefix, shard_id)
        mm = self._mmaps.get(key)
        if mm is None:
            path = os.path.join(self.shard_dir, f"{prefix}_{shard_id:03d}.bin")
            mm = np.memmap(path, dtype=np.uint8, mode="r")
            self._mmaps[key] = mm
        return mm

    def read_audio_slice(self, idx: int, start: int, frames: int) -> torch.Tensor:
        mm = self._mm("audio", int(self.audio_shard[idx]))
        off = int(self.audio_offset[idx])
        nbytes = int(self.audio_nbytes[idx])
        buf = memoryview(mm)[off : off + nbytes]
        data, _ = sf.read(io.BytesIO(buf), start=int(start), frames=int(frames), dtype="float32")
        audio = torch.from_numpy(np.ascontiguousarray(data))
        return audio.mean(-1) if audio.dim() == 2 else audio

    def read_content_slice(self, idx: int, start: int, stop: int) -> torch.Tensor:
        mm = self._mm("content", int(self.content_shard[idx]))
        itemsize = self.content_dtype.itemsize
        byte_off = int(self.content_offset[idx]) + int(start) * self.content_dim * itemsize
        count = (int(stop) - int(start)) * self.content_dim
        arr = np.frombuffer(mm, dtype=self.content_dtype, count=count, offset=byte_off)
        return torch.from_numpy(arr.reshape(stop - start, self.content_dim).copy())

    def read_f0_slice(self, idx: int, start: int, stop: int) -> torch.Tensor:
        mm = self._mm("f0", int(self.f0_shard[idx]))
        byte_off = int(self.f0_offset[idx]) + int(start) * 4
        count = int(stop) - int(start)
        arr = np.frombuffer(mm, dtype=np.float32, count=count, offset=byte_off)
        return torch.from_numpy(arr.copy())


# ---------------------------------------------------------------------------
# 4. OnlineFlowDataset: unified worker dataset producing RawFlowItem
# ---------------------------------------------------------------------------

def _interp_content_crop(
    raw_content: torch.Tensor,
    raw_start: int,
    total_upsampled: int,
    mel_start: int,
    length: int,
    sample_rate: int,
    hop: int,
    mode: str,
    factor: int,
    content_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Upsample only the cropped content slice and resample to ``[mel_start, mel_start + length)``.

    For ``int8`` features, keeps ``int8`` zero-copy when no linear blending is
    needed (dequantized on GPU in ``OnlineFlowFeaturizer``); dequantizes the
    cropped slice before linear interpolation when ``speed != 1`` or linear
    upsampling is active.
    """
    orig_dtype = raw_content.dtype
    is_int8 = orig_dtype == torch.int8
    exact_rate = hop * FEATURE_RATE == sample_rate
    can_stay_int8 = is_int8 and exact_rate and (factor == 1 or mode == "nearest")

    work = raw_content
    if is_int8 and not can_stay_int8:
        if content_scale is None:
            raise ValueError("int8 content interpolation requires content_scale.")
        work = raw_content.float() * content_scale

    if factor > 1:
        if mode == "nearest" and work.dtype == torch.int8:
            up = work.repeat_interleave(factor, dim=0)
        elif mode == "linear" and work.dtype == torch.float16:
            up = upsample_content(work.float(), mode, factor=factor)
        else:
            up = upsample_content(work, mode, factor=factor)
    else:
        up = work

    up_offset = raw_start * factor
    pos = (
        torch.arange(mel_start, mel_start + length, dtype=torch.float64)
        * hop
        * FEATURE_RATE
        / sample_rate
    ).clamp(max=max(0, total_upsampled - 1))

    # Fast exact-index path when 100 Hz content aligns 1:1 with mel frames (e.g. 48k/40k/32k, speed=1.0).
    if exact_rate:
        idx = (pos.long() - up_offset).clamp(0, up.shape[0] - 1)
        out = up[idx]
        if can_stay_int8:
            return out
        return out.to(torch.float16) if is_int8 else (out.to(orig_dtype) if out.dtype != orig_dtype else out)

    left = pos.floor().long()
    right = (left + 1).clamp(max=max(0, total_upsampled - 1))
    w = (pos - left).float().unsqueeze(-1)
    l_local = (left - up_offset).clamp(0, up.shape[0] - 1)
    r_local = (right - up_offset).clamp(0, up.shape[0] - 1)
    out = up[l_local].float() * (1.0 - w) + up[r_local].float() * w
    return out.to(torch.float16) if (orig_dtype == torch.float16 or is_int8) else out


def _five_smooth_key_shifts(base_n_fft: int, max_semitones: float) -> tuple[float, ...]:
    """Return exact semitone shifts in ``[-max_semitones, +max_semitones]`` whose
    scaled ``n_fft = round(base_n_fft * 2**(ks/12))`` is 5-smooth (factors only
    in ``{2, 3, 5}``). Keeps cuFFT on native fast radix kernels (~0.2 ms) and
    caps the total cuFFT plan cache to ~20 entries instead of thousands of slow
    prime-size Bluestein plans."""
    if max_semitones <= 0:
        return ()
    lo = max(16, int(math.floor(base_n_fft * (2.0 ** (-max_semitones / 12.0)))))
    hi = int(math.ceil(base_n_fft * (2.0 ** (max_semitones / 12.0))))
    smooth = []
    p2 = 1
    while p2 <= hi:
        p3 = p2
        while p3 <= hi:
            p5 = p3
            while p5 <= hi:
                if lo <= p5 <= hi and p5 != base_n_fft:
                    smooth.append(p5)
                p5 *= 5
            p3 *= 3
        p2 *= 2
    smooth.sort()
    return tuple(12.0 * math.log2(n / base_n_fft) for n in smooth)


def _interp_f0_crop(
    f0_slice: torch.Tensor,
    f0_offset: int,
    total_f0: int,
    mel_start: int,
    length: int,
    sample_rate: int,
    hop: int,
) -> torch.Tensor:
    """Exact match to ``f0_to_mel_rate(full_f0, ...)[mel_start : mel_start + length]``."""
    if hop * FEATURE_RATE == sample_rate:
        local = mel_start - f0_offset
        if 0 <= local and local + length <= f0_slice.shape[0]:
            return f0_slice[local : local + length]
    pos = (
        torch.arange(mel_start, mel_start + length, dtype=torch.float64)
        * hop
        * FEATURE_RATE
        / sample_rate
    ).clamp(max=max(0, total_f0 - 1))
    left = pos.floor().long()
    right = (left + 1).clamp(max=max(0, total_f0 - 1))
    w = (pos - left).float()
    a = f0_slice[(left - f0_offset).clamp(0, f0_slice.shape[0] - 1)]
    b = f0_slice[(right - f0_offset).clamp(0, f0_slice.shape[0] - 1)]
    nearest = torch.where(w < 0.5, a, b)
    return torch.where((a > 0) & (b > 0), a * (1.0 - w) + b * w, nearest)


def _interp_curves_crop(
    curves_slice: torch.Tensor,
    curve_offset: int,
    total_curves: int,
    mel_start: int,
    length: int,
    sample_rate: int,
    hop: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Interpolate ``[T_slice, 3]`` curves to ``(energy, breathiness, tension)`` [length]."""
    if hop * FEATURE_RATE == sample_rate:
        local = mel_start - curve_offset
        if 0 <= local and local + length <= curves_slice.shape[0]:
            out = curves_slice[local : local + length]
            return out[:, 0], out[:, 1], out[:, 2]
    pos = (
        torch.arange(mel_start, mel_start + length, dtype=torch.float64)
        * hop
        * FEATURE_RATE
        / sample_rate
    ).clamp(max=max(0, total_curves - 1))
    left = pos.floor().long()
    right = (left + 1).clamp(max=max(0, total_curves - 1))
    w = (pos - left).float().unsqueeze(-1)
    a = curves_slice[(left - curve_offset).clamp(0, curves_slice.shape[0] - 1)]
    b = curves_slice[(right - curve_offset).clamp(0, curves_slice.shape[0] - 1)]
    out = a * (1.0 - w) + b * w
    return out[:, 0], out[:, 1], out[:, 2]


class OnlineFlowDataset(Dataset):
    """On-the-fly flow dataset producing lightweight ``RawFlowItem``s for GPU
    batched featurization. Combines:
    - Crop-before-DSP + partial audio/memmap slicing
    - Optional pre-extracted 1D curves (``OnlineCurveStore``)
    - Optional packed binary shards (``OnlineShardStore``)
    - Optional cacheless ``BucketBatchSampler`` lengths with VRAM-safe cap.
    """

    def __init__(
        self,
        source: RectifiedDataset,
        config: dict,
        max_frames: int,
        lengths: np.ndarray | None = None,
        curve_store: OnlineCurveStore | None = None,
        shard_store: OnlineShardStore | None = None,
        bucketed: bool = False,
    ):
        self.source = source
        self.config = config
        self.max_frames = int(max_frames)
        self._lengths = lengths
        self.curve_store = curve_store
        self.shard_store = shard_store
        self.bucketed = bool(bucketed)
        self.sample_rate = source.sample_rate
        self.hop = source.hop
        self.content_upsample = source.content_upsample
        self.content_interp = config["data"]["content_interpolation"]
        self.tension = source.tension
        self.augment = source.augment
        self.key_shift_range = source.key_shift_range
        self.key_shift_prob = source.key_shift_prob
        self._smooth_key_shifts = _five_smooth_key_shifts(int(config["data"]["n_fft"]), self.key_shift_range)
        self.stretch_range = source.stretch_range
        self.stretch_prob = source.stretch_prob
        low_s, high_s = self.stretch_range
        if self.stretch_prob > 0 and low_s < high_s:
            # Discretize time-stretch hops on a log-spaced grid (15 bins) so
            # OnlineFlowFeaturizer batches stretched clips into shared GPU STFTs
            # instead of launching a separate size-1 STFT per augmented clip.
            grid = np.geomspace(float(low_s), float(high_s), num=15)
            hops = sorted({max(1, int(round(self.hop * s))) for s in grid})
            self._discrete_stretch_hops = [h for h in hops if h != self.hop] or hops
        else:
            self._discrete_stretch_hops = []
        self.margin = stft_margin_samples(config)
        if curve_store is None:
            self.margin = max(self.margin, curve_margin_samples(config))
        if shard_store is not None:
            self.content_scale = shard_store.content_scale
        elif source.entries:
            self.content_scale = None
            for entry in source.entries:
                sc = find_scale_for_feature(entry[1])
                if sc is not None:
                    self.content_scale = sc
                    break
        else:
            self.content_scale = None
        self._content_scale_t = (
            torch.from_numpy(self.content_scale).view(1, -1)
            if self.content_scale is not None
            else None
        )

    def __len__(self):
        return len(self.source)

    def lengths(self) -> np.ndarray:
        if self._lengths is None:
            raise ValueError("OnlineFlowDataset has no clip lengths loaded.")
        return np.minimum(self._lengths, self.max_frames)

    def __getitem__(self, index: int) -> RawFlowItem:
        key_shift, hop = 0.0, self.hop
        if self.augment and self.key_shift_range > 0 and random.random() < self.key_shift_prob:
            if self._smooth_key_shifts:
                key_shift = random.choice(self._smooth_key_shifts)
            else:
                key_shift = random.uniform(-self.key_shift_range, self.key_shift_range)
        if self.augment and self.stretch_prob > 0 and random.random() < self.stretch_prob:
            if self._discrete_stretch_hops:
                hop = random.choice(self._discrete_stretch_hops)
            else:
                low, high = self.stretch_range
                hop = int(round(self.hop * low * (high / low) ** random.random()))

        if self.shard_store is not None:
            a_total = int(self.shard_store.audio_frames[index])
            c_raw_total = int(self.shard_store.content_frames[index])
            f0_total = int(self.shard_store.f0_frames[index])
            sid = int(self.shard_store.speaker_id[index])
        else:
            wav_path, content_path, _, f0_path, sid_str = self.source.entries[index]
            sid = int(sid_str)
            c_mm = open_feature_mmap(content_path)
            f0_mm = open_f0_mmap(f0_path)
            c_raw_total = int(c_mm.shape[0])
            f0_total = int(f0_mm.shape[0])
            sf_file = open_audio_sf(wav_path)
            if sf_file.samplerate != self.sample_rate:
                sf_file.close()
                raise ValueError(
                    f"{wav_path} is {sf_file.samplerate} Hz; expected {self.sample_rate} Hz."
                )
            a_total = int(sf_file.frames)

        c_up_total = c_raw_total * self.content_upsample
        frames = min(
            a_total // hop,
            mel_frames(f0_total, self.sample_rate, hop),
            mel_frames(c_up_total, self.sample_rate, hop),
        )
        # In bucketed mode, cap stretched crops to the clip's base bucket length so
        # time_stretch (speed < 1) can never blow past the batch VRAM budget.
        cap = self.max_frames
        if self.bucketed and self._lengths is not None:
            cap = min(cap, int(self._lengths[index]))
        length = max(1, min(frames, cap))
        start = random.randint(0, max(0, frames - length)) if self.augment else 0
        stop = start + length

        # Partial audio read covering [start * hop - margin, stop * hop + margin) + reflection context.
        n_eff = frames * hop
        s0 = start * hop
        s1 = stop * hop
        margin = self.margin
        read_start = max(0, s0 - margin)
        read_end = min(n_eff, s1 + margin)
        if s0 < margin:
            read_start = 0
            read_end = max(read_end, min(n_eff, margin + 1))
        if s1 + margin > n_eff:
            read_end = n_eff
            read_start = min(read_start, max(0, n_eff - margin - 1))

        if self.shard_store is not None:
            audio_win = self.shard_store.read_audio_slice(index, read_start, read_end - read_start)
        else:
            try:
                sf_file.seek(read_start)
                data = sf_file.read(read_end - read_start, dtype="float32")
            finally:
                sf_file.close()
            audio_win = torch.from_numpy(np.ascontiguousarray(data))
            if audio_win.dim() == 2:
                audio_win = audio_win.mean(-1)

        # Build exact reflect-padded audio chunk of length ``length * hop + 2 * margin``.
        audio_chunk, zero_left_local, zero_right_local = reflect_crop_audio(
            audio_win, s0 - read_start, length * hop, margin
        )
        # Map boundary masks back to the full clip [0, n_eff).
        zero_left = max(0, margin - s0)
        zero_right = max(0, s1 + margin - n_eff)
        valid_end = audio_chunk.shape[0] - zero_right

        # Feature-rate window covered by [start, stop).
        feat_lo = max(0, int(math.floor(start * hop * FEATURE_RATE / self.sample_rate)) - 1)
        feat_hi = min(c_up_total, int(math.ceil((stop - 1) * hop * FEATURE_RATE / self.sample_rate)) + 2)
        c_raw_lo = max(0, feat_lo // self.content_upsample - 2)
        c_raw_hi = min(c_raw_total, feat_hi // self.content_upsample + 3)

        if self.shard_store is not None:
            c_slice = self.shard_store.read_content_slice(index, c_raw_lo, c_raw_hi)
        else:
            c_slice = torch.from_numpy(np.array(c_mm[c_raw_lo:c_raw_hi], copy=True))
        content = _interp_content_crop(
            c_slice, c_raw_lo, c_up_total, start, length,
            self.sample_rate, hop, self.content_interp, self.content_upsample,
            content_scale=self._content_scale_t,
        )

        f0_lo = max(0, feat_lo)
        f0_hi = min(f0_total, max(f0_lo + 1, feat_hi))
        if self.shard_store is not None:
            f0_slice = self.shard_store.read_f0_slice(index, f0_lo, f0_hi)
        else:
            f0_slice = torch.from_numpy(np.array(f0_mm[f0_lo:f0_hi], dtype=np.float32, copy=True))
        own_f0 = _interp_f0_crop(f0_slice, f0_lo, f0_total, start, length, self.sample_rate, hop)

        if self.curve_store is not None:
            c_total = int(self.curve_store.frames[index])
            crv_lo = max(0, min(feat_lo, c_total - 1))
            crv_hi = min(c_total, max(crv_lo + 1, feat_hi))
            crv = torch.from_numpy(self.curve_store.read(index, crv_lo, crv_hi))
            energy, breathiness, strain = _interp_curves_crop(
                crv, crv_lo, c_total, start, length, self.sample_rate, hop
            )
            if not self.tension:
                strain = torch.zeros_like(strain)
            return RawFlowItem(
                audio=audio_chunk,
                zero_left=zero_left,
                valid_end=valid_end,
                length=length,
                content=content,
                own_f0=own_f0,
                key_shift=key_shift,
                speed=hop / self.hop,
                hop=hop,
                speaker=sid,
                energy=energy,
                breathiness=breathiness,
                tension=strain,
            )

        # Fallback: supply aligned source_f0 + offsets so OnlineFlowFeaturizer computes curves on GPU.
        feat_hop = self.sample_rate // FEATURE_RATE
        # Earliest clip sample present inside audio_chunk is s_chunk0 = s0 - margin.
        s_chunk0 = s0 - margin
        cf0_start = max(0, int(math.ceil(s_chunk0 / feat_hop)))
        s_aligned = cf0_start * feat_hop
        curve_audio_offset = s_aligned - s_chunk0
        # End at the last complete FEATURE_RATE frame inside real clip audio_chunk.
        s_clip_end = min(n_eff, s1 + margin)
        curve_feat_frames = max(1, (s_clip_end - s_aligned) // feat_hop)
        cf0_stop = min(f0_total, cf0_start + curve_feat_frames)
        if self.shard_store is not None:
            sf0 = self.shard_store.read_f0_slice(index, cf0_start, cf0_stop)
        else:
            sf0 = torch.from_numpy(np.array(f0_mm[cf0_start:cf0_stop], dtype=np.float32, copy=True))
        curve_pos_origin = (s0 - s_aligned) * FEATURE_RATE / self.sample_rate
        return RawFlowItem(
            audio=audio_chunk,
            zero_left=zero_left,
            valid_end=valid_end,
            length=length,
            content=content,
            own_f0=own_f0,
            key_shift=key_shift,
            speed=hop / self.hop,
            hop=hop,
            speaker=sid,
            source_f0=sf0,
            curve_audio_offset=int(curve_audio_offset),
            curve_feat_frames=int(curve_feat_frames),
            curve_pos_origin=float(curve_pos_origin),
        )
