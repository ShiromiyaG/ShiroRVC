"""Reading and writing extracted content features at fp32, fp16, or per-channel int8.

For RVC / Rectified ``.npy`` features:
- ``fp32`` / ``fp16`` store plain ``[T, C]`` floating-point arrays.
- ``int8`` stores plain ``[T, C]`` ``np.int8`` arrays alongside a single
  per-channel scale vector ``feature_scale.npy`` (``float32[C]``, ~3 KB) in the
  experiment directory. Storing ``int8`` natively in ``.npy`` keeps memmap
  slicing, header-only shape scans, and binary shard packing zero-copy while
  cutting disk usage by 50% vs ``fp16`` (75% vs ``fp32``) with ~0.99995 cosine
  similarity.

For so-vits-svc 4.1 ``.soft.pt`` files:
- ``fp32`` / ``fp16`` store a ``[1, C, T]`` tensor directly.
- ``int8`` stores ``{"q": int8[1, C, T], "scale": float16[1, C, 1]}`` (per-clip
  per-channel symmetric quantization with zero clipping).
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache

import numpy as np
import torch

FEATURE_PRECISIONS = ("fp32", "fp16", "int8")
SCALE_FILENAME = "feature_scale.npy"
SHARD_INDEX_FILENAME = "shard_index.npz"
SHARD_META_FILENAME = "shard_meta.json"
DEFAULT_FEATURE_SHARD_BYTES = 1024 * 1024 * 1024  # 1 GiB sequential shard files
_DTYPE_LIST = (np.dtype("float32"), np.dtype("float16"), np.dtype("int8"))
_DTYPE_TO_ID = {"float32": 0, "float16": 1, "int8": 2}
_SHARD_BIN_RE = re.compile(r"^shard_w(\d+)_(\d+)\.bin$")
_WORKER_INDEX_RE = re.compile(r"^index_w(\d+)\.jsonl$")
_OPEN_FEATURE_READERS: list["ExtractedShardReader"] = []
_OPEN_F0_READERS: list["F0ShardReader"] = []
#: Safety multiplier applied to calibrated per-channel max values so unseen
#: clips rarely saturate +-127.
INT8_HEADROOM = 1.15
#: Number of clips sampled to calibrate the dataset's per-channel int8 scale.
INT8_CALIBRATION_CLIPS = 64


def scale_path_for_exp(exp_dir: str) -> str:
    return os.path.join(exp_dir, SCALE_FILENAME)


def compute_channel_scale(max_abs: np.ndarray, headroom: float = INT8_HEADROOM) -> np.ndarray:
    """Convert per-channel ``max(abs(x))`` ``[C]`` to symmetric int8 scale ``float32[C]``."""
    arr = np.asarray(max_abs, dtype=np.float32)
    return np.maximum(arr * float(headroom) / 127.0, 1e-6).astype(np.float32)


def save_channel_scale(exp_dir: str, scale: np.ndarray) -> str:
    path = scale_path_for_exp(exp_dir)
    os.makedirs(exp_dir, exist_ok=True)
    tmp = path + ".tmp.npy"
    np.save(tmp, np.asarray(scale, dtype=np.float32), allow_pickle=False)
    os.replace(tmp, path)
    clear_scale_cache()
    return path


@lru_cache(maxsize=64)
def _load_scale_from_dir(feature_dir: str) -> np.ndarray | None:
    """Look up ``feature_scale.npy`` in ``feature_dir``, its parent (``exp_dir``),
    or grandparent (for ``exp_dir/mutes/extracted``)."""
    cur = os.path.abspath(feature_dir)
    for _ in range(3):
        candidate = os.path.join(cur, SCALE_FILENAME)
        if os.path.isfile(candidate):
            return np.load(candidate, allow_pickle=False).astype(np.float32)
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return None


def clear_scale_cache() -> None:
    _load_scale_from_dir.cache_clear()
    for reader in _OPEN_FEATURE_READERS:
        reader.close()
    _OPEN_FEATURE_READERS.clear()
    _get_shard_reader.cache_clear()
    for reader in _OPEN_F0_READERS:
        reader.close()
    _OPEN_F0_READERS.clear()
    _get_f0_shard_reader.cache_clear()


def find_scale_for_feature(feature_path: str) -> np.ndarray | None:
    return _load_scale_from_dir(os.path.dirname(os.path.abspath(feature_path)))


def quantize_per_channel_int8(array: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Quantize ``[..., C]`` float array to symmetric ``int8`` using ``scale [C]``."""
    f = np.asarray(array, dtype=np.float32)
    sc = np.asarray(scale, dtype=np.float32)
    return np.clip(np.round(f / sc), -127.0, 127.0).astype(np.int8)


def dequantize_feature_array(array: np.ndarray, scale: np.ndarray | None = None) -> np.ndarray:
    """Convert a loaded feature array (``fp32``, ``fp16``, or ``int8``) to ``float32``."""
    if array.dtype == np.int8:
        if scale is None:
            raise FileNotFoundError(
                f"int8 feature array requires {SCALE_FILENAME} to dequantize."
            )
        return array.astype(np.float32) * np.asarray(scale, dtype=np.float32)
    return np.asarray(array, dtype=np.float32)


def _prepare_feature_array(
    array: np.ndarray,
    precision: str = "fp32",
    scale: np.ndarray | None = None,
) -> np.ndarray:
    prec = str(precision).lower()
    if prec == "int8":
        if scale is None:
            raise ValueError("Saving int8 features requires a per-channel scale vector.")
        return np.ascontiguousarray(quantize_per_channel_int8(array, scale))
    if prec == "fp16":
        return np.ascontiguousarray(array, dtype=np.float16)
    return np.ascontiguousarray(array, dtype=np.float32)


def save_feature_npy(
    path: str,
    array: np.ndarray,
    precision: str = "fp32",
    scale: np.ndarray | None = None,
) -> None:
    """Save ``[T, C]`` content features as ``fp32``, ``fp16``, or per-channel ``int8``."""
    out = _prepare_feature_array(array, precision, scale)
    np.save(path, out, allow_pickle=False)


# ---------------------------------------------------------------------------
# Direct sequential binary shard store for ``extracted/``
#
# Eliminates hundreds of thousands of small ``.npy`` file creations on NTFS
# while remaining 100% transparent to ``filelist.txt``, ``load_feature_npy``,
# ``OnlineFlowDataset``, ``extract_index``, and crash-safe resume.
# ---------------------------------------------------------------------------

def _stem_from_feature_path(path: str) -> str:
    name = os.path.basename(path)
    if name.endswith(".npy"):
        return name[:-4]
    return os.path.splitext(name)[0]


def _read_worker_jsonl_entries(feature_dir: str) -> dict[str, tuple[str, int, int, int, int]]:
    """Read any unconsolidated append-only ``index_w*.jsonl`` entries (ignoring
    a partial trailing line if a prior run was killed mid-flush)."""
    entries: dict[str, tuple[str, int, int, int, int]] = {}
    if not os.path.isdir(feature_dir):
        return entries
    for name in sorted(os.listdir(feature_dir)):
        if not _WORKER_INDEX_RE.match(name):
            continue
        p = os.path.join(feature_dir, name)
        try:
            with open(p, "r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.endswith("\n"):
                        continue
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    stem = rec.get("stem")
                    shard = rec.get("shard")
                    if not stem or not shard:
                        continue
                    dtype_id = _DTYPE_TO_ID.get(str(rec.get("dtype", "float32")), 0)
                    entries[str(stem)] = (
                        str(shard),
                        int(rec["offset"]),
                        int(rec["frames"]),
                        int(rec["dim"]),
                        dtype_id,
                    )
        except OSError:
            continue
    return entries


class ExtractedShardWriter:
    """Append-only sequential shard writer (1 GiB shards + crash-safe NDJSON log)."""

    def __init__(
        self,
        feature_dir: str,
        worker_id: int = 0,
        precision: str = "fp32",
        scale: np.ndarray | None = None,
        shard_bytes: int = DEFAULT_FEATURE_SHARD_BYTES,
        flush_every: int = 128,
    ):
        self.feature_dir = os.path.abspath(feature_dir)
        os.makedirs(self.feature_dir, exist_ok=True)
        self.worker_id = int(worker_id)
        self.precision = str(precision).lower()
        self.scale = scale
        self.shard_bytes = int(shard_bytes)
        self.flush_every = max(1, int(flush_every))

        # Pick next unused shard sequence for this worker so resume never overwrites.
        next_seq = 0
        for name in os.listdir(self.feature_dir):
            m = _SHARD_BIN_RE.match(name)
            if m and int(m.group(1)) == self.worker_id:
                next_seq = max(next_seq, int(m.group(2)) + 1)
        self._seq = next_seq
        self._shard_name = ""
        self._bin_fh = None
        self._pos = 0
        self._pending_lines: list[str] = []
        self._idx_path = os.path.join(self.feature_dir, f"index_w{self.worker_id}.jsonl")
        if os.path.isfile(self._idx_path) and os.path.getsize(self._idx_path) > 0:
            # If a prior run was killed mid-line, truncate back to the last newline
            # so resumed records never concatenate onto a partial JSON line.
            with open(self._idx_path, "rb+") as fix_fh:
                fix_fh.seek(-1, os.SEEK_END)
                if fix_fh.read(1) != b"\n":
                    data = open(self._idx_path, "rb").read()
                    last_nl = data.rfind(b"\n")
                    fix_fh.truncate(last_nl + 1 if last_nl >= 0 else 0)
        self._idx_fh = open(self._idx_path, "a", encoding="utf-8", buffering=256 * 1024)

    def _open_next_shard(self) -> None:
        if self._bin_fh is not None:
            self._bin_fh.flush()
            self._bin_fh.close()
        self._shard_name = f"shard_w{self.worker_id}_{self._seq:04d}.bin"
        self._seq += 1
        path = os.path.join(self.feature_dir, self._shard_name)
        # 8 MiB sequential write buffer minimizes OS write syscalls on HDD/SSD.
        self._bin_fh = open(path, "wb", buffering=8 * 1024 * 1024)
        self._pos = 0

    def write_raw(self, stem: str, array: np.ndarray) -> None:
        """Write an already-typed ``[T, C]`` array (``float32``/``float16``/``int8``)
        verbatim without re-quantizing or casting."""
        out = np.ascontiguousarray(array)
        if out.ndim != 2:
            raise ValueError(f"Expected 2D [T, C] feature array for {stem}, got {out.shape}")
        if str(out.dtype) not in _DTYPE_TO_ID:
            out = np.ascontiguousarray(out, dtype=np.float32)
        raw = memoryview(out).cast("B")
        nbytes = len(raw)
        if self._bin_fh is None or (self._pos > 0 and self._pos + nbytes > self.shard_bytes):
            self._open_next_shard()
        offset = self._pos
        self._bin_fh.write(raw)
        self._pos += nbytes
        self._pending_lines.append(
            json.dumps(
                {
                    "stem": stem,
                    "shard": self._shard_name,
                    "offset": offset,
                    "frames": int(out.shape[0]),
                    "dim": int(out.shape[1]),
                    "dtype": str(out.dtype),
                },
                separators=(",", ":"),
            )
            + "\n"
        )
        if len(self._pending_lines) >= self.flush_every:
            self.flush()

    def write(self, stem: str, array: np.ndarray) -> None:
        out = _prepare_feature_array(array, self.precision, self.scale)
        self.write_raw(stem, out)

    def flush(self) -> None:
        if self._bin_fh is not None:
            self._bin_fh.flush()
        if self._pending_lines:
            self._idx_fh.writelines(self._pending_lines)
            self._pending_lines.clear()
        self._idx_fh.flush()

    def close(self) -> None:
        try:
            self.flush()
        finally:
            if self._bin_fh is not None:
                self._bin_fh.close()
                self._bin_fh = None
            if self._idx_fh is not None:
                self._idx_fh.close()
                self._idx_fh = None

    def __enter__(self) -> "ExtractedShardWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class ExtractedShardReader:
    """Read-only zero-copy memmap reader over ``extracted/shard_w*.bin``."""

    def __init__(self, feature_dir: str):
        self.feature_dir = os.path.abspath(feature_dir)
        self._shards: list[str] = []
        self._stems = np.empty(0, dtype="S1")
        self._shard_id = np.empty(0, dtype=np.int32)
        self._offset = np.empty(0, dtype=np.int64)
        self._frames = np.empty(0, dtype=np.int32)
        self._dim = np.empty(0, dtype=np.int32)
        self._dtype_id = np.empty(0, dtype=np.uint8)
        self._mmaps: dict[str, np.memmap] = {}

        idx_path = os.path.join(self.feature_dir, SHARD_INDEX_FILENAME)
        if os.path.isfile(idx_path):
            with np.load(idx_path, allow_pickle=False) as data:
                self._shards = [str(s) for s in data["shards"].tolist()]
                self._stems = np.asarray(data["stems"])
                self._shard_id = np.asarray(data["shard_id"], dtype=np.int32)
                self._offset = np.asarray(data["offset"], dtype=np.int64)
                self._frames = np.asarray(data["frames"], dtype=np.int32)
                self._dim = np.asarray(data["dim"], dtype=np.int32)
                self._dtype_id = np.asarray(data["dtype_id"], dtype=np.uint8)

        # Overlay any unconsolidated worker logs (e.g. after an interrupted run).
        self._overlay = _read_worker_jsonl_entries(self.feature_dir)
        _OPEN_FEATURE_READERS.append(self)

    def close(self) -> None:
        for mm in self._mmaps.values():
            try:
                mm._mmap.close()
            except Exception:
                pass
        self._mmaps.clear()

    @property
    def has_entries(self) -> bool:
        return len(self._stems) > 0 or bool(self._overlay)

    def _lookup(self, stem: str) -> tuple[str, int, int, int, int] | None:
        hit = self._overlay.get(stem)
        if hit is not None:
            return hit
        if len(self._stems) == 0:
            return None
        key = stem.encode("utf-8")
        idx = int(np.searchsorted(self._stems, key))
        if idx < len(self._stems) and self._stems[idx] == key:
            return (
                self._shards[int(self._shard_id[idx])],
                int(self._offset[idx]),
                int(self._frames[idx]),
                int(self._dim[idx]),
                int(self._dtype_id[idx]),
            )
        return None

    def _get_mmap(self, shard_name: str) -> np.memmap:
        mm = self._mmaps.get(shard_name)
        if mm is None:
            path = os.path.join(self.feature_dir, shard_name)
            mm = np.memmap(path, dtype=np.uint8, mode="r")
            self._mmaps[shard_name] = mm
        return mm

    def shape_and_dtype(self, stem: str) -> tuple[tuple[int, int], np.dtype] | None:
        meta = self._lookup(stem)
        if meta is None:
            return None
        _, _, frames, dim, dtype_id = meta
        return (frames, dim), _DTYPE_LIST[dtype_id]

    def open_view(self, stem: str) -> np.ndarray | None:
        meta = self._lookup(stem)
        if meta is None:
            return None
        shard_name, offset, frames, dim, dtype_id = meta
        dt = _DTYPE_LIST[dtype_id]
        nbytes = frames * dim * dt.itemsize
        mm = self._get_mmap(shard_name)
        return mm[offset : offset + nbytes].view(dt).reshape(frames, dim)

    def stems(self) -> list[str]:
        out = [s.decode("utf-8") for s in self._stems.tolist()]
        if self._overlay:
            merged = set(out)
            merged.update(self._overlay.keys())
            return sorted(merged)
        return out


@lru_cache(maxsize=32)
def _get_shard_reader(feature_dir: str) -> ExtractedShardReader | None:
    norm = os.path.abspath(feature_dir)
    if not os.path.isdir(norm):
        return None
    has_idx = os.path.isfile(os.path.join(norm, SHARD_INDEX_FILENAME))
    has_jsonl = any(_WORKER_INDEX_RE.match(n) for n in os.listdir(norm))
    if not has_idx and not has_jsonl:
        return None
    reader = ExtractedShardReader(norm)
    return reader if reader.has_entries else None


def consolidate_feature_shards(feature_dir: str) -> int:
    """Merge ``shard_index.npz`` and all ``index_w*.jsonl`` logs into one compact
    sorted ``shard_index.npz`` + tiny ``shard_meta.json`` and clean up worker logs."""
    norm = os.path.abspath(feature_dir)
    if not os.path.isdir(norm):
        return 0
    worker_files = [
        os.path.join(norm, n) for n in sorted(os.listdir(norm)) if _WORKER_INDEX_RE.match(n)
    ]
    idx_path = os.path.join(norm, SHARD_INDEX_FILENAME)
    if not worker_files and not os.path.isfile(idx_path):
        return 0

    merged: dict[str, tuple[str, int, int, int, int]] = {}
    if os.path.isfile(idx_path):
        with np.load(idx_path, allow_pickle=False) as data:
            shards = [str(s) for s in data["shards"].tolist()]
            stems = data["stems"].tolist()
            sids = data["shard_id"].tolist()
            offs = data["offset"].tolist()
            frs = data["frames"].tolist()
            dims = data["dim"].tolist()
            dts = data["dtype_id"].tolist()
            for stem_b, sid, off, fr, dm, dt in zip(stems, sids, offs, frs, dims, dts):
                merged[stem_b.decode("utf-8")] = (shards[sid], int(off), int(fr), int(dm), int(dt))

    merged.update(_read_worker_jsonl_entries(norm))
    if not merged:
        return 0

    sorted_stems = sorted(merged.keys())
    shard_to_id: dict[str, int] = {}
    shard_list: list[str] = []
    n = len(sorted_stems)
    shard_id_arr = np.empty(n, dtype=np.int32)
    offset_arr = np.empty(n, dtype=np.int64)
    frames_arr = np.empty(n, dtype=np.int32)
    dim_arr = np.empty(n, dtype=np.int32)
    dtype_id_arr = np.empty(n, dtype=np.uint8)
    speakers: set[int] = set()

    for i, stem in enumerate(sorted_stems):
        sh, off, fr, dm, dt = merged[stem]
        sid = shard_to_id.get(sh)
        if sid is None:
            sid = len(shard_list)
            shard_to_id[sh] = sid
            shard_list.append(sh)
        shard_id_arr[i] = sid
        offset_arr[i] = off
        frames_arr[i] = fr
        dim_arr[i] = dm
        dtype_id_arr[i] = dt
        head = stem.split("_", 1)[0]
        if head.isdigit():
            speakers.add(int(head))

    stems_arr = np.asarray([s.encode("utf-8") for s in sorted_stems])
    shards_arr = np.asarray(shard_list)

    tmp_idx = idx_path + ".tmp.npz"
    np.savez(
        tmp_idx,
        stems=stems_arr,
        shards=shards_arr,
        shard_id=shard_id_arr,
        offset=offset_arr,
        frames=frames_arr,
        dim=dim_arr,
        dtype_id=dtype_id_arr,
    )
    os.replace(tmp_idx, idx_path)

    meta_path = os.path.join(norm, SHARD_META_FILENAME)
    tmp_meta = meta_path + ".tmp"
    with open(tmp_meta, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "version": 1,
                "count": n,
                "speakers": sorted(speakers),
                "shards": shard_list,
            },
            handle,
            indent=2,
        )
    os.replace(tmp_meta, meta_path)

    for wf in worker_files:
        try:
            os.remove(wf)
        except OSError:
            pass
    clear_scale_cache()
    return n


def feature_exists(path: str) -> bool:
    if os.path.isfile(path):
        return True
    reader = _get_shard_reader(os.path.dirname(path))
    return reader is not None and reader.shape_and_dtype(_stem_from_feature_path(path)) is not None


def list_feature_stems(feature_dir: str) -> set[str]:
    """Return every extracted clip stem in ``feature_dir`` (both loose ``.npy``
    files and entries stored in sequential feature shards)."""
    stems: set[str] = set()
    if not os.path.isdir(feature_dir):
        return stems
    with os.scandir(feature_dir) as it:
        for entry in it:
            if entry.is_file() and entry.name.endswith(".npy"):
                stems.add(entry.name[:-4])
    reader = _get_shard_reader(feature_dir)
    if reader is not None:
        stems.update(reader.stems())
    return stems


def feature_shape_and_dtype(path: str) -> tuple[tuple[int, ...], np.dtype]:
    """Return ``(shape, dtype)`` of a feature ``.npy`` (loose file header or
    O(1) RAM shard-index lookup)."""
    if os.path.isfile(path):
        with open(path, "rb") as handle:
            version = np.lib.format.read_magic(handle)
            if version == (1, 0):
                shape, _, dtype = np.lib.format.read_array_header_1_0(handle)
            elif version == (2, 0):
                shape, _, dtype = np.lib.format.read_array_header_2_0(handle)
            else:
                shape, _, dtype = np.lib.format._read_array_header(handle, version)
        return tuple(int(d) for d in shape), dtype
    reader = _get_shard_reader(os.path.dirname(path))
    if reader is not None:
        info_pair = reader.shape_and_dtype(_stem_from_feature_path(path))
        if info_pair is not None:
            return info_pair
    raise FileNotFoundError(path)


def open_feature_mmap(path: str) -> np.ndarray:
    """Return a zero-copy read-only view ``[T, C]`` in storage dtype
    (``int8``/``float16``/``float32``), supporting both loose ``.npy`` and
    direct sharded ``extracted/`` stores."""
    if os.path.isfile(path):
        return np.load(path, mmap_mode="r", allow_pickle=False)
    reader = _get_shard_reader(os.path.dirname(path))
    if reader is not None:
        view = reader.open_view(_stem_from_feature_path(path))
        if view is not None:
            return view
    raise FileNotFoundError(path)


def load_feature_raw(path: str) -> np.ndarray:
    """Load raw stored ``[T, C]`` feature array without dequantizing ``int8``."""
    if os.path.isfile(path):
        return np.load(path, allow_pickle=False)
    reader = _get_shard_reader(os.path.dirname(path))
    if reader is not None:
        view = reader.open_view(_stem_from_feature_path(path))
        if view is not None:
            return np.array(view, copy=True)
    raise FileNotFoundError(path)


def load_feature_npy(path: str, scale: np.ndarray | None = None) -> np.ndarray:
    """Load a ``.npy`` (or sharded) content feature and return ``float32 [T, C]``."""
    arr = load_feature_raw(path)
    if arr.dtype == np.int8:
        sc = scale if scale is not None else find_scale_for_feature(path)
        if sc is None:
            raise FileNotFoundError(
                f"{path} is stored as int8, but {SCALE_FILENAME} was not found near it."
            )
        return arr.astype(np.float32) * sc
    return np.asarray(arr, dtype=np.float32)


# ---------------------------------------------------------------------------
# so-vits-svc 4.1 ``.soft.pt`` helpers (shape [1, C, T])
# ---------------------------------------------------------------------------

def encode_soft_tensor(tensor_1ct: torch.Tensor, precision: str = "fp32"):
    """Encode ``[1, C, T]`` soft content tensor for ``torch.save``."""
    prec = str(precision).lower()
    if prec == "int8":
        f = tensor_1ct.float()
        scale = (f.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-6).to(torch.float16)
        q = torch.round(f / scale.float()).clamp(-127.0, 127.0).to(torch.int8)
        return {"q": q.contiguous().clone(), "scale": scale.contiguous().clone()}
    dtype = torch.float16 if prec == "fp16" else torch.float32
    return tensor_1ct.to(dtype=dtype).contiguous().clone()


def decode_soft_object(obj) -> torch.Tensor:
    """Decode an object loaded from ``.soft.pt`` to ``float32 [1, C, T]``."""
    if isinstance(obj, dict) and "q" in obj and "scale" in obj:
        return obj["q"].float() * obj["scale"].float()
    return obj.float()


def load_soft_tensor(path: str, map_location="cpu") -> torch.Tensor:
    """Load ``.soft.pt`` (fp32, fp16, or per-channel int8) as ``float32 [1, C, T]``."""
    return decode_soft_object(torch.load(path, map_location=map_location, weights_only=False))


# ---------------------------------------------------------------------------
# Coarse F0 quantization (computed on the fly from ``f0_voiced`` so the
# redundant ``f0/`` directory does not need to be stored on disk)
# ---------------------------------------------------------------------------

F0_BIN = 256
F0_MIN = 50.0
F0_MAX = 1100.0
_F0_MEL_MIN = 1127.0 * np.log(1.0 + F0_MIN / 700.0)
_F0_MEL_MAX = 1127.0 * np.log(1.0 + F0_MAX / 700.0)


def coarse_f0(f0: np.ndarray) -> np.ndarray:
    """Quantize continuous pitch in Hz (0 = unvoiced) to ``uint8`` bins ``[1, 255]``."""
    f0_arr = np.asarray(f0, dtype=np.float32)
    f0_mel = 1127.0 * np.log(1.0 + f0_arr / 700.0)
    f0_mel = np.clip(
        (f0_mel - _F0_MEL_MIN) * (F0_BIN - 2) / (_F0_MEL_MAX - _F0_MEL_MIN) + 1.0,
        1.0,
        F0_BIN - 1.0,
    )
    return np.rint(f0_mel).astype(np.uint8, copy=False)


def load_coarse_f0(
    pitch_path: str, pitchf_path: str, pitchf: np.ndarray | None = None
) -> np.ndarray:
    """Return coarse ``uint8`` pitch bins, computing on the fly from ``f0_voiced``
    when ``pitch_path`` points to ``f0_voiced`` or when the legacy ``f0/`` file
    is absent."""
    same_file = (
        bool(pitch_path)
        and bool(pitchf_path)
        and os.path.abspath(pitch_path) == os.path.abspath(pitchf_path)
    )
    if not same_file and pitch_path and os.path.isfile(pitch_path):
        loaded = np.load(pitch_path, allow_pickle=False)
        if np.issubdtype(loaded.dtype, np.integer):
            return loaded
        return coarse_f0(loaded)
    if pitchf is None:
        pitchf = load_f0_npy(pitchf_path)
    return coarse_f0(pitchf)


# ---------------------------------------------------------------------------
# Direct sequential binary shard store for ``f0_voiced/``
#
# Stores 1D ``float32`` pitch curves in sequential ~1 GiB shard files alongside
# ``shard_index.npz`` and ``shard_meta.json``. Transparent to ``filelist.txt``,
# ``RectifiedDataset``, ``OnlineFlowDataset``, and classic RVC training.
# ---------------------------------------------------------------------------

def _clip_stem_from_f0_name(name: str) -> str:
    base = os.path.basename(name)
    if base.endswith(".npy"):
        base = base[:-4]
    return os.path.splitext(base)[0]


def _read_f0_worker_jsonl(
    f0_dir: str,
) -> dict[str, tuple[str, int, int, int, str]]:
    """Read any unconsolidated append-only ``index_w*.jsonl`` entries in ``f0_voiced/``."""
    entries: dict[str, tuple[str, int, int, int, str]] = {}
    if not os.path.isdir(f0_dir):
        return entries
    for name in sorted(os.listdir(f0_dir)):
        if not _WORKER_INDEX_RE.match(name):
            continue
        p = os.path.join(f0_dir, name)
        try:
            with open(p, "r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.endswith("\n"):
                        continue
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    stem = rec.get("stem")
                    shard = rec.get("shard")
                    if not stem or not shard:
                        continue
                    dtype_id = _DTYPE_TO_ID.get(str(rec.get("dtype", "float32")), 0)
                    filename = str(rec.get("filename") or f"{stem}.wav.npy")
                    entries[str(stem)] = (
                        str(shard),
                        int(rec["offset"]),
                        int(rec["frames"]),
                        dtype_id,
                        filename,
                    )
        except OSError:
            continue
    return entries


class F0ShardWriter:
    """Append-only sequential shard writer for 1D ``f0_voiced/`` pitch curves."""

    def __init__(
        self,
        f0_dir: str,
        worker_id: int = 0,
        shard_bytes: int = DEFAULT_FEATURE_SHARD_BYTES,
        flush_every: int = 256,
    ):
        self.f0_dir = os.path.abspath(f0_dir)
        os.makedirs(self.f0_dir, exist_ok=True)
        self.worker_id = int(worker_id)
        self.shard_bytes = int(shard_bytes)
        self.flush_every = max(1, int(flush_every))

        next_seq = 0
        for name in os.listdir(self.f0_dir):
            m = _SHARD_BIN_RE.match(name)
            if m and int(m.group(1)) == self.worker_id:
                next_seq = max(next_seq, int(m.group(2)) + 1)
        self._seq = next_seq
        self._shard_name = ""
        self._bin_fh = None
        self._pos = 0
        self._pending_lines: list[str] = []
        self._idx_path = os.path.join(self.f0_dir, f"index_w{self.worker_id}.jsonl")
        if os.path.isfile(self._idx_path) and os.path.getsize(self._idx_path) > 0:
            with open(self._idx_path, "rb+") as fix_fh:
                fix_fh.seek(-1, os.SEEK_END)
                if fix_fh.read(1) != b"\n":
                    data = open(self._idx_path, "rb").read()
                    last_nl = data.rfind(b"\n")
                    fix_fh.truncate(last_nl + 1 if last_nl >= 0 else 0)
        self._idx_fh = open(self._idx_path, "a", encoding="utf-8", buffering=256 * 1024)

    def _open_next_shard(self) -> None:
        if self._bin_fh is not None:
            self._bin_fh.flush()
            self._bin_fh.close()
        self._shard_name = f"shard_w{self.worker_id}_{self._seq:04d}.bin"
        self._seq += 1
        path = os.path.join(self.f0_dir, self._shard_name)
        self._bin_fh = open(path, "wb", buffering=4 * 1024 * 1024)
        self._pos = 0

    def write(self, filename: str, array: np.ndarray) -> None:
        out = np.ascontiguousarray(array, dtype=np.float32).reshape(-1)
        raw = memoryview(out).cast("B")
        nbytes = len(raw)
        if self._bin_fh is None or (self._pos > 0 and self._pos + nbytes > self.shard_bytes):
            self._open_next_shard()
        offset = self._pos
        self._bin_fh.write(raw)
        self._pos += nbytes
        fname = os.path.basename(filename)
        stem = _clip_stem_from_f0_name(fname)
        self._pending_lines.append(
            json.dumps(
                {
                    "stem": stem,
                    "filename": fname,
                    "shard": self._shard_name,
                    "offset": offset,
                    "frames": int(out.shape[0]),
                    "dtype": str(out.dtype),
                },
                separators=(",", ":"),
            )
            + "\n"
        )
        if len(self._pending_lines) >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        if self._bin_fh is not None:
            self._bin_fh.flush()
        if self._pending_lines:
            self._idx_fh.writelines(self._pending_lines)
            self._pending_lines.clear()
        self._idx_fh.flush()

    def close(self) -> None:
        try:
            self.flush()
        finally:
            if self._bin_fh is not None:
                self._bin_fh.close()
                self._bin_fh = None
            if self._idx_fh is not None:
                self._idx_fh.close()
                self._idx_fh = None

    def __enter__(self) -> "F0ShardWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class F0ShardReader:
    """Read-only zero-copy memmap reader over ``f0_voiced/shard_w*.bin``."""

    def __init__(self, f0_dir: str):
        self.f0_dir = os.path.abspath(f0_dir)
        self._shards: list[str] = []
        self._stems = np.empty(0, dtype="S1")
        self._filenames = np.empty(0, dtype="S1")
        self._shard_id = np.empty(0, dtype=np.int32)
        self._offset = np.empty(0, dtype=np.int64)
        self._frames = np.empty(0, dtype=np.int32)
        self._dtype_id = np.empty(0, dtype=np.uint8)
        self._mmaps: dict[str, np.memmap] = {}

        idx_path = os.path.join(self.f0_dir, SHARD_INDEX_FILENAME)
        if os.path.isfile(idx_path):
            with np.load(idx_path, allow_pickle=False) as data:
                self._shards = [str(s) for s in data["shards"].tolist()]
                self._stems = np.asarray(data["stems"])
                self._filenames = np.asarray(data["filenames"])
                self._shard_id = np.asarray(data["shard_id"], dtype=np.int32)
                self._offset = np.asarray(data["offset"], dtype=np.int64)
                self._frames = np.asarray(data["frames"], dtype=np.int32)
                self._dtype_id = np.asarray(data["dtype_id"], dtype=np.uint8)

        self._overlay = _read_f0_worker_jsonl(self.f0_dir)
        _OPEN_F0_READERS.append(self)

    def close(self) -> None:
        for mm in self._mmaps.values():
            try:
                mm._mmap.close()
            except Exception:
                pass
        self._mmaps.clear()

    @property
    def has_entries(self) -> bool:
        return len(self._stems) > 0 or bool(self._overlay)

    def _lookup(self, stem: str) -> tuple[str, int, int, int, str] | None:
        hit = self._overlay.get(stem)
        if hit is not None:
            return hit
        if len(self._stems) == 0:
            return None
        key = stem.encode("utf-8")
        idx = int(np.searchsorted(self._stems, key))
        if idx < len(self._stems) and self._stems[idx] == key:
            return (
                self._shards[int(self._shard_id[idx])],
                int(self._offset[idx]),
                int(self._frames[idx]),
                int(self._dtype_id[idx]),
                self._filenames[idx].decode("utf-8"),
            )
        return None

    def _get_mmap(self, shard_name: str) -> np.memmap:
        mm = self._mmaps.get(shard_name)
        if mm is None:
            path = os.path.join(self.f0_dir, shard_name)
            mm = np.memmap(path, dtype=np.uint8, mode="r")
            self._mmaps[shard_name] = mm
        return mm

    def shape_and_dtype(self, stem: str) -> tuple[tuple[int], np.dtype] | None:
        meta = self._lookup(stem)
        if meta is None:
            return None
        return (meta[2],), _DTYPE_LIST[meta[3]]

    def open_view(self, stem: str) -> np.ndarray | None:
        meta = self._lookup(stem)
        if meta is None:
            return None
        shard_name, offset, frames, dtype_id, _ = meta
        dt = _DTYPE_LIST[dtype_id]
        nbytes = frames * dt.itemsize
        mm = self._get_mmap(shard_name)
        return mm[offset : offset + nbytes].view(dt).reshape(frames)

    def files_by_stem(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for stem_b, fn_b in zip(self._stems.tolist(), self._filenames.tolist()):
            out[stem_b.decode("utf-8")] = fn_b.decode("utf-8")
        for stem, meta in self._overlay.items():
            out[stem] = meta[4]
        return out


@lru_cache(maxsize=32)
def _get_f0_shard_reader(f0_dir: str) -> F0ShardReader | None:
    norm = os.path.abspath(f0_dir)
    if not os.path.isdir(norm):
        return None
    has_idx = os.path.isfile(os.path.join(norm, SHARD_INDEX_FILENAME))
    has_jsonl = any(_WORKER_INDEX_RE.match(n) for n in os.listdir(norm))
    if not has_idx and not has_jsonl:
        return None
    reader = F0ShardReader(norm)
    return reader if reader.has_entries else None


def consolidate_f0_shards(f0_dir: str) -> int:
    """Merge ``shard_index.npz`` and ``index_w*.jsonl`` logs in ``f0_voiced/``."""
    norm = os.path.abspath(f0_dir)
    if not os.path.isdir(norm):
        return 0
    worker_files = [
        os.path.join(norm, n) for n in sorted(os.listdir(norm)) if _WORKER_INDEX_RE.match(n)
    ]
    idx_path = os.path.join(norm, SHARD_INDEX_FILENAME)
    if not worker_files and not os.path.isfile(idx_path):
        return 0

    merged: dict[str, tuple[str, int, int, int, str]] = {}
    if os.path.isfile(idx_path):
        with np.load(idx_path, allow_pickle=False) as data:
            shards = [str(s) for s in data["shards"].tolist()]
            for stem_b, fn_b, sid, off, fr, dt in zip(
                data["stems"].tolist(),
                data["filenames"].tolist(),
                data["shard_id"].tolist(),
                data["offset"].tolist(),
                data["frames"].tolist(),
                data["dtype_id"].tolist(),
            ):
                merged[stem_b.decode("utf-8")] = (
                    shards[sid],
                    int(off),
                    int(fr),
                    int(dt),
                    fn_b.decode("utf-8"),
                )

    merged.update(_read_f0_worker_jsonl(norm))
    if not merged:
        return 0

    sorted_stems = sorted(merged.keys())
    shard_to_id: dict[str, int] = {}
    shard_list: list[str] = []
    n = len(sorted_stems)
    shard_id_arr = np.empty(n, dtype=np.int32)
    offset_arr = np.empty(n, dtype=np.int64)
    frames_arr = np.empty(n, dtype=np.int32)
    dtype_id_arr = np.empty(n, dtype=np.uint8)
    filenames_list: list[bytes] = []
    speakers: set[int] = set()

    for i, stem in enumerate(sorted_stems):
        sh, off, fr, dt, fname = merged[stem]
        sid = shard_to_id.get(sh)
        if sid is None:
            sid = len(shard_list)
            shard_to_id[sh] = sid
            shard_list.append(sh)
        shard_id_arr[i] = sid
        offset_arr[i] = off
        frames_arr[i] = fr
        dtype_id_arr[i] = dt
        filenames_list.append(fname.encode("utf-8"))
        head = stem.split("_", 1)[0]
        if head.isdigit():
            speakers.add(int(head))

    tmp_idx = idx_path + ".tmp.npz"
    np.savez(
        tmp_idx,
        stems=np.asarray([s.encode("utf-8") for s in sorted_stems]),
        filenames=np.asarray(filenames_list),
        shards=np.asarray(shard_list),
        shard_id=shard_id_arr,
        offset=offset_arr,
        frames=frames_arr,
        dtype_id=dtype_id_arr,
    )
    os.replace(tmp_idx, idx_path)

    meta_path = os.path.join(norm, SHARD_META_FILENAME)
    tmp_meta = meta_path + ".tmp"
    with open(tmp_meta, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "version": 1,
                "count": n,
                "speakers": sorted(speakers),
                "shards": shard_list,
            },
            handle,
            indent=2,
        )
    os.replace(tmp_meta, meta_path)

    for wf in worker_files:
        try:
            os.remove(wf)
        except OSError:
            pass
    clear_scale_cache()
    return n


def list_f0_files(f0_dir: str) -> dict[str, str]:
    """Return ``{clip_stem: filename}`` for every clip in ``f0_dir`` (both loose
    ``.npy`` files and entries in sequential F0 shards)."""
    result: dict[str, str] = {}
    if not os.path.isdir(f0_dir):
        return result
    reader = _get_f0_shard_reader(f0_dir)
    if reader is not None:
        result.update(reader.files_by_stem())
    with os.scandir(f0_dir) as it:
        for entry in it:
            if entry.is_file() and entry.name.endswith(".npy"):
                result[_clip_stem_from_f0_name(entry.name)] = entry.name
    return result


def f0_exists(path: str) -> bool:
    if os.path.isfile(path):
        return True
    reader = _get_f0_shard_reader(os.path.dirname(path))
    return reader is not None and reader.shape_and_dtype(_clip_stem_from_f0_name(path)) is not None


def f0_shape_and_dtype(path: str) -> tuple[tuple[int, ...], np.dtype]:
    """Return ``(shape, dtype)`` of an ``f0_voiced`` ``.npy`` (loose or sharded)."""
    if os.path.isfile(path):
        with open(path, "rb") as handle:
            version = np.lib.format.read_magic(handle)
            if version == (1, 0):
                shape, _, dtype = np.lib.format.read_array_header_1_0(handle)
            elif version == (2, 0):
                shape, _, dtype = np.lib.format.read_array_header_2_0(handle)
            else:
                shape, _, dtype = np.lib.format._read_array_header(handle, version)
        return tuple(int(d) for d in shape), dtype
    reader = _get_f0_shard_reader(os.path.dirname(path))
    if reader is not None:
        pair = reader.shape_and_dtype(_clip_stem_from_f0_name(path))
        if pair is not None:
            return pair
    raise FileNotFoundError(path)


def open_f0_mmap(path: str) -> np.ndarray:
    """Return a zero-copy read-only 1D view of an ``f0_voiced`` curve."""
    if os.path.isfile(path):
        return np.load(path, mmap_mode="r", allow_pickle=False)
    reader = _get_f0_shard_reader(os.path.dirname(path))
    if reader is not None:
        view = reader.open_view(_clip_stem_from_f0_name(path))
        if view is not None:
            return view
    raise FileNotFoundError(path)


def load_f0_npy(path: str) -> np.ndarray:
    """Load an ``f0_voiced`` curve (loose ``.npy`` or sharded) as ``float32 [T]``."""
    if os.path.isfile(path):
        return np.load(path, allow_pickle=False).astype(np.float32, copy=False)
    reader = _get_f0_shard_reader(os.path.dirname(path))
    if reader is not None:
        view = reader.open_view(_clip_stem_from_f0_name(path))
        if view is not None:
            return np.array(view, dtype=np.float32, copy=True)
    raise FileNotFoundError(path)
