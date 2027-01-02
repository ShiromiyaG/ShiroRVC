"""Reading audio off disk, and nothing else.

Split out of :mod:`rvc.lib.utils` because of what importing that module costs.
It pulls in torch and transformers to serve the embedder helpers
that live alongside these loaders -- 4.6 s on this machine, measured with
``-X importtime`` -- and preprocessing pays it twice over: once in the parent,
and once more in *every* pool worker, because ``multiprocessing`` on Windows
spawns rather than forks and each child re-imports the module it came from.

That fixed cost was most of a preprocessing run and it scaled with the worker
count, which is why raising the thread setting made the stage slower instead of
faster.  Nothing here needs a tensor, so nothing here should import one.

``rvc.lib.utils`` re-exports all three names, so existing callers are
unaffected and either import path keeps working.
"""

from __future__ import annotations

import io
import json
import os
import re
from functools import lru_cache

import ffmpeg
import librosa
import numpy as np
import soundfile as sf


AUDIO_EXTENSIONS = (".wav", ".flac", ".ogg", ".mp3")
AUDIO_SHARD_INDEX_FILENAME = "shard_index.npz"
AUDIO_SHARD_META_FILENAME = "shard_meta.json"
DEFAULT_AUDIO_SHARD_BYTES = 1024 * 1024 * 1024  # 1 GiB sequential shard files
_AUDIO_SHARD_BIN_RE = re.compile(r"^shard_w(\d+)_(\d+)\.bin$")
_AUDIO_WORKER_INDEX_RE = re.compile(r"^index_w(\d+)\.jsonl$")
FLAC_COMPRESSION_LEVEL = 5 / 8  # FLAC level 5 (libsndfile 0.0 - 1.0 range)
_OPEN_AUDIO_READERS: list["AudioShardReader"] = []


#: Feature-extraction rate, and the resampler used to reach it.  ``soxr_vhq``
#: rather than librosa's default ``soxr_hq``, which is a step down.
SAMPLE_RATE_16K = 16000
RES_TYPE_16K = "soxr_vhq"

#: Resampler for the ffmpeg path.  ffmpeg's *default* (swresample) is the worst
#: option available here on both axes at once: measured at 48k -> 32k it is
#: already -0.4 dB at 14 kHz and -2.9 dB at 15 kHz, and it folds energy from
#: above Nyquist back in at only -12 dB.  That shelf is what a dataset
#: preprocessed through this loader sounds like, and the fold lands exactly
#: where the decoder's own alias hunting happens.
#:
#: Naming soxr explicitly fixes both.  ``cutoff`` is the knob ``python-soxr``
#: (and therefore ``librosa``) does not expose at all -- librosa is stuck at an
#: effective 0.95, -3 dB at 15.2 kHz for a 32 kHz project -- while soxr holds
#: alias rejection at ~-180 dB no matter where the cutoff sits.  It buys the
#: passband with filter length instead, which is the trade worth making:
#:
#:   cutoff  flat to    alias      ringing >-60 dB, per side
#:   0.95    15.0 kHz   -180 dB    ~2 ms     (what librosa gives us today)
#:   0.98    15.7 kHz   -183 dB    4.94 ms
#:   0.99    15.85 kHz  -186 dB    4.97 ms
#:   0.995   15.93 kHz  -197 dB    8.03 ms
#:
#: 0.99 dominates 0.98 -- same ringing, more band -- and 0.995 doubles the
#: ringing to buy 80 Hz of a region voices have no energy in.  soxr is
#: linear-phase, so half of that ringing is *pre*-ringing ahead of the
#: transient, which a vocoder discriminator does see; that is the reason not to
#: push further.  ``cutoff=1.0`` is not a stronger setting, soxr clamps it to
#: the same filter as 0.995.
RESAMPLE_FILTER = "aresample=resampler=soxr:precision=28:cutoff=0.99"


def load_audio_16k(file):
    """One clip at 16 kHz, for the pitch and embedder extractors.

    Resampled on demand rather than read from a second copy on disk: the
    ``sliced_audios_16k`` preprocessing used to write held this same signal,
    and deriving it here is what lets a re-extraction run against another f0
    method or embedder without preprocessing the dataset again.
    """
    try:
        audio, sr = read_audio_sf(file, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = librosa.to_mono(audio.T)
        if sr != SAMPLE_RATE_16K:
            # Length from the rate ratio rather than from the resampler: it is
            # what decides the frame counts the extractors derive.
            target = int(round(len(audio) * SAMPLE_RATE_16K / sr))
            audio = librosa.resample(
                audio, orig_sr=sr, target_sr=SAMPLE_RATE_16K, res_type=RES_TYPE_16K
            )
            if len(audio) != target:
                audio = (
                    audio[:target]
                    if len(audio) > target
                    else np.pad(audio, (0, target - len(audio)))
                )
    except Exception as error:
        raise RuntimeError(f"An error occurred loading the audio: {error}")

    return audio.flatten()


def load_audio(file, sample_rate):
    try:
        file = file.strip(" ").strip('"').strip("\n").strip('"').strip(" ")
        audio, sr = read_audio_sf(file, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1, dtype=np.float32)
        if sr != sample_rate:
            audio = librosa.resample(
                audio, orig_sr=sr, target_sr=sample_rate, res_type="soxr_vhq"
            )
    except Exception as error:
        raise RuntimeError(f"An error occurred loading the audio: {error}")

    return audio.reshape(-1)


def load_audio_ffmpeg(
    source: [str, np.ndarray],
    sample_rate: int = 48000,
    source_sr: int = None,
) -> np.ndarray:
    """Load (or resample, for an in-memory chunk) audio via ffmpeg, as float32.

    Resampling goes through :data:`RESAMPLE_FILTER` rather than ffmpeg's
    default, which makes this path strictly better than the librosa one instead
    of strictly worse.  When ``source`` is already at ``sample_rate`` in a
    container ``soundfile`` reads natively (WAV/FLAC/OGG), it decodes directly
    in-process instead of spawning ``ffmpeg`` for a no-op resample.
    """
    if isinstance(source, str):
        source = source.strip(" ").strip('"').strip("\n").strip('"').strip(" ")
        if not os.path.exists(source):
            raise FileNotFoundError(f"The audio file was not found at the provided path: {source}")

        try:
            info = sf.info(source)
        except Exception:
            info = None
        if info is not None and info.samplerate == sample_rate:
            try:
                audio, sr = sf.read(source, dtype="float32", always_2d=False)
                if sr == sample_rate:
                    if audio.ndim > 1:
                        audio = audio.mean(axis=1, dtype=np.float32)
                    return audio.reshape(-1)
            except Exception:
                pass

        try:
            out, err = (
                ffmpeg.input(source, threads=0)
                .output(
                    "-",
                    format="f32le",
                    acodec="pcm_f32le",
                    ac=1,
                    ar=sample_rate,
                    af=RESAMPLE_FILTER,
                )
                .run(cmd=["ffmpeg", "-nostdin"], capture_stdout=True, capture_stderr=True)
            )
        except ffmpeg.Error as e:
            raise RuntimeError(f"Failed to load audio file '{source}':\n{e.stderr.decode()}") from e
        except Exception as e:
            raise RuntimeError(f"An unexpected error occurred while loading audio: {e}") from e
    elif isinstance(source, np.ndarray):
        if source_sr is None:
            raise ValueError("source_sr must be provided when passing a NumPy array.")

        if source.dtype != np.float32:
            source = source.astype(np.float32)

        if source.ndim > 1:
            source = np.mean(source, axis=1)

        try:
            process = (
                ffmpeg
                .input('pipe:0', format='f32le', acodec='pcm_f32le', ar=source_sr, ac=1)
                .output('pipe:1', format='f32le', acodec='pcm_f32le', ar=sample_rate,
                        af=RESAMPLE_FILTER)
                .run_async(pipe_stdin=True, pipe_stdout=True, quiet=True)
            )
            out, err = process.communicate(input=source.tobytes())
        except ffmpeg.Error as e:
            raise RuntimeError(f"Failed to resample audio chunk:\n{e.stderr.decode()}") from e
        except Exception as e:
            raise RuntimeError(f"An unexpected error occurred while processing audio chunk: {e}") from e
    else:
        raise ValueError("Invalid source type. Must be a file path (str) or a NumPy array (np.ndarray).")

    return np.frombuffer(out, np.float32).flatten()


# ---------------------------------------------------------------------------
# Direct sequential binary shard store for ``sliced_audios/``
#
# Stores verbatim encoded FLAC / WAV clip bytes inside ~1 GiB sequential shard
# files alongside ``shard_index.npz`` and ``shard_meta.json``. Transparent to
# ``filelist.txt``, ``extract.py``, ``RectifiedDataset``, ``OnlineFlowDataset``,
# ``extract_index``, and classic RVC training.
# ---------------------------------------------------------------------------

def _stem_from_audio_path(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def encode_audio_bytes(
    audio: np.ndarray,
    sample_rate: int,
    dataset_format: str = "wav",
    flac_compression_level: float = FLAC_COMPRESSION_LEVEL,
) -> tuple[str, bytes]:
    """Encode a mono/multi-channel float32 waveform into FLAC or WAV bytes."""
    fmt = str(dataset_format).lower()
    buf = io.BytesIO()
    if fmt in ("flac", "flac24", "flac16"):
        subtype = "PCM_16" if fmt == "flac16" else "PCM_24"
        sf.write(
            buf,
            audio,
            int(sample_rate),
            format="FLAC",
            subtype=subtype,
            compression_level=flac_compression_level,
        )
        return ".flac", buf.getvalue()
    sf.write(
        buf,
        np.asarray(audio, dtype=np.float32),
        int(sample_rate),
        format="WAV",
        subtype="FLOAT",
    )
    return ".wav", buf.getvalue()


def _read_audio_worker_jsonl(
    audio_dir: str,
) -> dict[str, tuple[str, int, int, int, int, str]]:
    """Read any unconsolidated append-only ``index_w*.jsonl`` entries."""
    entries: dict[str, tuple[str, int, int, int, int, str]] = {}
    if not os.path.isdir(audio_dir):
        return entries
    for name in sorted(os.listdir(audio_dir)):
        if not _AUDIO_WORKER_INDEX_RE.match(name):
            continue
        p = os.path.join(audio_dir, name)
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
                    ext = str(rec.get("ext", ".wav"))
                    if not ext.startswith("."):
                        ext = "." + ext
                    entries[str(stem)] = (
                        str(shard),
                        int(rec["offset"]),
                        int(rec["nbytes"]),
                        int(rec["frames"]),
                        int(rec["samplerate"]),
                        ext,
                    )
        except OSError:
            continue
    return entries


class AudioShardWriter:
    """Append-only sequential audio shard writer (1 GiB shards + NDJSON log)."""

    def __init__(
        self,
        audio_dir: str,
        worker_id: int = 0,
        shard_bytes: int = DEFAULT_AUDIO_SHARD_BYTES,
        flush_every: int = 128,
    ):
        self.audio_dir = os.path.abspath(audio_dir)
        os.makedirs(self.audio_dir, exist_ok=True)
        self.worker_id = int(worker_id)
        self.shard_bytes = int(shard_bytes)
        self.flush_every = max(1, int(flush_every))

        next_seq = 0
        for name in os.listdir(self.audio_dir):
            m = _AUDIO_SHARD_BIN_RE.match(name)
            if m and int(m.group(1)) == self.worker_id:
                next_seq = max(next_seq, int(m.group(2)) + 1)
        self._seq = next_seq
        self._shard_name = ""
        self._bin_fh = None
        self._pos = 0
        self._pending_lines: list[str] = []
        self._idx_path = os.path.join(self.audio_dir, f"index_w{self.worker_id}.jsonl")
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
        path = os.path.join(self.audio_dir, self._shard_name)
        self._bin_fh = open(path, "wb", buffering=8 * 1024 * 1024)
        self._pos = 0

    def write_bytes(
        self,
        stem: str,
        ext: str,
        payload: bytes | bytearray | memoryview,
        frames: int,
        samplerate: int,
    ) -> None:
        if not ext.startswith("."):
            ext = "." + ext
        nbytes = len(payload)
        if self._bin_fh is None or (self._pos > 0 and self._pos + nbytes > self.shard_bytes):
            self._open_next_shard()
        offset = self._pos
        self._bin_fh.write(payload)
        self._pos += nbytes
        self._pending_lines.append(
            json.dumps(
                {
                    "stem": str(stem),
                    "ext": ext,
                    "shard": self._shard_name,
                    "offset": offset,
                    "nbytes": nbytes,
                    "frames": int(frames),
                    "samplerate": int(samplerate),
                },
                separators=(",", ":"),
            )
            + "\n"
        )
        if len(self._pending_lines) >= self.flush_every:
            self.flush()

    def write_audio(
        self,
        stem: str,
        audio: np.ndarray,
        sample_rate: int,
        dataset_format: str = "wav",
    ) -> None:
        ext, payload = encode_audio_bytes(audio, sample_rate, dataset_format)
        self.write_bytes(stem, ext, payload, int(len(audio)), int(sample_rate))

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

    def __enter__(self) -> "AudioShardWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class AudioShardReader:
    """Read-only zero-copy memmap reader over ``sliced_audios/shard_w*.bin``."""

    def __init__(self, audio_dir: str):
        self.audio_dir = os.path.abspath(audio_dir)
        self._shards: list[str] = []
        self._stems = np.empty(0, dtype="S1")
        self._exts = np.empty(0, dtype="S1")
        self._shard_id = np.empty(0, dtype=np.int32)
        self._offset = np.empty(0, dtype=np.int64)
        self._nbytes = np.empty(0, dtype=np.int64)
        self._frames = np.empty(0, dtype=np.int64)
        self._samplerate = np.empty(0, dtype=np.int32)
        self._mmaps: dict[str, np.memmap] = {}

        idx_path = os.path.join(self.audio_dir, AUDIO_SHARD_INDEX_FILENAME)
        if os.path.isfile(idx_path):
            with np.load(idx_path, allow_pickle=False) as data:
                self._shards = [str(s) for s in data["shards"].tolist()]
                self._stems = np.asarray(data["stems"])
                self._exts = np.asarray(data["exts"])
                self._shard_id = np.asarray(data["shard_id"], dtype=np.int32)
                self._offset = np.asarray(data["offset"], dtype=np.int64)
                self._nbytes = np.asarray(data["nbytes"], dtype=np.int64)
                self._frames = np.asarray(data["frames"], dtype=np.int64)
                self._samplerate = np.asarray(data["samplerate"], dtype=np.int32)

        self._overlay = _read_audio_worker_jsonl(self.audio_dir)
        _OPEN_AUDIO_READERS.append(self)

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

    def lookup(self, stem: str) -> tuple[str, int, int, int, int, str] | None:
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
                int(self._nbytes[idx]),
                int(self._frames[idx]),
                int(self._samplerate[idx]),
                self._exts[idx].decode("utf-8"),
            )
        return None

    def _get_mmap(self, shard_name: str) -> np.memmap:
        mm = self._mmaps.get(shard_name)
        if mm is None:
            path = os.path.join(self.audio_dir, shard_name)
            mm = np.memmap(path, dtype=np.uint8, mode="r")
            self._mmaps[shard_name] = mm
        return mm

    def read_bytes(self, stem: str) -> bytes | None:
        meta = self.lookup(stem)
        if meta is None:
            return None
        shard_name, offset, nbytes, _, _, _ = meta
        mm = self._get_mmap(shard_name)
        return bytes(mm[offset : offset + nbytes])

    def info(self, stem: str) -> tuple[int, int] | None:
        meta = self.lookup(stem)
        if meta is None:
            return None
        return meta[3], meta[4]

    def open_soundfile(self, stem: str) -> sf.SoundFile | None:
        raw = self.read_bytes(stem)
        if raw is None:
            return None
        return sf.SoundFile(io.BytesIO(raw))

    def stems_with_ext(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for stem_b, ext_b in zip(self._stems.tolist(), self._exts.tolist()):
            stem = stem_b.decode("utf-8")
            out[stem] = stem + ext_b.decode("utf-8")
        for stem, meta in self._overlay.items():
            out[stem] = stem + meta[5]
        return out

    def entries_with_size(self) -> list[tuple[str, str, int]]:
        merged: dict[str, tuple[str, int]] = {}
        for stem_b, ext_b, nb in zip(
            self._stems.tolist(), self._exts.tolist(), self._nbytes.tolist()
        ):
            stem = stem_b.decode("utf-8")
            merged[stem] = (stem + ext_b.decode("utf-8"), int(nb))
        for stem, meta in self._overlay.items():
            merged[stem] = (stem + meta[5], int(meta[2]))
        return [
            (os.path.join(self.audio_dir, fname), fname, nb)
            for _, (fname, nb) in sorted(merged.items())
        ]


@lru_cache(maxsize=32)
def _get_audio_shard_reader(audio_dir: str) -> AudioShardReader | None:
    norm = os.path.abspath(audio_dir)
    if not os.path.isdir(norm):
        return None
    has_idx = os.path.isfile(os.path.join(norm, AUDIO_SHARD_INDEX_FILENAME))
    has_jsonl = any(_AUDIO_WORKER_INDEX_RE.match(n) for n in os.listdir(norm))
    if not has_idx and not has_jsonl:
        return None
    reader = AudioShardReader(norm)
    return reader if reader.has_entries else None


def clear_audio_shard_cache() -> None:
    for reader in _OPEN_AUDIO_READERS:
        reader.close()
    _OPEN_AUDIO_READERS.clear()
    _get_audio_shard_reader.cache_clear()


def consolidate_audio_shards(audio_dir: str) -> int:
    """Merge ``shard_index.npz`` and ``index_w*.jsonl`` logs into one sorted
    ``shard_index.npz`` + ``shard_meta.json`` and delete worker logs."""
    norm = os.path.abspath(audio_dir)
    if not os.path.isdir(norm):
        return 0
    worker_files = [
        os.path.join(norm, n)
        for n in sorted(os.listdir(norm))
        if _AUDIO_WORKER_INDEX_RE.match(n)
    ]
    idx_path = os.path.join(norm, AUDIO_SHARD_INDEX_FILENAME)
    if not worker_files and not os.path.isfile(idx_path):
        return 0

    merged: dict[str, tuple[str, int, int, int, int, str]] = {}
    if os.path.isfile(idx_path):
        with np.load(idx_path, allow_pickle=False) as data:
            shards = [str(s) for s in data["shards"].tolist()]
            for stem_b, ext_b, sid, off, nb, fr, sr in zip(
                data["stems"].tolist(),
                data["exts"].tolist(),
                data["shard_id"].tolist(),
                data["offset"].tolist(),
                data["nbytes"].tolist(),
                data["frames"].tolist(),
                data["samplerate"].tolist(),
            ):
                merged[stem_b.decode("utf-8")] = (
                    shards[sid],
                    int(off),
                    int(nb),
                    int(fr),
                    int(sr),
                    ext_b.decode("utf-8"),
                )

    merged.update(_read_audio_worker_jsonl(norm))
    if not merged:
        return 0

    sorted_stems = sorted(merged.keys())
    shard_to_id: dict[str, int] = {}
    shard_list: list[str] = []
    n = len(sorted_stems)
    shard_id_arr = np.empty(n, dtype=np.int32)
    offset_arr = np.empty(n, dtype=np.int64)
    nbytes_arr = np.empty(n, dtype=np.int64)
    frames_arr = np.empty(n, dtype=np.int64)
    samplerate_arr = np.empty(n, dtype=np.int32)
    exts_list: list[bytes] = []
    speakers: set[int] = set()

    for i, stem in enumerate(sorted_stems):
        sh, off, nb, fr, sr, ext = merged[stem]
        sid = shard_to_id.get(sh)
        if sid is None:
            sid = len(shard_list)
            shard_to_id[sh] = sid
            shard_list.append(sh)
        shard_id_arr[i] = sid
        offset_arr[i] = off
        nbytes_arr[i] = nb
        frames_arr[i] = fr
        samplerate_arr[i] = sr
        exts_list.append(ext.encode("utf-8"))
        head = stem.split("_", 1)[0]
        if head.isdigit():
            speakers.add(int(head))

    tmp_idx = idx_path + ".tmp.npz"
    np.savez(
        tmp_idx,
        stems=np.asarray([s.encode("utf-8") for s in sorted_stems]),
        exts=np.asarray(exts_list),
        shards=np.asarray(shard_list),
        shard_id=shard_id_arr,
        offset=offset_arr,
        nbytes=nbytes_arr,
        frames=frames_arr,
        samplerate=samplerate_arr,
    )
    os.replace(tmp_idx, idx_path)

    meta_path = os.path.join(norm, AUDIO_SHARD_META_FILENAME)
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
    clear_audio_shard_cache()
    return n


def list_audio_files(audio_dir: str) -> dict[str, str]:
    """Return ``{stem: filename}`` for every clip in ``audio_dir`` (both loose
    audio files and entries in sequential audio shards)."""
    result: dict[str, str] = {}
    if not os.path.isdir(audio_dir):
        return result
    reader = _get_audio_shard_reader(audio_dir)
    if reader is not None:
        result.update(reader.stems_with_ext())
    with os.scandir(audio_dir) as it:
        for entry in it:
            if entry.is_file() and entry.name.lower().endswith(AUDIO_EXTENSIONS):
                result[os.path.splitext(entry.name)[0]] = entry.name
    return result


def scan_audio_entries(audio_dir: str) -> list[tuple[str, str, int]]:
    """Return ``[(path, filename, size_bytes)]`` for every clip in ``audio_dir``
    (loose audio files + sharded entries, without duplicates)."""
    if not os.path.isdir(audio_dir):
        return []
    by_stem: dict[str, tuple[str, str, int]] = {}
    reader = _get_audio_shard_reader(audio_dir)
    if reader is not None:
        for path, fname, nb in reader.entries_with_size():
            by_stem[os.path.splitext(fname)[0]] = (path, fname, nb)
    with os.scandir(audio_dir) as it:
        for entry in it:
            if entry.is_file() and entry.name.lower().endswith(AUDIO_EXTENSIONS):
                by_stem[os.path.splitext(entry.name)[0]] = (
                    entry.path,
                    entry.name,
                    entry.stat().st_size,
                )
    return list(by_stem.values())


def audio_exists(path: str) -> bool:
    if os.path.isfile(path):
        return True
    reader = _get_audio_shard_reader(os.path.dirname(path))
    return reader is not None and reader.lookup(_stem_from_audio_path(path)) is not None


def audio_info(path: str) -> tuple[int, int]:
    """Return ``(frames, samplerate)`` for a loose or sharded audio clip."""
    if os.path.isfile(path):
        info = sf.info(path)
        return int(info.frames), int(info.samplerate)
    reader = _get_audio_shard_reader(os.path.dirname(path))
    if reader is not None:
        meta = reader.info(_stem_from_audio_path(path))
        if meta is not None:
            return meta
    raise FileNotFoundError(path)


def read_audio_raw_bytes(path: str) -> bytes:
    """Return the raw encoded file bytes (FLAC/WAV) for a loose or sharded clip."""
    if os.path.isfile(path):
        with open(path, "rb") as handle:
            return handle.read()
    reader = _get_audio_shard_reader(os.path.dirname(path))
    if reader is not None:
        raw = reader.read_bytes(_stem_from_audio_path(path))
        if raw is not None:
            return raw
    raise FileNotFoundError(path)


def open_audio_sf(path: str) -> sf.SoundFile:
    """Open a ``soundfile.SoundFile`` over a loose file or a sharded audio clip."""
    if os.path.isfile(path):
        return sf.SoundFile(path)
    reader = _get_audio_shard_reader(os.path.dirname(path))
    if reader is not None:
        handle = reader.open_soundfile(_stem_from_audio_path(path))
        if handle is not None:
            return handle
    raise FileNotFoundError(path)


def read_audio_sf(
    path: str,
    dtype: str = "float32",
    always_2d: bool = False,
    start: int = 0,
    frames: int = -1,
) -> tuple[np.ndarray, int]:
    """Read decoded audio ``(array, samplerate)`` from a loose or sharded clip."""
    if os.path.isfile(path):
        return sf.read(
            path, dtype=dtype, always_2d=always_2d, start=start, frames=frames
        )
    reader = _get_audio_shard_reader(os.path.dirname(path))
    if reader is not None:
        raw = reader.read_bytes(_stem_from_audio_path(path))
        if raw is not None:
            return sf.read(
                io.BytesIO(raw),
                dtype=dtype,
                always_2d=always_2d,
                start=start,
                frames=frames,
            )
    raise FileNotFoundError(path)
