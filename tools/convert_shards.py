"""Convert an experiment inside ``logs/`` between loose files and binary shards.

Supports bidirectional lossless conversion (with live progress bars and
crash-safe resume) for:
- ``sliced_audios/`` (loose ``.flac``/``.wav`` <-> sequential audio shards)
- ``extracted/`` (loose ``.npy`` <-> sequential feature shards, preserving fp32/fp16/int8)
- ``f0_voiced/`` (loose ``.npy`` <-> sequential F0 shards)

Examples::

    python tools/convert_shards.py my_model --to shards
    python tools/convert_shards.py my_model --to files
    python tools/convert_shards.py logs/my_model --to shards --targets audios,features
    python tools/convert_shards.py my_model --to files --keep-source
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import soundfile as sf

from rvc.lib.audio_io import (
    AUDIO_EXTENSIONS,
    AUDIO_SHARD_INDEX_FILENAME,
    AUDIO_SHARD_META_FILENAME,
    AudioShardReader,
    AudioShardWriter,
    clear_audio_shard_cache,
    consolidate_audio_shards,
)
from rvc.lib.feature_io import (
    SHARD_INDEX_FILENAME,
    SHARD_META_FILENAME,
    ExtractedShardReader,
    ExtractedShardWriter,
    F0ShardReader,
    F0ShardWriter,
    clear_scale_cache,
    consolidate_f0_shards,
    consolidate_feature_shards,
)
from rvc.lib.paths import LOGS_DIR
from rvc.lib.terminal import info, progress_task, success

_SHARD_ARTIFACT_RE = re.compile(r"^(?:shard_w\d+_\d+\.bin|index_w\d+\.jsonl)$")
VALID_TARGETS = ("audios", "features", "f0")
TAG = "[SHARDS]"
_PREFETCH_BATCH = 256


def resolve_experiment_dir(experiment: str, logs_dir: str | Path = LOGS_DIR) -> Path:
    """Resolve an experiment name (under ``logs/``) or direct path to its folder."""
    direct = Path(experiment)
    if direct.is_dir():
        return direct.resolve()
    candidate = Path(logs_dir) / experiment
    if candidate.is_dir():
        return candidate.resolve()
    raise FileNotFoundError(
        f"Experiment folder not found: tried '{direct}' and '{candidate}'."
    )


def _remove_shard_artifacts(directory: Path) -> int:
    removed = 0
    for name in list(os.listdir(directory)):
        if (
            _SHARD_ARTIFACT_RE.match(name)
            or name in (SHARD_INDEX_FILENAME, SHARD_META_FILENAME, AUDIO_SHARD_INDEX_FILENAME, AUDIO_SHARD_META_FILENAME)
        ):
            os.remove(directory / name)
            removed += 1
    return removed


def _has_shards(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    if (directory / SHARD_INDEX_FILENAME).is_file():
        return True
    return any(_SHARD_ARTIFACT_RE.match(n) for n in os.listdir(directory))


def _scan_loose(directory: Path, predicate) -> list[str]:
    names: list[str] = []
    with os.scandir(directory) as it:
        for entry in it:
            if entry.is_file() and predicate(entry.name):
                names.append(entry.name)
    names.sort()
    return names


def _remove_files(directory: Path, names: list[str], label: str) -> None:
    if not names:
        return
    with progress_task(len(names), label) as (prog, task):
        for idx, fname in enumerate(names, 1):
            try:
                os.remove(directory / fname)
            except FileNotFoundError:
                pass
            if idx % 256 == 0 or idx == len(names):
                prog.update(task, completed=idx)


# ---------------------------------------------------------------------------
# sliced_audios/
# ---------------------------------------------------------------------------

def _read_audio_item(args: tuple[Path, str]) -> tuple[str, str, bytes, int, int]:
    audio_dir, fname = args
    raw = (audio_dir / fname).read_bytes()
    meta = sf.info(io.BytesIO(raw))
    stem, ext = os.path.splitext(fname)
    return stem, ext, raw, int(meta.frames), int(meta.samplerate)


def pack_audio_dir(
    audio_dir: Path,
    shard_bytes: int,
    keep_source: bool = False,
    dry_run: bool = False,
    workers: int = 4,
) -> dict:
    if not audio_dir.is_dir():
        return {"target": "audios", "status": "missing", "count": 0}
    info(f"Scanning {audio_dir}...", tag=TAG)
    loose = _scan_loose(audio_dir, lambda n: n.lower().endswith(AUDIO_EXTENSIONS))
    if not loose:
        return {"target": "audios", "status": "skipped (no loose audio files)", "count": 0}

    clear_audio_shard_cache()
    already_sharded: set[str] = set()
    if _has_shards(audio_dir):
        reader = AudioShardReader(str(audio_dir))
        try:
            already_sharded = set(reader.stems_with_ext().keys())
        finally:
            reader.close()
            clear_audio_shard_cache()

    pending = [fn for fn in loose if os.path.splitext(fn)[0] not in already_sharded]
    if dry_run:
        return {
            "target": "audios",
            "status": f"dry-run (files -> shards, {len(pending)} pending / {len(already_sharded)} already sharded)",
            "count": len(loose),
        }

    written = 0
    if pending:
        if already_sharded:
            info(
                f"Resuming audios: {len(already_sharded)} already in shards, {len(pending)} remaining.",
                tag=TAG,
            )
        pool_workers = max(1, int(workers))
        with (
            AudioShardWriter(str(audio_dir), worker_id=0, shard_bytes=shard_bytes) as writer,
            ThreadPoolExecutor(max_workers=pool_workers) as pool,
            progress_task(len(pending), "Packing audios") as (prog, task),
        ):
            for start in range(0, len(pending), _PREFETCH_BATCH):
                batch = pending[start : start + _PREFETCH_BATCH]
                for stem, ext, raw, frames, sr in pool.map(
                    _read_audio_item, ((audio_dir, fn) for fn in batch)
                ):
                    writer.write_bytes(stem, ext, raw, frames, sr)
                    written += 1
                    if written % 64 == 0 or written == len(pending):
                        prog.update(task, completed=written)

    total = consolidate_audio_shards(str(audio_dir))
    expected_total = len(already_sharded) + written
    if total < expected_total:
        raise RuntimeError(
            f"Audio shard consolidation mismatch in {audio_dir}: expected {expected_total}, indexed {total}."
        )
    if not keep_source:
        _remove_files(audio_dir, loose, "Removing loose audios")
    return {"target": "audios", "status": "files -> shards", "count": len(loose)}


def unpack_audio_dir(
    audio_dir: Path,
    keep_source: bool = False,
    dry_run: bool = False,
) -> dict:
    if not audio_dir.is_dir() or not _has_shards(audio_dir):
        return {"target": "audios", "status": "skipped (no audio shards)", "count": 0}

    clear_audio_shard_cache()
    reader = AudioShardReader(str(audio_dir))
    try:
        items = sorted(reader.stems_with_ext().items())
        if not items:
            return {"target": "audios", "status": "skipped (empty audio shards)", "count": 0}
        if dry_run:
            return {"target": "audios", "status": "dry-run (shards -> files)", "count": len(items)}

        written = 0
        with progress_task(len(items), "Unpacking audios") as (prog, task):
            for stem, fname in items:
                raw = reader.read_bytes(stem)
                if raw is None:
                    raise RuntimeError(f"Missing sharded audio payload for stem '{stem}'.")
                out_path = audio_dir / fname
                tmp_path = audio_dir / (fname + ".tmp")
                tmp_path.write_bytes(raw)
                os.replace(tmp_path, out_path)
                written += 1
                if written % 64 == 0 or written == len(items):
                    prog.update(task, completed=written)
    finally:
        reader.close()
        clear_audio_shard_cache()

    if not keep_source:
        _remove_shard_artifacts(audio_dir)
    return {"target": "audios", "status": "shards -> files", "count": written}


# ---------------------------------------------------------------------------
# extracted/
# ---------------------------------------------------------------------------

def _read_feature_item(args: tuple[Path, str]) -> tuple[str, np.ndarray]:
    feature_dir, fname = args
    arr = np.load(feature_dir / fname, allow_pickle=False)
    return fname[:-4], arr


def pack_feature_dir(
    feature_dir: Path,
    shard_bytes: int,
    keep_source: bool = False,
    dry_run: bool = False,
    workers: int = 4,
) -> dict:
    if not feature_dir.is_dir():
        return {"target": "features", "status": "missing", "count": 0}
    info(f"Scanning {feature_dir}...", tag=TAG)
    loose = _scan_loose(feature_dir, lambda n: n.endswith(".npy"))
    if not loose:
        return {"target": "features", "status": "skipped (no loose .npy files)", "count": 0}

    clear_scale_cache()
    already_sharded: set[str] = set()
    if _has_shards(feature_dir):
        reader = ExtractedShardReader(str(feature_dir))
        try:
            already_sharded = set(reader.stems())
        finally:
            reader.close()
            clear_scale_cache()

    pending = [fn for fn in loose if fn[:-4] not in already_sharded]
    if dry_run:
        return {
            "target": "features",
            "status": f"dry-run (files -> shards, {len(pending)} pending / {len(already_sharded)} already sharded)",
            "count": len(loose),
        }

    written = 0
    if pending:
        if already_sharded:
            info(
                f"Resuming features: {len(already_sharded)} already in shards, {len(pending)} remaining.",
                tag=TAG,
            )
        pool_workers = max(1, int(workers))
        with (
            ExtractedShardWriter(str(feature_dir), worker_id=0, shard_bytes=shard_bytes) as writer,
            ThreadPoolExecutor(max_workers=pool_workers) as pool,
            progress_task(len(pending), "Packing features") as (prog, task),
        ):
            for start in range(0, len(pending), _PREFETCH_BATCH):
                batch = pending[start : start + _PREFETCH_BATCH]
                for stem, arr in pool.map(
                    _read_feature_item, ((feature_dir, fn) for fn in batch)
                ):
                    writer.write_raw(stem, arr)
                    written += 1
                    if written % 64 == 0 or written == len(pending):
                        prog.update(task, completed=written)

    total = consolidate_feature_shards(str(feature_dir))
    expected_total = len(already_sharded) + written
    if total < expected_total:
        raise RuntimeError(
            f"Feature shard consolidation mismatch in {feature_dir}: expected {expected_total}, indexed {total}."
        )
    if not keep_source:
        _remove_files(feature_dir, loose, "Removing loose features")
    return {"target": "features", "status": "files -> shards", "count": len(loose)}


def unpack_feature_dir(
    feature_dir: Path,
    keep_source: bool = False,
    dry_run: bool = False,
) -> dict:
    if not feature_dir.is_dir() or not _has_shards(feature_dir):
        return {"target": "features", "status": "skipped (no feature shards)", "count": 0}

    clear_scale_cache()
    reader = ExtractedShardReader(str(feature_dir))
    try:
        stems = reader.stems()
        if not stems:
            return {"target": "features", "status": "skipped (empty feature shards)", "count": 0}
        if dry_run:
            return {"target": "features", "status": "dry-run (shards -> files)", "count": len(stems)}

        written = 0
        with progress_task(len(stems), "Unpacking features") as (prog, task):
            for stem in stems:
                view = reader.open_view(stem)
                if view is None:
                    raise RuntimeError(f"Missing sharded feature payload for stem '{stem}'.")
                out_path = feature_dir / f"{stem}.npy"
                tmp_path = feature_dir / f"{stem}.tmp.npy"
                np.save(tmp_path, np.array(view, copy=True), allow_pickle=False)
                os.replace(tmp_path, out_path)
                written += 1
                if written % 64 == 0 or written == len(stems):
                    prog.update(task, completed=written)
    finally:
        reader.close()
        clear_scale_cache()

    if not keep_source:
        _remove_shard_artifacts(feature_dir)
    return {"target": "features", "status": "shards -> files", "count": written}


# ---------------------------------------------------------------------------
# f0_voiced/
# ---------------------------------------------------------------------------

def _read_f0_item(args: tuple[Path, str]) -> tuple[str, np.ndarray]:
    f0_dir, fname = args
    arr = np.load(f0_dir / fname, allow_pickle=False)
    return fname, arr


def pack_f0_dir(
    f0_dir: Path,
    shard_bytes: int,
    keep_source: bool = False,
    dry_run: bool = False,
    workers: int = 4,
) -> dict:
    if not f0_dir.is_dir():
        return {"target": "f0", "status": "missing", "count": 0}
    info(f"Scanning {f0_dir}...", tag=TAG)
    loose = _scan_loose(f0_dir, lambda n: n.endswith(".npy"))
    if not loose:
        return {"target": "f0", "status": "skipped (no loose .npy files)", "count": 0}

    clear_scale_cache()
    already_sharded: set[str] = set()
    if _has_shards(f0_dir):
        reader = F0ShardReader(str(f0_dir))
        try:
            already_sharded = set(reader.files_by_stem().values())
        finally:
            reader.close()
            clear_scale_cache()

    pending = [fn for fn in loose if fn not in already_sharded]
    if dry_run:
        return {
            "target": "f0",
            "status": f"dry-run (files -> shards, {len(pending)} pending / {len(already_sharded)} already sharded)",
            "count": len(loose),
        }

    written = 0
    if pending:
        if already_sharded:
            info(
                f"Resuming f0: {len(already_sharded)} already in shards, {len(pending)} remaining.",
                tag=TAG,
            )
        pool_workers = max(1, int(workers))
        with (
            F0ShardWriter(str(f0_dir), worker_id=0, shard_bytes=shard_bytes) as writer,
            ThreadPoolExecutor(max_workers=pool_workers) as pool,
            progress_task(len(pending), "Packing f0") as (prog, task),
        ):
            for start in range(0, len(pending), _PREFETCH_BATCH):
                batch = pending[start : start + _PREFETCH_BATCH]
                for fname, arr in pool.map(
                    _read_f0_item, ((f0_dir, fn) for fn in batch)
                ):
                    writer.write(fname, arr)
                    written += 1
                    if written % 128 == 0 or written == len(pending):
                        prog.update(task, completed=written)

    total = consolidate_f0_shards(str(f0_dir))
    expected_total = len(already_sharded) + written
    if total < expected_total:
        raise RuntimeError(
            f"F0 shard consolidation mismatch in {f0_dir}: expected {expected_total}, indexed {total}."
        )
    if not keep_source:
        _remove_files(f0_dir, loose, "Removing loose f0")
    return {"target": "f0", "status": "files -> shards", "count": len(loose)}


def unpack_f0_dir(
    f0_dir: Path,
    keep_source: bool = False,
    dry_run: bool = False,
) -> dict:
    if not f0_dir.is_dir() or not _has_shards(f0_dir):
        return {"target": "f0", "status": "skipped (no f0 shards)", "count": 0}

    clear_scale_cache()
    reader = F0ShardReader(str(f0_dir))
    try:
        items = sorted(reader.files_by_stem().items())
        if not items:
            return {"target": "f0", "status": "skipped (empty f0 shards)", "count": 0}
        if dry_run:
            return {"target": "f0", "status": "dry-run (shards -> files)", "count": len(items)}

        written = 0
        with progress_task(len(items), "Unpacking f0") as (prog, task):
            for stem, fname in items:
                view = reader.open_view(stem)
                if view is None:
                    raise RuntimeError(f"Missing sharded F0 payload for stem '{stem}'.")
                out_path = f0_dir / fname
                tmp_path = f0_dir / (fname + ".tmp.npy")
                np.save(tmp_path, np.array(view, copy=True), allow_pickle=False)
                os.replace(tmp_path, out_path)
                written += 1
                if written % 128 == 0 or written == len(items):
                    prog.update(task, completed=written)
    finally:
        reader.close()
        clear_scale_cache()

    if not keep_source:
        _remove_shard_artifacts(f0_dir)
    return {"target": "f0", "status": "shards -> files", "count": written}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def convert_experiment(
    experiment: str,
    to: str,
    targets: tuple[str, ...] | list[str] = VALID_TARGETS,
    shard_mb: int = 1024,
    keep_source: bool = False,
    dry_run: bool = False,
    logs_dir: str | Path = LOGS_DIR,
    workers: int = 4,
) -> list[dict]:
    """Convert an experiment folder under ``logs/`` to ``'shards'`` or ``'files'``."""
    mode = str(to).strip().lower()
    if mode not in ("shards", "files"):
        raise ValueError(f"Unsupported target format {to!r}; expected 'shards' or 'files'.")
    exp_dir = resolve_experiment_dir(experiment, logs_dir=logs_dir)
    shard_bytes = max(1, int(shard_mb)) * 1024 * 1024

    results: list[dict] = []
    for target in targets:
        if target == "audios":
            if mode == "shards":
                res = pack_audio_dir(
                    exp_dir / "sliced_audios",
                    shard_bytes,
                    keep_source=keep_source,
                    dry_run=dry_run,
                    workers=workers,
                )
            else:
                res = unpack_audio_dir(
                    exp_dir / "sliced_audios", keep_source=keep_source, dry_run=dry_run
                )
        elif target == "features":
            if mode == "shards":
                res = pack_feature_dir(
                    exp_dir / "extracted",
                    shard_bytes,
                    keep_source=keep_source,
                    dry_run=dry_run,
                    workers=workers,
                )
            else:
                res = unpack_feature_dir(
                    exp_dir / "extracted", keep_source=keep_source, dry_run=dry_run
                )
        elif target == "f0":
            if mode == "shards":
                res = pack_f0_dir(
                    exp_dir / "f0_voiced",
                    shard_bytes,
                    keep_source=keep_source,
                    dry_run=dry_run,
                    workers=workers,
                )
            else:
                res = unpack_f0_dir(
                    exp_dir / "f0_voiced", keep_source=keep_source, dry_run=dry_run
                )
        else:
            raise ValueError(f"Unknown target {target!r}; expected subset of {VALID_TARGETS}.")
        results.append(res)
    return results


def _parse_targets(raw: str) -> list[str]:
    text = raw.strip().lower()
    if text == "all":
        return list(VALID_TARGETS)
    chosen = [part.strip() for part in text.split(",") if part.strip()]
    invalid = [t for t in chosen if t not in VALID_TARGETS]
    if invalid:
        raise argparse.ArgumentTypeError(
            f"Invalid target(s): {', '.join(invalid)}. Valid: all, {', '.join(VALID_TARGETS)}."
        )
    return chosen


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a ShiroRVC experiment inside logs/ between loose files "
            "(FLAC/WAV + .npy) and sequential binary shards."
        )
    )
    parser.add_argument(
        "experiment",
        help="Experiment name inside logs/ (e.g. my_model) or full path to the experiment folder.",
    )
    parser.add_argument(
        "--to",
        choices=("shards", "files"),
        required=True,
        help="Target storage format: 'shards' packs loose files; 'files' unpacks shards.",
    )
    parser.add_argument(
        "--targets",
        type=_parse_targets,
        default="all",
        help="Comma-separated subset of: all, audios, features, f0 (default: all).",
    )
    parser.add_argument(
        "--shard-mb",
        type=int,
        default=1024,
        help="Maximum shard file size in MiB when packing to shards (default: 1024).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel reader threads when packing loose files into shards (default: 4).",
    )
    parser.add_argument(
        "--keep-source",
        action="store_true",
        help="Keep the original files/shards instead of deleting them after verified conversion.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be converted without writing or deleting anything.",
    )
    args = parser.parse_args(argv)
    targets = _parse_targets(args.targets) if isinstance(args.targets, str) else args.targets

    exp_dir = resolve_experiment_dir(args.experiment)
    print(f"Experiment: {exp_dir}", flush=True)
    results = convert_experiment(
        str(exp_dir),
        to=args.to,
        targets=targets,
        shard_mb=args.shard_mb,
        keep_source=args.keep_source,
        dry_run=args.dry_run,
        workers=args.workers,
    )
    for res in results:
        success(f"[{res['target']:>8}] {res['status']} ({res['count']} items)", tag=TAG)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
