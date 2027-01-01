"""What is on disk: the models, indexes, audio and datasets the interfaces list.

Filesystem only, no torch, so both the Gradio tabs and the Qt interface can
call it to fill a dropdown.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from rvc.lib.model_bundle import (
    RECTIFIED_KIND,
    RVC_KIND,
    SOVITS_DIFFUSION_KIND,
    SOVITS_GAN_KIND,
    TRAINING_ARTIFACT_DIRS,
    bundle_kinds,
    is_model_bundle,
    is_model_file,
    stored_kind,
    walk_models,
)
from rvc.lib.paths import (
    AUDIO_DIR,
    CUSTOM_PRETRAINED_DIR,
    DATASET_DIR,
    LOGS_DIR,
    MODELS_DIR,
    ROOT,
)

RECTIFIED_PRETRAINED_DIR = MODELS_DIR / "pretraineds" / "rectified"
#: The default v1 rectified-flow pretrain for each content embedder, in
#: ``RECTIFIED_PRETRAINED_DIR``; a pretrain only fits the features it was
#: trained on.
RECTIFIED_FLOW_PRETRAINS = {
    "contentvec": "pretrain_flow_contentvec.pth",
    "contentvec_tta2x": "pretrain_flow_contentvec.pth",
    "spin_v2": "pretrain_flow_spin_v2.pth",
    "spin_v2_tta2x": "pretrain_flow_spin_v2.pth",
    "kotovec": "pretrain_flow_kotovec.pth",
}
#: Default rectified-flow pretrain filenames keyed by flow version (``v1``, ``v2``, ``v3``, ``v4``).
RECTIFIED_FLOW_PRETRAINS_BY_VERSION = {
    "v1": RECTIFIED_FLOW_PRETRAINS,
    "v2": {
        "contentvec": "flow_v2_contentvec_pretrain.pth",
        "contentvec_tta2x": "flow_v2_contentvec_pretrain.pth",
        "spin_v2": "pretrain_flow_spin_v2.pth",
        "spin_v2_tta2x": "pretrain_flow_spin_v2.pth",
        "kotovec": "flow_v2_kotovec_pretrain.pth",
    },
    "v3": {
        "contentvec": "flow_v3_contentvec_pretrain.pth",
        "contentvec_tta2x": "flow_v3_contentvec_pretrain.pth",
        "spin_v2": "pretrain_flow_spin_v2.pth",
        "spin_v2_tta2x": "pretrain_flow_spin_v2.pth",
        "kotovec": "flow_v3_kotovec_pretrain.pth",
    },
    "v4": {
        "contentvec": "flow_v4_contentvec_pretrain.pth",
        "contentvec_tta2x": "flow_v4_contentvec_pretrain.pth",
        "spin_v2": "flow_v4_spin_v2_pretrain.pth",
        "spin_v2_tta2x": "flow_v4_spin_v2_pretrain.pth",
        "kotovec": "flow_v4_kotovec_pretrain.pth",
    },
}
#: Rectified flow pretrains currently published in ShiroRVC-Resources.
PUBLISHED_RECTIFIED_FLOW_PRETRAINS = frozenset(
    {
        "pretrain_flow_contentvec.pth",
        "flow_v2_contentvec_pretrain.pth",
        "flow_v3_contentvec_pretrain.pth",
    }
)
#: Ratio from each embedder's output frame rate to the 100 Hz feature rate.
#: ``*_tta2x`` embedders interleave a half-stride pass so they land at 100 Hz.
EMBEDDER_UPSAMPLE_FACTORS = {
    "contentvec": 2,
    "contentvec_tta2x": 1,
    "spin_v2": 2,
    "spin_v2_tta2x": 1,
    "kotovec": 1,
}
#: Hop of each embedder in 16 kHz samples.
EMBEDDER_HOPS_16K = {
    "contentvec": 320,
    "contentvec_tta2x": 160,
    "spin_v2": 320,
    "spin_v2_tta2x": 160,
    "kotovec": 160,
}
#: Feature-space family for pretrain compatibility; ``*_tta2x`` runs the base
#: checkpoint with 2x TTA, so it shares that checkpoint's feature space.
EMBEDDER_FAMILIES = {
    "contentvec": "contentvec",
    "contentvec_tta2x": "contentvec",
    "spin_v2": "spin_v2",
    "spin_v2_tta2x": "spin_v2",
    "kotovec": "kotovec",
}


def embedder_upsample_factor(embedder_model: str, default: int = 2) -> int:
    """Factor needed to bring ``embedder_model``'s output frames to 100 Hz."""
    return EMBEDDER_UPSAMPLE_FACTORS.get(embedder_model, default)


def embedder_hop_16k(embedder_model: str, default: int = 320) -> int:
    """Stride of ``embedder_model``'s output frames in 16 kHz samples."""
    return EMBEDDER_HOPS_16K.get(embedder_model, default)


def embedder_family(embedder_model: str) -> str:
    """Canonical feature-space name for ``embedder_model``."""
    return EMBEDDER_FAMILIES.get(embedder_model, embedder_model)
#: The vocoder a flow trains and renders with when none is picked.
RECTIFIED_DEFAULT_VOCODER = "nagi_stft_48k_hop480_128bin_vocoder.pth"

AUDIO_EXTENSIONS = (
    ".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".mp4",
    ".aac", ".alac", ".wma", ".aiff", ".webm", ".ac3",
)

#: Suffix a converted file gets, and what tells outputs apart from inputs.
OUTPUT_SUFFIX = "_output"

_EPOCH_RE = re.compile(r"_(\d+)e_(\d+)s", re.IGNORECASE)
_TRAINING_DIR_PREFIXES = (".", "mute", "reference")


def is_audio_file(name: str | os.PathLike[str]) -> bool:
    return str(name).lower().endswith(AUDIO_EXTENSIONS)


def relative(path: str | os.PathLike[str]) -> str:
    """``path`` relative to the application root when it is inside it.

    ``abspath`` rather than ``resolve``, so a symlinked ``logs/`` still lists
    as ``logs/...``.
    """
    try:
        return str(Path(os.path.abspath(path)).relative_to(ROOT))
    except ValueError:
        return str(path)


def sort_key(path: str) -> tuple:
    """Order checkpoints by ``_<epoch>e_<step>s``, so ``_100e`` follows ``_20e``."""
    name = Path(path).name
    folder = Path(path).parent.name.lower()
    match = _EPOCH_RE.search(name)
    if match:
        return (folder, int(match.group(1)), int(match.group(2)), name.lower())
    return (folder, -1, -1, name.lower())


def list_models(
    logs_dir: Path = LOGS_DIR,
    *,
    bundles: bool = True,
    training_checkpoints: bool = False,
) -> list[str]:
    """Voice models under ``logs_dir``, ordered by training progress.

    ``training_checkpoints`` adds the trainer's own ``G_*``/``D_*`` files.
    """
    found = []
    for dirpath, _dirnames, filenames in walk_models(logs_dir):
        for name in filenames:
            if not is_model_file(name):
                continue
            path = os.path.join(dirpath, name)
            if is_model_bundle(name):
                if not bundles or RVC_KIND not in bundle_kinds(path):
                    continue
            else:
                if not training_checkpoints and name.startswith(("G_", "D_")):
                    continue
                if stored_kind(path) in (SOVITS_GAN_KIND, SOVITS_DIFFUSION_KIND):
                    continue
            found.append(relative(path))
    return sorted(found, key=sort_key)


def list_bundles(logs_dir: Path = LOGS_DIR, kind: str | None = None) -> list[str]:
    """Bundles under ``logs_dir``; with ``kind``, those holding a model of it."""
    found = []
    for dirpath, _dirnames, filenames in walk_models(logs_dir):
        for name in filenames:
            path = os.path.join(dirpath, name)
            if is_model_bundle(name) and (kind is None or kind in bundle_kinds(path)):
                found.append(relative(path))
    return sorted(found, key=sort_key)


def list_root_flows(logs_dir: Path = LOGS_DIR) -> list[str]:
    """Rectified-flow models kept where RVC models are, at an experiment's
    root rather than in its ``flow`` folder, told from the RVC models beside
    them by what the file says it is: a flow trained elsewhere need not be
    named like this fork's exports."""
    found = []
    for dirpath, _dirnames, filenames in walk_models(logs_dir):
        for name in filenames:
            path = os.path.join(dirpath, name)
            if name.endswith(".pth") and not name.startswith(("G_", "D_", "F_")) and stored_kind(path) == RECTIFIED_KIND:
                found.append(relative(path))
    return sorted(found, key=sort_key)


_SOVITS_ROOT_SKIP = TRAINING_ARTIFACT_DIRS | {"dataset", "filelists"}


def list_root_sovits_gan_models(logs_dir: Path = LOGS_DIR) -> list[str]:
    """so-vits-svc 4.1 GAN checkpoints sitting outside a ``sovits/`` subfolder
    (e.g. directly inside ``logs/<experiment>/``), told apart from RVC and
    Rectified checkpoints by what the file contains."""
    found = []
    for dirpath, _dirnames, filenames in walk_models(logs_dir, skip=_SOVITS_ROOT_SKIP):
        for name in filenames:
            if not name.endswith(".pth") or name == "G_0.pth" or name.startswith("D_"):
                continue
            path = os.path.join(dirpath, name)
            if stored_kind(path) == SOVITS_GAN_KIND:
                found.append(relative(path))
    return sorted(found, key=sort_key)


def list_root_sovits_diffusion_models(logs_dir: Path = LOGS_DIR) -> list[str]:
    """so-vits-svc 4.1 Diffusion checkpoints sitting outside a ``sovits/``
    subfolder (e.g. directly inside ``logs/<experiment>/`` or
    ``logs/<experiment>/diffusion/``)."""
    found = []
    for dirpath, _dirnames, filenames in walk_models(logs_dir, skip=_SOVITS_ROOT_SKIP):
        for name in filenames:
            if (
                not name.endswith((".pt", ".pth"))
                or name == "model_0.pt"
                or name.endswith(".wav.soft.pt")
                or name.startswith("kmeans_")
            ):
                continue
            path = os.path.join(dirpath, name)
            if stored_kind(path) == SOVITS_DIFFUSION_KIND:
                found.append(relative(path))
    return sorted(found, key=sort_key)


def list_indexes(logs_dir: Path = LOGS_DIR) -> list[str]:
    """Retrieval indexes under ``logs_dir``, without the ``trained_*`` intermediates."""
    found = []
    for dirpath, _dirnames, filenames in walk_models(logs_dir):
        for name in filenames:
            if name.endswith(".index") and "trained" not in name:
                found.append(relative(os.path.join(dirpath, name)))
    return sorted(found)


def guess_index_for(model_path: str) -> str:
    """The index that belongs to a checkpoint, or ``""``.

    The only index in the model's folder, or else the one whose name contains
    the model's name up to the first underscore.
    """
    if not model_path or is_model_bundle(model_path):
        return ""
    folder = (ROOT / model_path).parent
    try:
        candidates = sorted(
            p for p in folder.glob("*.index") if "trained" not in p.name
        )
    except OSError:
        return ""
    if len(candidates) == 1:
        return relative(candidates[0])
    stem = Path(model_path).stem.split("_")[0].lower()
    for candidate in candidates:
        if stem and stem in candidate.name.lower():
            return relative(candidate)
    return ""


def list_audios(audio_dir: Path = AUDIO_DIR) -> list[str]:
    """Inputs sitting directly in ``audio_dir``, conversion results left out."""
    if not audio_dir.is_dir():
        return []
    return sorted(
        relative(p)
        for p in audio_dir.iterdir()
        if p.is_file() and is_audio_file(p.name) and OUTPUT_SUFFIX not in p.stem
    )


def list_outputs(audio_dir: Path = AUDIO_DIR) -> list[Path]:
    """Conversion results in ``audio_dir`` and below."""
    if not audio_dir.is_dir():
        return []
    return [
        p for p in audio_dir.rglob("*")
        if p.is_file() and is_audio_file(p.name) and OUTPUT_SUFFIX in p.name
    ]


def default_output_path(input_path: str, audio_dir: Path = AUDIO_DIR) -> str:
    """``<audio_dir>/<input stem>_output.wav``."""
    stem = Path(input_path).name.rsplit(".", 1)[0]
    return str(audio_dir / f"{stem}{OUTPUT_SUFFIX}.wav")


def list_training_models(logs_dir: Path = LOGS_DIR) -> list[str]:
    """Experiment folders under ``logs_dir``."""
    if not logs_dir.is_dir():
        return []
    return sorted(
        entry.name
        for entry in logs_dir.iterdir()
        if entry.is_dir()
        and not entry.name.startswith(_TRAINING_DIR_PREFIXES)
        and entry.name not in ("zips", "sovits")
    )


#: The embedder of an experiment extracted for the vocoder alone: pitch only.
NO_EMBEDDER = "none"


def experiment_embedder(model_name: str, logs_dir: Path = LOGS_DIR) -> str:
    """The content embedder an experiment was extracted with; contentvec
    before extraction has written it."""
    try:
        with open(Path(logs_dir) / model_name / "model_info.json", encoding="utf-8") as handle:
            return json.load(handle).get("embedder_model", "contentvec")
    except (OSError, ValueError):
        return "contentvec"


def default_vocoder(paths: list[str]) -> str | None:
    """``RECTIFIED_DEFAULT_VOCODER`` among ``paths``, else the newest of them;
    None when there is none."""
    paths = list(paths)
    for path in paths:
        if os.path.basename(path) == RECTIFIED_DEFAULT_VOCODER:
            return path
    return max(paths, key=sort_key) if paths else None


def flow_pretrain_filename(embedder: str, flow_version: str = "v2") -> str:
    """Expected default rectified-flow pretrain filename for ``embedder`` and ``flow_version``."""
    table = RECTIFIED_FLOW_PRETRAINS_BY_VERSION.get(str(flow_version).lower(), RECTIFIED_FLOW_PRETRAINS)
    return table.get(embedder, "")


def default_flow_pretrain(
    embedder: str,
    root: Path = RECTIFIED_PRETRAINED_DIR,
    flow_version: str = "v2",
) -> str:
    """The default rectified-flow pretrain for ``embedder`` (and ``flow_version``) when on disk, else ""."""
    name = flow_pretrain_filename(embedder, flow_version)
    path = Path(root) / name if name else None
    return relative(path) if path is not None and path.is_file() else ""


def list_experiment_speakers(model_name: str, logs_dir: Path = LOGS_DIR) -> list[int]:
    """Speaker ids with extracted features in ``logs/<model_name>/``.

    Read from the ``<sid>_<file>_<slice>`` feature filenames, so faiss and
    scikit-learn stay out of a dropdown refresh.  Mirrors
    ``rvc.train.process.extract_index.available_speakers``.
    """
    if not model_name:
        return []
    feature_dir = logs_dir / model_name / "extracted"
    if not feature_dir.is_dir():
        return []
    found = set()
    meta_path = feature_dir / "shard_meta.json"
    if meta_path.is_file():
        try:
            with open(meta_path, encoding="utf-8") as handle:
                for sid in json.load(handle).get("speakers", ()):
                    found.add(int(sid))
        except (OSError, ValueError):
            pass
    for entry in feature_dir.iterdir():
        if entry.suffix != ".npy":
            continue
        try:
            found.add(int(entry.name.split("_", 1)[0]))
        except ValueError:
            continue
    return sorted(found)


def list_custom_pretraineds(kind: str, root: Path = CUSTOM_PRETRAINED_DIR) -> list[str]:
    """User-supplied pretrained weights, ``kind`` being ``"G"`` or ``"D"``.

    ``kind`` has to stand as its own letter in the filename, which takes
    ``G_48k.pth`` and ``f0G40k.pth`` but not ``D_Giga.pth``.
    """
    if not root.is_dir():
        return []
    pattern = re.compile(rf"(?<![a-z]){re.escape(kind)}(?![a-z])", re.IGNORECASE)
    return sorted(
        relative(path)
        for path in root.rglob("*.pth")
        if path.is_file() and pattern.search(path.stem)
    )


def list_dataset_folders(root: Path = DATASET_DIR) -> list[str]:
    """Folders directly under ``root`` with audio anywhere inside them.

    Subfolders are speakers of that dataset to the preprocessor, so they are
    not offered as datasets of their own.
    """
    if not root.is_dir():
        return []
    return sorted(
        relative(candidate)
        for candidate in root.iterdir()
        if candidate.is_dir()
        and any(
            entry.is_file() and is_audio_file(entry.name)
            for entry in candidate.rglob("*")
        )
    )
