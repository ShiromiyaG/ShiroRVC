"""Shared paths, catalog helpers, and config templates for so-vits-svc 4.1."""

from __future__ import annotations

import glob
import json
import os
import re
from pathlib import Path

import yaml

from rvc.lib.catalog import (
    is_audio_file,
    list_root_sovits_diffusion_models,
    list_root_sovits_gan_models,
    relative,
)
from rvc.lib.model_bundle import SOVITS_DIFFUSION_KIND, stored_kind
from rvc.lib.paths import LOGS_DIR, MODELS_DIR, ROOT

#: Subfolder inside ``logs/<model_name>/`` for so-vits-svc 4.1 experiments,
#: mirroring Rectified's ``logs/<model_name>/flow`` layout.
SOVITS_SUBDIR = "sovits"
#: Base logs directory for so-vits-svc 4.1 experiments (``logs/<model_name>/sovits``).
SOVITS_LOGS_DIR = LOGS_DIR
#: Pretrained checkpoints for so-vits-svc 4.1 (G_0.pth, D_0.pth, model_0.pt, nsf_hifigan/).
SOVITS_PRETRAIN_DIR = MODELS_DIR / "pretraineds" / "sovits"
#: Default pretrain filenames hosted at ShiroRVC-Resources/so-vits-svc-4-1.
SOVITS_DEFAULT_PRETRAINS = {
    "gan_g": "G_0.pth",
    "gan_d": "D_0.pth",
    "diffusion": "model_0.pt",
}
#: Default Diffusion NSF-HiFiGAN vocoder hosted at ShiroRVC-Resources/vocoders.
SOVITS_DEFAULT_VOCODER = "pc_nsf_hifigan_44.1k_hop512_128bin_vocoder.pth"
#: Shipped config templates copied into each new experiment.
TEMPLATE_DIR = Path(__file__).resolve().parent / "configs_template"

SPEECH_ENCODERS = ("vec768l12_tta2x", "vec768l12")
INFER_SPEECH_ENCODERS = ("auto", *SPEECH_ENCODERS)
DEFAULT_SPEECH_ENCODER = "vec768l12_tta2x"
ENCODER_DIMS = {
    "vec768l12_tta2x": 768,
    "vec768l12": 768,
}
F0_PREDICTORS = ("rmvpe", "fcpe", "crepe", "crepe-tiny", "swiftf0", "hspe", "hybrid")
DIFFUSION_SAMPLERS = ("dpm-solver++", "dpm-solver", "ddim", "pndm", "unipc")
UNIT_INTERPOLATE_MODES = ("nearest", "left", "linear")
DEFAULT_SAMPLE_RATE = 44100
#: Default final LR ratios (matching Classic RVC GAN 0.25 and Rectified Flow 0.1).
DEFAULT_GAN_LR_FINAL_RATIO = 0.25
DEFAULT_DIFF_LR_FINAL_RATIO = 0.1


class DotDict(dict):
    """Attribute-accessible dict used by so-vits-svc diffusion configs."""

    def __getattr__(self, key):
        val = self.get(key)
        return DotDict(val) if isinstance(val, dict) else val

    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


def load_yaml_config(path: str | Path) -> DotDict:
    with open(path, encoding="utf-8") as fh:
        return DotDict(yaml.safe_load(fh) or {})


def save_yaml_config(path: str | Path, config: dict) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(dict(config), fh, sort_keys=False)


def resolve_device(gpu: str = "0"):
    import torch

    gpu_id = str(gpu).split("-")[0].strip()
    if torch.cuda.is_available() and gpu_id.isdigit():
        return torch.device(f"cuda:{int(gpu_id)}")
    return torch.device("cpu")


def experiment_dir(model_name: str) -> Path:
    """``logs/<model_name>/sovits``."""
    return SOVITS_LOGS_DIR / model_name / SOVITS_SUBDIR


def dataset_dir(model_name: str) -> Path:
    return experiment_dir(model_name) / "dataset" / "44k"


def filelists_dir(model_name: str) -> Path:
    return experiment_dir(model_name) / "filelists"


def gan_config_path(model_name: str) -> Path:
    return experiment_dir(model_name) / "config.json"


def diffusion_dir(model_name: str) -> Path:
    return experiment_dir(model_name) / "diffusion"


def diffusion_config_path(model_name: str) -> Path:
    return diffusion_dir(model_name) / "config.yaml"


def default_nsf_hifigan_path() -> str:
    """Default NSF-HiFiGAN vocoder for so-vits-svc 4.1 diffusion and enhancer.

    Prefers ``rvc/models/vocoders/pc_nsf_hifigan_44.1k_hop512_128bin_vocoder.pth``,
    falling back to an existing OpenVPI ``nsf_hifigan/model`` or the ``_ft_``
    export if already present on disk.
    """
    primary = MODELS_DIR / "vocoders" / SOVITS_DEFAULT_VOCODER
    candidates = [
        primary,
        SOVITS_PRETRAIN_DIR / "nsf_hifigan" / "model",
        MODELS_DIR / "sovits" / "nsf_hifigan" / "model",
        MODELS_DIR / "vocoders" / "pc_nsf_hifigan_ft_44.1k_hop512_128bin_vocoder.pth",
    ]
    for path in candidates:
        if path.is_file():
            return relative(path)
    return relative(primary)


def _step_key(path: str) -> tuple:
    name = os.path.basename(path)
    match = re.search(r"(\d+)s\.[^.]+$", name) or re.search(r"(\d+)(?=\.[^.]+$)", name) or re.search(r"(\d+)", name)
    step = int(match.group(1)) if match else -1
    return (os.path.dirname(path).lower(), step, name.lower())


def _is_sovits_gan_config(path: Path) -> bool:
    """Return True if ``path`` is a so-vits-svc GAN ``config.json`` (not a Classic RVC config)."""
    if not path.is_file():
        return False
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict):
        return False
    if isinstance(data.get("spk"), dict):
        return True
    model = data.get("model")
    return isinstance(model, dict) and ("speech_encoder" in model or "ssl_dim" in model)


def _legacy_sovits_dir(root: Path) -> Path | None:
    """Read-only fallback for the older ``logs/sovits/<name>`` layout when already on disk."""
    legacy = root / SOVITS_SUBDIR
    return legacy if legacy.is_dir() else None


def list_experiments(logs_dir: Path | None = None) -> list[str]:
    root = Path(logs_dir) if logs_dir is not None else SOVITS_LOGS_DIR
    if not root.is_dir():
        return []
    return sorted(
        entry.name
        for entry in root.iterdir()
        if entry.is_dir()
        and not entry.name.startswith(".")
        and entry.name != SOVITS_SUBDIR
        and (entry / SOVITS_SUBDIR).is_dir()
    )


def list_gan_models(logs_dir: Path | None = None) -> list[str]:
    root = Path(logs_dir) if logs_dir is not None else SOVITS_LOGS_DIR
    found: list[str] = []
    if root.is_dir():
        for path in root.glob(f"*/{SOVITS_SUBDIR}/G_*.pth"):
            if path.is_file() and path.name != "G_0.pth":
                found.append(relative(path))
        for path in root.glob(f"*/{SOVITS_SUBDIR}/*.pth"):
            if (
                path.is_file()
                and not path.name.startswith(("G_", "D_"))
                and stored_kind(path) != SOVITS_DIFFUSION_KIND
            ):
                found.append(relative(path))
        # Also accept so-vits GAN checkpoints sitting at logs/<experiment>/ (root).
        found.extend(list_root_sovits_gan_models(root))
        legacy = _legacy_sovits_dir(root)
        if legacy is not None:
            for path in legacy.glob("*/G_*.pth"):
                if path.is_file() and path.name != "G_0.pth":
                    found.append(relative(path))
            for path in legacy.glob("*/*.pth"):
                if (
                    path.is_file()
                    and not path.name.startswith(("G_", "D_"))
                    and stored_kind(path) != SOVITS_DIFFUSION_KIND
                ):
                    found.append(relative(path))
    return sorted(set(found), key=_step_key)


def list_diffusion_models(logs_dir: Path | None = None) -> list[str]:
    root = Path(logs_dir) if logs_dir is not None else SOVITS_LOGS_DIR
    found: list[str] = []
    if root.is_dir():
        for path in root.glob(f"*/{SOVITS_SUBDIR}/diffusion/*.pt"):
            if path.is_file() and path.name != "model_0.pt":
                found.append(relative(path))
        for path in root.glob(f"*/{SOVITS_SUBDIR}/diffusion/*.pth"):
            if path.is_file() and stored_kind(path) == SOVITS_DIFFUSION_KIND:
                found.append(relative(path))
        for path in root.glob(f"*/{SOVITS_SUBDIR}/*.pt"):
            if (
                path.is_file()
                and path.name != "model_0.pt"
                and not path.name.startswith("kmeans_")
                and stored_kind(path) == SOVITS_DIFFUSION_KIND
            ):
                found.append(relative(path))
        for path in root.glob(f"*/{SOVITS_SUBDIR}/*.pth"):
            if path.is_file() and stored_kind(path) == SOVITS_DIFFUSION_KIND:
                found.append(relative(path))
        # Also accept so-vits diffusion models sitting at logs/<experiment>/ or logs/<experiment>/diffusion/.
        found.extend(list_root_sovits_diffusion_models(root))
        legacy = _legacy_sovits_dir(root)
        if legacy is not None:
            for path in legacy.glob("*/diffusion/*.pt"):
                if path.is_file() and path.name != "model_0.pt":
                    found.append(relative(path))
    return sorted(set(found), key=_step_key)


def list_configs(kind: str = "gan", logs_dir: Path | None = None) -> list[str]:
    root = Path(logs_dir) if logs_dir is not None else SOVITS_LOGS_DIR
    found: list[str] = []
    if root.is_dir():
        if kind == "gan":
            for path in root.glob(f"*/{SOVITS_SUBDIR}/config.json"):
                if path.is_file():
                    found.append(relative(path))
            for path in root.glob("*/config.json"):
                if _is_sovits_gan_config(path):
                    found.append(relative(path))
            legacy = _legacy_sovits_dir(root)
            if legacy is not None:
                for path in legacy.glob("*/config.json"):
                    if path.is_file():
                        found.append(relative(path))
        else:
            for pattern in (f"*/{SOVITS_SUBDIR}/diffusion/config.yaml", "*/diffusion/config.yaml", "*/config.yaml"):
                for path in root.glob(pattern):
                    if path.is_file():
                        found.append(relative(path))
            legacy = _legacy_sovits_dir(root)
            if legacy is not None:
                for path in legacy.glob("*/diffusion/config.yaml"):
                    if path.is_file():
                        found.append(relative(path))
    return sorted(set(found))


def list_cluster_or_index(logs_dir: Path | None = None) -> list[str]:
    root = Path(logs_dir) if logs_dir is not None else SOVITS_LOGS_DIR
    found: list[str] = []
    if root.is_dir():
        patterns = (
            f"*/{SOVITS_SUBDIR}/feature_and_index.pkl",
            f"*/{SOVITS_SUBDIR}/kmeans_*.pt",
            "*/feature_and_index.pkl",
            "*/kmeans_*.pt",
        )
        for pattern in patterns:
            for path in root.glob(pattern):
                if path.is_file():
                    found.append(relative(path))
        legacy = _legacy_sovits_dir(root)
        if legacy is not None:
            for pattern in ("*/feature_and_index.pkl", "*/kmeans_*.pt"):
                for path in legacy.glob(pattern):
                    if path.is_file():
                        found.append(relative(path))
    return sorted(set(found))


def default_pretrained_path(kind: str) -> Path:
    """Expected local path for a default so-vits-svc 4.1 pretrain (``gan_g``, ``gan_d``, ``diffusion``)."""
    return SOVITS_PRETRAIN_DIR / SOVITS_DEFAULT_PRETRAINS[kind]


def default_pretrained(kind: str) -> str:
    """Repo-relative path of the default pretrain when present on disk, else ``""``."""
    path = default_pretrained_path(kind)
    return relative(path) if path.is_file() else ""


def list_pretrained(
    kind: str,
    logs_dir: Path | None = None,
    pretrain_dir: Path | None = None,
) -> list[str]:
    """Starting checkpoints: ``gan_g``, ``gan_d``, or ``diffusion``."""
    patterns = {
        "gan_g": ["G_*.pth", "*G*.pth"],
        "gan_d": ["D_*.pth", "*D*.pth"],
        "diffusion": ["model_*.pt", "*.pt"],
    }[kind]
    pre_root = Path(pretrain_dir) if pretrain_dir is not None else SOVITS_PRETRAIN_DIR
    root = Path(logs_dir) if logs_dir is not None else SOVITS_LOGS_DIR
    found: list[str] = []
    if pre_root.is_dir():
        for pat in patterns:
            for path in pre_root.rglob(pat):
                if path.is_file():
                    found.append(relative(path))
    if root.is_dir():
        legacy = _legacy_sovits_dir(root)
        if kind == "gan_g":
            found.extend(relative(p) for p in root.glob(f"*/{SOVITS_SUBDIR}/G_*.pth") if p.is_file())
            found.extend(list_root_sovits_gan_models(root))
            if legacy is not None:
                found.extend(relative(p) for p in legacy.glob("*/G_*.pth") if p.is_file())
        elif kind == "gan_d":
            found.extend(relative(p) for p in root.glob(f"*/{SOVITS_SUBDIR}/D_*.pth") if p.is_file())
            if legacy is not None:
                found.extend(relative(p) for p in legacy.glob("*/D_*.pth") if p.is_file())
        elif kind == "diffusion":
            found.extend(relative(p) for p in root.glob(f"*/{SOVITS_SUBDIR}/diffusion/model_*.pt") if p.is_file())
            found.extend(list_root_sovits_diffusion_models(root))
            if legacy is not None:
                found.extend(relative(p) for p in legacy.glob("*/diffusion/model_*.pt") if p.is_file())
    return sorted(set(found), key=_step_key)


def guess_config_for(model_path: str, kind: str = "gan") -> str:
    if not model_path:
        return ""
    folder = Path(model_path if os.path.isabs(model_path) else ROOT / model_path).parent
    if kind == "gan":
        candidates = [folder / "config.json"]
        if folder.name != SOVITS_SUBDIR:
            candidates.append(folder / SOVITS_SUBDIR / "config.json")
        candidates.append(folder.parent / "config.json")
        for cand in candidates:
            if _is_sovits_gan_config(cand):
                return relative(cand)
    else:
        candidates = [folder / "config.yaml", folder / "diffusion" / "config.yaml"]
        if folder.name != SOVITS_SUBDIR:
            candidates.append(folder / SOVITS_SUBDIR / "diffusion" / "config.yaml")
        candidates.append(folder.parent / "config.yaml")
        for cand in candidates:
            if cand.is_file():
                return relative(cand)
    return ""


def guess_diffusion_for(gan_model_path: str) -> tuple[str, str]:
    """Return ``(diff_model, diff_config)`` beside a GAN checkpoint, or ``("", "")``."""
    if not gan_model_path:
        return "", ""
    folder = Path(gan_model_path if os.path.isabs(gan_model_path) else ROOT / gan_model_path).parent
    diff_folders = [folder / "diffusion"]
    if folder.name != SOVITS_SUBDIR:
        diff_folders.append(folder / SOVITS_SUBDIR / "diffusion")
    else:
        diff_folders.append(folder.parent / "diffusion")

    for diff_folder in diff_folders:
        if not diff_folder.is_dir():
            continue
        ckpts = sorted(
            (str(p) for p in diff_folder.glob("*.pt") if p.is_file() and p.name != "model_0.pt"),
            key=_step_key,
        )
        cfg = diff_folder / "config.yaml"
        if ckpts or cfg.is_file():
            return (relative(ckpts[-1]) if ckpts else ""), (relative(cfg) if cfg.is_file() else "")

    # Also check for a standalone diffusion checkpoint directly beside the GAN model
    # (e.g. both placed in logs/<experiment>/).
    root_folders = [folder]
    if folder.name != SOVITS_SUBDIR:
        root_folders.append(folder / SOVITS_SUBDIR)
    else:
        root_folders.append(folder.parent)
    for cand_dir in root_folders:
        if not cand_dir.is_dir():
            continue
        ckpts = sorted(
            (
                str(p)
                for p in cand_dir.glob("*.pt")
                if p.is_file()
                and p.name != "model_0.pt"
                and not p.name.startswith("kmeans_")
                and stored_kind(p) == SOVITS_DIFFUSION_KIND
            ),
            key=_step_key,
        )
        if ckpts:
            chosen = ckpts[-1]
            return relative(chosen), guess_config_for(chosen, "diffusion")
    return "", ""


def guess_retrieval_for(model_path: str) -> tuple[str, bool]:
    """Return ``(path, is_feature_retrieval)`` beside a model checkpoint."""
    if not model_path:
        return "", False
    folder = Path(model_path if os.path.isabs(model_path) else ROOT / model_path).parent
    if folder.name == "diffusion":
        folder = folder.parent
    candidates = [folder]
    if folder.name != SOVITS_SUBDIR:
        candidates.append(folder / SOVITS_SUBDIR)
    else:
        candidates.append(folder.parent)
    for cand_dir in candidates:
        if not cand_dir.is_dir():
            continue
        idx = cand_dir / "feature_and_index.pkl"
        if idx.is_file():
            return relative(idx), True
        km = sorted(cand_dir.glob("kmeans_*.pt"))
        if km:
            return relative(km[-1]), False
    return "", False


def read_speakers_from_config(config_path: str) -> list[str]:
    """Read speaker names from a GAN ``config.json`` or Diffusion ``config.yaml``."""
    if not config_path:
        return []
    path = Path(config_path if os.path.isabs(config_path) else ROOT / config_path)
    if not path.is_file():
        return []
    try:
        if path.suffix.lower() in (".yaml", ".yml"):
            with open(path, encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}
        else:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        spk = data.get("spk") or {}
        if isinstance(spk, dict):
            return [str(k) for k, _ in sorted(spk.items(), key=lambda kv: int(kv[1]))]
    except Exception:
        pass
    return []


def read_embedded_config(model_path: str) -> dict | None:
    """Return the embedded ``config`` dict inside a so-vits-svc checkpoint, or None."""
    if not model_path:
        return None
    path = Path(model_path if os.path.isabs(model_path) else ROOT / model_path)
    if not path.is_file():
        return None
    try:
        import torch

        try:
            ckpt = torch.load(str(path), map_location="cpu", weights_only=False, mmap=True)
        except Exception:
            ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        cfg = ckpt.get("config") if isinstance(ckpt, dict) else None
        return cfg if isinstance(cfg, dict) else None
    except Exception:
        return None


def read_speakers_for_model(model_path: str, kind: str = "gan") -> list[str]:
    """Read speaker names from a checkpoint's embedded config, falling back to a sibling config file."""
    cfg = read_embedded_config(model_path)
    if cfg and isinstance(cfg.get("spk"), dict):
        return [str(k) for k, _ in sorted(cfg["spk"].items(), key=lambda kv: int(kv[1]))]
    sibling = guess_config_for(model_path, kind)
    return read_speakers_from_config(sibling) if sibling else []


def list_audio_files(folder: str | Path) -> list[Path]:
    root = Path(folder)
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if p.is_file() and is_audio_file(p.name))


def resolve_path(path: str) -> str:
    if not path:
        return ""
    if os.path.isabs(path):
        return path
    return str(ROOT / path)


def latest_checkpoint(directory: str | Path, pattern: str, exclude_zero: bool = False) -> str | None:
    files = glob.glob(os.path.join(str(directory), pattern))
    if exclude_zero:
        files = [f for f in files if not os.path.basename(f).endswith(("_0.pth", "_0.pt"))]
    if not files:
        return None

    def _num(p: str) -> int:
        m = re.search(r"(\d+)(?=\.[^.]+$)", os.path.basename(p))
        return int(m.group(1)) if m else -1

    return max(files, key=_num)
