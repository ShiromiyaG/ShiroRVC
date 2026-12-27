"""Train the rectified-flow model: content, pitch, loudness and speaker ->
log mel.

Usage: python rvc/rectified/train_flow.py <spec.json>
"""

import importlib.util
import json
import math
import os
import sys
import time
from contextlib import nullcontext
from functools import partial

sys.path.append(os.getcwd())

import torch
from torch._functorch import config as aot_config
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from rvc.lib.catalog import NO_EMBEDDER, embedder_family, embedder_upsample_factor
from rvc.lib.terminal import (
    info,
    print_model_summary,
    print_settings_panel,
    progress_task,
    success,
    warning,
)
from rvc.rectified.common import (
    RectifiedDataset,
    amp_setup,
    check_pretrain_embedder,
    collate_flow,
    embedder_of,
    latest_checkpoint,
    load_run_config,
    precision_label,
    pretrained_weights,
    read_filelist,
    run_dir,
    remove_older,
    speaker_count,
    split_holdout,
)
from rvc.rectified.distributed import Ranks, launch, parse_gpus
from rvc.rectified.feature_cache import (
    PAD_GRID,
    BucketBatchSampler,
    CachedFlowDataset,
    build_cache,
    load_cache,
)
from rvc.rectified.flow import build_flow, match_inputs, resize_speakers
from rvc.rectified.flow.model import CONTENT_INPUT_KEYS, strip_content_inputs
from rvc.rectified.flow_validation import evaluate, preview
from rvc.rectified.mel import normalize_mel
from rvc.rectified.muon import MuonAdamW
from rvc.rectified.previews import RectifiedPreviews
from rvc.rectified.vocoder import load_vocoder
from rvc.train.ema import WeightEMA
from rvc.train.progress import EpochRecorder, emit_machine_progress
from rvc.train.schedules import cosine_progress
from rvc.train.setup import loader_workers
from rvc.train.stop import finish_stop, install_stop_handlers, uninterruptible_save

TAG = "[FLOW]"
LOG_INTERVAL = 50
METRICS_INTERVAL = 8
#: Ceiling of the FP16 GradScaler's scale: left to grow, it reaches ~2^22,
#: where the weight gradients overflow and a step is skipped.
MAX_GRAD_SCALE = 2.0**16
#: Steps skipped in a row over a non-finite gradient before the run stops: by
#: then it is the weights or the data, not one batch.
MAX_SKIPPED_IN_A_ROW = 10
#: Batches a new run reads for the mel's per-bin statistics.
MEL_STATS_BATCHES = 200
#: How much of the data is shifted and stretched: drawn per item, or made
#: ahead for the feature cache. A fine-tune has its own, under ``finetune_``.
FINETUNE_AUGMENTATION = ("key_shift_prob", "time_stretch_prob", "key_shift_scale", "time_stretch_scale")


def schedule_progress(step, warmup, total, anchor=(0, 0.0)):
    """How far ``step`` is along the schedule after warmup, 0 to 1 at ``total``.

    ``anchor`` is the (step, progress) a resumed run continues from, so a
    changed ``total`` stretches or compresses what is left of it.
    """
    start, done = max(anchor[0], warmup), anchor[1]
    return done + (1.0 - done) * min(1.0, max(0.0, (step - start) / max(1, total - start)))


def learning_rate(base, step, warmup, progress, final_ratio):
    """Linear warmup, then cosine decay to ``final_ratio`` of ``base`` along
    ``schedule_progress``."""
    if warmup and step < warmup:
        return base * (step + 1) / warmup
    return base * (final_ratio + (1.0 - final_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def freeze_voice(model) -> int:
    """Freeze what maps time and speaker into the network: the time MLP and
    ``speaker_layers``. The speaker's own row still trains; the null row gets
    no gradient without speaker dropout. Keeps the pretrain's speaker space,
    so speaker guidance still separates the voice from the null speaker after
    a one-speaker fine-tune (RIFT-SVC's recipe). Returns the number of tensors
    frozen."""
    frozen = 0
    for module in filter(None, [model.backbone.time_mlp, *model.speaker_layers()]):
        for param in module.parameters():
            param.requires_grad_(False)
            frozen += 1
    return frozen


#: Default harmonic contrast band edges (Hz) enabled by flow v2.
V2_CONTRAST_EDGES = (2000, 4000, 6000, 8000, 10000, 12000, 14000, 17000)
#: Default harmonic contrast band edges (Hz) enabled by flow v3, matching the
#: multi-SR Nagi-STFT vocoder's 9-edge (10-band) contrast layout.
V3_CONTRAST_EDGES = (2000, 4000, 6000, 8000, 10000, 12000, 14000, 17000, 20000)
#: Structural fields copied from a v2 pretrain export into a fine-tune.
V2_MODEL_KEYS = (
    "version",
    "content_bottleneck",
    "content_dropout",
    "prosody_deltas",
    "relative_pitch",
    "timbre_prototypes",
    "t_sampling",
    "mel_delta_weight",
)


def _apply_v2_defaults(settings: dict, sample_rate: int) -> None:
    """Populate the v2 flow defaults on ``settings`` without altering v1 configs."""
    model = settings.setdefault("model", {})
    model["version"] = "v2"
    model.setdefault("content_bottleneck", 256)
    model.setdefault("content_dropout", 0.05)
    model.setdefault("prosody_deltas", True)
    model.setdefault("relative_pitch", True)
    model.setdefault("timbre_prototypes", 12)
    model.setdefault("t_sampling", "logit_normal")
    model.setdefault("mel_delta_weight", 0.25)
    model.setdefault("ref_sample_rate", 48000)
    model["nyquist_hz"] = float(sample_rate) / 2.0
    model.setdefault("contrast_band_edges", list(V2_CONTRAST_EDGES))
    backbone = model.setdefault("backbone_args", {})
    backbone.setdefault("frame_adaln", True)
    backbone.setdefault("attn_layers", [1, 4])
    backbone.setdefault("attn_heads", 8)
    settings.setdefault("breathiness_dropout", 0.1)
    settings["mel_bin_norm"] = True


#: Structural fields copied from a v3 pretrain export into a fine-tune.
V3_MODEL_KEYS = (
    *V2_MODEL_KEYS,
    "content_noise_std",
    "phonation_predictor",
    "phonation_loss_weight",
    "f0_refiner",
    "f0_style_loss_weight",
    "duration_predictor",
    "duration_loss_weight",
    "ref_dropout",
    "latent_dim",
)


def _apply_v3_defaults(settings: dict, sample_rate: int, preserve_content_bottleneck: bool = False) -> None:
    """Populate the v3 style-cloning defaults on top of v2, paired with the
    multi-SR Nagi-STFT vocoder by default (same mel/ref_sample_rate/norm and
    9-edge contrast bands, while staying compatible with v2 vocoders).

    With ``preserve_content_bottleneck=True`` (used by v2 -> v3 warm-start),
    an existing ``content_bottleneck`` width, ``contrast_band_edges``, and
    ``attn_layers`` layout are kept so v2 weights load cleanly without shape
    mismatch.
    """
    model_pre = settings.setdefault("model", {})
    backbone_pre = model_pre.setdefault("backbone_args", {})
    if not preserve_content_bottleneck:
        backbone_pre.setdefault("attn_layers", [0, 2, 4, 5])
        model_pre.setdefault("contrast_band_edges", list(V3_CONTRAST_EDGES))
    _apply_v2_defaults(settings, sample_rate)
    model = settings.setdefault("model", {})
    model["version"] = "v3"
    # Pillar 1: Phonation prediction + gentle dropout (detached from encoder so speaker timbre stays pure).
    model.setdefault("phonation_predictor", True)
    model.setdefault("phonation_loss_weight", 0.15)
    settings["breathiness_dropout"] = max(float(settings.get("breathiness_dropout", 0.0)), 0.15)
    settings["tension_dropout"] = max(float(settings.get("tension_dropout", 0.0)), 0.15)
    # Pillar 2: F0 Style Refiner (macro melody -> target speaker micro-prosody).
    model.setdefault("f0_refiner", True)
    model.setdefault("f0_style_loss_weight", 0.15)
    # Pillar 3: In-Context Temporal Concatenation [ref | target] across all RoPE self-attention blocks.
    backbone = model.setdefault("backbone_args", {})
    if not backbone.get("ref_layers"):
        backbone.setdefault("in_context_ref", True)
    model.setdefault("ref_dropout", 0.3)
    # Pillar 4: Full v2-width content bottleneck + gentler regularization to preserve diction & articulation.
    if not preserve_content_bottleneck or not model.get("content_bottleneck"):
        model["content_bottleneck"] = 256
    model["content_dropout"] = 0.05
    model.setdefault("content_noise_std", 0.01)
    model.setdefault("duration_predictor", True)
    model.setdefault("duration_loss_weight", 0.05)
    # Partial speaker-layer adaptation in single-speaker v3 fine-tuning.
    settings.setdefault("finetune_voice_lr_scale", 0.1)


def _holdout_latent_config(config: dict) -> dict:
    """Copy of ``config`` with augmentation disabled for the holdout latent cache."""
    flow = dict(config["flow"])
    flow["key_shift_scale"] = 0.0
    flow["time_stretch_scale"] = 0.0
    flow["key_shift_prob"] = 0.0
    flow["time_stretch_prob"] = 0.0
    return {**config, "flow": flow}


def adopt_vocoder_latent(spec: dict, settings: dict) -> bool:
    """When ``spec["vocoder"]`` is a ``nagi_stft_vae`` export, configure the
    flow to operate in that VAE's continuous latent space, pin the cache key to
    the vocoder file fingerprint, and guard against incompatible Mel pretrains."""
    vocoder_path = spec.get("vocoder")
    if not vocoder_path or not os.path.exists(vocoder_path):
        return False
    checkpoint = torch.load(vocoder_path, map_location="cpu", weights_only=True, mmap=True)
    if checkpoint.get("kind") != "rectified_vocoder" or checkpoint.get("architecture") != "nagi_stft_vae":
        if spec.get("pretrained_flow") and int(settings.get("model", {}).get("latent_dim", 0)) > 0:
            raise ValueError(
                "A latent VAE flow checkpoint cannot be paired with a Mel vocoder; "
                "select the matching nagi_stft_vae export."
            )
        # When training a mel flow from scratch against a vocoder that declares
        # contrast bands (e.g. Nagi-STFT), adopt its exact edges so every band
        # reaches the vocoder instead of being dropped on a count mismatch.
        if (
            not spec.get("pretrained_flow")
            and checkpoint.get("kind") == "rectified_vocoder"
            and settings.get("model", {}).get("contrast_band_edges")
        ):
            voc_edges = (checkpoint.get("config", {}).get("vocoder", {}).get("model") or {}).get(
                "contrast_band_edges"
            )
            if voc_edges:
                settings["model"]["contrast_band_edges"] = list(voc_edges)
        return False
    vocoder_model = checkpoint.get("config", {}).get("vocoder", {}).get("model") or {}
    latent_dim = int(vocoder_model.get("latent_dim", 0))
    if latent_dim <= 0:
        return False
    pretrain_path = spec.get("pretrained_flow")
    if pretrain_path and os.path.exists(pretrain_path):
        pre_ckpt = torch.load(pretrain_path, map_location="cpu", weights_only=True, mmap=True)
        pre_model = pre_ckpt.get("config", {}).get("flow", {}).get("model") or {}
        pre_latent = int(pre_model.get("latent_dim", 0))
        if pre_latent != latent_dim:
            raise ValueError(
                f"Incompatible pretrain ({os.path.basename(pretrain_path)} has latent_dim={pre_latent}) "
                f"for nagi_stft_vae vocoder (latent_dim={latent_dim}). "
                "Train a latent flow from scratch or use a pretrain with the same latent_dim."
            )
    stat = os.stat(vocoder_path)
    model = settings.setdefault("model", {})
    model["latent_dim"] = latent_dim
    model["latent_vocoder"] = f"{os.path.basename(vocoder_path)}:{stat.st_size}:{int(stat.st_mtime)}"
    model.pop("contrast_band_edges", None)
    settings["mel_bin_norm"] = True
    if "feature_cache" in spec:
        settings["feature_cache"] = bool(settings.get("feature_cache", False) and spec["feature_cache"])
    settings["key_shift_scale"] = 0.0
    settings["time_stretch_scale"] = 0.0
    settings["key_shift_prob"] = 0.0
    settings["time_stretch_prob"] = 0.0
    return True


def adopt_pretrain(spec: dict, settings: dict, sample_rate: int = 44100) -> bool:
    """Adopt a pretrain export's time scale, v2/v3 layout, and band contrast.

    Returns ``True`` when warm-starting a ``v3`` run from a ``v2`` pretrain
    (``spec["flow_version"] == "v3"`` with a ``v2`` ``pretrained_flow``).
    """
    if not spec.get("pretrained_flow"):
        return False
    checkpoint = torch.load(spec["pretrained_flow"], map_location="cpu", weights_only=True, mmap=True)
    pretrain = checkpoint.get("config", {}).get("flow", {}).get("model")
    if pretrain is None:
        return False
    # Not in the weights, and a network reads another scale's times as noise.
    pre_backbone = pretrain.get("backbone_args") or {}
    time_scale = float(pre_backbone.get("time_scale", 1000.0))
    backbone_args = settings["model"].setdefault("backbone_args", {})
    backbone_args["time_scale"] = time_scale
    pre_version = pretrain.get("version")
    requested = str(spec.get("flow_version", "")).lower()
    warmstart = pre_version == "v2" and requested == "v3"
    if pre_version in ("v2", "v3"):
        keys = V3_MODEL_KEYS if pre_version == "v3" else V2_MODEL_KEYS
        for key in keys:
            if key in pretrain:
                settings["model"][key] = pretrain[key]
        if "ref_sample_rate" in pretrain:
            settings["model"]["ref_sample_rate"] = pretrain["ref_sample_rate"]
        backbone_keys = ("frame_adaln", "attn_layers", "attn_heads")
        if pre_version == "v3":
            backbone_keys = (*backbone_keys, "in_context_ref", "ref_layers", "ref_heads", "ref_slots")
        for key in backbone_keys:
            if key in pre_backbone:
                backbone_args[key] = pre_backbone[key]
        settings["mel_bin_norm"] = True
    # The contrast rows are part of the weights' shape, whatever the run's config says.
    edges = pretrain.get("contrast_band_edges")
    if edges:
        settings["model"]["contrast_band_edges"] = edges
    else:
        settings["model"].pop("contrast_band_edges", None)
    if warmstart:
        _apply_v3_defaults(settings, int(sample_rate), preserve_content_bottleneck=True)
    return warmstart


def conditioning_norms(model) -> dict:
    """Weight norms of the time and speaker paths, for TensorBoard: a norm
    that keeps climbing is the conditioning running away."""
    backbone = model.backbone
    norms = {"diag/time_mlp_norm": sum(p.norm().item() ** 2 for p in backbone.time_mlp.parameters()) ** 0.5}
    modulation = [layer.modulation.weight.norm().item()
                  for layer in backbone.layers if layer.modulation is not None]
    if modulation:
        norms["diag/adaln_norm_max"] = max(modulation)
        norms["diag/adaln_norm_mean"] = sum(modulation) / len(modulation)
    if backbone.voice is not None:
        norms["diag/voice_proj_norm"] = backbone.voice.weight.norm().item()
    return norms


def compiled_backbone(model, enabled: bool, mode: str, device, dynamic: bool = False):
    """``torch.compile`` of the backbone for training; None left eager.
    ``dynamic`` is for batches of more than one shape. Evaluation and sampling
    keep the eager module, whose shapes vary."""
    if not enabled:
        return None
    if device.type != "cuda" or importlib.util.find_spec("triton") is None:
        warning("torch.compile needs CUDA and Triton; training uncompiled.", tag=TAG)
        return None
    return torch.compile(model.backbone, mode=mode, dynamic=True if dynamic else None)


def mean_flow_alpha(progress: float, share: float, alpha_min: float) -> float:
    """α-Flow's curriculum: 1, the flow-matching target, eased down to
    ``alpha_min`` by ``share`` of the schedule's ``progress``; ``alpha_min``
    throughout for 0."""
    if share <= 0:
        return alpha_min
    eased = min(1.0, progress / share)
    return alpha_min + (1.0 - alpha_min) * 0.5 * (1.0 + math.cos(math.pi * eased))


def load_preview_vocoder(path: str, config: dict, device):
    """The vocoder that renders previews, or None when it cannot."""
    if not path:
        warning("No vocoder: previews show the mel only, and exports are not paired "
                "with a vocoder, so inference will not pick one.", tag=TAG)
        return None
    if not os.path.exists(path):
        warning(f"Vocoder {path} not found; no audio previews.", tag=TAG)
        return None
    try:
        vocoder, _ = load_vocoder(path, config["data"])
    except ValueError as error:
        warning(f"{error} No audio previews.", tag=TAG)
        return None
    return vocoder.to(device)


def apply_spec(spec: dict, settings: dict, sample_rate: int = 44100, speakers: int = 1) -> None:
    """The run's own switches over the config's: the feature cache can be
    turned off for a run, which then augments as it goes, in fixed segments,
    and a single-speaker fine-tune takes the ``finetune_`` augmentation shares."""
    settings["feature_cache"] = bool(settings.get("feature_cache", False) and spec.get("feature_cache", True))
    if spec.get("pretrained_flow"):
        if speakers == 1:
            for key in FINETUNE_AUGMENTATION:
                if "finetune_" + key in settings:
                    settings[key] = settings["finetune_" + key]
    elif str(spec.get("flow_version", "v2")).lower() == "v3":
        _apply_v3_defaults(settings, int(sample_rate))
    elif str(spec.get("flow_version", "v2")).lower() == "v2":
        _apply_v2_defaults(settings, int(sample_rate))


def bucketed(settings: dict) -> bool:
    """Whether batches are whole clips of similar length, which takes the
    lengths the feature cache knows."""
    return bool(settings.get("feature_cache", False) and settings.get("bucket_batches", False))


def build_loaders(ranks: Ranks, name: str, config: dict, entries, holdout_entries, batch_size: int):
    """The training set with its loader and sampler, and the held-out clips'
    loader: None without any, or off the main rank.

    With ``feature_cache`` the loader reads the cached items; with
    ``bucket_batches`` too, in batches of whole clips up to ``batch_size``
    segments' worth of padded frames."""
    settings = config["flow"]
    segment = int(settings["segment_frames"])
    content_upsample = embedder_upsample_factor(embedder_of(name))
    is_latent = int(settings["model"].get("latent_dim", 0)) > 0
    use_cache = bool(settings.get("feature_cache", False))
    raw_audio = is_latent and not use_cache
    dataset = RectifiedDataset(
        entries, config, "flow", segment, content_upsample=content_upsample, raw_audio=raw_audio
    )
    # Per GPU, as in the RVC trainer.
    if len(dataset) // ranks.world < batch_size:
        raise ValueError(
            f"{len(dataset)} clips is fewer than one batch of {batch_size} on each of {ranks.world} GPU(s)."
        )
    workers = loader_workers(settings.get("num_workers", 4))
    # Every batch padded to the crop length, one shape for the compiled backbone.
    collate = partial(collate_flow, frames=segment)
    stream_seed = settings.get("stream_seed")
    common = dict(
        num_workers=workers,
        pin_memory=ranks.device.type == "cuda",
        persistent_workers=workers > 0,
        prefetch_factor=4 if workers > 0 else None,
        # With ``stream_seed``, the order and the workers' own seeds come from it alone.
        generator=None if stream_seed is None else torch.Generator().manual_seed(int(stream_seed) + ranks.rank),
    )
    items = dataset
    if settings.get("feature_cache", False):
        limit = int(settings.get("bucket_max_frames", segment)) if bucketed(settings) else segment
        items = CachedFlowDataset(dataset, *load_cache(name, config, entries), limit)
    if bucketed(settings):
        sampler = BucketBatchSampler(
            items.lengths(), batch_size * segment, int(settings.get("bucket_max_items", 64)),
            int(settings.get("seed", 1234)), ranks.rank, ranks.world,
        )
        loader = DataLoader(
            items, batch_sampler=sampler, collate_fn=partial(collate_flow, multiple=PAD_GRID), **common
        )
    else:
        sampler = ranks.sampler(items)
        loader = DataLoader(
            items,
            batch_size=batch_size,
            shuffle=sampler is None,
            sampler=sampler,
            collate_fn=collate,
            drop_last=True,
            **common,
        )
    holdout = None
    if holdout_entries and ranks.main:
        holdout_base = RectifiedDataset(
            holdout_entries, config, "flow", segment, augment=False,
            content_upsample=content_upsample, raw_audio=raw_audio,
        )
        if is_latent and use_cache:
            holdout_cfg = _holdout_latent_config(config)
            holdout_items = CachedFlowDataset(
                holdout_base, *load_cache(name, holdout_cfg, holdout_entries), segment
            )
        else:
            holdout_items = holdout_base
        holdout = DataLoader(
            holdout_items,
            batch_size=min(batch_size, len(holdout_entries)),
            num_workers=min(2, workers),
            collate_fn=collate,
        )
    return dataset, loader, sampler, holdout


def augment_share(settings: dict, kind: str) -> str:
    """How much of the data is augmented ``kind``, in words: copies made ahead
    under ``feature_cache``, else a share of the items drawn."""
    if settings.get("feature_cache", False):
        return f"x{settings.get(kind + '_scale', 0):g} offline"
    return f"{100 * settings.get(kind + '_prob', 0):g}%"


def configure_model(spec: dict, settings: dict, state, main_rank: bool, sample_rate: int = 44100) -> bool:
    """Write what the run decides, not the config, into ``settings["model"]``:
    mean flow, flow version, and the time scale, a fine-tune's being its
    pretrain's (set by ``adopt_pretrain``).
    ``state`` is the checkpoint being resumed, or None. Returns whether the run
    trains mean flow."""
    # A resumed run keeps what it started with.
    mean_flow = bool(spec.get("mean_flow", False))
    if state is not None:
        state_model = state["model"]
        started_with = any(key.startswith("backbone.span_mlp.") for key in state_model)
        if started_with != mean_flow and main_rank:
            warning(f"This run was started {'with' if started_with else 'without'} mean flow "
                    f"and resumes that way; start fresh to change it.", tag=TAG)
        mean_flow = started_with
        if "encoder.content_down.0.weight" in state_model:
            settings.setdefault("model", {})["content_bottleneck"] = int(
                state_model["encoder.content_down.0.weight"].shape[0]
            )
        resumed_v3 = any(
            key.startswith((
                "phonation_predictor.",
                "f0_refiner.",
                "duration_predictor.",
                "backbone.ref_encoder.",
                "backbone.ref_cond",
            ))
            for key in state_model
        )
        resumed_v2 = any(key.startswith("encoder.timbre_bank") for key in state_model)
        if resumed_v3:
            model_cfg = settings.setdefault("model", {})
            backbone_cfg = model_cfg.setdefault("backbone_args", {})
            if "backbone.output.weight" in state_model:
                out_ch = int(state_model["backbone.output.weight"].shape[0])
                n_mels = int(model_cfg.get("n_mels", 128))
                if out_ch == n_mels + len(V2_CONTRAST_EDGES) + 1:
                    model_cfg["contrast_band_edges"] = list(V2_CONTRAST_EDGES)
                elif out_ch == n_mels + len(V3_CONTRAST_EDGES) + 1:
                    model_cfg["contrast_band_edges"] = list(V3_CONTRAST_EDGES)
            resumed_attn = sorted(
                int(key.split(".")[2])
                for key in state_model
                if key.startswith("backbone.attn_blocks.") and key.endswith(".proj.weight")
            )
            if resumed_attn:
                backbone_cfg["attn_layers"] = resumed_attn
            if any(key.startswith("backbone.ref_encoder.") for key in state_model):
                resumed_ref = sorted(
                    int(key.split(".")[2])
                    for key in state_model
                    if key.startswith("backbone.ref_blocks.") and key.endswith(".out_proj.weight")
                )
                backbone_cfg["in_context_ref"] = False
                backbone_cfg["ref_layers"] = resumed_ref or [4, 5]
                backbone_cfg.setdefault("ref_heads", 8)
                backbone_cfg.setdefault("ref_slots", int(state_model["backbone.ref_encoder.null_ref_kv"].shape[1]))
            elif "backbone.ref_cond" in state_model:
                backbone_cfg["in_context_ref"] = True
                for key in ("ref_layers", "ref_heads", "ref_slots"):
                    backbone_cfg.pop(key, None)
            _apply_v3_defaults(settings, int(sample_rate), preserve_content_bottleneck=True)
        elif resumed_v2:
            model_cfg = settings.setdefault("model", {})
            for key in (
                "phonation_predictor",
                "phonation_loss_weight",
                "f0_refiner",
                "f0_style_loss_weight",
                "duration_predictor",
                "duration_loss_weight",
                "content_noise_std",
                "ref_dropout",
            ):
                model_cfg.pop(key, None)
            backbone_cfg = model_cfg.get("backbone_args")
            if isinstance(backbone_cfg, dict):
                for key in ("in_context_ref", "ref_layers", "ref_heads", "ref_slots"):
                    backbone_cfg.pop(key, None)
            _apply_v2_defaults(settings, int(sample_rate))
            if main_rank and str(spec.get("flow_version", "")).lower() == "v3":
                warning(
                    "This run was started as v2 and resumes as v2; pass --fresh true "
                    "--pretrained_flow <v2_export> to warm-start v2 -> v3.",
                    tag=TAG,
                )
    elif not spec.get("pretrained_flow"):
        requested = str(spec.get("flow_version", "v2")).lower()
        if requested == "v3":
            _apply_v3_defaults(settings, int(sample_rate))
        elif requested == "v2":
            _apply_v2_defaults(settings, int(sample_rate))
    settings["model"]["mean_flow"] = mean_flow
    backbone_args = settings["model"].setdefault("backbone_args", {})
    if not spec.get("pretrained_flow") and mean_flow and "time_scale" not in backbone_args:
        # Its target is the network a short step on, which DiffSinger's 1000
        # makes rough; with the derivative there it diverged.
        backbone_args["time_scale"] = 1.0
        if main_rank:
            info("Mean flow from scratch: time scale 1 (flow.model.backbone_args.time_scale sets another).", tag=TAG)
    if mean_flow and float(backbone_args.get("time_scale", 1000.0)) > 10 and main_rank:
        warning("Mean flow with a time scale over 10 has diverged: its target is the network a short "
                "step on in time. A pretrain made at time scale 1 avoids it.", tag=TAG)
    return mean_flow


@torch.no_grad()
def mel_statistics(ranks: Ranks, loader, data: dict, is_latent: bool = False, latent_encoder=None):
    """Mean and spread of each mel bin or latent channel, [channels] each,
    over the first ``MEL_STATS_BATCHES`` batches of every rank.
    Every rank must call it."""
    total = squares = frames = 0.0
    for index, (mel, inputs) in enumerate(loader):
        if index >= MEL_STATS_BATCHES:
            break
        mask = inputs.mask.to(ranks.device).double()
        target = mel.to(ranks.device)
        if latent_encoder is not None:
            target = latent_encoder.encode(target)[:, :, : mask.shape[-1]]
        elif not is_latent:
            target = normalize_mel(target, data)
        mel = target.double() * mask
        total = total + mel.sum((0, 2))
        squares = squares + mel.square().sum((0, 2))
        frames = frames + mask.sum()
    frames = ranks.mean(frames)
    mean = ranks.mean(total) / frames
    std = (ranks.mean(squares) / frames - mean.square()).clamp_min(0.0).sqrt()
    return mean.float(), std.float()


def build_optimizer(model, settings: dict, base_lr: float, param_lr_scales=None):
    if settings.get("optimizer", "adamw") == "muon":
        return MuonAdamW(
            model, base_lr, muon_weight_decay=settings["weight_decay"],
            betas=tuple(settings["betas"]), param_lr_scales=param_lr_scales,
        )
    if param_lr_scales:
        by_scale = {}
        for p in model.parameters():
            if p.requires_grad:
                by_scale.setdefault(float(param_lr_scales.get(id(p), 1.0)), []).append(p)
        groups = [
            {"params": members, "lr": base_lr * scale, "lr_scale": scale}
            for scale, members in by_scale.items()
        ]
        return torch.optim.AdamW(
            groups, betas=tuple(settings["betas"]), weight_decay=settings["weight_decay"],
        )
    return torch.optim.AdamW(
        model.parameters(), base_lr, betas=tuple(settings["betas"]),
        weight_decay=settings["weight_decay"],
    )


def detect_embedder_swap(pretrain_path: str, experiment_embedder: str) -> tuple[bool, str]:
    """Return ``(is_swap, pretrain_embedder)`` when ``pretrain_path`` records
    a different content-embedder family than ``experiment_embedder``."""
    if not pretrain_path:
        return False, ""
    checkpoint = torch.load(pretrain_path, map_location="cpu", weights_only=True, mmap=True)
    trained_on = checkpoint.get("embedder_model") or ""
    if trained_on and embedder_family(trained_on) != embedder_family(experiment_embedder):
        return True, trained_on
    return False, trained_on


def restore(
    spec: dict,
    name: str,
    resume,
    state,
    model,
    optimizer,
    ema,
    scaler,
    warmstart: bool = False,
    embedder_swap: bool = False,
    pretrain_embedder: str = "",
):
    """Load the checkpoint ``state`` of ``resume``, or the pretrain of a
    fine-tune / v2 -> v3 warm-start / multi-speaker embedder-swap warm-start.
    Returns the epoch and step to continue from, the FP16 steps skipped so far
    and where the run starts from, in words."""
    if resume:
        model.load_state_dict(match_inputs(state["model"], model))
        optimizer.load_state_dict(state["optimizer"])
        if "ema" in state:
            shadow = match_inputs(state["ema"]["shadow"], model)
            ema.load_state_dict({**state["ema"], "shadow": shadow}, model)
        if scaler is not None and state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        skipped = int(state.get("skipped_steps", 0))
        return state["epoch"] + 1, state["step"], skipped, f"resumed from {os.path.basename(resume)}"
    pretrain = spec.get("pretrained_flow")
    if pretrain:
        if embedder_swap and model.speaker_count > 1:
            weights = resize_speakers(pretrained_weights(pretrain), model.speaker_count)
            weights = strip_content_inputs(weights)
            model.load_state_dict(match_inputs(weights, model, allow_missing_prefixes=CONTENT_INPUT_KEYS))
            ema.reseed(model)
            parts = []
            if warmstart:
                parts.append("v2 -> v3")
            parts.append(f"{pretrain_embedder} -> {embedder_of(name)}")
            return 1, 0, 0, f"warm-start ({', '.join(parts)}) from {os.path.basename(pretrain)}"
        check_pretrain_embedder(pretrain, embedder_of(name))
        weights = resize_speakers(pretrained_weights(pretrain), model.speaker_count)
        model.load_state_dict(match_inputs(weights, model))
        ema.reseed(model)
        label = "warm-start v2 -> v3" if warmstart else "fine-tune"
        return 1, 0, 0, f"{label} from {os.path.basename(pretrain)}"
    return 1, 0, 0, "scratch"


def optimizer_step(loss, model, optimizer, scaler, grad_clip: float):
    """Backward, clip and step. Returns the gradient norm and whether the step
    was skipped over a non-finite gradient, which would otherwise reach every
    weight."""
    optimizer.zero_grad(set_to_none=True)
    if scaler is None:
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        if not torch.isfinite(grad_norm):
            return grad_norm, True
        optimizer.step()
        return grad_norm, False
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    scaler.step(optimizer)
    scale = scaler.get_scale()
    scaler.update()
    skipped = scaler.get_scale() < scale
    if not skipped and scaler.get_scale() > MAX_GRAD_SCALE:
        scaler.update(MAX_GRAD_SCALE)
    return grad_norm, skipped


def nonfinite_names(mel, inputs, model) -> str:
    """What holds a non-finite value among a batch and the weights, in words."""
    found = [
        name for name, value in (("mel", mel), *zip(inputs._fields, inputs))
        if value is not None and not torch.isfinite(value).all()
    ]
    if any(not torch.isfinite(param).all() for param in model.parameters()):
        found.append("model weights")
    return ", ".join(found) or "neither the batch nor the weights, so the loss or a gradient overflowed"


def loss_scalars(ranks: Ranks, flow_loss, aux_loss, mean_loss=None) -> dict:
    """The losses averaged over the ranks, by TensorBoard tag, under the
    groups the RVC trainer logs to; ``mean_loss`` is the ``MeanFlowLosses``'
    unweighted one. Every rank must call it."""
    scalars = {f"loss_avg_{LOG_INTERVAL}/loss_flow_{LOG_INTERVAL}": ranks.mean(flow_loss).item()}
    if aux_loss is not None:
        scalars[f"loss_avg_{LOG_INTERVAL}/loss_aux_mel_l1_{LOG_INTERVAL}"] = ranks.mean(aux_loss).item()
    if mean_loss is not None:
        scalars[f"loss_avg_{LOG_INTERVAL}/loss_mean_flow_{LOG_INTERVAL}"] = ranks.mean(mean_loss).item()
    return scalars


def save(out_dir: str, name: str, keep: str, model, optimizer, ema, scaler, epoch: int, step: int,
         skipped: int, progress: float, export: dict) -> None:
    """Write the checkpoint to resume from and the export of the averaged
    weights. ``keep`` is the run's ``checkpoints``: every one, the latest or
    none. ``progress`` is ``schedule_progress`` at ``step``. ``export`` is
    what the export records beside its weights."""
    if any(not torch.isfinite(param).all() for param in model.parameters()):
        raise FloatingPointError(
            "The flow has non-finite weights. Nothing was saved, so the last checkpoint stands."
        )
    saved = []
    with uninterruptible_save("Flow checkpoint"):
        if keep == "none":
            # An older run's checkpoint would otherwise be resumed from,
            # silently undoing everything trained since.
            remove_older(out_dir, "F")
        else:
            path = os.path.join(out_dir, f"F_{step}.pth")
            torch.save(
                {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "ema": ema.state_dict(), "epoch": epoch, "step": step,
                 "scaler": scaler.state_dict() if scaler is not None else None,
                 "skipped_steps": skipped, "progress": progress},
                path,
            )
            if keep == "latest":
                remove_older(out_dir, "F", path)
            saved.append(os.path.basename(path))
        export_path = os.path.join(out_dir, f"{name}_flow_{epoch}e_{step}s.pth")
        torch.save(
            {"kind": "rectified_flow", **export, "model": ema.cpu_state_dict(), "epoch": epoch, "step": step},
            export_path,
        )
    saved.append(os.path.basename(export_path))
    success(f"Saved {' and '.join(saved)}.", tag=TAG)


def main(spec_path: str) -> None:
    with open(spec_path, encoding="utf-8") as handle:
        spec = json.load(handle)
    install_stop_handlers()
    config = load_run_config(spec["model_name"])
    settings = config["flow"]
    sample_rate = int(config["data"]["sample_rate"])
    speakers = speaker_count(read_filelist(spec["model_name"]))
    apply_spec(spec, settings, sample_rate, speakers=speakers)
    warmstart = adopt_pretrain(spec, settings, sample_rate)
    adopt_vocoder_latent(spec, settings)
    embedder_swap, _ = detect_embedder_swap(spec.get("pretrained_flow", ""), embedder_of(spec["model_name"]))
    if settings["model"].get("ref_sample_rate"):
        settings["model"]["nyquist_hz"] = float(sample_rate) / 2.0
        config["data"]["mel_fmax"] = float(settings["model"]["ref_sample_rate"]) / 2.0
    if spec.get("pretrained_flow") and speakers > 1 and not warmstart and not embedder_swap:
        raise ValueError(
            f"A pretrained flow does not fine-tune to {speakers} speakers. Use a dataset of one speaker, "
            "pass flow_version='v3' to warm-start from a v2 pretrain, swap embedders on a multi-speaker "
            "pretrain, or train without a pretrained flow."
        )
    if settings.get("feature_cache", False):
        # Before the ranks start, which then only read it.
        # Sorted: every extraction shuffles the filelist anew, and the cache is keyed by its order.
        entries = sorted(read_filelist(spec["model_name"]))
        entries, holdout_entries = split_holdout(entries, int(settings.get("holdout_clips", 0)))
        latent_vocoder = None
        if int(settings["model"].get("latent_dim", 0)) > 0:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            latent_vocoder = load_preview_vocoder(spec.get("vocoder", ""), config, device)
        build_cache(
            spec["model_name"], config, entries, loader_workers(settings.get("num_workers", 4)),
            latent_vocoder=latent_vocoder,
        )
        if latent_vocoder is not None and holdout_entries:
            build_cache(
                spec["model_name"], _holdout_latent_config(config), holdout_entries,
                loader_workers(settings.get("num_workers", 4)), latent_vocoder=latent_vocoder,
            )
        del latent_vocoder
    launch(train, spec_path, parse_gpus(spec.get("gpu", "0")))


def train(ranks: Ranks, spec_path: str) -> None:
    with open(spec_path, encoding="utf-8") as handle:
        spec = json.load(handle)
    install_stop_handlers()
    ranks.setup()
    main_rank = ranks.main

    name = spec["model_name"]
    if embedder_of(name) == NO_EMBEDDER:
        raise ValueError(
            f"{name} was extracted without an embedder, for the vocoder alone; "
            f"extract it again with contentvec or spin_v2 to train a flow."
        )
    config = load_run_config(name)
    settings = config["flow"]
    sample_rate = int(config["data"]["sample_rate"])
    entries = sorted(read_filelist(name))
    speakers = speaker_count(entries)
    apply_spec(spec, settings, sample_rate, speakers=speakers)
    warmstart = adopt_pretrain(spec, settings, sample_rate)
    adopt_vocoder_latent(spec, settings)
    embedder_swap, pretrain_embedder = detect_embedder_swap(spec.get("pretrained_flow", ""), embedder_of(name))
    if settings["model"].get("ref_sample_rate"):
        settings["model"]["nyquist_hz"] = float(sample_rate) / 2.0
        config["data"]["mel_fmax"] = float(settings["model"]["ref_sample_rate"]) / 2.0
    out_dir = run_dir(name, "flow")
    os.makedirs(out_dir, exist_ok=True)

    device = ranks.device
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    # Training batches are one shape, or the few bucketed ones are padded to;
    # evaluation and previews are not.
    torch.backends.cudnn.benchmark = bool(settings.get("cudnn_benchmark", False))

    entries, holdout_entries = split_holdout(entries, int(settings.get("holdout_clips", 0)))
    batch_size = int(spec["batch_size"])
    dataset, loader, sampler, holdout = build_loaders(ranks, name, config, entries, holdout_entries, batch_size)

    resume = None if spec.get("fresh") else latest_checkpoint(out_dir, "F")
    state = torch.load(resume, map_location="cpu", weights_only=True) if resume else None
    finetune = bool(spec.get("pretrained_flow")) and not ((warmstart or embedder_swap) and speakers > 1)
    mean_flow = configure_model(spec, settings, state, main_rank, sample_rate)
    model = build_flow(config, speakers).to(device)
    if model.contrast_band_edges and not settings.get("mel_bin_norm", False):
        # Under the mel's one normalisation the contrast rows barely move.
        raise ValueError("A flow with contrast_band_edges needs mel_bin_norm.")
    speaker_dropout = float(settings["speaker_dropout"])
    tension_dropout = float(settings.get("tension_dropout", 0.0)) if model.encoder.tension is not None else 0.0
    breathiness_dropout = (
        float(settings.get("breathiness_dropout", 0.0)) if model.encoder.breathiness is not None else 0.0
    )
    voice_lr_scale = float(settings.get("finetune_voice_lr_scale", 0.0))
    voice_frozen = False
    param_lr_scales = None
    if finetune and speakers == 1:
        if model.version == "v3" and voice_lr_scale > 0.0:
            model.encoder.content_noise_std = 0.0
            param_lr_scales = {}
            for module in filter(None, [model.backbone.time_mlp, *model.speaker_layers()]):
                for param in module.parameters():
                    param_lr_scales[id(param)] = voice_lr_scale
            speaker_dropout = 0.0
        elif settings.get("finetune_freeze_voice", True):
            freeze_voice(model)
            voice_frozen = True
            speaker_dropout = 0.0
    base_lr = settings["finetune_learning_rate"] if finetune else settings["learning_rate"]
    if spec.get("learning_rate"):
        base_lr = float(spec["learning_rate"])
    optimizer = build_optimizer(model, settings, base_lr, param_lr_scales=param_lr_scales)
    amp_dtype, scaler = amp_setup(spec.get("precision", "fp32"), device, TAG)

    # A fine-tune is too short for the pretrain's 10k-step horizon.
    ema_decay = settings.get("finetune_ema_decay", settings["ema_decay"]) if finetune else settings["ema_decay"]
    ema = WeightEMA(model, ema_decay)
    epoch, step, skipped, starting_point = restore(
        spec,
        name,
        resume,
        state,
        model,
        optimizer,
        ema,
        scaler,
        warmstart=warmstart,
        embedder_swap=embedder_swap,
        pretrain_embedder=pretrain_embedder,
    )
    saved_progress = state.get("progress") if resume else None
    # Its CPU copy would otherwise stay in RAM for the whole run.
    state = None
    vocoder_path = spec.get("vocoder", "")
    online_latent = bool(model.is_latent and not settings.get("feature_cache", False))
    vocoder = load_preview_vocoder(vocoder_path, config, device) if (main_rank or online_latent) else None
    if vocoder is not None:
        vocoder.requires_grad_(False)
    if online_latent and (vocoder is None or not getattr(vocoder, "is_vae", False)):
        raise ValueError(
            "Latent flow training without feature_cache requires a valid nagi_stft_vae vocoder."
        )
    latent_encoder = vocoder if online_latent else None
    # A resumed run, a fine-tune, or a v2 -> v3 warm-start keeps the statistics its weights came with.
    if settings.get("mel_bin_norm", False) and not resume and not spec.get("pretrained_flow"):
        model.set_mel_stats(
            *mel_statistics(ranks, loader, config["data"], is_latent=model.is_latent, latent_encoder=latent_encoder)
        )
        ema.reseed(model)

    writer = SummaryWriter(os.path.join(out_dir, "eval"), flush_secs=15, purge_step=step + 1) if main_rank else None
    if main_rank:
        writer.flush()
        if step > 0:
            info(f"TensorBoard writer initialized; purging logs after step {step}.", tag=TAG)
    previews = RectifiedPreviews(out_dir, config, step, device) if main_rank else None
    # The preview clip, with whether it is held out: the reference clip, which
    # may be another voice's, or else one held-out clip, a sure reconstruction.
    clips = []
    ref_audios = []
    if main_rank:
        reference = dataset.reference()
        if reference is not None:
            clips = [(reference, False)]
        elif holdout is not None:
            clips = [(clip, True) for clip in holdout.dataset.speaker_clips(1)]
        if model.backbone.supports_ref:
            ref_audios = [
                dataset.speaker_reference_audio(int(clip.inputs.speaker[0].item()), exclude_path=clip.path)
                for clip, _ in clips
            ]
    # A fine-tune is short, so it previews more often; experiments whose config
    # predates the key get the same.
    preview_interval = int(
        settings.get("finetune_preview_interval", 500) if finetune
        else settings.get("preview_interval", 100)
    )
    total_epochs = int(spec["total_epochs"])
    save_every = max(1, int(spec["save_every"]))
    total_steps = total_epochs * len(loader)
    # A fine-tune's optimizer starts cold on trained weights, and Muon's step
    # does not shrink with the gradient; a short one is not all warmup.
    warmup = int(settings["warmup_steps"])
    if finetune:
        warmup = min(int(settings.get("finetune_warmup_steps", 0)), total_steps // 4)
    final_ratio = float(settings.get("lr_final_ratio", 1.0))
    lr_anchor = (0, 0.0)
    if resume and step >= warmup:
        # A checkpoint from before it saved its progress: read off the LR,
        # which a flat LR or another base no longer tells.
        if saved_progress is None:
            saved_progress = cosine_progress(optimizer.param_groups[0]["lr"] / base_lr, final_ratio)
        lr_anchor = (step, float(saved_progress))
    aux_weight = float(settings.get("aux_mel_weight", 0.0))
    eval_interval = int(settings.get("eval_interval", 0))
    mean_ratio = float(settings.get("mean_flow_ratio", 0.25)) if mean_flow else 0.0
    # The largest speaker guidance scale the mean velocity is trained under.
    mean_guidance = float(settings.get("mean_flow_guidance_max", 4.0)) if mean_flow else 1.0
    alpha_min = float(settings.get("mean_flow_alpha_min", 0.05))
    # A fine-tune's pretrain has been through the curriculum already.
    alpha_share = float(settings.get("finetune_mean_flow_alpha_share", 0.0) if finetune
                        else settings.get("mean_flow_alpha_share", 0.0))
    backbone = compiled_backbone(
        model, bool(spec.get("compile", False)), spec.get("torch_compile_mode", "default"), device,
        dynamic=bucketed(settings),
    )
    # The backward runs outside autocast here, and a compiled graph's would
    # otherwise run under the forward's.
    backward_context = (
        partial(aot_config.patch, backward_pass_autocast="off") if backbone is not None else nullcontext
    )
    # Frozen parameters are left out of the gradient sync. Sampling, previews
    # and evaluation go through ``model`` itself.
    train_model = ranks.wrap(model)
    if settings.get("stream_seed") is not None:
        # Two models with different layers then train on the same noise and times.
        model.generator = torch.Generator(device).manual_seed(int(settings["stream_seed"]) + 1 + ranks.rank)
    embedder = embedder_of(name)

    if main_rank:
        print_model_summary([("Flow", model)], title="Rectified flow")
        print_settings_panel(
            [
                ("Model", f"{name}, {speakers} speakers" + (", voice frozen" if voice_frozen else "")),
                ("Data", f"{len(dataset)} clips ({len(holdout_entries)} held out), "
                         + (f"{len(loader.dataset)} cached items, " if settings.get("feature_cache", False)
                            else ("on-the-fly VAE latents, " if online_latent else ""))
                         + (f"whole clips in batches of up to {batch_size * settings['segment_frames']} frames, "
                            if bucketed(settings) else f"batch {batch_size} x {settings['segment_frames']} frames, ")
                         + f"{len(loader)} steps per epoch"),
                ("Epochs", f"{epoch} -> {total_epochs}, saving every {save_every}, {starting_point}"),
                ("Backbone", f"LYNXNet2 ({model.version})"
                             + (" with adaLN" if model.backbone.voice is not None else "")
                             + (", in-context ref" if model.backbone.in_context_ref else "")
                             + (f", shallow from t={model.t_start:g}" if model.t_start > 0 else "")
                             + (", dual timestep" if model.dual_timestep else "")
                             + (f", mean flow on {100 * mean_ratio:g}% of each batch" if mean_ratio > 0 else "")
                             + ((f" (alpha 1 -> {alpha_min:g} over {100 * alpha_share:g}% of the schedule)"
                                 if alpha_share > 0 else f" (alpha {alpha_min:g})") if mean_ratio > 0 else "")
                             + (f" under guidance up to {mean_guidance:g}"
                                if mean_ratio > 0 and mean_guidance > 1 else "")
                             + (", per-bin mel" if settings.get("mel_bin_norm", False) else "")
                             + (", compiled" if backbone is not None else "")),
                ("Training", f"{'Muon + AdamW' if isinstance(optimizer, MuonAdamW) else 'AdamW'}, lr {base_lr:g}, "
                             + (f"{warmup}-step warmup, " if warmup else "")
                             + f"cosine to {final_ratio:g}x at step {total_steps}, {precision_label(amp_dtype)} on "
                             + (torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU")
                             + (f" x {ranks.world} GPUs" if ranks.world > 1 else "")),
                ("Augment", f"key ±{settings.get('key_shift_range', 0):g} st "
                            f"({augment_share(settings, 'key_shift')}), "
                            "stretch x{:g}-{:g} ({}), ".format(
                                *settings.get("time_stretch_range", (1, 1)), augment_share(settings, "time_stretch"))
                            + f"speaker dropout {speaker_dropout:g}"
                            + (f", tension dropout {tension_dropout:g}" if tension_dropout > 0 else "")),
                ("Vocoder", os.path.basename(vocoder_path) if vocoder is not None else "none (previews without audio)"),
            ],
            title="Rectified flow",
        )

    export = {
        "config": config, "speaker_count": speakers, "embedder_model": embedder,
        "vocoder": vocoder_path if vocoder is not None else "",
    }
    recorder = EpochRecorder()
    model.train()
    data_wait = step_time = 0.0
    skipped_in_a_row = 0
    # Flow loss, aux loss, gradient norm and mean-flow loss summed over the
    # applied steps since the last log.
    window = torch.zeros(4, device=device)
    window_steps = 0
    while epoch <= total_epochs:
        metrics = ""
        if sampler is not None:
            sampler.set_epoch(epoch)
        with progress_task(
            len(loader), f"Epoch {epoch}/{total_epochs}", training=True, disable=not main_rank
        ) as (progress, task):
            fetch_started = time.perf_counter()
            for batch_index, (mel, inputs) in enumerate(loader):
                step_started = time.perf_counter()
                data_wait += step_started - fetch_started
                inputs = inputs.to(device, non_blocking=True)
                if latent_encoder is not None:
                    with torch.no_grad():
                        mel = latent_encoder.encode(mel.to(device, non_blocking=True))[:, :, : inputs.mask.shape[-1]]
                elif not model.is_latent:
                    mel = normalize_mel(mel.to(device, non_blocking=True), config["data"])
                else:
                    mel = mel.to(device, non_blocking=True)

                run_progress = schedule_progress(step, warmup, total_steps, lr_anchor)
                lr = learning_rate(base_lr, step, warmup, run_progress, final_ratio)
                for group in optimizer.param_groups:
                    group["lr"] = lr * group.get("lr_scale", 1.0)
                alpha = mean_flow_alpha(run_progress, alpha_share, alpha_min)
                with backward_context(), torch.autocast(
                    device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None
                ):
                    flow_loss, aux_loss, mean_losses = train_model(
                        mel * inputs.mask, inputs,
                        speaker_dropout=speaker_dropout, tension_dropout=tension_dropout,
                        breathiness_dropout=breathiness_dropout,
                        backbone=backbone, mean_ratio=mean_ratio, mean_guidance=mean_guidance, alpha=alpha,
                    )
                    loss = flow_loss
                    if mean_losses is not None:
                        loss = (1.0 - mean_ratio) * flow_loss + mean_ratio * mean_losses.objective
                        # Unweighted from here on, to read.
                        flow_loss = mean_losses.flow
                    if aux_loss is not None:
                        loss = loss + aux_weight * aux_loss
                grad_norm, step_skipped = optimizer_step(loss, model, optimizer, scaler, settings["grad_clip"])
                if step_skipped:
                    skipped += 1
                    skipped_in_a_row += 1
                    culprit = nonfinite_names(mel, inputs, model)
                    if skipped_in_a_row >= MAX_SKIPPED_IN_A_ROW:
                        raise FloatingPointError(
                            f"{skipped_in_a_row} steps in a row had a non-finite gradient. Non-finite: {culprit}."
                        )
                    if main_rank:
                        warning(f"Step {step + 1} skipped over a non-finite gradient. Non-finite: {culprit}.", tag=TAG)
                else:
                    skipped_in_a_row = 0
                    zero = flow_loss.new_zeros(())
                    window += torch.stack([
                        flow_loss.detach(),
                        aux_loss.detach() if aux_loss is not None else zero,
                        grad_norm,
                        mean_losses.mean if mean_losses is not None else zero,
                    ]).float()
                    window_steps += 1
                    ema.update(model)
                step += 1
                step_time += time.perf_counter() - step_started

                if main_rank:
                    if not metrics or (batch_index + 1) % METRICS_INTERVAL == 0:
                        metrics = f"loss={flow_loss.item():.4f}"
                    progress.update(task, advance=1, metrics=metrics)
                    emit_machine_progress(epoch, total_epochs, batch_index + 1, len(loader), step, metrics, 0)

                if step % LOG_INTERVAL == 0:
                    # Collective, so outside the rank check.
                    flow_mean, aux_mean, grad_mean, mean_mean = window / max(1, window_steps)
                    scalars = loss_scalars(
                        ranks, flow_mean, aux_mean if aux_loss is not None else None,
                        mean_mean if mean_ratio > 0 else None,
                    )
                    window.zero_()
                    window_steps = 0
                if step % LOG_INTERVAL == 0 and main_rank:
                    # Time the loop spent waiting on the loader; near zero when
                    # the workers keep up.
                    scalars["perf/data_wait_ms"] = 1000 * data_wait / LOG_INTERVAL
                    scalars["perf/step_ms"] = 1000 * step_time / LOG_INTERVAL
                    data_wait = step_time = 0.0
                    scalars[f"grad_avg_{LOG_INTERVAL}/grad_norm_{LOG_INTERVAL}"] = grad_mean.item()
                    scalars.update(conditioning_norms(model))
                    scalars["learning_rate/lr"] = lr
                    if mean_ratio > 0:
                        scalars["diag/mean_flow_alpha"] = alpha
                    scalars["diag/skipped_steps"] = skipped
                    if scaler is not None:
                        scalars["AMP/grad_scaler_scale"] = scaler.get_scale()
                    for tag, value in scalars.items():
                        writer.add_scalar(tag, value, step)
                if clips and step % preview_interval == 0:
                    preview(
                        model, ema, previews, clips, vocoder, config["data"], device, epoch, step,
                        ref_audios=ref_audios,
                    )
                if holdout is not None and eval_interval and step % eval_interval == 0:
                    evaluate(model, ema, holdout, config["data"], device, amp_dtype, writer, step, vocoder=vocoder)
                if ranks.stop_requested():
                    # Nothing is being written at a batch boundary.
                    finish_stop(writer)
                fetch_started = time.perf_counter()

        if main_rank:
            print(f"{name} | epoch={epoch} | step={step} | {recorder.record()}")
            if skipped:
                scale = "" if scaler is None else f" GradScaler at {scaler.get_scale():.0f}."
                info(f"{skipped} step(s) skipped so far.{scale}", tag=TAG)
            if epoch % save_every == 0 or epoch == total_epochs:
                save(out_dir, name, spec.get("checkpoints", "latest"), model, optimizer, ema, scaler, epoch, step,
                     skipped, schedule_progress(step, warmup, total_steps, lr_anchor), export)
                if clips:
                    preview(
                        model, ema, previews, clips, vocoder, config["data"], device, epoch, step,
                        ref_audios=ref_audios,
                    )
            writer.flush()
        epoch += 1

    if main_rank:
        writer.close()
        success("Flow training finished.", tag=TAG)


if __name__ == "__main__":
    main(sys.argv[1])
