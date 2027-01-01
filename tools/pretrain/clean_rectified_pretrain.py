"""Strip a rectified flow (v1/v2/v3) or vocoder (v1/v2/v3-compatible) export down
to what a fine-tune reads.

Every speaker-indexed table (``encoder.speaker.weight``, ``encoder.timbre_bank.weight``,
``encoder.speaker_f0.weight``) becomes one row — the mean of the trained
speakers — plus the null row, matching ``resize_speakers`` so fine-tunes start
from the same state while the pretrain's voices and their count are gone. Of
the config only the mel settings and the network's own layout stay; the
training settings, the counters and the vocoder path are dropped.

    python tools/pretrain/clean_rectified_pretrain.py logs/run/flow/run_flow_10e_40200s.pth flow_pretrain.pth
    python tools/pretrain/clean_rectified_pretrain.py logs/run/vocoder/run_vocoder_27e_108864s.pth vocoder_pretrain.pth

The output's name is yours to choose: the export's carries the run, its epoch
and its step.
"""

import argparse
import os
import sys
from pathlib import Path

import torch

now_dir = os.getcwd()
sys.path.append(now_dir)

from rvc.lib.terminal import error as print_error, info, install_rich_print, success

TAG = "[CLEAN]"
SPEAKER_TABLE = "encoder.speaker.weight"
#: All speaker-indexed tables across rectified flow v1, v2, and v3.
SPEAKER_TABLES = (
    "encoder.speaker.weight",
    "encoder.timbre_bank.weight",
    "encoder.speaker_f0.weight",
)
#: Top-level fields a load path reads, besides ``config`` and ``model``.
KEEP = {
    "rectified_flow": ("kind", "embedder_model"),
    "rectified_vocoder": ("kind", "architecture", "recipe", "version"),
}
#: The config section that holds each kind's network layout.
SECTION = {
    "rectified_flow": "flow",
    "rectified_vocoder": "vocoder",
}


def anonymous_speakers(state: dict) -> tuple[dict, list[str]]:
    """``state`` with every speaker-indexed table cut to the trained speakers'
    mean and the null row (matching ``resize_speakers``). Returns
    ``(new_state, anonymized_table_names)``."""
    state = dict(state)
    touched = []
    for key in SPEAKER_TABLES:
        if key not in state:
            continue
        table = state[key].float()
        if table.shape[0] <= 1:
            continue
        trained, null = table[:-1], table[-1:]
        mean_row = trained.mean(0, keepdim=True)
        state[key] = torch.cat((mean_row, null), dim=0)
        touched.append(key)
    return state, touched


def _detect_flow_version(model_cfg: dict, state: dict) -> str:
    declared = str(model_cfg.get("version") or "").lower()
    if declared in ("v1", "v2", "v3", "v4"):
        return declared
    if any(
        k.startswith(("backbone.down_proj.", "backbone.shared_adaln.", "backbone.voice_adaln.", "backbone.repa_proj."))
        for k in state
    ):
        return "v4"
    if any(
        k.startswith(("phonation_predictor.", "f0_refiner.", "duration_predictor.", "backbone.ref_encoder."))
        for k in state
    ):
        return "v3"
    if any(k.startswith("encoder.timbre_bank") for k in state):
        return "v2"
    return "v1"


def clean_export(checkpoint: dict):
    """The cleaned export and the lines of its report."""
    kind = checkpoint.get("kind")
    if kind not in KEEP or "model" not in checkpoint or "config" not in checkpoint:
        raise ValueError(
            "not a rectified flow or vocoder export (a training checkpoint has no 'kind')."
        )
    section = SECTION[kind]
    config = checkpoint["config"]
    if section not in config or "model" not in config[section]:
        raise ValueError(f"export config is missing config.{section}.model.")
    out = {key: checkpoint[key] for key in KEEP[kind] if key in checkpoint}
    out["config"] = {"data": config["data"], section: {"model": config[section]["model"]}}
    out["model"] = dict(checkpoint["model"])
    lines = [f"kept:    {key} = {out[key]!r}" for key in KEEP[kind] if key in out]
    lines.append(f"kept:    config.data, config.{section}.model")

    if kind == "rectified_flow":
        model_cfg = config[section]["model"]
        version = _detect_flow_version(model_cfg, out["model"])
        lines.append(f"version: {version}")
        speakers = out["model"][SPEAKER_TABLE].shape[0] - 1 if SPEAKER_TABLE in out["model"] else 0
        out["model"], touched = anonymous_speakers(out["model"])
        out["speaker_count"] = 1
        tables = ", ".join(touched) if touched else "none"
        lines.append(f"speakers: {speakers} rows -> their mean, speaker_count = 1 ({tables})")
    elif kind == "rectified_vocoder":
        data_cfg = config["data"]
        model_cfg = config[section]["model"]
        sr = data_cfg.get("sample_rate")
        ref_sr = model_cfg.get("ref_sample_rate")
        arch = out.get("architecture", "?")
        if ref_sr:
            lines.append(f"vocoder: {arch}, sr={sr} Hz, ref_sr={ref_sr} Hz (v2/v3 multi-SR compatible)")
        else:
            lines.append(f"vocoder: {arch}, sr={sr} Hz")

    dropped = [key for key in checkpoint if key not in out]
    dropped += [f"config.{key}" for key in config if key not in out["config"]]
    dropped += [f"config.{section}.{key}" for key in config[section] if key != "model"]
    lines.append("dropped: " + ", ".join(dropped))
    return out, lines


def main() -> int:
    install_rich_print()
    parser = argparse.ArgumentParser(
        description="Strip a rectified flow (v1/v2/v3) or vocoder export to a pretrain."
    )
    parser.add_argument("export", help="A *_flow_*.pth or *_vocoder_*.pth export.")
    parser.add_argument("output", help="Where to write the pretrain.")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing the output.")
    args = parser.parse_args()

    source, output = Path(args.export), Path(args.output)
    try:
        if output.exists() and not args.overwrite:
            raise FileExistsError(f"{output} exists; pass --overwrite to replace.")
        payload, lines = clean_export(torch.load(source, map_location="cpu", weights_only=True))
        info(f"{source.name} -> {output.name}", tag=TAG)
        for line in lines:
            info(f"  {line}", tag=TAG)
        output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, output)
        success(f"Pretrain written to {output}.", tag=TAG)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print_error(f"{source.name}: {exc}", tag=TAG)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
