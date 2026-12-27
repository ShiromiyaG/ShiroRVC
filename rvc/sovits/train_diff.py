"""Train the so-vits-svc 4.1 Shallow / Full Diffusion model (Unit2Mel + GaussianDiffusion).

Usage: ``python rvc/sovits/train_diff.py <spec.json>``
"""

from __future__ import annotations

import json
import os
import re
import sys

sys.path.append(os.getcwd())

import torch
import yaml
from torch.optim import lr_scheduler
from torch.utils.tensorboard import SummaryWriter

from rvc.lib.model_bundle import SOVITS_DIFFUSION_KIND
from rvc.lib.terminal import (
    info,
    print_model_summary,
    print_settings_panel,
    progress_task,
    success,
    warning,
)
from rvc.rectified.common import amp_setup, precision_label
from rvc.sovits.common import (
    DEFAULT_DIFF_LR_FINAL_RATIO,
    DotDict,
    default_nsf_hifigan_path,
    default_pretrained_path,
    diffusion_config_path,
    diffusion_dir,
    latest_checkpoint,
    resolve_path,
)
from rvc.sovits.diffusion.data_loaders import get_data_loaders
from rvc.sovits.diffusion.unit2mel import Unit2Mel
from rvc.sovits.diffusion.vocoder import Vocoder
from rvc.train.progress import EpochRecorder, emit_machine_progress
from rvc.train.schedules import prepare_schedulers
from rvc.train.setup import apply_precision_policy
from rvc.train.stop import finish_stop, install_stop_handlers, stop_was_requested, uninterruptible_save

TAG = "[SOVITS-DIFF]"
METRICS_INTERVAL = 8


def _load_diffusion_checkpoint(path: str, model: Unit2Mel, optimizer=None, restore_opt: bool = True) -> int:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    step = int(ckpt.get("global_step", 0))
    saved = ckpt.get("model", ckpt)
    state = model.state_dict()
    loaded = {}
    for k, v in state.items():
        if k in saved and saved[k].shape == v.shape:
            loaded[k] = saved[k]
        else:
            warning(f"Skipping mismatched diffusion parameter {k}.", tag=TAG)
            loaded[k] = v
    model.load_state_dict(loaded)
    if optimizer is not None and restore_opt:
        if ckpt.get("optimizer") is not None:
            try:
                optimizer.load_state_dict(ckpt["optimizer"])
            except Exception as err:
                warning(f"Could not restore diffusion optimizer ({err}); starting optimizer fresh.", tag=TAG)
        elif ckpt.get("lr") is not None:
            for pg in optimizer.param_groups:
                pg["lr"] = float(ckpt["lr"])
    return step


def _save_small_diffusion_model(
    expdir: str,
    model_name: str,
    model: Unit2Mel,
    epoch: int,
    step: int,
    config: dict | None = None,
) -> str:
    """Export a compact FP16 inference-only Diffusion checkpoint (without
    optimizer state, with embedded config).
    """
    compact_state = {
        k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
        for k, v in model.state_dict().items()
    }
    filename = f"{model_name}_diff_{epoch}e_{step}s.pt"
    out_path = os.path.join(expdir, filename)
    payload = {
        "kind": SOVITS_DIFFUSION_KIND,
        "global_step": int(step),
        "epoch": int(epoch),
        "model": compact_state,
        "inference_only": True,
    }
    if config is not None:
        payload["config"] = config
    tmp = out_path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, out_path)
    return filename


def _save_diffusion_checkpoint(
    expdir: str,
    model_name: str,
    model: Unit2Mel,
    optimizer,
    epoch: int,
    step: int,
    save_opt: bool,
    keep_ckpts: int,
    config: dict | None = None,
    save_weight_models: bool = True,
) -> str:
    path = os.path.join(expdir, f"model_{step}.pt")
    payload = {
        "kind": SOVITS_DIFFUSION_KIND,
        "global_step": int(step),
        "model": model.state_dict(),
    }
    if config is not None:
        payload["config"] = config
    if optimizer is not None and optimizer.param_groups:
        payload["lr"] = float(optimizer.param_groups[0]["lr"])
    if save_opt and optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    small_name = None
    with uninterruptible_save(f"saving diffusion model_{step}.pt"):
        tmp = path + ".tmp"
        torch.save(payload, tmp)
        os.replace(tmp, path)
        if save_weight_models:
            small_name = _save_small_diffusion_model(expdir, model_name, model, epoch, step, config=config)
        if keep_ckpts > 0:
            files = [
                f for f in os.listdir(expdir)
                if re.match(r"^model_(\d+)\.pt$", f) and f != "model_0.pt"
            ]
            files.sort(key=lambda f: int(re.search(r"(\d+)", f).group(1)))
            for old in files[:-keep_ckpts]:
                try:
                    os.remove(os.path.join(expdir, old))
                except OSError:
                    pass
    extra = f" + small model {small_name}" if small_name else ""
    info(f"Saved diffusion checkpoint {os.path.basename(path)}{extra}.", tag=TAG)
    return path


def _validate(args, model: Unit2Mel, loader_valid, device) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for data in loader_valid:
            for k in list(data.keys()):
                if not k.startswith("name"):
                    data[k] = data[k].to(device)
            loss = model(
                data["units"].float(),
                data["f0"].float(),
                data["volume"].float(),
                data["spk_id"],
                gt_spec=data["mel"].float(),
                infer=False,
                k_step=model.k_step_max,
            )
            total += float(loss.item())
            count += 1
    model.train()
    return total / max(1, count)


def train_diffusion(spec: dict) -> None:
    install_stop_handlers()
    model_name = spec["model_name"]
    cfg_path = diffusion_config_path(model_name)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing {cfg_path}; preprocess and extract features with diffusion enabled first.")

    with open(cfg_path, encoding="utf-8") as fh:
        raw_cfg = yaml.safe_load(fh)

    expdir = str(diffusion_dir(model_name))
    os.makedirs(expdir, exist_ok=True)
    raw_cfg["env"]["expdir"] = expdir.replace("\\", "/")

    gpu_str = str(spec.get("gpu", "0")).split("-")[0].strip()
    if torch.cuda.is_available() and gpu_str.isdigit():
        gpu_id = int(gpu_str)
        torch.cuda.set_device(gpu_id)
        device = torch.device(f"cuda:{gpu_id}")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        raw_cfg["device"] = "cuda"
        raw_cfg["env"]["gpu_id"] = gpu_id
    else:
        device = torch.device("cpu")
        raw_cfg["device"] = "cpu"

    if spec.get("batch_size"):
        raw_cfg["train"]["batch_size"] = int(spec["batch_size"])
    if spec.get("total_epochs"):
        raw_cfg["train"]["epochs"] = int(spec["total_epochs"])
    if spec.get("learning_rate") and float(spec["learning_rate"]) > 0:
        raw_cfg["train"]["lr"] = float(spec["learning_rate"])
    if spec.get("k_step_max") is not None:
        raw_cfg["model"]["k_step_max"] = int(spec["k_step_max"])
    if spec.get("cache_all_data") is not None:
        raw_cfg["train"]["cache_all_data"] = bool(spec["cache_all_data"])
    if spec.get("cache_device"):
        raw_cfg["train"]["cache_device"] = str(spec["cache_device"])
    if spec.get("vocoder_ckpt"):
        raw_cfg["vocoder"]["ckpt"] = str(spec["vocoder_ckpt"]).replace("\\", "/")
    elif not os.path.isfile(resolve_path(raw_cfg["vocoder"].get("ckpt", ""))):
        raw_cfg["vocoder"]["ckpt"] = default_nsf_hifigan_path().replace("\\", "/")
    if spec.get("duration") and float(spec["duration"]) > 0:
        raw_cfg["data"]["duration"] = float(spec["duration"])

    # Persist updated config.yaml so inference automatically matches training settings
    with open(cfg_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(raw_cfg, fh, sort_keys=False)

    args = DotDict(raw_cfg)
    vocoder = Vocoder(args.vocoder.type, args.vocoder.ckpt, device=device)

    model = Unit2Mel(
        args.data.encoder_out_channels,
        args.model.n_spk,
        args.model.use_pitch_aug,
        vocoder.dimension,
        args.model.n_layers,
        args.model.n_chans,
        args.model.n_hidden,
        args.model.timesteps,
        args.model.k_step_max,
    ).to(device)

    lr = float(args.train.lr)
    try:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=float(args.train.weight_decay), fused=(device.type == "cuda")
        )
    except (RuntimeError, TypeError):
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(args.train.weight_decay))

    fresh = bool(spec.get("fresh", False))
    global_step = 0
    starting_point = "from scratch"
    resume = None if fresh else latest_checkpoint(expdir, "model_*.pt", exclude_zero=True)
    if resume:
        global_step = _load_diffusion_checkpoint(resume, model, optimizer, restore_opt=True)
        starting_point = f"resumed from {os.path.basename(resume)} (step {global_step})"
    elif bool(spec.get("pretrained", True)):
        pre_diff = resolve_path(spec.get("pretrained_diffusion", ""))
        if not pre_diff:
            for cand in (os.path.join(expdir, "model_0.pt"), str(default_pretrained_path("diffusion"))):
                if os.path.isfile(cand):
                    pre_diff = cand
                    break
        if pre_diff and os.path.isfile(pre_diff):
            _load_diffusion_checkpoint(pre_diff, model, None, restore_opt=False)
            starting_point = f"pretrained {os.path.basename(pre_diff)}"

    loader_train, loader_valid = get_data_loaders(args, whole_audio=False)
    if len(loader_train) == 0:
        raise ValueError("Diffusion training dataset is empty; run feature extraction with Diffusion enabled.")

    amp_dtype, scaler = amp_setup(spec.get("precision", "fp32"), device, TAG)
    apply_precision_policy(model, amp_dtype)
    total_epochs = int(args.train.epochs)
    save_every_epochs = max(0, int(spec.get("save_every", 10)))
    eval_interval = int(spec.get("eval_interval", 0) or 0)
    log_interval = max(1, int(args.train.interval_log))
    keep_ckpts = int(spec.get("keep_ckpts", 3))
    save_opt = bool(spec.get("save_opt", args.train.save_opt))
    save_weight_models = bool(spec.get("save_weight_models", True))

    resumed = bool(resume)
    use_lr_final_ratio = bool(spec.get("use_lr_final_ratio", True))
    if use_lr_final_ratio:
        raw_ratio = spec.get("lr_final_ratio")
        if raw_ratio is None or float(raw_ratio) <= 0:
            raw_ratio = args.train.get("lr_final_ratio", DEFAULT_DIFF_LR_FINAL_RATIO)
        lr_final_ratio = min(1.0, max(1e-6, float(raw_ratio)))
        for pg in optimizer.param_groups:
            pg["initial_lr"] = lr
            if not resumed:
                pg["lr"] = lr
            pg["weight_decay"] = float(args.train.weight_decay)
        scheduler, _ = prepare_schedulers(
            optimizer,
            optimizer,
            lr_scheduler_g="cosine annealing step",
            lr_scheduler_d="none",
            exp_decay_gamma=float(args.train.gamma),
            total_epoch_count=total_epochs,
            epoch_str=1,
            global_step=global_step,
            train_loader=loader_train,
            fresh_start=not resumed,
            lr_final_ratio=lr_final_ratio,
            horizon_start_step=max(0, global_step - 1) if resumed else 0,
        )
        lr_desc = f"lr={lr:g} (cosine -> {lr_final_ratio:g}x)"
    else:
        for pg in optimizer.param_groups:
            pg["initial_lr"] = lr
            pg["lr"] = lr * (float(args.train.gamma) ** max((global_step - 2) // int(args.train.decay_step), 0))
            pg["weight_decay"] = float(args.train.weight_decay)
        scheduler = lr_scheduler.StepLR(
            optimizer,
            step_size=int(args.train.decay_step),
            gamma=float(args.train.gamma),
            last_epoch=global_step - 2,
        )
        lr_desc = f"lr={lr:g} (step {int(args.train.decay_step)} x{float(args.train.gamma):g})"

    writer = SummaryWriter(os.path.join(expdir, "eval"))
    print_model_summary([("Diffusion (Unit2Mel)", model)], title="so-vits-svc 4.1 Diffusion")
    print_settings_panel(
        [
            ("Model", f"{model_name} (n_spk={args.model.n_spk}, timesteps={model.timesteps}, k_step_max={model.k_step_max})"),
            ("Data", f"{len(loader_train.dataset)} clips, batch {args.train.batch_size}, {len(loader_train)} steps/epoch"),
            ("Epochs", f"1 -> {total_epochs}, {starting_point}"),
            ("Vocoder", os.path.basename(args.vocoder.ckpt)),
            ("Training", f"AdamW {lr_desc}, {precision_label(amp_dtype)} on "
                         + (torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU")
                         + (", export small model" if save_weight_models else "")),
        ],
        title="so-vits-svc 4.1 Diffusion",
    )

    recorder = EpochRecorder()
    model.train()
    for epoch in range(1, total_epochs + 1):
        metrics = ""
        with progress_task(len(loader_train), f"Epoch {epoch}/{total_epochs}", training=True) as (progress, task_id):
            for batch_idx, data in enumerate(loader_train):
                optimizer.zero_grad(set_to_none=True)
                for k in list(data.keys()):
                    if not k.startswith("name"):
                        data[k] = data[k].to(device, non_blocking=True)

                with torch.amp.autocast(
                    device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None
                ):
                    loss = model(
                        data["units"].float(),
                        data["f0"].float(),
                        data["volume"].float(),
                        data["spk_id"],
                        aug_shift=data["aug_shift"].float(),
                        gt_spec=data["mel"].float(),
                        infer=False,
                        k_step=model.k_step_max,
                    )

                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite diffusion loss at step {global_step}.")

                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
                scheduler.step()
                global_step += 1

                if not metrics or (batch_idx + 1) % METRICS_INTERVAL == 0:
                    metrics = f"loss={loss.item():.4f}"
                progress.update(task_id, advance=1, metrics=metrics)
                emit_machine_progress(epoch, total_epochs, batch_idx + 1, len(loader_train), global_step, metrics, 0)

                if global_step % log_interval == 0:
                    writer.add_scalar("train/loss", loss.item(), global_step)
                    writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], global_step)

                if eval_interval > 0 and global_step % eval_interval == 0:
                    _save_diffusion_checkpoint(
                        expdir, model_name, model, optimizer, epoch, global_step,
                        save_opt, keep_ckpts, config=raw_cfg, save_weight_models=save_weight_models,
                    )
                    if len(loader_valid) > 0:
                        val_loss = _validate(args, model, loader_valid, device)
                        writer.add_scalar("validation/loss", val_loss, global_step)
                        info(f"Validation loss at step {global_step}: {val_loss:.4f}", tag=TAG)

                if stop_was_requested():
                    _save_diffusion_checkpoint(
                        expdir, model_name, model, optimizer, epoch, global_step,
                        save_opt, keep_ckpts, config=raw_cfg, save_weight_models=save_weight_models,
                    )
                    finish_stop(writer)
                    return

        print(f"{model_name} (diff) | epoch={epoch}/{total_epochs} | step={global_step} | {recorder.record()}")
        if (save_every_epochs > 0 and epoch % save_every_epochs == 0) or epoch == total_epochs:
            _save_diffusion_checkpoint(
                expdir, model_name, model, optimizer, epoch, global_step,
                save_opt, keep_ckpts, config=raw_cfg, save_weight_models=save_weight_models,
            )
            if len(loader_valid) > 0:
                val_loss = _validate(args, model, loader_valid, device)
                writer.add_scalar("validation/loss", val_loss, global_step)
        writer.flush()

    writer.close()
    success("so-vits-svc 4.1 Diffusion training finished.", tag=TAG)


def main(spec_path: str) -> None:
    with open(spec_path, encoding="utf-8") as fh:
        spec = json.load(fh)
    train_diffusion(spec)


if __name__ == "__main__":
    main(sys.argv[1])
