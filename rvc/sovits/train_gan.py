"""Train the so-vits-svc 4.1 GAN (SynthesizerTrn + MultiPeriodDiscriminator).

Usage: ``python rvc/sovits/train_gan.py <spec.json>``
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time

sys.path.append(os.getcwd())

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from rvc.lib.model_bundle import SOVITS_GAN_KIND
from rvc.lib.terminal import (
    info,
    print_model_summary,
    print_settings_panel,
    progress_task,
    success,
    warning,
)
from rvc.rectified.common import amp_setup, precision_label
from rvc.rectified.distributed import Ranks, launch, parse_gpus
from rvc.sovits.common import (
    DEFAULT_GAN_LR_FINAL_RATIO,
    default_pretrained_path,
    experiment_dir,
    gan_config_path,
    latest_checkpoint,
    resolve_path,
)
from rvc.sovits.data_utils import BucketBatchSampler, TextAudioCollate, TextAudioSpeakerLoader
from rvc.sovits.models import MultiPeriodDiscriminator, SynthesizerTrn
from rvc.sovits.modules import commons
from rvc.sovits.modules.losses import discriminator_loss, feature_loss, generator_loss, kl_loss
from rvc.sovits.modules.mel_processing import mel_spectrogram_torch, spec_to_mel_torch
from rvc.sovits import utils
from rvc.train.progress import EpochRecorder, emit_machine_progress
from rvc.train.schedules import prepare_schedulers
from rvc.train.setup import apply_precision_policy, loader_workers
from rvc.train.stop import finish_stop, install_stop_handlers, uninterruptible_save

TAG = "[SOVITS-GAN]"
METRICS_INTERVAL = 8


def _unwrap(model):
    return model.module if hasattr(model, "module") else model


def _load_config(spec: dict):
    model_name = spec["model_name"]
    cfg_path = gan_config_path(model_name)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing {cfg_path}; preprocess and extract features first.")
    with open(cfg_path, encoding="utf-8") as fh:
        raw = json.load(fh)
    # Apply run-spec overrides to the config copy in memory (and persist key training hyperparams)
    train_cfg = raw["train"]
    if spec.get("batch_size"):
        train_cfg["batch_size"] = int(spec["batch_size"])
    if spec.get("total_epochs"):
        train_cfg["epochs"] = int(spec["total_epochs"])
    if spec.get("learning_rate") and float(spec["learning_rate"]) > 0:
        train_cfg["learning_rate"] = float(spec["learning_rate"])
    if spec.get("keep_ckpts") is not None:
        train_cfg["keep_ckpts"] = int(spec["keep_ckpts"])
    if spec.get("all_in_mem") is not None:
        train_cfg["all_in_mem"] = bool(spec["all_in_mem"])
    if spec.get("eval_interval") is not None:
        train_cfg["eval_interval"] = int(spec["eval_interval"])
    hps = utils.HParams(**raw)
    hps.model_dir = str(experiment_dir(model_name))
    return hps, raw


def _evaluate(hps, generator, eval_loader, writer_eval, device, global_step: int):
    gen = _unwrap(generator)
    gen.eval()
    image_dict = {}
    audio_dict = {}
    with torch.no_grad():
        for batch_idx, items in enumerate(eval_loader):
            if batch_idx >= 2:
                break
            c, f0, spec, y, spk, _lengths, uv, volume = items
            g = spk[:1].to(device)
            spec, y = spec[:1].to(device), y[:1].to(device)
            c, f0, uv = c[:1].to(device), f0[:1].to(device), uv[:1].to(device)
            if volume is not None:
                volume = volume[:1].to(device)
            mel = spec_to_mel_torch(
                spec,
                hps.data.filter_length,
                hps.data.n_mel_channels,
                hps.data.sampling_rate,
                hps.data.mel_fmin,
                hps.data.mel_fmax,
            )
            y_hat, _ = gen.infer(c, f0, uv, g=g, vol=volume)
            y_hat_mel = mel_spectrogram_torch(
                y_hat.squeeze(1).float(),
                hps.data.filter_length,
                hps.data.n_mel_channels,
                hps.data.sampling_rate,
                hps.data.hop_length,
                hps.data.win_length,
                hps.data.mel_fmin,
                hps.data.mel_fmax,
            )
            audio_dict[f"gen/audio_{batch_idx}"] = y_hat[0].float().cpu()
            audio_dict[f"gt/audio_{batch_idx}"] = y[0].float().cpu()
            if batch_idx == 0:
                image_dict["gen/mel"] = utils.plot_spectrogram_to_numpy(y_hat_mel[0].float().cpu().numpy())
                image_dict["gt/mel"] = utils.plot_spectrogram_to_numpy(mel[0].float().cpu().numpy())
    if writer_eval is not None and (image_dict or audio_dict):
        utils.summarize(
            writer=writer_eval,
            global_step=global_step,
            images=image_dict,
            audios=audio_dict,
            audio_sampling_rate=hps.data.sampling_rate,
        )
    gen.train()


def _save_small_gan_model(
    model_dir: str,
    model_name: str,
    net_g,
    epoch: int,
    step: int,
    config: dict | None = None,
) -> str:
    """Export a compact FP16 inference-only GAN checkpoint (without ``enc_q``
    or optimizer state, with embedded config), matching Classic RVC's small
    weight model format.
    """
    gen = _unwrap(net_g)
    raw_state = gen.state_dict()
    compact_state = {
        k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
        for k, v in raw_state.items()
        if "enc_q" not in k
    }
    filename = f"{model_name}_{epoch}e_{step}s.pth"
    out_path = os.path.join(model_dir, filename)
    payload = {
        "kind": SOVITS_GAN_KIND,
        "model": compact_state,
        "epoch": int(epoch),
        "step": int(step),
        "iteration": int(epoch),
        "inference_only": True,
    }
    if config is not None:
        payload["config"] = config
    tmp = out_path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, out_path)
    return filename


def _save_pair(
    model_dir: str,
    model_name: str,
    net_g,
    optim_g,
    net_d,
    optim_d,
    lr: float,
    epoch: int,
    step: int,
    keep_ckpts: int,
    config: dict | None = None,
    save_weight_models: bool = True,
):
    g_path = os.path.join(model_dir, f"G_{step}.pth")
    d_path = os.path.join(model_dir, f"D_{step}.pth")
    small_name = None
    with uninterruptible_save(f"saving G_{step}.pth / D_{step}.pth"):
        utils.save_checkpoint(net_g, optim_g, lr, epoch, g_path, config=config, kind=SOVITS_GAN_KIND)
        utils.save_checkpoint(net_d, optim_d, lr, epoch, d_path)
        if save_weight_models:
            small_name = _save_small_gan_model(model_dir, model_name, net_g, epoch, step, config=config)
        if keep_ckpts > 0:
            utils.clean_checkpoints(path_to_models=model_dir, n_ckpts_to_keep=keep_ckpts, sort_by_time=True)
    extra = f" + small model {small_name}" if small_name else ""
    info(f"Saved checkpoints G_{step}.pth and D_{step}.pth{extra} (epoch {epoch}).", tag=TAG)


def train(ranks: Ranks, spec_path: str) -> None:
    with open(spec_path, encoding="utf-8") as fh:
        spec = json.load(fh)
    install_stop_handlers()
    ranks.setup()
    main_rank = ranks.main
    device = ranks.device

    hps, raw_cfg = _load_config(spec)
    model_dir = hps.model_dir
    os.makedirs(model_dir, exist_ok=True)
    torch.manual_seed(int(hps.train.seed))
    if device.type == "cuda":
        # Variable-length batches trigger ~2.4s cuDNN re-autotune stalls when
        # benchmark=True; disabling it + enabling TF32 is dramatically faster.
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    all_in_mem = bool(hps.train.all_in_mem)
    train_dataset = TextAudioSpeakerLoader(hps.data.training_files, hps, all_in_mem=all_in_mem)
    if len(train_dataset) == 0:
        raise ValueError("Training dataset is empty; preprocess and extract features first.")
    batch_size = min(int(hps.train.batch_size), len(train_dataset))
    num_workers = 0 if all_in_mem else loader_workers(4)
    collate_fn = TextAudioCollate()
    drop_last = len(train_dataset) >= batch_size * ranks.world
    batch_sampler = BucketBatchSampler(
        train_dataset.lengths,
        batch_size=batch_size,
        num_replicas=ranks.world,
        rank=ranks.rank,
        shuffle=True,
        drop_last=drop_last,
    )
    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": (device.type == "cuda"),
        "batch_sampler": batch_sampler,
        "collate_fn": collate_fn,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
    train_loader = DataLoader(train_dataset, **loader_kwargs)

    eval_loader = None
    if main_rank and os.path.isfile(hps.data.validation_files):
        eval_dataset = TextAudioSpeakerLoader(hps.data.validation_files, hps, all_in_mem=all_in_mem, vol_aug=False)
        if len(eval_dataset) > 0:
            eval_loader = DataLoader(eval_dataset, num_workers=0, shuffle=False, batch_size=1, collate_fn=collate_fn)

    net_g = SynthesizerTrn(
        hps.data.filter_length // 2 + 1,
        hps.train.segment_size // hps.data.hop_length,
        **hps.model,
    ).to(device)
    net_d = MultiPeriodDiscriminator(hps.model.use_spectral_norm).to(device)

    lr = float(hps.train.learning_rate)
    use_fused = device.type == "cuda"
    try:
        optim_g = torch.optim.AdamW(
            net_g.parameters(), lr, betas=tuple(hps.train.betas), eps=float(hps.train.eps), fused=use_fused
        )
        optim_d = torch.optim.AdamW(
            net_d.parameters(), lr, betas=tuple(hps.train.betas), eps=float(hps.train.eps), fused=use_fused
        )
    except (RuntimeError, TypeError):
        optim_g = torch.optim.AdamW(net_g.parameters(), lr, betas=tuple(hps.train.betas), eps=float(hps.train.eps))
        optim_d = torch.optim.AdamW(net_d.parameters(), lr, betas=tuple(hps.train.betas), eps=float(hps.train.eps))

    net_g = ranks.wrap(net_g)
    net_d = ranks.wrap(net_d)

    epoch_start = 1
    global_step = 0
    starting_point = "from scratch"
    fresh = bool(spec.get("fresh", False))

    resume_g = None if fresh else latest_checkpoint(model_dir, "G_*.pth", exclude_zero=True)
    resume_d = None if fresh else latest_checkpoint(model_dir, "D_*.pth", exclude_zero=True)
    if resume_g and resume_d:
        _, _, _, epoch_start = utils.load_checkpoint(resume_g, net_g, optim_g, skip_optimizer=False)
        _, _, _, _ = utils.load_checkpoint(resume_d, net_d, optim_d, skip_optimizer=False)
        epoch_start = max(int(epoch_start), 1)
        base = os.path.splitext(os.path.basename(resume_g))[0]
        global_step = int(base.rsplit("_", 1)[-1]) + 1
        starting_point = f"resumed from {os.path.basename(resume_g)} (step {global_step})"
    elif bool(spec.get("pretrained", True)):
        pre_g = resolve_path(spec.get("pretrained_g", ""))
        pre_d = resolve_path(spec.get("pretrained_d", ""))
        if not pre_g:
            for cand_g in (os.path.join(model_dir, "G_0.pth"), str(default_pretrained_path("gan_g"))):
                if os.path.isfile(cand_g):
                    pre_g = cand_g
                    break
        if not pre_d:
            for cand_d in (os.path.join(model_dir, "D_0.pth"), str(default_pretrained_path("gan_d"))):
                if os.path.isfile(cand_d):
                    pre_d = cand_d
                    break
        if pre_g and os.path.isfile(pre_g):
            utils.load_checkpoint(pre_g, net_g, None, skip_optimizer=True)
            starting_point = f"pretrained {os.path.basename(pre_g)}"
        if pre_d and os.path.isfile(pre_d):
            utils.load_checkpoint(pre_d, net_d, None, skip_optimizer=True)

    # Ensure model weights stay float32 master weights for mixed-precision training
    net_g = net_g.float()
    net_d = net_d.float()

    amp_dtype, scaler = amp_setup(spec.get("precision", "fp32"), device, TAG)
    apply_precision_policy(net_g, amp_dtype)
    total_epochs = int(hps.train.epochs)
    save_every_epochs = max(0, int(spec.get("save_every", 10)))
    eval_interval = (
        int(spec["eval_interval"])
        if spec.get("eval_interval") is not None
        else int(hps.train.eval_interval or 0)
    )
    log_interval = max(1, int(hps.train.log_interval))
    keep_ckpts = int(hps.train.keep_ckpts)
    save_weight_models = bool(spec.get("save_weight_models", True))
    warmup_epoch = int(hps.train.warmup_epochs)

    resumed = bool(resume_g and resume_d)
    use_lr_final_ratio = bool(spec.get("use_lr_final_ratio", True))
    if use_lr_final_ratio:
        raw_ratio = spec.get("lr_final_ratio")
        if raw_ratio is None or float(raw_ratio) <= 0:
            raw_ratio = hps.train.get("lr_final_ratio", DEFAULT_GAN_LR_FINAL_RATIO)
        lr_final_ratio = min(1.0, max(1e-6, float(raw_ratio)))
    else:
        lr_final_ratio = None

    for opt in (optim_g, optim_d):
        for pg in opt.param_groups:
            if not resumed:
                pg["initial_lr"] = lr
                pg["lr"] = lr
            else:
                pg.setdefault("initial_lr", lr)

    scheduler_g, scheduler_d = prepare_schedulers(
        optim_g,
        optim_d,
        lr_scheduler_g="exp decay epoch",
        lr_scheduler_d="exp decay epoch",
        exp_decay_gamma=float(hps.train.lr_decay),
        total_epoch_count=total_epochs,
        epoch_str=epoch_start,
        global_step=global_step,
        train_loader=train_loader,
        fresh_start=not resumed,
        lr_final_ratio=lr_final_ratio,
    )

    lr_desc = (
        f"lr={lr:g} (exp -> {lr_final_ratio:g}x)"
        if lr_final_ratio is not None
        else f"lr={lr:g} (exp decay {float(hps.train.lr_decay):g})"
    )

    writer = SummaryWriter(log_dir=os.path.join(model_dir, "eval")) if main_rank else None

    if main_rank:
        print_model_summary([("Generator", _unwrap(net_g)), ("Discriminator", _unwrap(net_d))], title="so-vits-svc 4.1 GAN")
        print_settings_panel(
            [
                ("Model", f"{spec['model_name']} ({len(hps.spk)} speaker(s), encoder={hps.model.speech_encoder})"),
                ("Data", f"{len(train_dataset)} clips, batch {batch_size}, {len(train_loader)} steps/epoch"),
                ("Epochs", f"{epoch_start} -> {total_epochs}, {starting_point}"),
                ("Training", f"AdamW {lr_desc}, {precision_label(amp_dtype)} on "
                             + (torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU")),
                ("Checkpoints", f"save every {save_every_epochs} epochs"
                                + (f" / {eval_interval} steps" if eval_interval > 0 else "")
                                + (f", keep {keep_ckpts}" if keep_ckpts > 0 else ", keep all")
                                + (", export small model" if save_weight_models else "")),
            ],
            title="so-vits-svc 4.1 GAN",
        )

    recorder = EpochRecorder()
    raw_net_d = _unwrap(net_d)
    d_params = list(raw_net_d.parameters())
    for epoch in range(epoch_start, total_epochs + 1):
        batch_sampler.set_epoch(epoch)
        if warmup_epoch > 0 and epoch <= warmup_epoch:
            warm_lr = lr / warmup_epoch * epoch
            for pg in optim_g.param_groups:
                pg["lr"] = warm_lr
            for pg in optim_d.param_groups:
                pg["lr"] = warm_lr

        net_g.train()
        net_d.train()
        metrics = ""
        with progress_task(
            len(train_loader), f"Epoch {epoch}/{total_epochs}", training=True, disable=not main_rank
        ) as (progress, task_id):
            for batch_idx, items in enumerate(train_loader):
                c, f0, spec_t, y, spk, lengths, uv, volume = items
                g = spk.to(device, non_blocking=True)
                spec_t = spec_t.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                c = c.to(device, non_blocking=True)
                f0 = f0.to(device, non_blocking=True)
                uv = uv.to(device, non_blocking=True)
                lengths = lengths.to(device, non_blocking=True)
                if volume is not None:
                    volume = volume.to(device, non_blocking=True)

                mel = spec_to_mel_torch(
                    spec_t,
                    hps.data.filter_length,
                    hps.data.n_mel_channels,
                    hps.data.sampling_rate,
                    hps.data.mel_fmin,
                    hps.data.mel_fmax,
                )

                with torch.amp.autocast(
                    device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None
                ):
                    y_hat, ids_slice, z_mask, (z, z_p, m_p, logs_p, m_q, logs_q), pred_lf0, norm_lf0, lf0 = net_g(
                        c, f0, uv, spec_t, g=g, c_lengths=lengths, spec_lengths=lengths, vol=volume
                    )
                    y_mel = commons.slice_segments(mel, ids_slice, hps.train.segment_size // hps.data.hop_length)
                    with torch.amp.autocast(device.type, enabled=False):
                        y_hat_mel = mel_spectrogram_torch(
                            y_hat.squeeze(1).float(),
                            hps.data.filter_length,
                            hps.data.n_mel_channels,
                            hps.data.sampling_rate,
                            hps.data.hop_length,
                            hps.data.win_length,
                            hps.data.mel_fmin,
                            hps.data.mel_fmax,
                        )
                    y_slice = commons.slice_segments(y, ids_slice * hps.data.hop_length, hps.train.segment_size)
                    y_d_hat_r, y_d_hat_g, _, _ = net_d(y_slice, y_hat.detach())
                    with torch.amp.autocast(device.type, enabled=False):
                        loss_disc, _, _ = discriminator_loss(y_d_hat_r, y_d_hat_g)
                        loss_disc_all = loss_disc

                need_grad_norm = main_rank and writer is not None and ((global_step + 1) % log_interval == 0)
                grad_norm_d = 0.0
                optim_d.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss_disc_all).backward()
                    if need_grad_norm:
                        scaler.unscale_(optim_d)
                        grad_norm_d = float(torch.nn.utils.clip_grad_norm_(net_d.parameters(), float("inf")))
                    scaler.step(optim_d)
                else:
                    loss_disc_all.backward()
                    if need_grad_norm:
                        grad_norm_d = float(torch.nn.utils.clip_grad_norm_(net_d.parameters(), float("inf")))
                    optim_d.step()

                # Freeze discriminator weights during the generator step so
                # loss_g.backward() skips unused discriminator weight gradients
                # (wgrad) and real-audio activation storage.
                for p in d_params:
                    p.requires_grad_(False)
                try:
                    with torch.amp.autocast(
                        device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None
                    ):
                        y_d_hat_r, y_d_hat_g, fmap_r, fmap_g = raw_net_d(y_slice, y_hat, detach_real=True)
                        with torch.amp.autocast(device.type, enabled=False):
                            loss_mel = F.l1_loss(y_mel.float(), y_hat_mel.float()) * float(hps.train.c_mel)
                            loss_kl = kl_loss(z_p.float(), logs_q.float(), m_p.float(), logs_p.float(), z_mask.float()) * float(hps.train.c_kl)
                            loss_fm = feature_loss(fmap_r, fmap_g)
                            loss_gen, _ = generator_loss(y_d_hat_g)
                            use_auto_f0 = bool(_unwrap(net_g).use_automatic_f0_prediction)
                            loss_lf0 = F.mse_loss(pred_lf0.float(), lf0.float()) if use_auto_f0 else loss_mel.new_zeros(())
                            loss_gen_all = loss_gen + loss_fm + loss_mel + loss_kl + loss_lf0

                    grad_norm_g = 0.0
                    optim_g.zero_grad(set_to_none=True)
                    if scaler is not None:
                        scaler.scale(loss_gen_all).backward()
                    else:
                        loss_gen_all.backward()
                finally:
                    for p in d_params:
                        p.requires_grad_(True)

                if scaler is not None:
                    if need_grad_norm:
                        scaler.unscale_(optim_g)
                        grad_norm_g = float(torch.nn.utils.clip_grad_norm_(net_g.parameters(), float("inf")))
                    scaler.step(optim_g)
                    scaler.update()
                else:
                    if need_grad_norm:
                        grad_norm_g = float(torch.nn.utils.clip_grad_norm_(net_g.parameters(), float("inf")))
                    optim_g.step()

                global_step += 1

                if main_rank:
                    if not metrics or (batch_idx + 1) % METRICS_INTERVAL == 0:
                        metrics = f"g={loss_gen_all.item():.3f} d={loss_disc_all.item():.3f} mel={loss_mel.item():.3f}"
                    progress.update(task_id, advance=1, metrics=metrics)
                    emit_machine_progress(epoch, total_epochs, batch_idx + 1, len(train_loader), global_step, metrics, 0)

                    if global_step % log_interval == 0 and writer is not None:
                        cur_lr = optim_g.param_groups[0]["lr"]
                        scalars = {
                            "loss/g/total": loss_gen_all.item(),
                            "loss/d/total": loss_disc_all.item(),
                            "loss/g/mel": loss_mel.item(),
                            "loss/g/kl": loss_kl.item(),
                            "loss/g/fm": loss_fm.item(),
                            "loss/g/lf0": loss_lf0.item(),
                            "learning_rate": cur_lr,
                            "grad_norm_d": float(grad_norm_d),
                            "grad_norm_g": float(grad_norm_g),
                        }
                        utils.summarize(writer=writer, global_step=global_step, scalars=scalars)

                    if eval_interval > 0 and global_step % eval_interval == 0:
                        if eval_loader is not None:
                            _evaluate(hps, net_g, eval_loader, writer, device, global_step)
                        _save_pair(
                            model_dir, spec["model_name"], net_g, optim_g, net_d, optim_d,
                            lr, epoch, global_step, keep_ckpts, config=raw_cfg, save_weight_models=save_weight_models,
                        )

                if ranks.stop_requested():
                    if main_rank:
                        _save_pair(
                            model_dir, spec["model_name"], net_g, optim_g, net_d, optim_d,
                            lr, epoch, global_step, keep_ckpts, config=raw_cfg, save_weight_models=save_weight_models,
                        )
                        finish_stop(writer)
                    return

        scheduler_g.step()
        scheduler_d.step()

        if main_rank:
            print(f"{spec['model_name']} | epoch={epoch}/{total_epochs} | step={global_step} | {recorder.record()}")
            if (save_every_epochs > 0 and epoch % save_every_epochs == 0) or epoch == total_epochs:
                if eval_loader is not None:
                    _evaluate(hps, net_g, eval_loader, writer, device, global_step)
                _save_pair(
                    model_dir, spec["model_name"], net_g, optim_g, net_d, optim_d,
                    lr, epoch, global_step, keep_ckpts, config=raw_cfg, save_weight_models=save_weight_models,
                )
            if writer is not None:
                writer.flush()

    if main_rank:
        if writer is not None:
            writer.close()
        success("so-vits-svc 4.1 GAN training finished.", tag=TAG)


def main(spec_path: str) -> None:
    with open(spec_path, encoding="utf-8") as fh:
        spec = json.load(fh)
    install_stop_handlers()
    gpus = parse_gpus(spec.get("gpu", "0"))
    launch(train, spec_path, gpus)


if __name__ == "__main__":
    main(sys.argv[1])
