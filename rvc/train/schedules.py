"""Step-denominated schedules, sized against the run that will execute them.

Two separate jobs: fitting literals written for a pretrain into whatever run
is actually starting (:func:`fit_schedule` and friends), and building the LR
schedulers themselves.
"""

import math

import torch

from rvc.lib.terminal import warning

#: Schedulers stepped once per optimizer step; the others step per epoch.
STEP_SCHEDULERS = ("exp decay step", "cosine annealing step", "wsd step", "adaptive ttur wsd step")


def planned_step_count(total_epoch_count: int, train_loader, max_steps: int = 0) -> int:
    """How many optimizer steps this run will take.

    Every schedule below this line is step-denominated but stated as an
    absolute literal, so it means something different on an 8k fine-tune than
    on a hundred-thousand-step pretrain; this is what :func:`fit_schedule` and
    :func:`fit_eval_interval` rescale against.  Returns 0 when the budget is
    unknown, which every caller treats as "leave the configured value alone".
    """
    per_epoch = max(1, len(train_loader))
    planned = max(0, int(total_epoch_count)) * per_epoch
    limit = max(0, int(max_steps))
    if limit:
        planned = min(planned, limit) if planned else limit
    return planned


def fit_schedule(configured: int, planned_steps: int, fraction: float, minimum: int = 1) -> int:
    """Shrink a step-denominated schedule to fit inside the run.

    Only ever shrinks: a run long enough for the configured value gets it back
    untouched.  ``fraction`` is the share of the run the schedule may occupy.
    """
    configured = max(0, int(configured))
    if planned_steps <= 0 or configured <= 0:
        return configured
    return max(minimum, min(configured, int(planned_steps * fraction)))


def fit_eval_interval(configured: int, planned_steps: int, patience: int) -> int:
    """An evaluation interval that lets ``patience`` actually be reached.

    At one evaluation per 2000 steps, an 8k fine-tune only gets 4 evaluations
    against a patience of 8, so the detector can never fire. Sizing for ~3x
    patience keeps it a detector; only ever shrinks, like :func:`fit_schedule`.
    """
    configured = max(1, int(configured))
    if planned_steps <= 0:
        return configured
    wanted = planned_steps // max(1, 3 * max(1, int(patience)))
    return max(1, min(configured, wanted)) if wanted else configured


def decay_progress(scale: float, final_ratio: float) -> float:
    """How far along the exponential decay to ``final_ratio`` a LR at
    ``scale`` of its base is, 0 to 1."""
    if final_ratio >= 1.0 or scale >= 1.0:
        return 0.0
    return min(1.0, math.log(max(scale, 1e-12)) / math.log(final_ratio))


def cosine_progress(scale: float, final_ratio: float) -> float:
    """How far along the cosine anneal to ``final_ratio`` a LR at ``scale``
    of its base is, 0 to 1."""
    if final_ratio >= 1.0:
        return 0.0
    height = (scale - final_ratio) / (1.0 - final_ratio)
    return math.acos(min(1.0, max(-1.0, 2.0 * height - 1.0))) / math.pi


def wsd_progress(scale: float, final_ratio: float, decay_share: float = 0.15) -> float:
    """How far along a WSD (Warmup-Stable-Decay) curve a LR at ``scale`` of
    its base is, 0 to 1. Scales at or above 1.0 are still on the stable
    plateau (0.0); scales inside the ``1 - sqrt(u)`` cooldown map back into
    ``[1 - decay_share, 1]``."""
    if final_ratio >= 1.0 or scale >= 1.0 - 1e-9:
        return 0.0
    share = min(1.0, max(1e-6, float(decay_share)))
    height = min(1.0, max(0.0, (scale - final_ratio) / (1.0 - final_ratio)))
    u = (1.0 - height) ** 2
    return (1.0 - share) + share * u


def prepare_schedulers(
    optim_g, optim_d,
    lr_scheduler_g, lr_scheduler_d, exp_decay_gamma,
    total_epoch_count, epoch_str, global_step, train_loader,
    fresh_start=False,
    optimizer_choice_g="AdamW",
    optimizer_choice_d="AdamW",
    lr_final_ratio=None,
    exp_decay_step_raw=False,
    horizon_start_epoch=0,
    horizon_start_step=0,
    wsd_decay_share=0.15,
):
    """Build the G and D schedulers; ``"none"`` gives ``None`` for that side.

    ``horizon_start_*`` move the start of the ``lr_final_ratio`` horizon
    from the beginning of training to the beginning of a stage, in the same
    units as ``epoch_str - 1`` and ``global_step``.

    A resumed run continues the horizon from the LR its optimizer carries: a
    changed ``total_epoch_count`` stretches or compresses what is left of the
    curve instead of moving the LR.
    """
    def _progress(unit, total_units, anchor_unit, anchor_progress):
        """Progress along the curve, the remainder of it spread over the units
        left after the anchor. Clamped at 1.0 so a run extended past its
        horizon holds the final LR."""
        left = max(1, int(total_units) - anchor_unit)
        done = min(1.0, max(0, unit - anchor_unit) / left)
        return anchor_progress + (1.0 - anchor_progress) * done

    def _horizon_decay(final_ratio, total_units, anchor_unit=0, anchor_scale=1.0):
        """Exponential decay reaching ``final_ratio`` at the end of the run,
        so the same config gives the same endpoint at any run length.
        """
        # A LR already under the endpoint is held, not raised to it.
        ratio = min(1.0, max(1e-6, float(final_ratio)), anchor_scale)
        anchor_progress = decay_progress(anchor_scale, ratio)

        def scale(unit):
            return ratio ** _progress(unit, total_units, anchor_unit, anchor_progress)

        return scale

    def _horizon_cosine(final_ratio, total_units, anchor_unit=0, anchor_scale=1.0):
        """Cosine anneal from the starting LR to ``final_ratio`` of it.

        Unlike stock ``CosineAnnealingLR``'s shared absolute ``eta_min``,
        the endpoint here is a fraction of each group's own base LR -- G and D
        start at different rates, and a shared floor would drive their ratio
        to 1.0 by the end of the run, which is what keeps the discriminator
        alive.
        """
        ratio = min(1.0, max(1e-6, float(final_ratio)), anchor_scale)
        anchor_progress = cosine_progress(anchor_scale, ratio)

        def scale(unit):
            progress = _progress(unit, total_units, anchor_unit, anchor_progress)
            return ratio + (1.0 - ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

        return scale

    def _horizon_wsd(final_ratio, total_units, anchor_unit=0, anchor_scale=1.0):
        """Warmup-Stable-Decay: holds ``1.0`` across the stable plateau, then
        cools down smoothly via ``1 - sqrt(u)`` over the final
        ``wsd_decay_share`` fraction to ``final_ratio``.

        Resuming during the stable plateau preserves the exact decay boundary
        (or triggers immediate cooldown when the new horizon is shortened),
        while resuming mid-decay continues smoothly from ``anchor_scale``.
        """
        ratio = min(1.0, max(1e-6, float(final_ratio)), anchor_scale)
        share = min(1.0, max(1e-6, float(wsd_decay_share)))
        decay_start = 1.0 - share
        if anchor_scale >= 1.0 - 1e-9:
            anchor_progress = min(decay_start, anchor_unit / max(1, int(total_units)))
        else:
            anchor_progress = wsd_progress(anchor_scale, ratio, share)

        def scale(unit):
            progress = _progress(unit, total_units, anchor_unit, anchor_progress)
            if progress <= decay_start:
                return 1.0
            u = min(1.0, max(0.0, (progress - decay_start) / share))
            return ratio + (1.0 - ratio) * (1.0 - math.sqrt(u))

        return scale

    num_batches_per_epoch = len(train_loader)

    scheduler_resume_epoch = -1 if fresh_start else epoch_str - 1
    scheduler_resume_step = -1 if fresh_start else global_step - 1

    for param_group in optim_g.param_groups:
        if 'initial_lr' not in param_group:
            param_group['initial_lr'] = param_group['lr']
    for param_group in optim_d.param_groups:
        if 'initial_lr' not in param_group:
            param_group['initial_lr'] = param_group['lr']

    horizon_shapes = {
        "exp decay epoch": _horizon_decay,
        "exp decay step": _horizon_decay,
        "cosine annealing epoch": _horizon_cosine,
        "cosine annealing step": _horizon_cosine,
        "wsd step": _horizon_wsd,
        "adaptive ttur wsd step": _horizon_wsd,
    }

    def build(optim, lr_scheduler):
        if lr_scheduler == "none":
            return None
        scheduler_name = (
            "cosine annealing epoch"
            if lr_scheduler == "cosine annealing"
            else lr_scheduler
        )

        effective_final_ratio = (
            lr_final_ratio
            if lr_final_ratio is not None
            else (0.1 if scheduler_name in ("wsd step", "adaptive ttur wsd step") else None)
        )
        if effective_final_ratio is not None and scheduler_name in horizon_shapes:
            # The ratio has to land at the end of the run in whichever unit
            # this scheduler counts.
            per_epoch = scheduler_name not in STEP_SCHEDULERS
            span_epochs = max(1, total_epoch_count - horizon_start_epoch)
            total_units = span_epochs * (1 if per_epoch else num_batches_per_epoch)
            resume_at = scheduler_resume_epoch if per_epoch else scheduler_resume_step
            if resume_at >= 0:
                start = horizon_start_epoch if per_epoch else horizon_start_step
                resume_at = max(-1, resume_at - start)
            # The scheduler's first unit is resume_at + 1; anchoring there
            # makes a resumed run start at exactly the LR it stopped with.
            shapes = [
                horizon_shapes[scheduler_name](
                    effective_final_ratio, total_units, resume_at + 1,
                    min(1.0, group["lr"] / group["initial_lr"]),
                )
                if resume_at >= 0 and group["initial_lr"] > 0
                else horizon_shapes[scheduler_name](effective_final_ratio, total_units)
                for group in optim.param_groups
            ]
            return torch.optim.lr_scheduler.LambdaLR(
                optim, shapes, last_epoch=resume_at
            )
        if scheduler_name == "exp decay epoch":
            return torch.optim.lr_scheduler.ExponentialLR(
                optim, gamma=exp_decay_gamma, last_epoch=scheduler_resume_epoch
            )
        if scheduler_name == "exp decay step":
            scheduler_gamma = (
                exp_decay_gamma
                if exp_decay_step_raw
                else exp_decay_gamma ** (1.0 / num_batches_per_epoch)
            )
            return torch.optim.lr_scheduler.ExponentialLR(
                optim, gamma=scheduler_gamma, last_epoch=scheduler_resume_step
            )
        if scheduler_name == "cosine annealing epoch":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optim, T_max=total_epoch_count, eta_min=3e-5, last_epoch=scheduler_resume_epoch
            )
        if scheduler_name == "cosine annealing step":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optim, T_max=total_epoch_count * num_batches_per_epoch, eta_min=3e-5,
                last_epoch=scheduler_resume_step,
            )
        warning(f"Unknown LR scheduler {lr_scheduler!r}; running without one.", tag="[INIT]")
        return None

    return build(optim_g, lr_scheduler_g), build(optim_d, lr_scheduler_d)


class AdaptiveTTUR:
    """Asymmetric Two-Time-Scale Update Rule controller for GAN vocoders.

    Pairs with WSD (``"adaptive ttur wsd step"``):
      - Briefly damps G's LR when D enters after ``aux_steps`` (``0.5x -> 1.0x``).
      - Smoothly modulates D's LR multiplier within ``[min_d_scale, max_d_scale]``
        from an EMA of ``loss_d`` (braking D when overconfident, nudging D up if weak).
      - Tapers D slightly deeper over the final 5% of training for clean HF phase.
    """

    def __init__(
        self,
        aux_steps: int = 0,
        warmup_steps: int = 1000,
        total_steps: int = 0,
        min_d_scale: float = 0.5,
        max_d_scale: float = 1.3,
        low_loss_d: float = 0.35,
        high_loss_d: float = 1.35,
        ema_beta: float = 0.99,
        adjust_rate: float = 0.005,
        aux_dip_steps: int = 500,
    ):
        self.aux_steps = max(0, int(aux_steps))
        self.warmup_steps = max(0, int(warmup_steps))
        self.total_steps = max(0, int(total_steps))
        self.min_d_scale = float(min_d_scale)
        self.max_d_scale = float(max_d_scale)
        self.low_loss_d = float(low_loss_d)
        self.high_loss_d = float(high_loss_d)
        self.ema_beta = float(ema_beta)
        self.adjust_rate = float(adjust_rate)
        self.aux_dip_steps = max(0, int(aux_dip_steps))
        self.d_mult = 1.0
        self.loss_d_ema: float | None = None

    def g_scale(self, step: int) -> float:
        if self.aux_steps > 0 and self.aux_dip_steps > 0:
            since_aux = step - self.aux_steps
            if 0 <= since_aux < self.aux_dip_steps:
                return 0.5 + 0.5 * (since_aux / float(self.aux_dip_steps))
        return 1.0

    def d_scale(self, step: int) -> float:
        tail = 1.0
        if self.total_steps > 0:
            prog = min(1.0, max(0.0, step / float(self.total_steps)))
            if prog > 0.95:
                u = (prog - 0.95) / 0.05
                tail = 1.0 - 0.6 * u  # 1.0 -> 0.4 over final 5%
        return self.d_mult * tail

    def update(self, loss_d: float, step: int, dt: int = 1) -> float:
        if not math.isfinite(loss_d) or step < self.aux_steps + self.warmup_steps:
            return self.d_mult
        dt = max(1, int(dt))
        beta = self.ema_beta ** dt
        if self.loss_d_ema is None:
            self.loss_d_ema = float(loss_d)
        else:
            self.loss_d_ema = beta * self.loss_d_ema + (1.0 - beta) * float(loss_d)
        if self.loss_d_ema < self.low_loss_d:
            self.d_mult = max(self.min_d_scale, self.d_mult * ((1.0 - self.adjust_rate) ** dt))
        elif self.loss_d_ema > self.high_loss_d:
            self.d_mult = min(self.max_d_scale, self.d_mult * ((1.0 + self.adjust_rate) ** dt))
        else:
            relax = 0.999 ** dt
            self.d_mult = relax * self.d_mult + (1.0 - relax) * 1.0
        return self.d_mult

    def state_dict(self) -> dict:
        return {"d_mult": self.d_mult, "loss_d_ema": self.loss_d_ema}

    def load_state_dict(self, state: dict | None) -> None:
        if not state:
            return
        if "d_mult" in state:
            self.d_mult = min(self.max_d_scale, max(self.min_d_scale, float(state["d_mult"])))
        if "loss_d_ema" in state and state["loss_d_ema"] is not None:
            self.loss_d_ema = float(state["loss_d_ema"])
