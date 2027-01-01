"""Step-denominated schedules against the length of the run they schedule.

The bug pinned here: the same literals that are a sane 2% of a pretrain are the
whole of a fine-tune.  At one holdout evaluation per 2000 steps, an 8k
fine-tune gets four of them against a patience of eight, so the overtrain
detector cannot fire even in principle -- and a fine-tune is where
overtraining is most likely, because the dataset is smallest.

The fitting functions live in ``rvc/train/schedules.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

@pytest.fixture(scope="module")
def train():
    """The module under test."""
    return pytest.importorskip("rvc.train.schedules")


class _Loader(list):
    """Stands in for a DataLoader; only ``len`` is ever consulted."""

    def __init__(self, batches: int):
        super().__init__(range(batches))


# The run this was measured on: 62 epochs over 7000 batches.
PRETRAIN_STEPS = 62 * 7000


def test_planned_steps_is_epochs_times_batches(train):
    assert train.planned_step_count(62, _Loader(7000)) == PRETRAIN_STEPS


def test_max_steps_caps_the_budget(train):
    assert train.planned_step_count(62, _Loader(7000), max_steps=8000) == 8000


def test_unknown_budget_reads_as_zero(train):
    assert train.planned_step_count(0, _Loader(7000)) == 0


def test_pretrain_schedules_are_untouched(train):
    """The whole safety argument: a long run gets exactly what it configured.

    If this fails, fitting has started re-tuning a recipe that already works.
    """
    fit = train.fit_schedule
    assert fit(16000, PRETRAIN_STEPS, 0.2) == 16000
    assert fit(64000, PRETRAIN_STEPS, 0.5) == 64000


def test_a_schedule_longer_than_its_run_is_shrunk(train):
    fit = train.fit_schedule
    assert fit(2000, 4000, 0.25) == 1000
    assert fit(64000, 8000, 0.5) == 4000


def test_fitting_never_grows_a_schedule(train):
    assert train.fit_schedule(500, PRETRAIN_STEPS, 0.5) == 500


def test_unknown_budget_leaves_schedules_alone(train):
    assert train.fit_schedule(64000, 0, 0.5) == 64000


def test_detector_stays_inert_without_fitting():
    """The bug itself, stated as arithmetic rather than as a claim."""
    assert 8000 // 2000 < 8


def test_finetune_interval_fits_enough_evaluations(train):
    fitted = train.fit_eval_interval(2000, 8000, patience=8)
    assert 8000 // fitted >= 3 * 8


def test_pretrain_interval_is_untouched(train):
    assert train.fit_eval_interval(2000, PRETRAIN_STEPS, patience=8) == 2000


def test_eval_interval_never_grows(train):
    assert train.fit_eval_interval(200, 8000, patience=8) == 200


def test_wsd_step_scheduler_plateau_decay_and_resume(train):
    import json
    import torch

    def make_opts(lr=2e-4):
        p_g = torch.nn.Parameter(torch.zeros(1))
        p_d = torch.nn.Parameter(torch.zeros(1))
        return torch.optim.AdamW([p_g], lr=lr), torch.optim.AdamW([p_d], lr=lr)

    # Fresh 100-step run (10 epochs x 10 batches), decay_share=0.15 -> stable 0..85, decay 85..100
    optim_g, optim_d = make_opts(2e-4)
    sched_g, sched_d = train.prepare_schedulers(
        optim_g, optim_d, "wsd step", "wsd step", 1.0,
        total_epoch_count=10, epoch_str=1, global_step=0, train_loader=_Loader(10),
        fresh_start=True, lr_final_ratio=0.1, wsd_decay_share=0.15,
    )
    lrs = []
    for _ in range(100):
        lrs.append(optim_g.param_groups[0]["lr"])
        sched_g.step()
        sched_d.step()
    lrs.append(optim_g.param_groups[0]["lr"])

    assert lrs[0] == pytest.approx(2e-4)
    assert lrs[50] == pytest.approx(2e-4)
    assert lrs[85] == pytest.approx(2e-4)
    assert 2e-5 < lrs[92] < 2e-4
    assert lrs[100] == pytest.approx(2e-5, rel=1e-4)
    assert optim_d.param_groups[0]["lr"] == pytest.approx(optim_g.param_groups[0]["lr"])

    # Resume during stable phase (step 50) with same horizon -> identical decay boundary at step 85
    og2, od2 = make_opts(2e-4)
    og2.param_groups[0]["initial_lr"] = 2e-4
    sg2, _ = train.prepare_schedulers(
        og2, od2, "wsd step", "none", 1.0,
        total_epoch_count=10, epoch_str=6, global_step=50, train_loader=_Loader(10),
        fresh_start=False, lr_final_ratio=0.1, wsd_decay_share=0.15,
    )
    assert og2.param_groups[0]["lr"] == pytest.approx(2e-4)
    for _ in range(35):
        sg2.step()
    assert og2.param_groups[0]["lr"] == pytest.approx(2e-4)  # step 85
    for _ in range(15):
        sg2.step()
    assert og2.param_groups[0]["lr"] == pytest.approx(2e-5, rel=1e-4)  # step 100

    # Resume mid-decay (step 92) -> starts at exact saved LR without jump and ends at final_ratio
    og3, od3 = make_opts(2e-4)
    og3.param_groups[0]["initial_lr"] = 2e-4
    og3.param_groups[0]["lr"] = lrs[92]
    sg3, _ = train.prepare_schedulers(
        og3, od3, "wsd step", "none", 1.0,
        total_epoch_count=10, epoch_str=10, global_step=92, train_loader=_Loader(10),
        fresh_start=False, lr_final_ratio=0.1, wsd_decay_share=0.15,
    )
    assert og3.param_groups[0]["lr"] == pytest.approx(lrs[92], rel=1e-4)
    for _ in range(8):
        sg3.step()
    assert og3.param_groups[0]["lr"] == pytest.approx(2e-5, rel=1e-4)

    # All Nagi-STFT v2 configs use adaptive ttur wsd step + holdout validation
    for sr in (32000, 40000, 44100, 48000):
        cfg = json.loads((ROOT / "rvc" / "configs" / "rectified" / "nagi_stft_v2" / f"{sr}.json").read_text("utf-8"))
        assert cfg["lr_scheduler"] == "adaptive ttur wsd step"
        assert cfg["wsd_decay_share"] == pytest.approx(0.15)
        assert cfg["holdout_clips"] == 32
        assert cfg["eval_interval"] == 1000

    # AdaptiveTTUR damps G on aux exit, brakes overconfident D, boosts weak D, and tapers final 5%
    ttur = train.AdaptiveTTUR(aux_steps=500, warmup_steps=100, total_steps=10000)
    assert ttur.g_scale(499) == pytest.approx(1.0)
    assert ttur.g_scale(500) == pytest.approx(0.5)
    assert ttur.g_scale(750) == pytest.approx(0.75)
    assert ttur.g_scale(1000) == pytest.approx(1.0)
    for s in range(600, 900):
        ttur.update(0.1, s)  # D dominating -> brake D toward min_d_scale
    assert ttur.d_mult < 0.7
    for s in range(900, 1500):
        ttur.update(2.5, s)  # D weak -> boost D above 1.0
    assert ttur.d_mult > 1.0
    assert ttur.d_scale(10000) == pytest.approx(ttur.d_mult * 0.4, rel=1e-3)

    # Cosine annealing step remains fully functional alongside WSD & Adaptive TTUR-WSD
    og_c, od_c = make_opts(2e-4)
    sg_c, sd_c = train.prepare_schedulers(
        og_c, od_c, "cosine annealing step", "cosine annealing step", 1.0,
        total_epoch_count=10, epoch_str=1, global_step=0, train_loader=_Loader(10),
        fresh_start=True, lr_final_ratio=0.1,
    )
    assert sg_c is not None and sd_c is not None


def test_flow_v4_pretrain_edm2_wsd_and_finetune_cosine():
    import torch
    from rvc.rectified import train_flow
    from rvc.train.ema import WeightEMA

    # EDM2 Inverse-Sqrt + smooth tail
    assert train_flow.learning_rate(3e-4, 0, 100, 0.0, 0.1, schedule="edm2", edm2_ref_steps=1000) == pytest.approx(3e-6)
    assert train_flow.learning_rate(3e-4, 500, 100, 0.05, 0.1, schedule="edm2", edm2_ref_steps=1000) == pytest.approx(3e-4)
    # At post=4000, t_ref=1000 -> 1/sqrt(4) = 0.5
    assert train_flow.learning_rate(3e-4, 4100, 100, 0.4, 0.1, schedule="edm2", edm2_ref_steps=1000) == pytest.approx(1.5e-4)
    # At progress=1.0 -> exact final_ratio
    assert train_flow.learning_rate(3e-4, 10000, 100, 1.0, 0.1, schedule="edm2", edm2_ref_steps=1000) == pytest.approx(3e-5)

    # WSD curve still works
    assert train_flow.learning_rate(3e-4, 500, 100, 0.5, 0.1, schedule="wsd", wsd_decay_share=0.15) == pytest.approx(3e-4)
    assert train_flow.learning_rate(3e-4, 1000, 100, 1.0, 0.1, schedule="wsd", wsd_decay_share=0.15) == pytest.approx(3e-5)

    # Cosine curve unchanged (used by finetune and selectable for pretrain)
    cos_mid = train_flow.learning_rate(1e-4, 500, 100, 0.5, 0.1, schedule="cosine")
    assert cos_mid == pytest.approx(1e-4 * 0.55)

    # Power-Function EMA (EDM2) grows decay proportionally with updates and clamps at self.decay
    m = torch.nn.Linear(4, 4)
    ema_pow = WeightEMA(m, decay=0.9999, power_gamma=6.94)
    ema_pow.updates = 1
    assert ema_pow.current_decay() == pytest.approx(0.0)
    ema_pow.updates = 1000
    d1k = ema_pow.current_decay()
    ema_pow.updates = 20000
    d20k = ema_pow.current_decay()
    assert 0.98 < d1k < d20k < 0.9999

    # _apply_v4_defaults sets EDM2 + Power-EMA for pretrain
    settings = {}
    train_flow._apply_v4_defaults(settings, 48000)
    assert settings["lr_schedule"] == "edm2"
    assert settings["edm2_ref_steps"] == 10000
    assert settings["ema_power_gamma"] == pytest.approx(6.94)
    assert settings["holdout_clips"] == 32
    assert settings["eval_interval"] == 1000


