# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Fixes from the second NCP pilot run (Milestone 11).

* NOVEL: the OOD scale is a split-conformal quantile, over whole held-out episodes, of the
  statistic the runtime trigger acts on. New in-distribution episodes rarely raise NOVEL and
  out-of-distribution ones do; the leave-one-out scale (negative control) fires on nearly all.
* A plan refused because its first milestone lies in a blocked sector (A3) raises BLOCKED and
  is replaced by one around the obstacle; with the replan suppressed (negative control) the
  mission never starts. The mock cortex sidesteps only where ``b_t`` shows the way blocked.
* K5 (``L_FEL``, Eq. 34) is an A7 ablation arm, off by default: on aggregated DAgger data the
  executed command it regresses is an earlier policy's.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import rng_for

from brain_vpa.app.calibration import load_calibration
from brain_vpa.config import StackConfig, from_mapping, load_yaml
from brain_vpa.contracts import (
    EnergyThermalState,
    InterfaceSpec,
    InterruptCause,
    InterruptPacket,
    ShieldConstraintSummary,
)
from brain_vpa.contracts import buses as bus_module
from brain_vpa.contracts.rules import PlanRequest
from brain_vpa.contracts.world import Pose
from brain_vpa.cortex.planner import SIDESTEP, MockCortex
from brain_vpa.diencephalon.thalamus.ood import NOVEL_SUSTAIN, OodMonitor
from brain_vpa.eval.dagger import BOOTSTRAP_RUNTIME, BOOTSTRAP_STACK
from brain_vpa.eval.missions import MissionConfig
from brain_vpa.eval.registry import ARMS
from brain_vpa.eval.runner import EvalConfig, run_paired
from brain_vpa.models import ModelConfig
from brain_vpa.numerics import KnnScore
from brain_vpa.training import calibrate
from brain_vpa.training.calibrate import calibrate_novelty
from brain_vpa.training.common import Stage2Config
from brain_vpa.training.data import EpisodeSet, synthetic_episodes
from brain_vpa.training.train_stage2_flow import Stage2Trainer

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
#: Everything but the policy out of the way: no dispersion brake or UNCERTAINTY, no LC-NE wake
#: (and, without a calibration, no OOD bank, so no NOVEL unless a test injects it).
QUIET = {"attenuation.sigma_lo": 1.0e8, "attenuation.sigma_crit": 1.0e9, "lcne.theta0": 1.0e9}


# ===========================================================================
# NOVEL: split-conformal on the sustained trigger
# ===========================================================================
def _worlds(
    rng: np.random.Generator, n: int, *, dim: int = 16, length: int = 60, offset: float = 0.0
) -> list[np.ndarray]:
    """Class-token episodes: a world of its own (a random point) plus a slow walk through it.
    Frames of one episode lie close together; another world is a new draw of the same law,
    unless ``offset`` moves it out of distribution."""
    out = []
    for _ in range(n):
        world = rng.standard_normal(dim) + offset
        walk = np.cumsum(rng.standard_normal((length, dim)) * 0.05, axis=0)
        out.append((world + walk + 0.02 * rng.standard_normal((length, dim))).astype(np.float32))
    return out


def _alarms(knn: KnnScore, episodes: list[np.ndarray], sustain: int) -> list[bool]:
    """Whether each episode raises NOVEL, through the runtime monitor itself."""
    out = []
    for tokens in episodes:
        monitor = OodMonitor(knn, sustain=sustain)
        raised = False
        for token in tokens:
            monitor.update(token)
            raised = raised or monitor.novel
        out.append(raised)
    return out


def test_novel_scale_bounds_false_alarms_on_new_in_distribution_worlds() -> None:
    rng = rng_for(111)
    held_out = _worlds(rng, 120)
    eps = 0.1
    novelty, warnings = calibrate_novelty(held_out, eps=eps, bank_frames=2048, seed=0)
    assert warnings == [] and novelty.sustain == NOVEL_SUSTAIN and novelty.k == 5
    assert (novelty.bank_episodes, novelty.calibration_episodes) == (60, 60)
    assert novelty.bank.shape == (2048, 16) and novelty.rank == math.ceil(61 * (1 - eps))
    assert novelty.level == pytest.approx(1 - novelty.rank / 61) and novelty.level <= eps
    knn = KnnScore(novelty.bank, k=novelty.k, scale=novelty.scale)
    # The statistic is the trigger: an episode alarms exactly when it exceeds the scale.
    some = held_out[:20]
    distance = KnnScore(novelty.bank, k=novelty.k, scale=1.0)
    statistic = [
        np.lib.stride_tricks.sliding_window_view(distance.distances(e), NOVEL_SUSTAIN)
        .min(axis=1)
        .max()
        for e in some
    ]
    assert _alarms(knn, some, NOVEL_SUSTAIN) == [s > novelty.scale for s in statistic]
    fresh = _worlds(rng_for(112), 300)
    rate = float(np.mean(_alarms(knn, fresh, NOVEL_SUSTAIN)))
    assert rate <= 2 * eps, rate  # new worlds of the same law: about eps, by exchangeability
    shifted = _worlds(rng_for(113), 100, offset=3.0)
    assert float(np.mean(_alarms(knn, shifted, NOVEL_SUSTAIN))) >= 0.98  # still detected
    # Negative control: the leave-one-out quantile inside the bank (the scale before M11) is
    # set by neighbours from the same episode, so nearly every new world raises NOVEL.
    old = KnnScore(novelty.bank, k=novelty.k, scale=novelty.loo_scale)
    assert novelty.loo_scale < novelty.scale
    assert float(np.mean(_alarms(old, fresh, NOVEL_SUSTAIN))) >= 0.8


def test_novel_calibration_reports_what_few_episodes_can_certify() -> None:
    six = _worlds(rng_for(114), 6)
    novelty, warnings = calibrate_novelty(six, eps=0.05)
    assert novelty.calibration_episodes == 3 and novelty.rank == 3
    assert novelty.level == pytest.approx(0.25) and len(warnings) == 1
    assert "1/(n+1) = 0.250" in warnings[0] and "at least 38 held-out episodes" in warnings[0]
    assert novelty.statistics.shape == (3,) and np.isfinite(novelty.statistics).all()
    assert novelty.scale == pytest.approx(float(novelty.statistics.max()))
    with pytest.raises(ValueError, match="at least two held-out episodes"):
        calibrate_novelty(six[:1])
    with pytest.raises(ValueError, match="0 < eps < 1"):
        calibrate_novelty(six, eps=1.0)


def test_calibration_file_carries_the_novel_trigger_to_the_runtime(tmp_path: Path) -> None:
    out = tmp_path / "cal"
    assert calibrate.main(["--synthetic", "--tiny", "--out", str(out)]) == 0
    summary = json.loads((out / "summary.json").read_text())
    novelty = summary["novelty"]
    assert novelty["sustain"] == NOVEL_SUSTAIN and novelty["calibration_episodes"] == 2
    assert novelty["bank_episodes"] == 2 and 0.0 <= novelty["level"] < 1.0
    assert any(w.startswith("NOVEL: 2 calibration episodes") for w in summary["warnings"])
    with np.load(out / "calibration.npz") as banks:
        arrays = dict(banks)
    assert int(arrays["ood_sustain"]) == NOVEL_SUSTAIN and int(arrays["ood_k"]) == 5
    assert float(arrays["ood_scale"]) == pytest.approx(novelty["scale"])
    calibration = load_calibration(out)
    monitor = calibration.ood_monitor()
    assert monitor is not None and monitor.sustain == NOVEL_SUSTAIN
    assert calibration.banks is not None and calibration.banks["ood_sustain"] == NOVEL_SUSTAIN
    # A token far from every bank entry raises NOVEL after `sustain` decisions; bank entries
    # themselves never do.
    bank = arrays["ood_bank"]
    far = bank.mean(axis=0) + 100.0 * (float(bank.std()) + 1.0)
    for step in range(NOVEL_SUSTAIN):
        assert monitor.update(far) > 1.0 and monitor.novel == (step == NOVEL_SUSTAIN - 1)
    fresh = calibration.ood_monitor()
    assert fresh is not None
    for row in bank[:50]:
        fresh.update(row)
        assert not fresh.novel
    # A calibration written before M11 (no ood_k, no ood_sustain) still loads with defaults.
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "calibration.yaml").write_text((out / "calibration.yaml").read_text())
    np.savez(
        legacy / "calibration.npz",
        **{k: v for k, v in arrays.items() if k not in ("ood_k", "ood_sustain")},
    )
    old = load_calibration(legacy)
    assert old.ood_sustain == NOVEL_SUSTAIN and old.ood_monitor() is not None


# ===========================================================================
# A3: a refused plan is replaced around the obstacle; the mock cortex sidesteps
# only where b_t shows the way blocked
# ===========================================================================
def test_a_first_plan_refused_for_a_blocked_sector_is_replanned_around_it(
    tiny_cfg: ModelConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Test world 26 of the pilot: the blocker stands so close to the line that the shield's
    # free range toward the goal is below the D-bus minimum, so the first plan is refused.
    cfg = dataclasses.replace(
        EvalConfig(),
        arms=("A1.surprise",),
        episodes=1,
        seed_base=26,
        policy="expert",
        allow_untrained=True,
        stack_overrides={**BOOTSTRAP_STACK, **QUIET},
        runtime=dict(BOOTSTRAP_RUNTIME),
        mission=MissionConfig(duration_s=15.0),
    )
    stack_cfg = StackConfig(model=tiny_cfg)
    (episode,) = run_paired(cfg, stack_cfg, progress=lambda _: None).episodes["A1.surprise"]
    assert episode.blocked and episode.refusals_by_reason == {"SHIELD_INFEASIBLE": 1}
    assert episode.interrupts_by_cause == {"BLOCKED": 1} and episode.plans == 2
    assert episode.success  # the second plan sidesteps the blocker
    # Negative control: without the replan the refused first plan is never replaced; no
    # interrupt is raised and the vehicle stays at the start (the pilot's 4 of 50).
    monkeypatch.setattr(bus_module, "_REPLAN_BLOCKED_REASONS", frozenset())
    (stuck,) = run_paired(cfg, stack_cfg, progress=lambda _: None).episodes["A1.surprise"]
    assert stuck.timeout and stuck.interrupts_by_cause == {} and stuck.plans == 1
    assert stuck.final_distance_m == pytest.approx(4.0, abs=0.05)


def _ask(
    spec: InterfaceSpec,
    free: np.ndarray,
    *,
    cause: InterruptCause = InterruptCause.NOVEL,
    m: int = 1,
    xy: tuple[float, float] = (0.0, 0.0),
    yaw: float = 0.0,
    azimuth: tuple[float, float] = (-math.pi, math.pi),
) -> PlanRequest:
    """A replan request whose interrupt carries the free-range histogram ``free``."""
    interrupt = InterruptPacket(
        j=1, cause=cause, t_us=1_000_000, z=np.zeros(spec.d_latent, dtype=np.float16), m=m,
        sigma_bar_window=np.zeros(spec.sigma_window, dtype=np.float32),
        b=ShieldConstraintSummary(
            np.zeros((0, 3), dtype=np.float32), free.astype(np.float32), *azimuth, True
        ),
        keyframes=(), energy_thermal=EnergyThermalState(energy_j=4.0e4, theta_c=60.0),
    )  # fmt: skip
    pose = Pose(np.array([xy[0], xy[1], 1.5]), yaw)
    return PlanRequest("fly", interrupt.j, interrupt.t_us, interrupt.z, interrupt, pose)


def _first(spec: InterfaceSpec) -> PlanRequest:
    return PlanRequest("fly", 0, 0, np.zeros(spec.d_latent, dtype=np.float16), pose=None)


def test_mock_cortex_sidesteps_only_where_b_t_shows_the_way_blocked(
    spec: InterfaceSpec,
) -> None:
    n = spec.n_sectors
    ahead = int((0.0 + math.pi) / (2 * math.pi / n))  # the sector of bearing 0 (the goal)
    clear = np.full(n, 8.0)
    blocked = clear.copy()
    blocked[ahead] = 0.8
    goal = (4.0, 0.0, 1.5, 0.0)
    cortex = MockCortex([goal])
    cortex.plan(_first(spec))
    novel = cortex.plan(_ask(spec, clear))  # a novel view on a clear path: the plan comes back
    assert [ms.waypoint for ms in novel.milestones] == [goal] and novel.tokens == 16 + 24
    uncertain = cortex.plan(_ask(spec, clear, cause=InterruptCause.UNCERTAINTY))
    assert [ms.waypoint for ms in uncertain.milestones] == [goal]
    around = cortex.plan(_ask(spec, blocked))  # the blocker ahead: sidestep, then the goal
    assert [ms.description for ms in around.milestones] == [SIDESTEP, "fly to waypoint 1"]
    side = around.milestones[0].waypoint
    assert side is not None and abs(math.hypot(side[0], side[1]) - 1.5) < 1e-6
    # The sidestep came from an earlier pose; on the next replan it is dropped, and a clear
    # path gets the goal alone (no stale sidestep, no nesting).
    later = cortex.plan(_ask(spec, clear, xy=(1.0, 1.0)))
    assert [ms.waypoint for ms in later.milestones] == [goal]
    again = cortex.plan(_ask(spec, blocked, xy=(1.0, 0.0)))
    assert [ms.description for ms in again.milestones] == [SIDESTEP, "fly to waypoint 1"]
    # An obstacle beyond the waypoint does not block it; a sector below the D-bus minimum
    # does even when the waypoint is nearer than the obstacle (the D-bus would refuse it).
    near = MockCortex([(2.0, 0.0, 1.5, 0.0)])
    near.plan(_first(spec))
    beyond = clear.copy()
    beyond[ahead] = 3.0
    assert len(near.plan(_ask(spec, beyond)).milestones) == 1
    close = MockCortex([(0.6, 0.0, 1.5, 0.0)], min_free_range_m=1.0)
    close.plan(_first(spec))
    tight = clear.copy()
    tight[ahead] = 0.9
    assert close.plan(_ask(spec, tight)).milestones[0].description == SIDESTEP
    # A bearing outside the histogram is not judged blocked (the D-bus accepts it too, B7).
    behind = MockCortex([(-4.0, 0.0, 1.5, 0.0)])
    behind.plan(_first(spec))
    narrow = behind.plan(_ask(spec, np.full(n, 0.5), azimuth=(-0.5, 0.5)))
    assert len(narrow.milestones) == 1
    # The behaviour before M11, kept as an option: a sidestep on every recoverable interrupt.
    always = MockCortex([goal], sidestep="always")
    always.plan(_first(spec))
    assert always.plan(_ask(spec, clear)).milestones[0].description == SIDESTEP
    with pytest.raises(ValueError, match="sidestep"):
        MockCortex([goal], sidestep="sometimes")
    with pytest.raises(ValueError, match="min_free_range_m"):
        MockCortex([goal], min_free_range_m=-1.0)


# ===========================================================================
# K5: L_FEL is an A7 ablation arm, off by default
# ===========================================================================
def test_k5_feedback_error_learning_is_an_ablation_arm_off_by_default(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    # Eq. (34) regresses the executed command. On aggregated DAgger data that command is the
    # projection of an earlier policy's command, so K5 stays off unless an arm asks for it.
    assert Stage2Config().lambda_fel == 0.0
    shipped = from_mapping(Stage2Config, load_yaml(CONFIGS / "train_stage2.yaml"))
    assert shipped.lambda_fel == 0.0
    # Every remedy arm of A7 states the weight, whatever the default: 0.05 where K5 is kept.
    remedy_arms = ("A7.none", "A7.k1", "A7.k2", "A7.k3", "A7.k4", "A7.k5", "A7.all")
    for arm_id in remedy_arms:
        weight = dict(ARMS[arm_id].training)["stage2.lambda_fel"]
        assert weight == (0.05 if arm_id in ("A7.k5", "A7.all") else 0.0), arm_id
    data = EpisodeSet(synthetic_episodes(spec, n_episodes=2, length=40, seed=3), spec, nu=5)
    batch = data.batch(np.arange(12))
    assert batch.shield is not None and bool(batch.shield.any())  # K5 rows are present
    cpu = torch.device("cpu")
    off = Stage2Trainer(spec, Stage2Config(model=tiny_cfg), cpu).losses(batch).losses
    assert "fel" not in off
    # The K5 arm adds Eq. (34) to the objective (its value is pinned in test_m6).
    arm = Stage2Config(model=tiny_cfg, lambda_fel=0.05)
    on = Stage2Trainer(spec, arm, cpu).losses(batch).losses
    assert float(on["fel"]) > 0.0
    assert float(on["total"]) == pytest.approx(
        float(on["flow"] + on["selector"] + 0.1 * on["swap"] + 0.05 * on["fel"]), rel=1e-6
    )
