# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Fixes from the second NCP pilot run (Milestone 11).

* DAgger labels: a decision on which the fast loop held for a cortical reply keeps the
  expert's command. A round-1 retrain on such data flies to its goals; with the pilot's zero
  labels on held decisions (negative control) it learns to stop in mid-course.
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
import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from conftest import SEED, rng_for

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
from brain_vpa.cortex.text import HashTextEncoder
from brain_vpa.diencephalon.thalamus.ood import NOVEL_SUSTAIN, OodMonitor
from brain_vpa.eval.dagger import BOOTSTRAP_RUNTIME, BOOTSTRAP_STACK, assemble_episode
from brain_vpa.eval.expert import PrivilegedExpert, label_primitive
from brain_vpa.eval.missions import MissionConfig, fly, mission_stack, mock_plant, seeded_models
from brain_vpa.eval.probe import MixingConfig, PerturbationConfig
from brain_vpa.eval.recorder import DecisionLog, ResourceLog, RunLog, RunRecorder, TickLog
from brain_vpa.eval.registry import ARMS, RuntimeOptions, apply_overrides
from brain_vpa.eval.runner import EvalConfig, goal_alignment, run_paired
from brain_vpa.eval.scenarios import ScenarioConfig, episode_seed, make_scenario, scenario_seeds
from brain_vpa.models import ModelConfig
from brain_vpa.numerics import KnnScore
from brain_vpa.training import calibrate
from brain_vpa.training.calibrate import calibrate_novelty
from brain_vpa.training.common import OptimConfig, Stage2Config, save_models
from brain_vpa.training.data import Episode, EpisodeSet, synthetic_episodes
from brain_vpa.training.train_stage2_flow import Stage2Trainer

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
#: Everything but the policy out of the way: no dispersion brake or UNCERTAINTY, no LC-NE wake
#: (and, without a calibration, no OOD bank, so no NOVEL unless a test injects it).
QUIET = {"attenuation.sigma_lo": 1.0e8, "attenuation.sigma_crit": 1.0e9, "lcne.theta0": 1.0e9}
FAR_M = 0.75  # farther than this from the milestone: the vehicle is not there yet


# ===========================================================================
# DAgger labels on held decisions
# ===========================================================================
def _run_log(
    spec: InterfaceSpec,
    *,
    pose: np.ndarray,
    waypoint: np.ndarray,
    hold: np.ndarray,
    level: np.ndarray,
    complete: np.ndarray,
    terminal: np.ndarray,
    a_exe: np.ndarray,
    candidate: np.ndarray,
    backoff: np.ndarray,
) -> RunLog:
    """A recorded run with one brainstem tick at each capture time."""
    n = pose.shape[0]
    t = 1_000_000 + np.arange(n, dtype=np.int64) * 20_000
    flags = np.zeros(n, dtype=np.bool_)
    decisions = DecisionLog(
        t_cap_us=t, t_us=t + 5_000,
        views=np.zeros((n, spec.n_views, *spec.obs_shape), dtype=np.uint8),
        state=np.zeros((n, spec.d_state), dtype=np.float32),
        z=np.zeros((n, spec.d_latent), dtype=np.float16), pose=pose, waypoint=waypoint,
        u=np.zeros(n, dtype=np.int64), m=np.ones(n, dtype=np.int64), level=level, hold=hold,
        complete=complete, terminal=terminal, advanced=flags, installed=flags, cause=(None,) * n,
        sigma_bar=np.zeros(n), ood=np.zeros(n), surprise=np.zeros(n),
        flags=np.zeros(n, dtype=np.int64), compute_ns=np.zeros(n, dtype=np.int64),
    )  # fmt: skip
    ticks = TickLog(
        t_us=t, a_exe=a_exe, candidate=candidate, hold=flags,
        intervened=np.any(a_exe != candidate, axis=1), backoff=backoff, brake_hold=flags,
        alpha=np.ones(n), alpha_allo=np.ones(n), expert=flags, perturbed=flags,
        omega=np.zeros((n, spec.d_action)),
        geometry=np.zeros((n, 3 + spec.n_sectors), dtype=np.float32),
    )  # fmt: skip
    resources = ResourceLog(
        t_us=np.zeros(0, dtype=np.int64), energy_j=np.zeros(0), theta_c=np.zeros(0), power_mode=()
    )
    return RunLog(decisions, ticks, resources, 0, 0)


def test_held_decisions_with_an_active_milestone_keep_the_expert_label(
    spec: InterfaceSpec,
) -> None:
    # 0-3 flying, 4-7 held at L3 for a cortical reply 3 m short of the waypoint, 8-9 held after
    # the plan completed at the waypoint, 10 without a plan, 11 terminal (L4).
    goal = np.array([4.0, 0.0, 1.5, 0.0])
    n = 12
    pose = np.tile([1.0, 0.0, 1.5, 0.0], (n, 1))
    pose[:4, 0] = [0.2, 0.4, 0.6, 0.8]
    pose[8:, :2] = [3.95, 0.05]
    waypoint = np.tile(goal, (n, 1))
    waypoint[10] = np.nan
    hold = np.arange(n) >= 4
    level = np.where((np.arange(n) >= 4) & (np.arange(n) < 8), 3, 0).astype(np.int64)
    complete, terminal = np.zeros(n, dtype=np.bool_), np.zeros(n, dtype=np.bool_)
    complete[8:10], terminal[11] = True, True
    candidate = np.tile([0.8, 0.0, 0.0, 0.0], (n, 1))
    a_exe = candidate.copy()
    a_exe[2] = [0.5, 0.3, 0.0, 0.0]  # the shield deflected the command
    a_exe[3] = [-0.4, 0.0, 0.0, 0.0]  # back-off: not a correction of the command
    backoff = np.zeros(n, dtype=np.bool_)
    backoff[3] = True
    log = _run_log(
        spec, pose=pose, waypoint=waypoint, hold=hold, level=level, complete=complete,
        terminal=terminal, a_exe=a_exe, candidate=candidate, backoff=backoff,
    )  # fmt: skip
    expert = PrivilegedExpert(np.zeros((0, 2)), 0.3)
    record = assemble_episode(log, spec, expert=expert, c_text=np.zeros(spec.d_text))
    assert record is not None
    labels, u = record.episode.expert_action, record.episode.u
    assert labels is not None
    for i in range(8):  # flying and held at L3: the expert's command at the state
        command = expert.command(Pose(pose[i, :3].copy(), float(pose[i, 3])), goal)
        assert np.allclose(labels[i], command, atol=1e-6) and u[i] == label_primitive(command)
    held = labels[4:8]
    assert float(np.hypot(held[:, 0], held[:, 1]).min()) > 0.9 and set(u[4:8].tolist()) == {1}
    # Negative control: these are the decisions the pilot labelled "hold" (zero).
    assert bool(record.extras["x_hold"][4:8].all()) and record.info["held_labelled"] == 4
    # No active milestone: complete, no plan, terminal keep the hold.
    assert not labels[8:].any() and not u[8:].any()
    # K5 tags: the shield's deflection counts, the back-off does not.
    assert record.episode.shield_active is not None
    assert record.episode.shield_active.tolist() == [i == 2 for i in range(n)]


class _Novelty:
    """A k-NN stand-in whose OOD score is 2 on the decisions in ``windows`` and 0 elsewhere."""

    def __init__(self, windows: tuple[tuple[int, int], ...]) -> None:
        self.windows, self.calls = windows, 0

    def score(self, token: Any) -> float:
        del token
        self.calls += 1
        return 2.0 if any(a <= self.calls < b for a, b in self.windows) else 0.0


#: Five NOVEL escalations per episode, a slow cortex (1 s base latency): the fast loop holds
#: in mid-course for about a quarter of the decisions, as in the pilot's round 1.
NOVEL_WINDOWS = ((30, 40), (90, 100), (150, 160), (210, 220), (270, 280))
ROUND1_EPISODES, ROUND1_STEPS = 6, 300


def _round1_shards(spec: InterfaceSpec, tiny_cfg: ModelConfig) -> list[tuple[Episode, Any]]:
    """Collection with mid-course L3 holds: the expert drives (it yields during holds, like the
    learner of round 1), NOVEL interrupts are injected, labels come from the collector."""
    base = apply_overrides(StackConfig(model=tiny_cfg), {**BOOTSTRAP_STACK, **QUIET})
    models = seeded_models(spec, base)
    options = dataclasses.replace(RuntimeOptions(), **BOOTSTRAP_RUNTIME)
    text = HashTextEncoder(spec.d_text)
    world = ScenarioConfig(p_blocker=0.0)
    out = []
    for seed in scenario_seeds(ROUND1_EPISODES, split="dev", base=700):
        scenario = make_scenario(seed, world)
        plant = mock_plant(spec, scenario, world.altitude_m)
        stack = mission_stack(
            base, plant, scenario, models=models, options=options, text=text,
            ood=OodMonitor(_Novelty(NOVEL_WINDOWS)),  # type: ignore[arg-type]
            base_latency_us=1_000_000,
        )  # fmt: skip
        expert = PrivilegedExpert(scenario.obstacles_xy, scenario.obstacle_radius_m)
        recorder = RunRecorder(spec)
        recorder.attach(
            stack,
            expert=expert,
            mixing=MixingConfig(beta=1.0, seed=episode_seed(0, seed)),
            perturbation=PerturbationConfig(
                bound=(0.2, 0.2, 0.05, 0.2), seed=episode_seed(0, seed)
            ),
        )
        fly(stack, plant, scenario, MissionConfig(duration_s=20.0, tail_s=0.4))
        record = assemble_episode(
            recorder.finish(), spec, expert=expert, c_text=text.encode(scenario.instruction)
        )
        assert record is not None
        out.append((record.episode, record.extras["x_hold"]))
    return out


def _pilot_labels(episode: Episode, hold: np.ndarray) -> Episode:
    """The labels the pilot's collector wrote: the hold (zero) on every held decision."""
    assert episode.expert_action is not None
    labels, u = episode.expert_action.copy(), episode.u.copy()
    labels[hold], u[hold] = 0.0, 0
    return dataclasses.replace(episode, expert_action=labels, u=u)


def _train(data: EpisodeSet, spec: InterfaceSpec, model: ModelConfig, path: Path) -> None:
    """Stage 2 on a frozen, untrained first stage (the solver reads the goal offset from
    ``S_t``), saved as the runtime loads it. The selector trains on every sampled decision, as
    Milestone 11 trained it (``selector_decisions: all``): the test is about the labels of held
    decisions, which have an active milestone under either setting (J42)."""
    torch.manual_seed(SEED)
    optim = OptimConfig(batch_size=32, lr=2e-3, warmup_steps=20, max_steps=ROUND1_STEPS, seed=0)
    cfg = Stage2Config(model=model, optim=optim, selector_decisions="all")
    trainer = Stage2Trainer(spec, cfg, torch.device("cpu"))
    trainer.calibrate_innovation_scale(data)
    for batch in itertools.islice(data.batches(32, np.random.default_rng(0)), ROUND1_STEPS):
        trainer.step(batch)
    save_models(trainer.deployable().eval(), path)


def _fly_policy(
    spec: InterfaceSpec, model: ModelConfig, path: Path, missions: int = 3
) -> list[tuple[bool, float, float]]:
    """Success, goal alignment and the share of flying decisions on which the selector chose
    the hold primitive with the milestone more than 0.75 m away, on clear test worlds."""
    cfg = apply_overrides(
        StackConfig(model=model, checkpoint=str(path)), {**BOOTSTRAP_STACK, **QUIET}
    )
    models = seeded_models(spec, cfg)
    options = dataclasses.replace(RuntimeOptions(), **BOOTSTRAP_RUNTIME)
    text = HashTextEncoder(spec.d_text)
    world = ScenarioConfig(p_blocker=0.0)
    out = []
    for seed in scenario_seeds(missions, split="test", base=0):
        scenario = make_scenario(seed, world)
        plant = mock_plant(spec, scenario, world.altitude_m)
        stack = mission_stack(cfg, plant, scenario, models=models, options=options, text=text)
        recorder = RunRecorder(spec, keep_views=False)
        recorder.attach(stack)
        result = fly(stack, plant, scenario, MissionConfig(duration_s=10.0))
        log = recorder.finish()
        d = log.decisions
        flying = ~d.hold.astype(bool) & (np.linalg.norm(d.state[:, 9:11], axis=1) > FAR_M)
        stops = float(np.mean(d.u[flying] == 0)) if flying.any() else 0.0
        out.append((result.outcome.value == "success", goal_alignment(log, spec), stops))
    return out


def test_round_one_retrain_on_held_decisions_does_not_learn_to_stop(
    spec: InterfaceSpec, tiny_cfg: ModelConfig, tmp_path: Path
) -> None:
    shards = _round1_shards(spec, tiny_cfg)
    frames = sum(len(e) for e, _ in shards)
    held_far = 0
    for episode, hold in shards:
        assert episode.expert_action is not None
        far = hold & (np.linalg.norm(episode.state[:, 9:11], axis=1) > FAR_M)
        speed = np.hypot(episode.expert_action[far, 0], episode.expert_action[far, 1])
        assert speed.min() > 0.5 and not bool((episode.u[far] == 0).any())  # the expert's
        held_far += int(far.sum())
    assert held_far > 0.15 * frames  # round-1 conditions: many mid-course holds
    fixed = EpisodeSet([e for e, _ in shards], spec, nu=tiny_cfg.nu)
    pilot = EpisodeSet([_pilot_labels(e, h) for e, h in shards], spec, nu=tiny_cfg.nu)
    _train(fixed, spec, tiny_cfg, tmp_path / "fixed.pt")
    _train(pilot, spec, tiny_cfg, tmp_path / "pilot.pt")
    flown = _fly_policy(spec, tiny_cfg, tmp_path / "fixed.pt")
    control = _fly_policy(spec, tiny_cfg, tmp_path / "pilot.pt")
    assert all(ok for ok, _, _ in flown), flown
    assert min(a for _, a, _ in flown) > 0.9 and max(s for _, _, s in flown) < 0.05, flown
    # Negative control: zero labels on held decisions teach the selector to stop far from the
    # milestone (the pilot's 10 % round 1), on identical states and the same training.
    assert float(np.mean([s for _, _, s in control])) > 0.5, control
    assert sum(ok for ok, _, _ in control) < sum(ok for ok, _, _ in flown), control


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
    assert [ms.waypoint[:3] for ms in later.milestones if ms.waypoint] == [goal[:3]]
    # (Milestone 14: the goal is re-aimed along the new leg from (1, 1).)
    assert later.milestones[0].waypoint[3] == pytest.approx(math.atan2(-1.0, 3.0))  # type: ignore[index]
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
