# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 14, phase 0: housekeeping before the Gazebo pilot.

* Y1 The per-flight UNCERTAINTY sustain is written by default, clamped to [5, 25] decisions
  with a warning when clamped; ``--no-apply-uncertainty-sustain`` reports it only, and
  ``brain-vpa-eval --uncertainty-sustain calibrated`` applies the same clamp.
* Y2 Milestones are poses: a scenario waypoint's yaw is the bearing of its approach leg (the
  default worlds stay those of Milestone 13 bit for bit), and the mock cortex re-aims each
  milestone along its chain from the snapshot pose, with a sidestep facing its own leg.
* Y3 The pose test: the geometric gate's precondition gains the yaw rows (``Gamma`` of
  Eq. 28), and the same test is the arrival set of ``tau``'s flight calibration and the
  arrivals of the reports. The false-pass ball stays a distance.
* Y4 A milestone segment holds the decision at which its gate fired; flights report pose
  arrivals and the firing delay.
* J1 (phase D) The pose test's yaw tolerance is 10 degrees on the Gazebo plant, 13 on the
  mock, and a tolerance set explicitly stands on either.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from brain_vpa.app import run_eval
from brain_vpa.app.calibration import calibrated_uncertainty_sustain
from brain_vpa.config import StackConfig
from brain_vpa.contracts import InterfaceSpec
from brain_vpa.contracts.packets import (
    EnergyThermalState,
    InterruptCause,
    InterruptPacket,
    ShieldConstraintSummary,
)
from brain_vpa.contracts.rules import PlanRequest
from brain_vpa.contracts.world import Pose, leg_bearing
from brain_vpa.cortex.planner import SIDESTEP, MockCortex
from brain_vpa.cortex.text import HashTextEncoder
from brain_vpa.embodiments.quadrotor import QuadrotorEmbodiment
from brain_vpa.embodiments.rendering import GAZEBO_RENDERER
from brain_vpa.eval.dagger import BOOTSTRAP_RUNTIME, BOOTSTRAP_STACK, DaggerConfig
from brain_vpa.eval.expert import ExpertConfig, PrivilegedExpert
from brain_vpa.eval.missions import (
    MissionConfig,
    fly,
    goal_precondition,
    mission_stack,
    mock_plant,
    pose_test,
    seeded_models,
)
from brain_vpa.eval.probe import MixingConfig, PerturbationConfig
from brain_vpa.eval.recorder import RunLog, RunRecorder
from brain_vpa.eval.registry import (
    ARMS,
    ARRIVAL_M,
    GAZEBO_POSE_YAW_RAD,
    POSE_YAW_RAD,
    RuntimeOptions,
    apply_overrides,
)
from brain_vpa.eval.report import build_report, to_markdown
from brain_vpa.eval.runner import EpisodeMetrics, EvalConfig, EvalResult, episode_metrics
from brain_vpa.eval.scenarios import ScenarioConfig, make_scenario
from brain_vpa.eval.wake import gate_threshold
from brain_vpa.models import ModelConfig, SubcorticalModels
from brain_vpa.training import calibrate as calibrate_module
from brain_vpa.training.calibrate import (
    UNCERTAINTY_SUSTAIN_RANGE,
    calibrate_from_episodes,
    calibrate_uncertainty_sustain,
    clamp_uncertainty_sustain,
)
from brain_vpa.training.data import EpisodeSet, synthetic_episodes

ARM = "A1.surprise"
#: Test world 26: a blocker so close to the line that the first plan is refused for a blocked
#: sector; the replan sidesteps it and approaches the goal on a diagonal (as in the M11 tests).
BLOCKED = 1_000_026
#: Test world 3: no blocker.
CLEAR = 1_000_003


def _wrap(angle: np.ndarray) -> np.ndarray:
    return (np.asarray(angle, dtype=np.float64) + np.pi) % (2.0 * np.pi) - np.pi


# ===========================================================================
# Y1. The per-flight UNCERTAINTY sustain by default, clamped to [5, 25]
# ===========================================================================
def _episodes_with_runs(length: int, n: int = 39) -> list[np.ndarray]:
    """Held-out filtered dispersions whose longest run at or above 1.0 is ``length``."""
    traces = []
    for i in range(n):
        trace = np.zeros(200)
        start = 20 + (i % 7)
        trace[start : start + length] = 1.5
        traces.append(trace)
    return traces


def test_sustain_is_clamped_to_its_range_with_a_warning() -> None:
    assert UNCERTAINTY_SUSTAIN_RANGE == (5, 25)
    low = calibrate_uncertainty_sustain(_episodes_with_runs(1), 1.0, sustain=5)
    assert low.conformal_sustain == 2 and low.clamped_sustain == 5
    assert any("floor" in w for w in low.warnings)
    high = calibrate_uncertainty_sustain(_episodes_with_runs(40), 1.0, sustain=5)
    assert high.conformal_sustain == 41 and high.clamped_sustain == 25
    assert any("ceiling" in w for w in high.warnings)
    inside = calibrate_uncertainty_sustain(_episodes_with_runs(11), 1.0, sustain=5)
    assert inside.conformal_sustain == inside.clamped_sustain == 12
    assert not any("clamped" in w for w in inside.warnings)
    block = high.summary(applied=True)
    assert block["sustain_bounds"] == [5, 25] and block["clamped"] is True
    assert block["clamped_sustain"] == 25 and block["episodes_alarmed_at_clamped_sustain"] == 39
    assert inside.summary(applied=True)["clamped"] is False
    assert clamp_uncertainty_sustain(12) == (12, None)
    for bad in ((0, 5), (10, 5)):
        with pytest.raises(ValueError, match="bounds"):
            clamp_uncertainty_sustain(7, bad)


def test_calibration_writes_the_clamped_sustain_unless_told_not_to(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    torch.manual_seed(0)
    models = SubcorticalModels(spec, tiny_cfg).eval()
    data = EpisodeSet(synthetic_episodes(spec, n_episodes=6, length=40, seed=3), spec, nu=5)
    written = calibrate_from_episodes(models, data, ood_bank_frames=64)
    assert written.uncertainty is not None and written.uncertainty_applied
    lo, hi = UNCERTAINTY_SUSTAIN_RANGE
    sustain = written.overrides["fast"]["sustain"]
    assert sustain == written.uncertainty.clamped_sustain and lo <= sustain <= hi
    assert written.uncertainty.summary(applied=True)["applied"] is True
    # Negative control: the opt-out reports the sustain and leaves the stack's in place.
    reported = calibrate_from_episodes(
        models, data, ood_bank_frames=64, apply_uncertainty_sustain=False
    )
    assert not reported.uncertainty_applied
    assert "sustain" not in reported.overrides.get("fast", {})
    # The command line: on by default, --no-apply-uncertainty-sustain turns it off.
    parsed = _calibrate_args()
    assert parsed.apply_uncertainty_sustain is True
    assert _calibrate_args("--no-apply-uncertainty-sustain").apply_uncertainty_sustain is False


def _calibrate_args(*argv: str) -> argparse.Namespace:
    captured: dict[str, argparse.Namespace] = {}

    def capture(models: Any, data: Any, **kwargs: Any) -> Any:
        captured["args"] = argparse.Namespace(**kwargs)
        raise SystemExit(0)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(calibrate_module, "calibrate_from_episodes", capture)
        with pytest.raises(SystemExit):
            calibrate_module.main(["--synthetic", "--tiny", "--out", "unused", *argv])
    return captured["args"]


def test_eval_option_applies_the_same_clamp(tmp_path: Path) -> None:
    folder = tmp_path / "calibration"
    folder.mkdir()
    (folder / "calibration.yaml").write_text("attenuation: {sigma_crit: 0.2}\n")
    summary = folder / "summary.json"
    # A Milestone 13 summary has no clamped value: the option clamps the conformal one.
    summary.write_text(json.dumps({"uncertainty": {"conformal_sustain": 40}}))
    assert calibrated_uncertainty_sustain(folder) == 25
    summary.write_text(json.dumps({"uncertainty": {"conformal_sustain": 3}}))
    assert calibrated_uncertainty_sustain(folder) == 5
    summary.write_text(json.dumps({"uncertainty": {"conformal_sustain": 9}}))
    assert calibrated_uncertainty_sustain(folder) == 9  # inside the range: unchanged
    summary.write_text(
        json.dumps({"uncertainty": {"conformal_sustain": 40, "clamped_sustain": 25}})
    )
    args = run_eval._parser().parse_args(
        ["--uncertainty-sustain", "calibrated", "--calibration", str(folder), "--out", "x"]
    )
    overrides = run_eval.apply_shared_options(EvalConfig(), args).stack_overrides
    assert overrides["fast.sustain"] == 25
    # The control arm of the pilot: the stack's own sustain.
    args = run_eval._parser().parse_args(["--uncertainty-sustain", "5", "--out", "x"])
    assert run_eval.apply_shared_options(EvalConfig(), args).stack_overrides["fast.sustain"] == 5


# ===========================================================================
# Y2. Milestones as poses
# ===========================================================================
def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


SEEDS = [0, 1, 7, 500_000, 600_013, 1_000_000, 1_000_019, 1_000_024]


def test_default_worlds_are_those_of_milestone_13() -> None:
    # Digests of make_scenario at main 7646c3b (Milestone 13).
    assert _digest([make_scenario(s).to_json() for s in SEEDS]) == "0fc400e65a40cf6a"
    multi = ScenarioConfig(n_waypoints=3)
    worlds = [make_scenario(s, multi) for s in SEEDS]
    flat = [w.to_json() for w in worlds]
    for w in flat:
        w["waypoints"] = [p[:3] for p in w["waypoints"]]
    assert _digest(flat) == "d9a30619b1b23377"  # positions and everything else unchanged
    for world in worlds:
        points = [world.start_xy, *[w[:2] for w in world.waypoints]]
        for (x0, y0), (x1, y1), w in zip(points[:-1], points[1:], world.waypoints, strict=True):
            assert w[3] == pytest.approx(math.atan2(y1 - y0, x1 - x0), abs=1e-12)
    # Intermediate waypoints sit beside the line, so their approach legs are diagonal.
    assert any(abs(w.waypoints[0][3]) > math.radians(30) for w in worlds)


def test_leg_bearing() -> None:
    assert leg_bearing((0.0, 0.0), (4.0, 0.0)) == 0.0
    assert leg_bearing((0.0, 0.0), (-1.0, 0.0)) == pytest.approx(-math.pi)  # [-pi, pi)
    assert leg_bearing((1.0, 1.0), (1.0, 3.0, 9.0)) == pytest.approx(math.pi / 2)
    assert leg_bearing((0.0, 0.0), (0.3, 0.4), min_length_m=0.6) is None
    assert leg_bearing((0.0, 0.0), (0.0, 0.0)) is None
    with pytest.raises(ValueError):
        leg_bearing((0.0, math.nan), (1.0, 1.0))


def _ask(
    spec: InterfaceSpec,
    free: np.ndarray,
    *,
    xy: tuple[float, float],
    yaw: float,
    cause: InterruptCause = InterruptCause.BLOCKED,
) -> PlanRequest:
    """A replan request whose interrupt carries the free-range histogram ``free``."""
    interrupt = InterruptPacket(
        j=1, cause=cause, t_us=1_000_000, z=np.zeros(spec.d_latent, dtype=np.float16), m=1,
        sigma_bar_window=np.zeros(spec.sigma_window, dtype=np.float32),
        b=ShieldConstraintSummary(
            np.zeros((0, 3), dtype=np.float32), free.astype(np.float32), -math.pi, math.pi, True
        ),
        keyframes=(), energy_thermal=EnergyThermalState(energy_j=4.0e4, theta_c=60.0),
    )  # fmt: skip
    pose = Pose(np.array([xy[0], xy[1], 1.5]), yaw)
    return PlanRequest("fly", interrupt.j, interrupt.t_us, interrupt.z, interrupt, pose)


def _start(spec: InterfaceSpec, xy: tuple[float, float] = (0.0, 0.0)) -> PlanRequest:
    pose = Pose(np.array([xy[0], xy[1], 1.5]), 0.0)
    return PlanRequest("fly", 0, 0, np.zeros(spec.d_latent, dtype=np.float16), pose=pose)


def test_planner_milestones_are_poses(spec: InterfaceSpec) -> None:
    n = spec.n_sectors
    ahead = int((0.0 + math.pi) / (2 * math.pi / n))  # the sector of bearing 0 (the goal)
    blocked = np.full(n, 8.0)
    blocked[ahead - 2 : ahead + 3] = 0.8  # a wide blocker: the sidestep leaves at about 60 deg
    goal = (4.0, 0.0, 1.5, 0.0)
    cortex = MockCortex([goal])
    first = cortex.plan(_start(spec, xy=(0.0, 0.5)))  # aimed from the snapshot pose
    assert first.milestones[0].waypoint == pytest.approx((4.0, 0.0, 1.5, math.atan2(-0.5, 4.0)))
    around = cortex.plan(_ask(spec, blocked, xy=(1.0, 0.0), yaw=0.0))
    side, final = (ms.waypoint for ms in around.milestones)
    assert around.milestones[0].description == SIDESTEP and side is not None
    assert final is not None
    # The sidestep faces its own leg, and the goal faces the diagonal leg from the sidestep.
    assert side[3] == pytest.approx(math.atan2(side[1] - 0.0, side[0] - 1.0), abs=1e-9)
    assert abs(side[3]) > math.radians(30)  # not the vehicle's yaw (0)
    assert final[3] == pytest.approx(math.atan2(-side[1], 4.0 - side[0]), abs=1e-9)
    assert abs(final[3]) > math.radians(20)  # far from the scenario's 0
    assert final[:3] == goal[:3]
    # Within reaim_min_leg_m of the waypoint the yaw is kept: there the bearing follows the
    # vehicle, which has begun to turn to the waypoint's yaw.
    clear = np.full(n, 8.0)
    near = cortex.plan(_ask(spec, clear, xy=(3.4, -0.6), yaw=0.0, cause=InterruptCause.NOVEL))
    assert near.milestones[0].waypoint == pytest.approx(final)
    far = cortex.plan(_ask(spec, clear, xy=(2.0, 1.0), yaw=0.0, cause=InterruptCause.NOVEL))
    assert far.milestones[0].waypoint[3] == pytest.approx(math.atan2(-1.0, 2.0))  # type: ignore[index]
    # Negative control, the behaviour before Milestone 14: the given yaw, and a sidestep at
    # the vehicle's yaw.
    given = MockCortex([goal], pose_yaw=False)
    assert given.plan(_start(spec, xy=(0.0, 0.5))).milestones[0].waypoint == goal
    old = given.plan(_ask(spec, blocked, xy=(1.0, 0.0), yaw=0.0))
    assert old.milestones[0].description == SIDESTEP
    assert old.milestones[0].waypoint[3] == 0.0  # type: ignore[index]
    assert old.milestones[1].waypoint == goal
    with pytest.raises(ValueError, match="reaim_min_leg_m"):
        MockCortex([goal], reaim_min_leg_m=-1.0)


# ===========================================================================
# Y3. The pose test: the gate's precondition, tau's arrival set, the reports' arrivals
# ===========================================================================
def _state(spec: InterfaceSpec, pose: Pose, waypoint: np.ndarray) -> np.ndarray:
    state = np.zeros(spec.d_state, dtype=np.float32)
    state[QuadrotorEmbodiment.GOAL] = QuadrotorEmbodiment(spec).goal_feature(pose, waypoint)
    return state


def test_pose_gate_refuses_a_waypoint_yaw_90_degrees_off(spec: InterfaceSpec) -> None:
    pose_gate = goal_precondition(spec.d_state, ARRIVAL_M, POSE_YAW_RAD)
    box = goal_precondition(spec.d_state, ARRIVAL_M)
    assert pose_gate.labels[-2:] == ("dyaw<=t", "-dyaw<=t") and box.n_constraints == 4
    waypoint = np.array([2.0, 1.0, 1.5, 0.3])
    rng = np.random.default_rng(14)
    for _ in range(200):  # on the waypoint, every heading 90 degrees off it, either side
        xy = waypoint[:2] + rng.uniform(-0.3, 0.3, size=2)
        for side in (1.0, -1.0):
            pose = Pose(np.array([xy[0], xy[1], 1.5]), float(waypoint[3]) + side * math.pi / 2)
            state = _state(spec, pose, waypoint)
            assert not pose_gate.holds(state)
            assert box.holds(state)  # negative control: the box alone passes
    aligned = Pose(np.array([2.1, 0.9, 1.5]), 0.3 + 0.9 * POSE_YAW_RAD)
    assert pose_gate.holds(_state(spec, aligned, waypoint))
    with pytest.raises(ValueError, match="yaw_rad"):
        goal_precondition(spec.d_state, ARRIVAL_M, 0.0)
    with pytest.raises(ValueError, match="precondition_yaw_rad"):
        RuntimeOptions(precondition_yaw_rad=4.0)
    # The pose test is on by default wherever the precondition is.
    assert RuntimeOptions().precondition_yaw_rad == POSE_YAW_RAD
    assert BOOTSTRAP_RUNTIME == {"preconditions": True, "precondition_radius_m": ARRIVAL_M}


def test_pose_test_on_logged_decisions_is_the_gates_precondition(spec: InterfaceSpec) -> None:
    rng = np.random.default_rng(140)
    poses = np.column_stack(
        [
            rng.uniform(-1, 1, 400),
            rng.uniform(-1, 1, 400),
            np.full(400, 1.5),
            rng.uniform(-4, 4, 400),
        ]
    )
    waypoints = np.column_stack(
        [
            rng.uniform(-1, 1, 400),
            rng.uniform(-1, 1, 400),
            np.full(400, 1.5),
            rng.uniform(-4, 4, 400),
        ]
    )
    waypoints[::50] = np.nan  # rows without a milestone fail the test
    for yaw in (POSE_YAW_RAD, None):
        gate = goal_precondition(spec.d_state, ARRIVAL_M, yaw)
        expected = [
            bool(np.isfinite(w).all())
            and gate.holds(_state(spec, Pose(np.array(p[:3]), float(p[3])), w))
            for p, w in zip(poses, waypoints, strict=True)
        ]
        assert pose_test(poses, waypoints, yaw_rad=yaw).tolist() == expected
    with_yaw = pose_test(poses, waypoints)
    without = pose_test(poses, waypoints, yaw_rad=None)
    assert with_yaw.sum() < without.sum() and not bool(np.any(with_yaw & ~without))


def test_tau_arrival_set_is_the_pose_test() -> None:
    rng = np.random.default_rng(141)
    n = 600
    offsets = np.concatenate([rng.uniform(1.1, 4.0, 400), rng.uniform(0.0, 0.45, 200)])
    scores = np.where(offsets > 1.0, rng.uniform(5.0, 9.0, n), rng.uniform(0.0, 6.0, n))
    turned = np.zeros(n, dtype=np.bool_)
    turned[400:500] = True  # within 0.5 m, but facing beyond the yaw tolerance
    arrived = (offsets <= ARRIVAL_M) & ~turned
    pose = gate_threshold(scores, offsets, arrived=arrived, arrival_yaw_rad=POSE_YAW_RAD)
    distance = gate_threshold(scores, offsets)  # negative control: arrival by distance only
    assert pose.tau == distance.tau  # tau comes from the draws outside the ball alone
    assert pose.arrivals == 100 and distance.arrivals == 200
    assert pose.arrival_power == pytest.approx(float(np.mean(scores[arrived] < pose.tau)))
    assert pose.summary()["arrival_yaw_deg"] == pytest.approx(math.degrees(POSE_YAW_RAD))
    assert distance.summary()["arrival_yaw_deg"] is None
    outside = arrived.copy()
    outside[0] = True  # a decision 1.1 m or more away cannot be at arrival
    with pytest.raises(ValueError, match="outside the tolerance ball"):
        gate_threshold(scores, offsets, arrived=outside)
    with pytest.raises(ValueError, match="one arrival flag"):
        gate_threshold(scores, offsets, arrived=arrived[:-1])


def test_gate_yaw_option() -> None:
    def runtime(*argv: str) -> dict[str, Any]:
        args = run_eval._parser().parse_args([*argv, "--out", "x"])
        return dict(run_eval.apply_shared_options(EvalConfig(), args).runtime)

    geometric = runtime("--gate", "geometric")
    assert geometric == BOOTSTRAP_RUNTIME  # the pose test with the default yaw tolerance
    options = dataclasses.replace(RuntimeOptions(), **geometric)
    assert options.precondition_yaw_rad == POSE_YAW_RAD
    assert runtime("--gate", "geometric", "--gate-yaw-deg", "off")["precondition_yaw_rad"] is None
    assert runtime("--gate", "combined", "--gate-yaw-deg", "20")["precondition_yaw_rad"] == (
        pytest.approx(math.radians(20.0))
    )
    assert runtime("--gate", "combined")["precondition_radius_m"] == 1.0
    for bad in ("0", "181", "wide"):
        with pytest.raises(SystemExit):
            runtime("--gate-yaw-deg", bad)


# ===========================================================================
# Y2-Y4 in closed loop: the expert around a blocker, the geometric gate as the pose test
# ===========================================================================
Flight = tuple[RunLog, EpisodeMetrics, StackConfig]


def _flight(
    tiny_cfg: ModelConfig,
    seed: int,
    runtime: dict[str, Any] | None = None,
    expert: ExpertConfig | None = None,
) -> Flight:
    """One expert-driven test mission on tiny random weights with the geometric gate."""
    cfg = apply_overrides(StackConfig(model=tiny_cfg), dict(BOOTSTRAP_STACK))
    spec = cfg.spec()
    scenario = make_scenario(seed, ScenarioConfig())
    plant = mock_plant(spec, scenario, ScenarioConfig().altitude_m)
    options = {**BOOTSTRAP_RUNTIME, **(runtime or {})}
    stack = mission_stack(
        cfg,
        plant,
        scenario,
        models=seeded_models(spec, cfg),
        options=dataclasses.replace(RuntimeOptions(), **options),
        text=HashTextEncoder(spec.d_text),
    )
    recorder = RunRecorder(spec, keep_views=False)
    recorder.attach(
        stack,
        expert=PrivilegedExpert(
            scenario.obstacles_xy, scenario.obstacle_radius_m, expert or ExpertConfig()
        ),
        mixing=MixingConfig(beta=1.0),
        perturbation=PerturbationConfig(),
    )
    result = fly(stack, plant, scenario, MissionConfig(duration_s=15.0))
    log = recorder.finish()
    metrics = episode_metrics(
        ARM,
        scenario,
        log,
        result,
        stack,
        min_clearance_m=plant.min_clearance_m,
        cfg=dataclasses.replace(EvalConfig(), runtime=options),
    )
    return log, metrics, cfg


@pytest.fixture(scope="module")
def around_blocker(tiny_cfg: ModelConfig) -> Flight:
    return _flight(tiny_cfg, BLOCKED)


@pytest.fixture(scope="module")
def open_world(tiny_cfg: ModelConfig) -> tuple[Flight, Flight]:
    """The open world with the pose test, and with position only (negative control)."""
    return _flight(tiny_cfg, CLEAR), _flight(tiny_cfg, CLEAR, {"precondition_yaw_rad": None})


def _firings(log: RunLog) -> np.ndarray:
    d = log.decisions
    edge = d.complete & ~np.concatenate([[False], d.complete[:-1]])
    return np.flatnonzero(d.advanced | edge)


def test_expert_arrives_around_a_blocker_facing_the_re_aimed_waypoint(
    around_blocker: Flight,
) -> None:
    log, metrics, cfg = around_blocker
    d = log.decisions
    assert metrics.blocked and metrics.success and metrics.plans >= 2
    # The plan that sidesteps: the goal's yaw is the bearing of the diagonal leg from the
    # sidestep, and the sidestep faces its own leg.
    goal = make_scenario(BLOCKED).goal
    rows = np.flatnonzero(~np.isnan(d.waypoint).any(axis=1))
    waypoints = np.unique(d.waypoint[rows], axis=0)
    at_goal = np.all(np.isclose(waypoints[:, :3], goal[:3]), axis=1)
    finals, sides = waypoints[at_goal], waypoints[~at_goal]
    assert sides.shape[0] >= 1 and finals.shape[0] >= 1
    diagonals = [math.atan2(goal[1] - s[1], goal[0] - s[0]) for s in sides]
    assert any(np.isclose(finals[:, 3], b, atol=1e-9).any() for b in diagonals)
    assert max(abs(b) for b in diagonals) > math.radians(10)
    # Every firing of the geometric gate was a pose arrival: within the radius, facing the
    # waypoint's yaw within the tolerance, so the latent goal view and the gate agree.
    firings = _firings(log)
    assert firings.size >= 2  # the sidestep, then the goal
    errors = np.abs(_wrap(d.waypoint[firings, 3] - d.pose[firings, 3]))
    assert float(errors.max()) <= POSE_YAW_RAD
    assert pose_test(d.pose[firings], d.waypoint[firings]).all()
    assert metrics.pose_arrivals >= firings.size
    # The debounce sets the shortest firing delay: n_dw decisions inside the radius.
    period_ms = cfg.schedule.build().t_d_us / 1e3
    assert len(metrics.firing_delays_ms) == firings.size
    assert min(metrics.firing_delays_ms) >= (cfg.fast.n_dw - 1) * period_ms - 1e-9
    assert metrics.goal_yaw_errors.shape == metrics.goal_arrived.shape == metrics.goal_scores.shape


def test_a_segment_holds_the_decision_at_which_its_gate_fired(around_blocker: Flight) -> None:
    log, metrics, _ = around_blocker
    d = log.decisions
    rows = np.flatnonzero(np.isfinite(d.goal_distance) & ~np.isnan(d.waypoint).any(axis=1))
    segment = dict(zip(rows.tolist(), metrics.goal_segments.tolist(), strict=True))
    advances = np.flatnonzero(d.advanced)
    assert advances.size >= 1
    # Negative control: segmented on the reported pointer, as before Milestone 14, the
    # decision at which the sidestep fired opened the goal's segment.
    by_pointer = dict(
        zip(
            rows.tolist(),
            (np.cumsum(np.concatenate([[True], np.diff(d.m[rows]) != 0])) - 1).tolist(),
            strict=True,
        )
    )
    for i in advances.tolist():
        assert segment[i] == segment[i - 1] != segment[i + 1]  # the fired milestone's segment
        assert np.array_equal(d.waypoint[i], d.waypoint[i - 1])
        assert by_pointer[i] != by_pointer[i - 1]


def test_reports_count_pose_arrivals_and_firing_delays(open_world: tuple[Flight, Flight]) -> None:
    (log, clear, _), (_, position_only, _) = open_world
    assert clear.success and position_only.success
    assert clear.pose_arrivals >= 1 and position_only.pose_arrivals >= clear.pose_arrivals
    assert clear.goal_arrived.sum() <= position_only.goal_arrived.sum()
    result = EvalResult(
        config=EvalConfig(arms=(ARM,)),
        arms=(ARMS[ARM],),
        seeds=(CLEAR,),
        episodes={ARM: [clear]},
        stack={},
    )
    report = build_report(result)
    goals = report["arms"][ARM]["goals"]
    assert goals["pose_arrivals"] == clear.pose_arrivals
    assert goals["firing_delay_ms"]["n"] == len(clear.firing_delays_ms) >= 1
    assert goals["firing_delay_ms"]["median"] == pytest.approx(
        float(np.median(clear.firing_delays_ms))
    )
    assert "| pose arrivals | firing delay [ms] | goal entry yaw [deg] |" in to_markdown(report)
    exported = clear.export()
    assert "goal_yaw_errors" not in exported and "goal_arrived" not in exported
    assert exported["pose_arrivals"] == clear.pose_arrivals
    # Y3's statistic (phase C re-measures it on PX4): the yaw error on entering the goal's box.
    entry = math.degrees(_goal_entry_yaw_error(log, CLEAR))
    assert clear.goal_entry_yaw_deg == pytest.approx(entry) and exported["goal_entry_yaw_deg"] >= 0
    assert goals["goal_entry_yaw_deg"]["n"] == 1
    assert goals["goal_entry_yaw_deg"]["p95"] == pytest.approx(entry)
    # Control: a flight that never entered the box adds nothing to the statistic.
    never = dataclasses.replace(clear, seed=CLEAR + 1, goal_entry_yaw_deg=math.nan)
    result = dataclasses.replace(result, seeds=(CLEAR, CLEAR + 1), episodes={ARM: [clear, never]})
    assert build_report(result)["arms"][ARM]["goals"]["goal_entry_yaw_deg"]["n"] == 1
    assert never.export()["goal_entry_yaw_deg"] is None


#: Development world 2: a blocker on the line, which the expert goes around by itself (the
#: cortex plans no sidestep), so it reaches the goal off the leg's bearing (Y3).
AROUND_ALONE = 700_002
#: The expert's heading of Milestone 13: along travel until 1 m from the waypoint, then 1/s.
M13_HEADING = ExpertConfig(k_yaw=1.0, face_travel_m=1.0)


def _goal_entry_yaw_error(log: RunLog, seed: int) -> float:
    """The yaw error [rad] at the first decision inside the final waypoint's arrival box."""
    d = log.decisions
    goal = make_scenario(seed, ScenarioConfig()).goal
    at_goal = ~np.isnan(d.waypoint).any(axis=1)
    at_goal[at_goal] = np.isclose(d.waypoint[at_goal, :3], goal[:3]).all(axis=1)
    inside = np.flatnonzero(at_goal & pose_test(d.pose, d.waypoint, yaw_rad=None))
    assert inside.size, "the vehicle never entered the goal's arrival box"
    return float(np.abs(_wrap(d.waypoint[inside[0], 3] - d.pose[inside[0], 3])))


def test_expert_faces_the_waypoints_yaw_when_it_arrives_around_a_blocker(
    tiny_cfg: ModelConfig,
) -> None:
    """Y6: turning to the waypoint's yaw from 2 m at 2/s, the expert enters the arrival box
    within the pose tolerance even where it came round a blocker on its own; with Milestone
    13's heading it entered far outside it (negative control)."""
    assert make_scenario(AROUND_ALONE, ScenarioConfig()).blocked
    assert ExpertConfig().face_travel_m == 2.0 and ExpertConfig().k_yaw == 2.0
    assert ExpertConfig().yaw_rate_max == 1.0  # below the PX4 adapter's envelope (P10)
    log, metrics, _ = _flight(tiny_cfg, AROUND_ALONE)
    assert metrics.success and not metrics.collision
    assert _goal_entry_yaw_error(log, AROUND_ALONE) < POSE_YAW_RAD
    old_log, old, _ = _flight(tiny_cfg, AROUND_ALONE, expert=M13_HEADING)
    assert old.success and not old.collision
    assert _goal_entry_yaw_error(old_log, AROUND_ALONE) > math.radians(30)


def test_the_yaw_tolerance_is_ten_degrees_on_gazebo_and_thirteen_on_the_mock() -> None:
    gazebo = EvalConfig(plant="px4_gazebo", scenario=ScenarioConfig(renderer=GAZEBO_RENDERER))
    assert math.isclose(GAZEBO_POSE_YAW_RAD, math.radians(10.0))
    assert gazebo.base_runtime().precondition_yaw_rad == GAZEBO_POSE_YAW_RAD
    assert EvalConfig().base_runtime().precondition_yaw_rad == POSE_YAW_RAD  # run 4's
    collect = DaggerConfig(plant="px4_gazebo", scenario=ScenarioConfig(renderer=GAZEBO_RENDERER))
    assert collect.runtime_options().precondition_yaw_rad == GAZEBO_POSE_YAW_RAD
    assert DaggerConfig().runtime_options().precondition_yaw_rad == POSE_YAW_RAD
    # A tolerance set explicitly stands on either plant (control), position only included.
    for runtime in ({"precondition_yaw_rad": 0.5}, {"precondition_yaw_rad": None}):
        options = EvalConfig(
            plant="px4_gazebo", scenario=ScenarioConfig(renderer=GAZEBO_RENDERER), runtime=runtime
        ).base_runtime()
        assert options.precondition_yaw_rad == runtime["precondition_yaw_rad"]
