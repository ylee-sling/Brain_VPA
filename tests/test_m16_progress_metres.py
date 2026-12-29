# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 16, D13 (c): the ladder's progress in metres (``FastLoopConfig.progress``).

Seeded tests with controls, in lockstep on a mock vehicle that ignores its commands and follows
a scripted path, under the geometric gate (the pose test as each milestone's precondition, the
latent threshold out of the way): progress events at every 5 cm improvement of the horizontal
distance to the waypoint and at no smaller one; a vehicle holding 0.8 m short of its waypoint is
declared stalled 2 s after its plan installs, backs off at L1, and at L2 the re-selection takes
the hold away (control: with run 5's latent progress and 60 s nothing is declared in 20 s);
Proposition 10's bound with ``D_0`` and ``delta_p`` in metres; distances the tracker cannot
measure (a milestone without a waypoint) are no samples; and the default, latent progress, as
it was."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable

import numpy as np
import pytest
import torch

from brain_vpa.app.assembly import Stack, build_stack
from brain_vpa.basal_ganglia.escalation import LadderConfig, Level
from brain_vpa.basal_ganglia.milestone_fsm import ProgressTracker
from brain_vpa.config import BusConfig, ChunkConfig, StackConfig
from brain_vpa.contracts import AllostaticEnvelope, GoalPacket, InterfaceSpec, SymbolicPrecondition
from brain_vpa.contracts.world import StepFlags
from brain_vpa.embodiments.quadrotor import MockQuadrotor, PassthroughEmbodiment
from brain_vpa.eval.expert import PRIMITIVE_NAMES
from brain_vpa.eval.missions import goal_precondition
from brain_vpa.eval.registry import ARRIVAL_M, POSE_YAW_RAD
from brain_vpa.models import ModelConfig
from brain_vpa.runtime.fast_loop import (
    PROGRESS_SPACES,
    DecisionReport,
    FastLoop,
    FastLoopConfig,
)

HOLD = PRIMITIVE_NAMES.index("hold")
ENVELOPE = AllostaticEnvelope(
    energy_budget_j=2e4, theta_max_c=85.0, v_ref_mps=2.0, time_budget_us=60_000_000
)
#: The waypoint every test flies to: 4 m ahead at flight altitude, facing the vehicle's way.
WAYPOINT = np.array([4.0, 0.0, 1.5, 0.0], dtype=np.float32)
Path = Callable[[int], tuple[float, float]]


class ScriptedQuadrotor(MockQuadrotor):
    """The mock vehicle on ``path(t_us) -> (x, y)``, at rest at every instant, whatever it is
    commanded: what it does is the test's, not the untrained policy's."""

    def __init__(self, spec: InterfaceSpec, path: Path) -> None:
        super().__init__(spec, np.zeros((0, 2)), start_xy=path(0))
        self._path = path

    def step(self, dt_us: int) -> None:
        self.now_us += dt_us
        x, y = self._path(self.now_us)
        self.position = np.array([x, y, self.cfg.altitude_m], dtype=np.float64)
        self.velocity = np.zeros(3, dtype=np.float64)
        self.yaw_rate = 0.0


def _stack(
    tiny_cfg: ModelConfig, path: Path, *, progress: str, ladder: LadderConfig | None = None
) -> Stack:
    cfg = StackConfig(
        model=tiny_cfg,
        ladder=ladder if ladder is not None else LadderConfig(),
        fast=FastLoopConfig(cortex_link_required=False, gate_threshold=1.0e9, progress=progress),
        bus=BusConfig(refractory_us=100_000),
        chunk=ChunkConfig(latency_ticks=2),
    )
    return build_stack(cfg, ScriptedQuadrotor(cfg.spec(), path))


def _plan(
    stack: Stack,
    waypoints: np.ndarray,
    *,
    with_waypoints: bool = True,
    precondition: SymbolicPrecondition | None = None,
) -> None:
    """One packet whose milestones are ``waypoints`` under the pose test (the geometric gate),
    or ``precondition``; without ``with_waypoints`` the packet carries none (the latent gate's
    packets)."""
    spec = stack.spec
    m = waypoints.shape[0]
    pose_test = (
        goal_precondition(spec.d_state, ARRIVAL_M, POSE_YAW_RAD)
        if precondition is None
        else precondition
    )
    packet = GoalPacket(
        k=1,
        ack=0,
        t_snap_us=0,
        z_snap=np.zeros(spec.d_latent, dtype=np.float16),
        c_text=np.zeros(spec.d_text, dtype=np.float16),
        z_goals=np.zeros((m, spec.d_latent), dtype=np.float16),
        preconditions=(pose_test,) * m,
        mask=np.ones(spec.n_primitives, dtype=np.bool_),
        dwell_timeouts_us=np.full(m, 60_000_000, dtype=np.int64),
        shield_param_index=0,
        envelope=ENVELOPE,
        ttl_us=600_000_000,
        goal_features=waypoints.astype(np.float32) if with_waypoints else None,
    )
    stack.buses.d.submit(packet, 0)


def _hold_always(stack: Stack) -> None:
    """The selector's own choice is the hold everywhere (the early holds of J32, made sure)."""
    with torch.no_grad():
        stack.models.selector.head.bias[HOLD] += 50.0


def _fly(stack: Stack, seconds: float) -> list[DecisionReport]:
    ticks = round(seconds * 1e6 / stack.schedule.delta_b_us)
    reports = stack.lockstep().run(ticks, keep_reports=True).reports
    assert reports
    return list(reports)


def _t_us(stack: Stack, report: DecisionReport) -> int:
    return int(report.tick) * int(stack.schedule.delta_b_us)


def _distance(path: Path, t_us: int) -> float:
    """The horizontal distance to the waypoint as the fast loop measures it: from ``S_t``'s
    float32 goal slots (the vehicle faces the waypoint's way, yaw 0)."""
    x, y = path(t_us)
    dx = float(np.float32(float(WAYPOINT[0]) - x))
    dy = float(np.float32(float(WAYPOINT[1]) - y))
    return math.hypot(dx, dy)


# -- the tracker and the settings ---------------------------------------------------------------
def test_the_tracker_takes_no_sample_from_a_distance_it_cannot_measure() -> None:
    """A distance that is not finite is no sample: no progress, and the phase's ``D_0`` is its
    first finite distance. An advance is progress all the same. Control: finite distances as
    before (a new best by ``delta_p`` or more)."""
    tracker = ProgressTracker(0.05)
    assert not tracker.update(math.nan, False) and not tracker.update(math.inf, False)
    assert not tracker.update(2.0, False)  # D_0
    assert not tracker.update(math.nan, False)
    assert not tracker.update(1.96, False) and tracker.update(1.95, False)
    assert tracker.update(math.nan, True)  # an advance
    assert not tracker.update(1.0, False) and tracker.update(0.94, False)
    tracker.reset()
    assert not tracker.update(math.nan, False) and not tracker.update(0.5, False)
    assert tracker.update(0.45, False)


def test_progress_settings_and_their_refusals() -> None:
    cfg = FastLoopConfig()
    assert cfg.progress == "latent" and cfg.progress_m == 0.05 and cfg.progress_fraction == 0.02
    assert PROGRESS_SPACES == ("latent", "metres")
    with pytest.raises(ValueError, match="progress must be one of"):
        FastLoopConfig(progress="meters")
    for bad in (0.0, -0.05, math.nan, math.inf):
        with pytest.raises(ValueError, match="progress_m"):
            FastLoopConfig(progress_m=bad)
    with pytest.raises(ValueError, match="progress_fraction"):
        FastLoopConfig(progress_fraction=0.0)


def test_metres_need_the_embodiments_goal_feature(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    """``delta_p`` is 5 cm under metres and ``progress_fraction`` of the latent unit otherwise
    (as in runs 1-5); an interface without a goal feature cannot measure metres."""
    still: Path = lambda t_us: (0.0, 0.0)  # noqa: E731
    metres = _stack(tiny_cfg, still, progress="metres")
    assert metres.fast.progress_delta == 0.05
    latent = _stack(tiny_cfg, still, progress="latent")
    unit = math.sqrt(2.0 * spec.d_latent) * float(latent.models.latent_scale.item())
    assert latent.fast.progress_delta == pytest.approx(0.02 * unit, rel=1e-12)
    no_goal = dataclasses.replace(spec, d_goal_feature=0, goal_state_idx=())

    def build(progress: str) -> FastLoop:
        return FastLoop(
            spec=no_goal,
            buses=latent.buses,
            models=latent.models,
            embodiment=PassthroughEmbodiment(no_goal),
            ports=latent.ports,
            cfg=FastLoopConfig(progress=progress),
            ladder=LadderConfig(),
            lcne=latent.cfg.lcne,
        )

    with pytest.raises(ValueError, match="goal feature"):
        build("metres")
    assert build("latent").progress_delta == pytest.approx(0.02 * unit, rel=1e-12)  # control


# -- progress events in metres ------------------------------------------------------------------
def test_progress_events_follow_the_horizontal_distance_in_metres(tiny_cfg: ModelConfig) -> None:
    """The vehicle closes on its waypoint by 1 cm per decision, then by 0.4 cm: every progress
    event is a new best horizontal distance at least 5 cm below the last one's, and no 5 cm
    improvement goes uncounted. Control: latent progress counts other events on the same flight
    (its distance is the latent's)."""
    start = 2.0137  # no improvement lands on a multiple of 5 cm

    def path(t_us: int) -> tuple[float, float]:
        t = t_us / 1e6
        closing = 0.5 * min(t, 1.0) + 0.2 * max(t - 1.0, 0.0)  # 1 cm, then 0.4 cm per 20 ms
        return float(WAYPOINT[0]) - start + closing, 0.0

    events: dict[str, list[float]] = {}
    for progress in PROGRESS_SPACES:
        stack = _stack(tiny_cfg, path, progress=progress)
        _plan(stack, WAYPOINT[None])
        reports = _fly(stack, 3.0)
        installed = next(i for i, r in enumerate(reports) if r.installed)
        flown = reports[installed:]
        assert not any(r.advanced for r in flown)  # never within the pose test's 0.5 m
        events[progress] = [_distance(path, _t_us(stack, r)) for r in flown if r.progress]
        if progress == "metres":
            assert all(r.level is Level.L0 for r in flown)  # 5 cm in at most 13 decisions
            best = _distance(path, _t_us(stack, flown[0]))  # D_0, the first sample
            expected = []
            for r in flown[1:]:
                d = _distance(path, _t_us(stack, r))
                if d <= best - 0.05:  # as the tracker compares
                    expected.append(d)
                    best = d
            assert events["metres"] == expected
            gaps = np.diff([_distance(path, _t_us(stack, flown[0])), *events["metres"]])
            assert len(expected) >= 15 and np.all(gaps <= -0.05)
    assert events["latent"] != pytest.approx(events["metres"], abs=1e-6)  # control


# -- the stall (J32's early holds) --------------------------------------------------------------
def test_a_vehicle_holding_short_of_its_waypoint_is_stalled_after_two_seconds(
    tiny_cfg: ModelConfig,
) -> None:
    """0.8 m short of the waypoint, outside the pose test, the selector holds: under metres with
    the stack's 2 s ``T_det`` the stall is declared 2 s after the plan installs, L1 backs off,
    and at L2 the re-selection takes the hold away. Control: run 5's settings (latent progress,
    60 s) declare nothing in a 20 s mission."""
    short: Path = lambda t_us: (float(WAYPOINT[0]) - 0.8, 0.0)  # noqa: E731
    stack = _stack(tiny_cfg, short, progress="metres")
    _hold_always(stack)
    _plan(stack, WAYPOINT[None])
    reports = _fly(stack, 8.0)
    installed = next(i for i, r in enumerate(reports) if r.installed)
    t0, t_d = _t_us(stack, reports[installed]), stack.schedule.t_d_us
    first_l1 = next(r for r in reports if r.level is Level.L1)
    assert 2_000_000 <= _t_us(stack, first_l1) - t0 <= 2_000_000 + t_d
    assert first_l1.flags & StepFlags.RECOVERY  # L1: shield back-off along the breadcrumbs
    assert not any(r.progress for r in reports[installed + 1 :])
    assert all(r.u == HOLD for r in reports[installed:] if r.level <= Level.L1 and not r.hold)
    at_l2 = [r for r in reports if r.level is Level.L2]
    budget = 2_000_000 + 2 * 2_000_000  # T_det + N_1 T_1
    assert budget <= _t_us(stack, at_l2[0]) - t0 <= budget + t_d
    # The decision that enters L2 chose at L1; from the next one the stalled hold is masked.
    assert at_l2[0].u == HOLD and len(at_l2) > 50
    assert all(r.u != HOLD and not r.hold for r in at_l2[1:])  # re-selection: no hold
    # Control: run 5's settings.
    run5 = LadderConfig(t_det_us=60_000_000)
    control = _stack(tiny_cfg, short, progress="latent", ladder=run5)
    _hold_always(control)
    _plan(control, WAYPOINT[None])
    flown = _fly(control, 20.0)
    assert any(r.installed for r in flown) and max(int(r.level) for r in flown) == 0
    assert all(r.u == HOLD for r in flown if not r.hold)  # it holds all along, unnoticed


# -- Proposition 10 in metres -------------------------------------------------------------------
def test_proposition_10_bound_with_d0_and_delta_p_in_metres(tiny_cfg: ModelConfig) -> None:
    """A vehicle that creeps toward its waypoint, sometimes by less than 5 cm in ``T_det``,
    then stops 0.8 m short: the progress events after the plan installs number at most
    ``M_max (1 + ceil(D_0 / delta_p))`` with ``D_0`` and ``delta_p`` in metres, every stretch
    between them is shorter than ``T_esc``, and L4 comes within the ladder's mission bound."""
    ladder = LadderConfig(
        t_det_us=400_000, n1=1, t1_us=200_000, n2=1, t2_us=200_000, n3=1, t3_us=600_000,
        t_settle_us=0,
    )  # fmt: skip
    d0 = 2.0
    rng = np.random.default_rng([20261229, 16, 10])
    times = np.arange(0, 6_000_001, 20_000)
    steps = np.where(
        rng.random(times.shape[0]) < 0.6, 0.004, rng.uniform(0.0, 0.03, times.shape[0])
    )
    closed = np.minimum(np.cumsum(steps), d0 - 0.8)  # stops 0.8 m short

    def path(t_us: int) -> tuple[float, float]:
        i = min(int(t_us // 20_000), closed.shape[0] - 1)
        return float(WAYPOINT[0]) - d0 + float(closed[i]), 0.0

    stack = _stack(tiny_cfg, path, progress="metres", ladder=ladder)
    _plan(stack, WAYPOINT[None])
    reports = _fly(stack, 8.0)
    installed = next(i for i, r in enumerate(reports) if r.installed)
    t0 = _t_us(stack, reports[installed])
    delta_p = stack.fast.progress_delta
    assert delta_p == 0.05
    events = [i for i, r in enumerate(reports) if i > installed and r.progress]
    assert 0 < len(events) <= 1 * (1 + math.ceil(d0 / delta_p))
    moments = [installed, *events]
    first_l4 = next(i for i, r in enumerate(reports) if r.terminal)
    t_d = stack.schedule.t_d_us
    for a, b in zip(moments, [*moments[1:], first_l4], strict=True):
        assert (_t_us(stack, reports[b]) - _t_us(stack, reports[a])) <= ladder.t_esc_us + t_d
    assert _t_us(stack, reports[first_l4]) - t0 <= ladder.mission_bound_us(1, d0, delta_p)
    assert reports[-1].terminal and all(r.hold for r in reports[first_l4 + 1 :])


def test_a_milestone_without_a_waypoint_counts_only_its_advance(tiny_cfg: ModelConfig) -> None:
    """Under metres a packet with no waypoints has no distance to measure: closing on the
    place brings no progress event, and the stall is declared ``T_det`` after the install.
    Control: the same flight with the waypoint counts its improvements. (A precondition that
    never holds keeps the milestone from advancing: the pose test passes on the zero goal slots
    of a milestone without a waypoint.)"""
    approach: Path = lambda t_us: (float(WAYPOINT[0]) - 2.0 + 0.4 * t_us / 1e6, 0.0)  # noqa: E731
    seen = {}
    for with_waypoints in (False, True):
        stack = _stack(tiny_cfg, approach, progress="metres")
        never = SymbolicPrecondition.band(stack.spec.d_state, index=8, low=100.0, high=200.0)
        _plan(stack, WAYPOINT[None], with_waypoints=with_waypoints, precondition=never)
        reports = _fly(stack, 3.0)
        installed = next(i for i, r in enumerate(reports) if r.installed)
        seen[with_waypoints] = (
            sum(r.progress for r in reports[installed + 1 :]),
            max(int(r.level) for r in reports),
        )
    assert seen[False] == (0, int(Level.L1))
    assert seen[True][0] >= 10 and seen[True][1] == 0


# -- the default ----------------------------------------------------------------------------------
def test_latent_progress_stays_the_default_and_flies_as_before(tiny_cfg: ModelConfig) -> None:
    """The default stack measures progress in the latent with run 5's ``delta_p``: its flight
    is the same, report for report, as one that asks for latent progress by name."""
    path: Path = lambda t_us: (float(WAYPOINT[0]) - 2.0 + 0.3 * t_us / 1e6, 0.0)  # noqa: E731
    flights = []
    for fast in (
        FastLoopConfig(cortex_link_required=False, gate_threshold=1.0e9),
        FastLoopConfig(cortex_link_required=False, gate_threshold=1.0e9, progress="latent"),
    ):
        torch.manual_seed(16)
        cfg = StackConfig(
            model=tiny_cfg, fast=fast, bus=BusConfig(refractory_us=100_000),
            chunk=ChunkConfig(latency_ticks=2),
        )  # fmt: skip
        stack = build_stack(cfg, ScriptedQuadrotor(cfg.spec(), path))
        _plan(stack, WAYPOINT[None])
        flights.append(
            [(r.tick, r.u, r.level, r.progress, r.hold, r.goal_distance) for r in _fly(stack, 2.0)]
        )
    assert flights[0] == flights[1]
    assert sum(not hold for (_, _, _, _, hold, _) in flights[0]) > 50  # the plan flew
