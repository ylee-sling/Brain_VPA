# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Paired episode runner (Section 4.1): every arm flies the same missions with the same seeds.

For each scenario seed, every selected arm is built with the ordinary assembly code
(:func:`~brain_vpa.eval.missions.mission_stack`) and flown in lockstep until the mission's
H7 outcome (:func:`~brain_vpa.eval.missions.fly`). A
:class:`~brain_vpa.eval.recorder.RunRecorder` taps every run, and
:func:`episode_metrics` reduces the recording to the metrics of Section 4.5. Seeds are
the outer loop, so an interrupted run is still paired up to its last seed.

Missions are independent: each builds its own plant, stack, OOD monitor and solver noise from
its seed, and the models are only read. ``run_paired(workers=n)`` therefore flies the seeds in
``n`` spawned processes (``workers x threads`` never exceeds the CPUs, see
:func:`~brain_vpa.threads.plan_parallelism`) and returns them in seed order, with the episodes
a single process flies at the same torch thread count (Milestone 12).

Models are built once per distinct (model configuration, checkpoint), from the same seed,
so that arms that differ only at run time share identical weights. With
``policy = "expert"`` the privileged expert (plus an optional perturbation) supplies the
cerebellar reference in every arm. That stand-in for a trained cerebellum exercises the
safety, cortical and allostatic arms in Stage S0 before any checkpoint exists. With
``policy = "learner"`` the fast loop's own chunks are flown.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
import multiprocessing
import multiprocessing.util
import time
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from ..app.assembly import Stack
from ..app.calibration import Calibration, load_calibration
from ..association.projectors import LatentSupport
from ..config import StackConfig
from ..contracts.packets import InterfaceSpec
from ..cortex.text import HashTextEncoder
from ..embodiments.quadrotor import MockQuadrotor
from ..embodiments.rendering import GAZEBO_RENDERER
from ..models import SubcorticalModels
from ..runtime.placement import InferencePlacement, place_models
from ..threads import configure_process, execution_info, plan_parallelism, torch_threads
from .diagnosis import flight_diagnosis, milestone_segments
from .expert import ExpertConfig, PrivilegedExpert
from .missions import (
    MissionConfig,
    MissionResult,
    Outcome,
    check_chunk_tails,
    check_renderers,
    corridor_support,
    fly,
    mission_stack,
    mock_plant,
    pose_test,
    seeded_models,
)
from .probe import MixingConfig, PerturbationConfig
from .realtime import (
    GazeboPlantConfig,
    RealtimeSession,
    ScriptSimulator,
    SessionError,
    WorldCache,
    gazebo_goal_oracle,
    make_simulator,
    realtime_mission_stack,
)
from .recorder import RunLog, RunRecorder
from .registry import (
    ARMS,
    ARRIVAL_M,
    FAMILIES,
    Arm,
    RuntimeOptions,
    apply_overrides,
    flatten,
    plant_runtime,
)
from .scenarios import Scenario, ScenarioConfig, episode_seed, make_scenario, scenario_seeds

__all__ = [
    "EpisodeMetrics",
    "EvalConfig",
    "EvalResult",
    "episode_metrics",
    "gate_peak",
    "goal_alignment",
    "resolve_arms",
    "run_paired",
]

LEVELS = 5  # L0 .. L4


@dataclass(frozen=True, slots=True, kw_only=True)
class EvalConfig:
    """A paired evaluation (``configs/eval_ablations.yaml``).

    Attributes:
        arms: arm ids to fly (see :data:`~brain_vpa.eval.registry.ARMS`).
        references: per family, the arm the others are compared with (default: the family's
            reference in Table 6).
        episodes, split, seed_base: scenario seeds (test worlds by default).
        policy: ``"learner"`` or ``"expert"`` (see the module docstring).
        expert, perturbation: the expert and its perturbation, used with ``policy: expert``.
        expert_blind: the stand-in expert ignores the obstacles and flies straight at its
            waypoints, so that only the shield prevents contact (demonstrations of A2).
        mission, scenario: mission budget and world generator.
        stack_overrides: dotted overrides applied to the stack of every arm.
        runtime: overrides of the base :class:`~brain_vpa.eval.registry.RuntimeOptions`.
        checkpoints: per arm, a ``models.pt``; ``"*"`` applies to every arm without one.
        calibration: directory written by ``brain-vpa-calibrate`` (or its
            ``calibration.yaml``), applied as ``brain-vpa-run`` applies it: the thresholds
            override the stack of every arm (A5's tau* arms pin ``fast.gate_threshold`` back
            to ``None``), the OOD bank feeds every mission's thalamic monitor, and the support
            bank replaces the corridor stand-in for arms that use a latent support (A10).
        allow_untrained: fly training and calibration arms without their checkpoint or
            calibration (checks the plumbing only).
        alpha: family-wise error level of the Holm correction.
        auroc_horizon_s: a decision counts as dangerous if the shield acts or a collision
            happens within this time after its capture [s].
        false_pass_radius_m: a gate firing farther than this from the milestone's waypoint is
            a false pass [m].
        theta_max_c: junction limit used to count thermal violations [deg C].
        latent_stride: every n-th latent is kept for the effective rank (0 keeps none).
        plant: ``"mock"`` (lockstep, the mock plant) or ``"px4_gazebo"`` (real time, PX4 SITL
            in Gazebo; one simulator per worker, :mod:`~brain_vpa.eval.realtime`; the worlds
            render as renderer 3).
        gazebo: the ``px4_gazebo`` plant's settings.
        inference: where every worker runs its fast-loop models (Milestone 14, E0; the CPU in
            FP32 by default).
    """

    arms: tuple[str, ...] = (
        "A1.fixed",
        "A1.clocked",
        "A1.surprise",
        "A2.none",
        "A2.shield",
        "A2.attenuation",
        "A2.both",
    )
    references: dict[str, str] = field(default_factory=dict)
    episodes: int = 20
    split: str = "test"
    seed_base: int = 0
    policy: str = "learner"
    expert: ExpertConfig = field(default_factory=ExpertConfig)
    perturbation: PerturbationConfig = field(default_factory=PerturbationConfig)
    expert_blind: bool = False
    mission: MissionConfig = field(default_factory=MissionConfig)
    scenario: ScenarioConfig = field(default_factory=ScenarioConfig)
    stack_overrides: dict[str, Any] = field(default_factory=dict)
    runtime: dict[str, Any] = field(default_factory=dict)
    checkpoints: dict[str, str] = field(default_factory=dict)
    calibration: str | None = None
    allow_untrained: bool = False
    alpha: float = 0.05
    auroc_horizon_s: float = 1.0
    false_pass_radius_m: float = 1.0
    theta_max_c: float = 85.0
    latent_stride: int = 10
    plant: str = "mock"
    gazebo: GazeboPlantConfig = field(default_factory=GazeboPlantConfig)
    inference: InferencePlacement = field(default_factory=InferencePlacement)

    def __post_init__(self) -> None:
        if self.policy not in ("learner", "expert"):
            raise ValueError("policy must be 'learner' or 'expert'")
        if self.plant not in ("mock", "px4_gazebo"):
            raise ValueError("plant must be 'mock' or 'px4_gazebo'")
        if (self.plant == "px4_gazebo") != (self.scenario.renderer == GAZEBO_RENDERER):
            raise ValueError(
                f"renderer {GAZEBO_RENDERER} is Gazebo's camera: the px4_gazebo plant flies "
                f"renderer-{GAZEBO_RENDERER} worlds, and only it (scenario.renderer is "
                f"{self.scenario.renderer}, plant {self.plant!r})"
            )
        if self.episodes < 1:
            raise ValueError("episodes must be >= 1")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must lie in (0, 1)")
        if len(set(self.arms)) != len(self.arms):
            raise ValueError("arms must be distinct")

    def base_runtime(self) -> RuntimeOptions:
        """The base runtime options: ``runtime``, over the plant's defaults (the pose test's
        yaw tolerance, the governor's ``T_age``; :func:`~brain_vpa.eval.registry.plant_runtime`)."""
        runtime = {**plant_runtime(self.plant), **self.runtime}
        return dataclasses.replace(RuntimeOptions(), **runtime)

    def reference(self, family: str) -> str:
        return self.references.get(family, FAMILIES[family].reference)


def _empty() -> npt.NDArray[np.float64]:
    return np.zeros(0, dtype=np.float64)


#: Per-decision arrays of :class:`EpisodeMetrics`: pooled by the report, never exported.
_ARRAY_FIELDS = frozenset(
    {
        "sigma_bar",
        "ood",
        "danger",
        "latents",
        "goal_scores",
        "goal_offsets",
        "goal_segments",
        "goal_yaw_errors",
        "goal_arrived",
        "stale_checks",
    }
)


@dataclass(frozen=True, slots=True, eq=False)
class EpisodeMetrics:
    """Section 4.5 metrics of one episode (``nan`` where a metric does not apply).

    Interrupt accounting (Milestone 12): ``interrupts_by_kind`` and ``interrupts_by_origin``
    count the raised interrupts by :class:`~brain_vpa.runtime.fast_loop.RaiseOrigin` (kind, and
    ``kind:detail``); ``triggers`` counts what escalated the ladder (``hard:UNCERTAINTY``,
    ``gate:NOVEL``, ``timeout:DWELL``, ...), whether or not the cortex was then asked;
    ``gate_peak`` is the largest ``s_LC - kappa_w mu_E E_wake`` over the decisions at which a
    wake would have escalated, so the episode wakes the cortex on Eq. (27) exactly when it
    reaches ``theta_0`` (``nan`` without such a decision).

    Stop-then-snapshot (Milestone 13): ``settle_waits_ms`` holds, per interrupt raised after
    waiting for the vehicle to come to rest, the wait from its request [ms];
    ``settle_capped`` counts the waits that ended at ``ladder.t_settle_us`` instead.

    Goal latents (Milestone 13): ``goals_composed`` counts the milestones the cortex composed
    and ``goals_retrieved`` those whose projected goal fell outside the latent support and was
    replaced by retrieval (G1). The arrays ``goal_scores`` and ``goal_offsets`` hold, for every
    decision with a milestone, the gate's latent distance ``||z_t - z_g^(m)||`` and the
    horizontal distance to that milestone's waypoint [m] (the data of the flight calibration
    of ``tau``), and ``goal_segments`` the milestone segment of each such decision (a run of
    consecutive decisions on one milestone of one packet, over which the gate's debounce
    counts; numbered from 0 within the flight); ``stale_checks`` holds ``D_stale`` (Eq. 37) of
    every goal packet the D-bus judged (that of ``kappa_stale``).

    Real time (Milestone 14, phase C): ``plant`` names the plant; on ``px4_gazebo``,
    ``timing_valid`` and ``timing_reasons`` are the flight's timing validity (D1) and
    ``real_time`` its record (:meth:`~brain_vpa.eval.realtime.RealtimeFlight.record`: the timing,
    the true pose's least clearance, contact and restart). Lockstep flights are always valid.

    Milestones as poses (Milestone 14): ``goal_yaw_errors`` holds, for the same decisions, the
    waypoint's yaw relative to the vehicle's (absolute, wrapped) [rad], and ``goal_arrived``
    whether the pose test held (:func:`~brain_vpa.eval.missions.pose_test` with
    ``ARRIVAL_M`` and the base runtime's ``precondition_yaw_rad``). ``pose_arrivals`` counts
    the milestone segments in which it held for ``n_dw`` consecutive decisions (where the
    geometric gate fires); ``firing_delays_ms`` holds, per gate firing that is not a false
    pass, the time from the first decision of its segment with the waypoint inside the
    arrival radius (position only) to the firing [ms]. A segment's decisions are those on
    which the gate evaluated its milestone, the firing decision included.
    ``goal_entry_yaw_deg`` is the waypoint's yaw relative to the vehicle's at the first
    decision inside the final waypoint's arrival box (the position part of the pose test)
    [deg], NaN if the vehicle never entered it: the statistic of ``POSE_YAW_RAD``'s rule (Y3),
    re-measured on PX4 in Gazebo (phase C).

    What held the flight (Milestone 15): ``diagnosis`` is the post-flight record of
    :func:`~brain_vpa.eval.diagnosis.flight_diagnosis` (where the flight ended, its last
    seconds, its milestone segments, the D-bus's verdicts and the interrupts), computed from
    the recording after the flight.

    The arrays at the end feed pooled metrics (AUROC, effective rank) and are not exported.
    """

    arm: str
    seed: int
    blocked: bool
    outcome: str
    success: bool
    collision: bool
    timeout: bool
    terminal: bool
    duration_s: float
    completion_s: float
    final_distance_m: float
    goal_alignment: float
    min_clearance_m: float
    shield_fraction: float
    would_intervene_fraction: float
    hold_fraction: float
    setpoint_gap_ms: float
    setpoint_step: float
    interrupts: int
    interrupts_by_cause: dict[str, int]
    link_interrupts: int
    link_recoveries: int
    stalls: int
    false_passes: int
    gate_firings: int
    cortical_tokens: int
    plans: int
    refusals: int
    refusal_rate: float
    refusals_by_reason: dict[str, int]
    interrupts_by_kind: dict[str, int]
    interrupts_by_origin: dict[str, int]
    triggers: dict[str, int]
    gate_peak: float
    settle_waits_ms: tuple[float, ...]
    settle_capped: int
    max_level: int
    level_histogram: tuple[int, ...]
    latency_ms_p50: float
    latency_ms_p95: float
    latency_ms_p99: float
    jitter_ms: float
    decision_age_ms: float
    energy_j: float
    peak_theta_c: float
    thermal_violations: int
    mode_time_s: dict[str, float]
    dropped: int
    sigma_bar: npt.NDArray[np.float64] = field(repr=False)
    ood: npt.NDArray[np.float64] = field(repr=False)
    danger: npt.NDArray[np.bool_] = field(repr=False)
    latents: npt.NDArray[np.float32] = field(repr=False)
    goals_composed: int = 0
    goals_retrieved: int = 0
    goal_scores: npt.NDArray[np.float64] = field(default_factory=_empty, repr=False)
    goal_offsets: npt.NDArray[np.float64] = field(default_factory=_empty, repr=False)
    goal_segments: npt.NDArray[np.int64] = field(
        default_factory=lambda: np.zeros(0, dtype=np.int64), repr=False
    )
    stale_checks: npt.NDArray[np.float64] = field(default_factory=_empty, repr=False)
    pose_arrivals: int = 0
    firing_delays_ms: tuple[float, ...] = ()
    goal_entry_yaw_deg: float = math.nan
    goal_yaw_errors: npt.NDArray[np.float64] = field(default_factory=_empty, repr=False)
    goal_arrived: npt.NDArray[np.bool_] = field(
        default_factory=lambda: np.zeros(0, dtype=np.bool_), repr=False
    )
    plant: str = "mock"
    timing_valid: bool = True
    timing_reasons: tuple[str, ...] = ()
    real_time: dict[str, Any] = field(default_factory=dict)
    diagnosis: dict[str, Any] = field(default_factory=dict)

    def export(self) -> dict[str, Any]:
        """JSON-ready scalars and small mappings (the arrays are left out)."""
        out: dict[str, Any] = {}
        for f in dataclasses.fields(self):
            if f.name in _ARRAY_FIELDS:
                continue
            value = getattr(self, f.name)
            if isinstance(value, float) and math.isnan(value):
                value = None
            elif isinstance(value, tuple):
                value = list(value)
            out[f.name] = value
        return out


def goal_alignment(
    log: RunLog,
    spec: InterfaceSpec,
    *,
    min_speed_mps: float = 0.1,
    min_distance_m: float = 0.3,
) -> float:
    """Mean cosine between the executed horizontal velocity and the direction from the
    vehicle to the waypoint of its current milestone: +1 is straight at it, 0 across, -1 away.

    Ticks count when the commanded horizontal speed exceeds ``min_speed_mps`` and the vehicle
    is farther than ``min_distance_m`` from a waypoint; the pose and waypoint are those of the
    latest decision. ``NaN`` without such ticks, or for an interface whose actions are not
    body-frame velocities (``action_frame``, ``speed_channels``).
    """
    d, t = log.decisions, log.ticks
    channels = spec.speed_channels
    if spec.action_frame != "body" or len(channels) < 2 or len(d) == 0 or len(t) == 0:
        return math.nan
    latest = np.clip(np.searchsorted(d.t_us, t.t_us, side="right") - 1, 0, len(d) - 1)
    yaw = d.pose[latest, 3]
    cos, sin = np.cos(yaw), np.sin(yaw)
    body_x, body_y = t.a_exe[:, channels[0]], t.a_exe[:, channels[1]]
    velocity = np.column_stack([cos * body_x - sin * body_y, sin * body_x + cos * body_y])
    to_goal = d.waypoint[latest, :2] - d.pose[latest, :2]
    speed = np.linalg.norm(velocity, axis=1)
    distance = np.linalg.norm(to_goal, axis=1)
    with np.errstate(invalid="ignore"):
        counted = (speed > min_speed_mps) & (distance > min_distance_m)
    if not bool(counted.any()):
        return math.nan
    dot = np.sum(velocity[counted] * to_goal[counted], axis=1)
    return float(np.mean(dot / (speed[counted] * distance[counted])))


def _longest_run(flags: npt.NDArray[np.bool_]) -> int:
    best = run = 0
    for flag in flags:
        run = run + 1 if flag else 0
        best = max(best, run)
    return best


def _percentile(values: npt.NDArray[Any], q: float) -> float:
    return float(np.percentile(values, q)) if values.size else math.nan


def gate_peak(log: RunLog) -> float:
    """Largest ``s_LC - (theta_w - theta_0)`` over the decisions at which an LC-NE wake would
    have escalated (``nan`` if there is none, or the log has no gate record). An episode wakes
    the cortex on Eq. (27) exactly when this reaches ``theta_0``."""
    d = log.decisions
    if d.gate_armed.shape[0] != len(d) or not bool(d.gate_armed.any()):
        return math.nan
    armed = d.gate_armed
    return float(np.max(d.surprise[armed] - d.gate_price[armed]))


def episode_metrics(
    arm_id: str,
    scenario: Scenario,
    log: RunLog,
    result: MissionResult,
    stack: Stack,
    *,
    min_clearance_m: float,
    cfg: EvalConfig,
) -> EpisodeMetrics:
    """Reduce one recorded run to the metrics of Section 4.5."""
    d, t, r = log.decisions, log.ticks, log.resources
    delta_us = stack.schedule.delta_b_us
    n_ticks = max(len(t), 1)
    outcome = result.outcome
    # Timing (host compute of the decision step, not the target's).
    latency = d.compute_ns.astype(np.float64) / 1e6
    p50, p95, p99 = (_percentile(latency, q) for q in (50, 95, 99))
    age = (d.t_us - d.t_cap_us).astype(np.float64) / 1e3
    steps = np.linalg.norm(np.diff(t.a_exe, axis=0), axis=1) if len(t) > 1 else np.zeros(0)
    # Hierarchy.
    causes = Counter(c for c in d.cause if c is not None)
    origins = Counter(o for o in d.origin if o is not None)
    kinds = Counter(label.split(":", 1)[0] for label in origins.elements())
    triggers = Counter(t for t in d.trigger if t is not None)
    link_at = [i for i, c in enumerate(d.cause) if c == "LINK"]
    recoveries = sum(1 for i in link_at if bool(d.installed[i + 1 :].any()))
    service = stack.cortex.service if stack.cortex is not None else None
    stats = service.stats if service is not None else None
    reasons = Counter(
        fb.reason.name
        for fb in (service.feedback if service is not None else ())
        if fb.reason is not None
    )
    plans = stats.submitted if stats is not None else 0
    refusals = stats.nacks if stats is not None else 0
    # Flight calibration data: the gate's latent distance and the distance to the waypoint
    # at every decision with a milestone; D_stale of every packet the D-bus judged.
    with_goal = np.isfinite(d.goal_distance) & ~np.isnan(d.waypoint).any(axis=1)
    offsets = np.hypot(*(d.pose[with_goal, :2] - d.waypoint[with_goal, :2]).T)
    # Milestone segments (the packet's and the gate's milestone; diagnosis.milestone_segments).
    rows, segments = milestone_segments(d)
    # Milestones as poses (Milestone 14): the pose test, and the position part alone.
    yaw_tolerance = cfg.base_runtime().precondition_yaw_rad
    arrived = pose_test(d.pose[rows], d.waypoint[rows], radius_m=ARRIVAL_M, yaw_rad=yaw_tolerance)
    inside = pose_test(d.pose[rows], d.waypoint[rows], radius_m=ARRIVAL_M, yaw_rad=None)
    yaw_errors = np.abs((d.waypoint[rows, 3] - d.pose[rows, 3] + np.pi) % (2.0 * np.pi) - np.pi)
    # The yaw error on entering the final waypoint's arrival box (Y3's statistic): at the first
    # decision with that waypoint whose position passes the box, whether or not the gate ran.
    goal = scenario.goal
    has_waypoint = ~np.isnan(d.waypoint).any(axis=1)
    at_goal = np.flatnonzero(has_waypoint)
    at_goal = at_goal[np.isclose(d.waypoint[at_goal, :3], goal[:3]).all(axis=1)]
    entered = at_goal[
        pose_test(d.pose[at_goal], d.waypoint[at_goal], radius_m=ARRIVAL_M, yaw_rad=None)
    ]
    goal_entry_yaw_deg = math.nan
    if entered.size:
        first = int(entered[0])
        turn = (d.waypoint[first, 3] - d.pose[first, 3] + np.pi) % (2.0 * np.pi) - np.pi
        goal_entry_yaw_deg = math.degrees(abs(float(turn)))
    n_dw = int(stack.cfg.fast.n_dw)
    pose_arrivals = 0
    for segment in np.unique(segments):
        held = arrived[segments == segment]
        pose_arrivals += int(_longest_run(held) >= n_dw)
    # Gate firings: milestone advances and the completion edge.
    complete_edge = np.flatnonzero(d.complete & ~np.concatenate([[False], d.complete[:-1]]))
    firings = np.union1d(np.flatnonzero(d.advanced), complete_edge)
    false_passes = 0
    delays: list[float] = []
    for i in firings:
        waypoint = d.waypoint[i]
        if bool(np.isnan(waypoint).any()):
            continue
        offset = d.pose[i, :2] - waypoint[:2]
        if float(np.hypot(offset[0], offset[1])) > cfg.false_pass_radius_m:
            false_passes += 1
            continue
        row = int(np.searchsorted(rows, i))
        if row >= rows.shape[0] or rows[row] != i:
            continue
        entered = np.flatnonzero((segments[: row + 1] == segments[row]) & inside[: row + 1])
        if entered.size:
            delays.append(float(d.t_us[i] - d.t_us[rows[entered[0]]]) / 1e3)
    levels = np.bincount(np.clip(d.level, 0, LEVELS - 1), minlength=LEVELS)
    # Resources.
    energy = float(r.energy_j[0] - r.energy_j[-1]) if r.energy_j.size >= 2 else math.nan
    peak = float(r.theta_c.max()) if r.theta_c.size else math.nan
    violations = int((r.theta_c > cfg.theta_max_c).sum())
    mode_time: dict[str, float] = {}
    if r.t_us.size:
        ends = np.append(r.t_us[1:], max(int(r.t_us[-1]), int(t.t_us[-1]) if len(t) else 0))
        for mode, start, end in zip(r.power_mode, r.t_us, ends, strict=True):
            mode_time[mode] = mode_time.get(mode, 0.0) + max(int(end) - int(start), 0) / 1e6
    # Danger labels for the AUROC of sigma_bar and o_t.
    horizon = round(cfg.auroc_horizon_s * 1e6)
    events = t.t_us[t.intervened]
    if outcome is Outcome.COLLISION:
        events = np.append(events, int(t.t_us[-1]) if len(t) else 0)
    danger = np.zeros(len(d), dtype=np.bool_)
    if events.size:
        events = np.sort(events)
        first_after = np.searchsorted(events, d.t_cap_us, side="right")
        has = first_after < events.size
        danger[has] = events[first_after[has]] <= d.t_cap_us[has] + horizon
    monitor = stack.shield_monitor
    would = monitor.would_intervene / n_ticks if monitor is not None else float(t.intervened.mean())
    latents = (
        np.asarray(d.z[:: cfg.latent_stride], dtype=np.float32)
        if cfg.latent_stride > 0
        else np.zeros((0, d.z.shape[1] if d.z.ndim == 2 else 0), dtype=np.float32)
    )
    stale = [
        float(fb.d_stale)
        for fb in (service.feedback if service is not None else ())
        if fb.d_stale is not None
    ]
    diagnosis = flight_diagnosis(
        d,
        t,
        goal=scenario.goal,
        feedback=tuple(service.feedback) if service is not None else (),
        yaw_rad=yaw_tolerance,
        n_dw=n_dw,
        min_free_range_m=stack.cfg.bus.min_free_range_m,
        n_sectors=stack.spec.n_sectors,
    )
    return EpisodeMetrics(
        arm=arm_id,
        seed=scenario.seed,
        blocked=scenario.blocked,
        outcome=outcome.value,
        success=outcome is Outcome.SUCCESS,
        collision=outcome is Outcome.COLLISION,
        timeout=outcome is Outcome.TIMEOUT,
        terminal=outcome is Outcome.TERMINAL,
        duration_s=result.duration_s,
        completion_s=result.completion_s,
        final_distance_m=result.final_distance_m,
        goal_alignment=goal_alignment(log, stack.spec),
        min_clearance_m=min_clearance_m,
        shield_fraction=float(t.intervened.sum()) / n_ticks,
        would_intervene_fraction=would,
        hold_fraction=float(t.hold.sum()) / n_ticks,
        setpoint_gap_ms=_longest_run(t.hold) * delta_us / 1e3,
        setpoint_step=float(steps.max()) if steps.size else 0.0,
        interrupts=int(sum(causes.values())),
        interrupts_by_cause=dict(sorted(causes.items())),
        link_interrupts=len(link_at),
        link_recoveries=recoveries,
        stalls=causes.get("DWELL", 0),
        false_passes=false_passes,
        gate_firings=int(firings.size),
        cortical_tokens=stats.tokens if stats is not None else 0,
        plans=plans,
        refusals=refusals,
        refusal_rate=refusals / plans if plans else math.nan,
        refusals_by_reason=dict(sorted(reasons.items())),
        interrupts_by_kind=dict(sorted(kinds.items())),
        interrupts_by_origin=dict(sorted(origins.items())),
        triggers=dict(sorted(triggers.items())),
        gate_peak=gate_peak(log),
        settle_waits_ms=tuple(float(w) / 1e3 for w in d.settle_wait_us[d.settle_wait_us >= 0]),
        settle_capped=int(d.settle_capped.sum()),
        max_level=int(d.level.max()) if len(d) else 0,
        level_histogram=tuple(int(x) for x in levels),
        latency_ms_p50=p50,
        latency_ms_p95=p95,
        latency_ms_p99=p99,
        jitter_ms=p99 - p50 if not math.isnan(p99) else math.nan,
        decision_age_ms=float(np.median(age)) if age.size else math.nan,
        energy_j=energy,
        peak_theta_c=peak,
        thermal_violations=violations,
        mode_time_s=dict(sorted(mode_time.items())),
        dropped=log.dropped_decisions + log.dropped_ticks,
        sigma_bar=d.sigma_bar.copy(),
        ood=d.ood.copy(),
        danger=danger,
        latents=latents,
        goals_composed=stats.composed if stats is not None else 0,
        goals_retrieved=stats.retrieved if stats is not None else 0,
        goal_scores=d.goal_distance[with_goal].astype(np.float64),
        goal_offsets=np.asarray(offsets, dtype=np.float64),
        goal_segments=segments.astype(np.int64),
        stale_checks=np.asarray(stale, dtype=np.float64),
        pose_arrivals=pose_arrivals,
        firing_delays_ms=tuple(delays),
        goal_entry_yaw_deg=goal_entry_yaw_deg,
        goal_yaw_errors=yaw_errors.astype(np.float64),
        goal_arrived=arrived,
        diagnosis=diagnosis,
    )


@dataclass(frozen=True, slots=True, eq=False)
class EvalResult:
    """Episodes of every arm, aligned by seed (``episodes[arm][i]`` flew ``seeds[i]``)."""

    config: EvalConfig
    arms: tuple[Arm, ...]
    seeds: tuple[int, ...]
    episodes: dict[str, list[EpisodeMetrics]]
    stack: dict[str, Any]
    calibration: dict[str, Any] | None = None
    execution: dict[str, Any] = field(default_factory=dict)


def resolve_arms(cfg: EvalConfig) -> list[Arm]:
    """The selected arms, checked for what they need."""
    arms = []
    for arm_id in cfg.arms:
        if arm_id not in ARMS:
            raise KeyError(f"unknown arm {arm_id!r}")
        item = ARMS[arm_id]
        if not item.runnable:
            raise ValueError(f"{arm_id} ({item.kind}) cannot be flown here: {item.requires}")
        has_checkpoint = arm_id in cfg.checkpoints or "*" in cfg.checkpoints
        if item.kind == "training" and not has_checkpoint and not cfg.allow_untrained:
            raise ValueError(
                f"{arm_id} needs a checkpoint trained with its overrides "
                "(set checkpoints, or allow_untrained for a plumbing run)"
            )
        if item.kind == "calibration" and cfg.calibration is None and not cfg.allow_untrained:
            raise ValueError(f"{arm_id} needs a calibration file: {item.requires}")
        arms.append(item)
    return arms


def _arm_stack(item: Arm, base: StackConfig, cfg: EvalConfig) -> StackConfig:
    """Layers, last wins: ``base`` (already calibrated), the run's ``stack_overrides``
    (bootstrap included), the arm's own overrides, and its checkpoint."""
    stack = item.stack_config(apply_overrides(base, cfg.stack_overrides))
    checkpoint = cfg.checkpoints.get(item.arm_id, cfg.checkpoints.get("*"))
    if checkpoint is not None:
        stack = dataclasses.replace(stack, checkpoint=str(checkpoint))
    return stack


class _PairedFlights:
    """What a paired evaluation builds once (arms, calibration, stack configurations) and, on
    first use, the models and (``px4_gazebo``) the worker's simulator session; :meth:`fly`
    flies every arm on one scenario seed."""

    def __init__(self, cfg: EvalConfig, stack_cfg: StackConfig, *, worker: int = 0) -> None:
        self.cfg = cfg
        self.worker = worker
        self.session: RealtimeSession | None = None
        self.arms = resolve_arms(cfg)
        self.calibration: Calibration | None = (
            load_calibration(cfg.calibration) if cfg.calibration is not None else None
        )
        base = stack_cfg if self.calibration is None else self.calibration.apply(stack_cfg)
        self.configs = {item.arm_id: _arm_stack(item, base, cfg) for item in self.arms}
        # The checkpoints and the calibration must come from frames of the worlds' renderer.
        check_renderers(
            cfg.scenario.renderer,
            checkpoints=[c.checkpoint for c in self.configs.values() if c.checkpoint is not None],
            calibration_renderer=None if self.calibration is None else self.calibration.renderer,
            calibration=cfg.calibration,
        )
        # Every arm's checkpoint must have been held to K3 on its stack's tail (D9); a stricter
        # tail flies, with a note.
        self.tail_notes: dict[str, str] = check_chunk_tails(self.configs)
        self.spec: InterfaceSpec = stack_cfg.spec()
        self.text = HashTextEncoder(self.spec.d_text)
        self.base_runtime = cfg.base_runtime()
        self._models: dict[str, SubcorticalModels] = {}

    def models(self, arm_id: str) -> SubcorticalModels:
        """The arm's models; arms with the same model configuration and checkpoint share one
        instance, drawn from the same seed and placed as ``inference`` says."""
        if not self._models:
            cache: dict[tuple[str, str | None], SubcorticalModels] = {}
            for name, config in self.configs.items():
                key = (repr(config.model), config.checkpoint)
                if key not in cache:
                    models = seeded_models(self.spec, config)
                    cache[key] = place_models(models, self.cfg.inference)
                    check_renderers(self.cfg.scenario.renderer, models=cache[key])
                self._models[name] = cache[key]
        return self._models[arm_id]

    def close(self) -> None:
        """Land and stop the worker's simulator, if it has one."""
        if self.session is not None:
            session, self.session = self.session, None
            session.close()

    def _session(self) -> RealtimeSession:
        if self.session is None:
            plant = self.cfg.gazebo
            px4 = None if plant.simulator == "fake" else plant.px4_dir()
            self.session = RealtimeSession(
                self.spec,
                plant,
                make_simulator(plant, self.worker),
                WorldCache(plant.worlds_dir(), px4),
                worker=self.worker,
            )
        return self.session

    def _fly_realtime(self, seed: int) -> list[EpisodeMetrics]:
        """Every arm on the world of ``seed`` in real time, on this worker's simulator."""
        cfg, spec, calibration = self.cfg, self.spec, self.calibration
        scenario = make_scenario(seed, cfg.scenario)
        session = self._session()
        out: list[EpisodeMetrics] = []
        for item in self.arms:
            options = item.runtime_options(self.base_runtime)
            config = self.configs[item.arm_id]
            models = self.models(item.arm_id)
            support = None
            if options.needs_support:
                if calibration is None or not calibration.has_banks:
                    raise ValueError(
                        f"{item.arm_id} on px4_gazebo needs the calibration's support bank (the "
                        "corridor stand-in renders with the mock plant's camera)"
                    )
                support = calibration.support()

            def build(
                config: StackConfig = config,
                models: SubcorticalModels = models,
                options: RuntimeOptions = options,
                support: LatentSupport | None = support,
            ) -> tuple[Stack, RunRecorder]:
                stack = realtime_mission_stack(
                    config,
                    session.adapter,
                    scenario,
                    models=models,
                    options=options,
                    clock=session.clock,
                    support=support,
                    ood=None if calibration is None else calibration.ood_monitor(),
                    oracle=gazebo_goal_oracle(models, session.receiver)
                    if options.goal == "oracle"
                    else None,
                )
                recorder = RunRecorder(spec, keep_views=False)
                self._attach(recorder, stack, scenario, seed)
                return stack, recorder

            flight = session.fly_mission(scenario, cfg.mission, build)
            assert flight.log is not None and flight.stack is not None
            stack = flight.stack
            metrics = episode_metrics(
                item.arm_id,
                scenario,
                flight.log,
                flight.result,
                stack,
                min_clearance_m=flight.min_clearance_m,
                cfg=cfg,
            )
            out.append(
                dataclasses.replace(
                    metrics,
                    plant="px4_gazebo",
                    timing_valid=flight.valid,
                    timing_reasons=flight.reasons,
                    real_time=flight.record(),
                )
            )
        return out

    def _attach(self, recorder: RunRecorder, stack: Stack, scenario: Scenario, seed: int) -> None:
        """Tap ``stack``; with the expert's policy the expert drives (with its perturbation)."""
        cfg = self.cfg
        if cfg.policy == "expert":
            seen = np.zeros((0, 2)) if cfg.expert_blind else scenario.obstacles_xy
            recorder.attach(
                stack,
                expert=PrivilegedExpert(seen, scenario.obstacle_radius_m, cfg.expert),
                mixing=MixingConfig(beta=1.0),
                perturbation=dataclasses.replace(
                    cfg.perturbation, seed=episode_seed(cfg.perturbation.seed, seed)
                ),
            )
        else:
            recorder.attach(stack)

    def fly(self, seed: int) -> list[EpisodeMetrics]:
        """Every arm, in order, on the world of ``seed``."""
        if self.cfg.plant == "px4_gazebo":
            return self._fly_realtime(seed)
        cfg, spec, calibration = self.cfg, self.spec, self.calibration
        scenario = make_scenario(seed, cfg.scenario)
        out: list[EpisodeMetrics] = []
        for item in self.arms:
            options = item.runtime_options(self.base_runtime)
            config = self.configs[item.arm_id]
            models = self.models(item.arm_id)
            plant = mock_plant(spec, scenario, cfg.scenario.altitude_m)
            support = None
            if options.needs_support:
                support = (
                    calibration.support()
                    if calibration is not None and calibration.has_banks
                    else corridor_support(
                        models,
                        _renderer(spec, scenario, cfg.scenario.altitude_m),
                        scenario,
                    )
                )
            stack = mission_stack(
                config,
                plant,
                scenario,
                models=models,
                options=options,
                text=self.text,
                support=support,
                ood=None if calibration is None else calibration.ood_monitor(),
            )
            recorder = RunRecorder(spec, keep_views=False)
            self._attach(recorder, stack, scenario, seed)
            result = fly(stack, plant, scenario, cfg.mission)
            log = recorder.finish()
            out.append(
                episode_metrics(
                    item.arm_id,
                    scenario,
                    log,
                    result,
                    stack,
                    min_clearance_m=plant.min_clearance_m,
                    cfg=cfg,
                )
            )
        return out


#: The flights of a worker process, built once by :func:`_start_worker`.
_WORKER: dict[str, _PairedFlights] = {}


def _start_worker(cfg: EvalConfig, stack_cfg: StackConfig, threads: int, workers: Any) -> None:
    """A worker process: its threads, and its index (its simulator, ``px4_gazebo``) from the
    queue ``workers``; its simulator lands and stops when the worker exits."""
    configure_process(threads)
    worker = int(workers.get(timeout=60.0)) if workers is not None else 0
    flights = _PairedFlights(cfg, stack_cfg, worker=worker)
    _WORKER["flights"] = flights
    if cfg.plant == "px4_gazebo":
        multiprocessing.util.Finalize(flights, flights.close, exitpriority=10)


def _fly_in_worker(seed: int) -> list[EpisodeMetrics]:
    return _WORKER["flights"].fly(seed)


def _stop_simulators(cfg: EvalConfig, workers: int) -> None:
    """Stop every worker's script simulator (they stop themselves on a normal exit; this is for
    workers that died)."""
    if cfg.plant != "px4_gazebo" or cfg.gazebo.simulator != "script":
        return
    for worker in range(workers):
        with contextlib.suppress(SessionError, OSError):
            ScriptSimulator(cfg.gazebo, cfg.gazebo.instance + worker).stop()


def run_paired(
    cfg: EvalConfig,
    stack_cfg: StackConfig,
    *,
    progress: Callable[[str], None] | None = None,
    workers: int = 1,
    threads: int | None = None,
) -> EvalResult:
    """Fly every selected arm on every scenario seed (seeds outer, arms inner).

    Args:
        workers: processes that fly seeds in parallel (1: this process). Workers are spawned,
            each with its own models, ``threads`` torch threads and one BLAS thread; results
            come back in seed order.
        threads: torch threads per worker; ``None`` divides the CPUs between the workers (one
            worker keeps torch's current count). ``workers x threads`` never exceeds the CPUs
            (:func:`~brain_vpa.threads.plan_parallelism`); the plan is in ``execution``.
    """
    started = time.perf_counter()
    flights = _PairedFlights(cfg, stack_cfg)
    if progress is not None:
        for arm_id, note in flights.tail_notes.items():
            progress(f"{arm_id}: {note}")
    seeds = scenario_seeds(cfg.episodes, split=cfg.split, base=cfg.seed_base)
    plan = plan_parallelism(workers, threads, tasks=len(seeds))
    episodes: dict[str, list[EpisodeMetrics]] = {item.arm_id: [] for item in flights.arms}

    def collect(results: Iterator[list[EpisodeMetrics]]) -> None:
        for seed, per_arm in zip(seeds, results, strict=True):
            for metrics in per_arm:
                episodes[metrics.arm].append(metrics)
                if progress is not None:
                    progress(f"seed {seed} {metrics.arm}: {metrics.outcome}")

    if plan.workers == 1:
        start_method = "in-process"
        try:
            with torch_threads(plan.threads):
                collect(map(flights.fly, seeds))
        finally:
            flights.close()
    else:
        start_method = "spawn"
        context = multiprocessing.get_context(start_method)
        indices = context.Queue()
        for worker in range(plan.workers):
            indices.put(worker)
        try:
            with ProcessPoolExecutor(
                max_workers=plan.workers,
                mp_context=context,
                initializer=_start_worker,
                initargs=(cfg, stack_cfg, plan.threads, indices),
            ) as pool:
                collect(pool.map(_fly_in_worker, seeds))
        finally:
            _stop_simulators(cfg, plan.workers)
    execution = execution_info(plan, start_method=start_method)
    execution["wall_s"] = round(time.perf_counter() - started, 3)
    execution["inference"] = cfg.inference.describe()
    if flights.tail_notes:
        execution["chunk_tail"] = dict(flights.tail_notes)
    calibration = flights.calibration
    return EvalResult(
        config=cfg,
        arms=tuple(flights.arms),
        seeds=tuple(seeds),
        episodes=episodes,
        stack={arm_id: flatten(config) for arm_id, config in flights.configs.items()},
        calibration=None if calibration is None else calibration.summary(),
        execution=execution,
    )


def _renderer(
    spec: InterfaceSpec, scenario: Scenario, altitude_m: float
) -> Callable[[tuple[float, float], float], MockQuadrotor]:
    """Mock vehicles placed anywhere in ``scenario``'s world (to render support frames)."""

    def place(xy: tuple[float, float], yaw: float) -> MockQuadrotor:
        moved = dataclasses.replace(scenario, start_xy=xy, start_yaw_rad=yaw)
        return mock_plant(spec, moved, altitude_m)

    return place
