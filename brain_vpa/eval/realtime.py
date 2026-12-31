# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Real-time missions on PX4 SITL in Gazebo (Milestone 14, phase C; D1).

The lockstep missions (:func:`~brain_vpa.eval.missions.fly`) step the stack and the mock plant
together. Here the stack runs on the wall clock (the threaded runner) against PX4 and Gazebo,
which run on their own: the plan's D1.

**A session** (:class:`RealtimeSession`) is one simulator and everything that talks to it: the
MAVLink link and its I/O thread, the PX4 adapter, the camera bridge's receiver. It lives across
missions. Between missions a :class:`HoldWriter` writes the vehicle's commands at the reflex
rate, so the link never sees them go stale (``command_timeout_us``) and never falls back to
HOVER or LAND: it holds the vehicle, or ferries it to a mission's start.

**A mission** (:meth:`RealtimeSession.prepare`, then :meth:`RealtimeSession.fly`):

1. the scenery is removed and the vehicle ferried to the scenario's start in an empty world (the
   way back crosses the last world's cylinders), the known map set to the scenario's cylinders,
   and the scenario's scenery shown (``swap_scenery``);
2. a new stack on the session's adapter (:func:`realtime_mission_stack`): the arm's runtime
   options as in the lockstep missions, and the cortex in a worker process
   (:class:`~brain_vpa.runtime.cortex_link.ProcessCortexLink`) with the scenario's mock planner,
   the pose precondition of the geometric gate and, on the oracle route, goal views rendered by
   Gazebo's probe camera (:func:`gazebo_goal_oracle`). Its plans wait out the deliberation time
   the lockstep cortex models (:class:`~brain_vpa.runtime.cortex_link.Deliberation`);
3. the hold writer stops and the stack's reflex thread takes the commands over; a recorder, if
   any, drains on the slow thread;
4. the outcome comes from Gazebo's true pose (:class:`OutcomeMonitor`): success, collision (the
   x500 within its reach of a cylinder: a contact), terminal or timeout, as H7 defines them;
5. ``tail_s`` later the runner stops and the hold writer takes the commands back where the
   vehicle is. A contact restarts the simulator.

**Timing validity.** Every flight carries a timing record (:func:`timing_record`): the real-time
factor of the simulation, the longest gap between runtime commands at the link, decision compute,
chunk age, missed decisions, the camera's latency, and any fallback of the link; since phase D
also the reflex thread's period and skipped ticks, the I/O thread's longest period, the garbage
collector's pauses and the command gaps they cover, the load of the box's CPUs, the process's
memory, where its threads ran, and the occupied bins of the main histograms (so that a sweep's
cell can pool its flights). A flight is timing-invalid when its timing could have changed its
outcome (:class:`TimingGates`: the real-time factor, chunk age against ``ell_max``, missed
decisions against Eq. (36), a fallback of the link, a stale hand-over, recorder drops); H1's
quantities (the longest setpoint gap against two ticks, decision compute against ``T_d``,
decision age against 50 ms) are reported against their targets (:func:`timing_targets`), and
invalidate a flight only with ``strict`` gates (phase C's). Invalid flights are counted, never
dropped. The process's interpreter settings (:mod:`brain_vpa.runtime.interpreter`: the garbage
collector, the switch interval, CPU affinity, the depth shadow's rate) are the plant's
``realtime`` settings.

**Simulators.** ``scripts/sitl_sim.sh`` starts and stops one per instance
(:class:`ScriptSimulator`); :class:`FakeSimulator` runs the fake PX4 and a fake camera bridge in a
process of their own (dry runs and tests; :mod:`brain_vpa.drivers.fake_gz_bridge`);
:class:`AttachedSimulator` is one that someone else started. Generated worlds are kept in a
:class:`WorldCache`.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import multiprocessing
import os
import shutil
import subprocess
import tempfile
import threading
import time
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
import torch

from ..app.assembly import Stack, cortex_service
from ..association.composer import GoalOracle
from ..association.projectors import LatentSupport
from ..config import StackConfig, from_mapping, load_yaml
from ..contracts.clock import SystemMonotonicClock
from ..contracts.packets import InterfaceSpec
from ..contracts.rules import MilestoneSpec, PlanRequest
from ..contracts.timing import HistogramSnapshot, TimingRecorder
from ..cortex.planner import requires_frames, requires_snapshot
from ..cortex.worker import resolve
from ..diencephalon.thalamus.ood import OodMonitor
from ..drivers.gz_camera import DepthShadow, GazeboCameraReceiver
from ..drivers.mavlink_udp import MavlinkUdpDriver
from ..embodiments.gazebo.camera import (
    GROUND_Z_M,
    X500_REACH_M,
    PinholeCamera,
    truth_in_stack,
)
from ..embodiments.gazebo.world import WORLD_FORMAT, GazeboCamera, GazeboScene, write_world
from ..embodiments.px4.adapter import PX4SITLPlantAdapter
from ..embodiments.px4.config import SHIELD_POINTS, PerceptionConfig, Px4SitlConfig
from ..embodiments.px4.link import Px4Link
from ..embodiments.px4.perception import GazeboPerception
from ..embodiments.px4.ports import Fallback, LinkState
from ..embodiments.rendering import GAZEBO_RENDERER
from ..models import SubcorticalModels
from ..numerics import wrap_angle
from ..platform.jetson import ORIN_NANO_SUPER_8GB, DeviceProfile
from ..runtime import interpreter
from ..runtime.cortex_link import Deliberation, ProcessCortexLink
from ..runtime.interpreter import ProcessTuning, RealtimeSettings, gc_overlap_us
from ..runtime.lockstep import RunSummary, ThreadedRunner
from ..runtime.placement import inference_record, to_models
from .missions import (
    MissionConfig,
    MissionResult,
    Outcome,
    mission_base_stack,
    mission_precondition,
    mission_stack,
    mission_task,
    mock_plant,
)
from .recorder import RunLog, RunRecorder
from .registry import RuntimeOptions
from .scenarios import Scenario, make_scenario

__all__ = [
    "PLANTS",
    "POOLED_HISTOGRAMS",
    "AttachedSimulator",
    "FakeSimulator",
    "FerryConfig",
    "GazeboPlantConfig",
    "HoldWriter",
    "OutcomeMonitor",
    "RealtimeFlight",
    "RealtimeSession",
    "ScriptSimulator",
    "SessionError",
    "Simulator",
    "TimingGates",
    "WorldCache",
    "exercise_models",
    "gazebo_goal_oracle",
    "gazebo_scene",
    "gc_record",
    "inject_decision_stall",
    "long_gap_record",
    "make_simulator",
    "realtime_mission_stack",
    "timing_record",
    "timing_targets",
    "timing_validity",
    "warm_up",
]

F64 = npt.NDArray[np.float64]
Pose4 = tuple[float, float, float, float]

#: The plants of the mission tools: the lockstep mock (and PX4 loopback for collection), and
#: PX4 SITL in Gazebo in real time.
PLANTS = ("mock", "px4_loopback", "px4_gazebo")
_DONE = (LinkState.LANDED, LinkState.PREEMPTED, LinkState.FAILED)
_FLYING = (LinkState.ENGAGING, LinkState.TAKEOFF, LinkState.ACTIVE, LinkState.LANDING)
_REPO = Path(__file__).resolve().parents[2]


class SessionError(RuntimeError):
    """The simulator or the link could not be brought to where a mission can start."""


# -- configuration -----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class TimingGates:
    """When a real-time flight's timing is valid (D1's timing-validity record), and the targets
    its timing is reported against (Milestone 14, phase D).

    A flight is timing-invalid when its timing could have changed its outcome, over the mission
    (from the hand-over to the end of the tail):

    Attributes:
        rtf_range: the simulation's real-time factor lies outside this range (the flight did
            not run in the configuration run 5 claims).
        chunk_age_p99_us: the 99th percentile of chunk age exceeds this (None: ``ell_max``:
            the X-bus counts older chunks as late).
        max_missed_run: more consecutive decisions were missed than this (None: ``n_miss`` of
            Eq. (36), beyond which the chunk in play may run out).

    Besides: the link fell back (HOVER or LAND) or left ACTIVE, a hand-over between the hold
    writer and the stack left the link without a fresh command for ``command_timeout_us``, the
    recorder dropped records, or no decision was made.

    The targets (Hypothesis 1) are reported for every flight (:func:`timing_targets`) and
    invalidate one only when ``strict`` (phase C's provisional gates):

    Attributes:
        max_command_gap_ticks: the longest gap between new runtime commands at the link stays
            below this many reflex ticks (H1: two).
        decision_compute_p99_us: the 99th percentile of decision compute stays within this
            (None: the decision period ``T_d``; H1's network latency of 20 ms).
        decision_age_p99_us: the 99th percentile of chunk age (a decision's age when its chunk
            is published) stays within this (H1: 50 ms).
        strict: the targets invalidate a flight as well.
    """

    rtf_range: tuple[float, float] = (0.95, 1.05)
    chunk_age_p99_us: int | None = None
    max_missed_run: int | None = None
    max_command_gap_ticks: float = 2.0
    decision_compute_p99_us: int | None = None
    decision_age_p99_us: int = 50_000
    strict: bool = False

    def __post_init__(self) -> None:
        lo, hi = self.rtf_range
        if not 0.0 < lo <= 1.0 <= hi:
            raise ValueError("rtf_range must contain 1 and start above 0")
        if not self.max_command_gap_ticks >= 1.0:
            raise ValueError("max_command_gap_ticks must be at least 1")
        if self.decision_age_p99_us <= 0:
            raise ValueError("decision_age_p99_us must be positive")


@dataclass(frozen=True, slots=True, kw_only=True)
class FerryConfig:
    """The hold writer's controller and when the vehicle is at a target (:class:`HoldWriter`).

    Attributes:
        gain_per_s, yaw_gain_per_s: proportional gains on the position and yaw errors [1/s].
        max_speed_mps, max_climb_mps, max_yaw_rate_rps: command limits.
        arrival_m, arrival_yaw_rad, arrival_speed_mps: the vehicle is at the target within
            these, horizontally and vertically, in yaw and in speed ...
        settle_s: ... continuously for this long [s].
        timeout_s: how long a ferry may take [s].
    """

    gain_per_s: float = 0.8
    yaw_gain_per_s: float = 1.0
    max_speed_mps: float = 1.0
    max_climb_mps: float = 0.5
    max_yaw_rate_rps: float = 0.8
    arrival_m: float = 0.15
    arrival_yaw_rad: float = math.radians(5.0)
    arrival_speed_mps: float = 0.15
    settle_s: float = 1.0
    timeout_s: float = 45.0

    def __post_init__(self) -> None:
        values = (self.gain_per_s, self.yaw_gain_per_s, self.max_speed_mps, self.max_climb_mps)
        if min(values) <= 0.0 or self.max_yaw_rate_rps <= 0.0 or self.timeout_s <= 0.0:
            raise ValueError("ferry gains, limits and timeout must be positive")
        if min(self.arrival_m, self.arrival_yaw_rad, self.arrival_speed_mps) <= 0.0:
            raise ValueError("arrival tolerances must be positive")
        if self.settle_s < 0.0:
            raise ValueError("settle_s must be non-negative")


@dataclass(frozen=True, slots=True, kw_only=True)
class GazeboPlantConfig:
    """The ``px4_gazebo`` plant of the mission tools.

    Attributes:
        simulator: ``"script"`` (``scripts/sitl_sim.sh`` starts and stops Gazebo, the camera
            bridge and PX4 per instance), ``"fake"`` (the fake PX4 and camera bridge in a process
            of their own, for dry runs) or ``"attached"`` (a simulator someone else started:
            ``connection`` and ``camera_socket``; it cannot be restarted).
        instance: the simulator instance of the first worker; worker ``k`` uses
            ``instance + k`` (``sitl_sim.sh``: UDP port ``14540 + I``, Gazebo partition
            ``brainvpa_I``).
        sim_script: ``sitl_sim.sh`` (default: this checkout's).
        px4: the PX4-Autopilot checkout: the world template and the x500 for generated worlds,
            and ``sitl_sim.sh``'s PX4 (default ``$PX4``, else ``~/PX4-Autopilot``).
        sim_dir: ``sitl_sim.sh``'s ``SIM_DIR``, its logs and sockets (default ``$SIM_DIR``, else
            ``~/brain-vpa-pilot/sim``).
        gz_python: the Python of Gazebo's bindings, for the camera bridge (default
            ``$GZ_PYTHON``, else ``sitl_sim.sh``'s).
        worlds: where generated worlds are kept (default ``~/brain-vpa-pilot/worlds``).
        sitl_config: the adapter's YAML (``configs/sitl_px4.yaml``); the link's connection and
            the perception come from the simulator.
        connection, camera_socket: an attached simulator's MAVLink connection and bridge socket.
        gates: when a flight's timing is valid, and its targets.
        realtime: how the flying process runs its interpreter (the garbage collector, the
            switch interval, CPU affinity, the depth shadow's rate;
            :mod:`brain_vpa.runtime.interpreter`).
        ferry: the commands between missions.
        reach_m: a true pose this close to a cylinder's surface is a contact (the x500's
            reach).
        start_timeout_s, engage_timeout_s, land_timeout_s: bounds of the bring-up [s].
        frames_after_swap: frames to wait for after a scenery swap before a mission starts.
        shield_points: what the shield reads: ``"depth"`` (the depth camera's memory; the
            default from Milestone 15, J22: it needs the depth shadow, ``realtime.shadow_every``
            at least 1) or ``"known"`` (the world's cylinders, run 5's). A run without the
            shadow must say ``"known"``.
    """

    simulator: str = "script"
    instance: int = 0
    sim_script: str | None = None
    px4: str | None = None
    sim_dir: str | None = None
    gz_python: str | None = None
    worlds: str | None = None
    sitl_config: str | None = None
    connection: str | None = None
    camera_socket: str | None = None
    gates: TimingGates = field(default_factory=TimingGates)
    realtime: RealtimeSettings = field(default_factory=RealtimeSettings)
    ferry: FerryConfig = field(default_factory=FerryConfig)
    reach_m: float = X500_REACH_M
    start_timeout_s: float = 240.0
    engage_timeout_s: float = 90.0
    land_timeout_s: float = 60.0
    frames_after_swap: int = 25
    shield_points: str = "depth"

    def __post_init__(self) -> None:
        if self.simulator not in ("script", "fake", "attached"):
            raise ValueError("simulator must be 'script', 'fake' or 'attached'")
        if self.shield_points not in SHIELD_POINTS:
            raise ValueError(f"shield_points must be one of {SHIELD_POINTS}")
        if self.shield_points == "depth" and self.realtime.shadow_every < 1:
            raise ValueError(
                "the shield reads depth from the depth shadow (shadow_every >= 1); a run without "
                "the shadow must say shield_points 'known' (--shield-points known)"
            )
        if self.simulator == "attached" and not (self.connection and self.camera_socket):
            raise ValueError("an attached simulator needs connection and camera_socket")
        if not 0 <= self.instance < 50:
            raise ValueError("instance must lie in 0..49 (sitl_sim.sh)")
        if self.reach_m < 0.0 or min(self.start_timeout_s, self.engage_timeout_s) <= 0.0:
            raise ValueError("reach_m must be non-negative and the timeouts positive")

    def px4_dir(self) -> Path:
        return Path(self.px4 or os.environ.get("PX4") or Path.home() / "PX4-Autopilot")

    def worlds_dir(self) -> Path:
        return Path(self.worlds or Path.home() / "brain-vpa-pilot" / "worlds")

    def sim_root(self) -> Path:
        return Path(
            self.sim_dir or os.environ.get("SIM_DIR") or Path.home() / "brain-vpa-pilot" / "sim"
        )

    def script(self) -> Path:
        return Path(self.sim_script) if self.sim_script else _REPO / "scripts" / "sitl_sim.sh"

    def load_sitl(self) -> Px4SitlConfig:
        data = load_yaml(self.sitl_config) if self.sitl_config is not None else {}
        return from_mapping(Px4SitlConfig, data)


# -- the outcome from Gazebo's true pose ---------------------------------------------------------


class OutcomeMonitor:
    """H7's outcome of a real-time mission, from Gazebo's true pose (as
    :func:`~brain_vpa.eval.missions.fly` takes it from the mock plant's).

    Fed with the true ``base_link`` position (stack frame) at times on the stack's clock: a
    collision when the vehicle comes within ``reach_m`` of a cylinder's surface (the x500
    touches it: Gazebo's cylinders stop it physically), terminal when the stack is, success when
    it stays within ``goal_tolerance_m`` of the final waypoint for ``settle_s`` (the completion
    time is the start of that stay), a timeout after ``duration_s``; in that order, as ``fly``
    checks them. The first outcome stands.

    Args:
        scenario: the mission's world.
        mission: budget and success criterion.
        reach_m: the vehicle's reach.
        t0_us: the mission's start on the stack's clock [us].
    """

    def __init__(
        self, scenario: Scenario, mission: MissionConfig, *, reach_m: float, t0_us: int
    ) -> None:
        self._obstacles = np.asarray(scenario.obstacles_xy, dtype=np.float64).reshape(-1, 2)
        self._radius = float(scenario.obstacle_radius_m)
        self._goal = np.asarray(scenario.goal[:2], dtype=np.float64)
        self._mission = mission
        self._reach = float(reach_m)
        self.t0_us = int(t0_us)
        self.outcome: Outcome | None = None
        self.t_outcome_us: int | None = None
        self.completion_s = math.nan
        self.final_distance_m = math.nan
        self.min_clearance_m = math.inf
        self.contact = False
        self._inside_since: int | None = None

    def clearance_m(self, xy: npt.ArrayLike) -> float:
        """Horizontal distance to the nearest cylinder's surface [m] (``inf`` without any)."""
        if self._obstacles.shape[0] == 0:
            return math.inf
        offsets = self._obstacles - np.asarray(xy, dtype=np.float64).reshape(2)[None, :]
        return float(np.linalg.norm(offsets, axis=1).min()) - self._radius

    def update(self, now_us: int, xy: npt.ArrayLike, *, terminal: bool) -> Outcome | None:
        """Take one true position; returns the outcome once there is one."""
        position = np.asarray(xy, dtype=np.float64).reshape(2)
        clearance = self.clearance_m(position)
        self.min_clearance_m = min(self.min_clearance_m, clearance)
        distance = float(np.linalg.norm(position - self._goal))
        if self.outcome is not None:
            return self.outcome
        outcome: Outcome | None = None
        if clearance < self._reach:
            self.contact = True
            outcome = Outcome.COLLISION
        elif terminal:
            outcome = Outcome.TERMINAL
        else:
            if distance <= self._mission.goal_tolerance_m:
                if self._inside_since is None:
                    self._inside_since = now_us
                if now_us - self._inside_since >= round(self._mission.settle_s * 1e6):
                    outcome = Outcome.SUCCESS
                    self.completion_s = (self._inside_since - self.t0_us) / 1e6
            else:
                self._inside_since = None
            if outcome is None and now_us - self.t0_us >= round(self._mission.duration_s * 1e6):
                outcome = Outcome.TIMEOUT
        if outcome is not None:
            self.outcome, self.t_outcome_us = outcome, now_us
            self.final_distance_m = distance
        return outcome

    @property
    def duration_s(self) -> float:
        """Time to the outcome (the budget without one) [s]."""
        if self.t_outcome_us is None:
            return self._mission.duration_s
        return (self.t_outcome_us - self.t0_us) / 1e6


# -- timing validity -----------------------------------------------------------------------------


def _summary(snapshot: HistogramSnapshot | None) -> dict[str, Any]:
    return {} if snapshot is None else snapshot.summary()


#: The histograms whose occupied bins a flight's record keeps (``histograms``), so that the
#: flights of a sweep's cell can be pooled (:meth:`HistogramSnapshot.pooled`).
POOLED_HISTOGRAMS = (
    "link.command_gap_us",
    "reflex.period_us",
    "decision.compute_us",
    "decision.observation_age_us",
    "chunk.age_us",
    "camera.latency_us",
    "camera.shadow_us",
    "io.loop_period_us",
)


def timing_record(
    runner: ThreadedRunner,
    stack: Stack,
    *,
    runtime: dict[str, HistogramSnapshot],
    link: dict[str, HistogramSnapshot],
    camera: dict[str, HistogramSnapshot],
    real_time_factor: float | None,
    link_events: list[dict[str, Any]],
    dropped: int,
    io: dict[str, HistogramSnapshot] | None = None,
) -> dict[str, Any]:
    """The timing of one flight (JSON-ready; times in integer microseconds): the runtime's
    histograms of the mission, the link's, the camera's and the I/O thread's over the
    mission's window."""
    x_stats = stack.buses.x.stats()
    io = {} if io is None else io

    def pick(source: dict[str, HistogramSnapshot], name: str, *keys: str) -> dict[str, Any]:
        summary = _summary(source.get(name))
        return {key: summary.get(key) for key in ("n", *keys)}

    every = {**runtime, **link, **camera, **io}
    return {
        "real_time_factor": None if real_time_factor is None else round(real_time_factor, 4),
        "decisions": runner.decisions,
        "missed_decisions": runner.missed_decisions,
        "skipped_periods": runner.skipped_periods,
        "max_missed_run": runner.max_missed_run,
        "reflex_ticks": runner.reflex_ticks,
        "skipped_ticks": runner.skipped_ticks,
        "max_reflex_lateness_us": runner.max_reflex_lateness_us,
        "command_gap_us": pick(link, "link.command_gap_us", "p50_us", "p99_us", "max_us"),
        "reflex_lateness_us": pick(runtime, "reflex.lateness_us", "p50_us", "p99_us", "max_us"),
        "reflex_period_us": pick(runtime, "reflex.period_us", "p50_us", "p99_us", "max_us"),
        "decision_compute_us": pick(runtime, "decision.compute_us", "p50_us", "p99_us", "max_us"),
        "decision_period_us": pick(runtime, "decision.period_us", "p50_us", "max_us"),
        "observation_age_us": pick(
            runtime, "decision.observation_age_us", "p50_us", "p99_us", "max_us"
        ),
        "chunk_age_us": pick(runtime, "chunk.age_us", "p50_us", "p99_us", "max_us"),
        "camera_latency_us": pick(camera, "camera.latency_us", "p50_us", "p99_us", "max_us"),
        "camera_period_us": pick(camera, "camera.period_us", "p50_us", "max_us"),
        "camera_shadow_us": pick(camera, "camera.shadow_us", "p50_us", "p99_us", "max_us"),
        "io_loop_period_us": pick(io, "io.loop_period_us", "p50_us", "p99_us", "max_us"),
        "late_chunks": x_stats.late,
        "chunks": x_stats.published,
        "ell_max_us": stack.buses.x.timing.ell_max_us,
        "link_events": list(link_events),
        "dropped": dropped,
        "histograms": {name: every[name].sparse() for name in POOLED_HISTOGRAMS if name in every},
    }


def _value(record: dict[str, Any], name: str, key: str) -> int | None:
    value = (record.get(name) or {}).get(key)
    return None if value is None else int(value)


def timing_targets(
    record: dict[str, Any], gates: TimingGates, *, delta_b_us: int, t_d_us: int
) -> dict[str, bool | None]:
    """Hypothesis 1's quantities of one flight against their targets (None: not measured):
    the longest setpoint gap below ``max_command_gap_ticks`` ticks, decision compute and
    decision age at the 99th percentile within theirs."""
    gap = _value(record, "command_gap_us", "max_us")
    compute = _value(record, "decision_compute_us", "p99_us")
    age = _value(record, "chunk_age_us", "p99_us")
    compute_limit = gates.decision_compute_p99_us or t_d_us
    return {
        "setpoint_gap": None if gap is None else gap < gates.max_command_gap_ticks * delta_b_us,
        "decision_compute": None if compute is None else compute <= compute_limit,
        "decision_age": None if age is None else age <= gates.decision_age_p99_us,
    }


def timing_validity(
    record: dict[str, Any],
    gates: TimingGates,
    *,
    delta_b_us: int,
    t_d_us: int,
    ell_max_us: int,
    n_miss: int,
    command_timeout_us: int = 100_000,
) -> tuple[bool, tuple[str, ...]]:
    """Whether a flight's timing record (:func:`timing_record`) passes ``gates``, and why not
    (see :class:`TimingGates`); a hand-over that left the link without a fresh command for
    ``command_timeout_us`` fails it too. With ``strict`` gates the targets of
    :func:`timing_targets` fail it as well."""
    reasons: list[str] = []
    rtf = record.get("real_time_factor")
    lo, hi = gates.rtf_range
    if rtf is None or not lo <= float(rtf) <= hi:
        reasons.append(f"real-time factor {rtf} outside [{lo}, {hi}]")
    if gates.strict:
        gap = _value(record, "command_gap_us", "max_us")
        gap_limit = gates.max_command_gap_ticks * delta_b_us
        if gap is None or gap >= gap_limit:
            reasons.append(
                "longest command gap "
                + ("unknown" if gap is None else f"{gap / 1e3:.1f} ms")
                + f" not below {gates.max_command_gap_ticks:g} ticks ({gap_limit / 1e3:.0f} ms)"
            )
        compute = _value(record, "decision_compute_us", "p99_us")
        compute_limit = gates.decision_compute_p99_us or t_d_us
        if compute is None or compute > compute_limit:
            reasons.append(f"decision compute p99 {compute} us above {compute_limit} us")
        age = _value(record, "chunk_age_us", "p99_us")
        if age is not None and age > gates.decision_age_p99_us:
            reasons.append(f"decision age p99 {age} us above {gates.decision_age_p99_us} us")
    age = _value(record, "chunk_age_us", "p99_us")
    age_limit = gates.chunk_age_p99_us or ell_max_us
    if age is None or age > age_limit:
        reasons.append(f"chunk age p99 {age} us above {age_limit} us")
    run = int(record.get("max_missed_run", 0))
    run_limit = n_miss if gates.max_missed_run is None else gates.max_missed_run
    if run > run_limit:
        reasons.append(f"{run} consecutive missed decisions (more than {run_limit})")
    if not record.get("decisions"):
        reasons.append("no decision")
    for event in record.get("link_events", []):
        reasons.append(
            f"link {event['state']}/{event['override']} at {event['t_s']} s: {event['reason']}"
        )
        break  # the first fallback says enough; all are in the record
    if record.get("dropped"):
        reasons.append(f"the recorder dropped {record['dropped']} records")
    for side in ("in", "out"):
        gap = record.get(f"handover_{side}_us")
        if gap is not None and gap >= command_timeout_us:
            reasons.append(f"hand-over {side} left the commands {gap / 1e3:.0f} ms stale")
    return not reasons, tuple(reasons)


def long_gap_record(
    gaps: list[tuple[int, int]],
    pauses: list[tuple[int, int, int]],
    *,
    t0_us: int,
    t1_us: int,
    tick_us: int,
    keep: int = 20,
) -> dict[str, Any]:
    """The command gaps of at least two ticks within ``[t0_us, t1_us]`` set beside the garbage
    collector's pauses (all on the stack's clock [us]). A gap is the collector's when its pauses
    cover at least half of what the gap exceeds one tick by; ``list`` keeps the ``keep`` longest
    as ``[start from t0 [s], gap [ms], covered by pauses [ms]]``, in time order."""
    rows: list[tuple[int, int, int]] = []
    for start, end in gaps:
        if end < t0_us or start > t1_us or end - start < 2 * tick_us:
            continue
        rows.append((start, end - start, gc_overlap_us(start, end, pauses)))
    attributed = sum(1 for _, gap, covered in rows if 2 * covered >= gap - tick_us)
    longest = max(rows, key=lambda row: row[1], default=None)
    kept = sorted(sorted(rows, key=lambda row: -row[1])[:keep])
    return {
        "n": len(rows),
        "gc": attributed,
        "longest_at_s": None if longest is None else round((longest[0] - t0_us) / 1e6, 3),
        "list": [
            [round((start - t0_us) / 1e6, 3), round(gap / 1e3, 1), round(covered / 1e3, 1)]
            for start, gap, covered in kept
        ],
    }


def gc_record(
    pauses: list[tuple[int, int, int]], *, tuning: ProcessTuning, after_flight_us: int | None
) -> dict[str, Any]:
    """The collector over a flight: its mode, collections per generation, the pauses' total
    and longest [us], objects frozen, and the collection after the flight (``flight``)."""
    counts = [0, 0, 0]
    total = 0
    longest = (0, -1)
    for start, end, generation in pauses:
        if 0 <= generation < 3:
            counts[generation] += 1
        total += end - start
        longest = max(longest, (end - start, generation))
    return {
        "mode": tuning.settings.gc,
        "collections": counts,
        "pause_total_us": total,
        "pause_max_us": longest[0],
        "pause_max_generation": None if longest[1] < 0 else longest[1],
        "frozen": tuning.frozen,
        "after_flight_us": after_flight_us,
    }


def _cpu_times() -> list[tuple[int, int]] | None:
    """``(busy, total)`` jiffies of the box, then of each CPU (``/proc/stat``; None elsewhere)."""
    try:
        lines = Path("/proc/stat").read_text(encoding="ascii").splitlines()
    except OSError:
        return None
    out: list[tuple[int, int]] = []
    for line in lines:
        if not line.startswith("cpu"):
            break
        values = [int(v) for v in line.split()[1:9]]
        idle = values[3] + (values[4] if len(values) > 4 else 0)  # idle and iowait
        out.append((sum(values) - idle, sum(values)))
    return out


def _cpu_ids() -> list[str]:
    try:
        lines = Path("/proc/stat").read_text(encoding="ascii").splitlines()
    except OSError:
        return []
    return [line.split()[0][3:] for line in lines[1:] if line.startswith("cpu")]


def _rss_mb() -> float | None:
    try:
        pages = int(Path("/proc/self/statm").read_text(encoding="ascii").split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return round(pages * os.sysconf("SC_PAGE_SIZE") / 2**20, 1)


@dataclass(frozen=True, slots=True)
class _Load:
    """The box's CPU times, this process's CPU time and memory at one moment."""

    wall_ns: int
    cpus: list[tuple[int, int]] | None
    process_s: float
    rss_mb: float | None

    @classmethod
    def now(cls) -> _Load:
        times = os.times()
        return cls(time.monotonic_ns(), _cpu_times(), times.user + times.system, _rss_mb())

    def since(self, before: _Load) -> dict[str, Any]:
        """Busy shares of the box and of each CPU, the process's CPU use [cores] and its
        memory at both ends [MB]."""
        wall_s = max(1e-9, (self.wall_ns - before.wall_ns) / 1e9)
        out: dict[str, Any] = {
            "process_cores": round((self.process_s - before.process_s) / wall_s, 3),
            "rss_mb": {"start": before.rss_mb, "end": self.rss_mb},
        }
        if self.cpus is not None and before.cpus is not None and len(self.cpus) == len(before.cpus):
            shares = [
                (b1 - b0) / (t1 - t0) if t1 > t0 else 0.0
                for (b0, t0), (b1, t1) in zip(before.cpus, self.cpus, strict=True)
            ]
            ids = _cpu_ids()
            out["box_busy"] = round(shares[0], 3)
            if len(ids) == len(shares) - 1:
                out["busy_by_cpu"] = {
                    cpu: round(v, 3) for cpu, v in zip(ids, shares[1:], strict=True)
                }
        return out


# -- the commands between missions ---------------------------------------------------------------


class HoldWriter:
    """Writes the vehicle's commands while no stack runs: towards a target pose, at the reflex
    rate (see the module docstring). Its thread is the writer of the adapter's command mailbox
    between :meth:`start` and :meth:`stop`; a stack's reflex thread is the writer in between.

    The command is proportional to the pose error from PX4's newest pose sample, in the stack's
    frame, limited per :class:`FerryConfig`, and turned into the heading frame the adapter takes.

    Args:
        adapter: the session's adapter.
        clock: the stack's clock.
        cfg: gains, limits and the arrival test.
        period_us: the writing period (the reflex tick ``delta_b``).
        on_start: called by the writing thread before its loop (phase D: where it runs).
    """

    def __init__(
        self,
        adapter: PX4SITLPlantAdapter,
        clock: SystemMonotonicClock,
        cfg: FerryConfig,
        *,
        period_us: int = 10_000,
        on_start: Callable[[], None] | None = None,
    ) -> None:
        if period_us <= 0:
            raise ValueError("period_us must be positive")
        self._on_start = on_start
        self._adapter = adapter
        self._clock = clock
        self._cfg = cfg
        self._period_us = period_us
        self._target: Pose4 = (0.0, 0.0, 1.5, 0.0)
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.settled_since_us: int | None = None
        self.writes = 0
        self.last_write_us: int | None = None
        self.errors: list[str] = []

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def target(self) -> Pose4:
        return self._target

    def start(self, target: Pose4) -> None:
        """Start writing towards ``target`` ``(x, y, z, yaw)`` [m, rad] (stack frame)."""
        if self.running:
            raise RuntimeError("the hold writer is already running")
        self._target = tuple(float(v) for v in target)  # type: ignore[assignment]
        self.settled_since_us = None
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="hold-writer", daemon=True)
        self._thread.start()

    def retarget(self, target: Pose4) -> None:
        self._target = tuple(float(v) for v in target)  # type: ignore[assignment]
        self.settled_since_us = None

    def stop(self) -> None:
        """Stop writing and hand the command mailbox to the next writer's thread."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._thread = None
        self._adapter.ports.commands.release_writer()

    def settled(self, now_us: int) -> bool:
        since = self.settled_since_us
        return since is not None and now_us - since >= round(self._cfg.settle_s * 1e6)

    def wait_settled(self, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.settled(self._clock.now_us()):
                return True
            time.sleep(0.02)
        return self.settled(self._clock.now_us())

    def command(self, position: F64, yaw: float, target: Pose4) -> F64:
        """The heading-frame command ``(v_x, v_y, v_z, yaw_rate)`` towards ``target``."""
        cfg = self._cfg
        error = np.asarray(target[:3], dtype=np.float64) - np.asarray(position, dtype=np.float64)
        horizontal = cfg.gain_per_s * error[:2]
        speed = float(np.hypot(horizontal[0], horizontal[1]))
        if speed > cfg.max_speed_mps:
            horizontal *= cfg.max_speed_mps / speed
        climb = float(np.clip(cfg.gain_per_s * error[2], -cfg.max_climb_mps, cfg.max_climb_mps))
        turn = wrap_angle(target[3] - yaw)
        rate = float(
            np.clip(cfg.yaw_gain_per_s * turn, -cfg.max_yaw_rate_rps, cfg.max_yaw_rate_rps)
        )
        c, s = math.cos(yaw), math.sin(yaw)
        return np.array(
            [
                c * horizontal[0] + s * horizontal[1],
                -s * horizontal[0] + c * horizontal[1],
                climb,
                rate,
            ]
        )

    def _run(self) -> None:
        adapter, clock, cfg = self._adapter, self._clock, self._cfg
        due = clock.now_us()
        try:
            if self._on_start is not None:
                self._on_start()
            while not self._stop.is_set():
                now = clock.now_us()
                observation = adapter.shield_observation()  # also the yaw the command turns with
                pose = observation.pose
                target = self._target
                adapter.write(self.command(pose.position_m, pose.yaw_rad, target), now)
                self.writes += 1
                self.last_write_us = now
                telemetry = adapter.ports.telemetry.read()
                speed = (
                    math.inf
                    if telemetry is None
                    else float(np.linalg.norm(np.asarray(telemetry.velocity_enu)))
                )
                error = np.asarray(target[:3]) - np.asarray(pose.position_m)
                at = (
                    telemetry is not None
                    and float(np.abs(error).max()) <= cfg.arrival_m
                    and abs(wrap_angle(target[3] - pose.yaw_rad)) <= cfg.arrival_yaw_rad
                    and speed <= cfg.arrival_speed_mps
                )
                if not at:
                    self.settled_since_us = None
                elif self.settled_since_us is None:
                    self.settled_since_us = now
                due += self._period_us
                wait = due - clock.now_us()
                if wait > 0:
                    self._stop.wait(wait / 1e6)
                else:
                    due = clock.now_us()
        except Exception as exc:  # the link then sees stale commands and hovers: report it
            self.errors.append(f"{type(exc).__name__}: {exc}")


# -- simulators ------------------------------------------------------------------------------------


class Simulator(Protocol):
    """One simulator instance: PX4 behind MAVLink and the camera bridge behind a socket."""

    #: Whether :meth:`start` after :meth:`stop` brings up a fresh simulator.
    restartable: bool

    @property
    def connection(self) -> str:
        """The link's MAVLink connection (valid after :meth:`start`)."""
        ...

    @property
    def camera_socket(self) -> str: ...

    def start(self, world: Path) -> None:
        """Start the simulator with ``world`` (a generated world's directory)."""
        ...

    def stop(self) -> None: ...

    def describe(self) -> dict[str, Any]: ...


class ScriptSimulator:
    """A simulator that ``scripts/sitl_sim.sh`` starts and stops (Gazebo with headless
    rendering, the camera bridge, PX4 bound to the world's x500).

    Args:
        cfg: the plant's settings (script, PX4, ``SIM_DIR``, ``GZ_PYTHON``, timeouts).
        instance: the simulator instance.
    """

    restartable = True

    def __init__(self, cfg: GazeboPlantConfig, instance: int) -> None:
        self._cfg = cfg
        self.instance = int(instance)
        self.log: list[str] = []

    @property
    def connection(self) -> str:
        return f"udpin:0.0.0.0:{14540 + self.instance}"

    @property
    def camera_socket(self) -> str:
        return str(self._cfg.sim_root() / str(self.instance) / "camera.sock")

    def _env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["PX4"] = str(self._cfg.px4_dir())
        env["SIM_DIR"] = str(self._cfg.sim_root())
        if self._cfg.gz_python:
            env["GZ_PYTHON"] = self._cfg.gz_python
        tuning = interpreter.current()
        if tuning is not None and tuning.layout is not None:
            env["SIM_CPUS"] = tuning.layout.shared_list  # off the reserved CPUs (phase D)
        else:
            env.pop("SIM_CPUS", None)
        return env

    def _run(self, *args: str, timeout_s: float) -> subprocess.CompletedProcess[str]:
        command = [str(self._cfg.script()), *args, "-i", str(self.instance)]
        try:
            done = subprocess.run(
                command,
                env=self._env(),
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise SessionError(f"{' '.join(command)}: no answer in {timeout_s:.0f} s") from exc
        self.log.append((done.stdout + done.stderr).strip()[-2000:])
        return done

    def start(self, world: Path) -> None:
        done = self._run(
            "start", "-w", str(world / "world.sdf"), timeout_s=self._cfg.start_timeout_s
        )
        if done.returncode != 0:
            tail = " | ".join((done.stdout + done.stderr).strip().splitlines()[-4:])
            raise SessionError(f"sitl_sim.sh start -i {self.instance} failed: {tail}")

    def stop(self) -> None:
        self._run("stop", timeout_s=60.0)

    def describe(self) -> dict[str, Any]:
        return {"simulator": "script", "instance": self.instance, "script": str(self._cfg.script())}


class FakeSimulator:
    """The fake PX4 and its camera bridge in a process of their own
    (:func:`~brain_vpa.drivers.fake_gz_bridge.serve_fake_simulator`): a dry run of a session
    without PX4 or Gazebo. The link connects with ``udpout`` to the fake's UDP port.

    Args:
        instance: the simulator instance (names its socket).
        socket_dir: where its socket lives (default: a temporary directory).
        vehicle: :class:`~brain_vpa.embodiments.px4.fake.FakePx4Config` fields.
    """

    restartable = True

    def __init__(
        self,
        instance: int = 0,
        *,
        socket_dir: Path | None = None,
        vehicle: dict[str, Any] | None = None,
    ) -> None:
        self.instance = int(instance)
        self._dir = Path(socket_dir) if socket_dir is not None else Path(tempfile.mkdtemp())
        self._vehicle = dict(vehicle or {})
        self._process: Any = None
        self._conn: Any = None
        self._port: int | None = None

    @property
    def connection(self) -> str:
        if self._port is None:
            raise RuntimeError("the fake simulator has not been started")
        return f"udpout:127.0.0.1:{self._port}"

    @property
    def camera_socket(self) -> str:
        return str(self._dir / f"fake-{self.instance}.sock")

    def start(self, world: Path) -> None:
        from ..drivers.fake_gz_bridge import serve_fake_simulator

        scene = None
        manifest = world / "world.json"
        if manifest.is_file():
            scene = json.loads(manifest.read_text(encoding="utf-8")).get("scene")
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe(duplex=True)
        process = context.Process(
            target=serve_fake_simulator,
            args=(child, self.camera_socket),
            kwargs={"scene": scene, "vehicle": self._vehicle},
            name=f"fake-simulator-{self.instance}",
            daemon=True,
        )
        process.start()
        child.close()
        try:
            if not parent.poll(120.0):
                raise SessionError("the fake simulator did not start in 120 s")
            message = parent.recv()
        except (EOFError, OSError) as exc:
            raise SessionError(f"the fake simulator exited at its start: {exc!r}") from exc
        except SessionError:
            process.kill()
            raise
        self._process, self._conn, self._port = process, parent, int(message[1])

    def stop(self) -> None:
        process, conn = self._process, self._conn
        self._process = self._conn = None
        self._port = None
        if conn is not None:
            with contextlib.suppress(OSError, ValueError):
                conn.send(("stop",))
        if process is not None:
            process.join(timeout=5.0)
            if process.is_alive():
                process.kill()
                process.join(timeout=5.0)
        if conn is not None:
            conn.close()

    def describe(self) -> dict[str, Any]:
        return {"simulator": "fake", "instance": self.instance}


class AttachedSimulator:
    """A simulator someone else started (``brain-vpa-sitl --record`` on a running world); it is
    neither started nor stopped here, and cannot be restarted."""

    restartable = False

    def __init__(self, connection: str, camera_socket: str) -> None:
        self._connection = connection
        self._socket = camera_socket

    @property
    def connection(self) -> str:
        return self._connection

    @property
    def camera_socket(self) -> str:
        return self._socket

    def start(self, world: Path) -> None:
        return

    def stop(self) -> None:
        return

    def describe(self) -> dict[str, Any]:
        return {"simulator": "attached", "connection": self._connection}


def make_simulator(cfg: GazeboPlantConfig, worker: int = 0) -> Simulator:
    """The simulator of worker ``worker`` (instance ``cfg.instance + worker``)."""
    instance = cfg.instance + worker
    if cfg.simulator == "fake":
        return FakeSimulator(instance)
    if cfg.simulator == "attached":
        if worker:
            raise ValueError("an attached simulator serves one worker")
        assert cfg.connection is not None and cfg.camera_socket is not None
        return AttachedSimulator(cfg.connection, cfg.camera_socket)
    return ScriptSimulator(cfg, instance)


# -- worlds ----------------------------------------------------------------------------------------


def gazebo_scene(scenario: Scenario, *, cylinders: bool = True) -> GazeboScene:
    """The Gazebo scene of ``scenario`` (its cylinders, start and texture seed)."""
    obstacles = scenario.obstacles_xy if cylinders else scenario.obstacles_xy[:0]
    return GazeboScene(
        seed=scenario.seed,
        obstacles_xy=tuple((float(x), float(y)) for x, y in obstacles),
        obstacle_radius_m=scenario.obstacle_radius_m,
        start_xy=scenario.start_xy,
        start_yaw_rad=scenario.start_yaw_rad,
    )


class WorldCache:
    """Generated Gazebo worlds of scenarios, one directory per seed under ``root``
    (``open-<seed>`` without cylinders), written once and reused while they match.

    With ``px4`` the worlds are complete (``brain-vpa-gz-world``'s files, from PX4's world
    template and x500); without it only ``world.json`` is written, which is all the fake
    simulator reads. A world is written into a temporary directory and renamed into place, so
    processes that share the cache never see half a world.
    """

    def __init__(
        self, root: Path, px4: Path | None, *, given: dict[int, Path] | None = None
    ) -> None:
        self.root = Path(root)
        self.px4 = None if px4 is None else Path(px4)
        #: Worlds written elsewhere, by seed (``brain-vpa-sitl --record`` flies a given world).
        self.given = {int(k): Path(v) for k, v in (given or {}).items()}
        self.written = 0

    def world(self, scenario: Scenario, *, cylinders: bool = True) -> Path:
        if cylinders and scenario.seed in self.given:
            return self.given[scenario.seed]
        scene = gazebo_scene(scenario, cylinders=cylinders)
        mission = scenario.to_json()
        mission["renderer"] = GAZEBO_RENDERER
        mission["obstacles_xy"] = [list(xy) for xy in scene.obstacles_xy]
        name = str(scenario.seed) if cylinders else f"open-{scenario.seed}"
        target = self.root / name
        if self._matches(target, scene):
            return target
        self.root.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=self.root))
        try:
            if self.px4 is None:
                manifest = {
                    "format": WORLD_FORMAT,
                    "renderer": GAZEBO_RENDERER,
                    "scene": scene.to_json(),
                    "mission": mission,
                }
                (staging / "world.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
            else:
                gz = self.px4 / "Tools" / "simulation" / "gz"
                write_world(
                    scene,
                    staging,
                    px4_models=gz / "models",
                    template=gz / "worlds" / "default.sdf",
                    mission=mission,
                )
            if target.exists():
                if self._matches(target, scene):  # another process wrote it meanwhile
                    return target
                stale = self.root / f".stale-{name}-{os.getpid()}-{time.monotonic_ns()}"
                with contextlib.suppress(OSError):
                    target.rename(stale)
                    shutil.rmtree(stale, ignore_errors=True)
            try:
                staging.rename(target)
                self.written += 1
            except OSError:
                if not self._matches(target, scene):
                    raise
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        return target

    def base(self, scenario: Scenario) -> Path:
        """The world a simulator starts with: ``scenario``'s ground and skyline."""
        return self.world(scenario, cylinders=False)

    def _matches(self, target: Path, scene: GazeboScene) -> bool:
        manifest = target / "world.json"
        if not manifest.is_file():
            return False
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if data.get("format") != WORLD_FORMAT:  # written by an older generator
            return False
        if data.get("scene") != json.loads(json.dumps(scene.to_json())):
            return False
        return self.px4 is None or (target / "world.sdf").is_file()


# -- the mission's stack -------------------------------------------------------------------------


def gazebo_goal_oracle(
    models: SubcorticalModels, receiver: GazeboCameraReceiver, *, timeout_s: float = 20.0
) -> GoalOracle:
    """Goal latents from Gazebo (``RuntimeOptions.goal = "oracle"``): the encoded view of the
    probe camera placed at each milestone's waypoint pose, as the vehicle's camera would see it
    on arrival (level, ``base_link`` at the waypoint; the probe does not see the vehicle). It is
    called on the cortex's thread; a frame that does not come raises, which the process cortex
    counts as a plan error."""

    def oracle(request: PlanRequest, milestone: MilestoneSpec) -> F64:
        if milestone.waypoint is None:
            raise ValueError("the goal oracle needs a waypoint for every milestone")
        w = np.asarray(milestone.waypoint, dtype=np.float64).reshape(-1)
        yaw = float(w[3]) if w.shape[0] > 3 else 0.0
        reply = receiver.request(
            "render_probe",
            timeout_s=timeout_s,
            position=[float(w[0]), float(w[1]), float(w[2]) - GROUND_Z_M],
            orientation=[math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)],
        )
        frame = reply.get("frame")
        if not reply.get("ok") or frame is None:
            raise RuntimeError(f"render_probe: {reply.get('error', 'no frame')}")
        with torch.no_grad():
            z, _ = models.encode(to_models(models, np.ascontiguousarray(frame.views)[None]))
        latent: F64 = z[0].double().cpu().numpy()
        return latent

    return oracle


def realtime_mission_stack(
    cfg: StackConfig,
    adapter: PX4SITLPlantAdapter,
    scenario: Scenario,
    *,
    models: SubcorticalModels,
    options: RuntimeOptions,
    clock: SystemMonotonicClock,
    support: LatentSupport | None = None,
    ood: OodMonitor | None = None,
    oracle: GoalOracle | None = None,
    device: DeviceProfile = ORIN_NANO_SUPER_8GB,
    base_latency_us: int = 100_000,
    planner_path: str | None = None,
    planner_kwargs: Mapping[str, Any] | None = None,
) -> Stack:
    """The stack of one real-time mission on ``adapter``: the arm's options as
    :func:`~brain_vpa.eval.missions.mission_stack` applies them, and a process cortex
    (``stack.cortex``; not started) that plans the scenario's waypoints with the arm's
    precondition, composes goals with ``P_down`` (or ``oracle`` on the oracle route) and waits
    out the deliberation time of the lockstep cortex (``base_latency_us`` plus the tokens over
    the governor's pass budget). Real-time missions answer every interrupt (A1.surprise).

    ``planner_path`` (``"module:callable"``) and ``planner_kwargs`` replace that planner (a VLM
    on a double, Milestone 17): its worker builds it with the kwargs, the service gives it the
    snapshot and the frames it declares it needs, and its plans take the time they take (no
    modelled deliberation)."""
    if options.cortex != "surprise":
        raise ValueError(
            f"real-time missions answer every interrupt (cortex 'surprise'), not {options.cortex!r}"
        )
    if options.goal == "oracle" and oracle is None:
        raise ValueError("the oracle goal route needs an oracle (gazebo_goal_oracle)")
    warm_up(cfg, models)
    stack = mission_base_stack(
        cfg,
        adapter,
        models=models,
        options=options,
        clock=clock,
        support=support,
        ood=ood,
        device=device,
    )
    factory = None if planner_path is None else resolve(planner_path)
    service = cortex_service(
        stack,
        instruction=scenario.instruction,
        support=support if options.goal_support == "retrieval" else None,
        oracle=oracle if options.goal == "oracle" else None,
        task=mission_task(scenario),
        frames=factory is not None and requires_frames(factory),
        require_snapshot=factory is not None and requires_snapshot(factory),
    )
    if planner_path is None:
        path = "brain_vpa.cortex.planner:mission_planner"
        kwargs: dict[str, Any] = {
            "waypoints": [list(w) for w in scenario.waypoints],
            "min_free_range_m": cfg.bus.min_free_range_m,
            "precondition": mission_precondition(options, stack.spec.d_state),
        }
        deliberation: Deliberation | None = Deliberation(
            stack.ports.settings if stack.governor is not None else None,
            base_latency_us=base_latency_us,
        )
    else:
        path, kwargs, deliberation = planner_path, dict(planner_kwargs or {}), None
    stack.cortex = ProcessCortexLink(
        service,
        clock.now_us,
        planner_path=path,
        planner_kwargs=kwargs,
        encoder_kwargs={"dim": stack.spec.d_text},
        deliberation=deliberation,
    )
    return stack


_WARMED: weakref.WeakSet[SubcorticalModels] = weakref.WeakSet()


def exercise_models(models: SubcorticalModels) -> int:
    """Every shape of the fast loop's model calls once, on the models' device: ``encode``, and
    ``act`` through the selector and with a forced primitive at each solver step count (1, 2)
    and each number of forward heads (1 to ``N_e``) the governor can choose. A GPU loads a
    kernel when it is first used (E0), and the lockstep warm-up's few decisions need not reach
    ``act`` at all (random weights hold). Returns the ``act`` calls made."""
    spec = models.spec
    first = next(models.parameters())
    device, dtype = first.device, first.dtype

    def zeros(*shape: int) -> torch.Tensor:
        return torch.zeros(*shape, device=device, dtype=dtype)

    calls = 0
    with torch.no_grad():
        z, _ = models.encode(zeros(1, spec.n_views, *spec.obs_shape))
        enabled = torch.ones(models.n_primitives, dtype=torch.bool, device=device)
        feature = zeros(1, spec.d_goal_feature) if spec.d_goal_feature else None
        for steps in (1, 2):
            for heads in range(1, spec.n_ensemble + 1):
                for forced in (None, 0):
                    models.act(
                        z,
                        z,
                        zeros(1, spec.d_text),
                        zeros(1, spec.d_state),
                        zeros(1, spec.d_action),
                        zeros(1, spec.horizon_knots, spec.d_action),
                        enabled=enabled,
                        goal_feature=feature,
                        euler_steps=steps,
                        n_active=heads,
                        forced_u=forced,
                    )
                    calls += 1
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return calls


def warm_up(cfg: StackConfig, models: SubcorticalModels, *, decisions: int = 10) -> bool:
    """Run the fast loop's code paths once, in lockstep on the mock plant, and every shape of
    its model calls (:func:`exercise_models`), so that the first real-time mission of a process
    does not pay for its first inference (torch's first calls took 1.8 s on the first decision
    here, 90 missed decisions; a GPU's kernels load on first use). Once per models object;
    returns whether it ran. Then, with the ``freeze`` and ``flight`` modes of the process's
    garbage collector, what is alive is frozen, once (:meth:`ProcessTuning.after_warm_up`)."""
    ran = False
    if models not in _WARMED:
        scenario = make_scenario(0)
        stack = mission_stack(cfg, mock_plant(models.spec, scenario), scenario, models=models)
        stack.lockstep().run(decisions * stack.schedule.n_d)
        del stack
        exercise_models(models)
        _WARMED.add(models)
        ran = True
    tuning = interpreter.current()
    if tuning is not None:
        tuning.after_warm_up()
    return ran


def inject_decision_stall(stack: Stack, *, at_decision: int, stall_us: int) -> None:
    """Fault injection: the fast loop's ``at_decision``-th decision (counted from 1) takes
    ``stall_us`` longer, as a pause of the interpreter or the accelerator would stop the
    decision thread. A flight with it is timing-invalid (phase C's test)."""
    if at_decision < 1 or stall_us <= 0:
        raise ValueError("at_decision must be >= 1 and stall_us positive")
    fast = stack.fast
    original = fast.decide
    count = [0]

    def decide(*args: Any, **kwargs: Any) -> Any:
        count[0] += 1
        if count[0] == at_decision:
            time.sleep(stall_us / 1e6)
        return original(*args, **kwargs)

    fast.decide = decide  # type: ignore[method-assign]


# -- the session -----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, eq=False)
class RealtimeFlight:
    """One real-time mission.

    Attributes:
        result: the outcome, as :func:`~brain_vpa.eval.missions.fly` reports it.
        log: what the recorder recorded, if one was attached.
        timing: the flight's timing record (:func:`timing_record`).
        valid: whether the timing passed the gates; ``reasons`` says why not.
        min_clearance_m: the true pose's least horizontal distance to a cylinder's surface [m].
        contact: the vehicle touched a cylinder (it was within its reach).
        restarted: the simulator was restarted after the flight (a contact, or a link that
            could not go on).
        notes: what else happened (the runtime stopped early, the true pose went missing).
        stack: the stack that flew (for the evaluation's metrics).
        shield: what the shield read (``points``: ``"known"`` or ``"depth"``) and the depth
            shadow's summary of the flight (``shadow``: frames, comparisons with the known map,
            unseen obstacles, the points handed to the shield; None without the shadow).
    """

    result: MissionResult
    log: RunLog | None
    timing: dict[str, Any]
    valid: bool
    reasons: tuple[str, ...]
    min_clearance_m: float
    contact: bool
    restarted: bool
    notes: tuple[str, ...] = ()
    stack: Stack | None = None
    shield: dict[str, Any] | None = None

    def record(self) -> dict[str, Any]:
        """JSON-ready summary for shard sidecars and reports."""
        return {
            "timing_valid": self.valid,
            "timing_reasons": list(self.reasons),
            "timing": self.timing,
            "min_clearance_m": None
            if not math.isfinite(self.min_clearance_m)
            else round(self.min_clearance_m, 4),
            "contact": self.contact,
            "restarted": self.restarted,
            "notes": list(self.notes),
            "shield": self.shield,
        }


class RealtimeSession:
    """One simulator flown mission after mission (see the module docstring).

    The process flies with the plant's ``realtime`` settings from the first :meth:`open` to
    :meth:`close` (:func:`brain_vpa.runtime.interpreter.acquire`): its threads start where the
    settings place them, the reflex thread, the hold writer and the MAVLink I/O thread on the
    reserved CPU of the simulator's instance.

    Args:
        spec: the stack's interface.
        plant: the plant's settings.
        simulator: the simulator.
        worlds: where scenarios' worlds come from.
        camera: the vehicle's camera (the generated worlds').
        worker: the worker's index (its simulator instance is ``plant.instance + worker``).
    """

    def __init__(
        self,
        spec: InterfaceSpec,
        plant: GazeboPlantConfig,
        simulator: Simulator,
        worlds: WorldCache,
        *,
        camera: GazeboCamera | None = None,
        worker: int = 0,
    ) -> None:
        self.spec = spec
        self.plant = plant
        self.slot = plant.instance + int(worker)
        self._tuning: ProcessTuning | None = None
        self.simulator = simulator
        self.worlds = worlds
        self.camera = camera if camera is not None else GazeboCamera()
        self.clock = SystemMonotonicClock()
        self.sitl = plant.load_sitl()
        self.restarts: list[str] = []
        self.flights = 0
        self._open = False
        self._scenery: str | None = None
        self._base: Path | None = None
        self._perception: GazeboPerception | None = None
        self._adapter: PX4SITLPlantAdapter | None = None
        self._link: Px4Link | None = None
        self._driver: MavlinkUdpDriver | None = None
        self._receiver: GazeboCameraReceiver | None = None
        self._hold: HoldWriter | None = None
        self.io_timing = TimingRecorder()

    # -- what a mission's stack is built on ----------------------------------------------------
    @property
    def adapter(self) -> PX4SITLPlantAdapter:
        if self._adapter is None:
            raise RuntimeError("the session is not open")
        return self._adapter

    @property
    def receiver(self) -> GazeboCameraReceiver:
        if self._receiver is None:
            raise RuntimeError("the session is not open")
        return self._receiver

    @property
    def link(self) -> Px4Link:
        if self._link is None:
            raise RuntimeError("the session is not open")
        return self._link

    @property
    def hold(self) -> HoldWriter:
        if self._hold is None:
            raise RuntimeError("the session is not open")
        return self._hold

    @property
    def tuning(self) -> ProcessTuning:
        """The process's interpreter settings while the session is in use."""
        if self._tuning is None:
            raise RuntimeError("the session has not been opened")
        return self._tuning

    @property
    def is_open(self) -> bool:
        return self._open

    @property
    def link_state(self) -> LinkState | None:
        """The link's state (also after :meth:`close`), None before the first open."""
        return None if self._link is None else self._link.state

    # -- lifecycle -----------------------------------------------------------------------------
    def _altitude(self) -> float:
        return float(self.sitl.link.takeoff_altitude_m)

    def _build_io(self) -> None:
        cam = self.camera
        perception_cfg = PerceptionConfig(
            source="gazebo",
            renderer=GAZEBO_RENDERER,
            obstacles_xy=(),
            fov_rad=cam.hfov_rad,
            depth_range_m=cam.depth_far_m,
            shield_points=self.plant.shield_points,
        )
        sitl = dataclasses.replace(
            self.sitl,
            link=dataclasses.replace(self.sitl.link, connection=self.simulator.connection),
            perception=perception_cfg,
        )
        perception = GazeboPerception(self.spec, perception_cfg)
        adapter = PX4SITLPlantAdapter(self.spec, perception)
        link = Px4Link(sitl, adapter.ports)
        tuning, slot = self.tuning, self.slot

        def started(role: str) -> Callable[[], None]:
            return lambda: tuning.thread_started(role, slot)

        driver = MavlinkUdpDriver(
            link,
            sitl.link.connection,
            self.clock.now_us,
            poll_period_us=sitl.link.poll_period_us,
            on_start=started("io"),
        )
        _, height, width = self.spec.obs_shape
        pinhole = PinholeCamera(width, height, cam.hfov_rad, cam.near_m, cam.depth_far_m)

        def pose_at(t_us: int) -> tuple[F64, F64] | None:
            sample = adapter.sample_at(t_us)
            if sample is None:
                return None
            return np.asarray(sample.position_enu), np.asarray(sample.attitude)

        self.io_timing = TimingRecorder()
        every = self.plant.realtime.shadow_every
        receiver = GazeboCameraReceiver(
            self.simulator.camera_socket,
            perception,
            clock=self.clock,
            camera=pinhole,
            n_views=self.spec.n_views,
            timing=self.io_timing,
            pose_at=pose_at,
            shadow=None if every == 0 else DepthShadow(pinhole, perception.clearance_m),
            shadow_every=max(1, every),
            on_start=started("camera"),
        )
        self._perception, self._adapter, self._link = perception, adapter, link
        self._driver, self._receiver = driver, receiver
        self._hold = HoldWriter(
            adapter, self.clock, self.plant.ferry, period_us=10_000, on_start=started("hold")
        )

    def open(self, scenario: Scenario) -> None:
        """Start the simulator in ``scenario``'s open world, connect, arm, climb and hold at
        the start."""
        if self._open:
            return
        if self._tuning is None:
            self._tuning = interpreter.acquire(self.plant.realtime)
        self._base = self.worlds.base(scenario)
        self.simulator.start(self._base)
        try:
            self._build_io()
            assert self._driver is not None and self._receiver is not None
            self._driver.start()
            self._receiver.start()
            adapter = self.adapter
            if not _until(
                lambda: (
                    adapter.ports.telemetry.read() is not None
                    and self.link.state is not LinkState.WAITING
                ),
                60.0,
            ):
                raise SessionError(f"no telemetry from PX4 on {self.simulator.connection}")
            if not self.receiver.wait_for_frames(1, 60.0):
                raise SessionError(f"no camera frames on {self.simulator.camera_socket}")
            start = (*scenario.start_xy, self._altitude(), scenario.start_yaw_rad)
            self.hold.start(start)  # ignored until ACTIVE, then held
            adapter.engage()
            if not _until(
                lambda: self.link.state is LinkState.ACTIVE or self.link.state in _DONE,
                self.plant.engage_timeout_s,
            ):
                raise SessionError(f"the link did not become active: {self.link.reason}")
            if self.link.state is not LinkState.ACTIVE:
                raise SessionError(f"not flying: {self.link.state.value}: {self.link.reason}")
        except BaseException:
            self._teardown()
            raise
        self._scenery = "base"
        self._open = True

    def _teardown(self) -> None:
        if self._hold is not None and self._hold.running:
            self._hold.stop()
        if self._receiver is not None:
            self._receiver.stop()
        if self._driver is not None:
            self._driver.stop()
        self.simulator.stop()
        self._open = False
        self._scenery = None

    def close(self, *, land: bool = True) -> None:
        """Land (if flying), stop the simulator, and give the process's settings back."""
        if self._link is not None and land and self._link.state in _FLYING:
            self.adapter.request_fallback(Fallback.LAND)
            _until(lambda: self.link.state in _DONE, self.plant.land_timeout_s)
        self._teardown()
        if self._tuning is not None:
            interpreter.release(self._tuning)
            self._tuning = None

    def restart(self, reason: str, scenario: Scenario) -> None:
        """Stop the simulator without landing and bring it up again (a contact)."""
        if not self.simulator.restartable:
            raise SessionError(f"{reason}; this simulator cannot be restarted")
        self.restarts.append(reason)
        self._teardown()
        self.open(scenario)

    # -- missions ------------------------------------------------------------------------------
    def _swap(self, **fields: Any) -> dict[str, Any]:
        return self.receiver.request("swap_scenery", timeout_s=30.0, **fields)

    def ensure_open(self, scenario: Scenario) -> None:
        """Open the session (in ``scenario``'s open world) if it is not open, and bring up a
        fresh simulator if the link no longer flies."""
        if not self._open:
            self.open(scenario)
        elif self.link.state is not LinkState.ACTIVE:
            self.restart(f"link {self.link.state.value}: {self.link.reason}", scenario)

    def prepare(self, scenario: Scenario) -> list[str]:
        """Bring the vehicle to ``scenario``'s start in an empty world, then show the scenario's
        world and set its known map (the session must be open and flying:
        :meth:`ensure_open`)."""
        notes: list[str] = []
        if not self._open or self.link.state is not LinkState.ACTIVE:
            state = self.link.state.value if self._link is not None else "closed"
            raise SessionError(f"the session cannot prepare a mission: link {state}")
        world = self.worlds.world(scenario)
        if self._scenery is not None:
            reply = self._swap(remove="scenery", sdf_filename=None)
            if not reply.get("ok"):
                notes.append(f"scenery not removed: {reply.get('error', reply)}")
            self._scenery = None
        hold = self.hold
        if not hold.running:
            raise SessionError("the hold writer is not running")
        hold.retarget((*scenario.start_xy, self._altitude(), scenario.start_yaw_rad))
        if not hold.wait_settled(self.plant.ferry.timeout_s):
            raise SessionError(f"the ferry did not reach the start of world {scenario.seed}")
        assert self._perception is not None
        self._perception.set_map(scenario.obstacles_xy, scenario.obstacle_radius_m)
        self.receiver.reset_shadow()
        scene = gazebo_scene(scenario).to_json()
        reply = self._swap(
            remove=None,
            name="scenery",
            sdf_filename=str((world / "models" / "brain_vpa_scenery" / "model.sdf").resolve()),
            scene=scene,
        )
        if not reply.get("ok"):
            raise SessionError(f"swap_scenery for world {scenario.seed}: {reply}")
        self._scenery = str(scenario.seed)
        frames = self.receiver.counts["frames_published"]
        self.receiver.wait_for_frames(frames + self.plant.frames_after_swap, 10.0)
        return notes

    def fly_mission(
        self,
        scenario: Scenario,
        mission: MissionConfig,
        build: Callable[[], tuple[Stack, RunRecorder | None]],
    ) -> RealtimeFlight:
        """One mission end to end: open (or restart) the simulator if needed, build the
        mission's stack with ``build`` (on :attr:`adapter`, its recorder attached) and start its
        cortex worker, which then starts while the vehicle is ferried (:meth:`prepare`), and
        fly it (:meth:`fly`). A failed preparation restarts the simulator and tries once more
        with a new stack."""
        for attempt in (0, 1):
            self.ensure_open(scenario)
            stack, recorder = build()
            cortex = stack.cortex
            if not isinstance(cortex, ProcessCortexLink):
                raise TypeError("a real-time mission's stack needs a process cortex")
            cortex.start()
            try:
                self.prepare(scenario)
            except SessionError as exc:
                cortex.stop()
                stack.executor.release_actuator()
                if attempt or not self.simulator.restartable:
                    raise
                self.restart(f"prepare failed: {exc}", scenario)
                continue
            return self.fly(stack, scenario, mission, recorder=recorder)
        raise AssertionError("unreachable")

    def fly(
        self,
        stack: Stack,
        scenario: Scenario,
        mission: MissionConfig,
        *,
        recorder: RunRecorder | None = None,
    ) -> RealtimeFlight:
        """Fly one mission on ``stack`` (built on :attr:`adapter`, after :meth:`prepare`); its
        cortex worker is started here if it is not running, and the hand-over waits until the
        worker answers (it takes seconds to start: the D-bus link would be silent)."""
        cortex = stack.cortex
        if not isinstance(cortex, ProcessCortexLink):
            raise TypeError("a real-time mission's stack needs a process cortex")
        if stack.plant is not self._adapter:
            raise ValueError("the stack is not built on this session's adapter")
        adapter, clock, receiver, link = self.adapter, self.clock, self.receiver, self.link
        hold, tuning, slot = self.hold, self.tuning, self.slot
        assert self._driver is not None
        driver = self._driver
        timing = TimingRecorder()
        runner = stack.threaded(
            timing=timing, on_thread_start=lambda name: tuning.thread_started(name, slot)
        )
        notes: list[str] = []
        if not cortex.started:
            cortex.start()
        if not cortex.wait_heard(60.0):
            notes.append("the cortex worker did not answer in 60 s")
        link_before = link.timing()
        camera_before = self.io_timing.snapshots()
        io_before = driver.timing()
        sim_before = receiver.sim_clock.latest()
        window_ns = [0, 0]  # the flight on time.monotonic_ns, for the collector's pauses
        errors: list[BaseException] = []
        budget = mission.duration_s + mission.tail_s + 15.0

        def run() -> None:
            try:
                runner.run(budget)
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=run, name="mission-runner", daemon=True)
        # 'flight': no automatic collection while the stack flies (hand-over to hand-over).
        with tuning.flight():
            window_ns[0] = time.monotonic_ns()
            load_before = _Load.now()
            hold.stop()  # the reflex thread writes from here on
            commands = adapter.ports.commands
            held = commands.read()  # the hold writer's last command
            t_start = clock.now_us()
            t_end = t_start
            thread.start()
            handover: dict[str, int | None] = {"in_us": None, "out_us": None}
            monitor = OutcomeMonitor(scenario, mission, reach_m=self.plant.reach_m, t0_us=t_start)
            events: list[dict[str, Any]] = []
            last_key: tuple[str, str] | None = None
            tail_end: int | None = None
            try:
                while True:
                    time.sleep(0.02)
                    now = clock.now_us()
                    if handover["in_us"] is None:
                        first = commands.read()
                        if first is not None and held is not None and first.seq != held.seq:
                            handover["in_us"] = first.t_us - held.t_us
                    status = adapter.status
                    key = (status.state.value, status.override.name)
                    if (
                        status.state is not LinkState.ACTIVE or status.override is not Fallback.NONE
                    ) and (key != last_key):
                        events.append(
                            {
                                "t_s": round((now - t_start) / 1e6, 3),
                                "state": key[0],
                                "override": key[1],
                                "reason": status.override_reason or status.reason,
                            }
                        )
                    last_key = key
                    truth, rx = receiver.latest_truth(), receiver.truth_rx_us
                    if truth is None or rx is None or now - rx > 1_000_000:
                        notes.append("no true pose from the camera bridge for 1 s")
                        break
                    position, _ = truth_in_stack(truth[1], truth[2])
                    monitor.update(now, position[:2], terminal=stack.fast.terminal)
                    if monitor.outcome is not None and tail_end is None:
                        tail_end = now + round(mission.tail_s * 1e6)
                    if tail_end is not None and now >= tail_end:
                        break
                    if not thread.is_alive():
                        notes.append("the runtime stopped before the mission's end")
                        break
                    if status.state in _DONE:
                        notes.append(f"the link ended: {status.state.value}: {status.reason}")
                        break
            finally:
                t_end, window_ns[1] = clock.now_us(), time.monotonic_ns()
                load_after = _Load.now()
                runner.stop()
                # The commands go back to the hold writer as soon as the reflex thread is done,
                # where the vehicle is; the other tiers wind down meanwhile.
                runner.reflex_stopped.wait(timeout=5.0 if thread.is_alive() else 0.0)
                if runner.reflex_stopped.is_set() or not thread.is_alive():
                    stack.executor.release_actuator()
                telemetry = adapter.ports.telemetry.read()
                here: Pose4 = hold.target
                if telemetry is not None:
                    x, y, _ = telemetry.position_enu
                    here = (float(x), float(y), self._altitude(), float(telemetry.yaw_enu))
                last = commands.read()  # the reflex thread's last command
                commands.release_writer()
                if link.state is LinkState.ACTIVE:
                    hold.start(here)
                    if last is not None and _until(
                        lambda: (commands.read() or last).seq != last.seq, 1.0, 0.001
                    ):
                        after = commands.read()
                        assert after is not None
                        handover["out_us"] = after.t_us - last.t_us
                thread.join(timeout=10.0)
                cortex.stop()
        after_flight_us = tuning.collect()  # 'flight': the flight's garbage, the hold writer on
        log = recorder.finish() if recorder is not None else None
        if errors:
            notes.append(f"runtime error: {errors[0]!r}")
        self.flights += 1
        sim_after = receiver.sim_clock.latest()
        rtf: float | None = None
        if sim_before is not None and sim_after is not None and sim_after[1] > sim_before[1]:
            rtf = (sim_after[0] - sim_before[0]) / (sim_after[1] - sim_before[1])
        link_after = link.timing()
        camera_after = self.io_timing.snapshots()
        record = timing_record(
            runner,
            stack,
            runtime=timing.snapshots(),
            link={
                name: snap.since(link_before[name]) if name in link_before else snap
                for name, snap in link_after.items()
            },
            camera={
                name: snap.since(camera_before.get(name, HistogramSnapshot.empty(name)))
                for name, snap in camera_after.items()
            },
            real_time_factor=rtf,
            link_events=events,
            dropped=0 if log is None else log.dropped_decisions + log.dropped_ticks,
            io={name: snap.since(io_before[name]) for name, snap in driver.timing().items()},
        )
        record["handover_in_us"] = handover["in_us"]
        record["handover_out_us"] = handover["out_us"]
        # Milestone 17, phase C: every request to the cortex, its times and its verdict.
        record["cortex"] = cortex.report()
        origin = clock.origin_ns
        pauses = [
            ((start - origin) // 1_000, (end - origin) // 1_000, generation)
            for start, end, generation in tuning.monitor.between(*window_ns)
        ]
        record["long_gaps"] = long_gap_record(
            list(link.long_gaps),
            pauses,
            t0_us=t_start,
            t1_us=t_end,
            tick_us=stack.schedule.delta_b_us,
        )
        record["gc"] = gc_record(pauses, tuning=tuning, after_flight_us=after_flight_us)
        record["load"] = load_after.since(load_before)
        record["process"] = {
            **tuning.describe(),
            "torch_threads": torch.get_num_threads(),
            "slot": slot,
            "inference": inference_record(stack.models),
            "strays": tuning.strays(),
        }
        record["targets"] = timing_targets(
            record,
            self.plant.gates,
            delta_b_us=stack.schedule.delta_b_us,
            t_d_us=stack.schedule.t_d_us,
        )
        valid, reasons = timing_validity(
            record,
            self.plant.gates,
            delta_b_us=stack.schedule.delta_b_us,
            t_d_us=stack.schedule.t_d_us,
            ell_max_us=stack.buses.x.timing.ell_max_us,
            n_miss=stack.cfg.chunk.n_miss_required,
            command_timeout_us=self.sitl.link.command_timeout_us,
        )
        if notes:
            valid, reasons = False, (*reasons, *notes)
        outcome = monitor.outcome if monitor.outcome is not None else Outcome.TIMEOUT
        summary = RunSummary(
            ticks=runner.reflex_ticks,
            decisions=runner.decisions,
            complete=stack.fast.complete,
            terminal=stack.fast.terminal,
        )
        result = MissionResult(
            outcome,
            monitor.duration_s,
            monitor.completion_s,
            monitor.final_distance_m
            if math.isfinite(monitor.final_distance_m)
            else _goal_distance(receiver, scenario),
            runner.reflex_ticks,
            summary,
        )
        assert self._perception is not None
        shield = {
            "points": "depth" if self._perception.depth_shield else "known",
            "shadow": None if receiver.shadow is None else receiver.shadow.summary(),
        }
        restarted = False
        if monitor.contact or link.state is not LinkState.ACTIVE:
            reason = "contact" if monitor.contact else f"link {link.state.value}: {link.reason}"
            if self.simulator.restartable:
                self.restart(reason, scenario)
                restarted = True
            else:
                notes.append(f"{reason}; the attached simulator was not restarted")
        return RealtimeFlight(
            result=result,
            log=log,
            timing=record,
            valid=valid,
            reasons=tuple(reasons),
            min_clearance_m=monitor.min_clearance_m,
            contact=monitor.contact,
            restarted=restarted,
            notes=tuple(notes),
            stack=stack,
            shield=shield,
        )


def _goal_distance(receiver: GazeboCameraReceiver, scenario: Scenario) -> float:
    truth = receiver.latest_truth()
    if truth is None:
        return math.nan
    position, _ = truth_in_stack(truth[1], truth[2])
    return float(np.linalg.norm(position[:2] - scenario.goal[:2]))


def _until(condition: Callable[[], bool], timeout_s: float, period_s: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(period_s)
    return condition()
