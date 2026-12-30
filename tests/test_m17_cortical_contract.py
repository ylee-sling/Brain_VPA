# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 17, phase A: the cortical contract's types, the snapshot window and the anchoring.

Seeded tests with controls.

* The types: each field at its bounds; arrays copied and read-only, a frame kept by reference.
* Anchoring: an offset stated in a frame's heading frame and the waypoint it names are inverse
  to each other and equal to the embodiment's goal feature. Control: anchored at a later pose,
  the waypoint is displaced by what the vehicle travelled and turned.
* The window, in lockstep on a mock vehicle that follows a scripted path: every decision
  publishes its snapshot (equal to its decision trace); an interrupt's context is in the window
  when the interrupt reaches the I-bus, and a raise the refractory period suppresses leaves
  none; a keyframe names its snapshot; a snapshot that fails its validation is left out and
  counted, and the decision goes on.
* The cortex side: a request built ten decisions after the raise carries the raising decision's
  snapshot. Control: its own ``pose`` field, the two-mailbox read that Milestone 16's consumers
  keep, is the newest pose, 0.2 m and 0.1 rad further on.
* A flight with the window equals one without it, decision for decision.
"""

from __future__ import annotations

import ast
import dataclasses
import math
import pickle
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import torch
from conftest import SEED, rng_for

import brain_vpa.eval.missions as missions_module
from brain_vpa.app.assembly import Stack, build_stack, cortex_service
from brain_vpa.association.composer import GoalComposer
from brain_vpa.association.projectors import GoalProjector
from brain_vpa.basal_ganglia.escalation import EscalationLadder, LadderConfig, Level
from brain_vpa.config import BusConfig, ChunkConfig, StackConfig
from brain_vpa.contracts import (
    CORTICAL_CONTRACT_VERSION,
    MAX_INTERRUPT_CONTEXTS,
    AllostaticEnvelope,
    CortexSnapshot,
    GoalPacket,
    InterfaceSpec,
    InterruptCause,
    InterruptContext,
    InterruptPacket,
    PacketValidationError,
    ShieldConstraintSummary,
    SnapshotWindow,
    SpscRing,
    SubcorticalStatus,
    TaskSpec,
    anchor_waypoint,
    heading_offset,
)
from brain_vpa.contracts.buses import IBus, IBusSubscription
from brain_vpa.contracts.packets import EnergyThermalState, Keyframe
from brain_vpa.contracts.rules import PlanRequest
from brain_vpa.contracts.world import Observation, Pose, StepFlags
from brain_vpa.cortex.text import HashTextEncoder
from brain_vpa.embodiments.quadrotor import (
    MockQuadrotor,
    QuadrotorEmbodiment,
    planar_goal_features,
)
from brain_vpa.eval.dagger import BOOTSTRAP_RUNTIME, BOOTSTRAP_STACK
from brain_vpa.eval.expert import ExpertConfig, PrivilegedExpert
from brain_vpa.eval.missions import (
    MissionConfig,
    fly,
    goal_precondition,
    mission_stack,
    mock_plant,
    seeded_models,
)
from brain_vpa.eval.probe import MixingConfig, PerturbationConfig
from brain_vpa.eval.recorder import RunLog, RunRecorder
from brain_vpa.eval.registry import ARRIVAL_M, POSE_YAW_RAD, RuntimeOptions, apply_overrides
from brain_vpa.eval.runner import EvalConfig, episode_metrics
from brain_vpa.eval.scenarios import ScenarioConfig, make_scenario
from brain_vpa.models import ModelConfig
from brain_vpa.runtime.cortex_link import CortexService
from brain_vpa.runtime.fast_loop import DecisionReport, DecisionTrace, FastLoopConfig
from brain_vpa.verification.source_scan import blocking_constructs, fast_path_files, package_root

ENVELOPE = AllostaticEnvelope(
    energy_budget_j=2e4, theta_max_c=85.0, v_ref_mps=2.0, time_budget_us=60_000_000
)
#: The waypoint the scripted flights are sent to: 4 m ahead at flight altitude.
WAYPOINT = np.array([4.0, 0.0, 1.5, 0.0], dtype=np.float32)
#: No dispersion brake, no UNCERTAINTY and no LC-NE wake on untrained weights: the scripted
#: flights raise through the ladder's budgets only.
QUIET = {"attenuation.sigma_lo": 1.0e8, "attenuation.sigma_crit": 1.0e9}
INSTRUCTION = "fly to the waypoints"
#: (x [m], y [m], yaw [rad]) of the scripted vehicle at a time [us].
ScriptedPath = Callable[[int], tuple[float, float, float]]


def _drift(t_us: int) -> tuple[float, float, float]:
    """Sideways at 1 m/s while turning at 0.5 rad/s: away from the waypoint, so the ladder
    sees no progress, and never at the same pose twice."""
    t = t_us / 1e6
    return 0.0, 1.0 * t, 0.5 * t


def _stalling(n3: int, t3_us: int) -> LadderConfig:
    """A ladder that asks the cortex 0.2 s after a plan installs (no L1, no L2), ``n3`` times,
    ``t3_us`` apart, and raises at once (no stop-then-snapshot)."""
    return LadderConfig(t_det_us=200_000, n1=0, n2=0, n3=n3, t3_us=t3_us, t_settle_us=0)


# ===========================================================================
# Fixtures of the types
# ===========================================================================
def _summary(spec: InterfaceSpec) -> ShieldConstraintSummary:
    return ShieldConstraintSummary(
        barrier_points_body_m=np.zeros((0, 3), dtype=np.float32),
        free_range_m=np.full(spec.n_sectors, 8.0, dtype=np.float32),
        azimuth_min_rad=-math.pi,
        azimuth_max_rad=math.pi,
        retrace_available=True,
    )


def _status(**overrides: Any) -> SubcorticalStatus:
    fields: dict[str, Any] = {
        "k": 3,
        "m": 1,
        "n_milestones": 2,
        "level": 3,
        "attempt": 1,
        "waiting": True,
        "hold": True,
        "complete": False,
        "terminal": False,
        "in_rule": False,
        "backoffs": 2,
        "since_progress_us": 6_000_000,
        "dwell_us": 7_000_000,
        "dwell_timeout_us": 20_000_000,
        "u": 0,
        "sigma_bar": 0.12,
        "ood": 0.4,
        "surprise": 1.6,
        "theta_w": 2.3,
        "shield_active": False,
    }
    return SubcorticalStatus(**{**fields, **overrides})


def _snapshot_fields(spec: InterfaceSpec, **overrides: Any) -> dict[str, Any]:
    rng = rng_for(17, 1)
    fields: dict[str, Any] = {
        "frame_id": 40,
        "t_cap_us": 400_000,
        "t_decide_us": 420_000,
        "z": rng.standard_normal(spec.d_latent).astype(spec.latent_dtype),
        "pose": Pose(np.array([1.0, 2.0, 1.5]), 0.3),
        "state": rng.standard_normal(spec.d_state).astype(np.float32),
        "waypoint": WAYPOINT.copy(),
        "b": _summary(spec),
        "status": _status(),
        "views": rng.random((spec.n_views, *spec.obs_shape), dtype=np.float32),
    }
    return {**fields, **overrides}


def _snapshot(spec: InterfaceSpec, **overrides: Any) -> CortexSnapshot:
    return CortexSnapshot(**_snapshot_fields(spec, **overrides))


def _interrupt(spec: InterfaceSpec, snapshot: CortexSnapshot, **overrides: Any) -> InterruptPacket:
    fields: dict[str, Any] = {
        "j": 1,
        "cause": InterruptCause.BLOCKED,
        "t_us": snapshot.t_decide_us,
        "z": np.array(snapshot.z),
        "m": snapshot.status.m,
        "sigma_bar_window": np.zeros(spec.sigma_window, dtype=np.float32),
        "b": snapshot.b,
        "keyframes": (),
        "energy_thermal": EnergyThermalState(energy_j=1.0e5, theta_c=40.0),
    }
    return InterruptPacket(**{**fields, **overrides})


# ===========================================================================
# 1. The types at their bounds
# ===========================================================================
def test_the_contract_carries_a_version_and_a_bounded_window() -> None:
    assert CORTICAL_CONTRACT_VERSION == 1
    assert MAX_INTERRUPT_CONTEXTS == 4
    empty = SnapshotWindow()
    assert empty.newest is None and empty.interrupts == ()
    assert empty.context_at(0) is None


def test_a_status_states_the_ladder_the_plan_and_the_gate() -> None:
    status = _status()
    assert (status.level, status.attempt, status.waiting) == (3, 1, True)
    assert status == _status() and status != _status(backoffs=1)  # value equality
    with pytest.raises(dataclasses.FrozenInstanceError):
        status.level = 0  # type: ignore[misc]
    # Without a plan every plan field is zero.
    idle = _status(k=0, m=0, n_milestones=0, level=0, attempt=0, waiting=False)
    assert (idle.k, idle.m, idle.n_milestones) == (0, 0, 0)
    # Integers are accepted as integers only, and a numpy integer is a plain int afterwards.
    assert type(_status(k=np.int64(7)).k) is int


@pytest.mark.parametrize(
    "overrides",
    [
        {"k": -1},
        {"m": 3},  # beyond the plan's M = 2
        {"level": 5},  # the ladder ends at L4
        {"level": 2.0},  # a float is not a level
        {"attempt": True},  # a bool is not a count
        {"backoffs": -1},
        {"since_progress_us": -1},
        {"dwell_us": 1.5},
        {"waiting": 1},  # an int is not a flag
        {"sigma_bar": -0.1},
        {"sigma_bar": math.nan},
        {"ood": math.inf},
        {"surprise": "high"},
        {"theta_w": math.nan},
    ],
)
def test_a_malformed_status_cannot_be_constructed(overrides: dict[str, Any]) -> None:
    with pytest.raises(PacketValidationError):
        _status(**overrides)


def test_a_snapshot_copies_its_vectors_and_keeps_its_frame_by_reference(
    spec: InterfaceSpec,
) -> None:
    fields = _snapshot_fields(spec)
    z, state, waypoint, views = (fields[n] for n in ("z", "state", "waypoint", "views"))
    snapshot = CortexSnapshot(**fields)
    snapshot.check_spec(spec)
    # Vectors: private read-only copies, so a later write by the caller changes nothing.
    for mine, theirs in ((snapshot.z, z), (snapshot.state, state), (snapshot.waypoint, waypoint)):
        assert mine is not None and not np.shares_memory(mine, theirs)
        assert not mine.flags.writeable and np.array_equal(mine, theirs)
    kept = snapshot.z.copy()
    z[:] = 0.0
    assert np.array_equal(snapshot.z, kept)
    # The frame: the caller's pixels, never copied, read-only through the snapshot; the
    # caller's own array keeps its flags.
    assert snapshot.views is not None and np.shares_memory(snapshot.views, views)
    assert not snapshot.views.flags.writeable and views.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        snapshot.views[0, 0, 0, 0] = 1.0
    # The pose is immutable already and passes through as it is.
    assert snapshot.pose is fields["pose"]
    bare = snapshot.without_views()
    assert bare.views is None and bare.without_views() is bare
    assert bare.frame_id == snapshot.frame_id and np.array_equal(bare.z, snapshot.z)
    assert bare.pose is snapshot.pose and bare.status is snapshot.status
    assert _snapshot(spec, waypoint=None).waypoint is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"frame_id": -1},
        {"t_cap_us": -5},
        {"t_decide_us": 420_000.0},  # a float on a timing path
        {"z": np.zeros(256, dtype=np.float64)},  # no implicit casts
        {"z": np.full(256, np.nan, dtype=np.float16)},
        {"z": np.zeros((1, 256), dtype=np.float16)},
        {"state": np.zeros(17, dtype=np.float64)},
        {"state": np.array([np.inf] * 17, dtype=np.float32)},
        {"waypoint": np.zeros(4, dtype=np.float64)},
        {"pose": (1.0, 2.0, 1.5, 0.3)},
        {"b": None},
        {"status": {"level": 3}},
        {"views": np.zeros((1, 4, 128, 160), dtype=np.float64)},  # the frame is float32
        {"views": np.zeros((4, 128, 160), dtype=np.float32)},  # (views, channels, h, w)
        {"views": [[[[0.0]]]]},
    ],
)
def test_a_malformed_snapshot_cannot_be_constructed(
    spec: InterfaceSpec, overrides: dict[str, Any]
) -> None:
    with pytest.raises(PacketValidationError):
        _snapshot(spec, **overrides)


def test_a_snapshot_is_checked_against_the_embodiment(spec: InterfaceSpec) -> None:
    assert _snapshot(spec).spec_violation(spec) is None
    wrong = {
        "latent dtype": {"z": np.zeros(spec.d_latent, dtype=np.float32)},
        "z shape": {"z": np.zeros(spec.d_latent + 1, dtype=spec.latent_dtype)},
        "state shape": {"state": np.zeros(spec.d_state + 1, dtype=np.float32)},
        "waypoint shape": {"waypoint": np.zeros(3, dtype=np.float32)},
        "views shape": {"views": np.zeros((1, 3, 128, 160), dtype=np.float32)},
        "sectors": {
            "b": dataclasses.replace(_summary(spec), free_range_m=np.ones(3, dtype=np.float32))
        },
    }
    for message, overrides in wrong.items():
        violation = _snapshot(spec, **overrides).spec_violation(spec)
        assert violation is not None and message in violation
        with pytest.raises(PacketValidationError, match="CortexSnapshot frame 40"):
            _snapshot(spec, **overrides).check_spec(spec)


def test_an_interrupts_context_belongs_to_one_decision(spec: InterfaceSpec) -> None:
    raising = _snapshot(spec)
    earlier = _snapshot(spec, frame_id=38, t_cap_us=380_000, t_decide_us=400_000)
    context = InterruptContext(
        t_us=420_000,
        cause=InterruptCause.BLOCKED,
        origin="timeout:STALL",
        snapshot=raising,
        keyframes=[earlier],
    )
    assert context.keyframes == (earlier,)
    kf = Keyframe(t_cap_us=380_000, z=np.array(earlier.z), frame_id=38)
    packet = _interrupt(spec, raising, keyframes=(kf,))
    assert context.matches(packet)
    # A keyframe without a frame handle has no snapshot and none is expected for it.
    bare = Keyframe(t_cap_us=360_000, z=np.array(earlier.z))
    assert context.matches(_interrupt(spec, raising, keyframes=(bare, kf)))
    # Another decision, cause, latent or keyframe is another interrupt.
    other = [
        _interrupt(spec, raising, t_us=440_000, keyframes=(kf,)),
        _interrupt(spec, raising, cause=InterruptCause.DWELL, keyframes=(kf,)),
        _interrupt(spec, raising, z=np.zeros(spec.d_latent, spec.latent_dtype), keyframes=(kf,)),
        _interrupt(spec, raising),  # no keyframe with a handle
        _interrupt(
            spec,
            raising,
            keyframes=(Keyframe(t_cap_us=380_000, z=np.array(earlier.z), frame_id=37),),
        ),
        _interrupt(
            spec,
            raising,
            keyframes=(Keyframe(t_cap_us=360_000, z=np.array(earlier.z), frame_id=38),),
        ),
    ]
    assert not any(context.matches(packet) for packet in other)
    for bad in (
        {"t_us": 440_000},  # not the snapshot's decision
        {"cause": "BLOCKED"},
        {"origin": ""},
        {"snapshot": None},
        {"keyframes": (None,)},
        {"keyframes": (_snapshot(spec, t_cap_us=430_000, t_decide_us=450_000),)},  # newer
    ):
        fields: dict[str, Any] = {
            "t_us": 420_000,
            "cause": InterruptCause.BLOCKED,
            "origin": "timeout:STALL",
            "snapshot": raising,
        }
        with pytest.raises(PacketValidationError):
            InterruptContext(**{**fields, **bad})


def test_a_window_finds_an_interrupts_context_by_its_decision_time(spec: InterfaceSpec) -> None:
    def context(t_us: int, cause: InterruptCause = InterruptCause.BLOCKED) -> InterruptContext:
        snapshot = _snapshot(spec, t_cap_us=t_us - 20_000, t_decide_us=t_us)
        return InterruptContext(t_us=t_us, cause=cause, origin="timeout:STALL", snapshot=snapshot)

    first, second = context(420_000), context(900_000)
    again = context(900_000, InterruptCause.DWELL)
    window = SnapshotWindow(newest=second.snapshot, interrupts=[first, second, again])
    assert window.interrupts == (first, second, again)
    assert window.context_at(420_000) is first
    assert window.context_at(900_000) is again  # the newest of two at one time
    assert window.context_at(421_000) is None
    assert window.context_for(_interrupt(spec, first.snapshot)) is first
    # The context at that time is of another interrupt (a cause that differs): no match.
    assert window.context_for(_interrupt(spec, second.snapshot)) is None
    with pytest.raises(PacketValidationError, match="keeps 4"):
        SnapshotWindow(interrupts=tuple(context(1_000_000 + i) for i in range(5)))
    for bad in ({"newest": first}, {"interrupts": (first.snapshot,)}, {"interrupts": first}):
        with pytest.raises(PacketValidationError):
            SnapshotWindow(**bad)  # type: ignore[arg-type]


def test_a_task_states_its_goals_and_its_fences() -> None:
    goals = np.array([[4.0, 0.0, 1.5, 0.0], [4.0, 3.0, 1.5, math.pi / 2]])
    task = TaskSpec(
        instruction=INSTRUCTION,
        goals=goals,
        fence_radius_m=50,
        altitude_band_m=[0.3, 10.0],
        time_budget_us=20_000_000,
    )
    assert task.goals is not None and not task.goals.flags.writeable
    assert not np.shares_memory(task.goals, goals) and np.array_equal(task.goals, goals)
    assert task.fence_radius_m == 50.0 and task.altitude_band_m == (0.3, 10.0)
    assert TaskSpec(instruction=INSTRUCTION).goals is None  # a task in language alone
    for bad in (
        {"instruction": "  "},
        {"goals": goals.astype(np.float32)},  # no implicit casts
        {"goals": goals[:, :3]},
        {"goals": goals[0]},
        {"goals": np.full((1, 4), np.nan)},
        {"fence_radius_m": 0.0},
        {"altitude_band_m": (10.0, 0.3)},
        {"altitude_band_m": (0.3,)},
        {"time_budget_us": 0},
        {"time_budget_us": 20.0},
    ):
        with pytest.raises(PacketValidationError):
            TaskSpec(**{"instruction": INSTRUCTION, **bad})  # type: ignore[arg-type]


def test_a_plan_request_takes_the_contract_in_optional_fields(spec: InterfaceSpec) -> None:
    """A request written as before Milestone 17 (positionally, six fields) is unchanged; the
    contract's fields are checked when they are given."""
    z = np.zeros(spec.d_latent, dtype=spec.latent_dtype)
    old = PlanRequest("fly", 0, 0, z, None, None)
    assert (old.snapshot, old.keyframes, old.task, old.origin) == (None, (), None, "")
    snapshot = _snapshot(spec)
    new = PlanRequest("fly", 1, 420_000, z, snapshot=snapshot, keyframes=[snapshot], origin="x:y")
    assert new.keyframes == (snapshot,)
    for bad in ({"snapshot": z}, {"keyframes": (z,)}, {"task": "fly"}, {"origin": None}):
        with pytest.raises(PacketValidationError):
            PlanRequest("fly", 0, 0, z, **bad)  # type: ignore[arg-type]


# ===========================================================================
# 2. Capture-time anchoring
# ===========================================================================
def _random_pose(rng: np.random.Generator) -> Pose:
    return Pose(rng.uniform(-40.0, 40.0, 3), float(rng.uniform(-math.pi, math.pi)))


def test_anchoring_is_the_inverse_of_the_heading_offset() -> None:
    """500 seeded poses and offsets: an offset named in a frame's heading frame gives one
    waypoint in the odometry frame, and that waypoint seen from the same pose is the offset."""
    rng = rng_for(17, 2)
    worst = 0.0
    for _ in range(500):
        pose = _random_pose(rng)
        offset = rng.uniform(-10.0, 10.0, 3)
        turn = float(rng.uniform(-math.pi, math.pi))
        waypoint = anchor_waypoint(pose, offset, relative_yaw_rad=turn)
        assert waypoint.dtype == np.float64 and waypoint.shape == (4,)
        assert -math.pi <= waypoint[3] < math.pi
        back = heading_offset(pose, waypoint)
        worst = max(worst, float(np.abs(back[:3] - offset).max()))
        assert math.isclose(math.remainder(back[3] - turn, 2.0 * math.pi), 0.0, abs_tol=1e-12)
    assert worst < 1e-12  # float64 round trip at 40 m
    # The heading frame by hand: x forward, y to the left, z up, about the pose's position.
    north = Pose(np.array([10.0, 20.0, 1.5]), math.pi / 2)  # facing +y
    assert anchor_waypoint(north, [2.0, 0.0, 0.0]) == pytest.approx([10.0, 22.0, 1.5, math.pi / 2])
    assert anchor_waypoint(north, [0.0, 1.0, 0.5])[:3] == pytest.approx([9.0, 20.0, 2.0])
    assert heading_offset(north, [10.0, 22.0, 1.5, math.pi])[:] == pytest.approx(
        [2.0, 0.0, 0.0, math.pi / 2]
    )


def test_the_heading_offset_is_the_embodiments_goal_feature(spec: InterfaceSpec) -> None:
    """Row for row and bit for bit: what a planner states in a frame's heading frame is what
    the lower pilot receives as its goal feature at that frame."""
    rng = rng_for(17, 3)
    embodiment = QuadrotorEmbodiment(spec)
    poses, waypoints = [], []
    for _ in range(300):
        pose = _random_pose(rng)
        waypoint = np.array([*rng.uniform(-40.0, 40.0, 3), rng.uniform(-math.pi, math.pi)])
        feature = embodiment.goal_feature(pose, waypoint)
        assert np.array_equal(heading_offset(pose, waypoint).astype(np.float32), feature)
        poses.append([*pose.position_m, pose.yaw_rad])
        waypoints.append(waypoint)
    rows = np.stack(
        [
            heading_offset(Pose(np.array(p[:3]), p[3]), w)
            for p, w in zip(poses, waypoints, strict=True)
        ]
    )
    assert np.allclose(rows, planar_goal_features(poses, waypoints), atol=1e-4)  # float32 rows


def test_control_anchoring_at_a_later_pose_displaces_the_waypoint() -> None:
    """The vehicle travels and turns between a frame's capture and the plan's arrival. The
    same offset anchored at the later pose names another place: off by the travel when the
    vehicle only moved, by ``2 |offset| sin(turn / 2)`` when it only turned."""
    rng = rng_for(17, 4)
    for _ in range(200):
        captured = _random_pose(rng)
        offset = rng.uniform(-6.0, 6.0, 3)
        travel = rng.uniform(-1.5, 1.5, 3)
        turn = float(rng.uniform(-0.8, 0.8))
        right = anchor_waypoint(captured, offset)
        moved = Pose(captured.position_m + travel, captured.yaw_rad)
        error = anchor_waypoint(moved, offset)[:3] - right[:3]
        assert np.allclose(error, travel, atol=1e-12)
        turned = Pose(captured.position_m, captured.yaw_rad + turn)
        swing = float(np.linalg.norm(anchor_waypoint(turned, offset)[:3] - right[:3]))
        planar = float(np.hypot(offset[0], offset[1]))
        assert swing == pytest.approx(2.0 * planar * abs(math.sin(turn / 2.0)), abs=1e-12)
    # 1 m/s for a 3 s reply, anchored at arrival: the subgoal is 3 m off.
    cap = Pose(np.array([0.0, 0.0, 1.5]), 0.0)
    late = Pose(np.array([3.0, 0.0, 1.5]), 0.0)
    assert (
        np.linalg.norm((anchor_waypoint(late, [2, 0, 0]) - anchor_waypoint(cap, [2, 0, 0]))[:3])
        == 3.0
    )


def test_anchoring_refuses_what_is_not_a_finite_offset_or_waypoint() -> None:
    pose = Pose(np.zeros(3), 0.0)
    for bad in ([1.0, 2.0], [1.0, 2.0, math.nan], [[1.0, 2.0, 3.0]]):
        with pytest.raises(PacketValidationError, match="offset_m"):
            anchor_waypoint(pose, bad)
    with pytest.raises(PacketValidationError, match="relative_yaw_rad"):
        anchor_waypoint(pose, [1.0, 0.0, 0.0], relative_yaw_rad=math.inf)
    for bad in ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0, math.inf]):
        with pytest.raises(PacketValidationError, match="waypoint"):
            heading_offset(pose, bad)


# ===========================================================================
# 3. The window in the fast loop (lockstep, a vehicle on a scripted path)
# ===========================================================================
class ScriptedQuadrotor(MockQuadrotor):
    """The mock vehicle on ``path(t_us) -> (x, y, yaw)``, at rest at every instant, whatever it
    is commanded: where it is at each capture is the test's, not the untrained policy's."""

    def __init__(self, spec: InterfaceSpec, path: ScriptedPath) -> None:
        x, y, yaw = path(0)
        super().__init__(spec, np.zeros((0, 2)), start_xy=(x, y), yaw_rad=yaw)
        self._path = path
        #: Hand out frames in float64: the models cast them, the contract refuses them.
        self.float64_frames = False

    def step(self, dt_us: int) -> None:
        self.now_us += dt_us
        x, y, yaw = self._path(self.now_us)
        self.position = np.array([x, y, self.cfg.altitude_m], dtype=np.float64)
        self.yaw = yaw
        self.velocity = np.zeros(3, dtype=np.float64)
        self.yaw_rate = 0.0

    def observe(self, now_us: int) -> Observation:
        obs = super().observe(now_us)
        if not self.float64_frames:
            return obs
        return Observation(obs.t_cap_us, obs.views.astype(np.float64), obs.state, obs.pose)  # type: ignore[arg-type]


@dataclasses.dataclass
class Step:
    """One decision of a scripted flight: its report, its trace and the window after it."""

    report: DecisionReport
    trace: DecisionTrace
    window: SnapshotWindow | None


class Rig:
    """A stack on a scripted vehicle, stepped in lockstep one decision at a time."""

    def __init__(self, stack: Stack, plant: ScriptedQuadrotor) -> None:
        self.stack, self.plant = stack, plant
        self._traces: SpscRing[DecisionTrace] = SpscRing(
            4, name="test trace", enforce_ownership=False
        )
        stack.fast.attach_trace(self._traces)
        self.inbox: IBusSubscription = stack.buses.i.subscribe("test", capacity=64)
        self._runner = stack.lockstep()
        self.steps: list[Step] = []

    def fly(self, seconds: float, until: Callable[[Step], bool] | None = None) -> list[Step]:
        """Step for ``seconds`` (or until ``until`` holds for a decision); the decisions."""
        flown: list[Step] = []
        ports = self.stack.ports
        for _ in range(round(seconds * 1e6 / self.stack.schedule.delta_b_us)):
            report = self._runner.step()
            if report is None:
                continue
            trace = self._traces.try_pop()
            assert trace is not None and trace.report is report
            window = None if ports.snapshots is None else ports.snapshots.read()
            flown.append(Step(report, trace, window))
            if until is not None and until(flown[-1]):
                break
        self.steps += flown
        return flown


def _rig(
    tiny_cfg: ModelConfig,
    path: ScriptedPath,
    *,
    ladder: LadderConfig | None = None,
    refractory_us: int = 100_000,
    window: bool = True,
) -> Rig:
    cfg = apply_overrides(
        StackConfig(
            model=tiny_cfg,
            ladder=ladder if ladder is not None else LadderConfig(),
            fast=FastLoopConfig(
                cortex_link_required=False, gate_threshold=1.0e9, progress="metres"
            ),
            bus=BusConfig(refractory_us=refractory_us),
            chunk=ChunkConfig(latency_ticks=2),
        ),
        QUIET,
    )
    plant = ScriptedQuadrotor(cfg.spec(), path)
    stack = build_stack(cfg, plant, models=seeded_models(cfg.spec(), cfg))
    if not window:
        stack.ports.snapshots = None  # a stack as before Milestone 17
    return Rig(stack, plant)


def _plan(stack: Stack, *, k: int = 1, ack: int = 0) -> None:
    """One packet with the milestone ``WAYPOINT`` under the pose test (the geometric gate)."""
    spec = stack.spec
    stack.buses.d.submit(
        GoalPacket(
            k=k,
            ack=ack,
            t_snap_us=0,
            z_snap=np.zeros(spec.d_latent, dtype=np.float16),
            c_text=np.zeros(spec.d_text, dtype=np.float16),
            z_goals=np.zeros((1, spec.d_latent), dtype=np.float16),
            preconditions=(goal_precondition(spec.d_state, ARRIVAL_M, POSE_YAW_RAD),),
            mask=np.ones(spec.n_primitives, dtype=np.bool_),
            dwell_timeouts_us=np.full(1, 60_000_000, dtype=np.int64),
            shield_param_index=0,
            envelope=ENVELOPE,
            ttl_us=600_000_000,
            goal_features=WAYPOINT[None],
        ),
        0,
    )


def _raised(step: Step) -> bool:
    return step.report.raised is not None


def test_every_decision_publishes_its_snapshot(spec: InterfaceSpec, tiny_cfg: ModelConfig) -> None:
    """The window's newest snapshot after each decision is that decision: its frame (the
    observation's pixels, by reference), capture and decision times, pose, latent, ``S_t``,
    waypoint and the status its report states."""
    rig = _rig(tiny_cfg, _drift, ladder=_stalling(2, 1_000_000))
    stack, ports = rig.stack, rig.stack.ports
    assert ports.snapshots is not None and ports.snapshots.read().newest is None  # none yet
    _plan(stack)
    steps = rig.fly(1.6)
    delta_b, t_d = stack.schedule.delta_b_us, stack.schedule.t_d_us
    assert len(steps) == round(1.6e6 / t_d) - 1  # one decision per T_d, the first after 20 ms
    installed = next(i for i, s in enumerate(steps) if s.report.installed)
    t_install = steps[installed].trace.t_us
    seen: set[int] = set()
    for i, step in enumerate(steps):
        report, trace, window = step.report, step.trace, step.window
        assert window is not None and window.newest is not None
        snap = window.newest
        snap.check_spec(spec)
        # The frame's handle is the tick it was captured at; it is decided on 2 ticks later.
        assert snap.frame_id == report.tick and snap.frame_id not in seen
        seen.add(snap.frame_id)
        assert snap.t_cap_us == trace.obs.t_cap_us == snap.frame_id * delta_b
        assert snap.t_decide_us == trace.t_us == snap.t_cap_us + 2 * delta_b
        # The pose at capture: the scripted path at the capture time, not at the decision.
        x, y, yaw = _drift(snap.t_cap_us)
        assert snap.pose is trace.obs.pose
        assert snap.pose.position_m[:2] == pytest.approx([x, y], abs=1e-12)
        assert snap.pose.yaw_rad == pytest.approx(yaw, abs=1e-12)
        # Latent, state and waypoint: the values the decision used.
        assert snap.z.dtype == spec.latent_dtype and np.array_equal(snap.z, trace.z)
        assert np.array_equal(snap.state, trace.state)
        if trace.waypoint is None:
            assert snap.waypoint is None and i < installed
        else:
            assert snap.waypoint is not None and np.array_equal(snap.waypoint, WAYPOINT)
        # The frame: shared with the observation, read-only here, untouched there.
        assert snap.views is not None and np.shares_memory(snap.views, trace.obs.views)
        assert not snap.views.flags.writeable and trace.obs.views.flags.writeable
        # The status is the report's.
        status = snap.status
        assert (status.m, status.u, status.level) == (report.m, report.u, int(report.level))
        assert (status.hold, status.complete, status.terminal) == (
            report.hold,
            report.complete,
            report.terminal,
        )
        assert status.sigma_bar == report.sigma_bar and status.surprise == report.surprise
        assert status.ood == report.ood and status.theta_w == stack.cfg.lcne.theta0
        assert status.shield_active == bool(report.flags & StepFlags.SHIELD_ACTIVE)
        if i < installed:
            assert (status.k, status.m, status.n_milestones, status.hold) == (0, 0, 0, True)
        else:
            assert (status.k, status.m, status.n_milestones) == (1, 1, 1)
            if status.level == 0:  # no progress event since the plan installed
                assert status.since_progress_us == snap.t_decide_us - t_install
                assert status.dwell_us == snap.t_decide_us - t_install
            assert status.dwell_timeout_us == 60_000_000
    # The ladder as the status tells it: the stall after 0.2 s takes it to L3, where the
    # subcortex waits; the decision that starts the wait still flew, the next one holds.
    levels = [s.window.newest.status for s in steps if s.window and s.window.newest]
    first_l3 = next(i for i, status in enumerate(levels) if status.level == 3)
    assert steps[first_l3].trace.t_us - t_install == 200_000
    assert (levels[first_l3].attempt, levels[first_l3].waiting, levels[first_l3].hold) == (
        1,
        True,
        False,
    )
    assert levels[first_l3 + 1].hold and levels[first_l3 + 1].waiting
    assert levels[first_l3 - 1].level == 0 and not levels[first_l3 - 1].waiting
    assert levels[-1].attempt == 2  # the second L3 attempt, 1 s after the first
    assert stack.fast.snapshot_rejects == 0


def test_an_interrupts_context_is_in_the_window_when_the_interrupt_reaches_the_bus(
    spec: InterfaceSpec, tiny_cfg: ModelConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whoever takes ``I_j`` from the I-bus finds the raising decision's snapshot and the
    snapshots of its keyframes: the context is published before the raise."""
    rig = _rig(tiny_cfg, _drift, ladder=_stalling(3, 600_000))
    stack = rig.stack
    snapshots = stack.ports.snapshots
    assert snapshots is not None
    at_raise: list[InterruptContext | None] = []
    raise_interrupt = IBus.raise_interrupt

    def spy(bus: IBus, **kwargs: Any) -> Any:
        at_raise.append(snapshots.read().context_at(kwargs["t_us"]))
        return raise_interrupt(bus, **kwargs)

    monkeypatch.setattr(IBus, "raise_interrupt", spy)
    _plan(stack)
    steps = rig.fly(2.4)
    packets = rig.inbox.drain()
    assert [p.j for p in packets] == [1, 2, 3] and stack.buses.i.stats().suppressed == 0
    assert len(at_raise) == 3 and all(context is not None for context in at_raise)
    final = snapshots.read()
    assert len(final.interrupts) == 3
    by_time = {step.trace.t_us: step for step in steps}
    by_frame = {step.report.tick: step for step in steps}
    for packet, seen in zip(packets, at_raise, strict=True):
        context = final.context_for(packet)
        assert context is not None and context is seen and context.matches(packet)
        raising = by_time[packet.t_us]
        assert raising.report.raised is packet.cause is context.cause is InterruptCause.BLOCKED
        assert raising.report.origin is not None
        assert context.origin == raising.report.origin.label == "timeout:STALL"
        # The raising decision's snapshot, the very object its window holds as newest.
        assert raising.window is not None and context.snapshot is raising.window.newest
        assert context.snapshot.t_decide_us == packet.t_us
        assert np.array_equal(context.snapshot.z, packet.z)
        assert context.snapshot.status.m == packet.m == 1
        assert context.snapshot.status.level == 3 and context.snapshot.status.waiting
        # Its keyframes: one snapshot each, in the packet's order, by handle.
        assert len(packet.keyframes) == len(context.keyframes)
        for keyframe, snap in zip(packet.keyframes, context.keyframes, strict=True):
            assert keyframe.frame_id == snap.frame_id >= 0
            assert keyframe.t_cap_us == snap.t_cap_us < packet.t_us
            assert np.array_equal(keyframe.z, snap.z)
            decision = by_frame[keyframe.frame_id]
            assert decision.window is not None and snap is decision.window.newest
            assert snap.pose is decision.trace.obs.pose  # where that frame was taken
        # The raising frame is the context's snapshot, not one of its own keyframes.
        assert context.snapshot.frame_id not in {s.frame_id for s in context.keyframes}
    # Before the first interrupt only the decision that installed the plan was salient; from
    # then on the episode is open and every decision leaves a keyframe.
    assert [len(p.keyframes) for p in packets] == [1, spec.max_keyframes, spec.max_keyframes]
    assert packets[0].keyframes[0].frame_id == steps[0].report.tick
    assert stack.fast.snapshot_rejects == 0


def test_a_raise_the_refractory_period_suppresses_leaves_no_context(
    tiny_cfg: ModelConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """L3 attempts 0.2 s apart under a refractory period of 0.4 s: the second request is
    suppressed for ten decisions. Its context is in the window while the I-bus is asked (the
    control that the withdrawal is real) and gone once the decision ends."""
    rig = _rig(tiny_cfg, _drift, ladder=_stalling(3, 200_000), refractory_us=400_000)
    stack = rig.stack
    snapshots = stack.ports.snapshots
    assert snapshots is not None
    asked: list[tuple[int, bool]] = []
    raise_interrupt = IBus.raise_interrupt

    def spy(bus: IBus, **kwargs: Any) -> Any:
        asked.append((kwargs["t_us"], snapshots.read().context_at(kwargs["t_us"]) is not None))
        return raise_interrupt(bus, **kwargs)

    monkeypatch.setattr(IBus, "raise_interrupt", spy)
    _plan(stack)
    steps = rig.fly(1.2)
    packets = rig.inbox.drain()
    assert len(packets) == 2 and packets[1].t_us - packets[0].t_us == 400_000
    suppressed = [t for t, _ in asked if t not in {p.t_us for p in packets}]
    assert len(suppressed) == stack.buses.i.stats().suppressed == 10
    assert all(present for _, present in asked)  # every attempt had published its context
    by_time = {step.trace.t_us: step for step in steps}
    for t_us in suppressed:
        window = by_time[t_us].window
        assert window is not None and window.context_at(t_us) is None
        assert [c.t_us for c in window.interrupts] == [packets[0].t_us]
        assert window.newest is not None and window.newest.t_decide_us == t_us  # still newest
    final = snapshots.read()
    assert [c.t_us for c in final.interrupts] == [p.t_us for p in packets]
    assert steps[-1].report.terminal  # the third attempt ran out: L4


def test_a_keyframe_names_its_snapshot_and_none_without_the_window(tiny_cfg: ModelConfig) -> None:
    """With the window a keyframe's ``frame_id`` is the tick of its decision. Control: a stack
    without the port raises the same interrupts with keyframes that carry no handle, as before
    Milestone 17, and publishes nothing."""
    flights = {}
    for window in (True, False):
        rig = _rig(tiny_cfg, _drift, ladder=_stalling(2, 600_000), window=window)
        _plan(rig.stack)
        steps = rig.fly(1.2)
        flights[window] = (rig, steps, rig.inbox.drain())
    (rig, steps, packets), (bare_rig, bare_steps, bare_packets) = flights[True], flights[False]
    assert len(packets) == len(bare_packets) == 2
    ticks = {step.trace.obs.t_cap_us: step.report.tick for step in steps}
    for packet, bare in zip(packets, bare_packets, strict=True):
        assert (packet.j, packet.cause, packet.t_us, packet.m) == (
            bare.j,
            bare.cause,
            bare.t_us,
            bare.m,
        )
        assert np.array_equal(packet.z, bare.z)
        assert [k.t_cap_us for k in packet.keyframes] == [k.t_cap_us for k in bare.keyframes]
        assert [k.frame_id for k in packet.keyframes] == [
            ticks[k.t_cap_us] for k in packet.keyframes
        ]
        assert all(k.frame_id == -1 for k in bare.keyframes)
    assert all(step.window is None for step in bare_steps)
    assert bare_rig.stack.fast.snapshot_rejects == 0
    # The decisions themselves are the same with and without the window.
    assert [s.report for s in steps] == [s.report for s in bare_steps]
    for with_window, without in zip(steps, bare_steps, strict=True):
        assert np.array_equal(with_window.trace.z, without.trace.z)
        assert np.array_equal(with_window.trace.state, without.trace.state)


def test_a_snapshot_that_fails_its_validation_is_left_out_and_the_decision_goes_on(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    """Frames in float64 for the first 0.6 s: the models cast them and every decision is
    taken, the contract refuses them (control: the type raises) and each is counted. The window
    stays at the last good snapshot, an interrupt raised meanwhile has no context, and its
    request is counted as unpaired and built as before Milestone 17."""
    with pytest.raises(PacketValidationError, match="float32"):
        _snapshot(spec, views=np.zeros((1, *spec.obs_shape), dtype=np.float64))  # the control
    rig = _rig(tiny_cfg, _drift, ladder=_stalling(2, 600_000))
    stack = rig.stack
    service = cortex_service(stack, instruction=INSTRUCTION)
    rig.plant.float64_frames = True
    _plan(stack)
    bad = rig.fly(0.6)
    assert len(bad) == 29 and stack.fast.snapshot_rejects == 29
    assert all(s.window is not None and s.window.newest is None for s in bad)
    assert all(s.window is not None and s.window.interrupts == () for s in bad)
    first = rig.inbox.drain()
    assert len(first) == 1 and all(k.frame_id == -1 for k in first[0].keyframes)
    request = service.request_for(first[0])
    assert service.stats.unpaired == 1 and request.snapshot is None
    assert (request.keyframes, request.origin) == ((), "")
    assert request.t_us == first[0].t_us and np.array_equal(request.z_snap, first[0].z)
    assert request.pose is bad[-1].trace.obs.pose
    # No snapshot to plan from yet: a request that answers no interrupt is made from the
    # latent mailbox, as before Milestone 17.
    first_plan = service.initial_request()
    assert first_plan is not None and first_plan.snapshot is None
    assert first_plan.t_us == bad[-1].trace.obs.t_cap_us
    assert np.array_equal(first_plan.z_snap, bad[-1].trace.z)
    # Float32 again: snapshots resume, and the next interrupt is paired.
    rig.plant.float64_frames = False
    good = rig.fly(0.6)
    assert stack.fast.snapshot_rejects == 30  # the last float64 frame was decided on first
    assert good[0].window is not None and good[0].window.newest is None
    assert all(s.window is not None and s.window.newest is not None for s in good[1:])
    assert [s.window.newest.frame_id for s in good[1:] if s.window and s.window.newest] == [
        s.report.tick for s in good[1:]
    ]
    second = rig.inbox.drain()
    assert len(second) == 1
    paired = service.request_for(second[0])
    assert service.stats.unpaired == 1 and paired.snapshot is not None
    # Its keyframes with a handle are the decisions since the frames were good again.
    handles = [k.frame_id for k in second[0].keyframes]
    assert handles == [s.frame_id for s in paired.keyframes] and min(handles) > bad[-1].report.tick


# ===========================================================================
# 4. The cortex side: requests made from the window
# ===========================================================================
def test_a_request_built_late_carries_the_raising_decisions_snapshot(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    """The cortex side reads ten decisions (0.2 s) after the raise, while the vehicle drifts
    at 1 m/s and turns at 0.5 rad/s. The request's snapshot is the raising decision: its
    latent, capture time, pose and keyframes. Control: the request's own ``pose``, read from
    the pose mailbox when the request is built, is the newest one, 0.2 m and 0.1 rad on; a
    subgoal one metre ahead anchored there lands 0.30 m from where the frame puts it."""
    rig = _rig(tiny_cfg, _drift, ladder=_stalling(2, 2_000_000))
    stack = rig.stack
    task = TaskSpec(instruction=INSTRUCTION, goals=WAYPOINT[None].astype(np.float64))
    service = cortex_service(stack, instruction=INSTRUCTION, task=task)
    _plan(stack)
    raising = rig.fly(1.0, until=_raised)[-1]
    assert raising.report.raised is InterruptCause.BLOCKED
    later = rig.fly(0.2)
    assert len(later) == 10 and not any(_raised(step) for step in later)
    request = service.next_request()
    assert request is not None and request.interrupt is not None
    interrupt, snap = request.interrupt, request.snapshot
    assert snap is not None and service.stats.unpaired == 0
    # One decision: the interrupt's time and latent, that frame's capture time and pose.
    assert snap.t_decide_us == request.t_us == interrupt.t_us == raising.trace.t_us
    assert np.array_equal(snap.z, request.z_snap) and np.array_equal(snap.z, interrupt.z)
    assert snap.t_cap_us == raising.trace.obs.t_cap_us == interrupt.t_us - 20_000
    assert snap.pose is raising.trace.obs.pose
    assert np.array_equal(snap.state, raising.trace.state)
    assert snap.frame_id == raising.report.tick
    assert (request.origin, request.task) == ("timeout:STALL", task)
    assert [s.frame_id for s in request.keyframes] == [k.frame_id for k in interrupt.keyframes]
    # A planner that reads no images is sent none.
    assert snap.views is None and all(s.views is None for s in request.keyframes)
    # The control: the two-mailbox read pairs the same latent with the newest pose.
    assert request.pose is later[-1].trace.obs.pose and request.pose is not snap.pose
    travelled = request.pose.position_m - snap.pose.position_m
    assert np.linalg.norm(travelled) == pytest.approx(0.2, abs=1e-9)
    assert request.pose.yaw_rad - snap.pose.yaw_rad == pytest.approx(0.1, abs=1e-12)
    # What the difference does to a subgoal one metre ahead in the frame the planner saw.
    right = anchor_waypoint(snap.pose, [1.0, 0.0, 0.0])
    wrong = anchor_waypoint(request.pose, [1.0, 0.0, 0.0])
    heading = np.array([math.cos(snap.pose.yaw_rad), math.sin(snap.pose.yaw_rad), 0.0])
    assert right[:3] == pytest.approx(snap.pose.position_m + heading, abs=1e-12)
    assert heading_offset(snap.pose, right)[:3] == pytest.approx([1.0, 0.0, 0.0], abs=1e-12)
    later_heading = np.array([math.cos(request.pose.yaw_rad), math.sin(request.pose.yaw_rad), 0.0])
    assert wrong[:3] - right[:3] == pytest.approx(travelled + later_heading - heading, abs=1e-12)
    assert np.linalg.norm(wrong[:3] - right[:3]) == pytest.approx(0.2992, abs=1e-4)
    # The interrupt is consumed: nothing is pending, and the epoch is on record.
    assert service.next_request() is None and service.epoch_seen == interrupt.j == 1


def test_frames_travel_only_when_the_planner_is_to_see_them(tiny_cfg: ModelConfig) -> None:
    rig = _rig(tiny_cfg, _drift, ladder=_stalling(2, 600_000))
    service = cortex_service(rig.stack, instruction=INSTRUCTION, frames=True)
    _plan(rig.stack)
    steps = rig.fly(1.0)
    request = service.next_request()  # the second interrupt; the first is superseded
    assert request is not None and request.snapshot is not None and request.interrupt is not None
    assert request.epoch == 2 and service.stats.superseded == 1
    by_frame = {step.report.tick: step.trace.obs for step in steps}
    for snap in (*request.keyframes, request.snapshot):
        assert snap.views is not None and not snap.views.flags.writeable
        assert np.shares_memory(snap.views, by_frame[snap.frame_id].views)  # never copied
    assert len(request.keyframes) == len(request.interrupt.keyframes) == 4


def test_the_first_request_is_made_from_one_decision(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    """A request that answers no interrupt comes from the window's newest decision: capture
    time, latent and snapshot from one read, also when the latent mailbox is one decision ahead
    (a decision that has published its latent and not yet its window). Control: a service
    without the window reads that newer latent. Before the window holds a snapshot the request
    is made from the latent mailbox, as before Milestone 17, and a service whose planner needs
    the snapshot waits."""
    rig = _rig(tiny_cfg, _drift)
    stack = rig.stack
    task = TaskSpec(instruction=INSTRUCTION, time_budget_us=20_000_000)
    service = cortex_service(stack, instruction=INSTRUCTION, task=task)
    strict = CortexService(
        GoalComposer(spec, GoalProjector(spec.d_text, spec.d_latent, d_goal=spec.d_goal_feature)),
        stack.buses.d,
        stack.buses.i.subscribe("strict"),
        instruction=INSTRUCTION,
        pose=stack.ports.pose,
        snapshot=stack.ports.latent,
        snapshots=stack.ports.snapshots,
        require_snapshot=True,
    )
    composer = GoalComposer(
        spec,
        GoalProjector(spec.d_text, spec.d_latent, d_goal=spec.d_goal_feature),
        goal_feature=stack.embodiment.goal_feature,
    )
    legacy = CortexService(
        composer,
        stack.buses.d,
        stack.buses.i.subscribe("legacy"),
        instruction=INSTRUCTION,
        pose=stack.ports.pose,
        snapshot=stack.ports.latent,
    )
    assert service.initial_request() is None and legacy.initial_request() is None
    assert strict.initial_request() is None
    # A latent without a decision (a cortex side driven by hand): the latent mailbox serves.
    by_hand = np.full(spec.d_latent, 0.25, dtype=spec.latent_dtype)
    stack.ports.latent.publish((7, by_hand))
    early = service.initial_request()
    assert early is not None and early.snapshot is None and early.task is task
    assert early.t_us == 7 and np.array_equal(early.z_snap, by_hand)
    assert strict.initial_request() is None  # its planner plans from the snapshot: it waits
    steps = rig.fly(0.2)
    waited = strict.initial_request()
    assert waited is not None and waited.snapshot is not None
    assert waited.snapshot.frame_id == steps[-1].report.tick
    newest = steps[-1]
    request = service.initial_request()
    assert request is not None and request.snapshot is not None
    assert (request.epoch, request.interrupt, request.origin) == (0, None, "")
    assert request.task is task and request.keyframes == ()
    assert request.snapshot.frame_id == newest.report.tick
    assert request.t_us == request.snapshot.t_cap_us == newest.trace.obs.t_cap_us
    assert np.array_equal(request.z_snap, request.snapshot.z)
    assert np.array_equal(request.z_snap, newest.trace.z)
    assert request.snapshot.pose is newest.trace.obs.pose is request.pose
    old = legacy.initial_request()
    assert old is not None and old.snapshot is None and old.t_us == request.t_us
    assert np.array_equal(old.z_snap, request.z_snap) and legacy.stats.unpaired == 0
    # The next decision has published its latent, and its window is still to come.
    ahead = np.full(spec.d_latent, 0.5, dtype=spec.latent_dtype)
    stack.ports.latent.publish((request.t_us + 20_000, ahead))
    again = service.snapshot_request()
    assert again is not None and again.snapshot is not None
    assert again.t_us == again.snapshot.t_cap_us == request.t_us  # one decision, as before
    assert np.array_equal(again.z_snap, again.snapshot.z)
    control = legacy.snapshot_request()
    assert control is not None and control.t_us == request.t_us + 20_000
    assert np.array_equal(control.z_snap, ahead)
    with pytest.raises(ValueError, match="instruction differs"):
        CortexService(
            composer,
            stack.buses.d,
            rig.inbox,
            instruction="another task",
            pose=stack.ports.pose,
            snapshot=stack.ports.latent,
            task=task,
        )
    for needs in ({"frames": True}, {"require_snapshot": True}):
        with pytest.raises(ValueError, match="need the snapshot window"):
            CortexService(
                composer,
                stack.buses.d,
                rig.inbox,
                instruction=INSTRUCTION,
                pose=stack.ports.pose,
                snapshot=stack.ports.latent,
                **needs,
            )


def test_a_context_the_window_no_longer_holds_is_counted(tiny_cfg: ModelConfig) -> None:
    """Six interrupts while the cortex side reads nothing: the window keeps the last four.
    A request for the first is built as before Milestone 17 and counted; one for the newest
    carries its snapshot."""
    rig = _rig(tiny_cfg, _drift, ladder=_stalling(6, 300_000))
    service = cortex_service(rig.stack, instruction=INSTRUCTION)
    _plan(rig.stack)
    rig.fly(2.2)
    packets = rig.inbox.drain()
    assert [p.j for p in packets] == [1, 2, 3, 4, 5, 6]
    snapshots = rig.stack.ports.snapshots
    assert snapshots is not None
    window = snapshots.read()
    assert [c.t_us for c in window.interrupts] == [
        p.t_us for p in packets[-MAX_INTERRUPT_CONTEXTS:]
    ]
    stale = service.request_for(packets[0])
    assert service.stats.unpaired == 1
    assert (stale.snapshot, stale.keyframes, stale.origin) == (None, (), "")
    assert stale.epoch == 1 and stale.t_us == packets[0].t_us and stale.interrupt is packets[0]
    fresh = service.request_for(packets[-1])
    assert service.stats.unpaired == 1 and service.stats.requests == 2
    assert fresh.snapshot is not None and fresh.snapshot.t_decide_us == packets[-1].t_us
    # The newest pending interrupt supersedes the five before it.
    newest = service.next_request()
    assert newest is not None and newest.epoch == 6 and newest.snapshot is not None
    assert service.stats.superseded == 5 and service.stats.unpaired == 1


def test_a_request_with_its_snapshots_crosses_a_process_boundary(tiny_cfg: ModelConfig) -> None:
    """A process cortex receives its requests through a pipe: a request with snapshots and
    frames survives pickling with every field."""
    rig = _rig(tiny_cfg, _drift, ladder=_stalling(2, 2_000_000))
    task = TaskSpec(instruction=INSTRUCTION, goals=WAYPOINT[None].astype(np.float64))
    service = cortex_service(rig.stack, instruction=INSTRUCTION, task=task, frames=True)
    _plan(rig.stack)
    rig.fly(1.0, until=_raised)
    request = service.next_request()
    assert request is not None and request.snapshot is not None and request.task is not None
    copy = pickle.loads(pickle.dumps(request))
    assert isinstance(copy, PlanRequest) and copy.snapshot is not None and copy.task is not None
    assert (copy.epoch, copy.t_us, copy.origin) == (request.epoch, request.t_us, request.origin)
    assert copy.task.goals is not None and request.task.goals is not None
    assert np.array_equal(copy.task.goals, request.task.goals)
    pairs = zip(
        (copy.snapshot, *copy.keyframes), (request.snapshot, *request.keyframes), strict=True
    )
    for theirs, mine in pairs:
        assert (theirs.frame_id, theirs.t_cap_us, theirs.t_decide_us) == (
            mine.frame_id,
            mine.t_cap_us,
            mine.t_decide_us,
        )
        assert theirs.status == mine.status
        assert theirs.views is not None and mine.views is not None
        for name in ("z", "state", "waypoint", "views"):
            assert np.array_equal(getattr(theirs, name), getattr(mine, name))
        assert np.array_equal(theirs.pose.position_m, mine.pose.position_m)
        assert theirs.pose.yaw_rad == mine.pose.yaw_rad
        assert np.array_equal(theirs.b.free_range_m, mine.b.free_range_m)


# ===========================================================================
# 5. Flights are unchanged
# ===========================================================================
TIMING = ("latency_ms_p50", "latency_ms_p95", "latency_ms_p99", "jitter_ms")


def _same_log(a: Any, b: Any, skip: tuple[str, ...] = ()) -> None:
    for field in dataclasses.fields(a):
        if field.name in skip:
            continue
        x, y = getattr(a, field.name), getattr(b, field.name)
        if isinstance(x, np.ndarray):
            assert np.array_equal(x, y, equal_nan=x.dtype.kind == "f"), field.name
        else:
            assert x == y, field.name


def _mission(
    tiny_cfg: ModelConfig, seed: int
) -> tuple[RunLog, dict[str, Any], list[InterruptPacket], Stack]:
    """One expert-driven mission on tiny random weights with the lockstep mock cortex, under
    the geometric gate and a low ``theta_0``, so that the LC-NE gate wakes the cortex in
    mid-flight and a second plan is composed, refused or installed."""
    torch.manual_seed(SEED)  # the untrained P_down of each flight draws the same weights
    overrides = {**BOOTSTRAP_STACK, **QUIET, "lcne.theta0": 0.15}
    cfg = apply_overrides(StackConfig(model=tiny_cfg), overrides)
    spec = cfg.spec()
    scenario = make_scenario(seed, ScenarioConfig())
    plant = mock_plant(spec, scenario, ScenarioConfig().altitude_m)
    stack = mission_stack(
        cfg,
        plant,
        scenario,
        models=seeded_models(spec, cfg),
        options=dataclasses.replace(RuntimeOptions(), **BOOTSTRAP_RUNTIME),
        text=HashTextEncoder(spec.d_text),
    )
    ring = stack.buses.i.subscribe("test", capacity=256)
    recorder = RunRecorder(spec, keep_views=False)
    recorder.attach(
        stack,
        expert=PrivilegedExpert(scenario.obstacles_xy, scenario.obstacle_radius_m, ExpertConfig()),
        mixing=MixingConfig(beta=1.0),
        perturbation=PerturbationConfig(),
    )
    result = fly(stack, plant, scenario, MissionConfig(duration_s=8.0))
    log = recorder.finish()
    metrics = episode_metrics(
        "A1.surprise",
        scenario,
        log,
        result,
        stack,
        min_clearance_m=plant.min_clearance_m,
        cfg=EvalConfig(),
    )
    export = metrics.export()
    for name in TIMING:
        export.pop(name)
    return log, export, ring.drain(), stack


def test_a_flight_with_the_window_equals_one_without_it(
    tiny_cfg: ModelConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same seeded mission with the snapshot window and with a stack as before Milestone
    17 (no port: nothing published, the cortex service on its two mailboxes): every decision,
    every tick, the episode's export, the goal packets' verdicts and the interrupts are equal.
    The one difference is the one intended: with the window a keyframe carries its handle."""
    with_window = _mission(tiny_cfg, 1_000_015)

    def build_without(*args: Any, **kwargs: Any) -> Stack:
        stack = build_stack(*args, **kwargs)
        stack.ports.snapshots = None
        return stack

    monkeypatch.setattr(missions_module, "build_stack", build_without)
    without = _mission(tiny_cfg, 1_000_015)
    (log, export, packets, stack), (bare_log, bare_export, bare_packets, bare_stack) = (
        with_window,
        without,
    )
    assert stack.ports.snapshots is not None and bare_stack.ports.snapshots is None
    assert stack.ports.snapshots.read().newest is not None
    _same_log(log.decisions, bare_log.decisions, skip=("compute_ns",))
    _same_log(log.ticks, bare_log.ticks)
    _same_log(log.resources, bare_log.resources)
    assert export == bare_export
    # The flight is one worth comparing: the cortex was woken and answered.
    assert len(packets) == len(bare_packets) >= 1 and export["interrupts"] == len(packets)
    assert stack.cortex is not None and bare_stack.cortex is not None
    stats, bare_stats = stack.cortex.service.stats, bare_stack.cortex.service.stats
    assert stats == bare_stats and stats.submitted >= 2 and stats.unpaired == 0
    for packet, bare in zip(packets, bare_packets, strict=True):
        assert (packet.j, packet.cause, packet.t_us, packet.m) == (
            bare.j,
            bare.cause,
            bare.t_us,
            bare.m,
        )
        assert np.array_equal(packet.z, bare.z)
        assert np.array_equal(packet.sigma_bar_window, bare.sigma_bar_window)
        assert [k.t_cap_us for k in packet.keyframes] == [k.t_cap_us for k in bare.keyframes]
        assert all(k.frame_id >= 0 for k in packet.keyframes)
        assert all(k.frame_id == -1 for k in bare.keyframes)
    assert stack.fast.snapshot_rejects == 0


# ===========================================================================
# 6. The module's place in the stack
# ===========================================================================
def test_the_contract_is_on_the_scanned_fast_path_and_imports_numpy_only() -> None:
    """``contracts/cortical.py`` runs inside the decision step: it is scanned with the fast
    path (no lock, wait or sleep) and, as the contracts layer, imports nothing of the stack
    beyond its own layer."""
    path = package_root() / "contracts" / "cortical.py"
    assert path in fast_path_files()
    source = path.read_text(encoding="utf-8")
    assert blocking_constructs(source) == []
    assert blocking_constructs("import threading\nlock = threading.Lock()") != []  # the control
    allowed = {"__future__", "dataclasses", "math", "typing", "numpy", "numpy.typing"}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            assert {alias.name for alias in node.names} <= allowed
        elif isinstance(node, ast.ImportFrom):
            if node.level == 1:  # a sibling of the contracts layer
                assert node.module in {"clock", "packets", "world"}
            else:
                assert node.level == 0 and node.module in allowed


def test_the_ladder_tells_when_it_last_saw_progress() -> None:
    """``t_progress_us`` is the instant ``T_det`` is counted from: the ladder's start, then
    each progress event; an escalation does not move it."""
    ladder = EscalationLadder(LadderConfig(t_det_us=200_000, n1=0, n2=0), 1_000_000)
    assert ladder.t_progress_us == 1_000_000
    assert ladder.update(1_200_000).level is Level.L3 and ladder.t_progress_us == 1_000_000
    assert ladder.update(1_500_000, progress=True).level is Level.L0
    assert ladder.t_progress_us == 1_500_000
