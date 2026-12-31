# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 17, phase B: metric admission and a VLM planner on doubles.

Seeded tests with controls.

* Admission (brain_vpa.cortex.admission): every reason at its boundary; all refusals listed;
  anchoring at the capture pose of the frame a subgoal names; the approach yaw (Y2, as
  ``MockCortex.aimed``); the split of long and steep legs, only on request and within the
  milestone bound; a task narrows the platform's bounds, never widens them.
* The VLM planner (brain_vpa.cortex.vlm) on the scripted double in virtual time: the request
  rendered with the goals in the snapshot's heading frame and the frames as images; a reply
  admitted and anchored at the snapshot's capture pose (control: the request's newest pose would
  displace it); the repair round with the refusal's reasons; the split once repairs run out;
  the reply budget; cancellation; Proposition 1's token bucket; a request without a snapshot.
* The fallback chain: a VLM without a plan, out of time or failing hands over to the mock; a
  cancellation does not.
* The plan's negative control: without admission a waypoint 30 m out is installed and steers
  the pilot; with it the same subgoal is split into 5 m legs, and one outside the fence never
  reaches the D-bus.
* The wiring: a planner that needs the snapshot or its frames is attached only when the call
  says so, in lockstep and in the process link; missions carry their task; a lockstep mission
  flown by the expert on a VLM double's plan succeeds; the worker's modules load without torch;
  the worker path end to end against the fake server.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from conftest import SEED, rng_for

from brain_vpa.app.assembly import Stack, attach_cortex, build_stack, cortex_service
from brain_vpa.basal_ganglia.escalation import LadderConfig
from brain_vpa.config import BusConfig, ChunkConfig, StackConfig
from brain_vpa.contracts import (
    AllostaticEnvelope,
    CortexSnapshot,
    InterfaceSpec,
    InterruptCause,
    InterruptPacket,
    ShieldConstraintSummary,
    SnapshotWindow,
    SubcorticalStatus,
    TaskSpec,
    anchor_waypoint,
    heading_offset,
)
from brain_vpa.contracts.buses import DBus
from brain_vpa.contracts.packets import EnergyThermalState
from brain_vpa.contracts.rules import PlanRequest
from brain_vpa.contracts.world import Pose
from brain_vpa.cortex.admission import (
    AdmissionBounds,
    AdmissionError,
    AdmissionReason,
    Proposal,
    admit,
)
from brain_vpa.cortex.backends import LlmPlanner, ScriptedBackend
from brain_vpa.cortex.chat import (
    ChatMessage,
    ScriptedChatBackend,
    ScriptedTurn,
    VirtualClock,
)
from brain_vpa.cortex.fake_server import FakeChatServer, FakeReply
from brain_vpa.cortex.planner import (
    FallbackPlanner,
    MissingSnapshot,
    MockCortex,
    PlanCancelled,
    PlanError,
    PlanTimeout,
    PreconditionPlanner,
    mission_planner,
    requires_frames,
    requires_snapshot,
)
from brain_vpa.cortex.prompt import PlanDefaults
from brain_vpa.cortex.text import HashTextEncoder
from brain_vpa.cortex.vlm import (
    VlmPlanner,
    parse_vlm_reply,
    render_vlm_request,
    vlm_mission_planner,
)
from brain_vpa.cortex.worker import plan_and_encode
from brain_vpa.embodiments.quadrotor import MockQuadrotor
from brain_vpa.eval.dagger import BOOTSTRAP_RUNTIME, BOOTSTRAP_STACK
from brain_vpa.eval.expert import PRIMITIVE_NAMES, ExpertConfig, PrivilegedExpert
from brain_vpa.eval.missions import (
    MissionConfig,
    Outcome,
    fly,
    goal_precondition,
    mission_stack,
    mission_task,
    mock_plant,
    seeded_models,
)
from brain_vpa.eval.probe import MixingConfig, PerturbationConfig
from brain_vpa.eval.recorder import RunRecorder
from brain_vpa.eval.registry import ARRIVAL_M, POSE_YAW_RAD, RuntimeOptions, apply_overrides
from brain_vpa.eval.scenarios import ScenarioConfig, make_scenario
from brain_vpa.models import ModelConfig
from brain_vpa.runtime.cortex_link import ProcessCortexLink
from brain_vpa.runtime.fast_loop import FastLoopConfig

ENVELOPE = AllostaticEnvelope(
    energy_budget_j=2e4, theta_max_c=85.0, v_ref_mps=2.0, time_budget_us=60_000_000
)
DEFAULTS = PlanDefaults(envelope=ENVELOPE)
WAYPOINT = np.array([4.0, 0.0, 1.5, 0.0], dtype=np.float32)
INSTRUCTION = "fly to the waypoints"
#: The snapshot's capture pose in most tests: 1 m and 2 m from the origin, at 1.5 m, heading 0.3 rad.
CAPTURE = Pose(np.array([1.0, 2.0, 1.5]), 0.3)
STRAIGHT_AHEAD_SECTOR = 6  # of 12 sectors from -180 deg: [0, 30) deg


# ===========================================================================
# Fixtures
# ===========================================================================
def _summary(spec: InterfaceSpec, free: Sequence[float] | None = None) -> ShieldConstraintSummary:
    ranges = (
        np.full(spec.n_sectors, 8.0, dtype=np.float32)
        if free is None
        else np.asarray(free, dtype=np.float32)
    )
    return ShieldConstraintSummary(
        barrier_points_body_m=np.zeros((0, 3), dtype=np.float32),
        free_range_m=ranges,
        azimuth_min_rad=-math.pi,
        azimuth_max_rad=math.pi,
        retrace_available=True,
    )


def _status(**overrides: Any) -> SubcorticalStatus:
    fields: dict[str, Any] = {
        "k": 2,
        "m": 1,
        "n_milestones": 1,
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


def _snapshot(
    spec: InterfaceSpec,
    *,
    frame_id: int = 40,
    pose: Pose = CAPTURE,
    t_cap_us: int = 4_000_000,
    views: bool = True,
    b: ShieldConstraintSummary | None = None,
) -> CortexSnapshot:
    rng = rng_for(17, frame_id)
    return CortexSnapshot(
        frame_id=frame_id,
        t_cap_us=t_cap_us,
        t_decide_us=t_cap_us + 40_000,
        z=rng.standard_normal(spec.d_latent).astype(spec.latent_dtype),
        pose=pose,
        state=np.zeros(spec.d_state, dtype=np.float32),
        waypoint=WAYPOINT.copy(),
        b=b if b is not None else _summary(spec),
        status=_status(),
        views=rng.random((spec.n_views, *spec.obs_shape), dtype=np.float32) if views else None,
    )


def _request(
    spec: InterfaceSpec,
    *,
    snapshot: CortexSnapshot | None = None,
    keyframes: Sequence[CortexSnapshot] = (),
    newest: Pose | None = None,
    task: TaskSpec | None = None,
    interrupt: bool = True,
) -> PlanRequest:
    snap = snapshot if snapshot is not None else _snapshot(spec)
    packet = None
    if interrupt:
        packet = InterruptPacket(
            j=3,
            cause=InterruptCause.BLOCKED,
            t_us=snap.t_decide_us,
            z=np.array(snap.z),
            m=1,
            sigma_bar_window=np.zeros(spec.sigma_window, dtype=np.float32),
            b=snap.b,
            keyframes=(),
            energy_thermal=EnergyThermalState(energy_j=1.0e5, theta_c=40.0),
        )
    return PlanRequest(
        instruction=INSTRUCTION,
        epoch=3 if interrupt else 0,
        t_us=snap.t_decide_us,
        z_snap=snap.z,
        interrupt=packet,
        pose=newest if newest is not None else snap.pose,
        snapshot=snap,
        keyframes=tuple(keyframes),
        task=task,
        origin="timeout:STALL" if interrupt else "",
    )


def _subgoal(forward: float, left: float = 0.0, up: float = 0.0, **extra: Any) -> dict[str, Any]:
    return {
        "description": "go",
        "subgoal": {"forward_m": forward, "left_m": left, "up_m": up},
        **extra,
    }


def _reply(*milestones: dict[str, Any], **fields: Any) -> str:
    return json.dumps({"milestones": list(milestones), **fields})


def _proposal(
    position: Sequence[float], frame: int | None = None, yaw: float | None = None
) -> Proposal:
    x, y, z = (float(v) for v in position)
    return Proposal("go", (x, y, z), frame, yaw, 20_000_000)


def _admit(
    points: Sequence[Sequence[float]],
    *,
    start: Pose = CAPTURE,
    bounds: AdmissionBounds | None = None,
    summary: ShieldConstraintSummary | None = None,
    split: bool = False,
    frames: dict[int, Pose] | None = None,
) -> Any:
    return admit(
        [_proposal(p) for p in points],
        start=start,
        frames=frames or {},
        summary=summary,
        bounds=bounds or AdmissionBounds(),
        split=split,
    )


def _planner(
    spec: InterfaceSpec, turns: Sequence[ScriptedTurn | str], **kwargs: Any
) -> tuple[VlmPlanner, ScriptedChatBackend, VirtualClock]:
    clock = VirtualClock()
    backend = ScriptedChatBackend(turns)
    return (
        VlmPlanner(backend, spec, DEFAULTS, clock=clock, primitive_names=PRIMITIVE_NAMES, **kwargs),
        backend,
        clock,
    )


# ===========================================================================
# 1. Admission at its boundaries
# ===========================================================================
ORIGIN = Pose(np.array([0.0, 0.0, 1.5]), 0.0)


def _reasons(verdict: Any) -> list[tuple[AdmissionReason, int]]:
    return [(r.reason, r.milestone) for r in verdict.refusals]


def test_the_milestone_count_is_bounded() -> None:
    bounds = AdmissionBounds(max_leg_m=50.0)
    eight = [(0.5 * (i + 1), 0.0, 1.5) for i in range(8)]
    assert _admit(eight, start=ORIGIN, bounds=bounds).admitted
    nine = [*eight, (4.5, 0.0, 1.5)]
    assert _reasons(_admit(nine, start=ORIGIN, bounds=bounds)) == [
        (AdmissionReason.MILESTONE_COUNT, -1)
    ]
    assert _reasons(_admit([], start=ORIGIN, bounds=bounds)) == [
        (AdmissionReason.MILESTONE_COUNT, -1)
    ]
    assert not _admit(eight, start=ORIGIN, bounds=bounds.capped(7)).admitted


@pytest.mark.parametrize(
    ("start", "point", "reason"),
    [
        # The fence: 50 m from the origin passes, a millimetre more is refused.
        (Pose(np.array([47.0, 0.0, 1.5]), 0.0), (50.0, 0.0, 1.5), None),
        (Pose(np.array([47.0, 0.0, 1.5]), 0.0), (50.001, 0.0, 1.5), AdmissionReason.OUTSIDE_FENCE),
        (
            Pose(np.array([0.0, -47.0, 1.5]), 0.0),
            (0.0, -50.001, 1.5),
            AdmissionReason.OUTSIDE_FENCE,
        ),
        # The altitude band [0.3, 10.0] m (from 5 cm off it: the climb bound is 0.1 m).
        (Pose(np.array([0.0, 0.0, 0.35]), 0.0), (1.0, 0.0, 0.3), None),
        (
            Pose(np.array([0.0, 0.0, 0.35]), 0.0),
            (1.0, 0.0, 0.299),
            AdmissionReason.OUTSIDE_ALTITUDE,
        ),
        (Pose(np.array([0.0, 0.0, 9.95]), 0.0), (1.0, 0.0, 10.0), None),
        (
            Pose(np.array([0.0, 0.0, 9.95]), 0.0),
            (1.0, 0.0, 10.001),
            AdmissionReason.OUTSIDE_ALTITUDE,
        ),
        # A leg of 4 m passes, a little more than half a millimetre more is refused.
        (ORIGIN, (2.4, 3.2, 1.5), None),
        (ORIGIN, (2.4, 3.2008, 1.5), AdmissionReason.LEG_TOO_LONG),
        # A climb of 0.1 m passes (1.6 - 1.5 is 0.10000000000000009 in float64), a millimetre
        # more is refused; so is the descent.
        (ORIGIN, (2.0, 0.0, 1.6), None),
        (ORIGIN, (2.0, 0.0, 1.601), AdmissionReason.CLIMB_TOO_STEEP),
        (ORIGIN, (2.0, 0.0, 1.399), AdmissionReason.CLIMB_TOO_STEEP),
    ],
)
def test_each_metric_bound_at_its_boundary(
    start: Pose, point: tuple[float, float, float], reason: AdmissionReason | None
) -> None:
    verdict = _admit([point], start=start)
    if reason is None:
        assert verdict.admitted and verdict.refusals == ()
    else:
        assert _reasons(verdict) == [(reason, 0)]
        assert verdict.message().startswith("milestone 1: ")


def test_every_refusal_is_listed_and_legs_run_from_milestone_to_milestone() -> None:
    """The second leg is measured from the first milestone, not from the start: 4 m then 4 m
    passes; and three faults on three milestones are all named."""
    assert _admit([(4.0, 0.0, 1.5), (8.0, 0.0, 1.5)], start=ORIGIN).admitted
    verdict = _admit([(4.0, 0.0, 1.5), (60.0, 0.0, 1.5), (61.0, 0.0, 11.0)], start=ORIGIN)
    assert _reasons(verdict) == [
        (AdmissionReason.OUTSIDE_FENCE, 1),
        (AdmissionReason.LEG_TOO_LONG, 1),
        (AdmissionReason.OUTSIDE_FENCE, 2),
        (AdmissionReason.OUTSIDE_ALTITUDE, 2),
        (AdmissionReason.CLIMB_TOO_STEEP, 2),
    ]
    assert "60.00 m from the origin" in verdict.message() and "56.00 m long" in verdict.message()
    assert not verdict.splittable


def test_the_first_leg_may_not_head_into_a_blocked_sector(spec: InterfaceSpec) -> None:
    """A3 at planning time: straight ahead (sector 6) with 0.99 m free is refused; 1.0 m passes;
    the check reads the first leg only (control: a second leg into the same direction passes);
    an unobserved bearing and a first milestone on the vehicle pass, as on the D-bus."""
    blocked = [8.0] * spec.n_sectors
    blocked[STRAIGHT_AHEAD_SECTOR] = 0.99
    verdict = _admit([(2.0, 0.5, 1.5)], start=ORIGIN, summary=_summary(spec, blocked))
    assert _reasons(verdict) == [(AdmissionReason.FIRST_LEG_BLOCKED, 0)]
    assert "0.99 m of free range" in verdict.message()
    blocked[STRAIGHT_AHEAD_SECTOR] = 1.0
    assert _admit([(2.0, 0.5, 1.5)], start=ORIGIN, summary=_summary(spec, blocked)).admitted
    blocked[STRAIGHT_AHEAD_SECTOR] = 0.2
    summary = _summary(spec, blocked)
    assert _admit([(0.0, 2.0, 1.5), (2.0, 2.5, 1.5)], start=ORIGIN, summary=summary).admitted
    assert _admit([(0.0, 0.0, 1.5)], start=ORIGIN, summary=summary).admitted  # no bearing
    # The sector is the first leg's bearing in the body frame: turned 90 deg left, a leg to +y
    # is straight ahead.
    turned = Pose(np.array([0.0, 0.0, 1.5]), math.pi / 2)
    assert not _admit([(-0.5, 2.0, 1.5)], start=turned, summary=summary).admitted
    half = ShieldConstraintSummary(
        barrier_points_body_m=np.zeros((0, 3), dtype=np.float32),
        free_range_m=np.full(6, 0.1, dtype=np.float32),
        azimuth_min_rad=-math.pi / 2,
        azimuth_max_rad=math.pi / 2,
        retrace_available=False,
    )
    assert _admit([(-2.0, 0.0, 1.5)], start=ORIGIN, summary=half).admitted  # behind: unobserved
    assert not _admit([(2.0, 0.0, 1.5)], start=ORIGIN, summary=half).admitted


def test_unknown_frames_and_values_that_are_not_finite_are_refused() -> None:
    frames = {40: CAPTURE, 35: ORIGIN}
    verdict = admit(
        [
            _proposal((1.0, 0.0, 0.0), frame=41),
            _proposal((math.nan, 0.0, 0.0), frame=40),
            _proposal((1.0, 0.0, 0.0), frame=40, yaw=math.inf),
        ],
        start=CAPTURE,
        frames=frames,
        summary=None,
        bounds=AdmissionBounds(),
    )
    assert _reasons(verdict) == [
        (AdmissionReason.UNKNOWN_FRAME, 0),
        (AdmissionReason.NOT_FINITE, 1),
        (AdmissionReason.NOT_FINITE, 2),
    ]
    assert "frame 41 is not one of the frames shown (35, 40)" in verdict.message()


def test_a_subgoal_is_anchored_at_the_capture_pose_of_its_frame() -> None:
    """The same offset names three places: in the snapshot's heading frame, in an older
    keyframe's, and as an odometry point; each is where its frame puts it."""
    keyframe = Pose(np.array([-1.0, 1.0, 1.5]), -0.4)
    frames = {40: CAPTURE, 35: keyframe}
    proposals = [
        _proposal((2.0, 0.5, 0.0), frame=40),
        _proposal((2.0, 0.5, 0.0), frame=35),
        _proposal((3.0, 2.0, 1.5)),
    ]
    verdict = admit(
        proposals, start=CAPTURE, frames=frames, summary=None, bounds=AdmissionBounds(max_leg_m=8.0)
    )
    assert verdict.plan is not None
    points = verdict.plan.waypoints
    assert points[0, :3] == pytest.approx(anchor_waypoint(CAPTURE, [2.0, 0.5, 0.0])[:3], abs=1e-12)
    assert points[1, :3] == pytest.approx(anchor_waypoint(keyframe, [2.0, 0.5, 0.0])[:3], abs=1e-12)
    assert points[2, :3] == pytest.approx([3.0, 2.0, 1.5], abs=1e-12)
    assert np.linalg.norm(points[0, :3] - points[1, :3]) > 1.0  # the frame matters
    assert heading_offset(CAPTURE, points[0])[:3] == pytest.approx([2.0, 0.5, 0.0], abs=1e-12)


def test_a_milestone_faces_its_approach_leg_as_the_mock_planner_aims() -> None:
    """Y2: each yaw is the bearing of the leg that reaches the milestone; a leg shorter than
    1 m keeps the stated yaw, else the heading before it; the same points aimed by
    ``MockCortex.aimed`` get the same yaws."""
    points = [(3.0, 0.0, 1.5), (3.0, 3.0, 1.5), (3.2, 3.3, 1.5), (3.4, 3.6, 1.5)]
    stated = [None, None, None, 0.7]
    verdict = admit(
        [_proposal(p, yaw=y) for p, y in zip(points, stated, strict=True)],
        start=ORIGIN,
        frames={},
        summary=None,
        bounds=AdmissionBounds(),
    )
    assert verdict.plan is not None
    yaws = verdict.plan.waypoints[:, 3]
    assert yaws[0] == pytest.approx(0.0) and yaws[1] == pytest.approx(math.pi / 2)
    assert yaws[2] == pytest.approx(
        math.pi / 2
    )  # a short leg without a stated yaw keeps the heading
    assert yaws[3] == pytest.approx(0.7)  # a short leg with one turns to it
    mock = MockCortex([(*p, 0.0) for p in points])
    aimed = mock.aimed([("fly", (*p, 0.0)) for p in points[:3]], ORIGIN)
    assert [w[3] for _, w in aimed][:2] == pytest.approx(list(yaws[:2]))


def test_long_and_steep_legs_split_only_on_request_and_within_the_bound() -> None:
    long_leg = [(12.0, 0.0, 1.5)]
    refused = _admit(long_leg, start=ORIGIN)
    assert _reasons(refused) == [(AdmissionReason.LEG_TOO_LONG, 0)] and refused.splittable
    split = _admit(long_leg, start=ORIGIN, split=True)
    assert split.plan is not None and split.plan.split
    points = split.plan.waypoints
    assert np.allclose(points[:, :3], [[4.0, 0.0, 1.5], [8.0, 0.0, 1.5], [12.0, 0.0, 1.5]])
    assert list(split.plan.descriptions) == [
        "go (part 1 of 3)",
        "go (part 2 of 3)",
        "go (part 3 of 3)",
    ]
    assert split.plan.sources == (0, 0, 0) and np.allclose(points[:, 3], 0.0)
    exact = _admit([(8.0, 0.0, 1.5)], start=ORIGIN, split=True)
    assert exact.plan is not None and exact.plan.waypoints.shape[0] == 2  # 4 m and 4 m
    steep = _admit([(1.0, 0.0, 1.75)], start=ORIGIN, split=True)
    assert steep.plan is not None and steep.plan.waypoints.shape[0] == 3  # 0.25 m in 3 steps
    legs = np.diff(np.vstack([[0.0, 0.0, 1.5], steep.plan.waypoints[:, :3]]), axis=0)
    assert np.all(np.abs(legs[:, 2]) <= 0.1 + 1e-12)
    too_many = _admit([(33.0, 0.0, 1.5)], start=ORIGIN, split=True)
    assert _reasons(too_many)[0] == (AdmissionReason.MILESTONE_COUNT, -1)
    assert "gives 9 milestones" in too_many.message()
    fence = _admit(
        [(4.0, 0.0, 1.5), (55.0, 0.0, 1.5)], start=Pose(np.array([0.0, 0.0, 1.5]), 0.0), split=True
    )
    assert not fence.admitted  # outside the fence: no split resolves it


def test_a_bound_is_met_within_float64_rounding() -> None:
    """The calibrated leg of 4.0 m is the mission's own: a stated 4.0 m must pass however
    anchoring rounds it, and a split must not add a part to a leg it leaves whole."""
    capture = Pose(
        np.array([-18.86721315418148, -15.028668940017443, 1.5682497658774521]), 0.9248189764942678
    )
    point = anchor_waypoint(capture, [4.0, 0.0, 0.0])
    raw = math.hypot(point[0] - capture.position_m[0], point[1] - capture.position_m[1])
    assert raw > 4.0  # the control: float64 puts the stated 4.0 m past the bound
    verdict = _admit([tuple(point[:3])], start=capture)
    assert verdict.admitted and verdict.plan is not None and verdict.plan.waypoints.shape[0] == 1
    level = Pose(np.array([0.3, -0.2, 1.5]), 0.0)
    up = anchor_waypoint(level, [2.0, 0.0, 0.1])
    assert float(up[2]) - 1.5 > 0.1  # the control for the climb
    assert _admit([tuple(up[:3])], start=level).admitted
    # A long first leg forces the split; the second leg is 4.000000000000001 m in float64.
    first = np.array([12.0, 0.0, 1.5])
    second = anchor_waypoint(Pose(first, -3.13), [4.0, 0.0, 0.0])[:3]
    assert (
        math.hypot(*(second[:2] - first[:2])) > 4.0
        and math.ceil(math.hypot(*(second[:2] - first[:2])) / 4.0) == 2
    )
    split = _admit([tuple(first), tuple(second)], start=ORIGIN, split=True)
    assert split.plan is not None and split.plan.sources == (0, 0, 0, 1)  # 3 parts, then 1


def test_a_task_narrows_the_bounds_and_never_widens_them() -> None:
    bounds = AdmissionBounds()
    task = TaskSpec(instruction=INSTRUCTION, fence_radius_m=10.0, altitude_band_m=(1.0, 3.0))
    narrow = bounds.narrowed(task)
    assert (narrow.fence_radius_m, narrow.altitude_band_m) == (10.0, (1.0, 3.0))
    wide = bounds.narrowed(
        TaskSpec(instruction=INSTRUCTION, fence_radius_m=500.0, altitude_band_m=(0.0, 100.0))
    )
    assert (wide.fence_radius_m, wide.altitude_band_m) == (50.0, (0.3, 10.0))
    assert bounds.narrowed(None) is bounds
    with pytest.raises(PlanError, match="leaves no altitude"):
        bounds.narrowed(TaskSpec(instruction=INSTRUCTION, altitude_band_m=(20.0, 30.0)))
    for bad in (
        {"max_leg_m": 0.0},
        {"altitude_band_m": (2.0, 1.0)},
        {"max_milestones": 0},
        {"fence_radius_m": math.inf},
    ):
        with pytest.raises(ValueError):
            AdmissionBounds(**bad)


# ===========================================================================
# 2. Rendering and parsing
# ===========================================================================
def test_the_request_is_rendered_in_the_snapshots_heading_frame(spec: InterfaceSpec) -> None:
    keyframes = [
        _snapshot(
            spec,
            frame_id=fid,
            pose=Pose(np.array([1.0 - 0.2 * k, 2.0, 1.5]), 0.3 - 0.05 * k),
            t_cap_us=4_000_000 - 200_000 * k,
        )
        for k, fid in ((3, 34), (2, 36), (1, 38))
    ]
    goals = np.array([[4.0, 0.0, 1.5, 0.0], [6.0, 3.0, 1.5, 0.0]])
    task = TaskSpec(instruction=INSTRUCTION, goals=goals)
    request = _request(spec, keyframes=keyframes, task=task)
    prompt = render_vlm_request(request, spec, AdmissionBounds(), primitive_names=PRIMITIVE_NAMES)
    system, user = prompt.messages
    assert not system.images and "Reply with one JSON object" in system.text
    for needle in (
        "at most 8 milestones",
        "at most 4.0 m long and 0.1 m up or down",
        "within 50 m",
        "between 0.3 m and 10.0 m",
        "below 1.0 m",
        "0=hold; 1=forward",
        "frame 40, the newest",
    ):
        assert needle in system.text, needle
    text = user.text
    for goal, index in ((goals[0], 1), (goals[1], 2)):
        fwd, left, up, _ = heading_offset(CAPTURE, goal)
        assert f"{index}: forward {fwd:.2f} m, left {left:.2f} m, up {up:.2f} m" in text
    assert "Interrupt: BLOCKED (epoch 3), requested by timeout:STALL" in text
    assert (
        "ladder L3, attempt 1, waiting for your plan, holding; 6.0 s since the last progress"
        in text
    )
    assert "12 sectors of 30 deg from -180 deg" in text and "a retrace path exists" in text
    # The images: the snapshot's colour and depth, then the two newest keyframes' colour.
    labels = [image.label for image in user.images]
    assert labels == ["frame 40 colour", "frame 40 depth", "frame 36 colour", "frame 38 colour"]
    assert prompt.frame_ids == (40, 36, 38)
    fwd, left, _, dyaw = heading_offset(
        CAPTURE, np.array([*keyframes[1].pose.position_m, keyframes[1].pose.yaw_rad])
    )
    assert (
        f"Frame 36, captured 0.4 s before frame 40, from forward {fwd:.2f} m, left {left:.2f} m"
        in text
    )
    assert f"heading {math.degrees(dyaw):+.0f} deg" in text
    no_keyframes = render_vlm_request(request, spec, AdmissionBounds(), keyframe_images=0)
    assert no_keyframes.frame_ids == (40,) and len(no_keyframes.user.images) == 2
    with pytest.raises(MissingSnapshot):
        render_vlm_request(
            _request(spec, snapshot=_snapshot(spec, views=False)), spec, AdmissionBounds()
        )


@pytest.mark.parametrize(
    ("milestone", "match"),
    [
        ({"description": "go"}, "exactly one of subgoal and odom_m"),
        ({**_subgoal(1.0), "odom_m": {"x": 1, "y": 0, "z": 1.5}}, "exactly one of"),
        ({"description": "go", "subgoal": {"forward_m": 1.0, "left_m": 0.0}}, "needs up_m"),
        ({"description": "go", "subgoal": [1.0, 0.0, 0.0]}, "must be an object"),
        (_subgoal(1.0, frame_id="40"), "frame_id must be the id"),
        (_subgoal(1.0, frame_id=-1), "frame_id must be the id"),
        (
            {"description": "go", "odom_m": {"x": 1, "y": 0, "z": 1.5}, "frame_id": 40},
            "takes no frame_id",
        ),
        (_subgoal(1.0, yaw_rad="left"), "yaw_rad must be a finite number"),
        (_subgoal(1.0, dwell_timeout_s=0.0), "must be >= 0.1"),
        ({"subgoal": {"forward_m": 1, "left_m": 0, "up_m": 0}}, "description must be"),
    ],
)
def test_a_malformed_reply_names_its_fault(
    spec: InterfaceSpec, milestone: dict[str, Any], match: str
) -> None:
    with pytest.raises(PlanError, match=match):
        parse_vlm_reply(_reply(milestone), spec, DEFAULTS, default_frame=40, max_milestones=8)


def test_a_reply_parses_its_subgoals_and_plan_fields(spec: InterfaceSpec) -> None:
    text = "Here you go: " + _reply(
        _subgoal(2.0, 0.5, 0.0, dwell_timeout_s=8),
        _subgoal(1.0, frame_id=36, yaw_rad=0.5),
        {"description": "home", "odom_m": {"x": 0.0, "y": 0.0, "z": 1.5}},
        ttl_s=4,
        shield_param_index=1,
        enabled_primitives=[0, 1, 5],
    )
    reply = parse_vlm_reply(text, spec, DEFAULTS, default_frame=40, max_milestones=8)
    assert [(p.frame_id, p.position_m, p.yaw_rad) for p in reply.proposals] == [
        (40, (2.0, 0.5, 0.0), None),
        (36, (1.0, 0.0, 0.0), 0.5),
        (None, (0.0, 0.0, 1.5), None),
    ]
    assert reply.proposals[0].dwell_timeout_us == 8_000_000
    assert reply.proposals[1].dwell_timeout_us == DEFAULTS.dwell_timeout_us
    assert (reply.ttl_us, reply.shield_param_index, reply.enabled_primitives) == (
        4_000_000,
        1,
        (0, 1, 5),
    )
    with pytest.raises(PlanError, match="at most 2 milestones"):
        parse_vlm_reply(text, spec, DEFAULTS, default_frame=40, max_milestones=2)
    with pytest.raises(PlanError, match="no JSON object"):
        parse_vlm_reply("I would fly north.", spec, DEFAULTS, default_frame=40, max_milestones=8)


# ===========================================================================
# 3. The VLM planner on the scripted double
# ===========================================================================
def test_an_admitted_plan_is_anchored_at_the_snapshots_capture_pose(spec: InterfaceSpec) -> None:
    """The vehicle moved 0.6 m and turned 0.2 rad between the snapshot and the request: the
    plan's waypoint is where the snapshot's heading frame puts the subgoal. Control: anchored
    at the request's newest pose it would be 0.58 m elsewhere."""
    newest = Pose(CAPTURE.position_m + np.array([0.6, 0.0, 0.0]), CAPTURE.yaw_rad + 0.2)
    request = _request(spec, newest=newest)
    planner, backend, clock = _planner(
        spec,
        [
            ScriptedTurn(
                reply=_reply(_subgoal(3.0, 0.5)), latency_us=2_400_000, completion_tokens=40
            )
        ],
    )
    response = planner.plan(request)
    (milestone,) = response.milestones
    assert milestone.waypoint is not None
    waypoint = np.array(milestone.waypoint)
    right = anchor_waypoint(CAPTURE, [3.0, 0.5, 0.0])
    assert waypoint[:3] == pytest.approx(right[:3], abs=1e-12)
    assert waypoint[3] == pytest.approx(math.atan2(right[1] - 2.0, right[0] - 1.0), abs=1e-12)
    wrong = anchor_waypoint(newest, [3.0, 0.5, 0.0])
    assert np.linalg.norm(wrong[:3] - right[:3]) == pytest.approx(0.5818, abs=1e-4)
    assert (response.tokens, response.ttl_us, response.shield_param_index) == (40, 5_000_000, 0)
    trace = planner.last_trace
    assert trace is not None and trace.outcome == "admitted" and trace.frames == (40,)
    assert trace.elapsed_us == clock.now_us() == 2_400_000 and len(trace.attempts) == 1
    assert trace.images == 2 and trace.epoch == 3
    assert len(backend.calls) == 1 and len(backend.calls[0].messages) == 2


def test_a_refused_plan_is_repaired_with_its_reasons(spec: InterfaceSpec) -> None:
    turns = [_reply(_subgoal(70.0)), _reply(_subgoal(3.0))]
    planner, backend, _ = _planner(spec, turns)
    response = planner.plan(_request(spec))
    assert len(backend.calls) == 2
    repair = backend.calls[1].messages
    assert [m.role for m in repair] == ["system", "user", "assistant", "user"]
    assert repair[2].text == turns[0]
    assert "Your plan was refused: milestone 1:" in repair[3].text
    assert "outside the fence of 50.00 m" in repair[3].text and "more than 4.00 m" in repair[3].text
    assert response.milestones[0].waypoint is not None
    trace = planner.last_trace
    assert trace is not None and [a.outcome.split(":")[0] for a in trace.attempts] == [
        "refused",
        "admitted",
    ]


def test_an_unparsable_reply_is_repaired_and_a_cut_reply_is_told_so(spec: InterfaceSpec) -> None:
    planner, backend, _ = _planner(
        spec, [ScriptedTurn(reply=_reply(_subgoal(3.0)), fault="truncated"), _reply(_subgoal(3.0))]
    )
    planner.plan(_request(spec))
    assert "cut off at the token limit" in backend.calls[1].messages[-1].text
    twice, _, _ = _planner(spec, ["I would fly north.", "Still north."])
    with pytest.raises(
        AdmissionError, match="no admissible plan after 2 attempts: the reply contains no JSON"
    ):
        twice.plan(_request(spec))
    assert twice.last_trace is not None and twice.last_trace.outcome == "unparsable"


def test_legs_still_too_long_after_the_repairs_are_split(spec: InterfaceSpec) -> None:
    planner, backend, _ = _planner(spec, [_reply(_subgoal(12.0))])
    response = planner.plan(_request(spec))
    assert len(backend.calls) == 2  # the repair was asked for first
    assert len(response.milestones) == 3
    points = np.array([m.waypoint for m in response.milestones])
    assert points[-1, :3] == pytest.approx(anchor_waypoint(CAPTURE, [12.0, 0.0, 0.0])[:3], abs=1e-9)
    trace = planner.last_trace
    assert trace is not None and trace.outcome == "split" and "12.00 m long" in (trace.error or "")
    no_split, _, _ = _planner(spec, [_reply(_subgoal(12.0))], bounds=AdmissionBounds(split=False))
    with pytest.raises(AdmissionError) as raised:
        no_split.plan(_request(spec))
    assert [r.reason for r in raised.value.refusals] == [AdmissionReason.LEG_TOO_LONG]


def test_the_reply_budget_ends_a_plan(spec: InterfaceSpec) -> None:
    """A first call of 7 s and a repair of 7 s overrun the 12 s budget: the plan ends at 12 s
    with PlanTimeout. Control: a repair of 4.9 s arrives."""
    turns = [
        ScriptedTurn(reply=_reply(_subgoal(70.0)), latency_us=7_000_000),
        ScriptedTurn(reply=_reply(_subgoal(3.0)), latency_us=7_000_000),
    ]
    planner, _, clock = _planner(spec, turns)
    with pytest.raises(PlanTimeout):
        planner.plan(_request(spec))
    assert clock.now_us() == 12_000_000
    assert planner.last_trace is not None and planner.last_trace.outcome == "timeout"
    fast = [turns[0], ScriptedTurn(reply=_reply(_subgoal(3.0)), latency_us=4_900_000)]
    planner, _, clock = _planner(spec, fast)
    planner.plan(_request(spec))
    assert clock.now_us() == 11_900_000


def test_a_cancelled_plan_raises_and_the_chain_does_not_fall_back(spec: InterfaceSpec) -> None:
    planner, _, clock = _planner(
        spec, [ScriptedTurn(reply=_reply(_subgoal(3.0)), latency_us=5_000_000)]
    )
    clock.at(1_000_000, planner.cancel)
    mock = MockCortex([(4.0, 0.0, 1.5, 0.0)])
    chain = FallbackPlanner((planner, mock), names=("vlm", "mock"))
    with pytest.raises(PlanCancelled):
        chain.plan(_request(spec))
    assert clock.now_us() == 1_000_000 and mock.calls == 0 and chain.last_index is None
    assert planner.last_trace is not None and planner.last_trace.outcome == "cancelled"
    planner.cancel()  # nothing to cancel: harmless


def test_the_chain_falls_back_when_the_vlm_has_no_plan(spec: InterfaceSpec) -> None:
    turns = [
        ScriptedTurn(reply="{}", fault="error"),
        "no plan",
        "no plan either",
        ScriptedTurn(reply=_reply(_subgoal(3.0)), latency_us=20_000_000),
    ]
    planner, _, _ = _planner(spec, turns)
    mock = MockCortex([(4.0, 0.0, 1.5, 0.0)])
    chain = FallbackPlanner((planner, mock), names=("vlm", "mock"))
    for expected in ("HTTP 500", "no admissible plan", "past its deadline|no reply"):
        response = chain.plan(_request(spec))
        assert chain.last_index == 1 and response.milestones[0].description == "fly to waypoint 1"
        assert re.search(expected, chain.errors[-1]), chain.errors[-1]
    assert chain.answered == [0, 3] and chain.failures == 0
    assert chain.requires_snapshot and chain.requires_frames
    lone = FallbackPlanner((planner,), names=("vlm",))
    with pytest.raises(PlanError, match="every planner failed: vlm:"):
        lone.plan(_request(spec))
    assert lone.failures == 1
    with pytest.raises(ValueError):
        FallbackPlanner((planner, mock), names=("same", "same"))


def test_proposition_1_spaces_the_calls(spec: InterfaceSpec) -> None:
    """At 20 passes per second, a reply of 100 tokens makes the next plan wait about 5 s before
    its call (the bucket's burst of 8 passes aside); a budget of 0 denies the cortex."""
    budget = [20.0]
    turns = [ScriptedTurn(reply=_reply(_subgoal(3.0)), latency_us=1_000_000, completion_tokens=100)]
    planner, backend, clock = _planner(
        spec, turns, pass_budget=lambda: budget[0], reply_budget_us=30_000_000
    )
    planner.plan(_request(spec))
    first_end = clock.now_us()
    assert planner.last_trace is not None and planner.last_trace.waited_us == 0
    planner.plan(_request(spec))
    waited = planner.last_trace.waited_us if planner.last_trace else -1
    assert 4_500_000 <= waited <= 5_100_000
    assert clock.now_us() == first_end + waited + 1_000_000
    budget[0] = 0.0
    with pytest.raises(PlanError, match="denied cortical compute"):
        planner.plan(_request(spec))
    assert len(backend.calls) == 2


def test_a_request_without_its_snapshot_or_frames_is_refused(spec: InterfaceSpec) -> None:
    planner, backend, _ = _planner(spec, [_reply(_subgoal(3.0))])
    bare = dataclasses.replace(_request(spec), snapshot=None)
    with pytest.raises(MissingSnapshot, match="require_snapshot=True and frames=True"):
        planner.plan(bare)
    with pytest.raises(MissingSnapshot):
        planner.plan(_request(spec, snapshot=_snapshot(spec, views=False)))
    assert backend.calls == []
    assert VlmPlanner.requires_snapshot and VlmPlanner.requires_frames
    narrow = TaskSpec(instruction=INSTRUCTION, fence_radius_m=3.0)
    with pytest.raises(AdmissionError, match=r"outside the fence of 3\.00 m"):
        planner.plan(_request(spec, task=narrow))


# ===========================================================================
# 4. The negative control: a far waypoint with and without admission
# ===========================================================================
def _scripted_stack(tiny_cfg: ModelConfig) -> Stack:
    cfg = StackConfig(
        model=tiny_cfg,
        ladder=LadderConfig(t_det_us=60_000_000),
        fast=FastLoopConfig(cortex_link_required=False, gate_threshold=1.0e9),
        bus=BusConfig(refractory_us=100_000),
        chunk=ChunkConfig(latency_ticks=2),
    )
    plant = MockQuadrotor(cfg.spec(), np.zeros((0, 2)))
    return build_stack(cfg, plant, models=seeded_models(cfg.spec(), cfg))


def _goal_slots(stack: Stack, seconds: float) -> list[np.ndarray]:
    reports = (
        stack.lockstep()
        .run(round(seconds * 1e6 / stack.schedule.delta_b_us), keep_reports=True)
        .reports
    )
    assert reports
    snapshots = stack.ports.snapshots
    assert snapshots is not None
    newest = snapshots.read().newest
    assert newest is not None
    return [newest.state[9:13].copy()]


def test_without_admission_a_waypoint_30_m_out_is_installed(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    """The text planner parses a waypoint 30 m ahead and the D-bus installs it: the pilot's goal
    slots read 30 m. With admission the same goal as a subgoal is split into eight legs of
    3.75 m (the first waypoint 3.75 m ahead; eight is the most a plan may have), and a subgoal
    outside the fence never reaches the D-bus."""
    torch.manual_seed(SEED)
    text_plan = json.dumps(
        {"milestones": [{"description": "far", "waypoint": [30.0, 0.0, 1.5, 0.0]}]}
    )
    stack = _scripted_stack(tiny_cfg)
    attach_cortex(
        stack,
        LlmPlanner(ScriptedBackend([text_plan]), stack.spec, DEFAULTS),
        instruction=INSTRUCTION,
    )
    (slots,) = _goal_slots(stack, 4.0)  # past the modelled deliberation: 0.1 s + tokens / 20 per s
    active = stack.buses.d.active()
    assert stack.buses.d.stats().installed == 1 and active is not None  # the control
    assert active.goal_features is not None
    assert active.goal_features[0] == pytest.approx([30.0, 0.0, 1.5, 0.0])
    assert float(np.hypot(slots[0], slots[1])) > 25.0  # the pilot is steered 30 m out
    torch.manual_seed(SEED)
    stack = _scripted_stack(tiny_cfg)
    vlm = VlmPlanner(
        ScriptedChatBackend([_reply(_subgoal(30.0))]), stack.spec, DEFAULTS, clock=VirtualClock()
    )
    attach_cortex(stack, vlm, instruction=INSTRUCTION, frames=True, require_snapshot=True)
    _goal_slots(stack, 4.0)  # past the modelled deliberation: 0.1 s + tokens / 20 per s
    active = stack.buses.d.active()
    assert active is not None and active.goal_features is not None and active.n_milestones == 8
    assert active.goal_features[0, :3] == pytest.approx([3.75, 0.0, 1.5], abs=1e-5)
    assert active.goal_features[-1, :3] == pytest.approx([30.0, 0.0, 1.5], abs=1e-5)
    assert vlm.last_trace is not None and vlm.last_trace.outcome == "split"
    torch.manual_seed(SEED)
    stack = _scripted_stack(tiny_cfg)
    vlm = VlmPlanner(
        ScriptedChatBackend([_reply(_subgoal(60.0))]), stack.spec, DEFAULTS, clock=VirtualClock()
    )
    link = attach_cortex(stack, vlm, instruction=INSTRUCTION, frames=True, require_snapshot=True)
    stack.lockstep().run(round(0.6e6 / stack.schedule.delta_b_us))
    assert link.service.stats.plan_errors == 1 and link.service.stats.submitted == 0
    assert stack.buses.d.active() is None and stack.buses.d.stats().installed == 0


# ===========================================================================
# 5. The wiring
# ===========================================================================
def test_a_planner_that_needs_the_snapshot_is_attached_only_when_the_call_says_so(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    vlm = VlmPlanner(ScriptedChatBackend(["{}"]), spec, DEFAULTS, clock=VirtualClock())
    wrapped = PreconditionPlanner(
        FallbackPlanner((vlm, MockCortex([(4.0, 0.0, 1.5, 0.0)]))),
        goal_precondition(spec.d_state, ARRIVAL_M, POSE_YAW_RAD),
    )
    assert requires_snapshot(wrapped) and requires_frames(wrapped)
    assert not requires_snapshot(MockCortex([(4.0, 0.0, 1.5, 0.0)])) and not requires_snapshot(
        mission_planner
    )
    assert requires_snapshot(vlm_mission_planner) and requires_frames(vlm_mission_planner)
    for settings, match in (
        ({}, "frames=True"),
        ({"frames": True}, "require_snapshot=True"),
        ({"require_snapshot": True}, "frames=True"),
    ):
        stack = _scripted_stack(tiny_cfg)
        with pytest.raises(ValueError, match=match):
            attach_cortex(stack, wrapped, instruction=INSTRUCTION, **settings)
    stack = _scripted_stack(tiny_cfg)
    link = attach_cortex(
        stack, wrapped, instruction=INSTRUCTION, frames=True, require_snapshot=True
    )
    assert link.service.requires_snapshot and link.service.passes_frames
    # The process link refuses before it starts a worker.
    stack = _scripted_stack(tiny_cfg)
    service = cortex_service(stack, instruction=INSTRUCTION)
    with pytest.raises(ValueError, match="frames=True"):
        ProcessCortexLink(
            service,
            stack.clock.now_us,
            planner_path="brain_vpa.cortex.vlm:vlm_mission_planner",
            planner_kwargs={},
        )
    ProcessCortexLink(
        service,
        stack.clock.now_us,
        planner_path="brain_vpa.cortex.planner:mission_planner",
        planner_kwargs={},
    ).stop()


def test_missions_carry_their_task(tiny_cfg: ModelConfig) -> None:
    torch.manual_seed(SEED)
    cfg = apply_overrides(StackConfig(model=tiny_cfg), {**BOOTSTRAP_STACK})
    scenario = make_scenario(1_000_003, ScenarioConfig())
    plant = mock_plant(cfg.spec(), scenario, ScenarioConfig().altitude_m)
    stack = mission_stack(
        cfg,
        plant,
        scenario,
        models=seeded_models(cfg.spec(), cfg),
        options=dataclasses.replace(RuntimeOptions(), **BOOTSTRAP_RUNTIME),
    )
    stack.lockstep().run(10)
    assert stack.cortex is not None
    request = stack.cortex.service.snapshot_request()
    assert request is not None and request.task is not None and request.task.goals is not None
    assert np.array_equal(request.task.goals, np.asarray(scenario.waypoints, dtype=np.float64))
    assert (
        request.snapshot is not None and request.snapshot.views is None
    )  # the mock reads no frames
    assert mission_task(scenario).instruction == scenario.instruction


def _goal_follower(messages: Sequence[ChatMessage]) -> str:
    """What a perfect VLM would answer: the task's next goal, read from the prompt alone."""
    match = re.search(
        r"1: forward (-?\d+\.\d+) m, left (-?\d+\.\d+) m, up (-?\d+\.\d+) m", messages[1].text
    )
    assert match is not None, messages[1].text
    forward, left, up = (float(v) for v in match.groups())
    return _reply(
        {
            "description": "reach the goal",
            "subgoal": {"forward_m": forward, "left_m": left, "up_m": up},
        }
    )


def test_a_lockstep_mission_flies_a_vlm_doubles_plan(tiny_cfg: ModelConfig) -> None:
    """The expert flies whatever milestone is active. With a VLM double that reads the task's
    goal off the prompt and answers it as a subgoal, the installed waypoint is the scenario's
    to the prompt's centimetre and the mission succeeds, as with the mock planner."""
    torch.manual_seed(SEED)
    overrides = {**BOOTSTRAP_STACK, "attenuation.sigma_lo": 1.0e8, "attenuation.sigma_crit": 1.0e9}
    cfg = apply_overrides(StackConfig(model=tiny_cfg), overrides)
    spec = cfg.spec()
    scenario = make_scenario(1_000_003, ScenarioConfig(p_blocker=0.0))
    plant = mock_plant(spec, scenario, ScenarioConfig().altitude_m)
    backend = ScriptedChatBackend(
        [ScriptedTurn(reply=_goal_follower, latency_us=(500_000, 3_000_000))], seed=17
    )
    vlm = VlmPlanner(backend, spec, DEFAULTS, clock=VirtualClock(), primitive_names=PRIMITIVE_NAMES)
    stack = mission_stack(
        cfg,
        plant,
        scenario,
        models=seeded_models(spec, cfg),
        options=dataclasses.replace(RuntimeOptions(), **BOOTSTRAP_RUNTIME),
        text=HashTextEncoder(spec.d_text),
        cortex=vlm,
    )
    recorder = RunRecorder(spec, keep_views=False)
    recorder.attach(
        stack,
        expert=PrivilegedExpert(scenario.obstacles_xy, scenario.obstacle_radius_m, ExpertConfig()),
        mixing=MixingConfig(beta=1.0),
        perturbation=PerturbationConfig(),
    )
    result = fly(stack, plant, scenario, MissionConfig(duration_s=12.0))
    log = recorder.finish()
    assert result.outcome is Outcome.SUCCESS
    assert vlm.last_trace is not None and vlm.last_trace.outcome == "admitted"
    installed = log.decisions.waypoint[np.isfinite(log.decisions.waypoint).all(axis=1)]
    goal = np.asarray(scenario.waypoints[0])
    assert np.linalg.norm(installed[0, :3] - goal[:3]) < 0.01  # two decimals in the prompt
    assert abs(math.remainder(float(installed[0, 3]) - float(goal[3]), 2 * math.pi)) < 0.01
    first_call = backend.calls[0].messages[1]
    assert len(first_call.images) == 2 and "Situation: mission start" in first_call.text


def test_the_worker_modules_load_without_torch() -> None:
    code = (
        "import sys\n"
        "import brain_vpa.cortex.vlm, brain_vpa.cortex.chat, brain_vpa.cortex.admission\n"
        "import brain_vpa.cortex.fake_server, brain_vpa.cortex.worker\n"
        "assert 'torch' not in sys.modules, sorted(m for m in sys.modules if m.startswith('torch'))\n"
        "print('ok')\n"
    )
    root = Path(__file__).resolve().parents[1]
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        env={"PYTHONPATH": str(root), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0 and done.stdout.strip() == "ok", done.stderr


def test_the_worker_path_plans_through_the_fake_server(spec: InterfaceSpec) -> None:
    """vlm_mission_planner as a worker builds it, against the fake server: the VLM's plan, then,
    once the server fails, the mock's; the server received the model's name and the images."""
    reply = _reply(_subgoal(3.0))
    with FakeChatServer([reply, FakeReply(status=503)]) as server:
        planner = vlm_mission_planner(
            [(4.0, 0.0, 1.5, 0.0)],
            endpoint={"model": "gemma-4-e4b", "base_url": server.base_url},
            primitive_names=PRIMITIVE_NAMES,
        )
        encoded = plan_and_encode(planner, HashTextEncoder(spec.d_text), _request(spec))
        assert encoded.response.milestones[0].waypoint is not None
        assert np.array(encoded.response.milestones[0].waypoint)[:3] == pytest.approx(
            anchor_waypoint(CAPTURE, [3.0, 0.0, 0.0])[:3]
        )
        fallback = planner.plan(_request(spec))
        assert fallback.milestones[0].description == "fly to waypoint 1"
        sent = server.requests
    assert [r.body["model"] for r in sent] == ["gemma-4-e4b", "gemma-4-e4b"]
    content = sent[0].body["messages"][1]["content"]
    assert sum(part["type"] == "image_url" for part in content) == 2


def test_a_process_cortex_plans_with_the_vlm_from_a_published_window(
    spec: InterfaceSpec, tiny_cfg: ModelConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real path through the pipe: the parent checks the factory's needs, the worker builds
    the VLM chain, the request carries the window's snapshot with its frame, and the plan the
    fake server's reply describes is submitted, anchored at the snapshot's capture pose."""
    from brain_vpa.contracts.clock import SystemMonotonicClock

    cfg = StackConfig(model=tiny_cfg)
    clock = SystemMonotonicClock()
    stack = build_stack(cfg, MockQuadrotor(cfg.spec(), np.zeros((0, 2))), clock=clock)
    submitted: list[Any] = []
    submit = DBus.submit

    def spy(bus: DBus, packet: Any, now_us: int) -> Any:
        submitted.append(packet)
        return submit(bus, packet, now_us)

    monkeypatch.setattr(DBus, "submit", spy)
    with FakeChatServer([_reply(_subgoal(3.0))]) as server:
        service = cortex_service(stack, instruction=INSTRUCTION, frames=True, require_snapshot=True)
        link = ProcessCortexLink(
            service,
            clock.now_us,
            planner_path="brain_vpa.cortex.vlm:vlm_mission_planner",
            planner_kwargs={
                "waypoints": [[4.0, 0.0, 1.5, 0.0]],
                "endpoint": {"model": "gemma-4-e4b", "base_url": server.base_url},
            },
            encoder_kwargs={"dim": stack.spec.d_text},
        )
        link.start()
        try:
            assert link.wait_heard(60.0)
            snap = _snapshot(stack.spec, t_cap_us=clock.now_us())
            stack.ports.pose.publish(snap.pose)
            snapshots = stack.ports.snapshots
            assert snapshots is not None
            snapshots.publish(SnapshotWindow(newest=snap))
            start = time.monotonic()
            while service.stats.submitted == 0 and time.monotonic() - start < 30.0:
                time.sleep(0.02)
            assert service.stats.submitted == 1 and not link.errors, link.errors
        finally:
            link.stop()
        sent = server.requests
    assert (
        len(sent) == 1
        and sum(p["type"] == "image_url" for p in sent[0].body["messages"][1]["content"]) == 2
    )
    (packet,) = submitted
    assert packet.ack == 0 and packet.goal_features is not None
    assert packet.goal_features[0, :3] == pytest.approx(
        anchor_waypoint(CAPTURE, [3.0, 0.0, 0.0])[:3], abs=1e-5
    )
