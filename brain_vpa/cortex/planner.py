# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""The cortex as a black box: ``C_Theta: PlanRequest -> PlanResponse`` (Eq. 9).

``Planner`` is the whole interface between the cortex and the rest of the system. Anything
behind it (a local VLM, a scripted planner, a remote test double) is interchangeable, and the
subcortex only ever sees the goal packets composed from its responses.

``MockCortex`` is a deterministic waypoint planner for offline runs and tests. It needs no
model: it flies a list of waypoints and, when an interrupt's constraint summary ``b_t`` shows
the way to the current milestone blocked, inserts a detour towards the freest sector reported
by the shield (A3). An interrupt on a clear path (a novel view, uncertain dispersion) gets the
remaining plan back. It can also draft the recovery rule a real planner would propose, so
that consolidation has something to verify.

Its milestones are poses that match how the vehicle arrives (Milestone 14): each waypoint's
yaw is the bearing of the leg that approaches it, from the snapshot pose or from the
milestone before it, and a sidestep's yaw is the heading of its own leg. A vehicle that faces
its direction of travel then arrives facing the waypoint's yaw, so the goal view, the gate's
yaw test and ``P_down``'s target agree.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import Protocol

import numpy as np

from ..contracts.packets import AllostaticEnvelope, InterruptCause, SymbolicPrecondition
from ..contracts.rules import Guard, MilestoneSpec, PlanRequest, PlanResponse, RuleDraft
from ..contracts.world import Pose, leg_bearing

__all__ = [
    "SIDESTEP",
    "MockCortex",
    "PlanError",
    "Planner",
    "PreconditionPlanner",
    "mission_planner",
]

Waypoint = tuple[float, float, float, float]

#: Description of a sidestep milestone (a local manoeuvre computed from one pose).
SIDESTEP = "sidestep around the obstacle"


class PlanError(RuntimeError):
    """The planner could not produce a valid plan for this request."""


class Planner(Protocol):
    """Black-box planner. May take seconds; it is never called from the fast or reflex tier."""

    def plan(self, request: PlanRequest) -> PlanResponse: ...


class MockCortex:
    """Deterministic waypoint planner.

    Args:
        waypoints: mission waypoints ``(x, y, z, yaw)`` in the odometry frame [m, m, m, rad].
        envelope: allostatic envelope attached to every plan.
        detour_m: length of a detour leg [m].
        dwell_timeout_us: dwell timeout per milestone [us].
        ttl_us: time to live of a plan [us].
        tokens_per_milestone, tokens_base: decode length reported for the wake-cost model.
        detour_primitive: primitive a drafted rule runs for the detour; ``None`` drafts no rule.
        n_rule_features: width of the guard feature vector (needed to draft rules).
        min_free_index: index of the minimum-free-range feature in the guard features.
        min_free_range_m: the D-bus's minimum free range of a first milestone's sector (A3)
            [m]; a milestone in a sector with less is treated as blocked, so that the planner
            never re-issues a plan the D-bus will refuse.
        sidestep: ``"blocked"`` sidesteps only where ``b_t`` shows the way to the current
            milestone blocked (:meth:`path_blocked`); ``"always"`` sidesteps on every
            BLOCKED, DWELL, UNCERTAINTY or NOVEL interrupt, the behaviour before Milestone 11
            (tests of rule drafting use it to get a draft from a stall no obstacle causes).
        pose_yaw: milestones as poses (Milestone 14, :meth:`aimed`); ``False`` keeps the given
            waypoints' yaw and gives a sidestep the vehicle's yaw, as before.
        reaim_min_leg_m: a waypoint closer than this to the point before it in the plan keeps
            its yaw [m]: that close, the bearing follows the vehicle's position, not the route,
            and a vehicle that faces its travel has already begun to turn to the waypoint's yaw
            (the expert does so within 2 m, ``ExpertConfig.face_travel_m``).
    """

    def __init__(
        self,
        waypoints: Sequence[Waypoint],
        *,
        envelope: AllostaticEnvelope | None = None,
        detour_m: float = 1.5,
        dwell_timeout_us: int = 20_000_000,
        ttl_us: int = 5_000_000,
        tokens_per_milestone: int = 24,
        tokens_base: int = 16,
        detour_primitive: int | None = None,
        n_rule_features: int = 0,
        min_free_index: int = 0,
        min_free_range_m: float = 1.0,
        sidestep: str = "blocked",
        pose_yaw: bool = True,
        reaim_min_leg_m: float = 1.0,
    ) -> None:
        if not waypoints:
            raise ValueError("the mission needs at least one waypoint")
        if not math.isfinite(reaim_min_leg_m) or reaim_min_leg_m < 0.0:
            raise ValueError("reaim_min_leg_m must be finite and >= 0")
        self._pose_yaw = bool(pose_yaw)
        self._reaim_min_leg_m = float(reaim_min_leg_m)
        if not math.isfinite(min_free_range_m) or min_free_range_m < 0.0:
            raise ValueError("min_free_range_m must be finite and >= 0")
        if sidestep not in ("blocked", "always"):
            raise ValueError("sidestep must be 'blocked' or 'always'")
        self._sidestep = sidestep
        self._mission = [tuple(float(v) for v in w) for w in waypoints]
        if any(len(w) != 4 for w in self._mission):
            raise ValueError("waypoints are (x, y, z, yaw)")
        self._min_free_m = float(min_free_range_m)
        self._envelope = envelope or AllostaticEnvelope(
            energy_budget_j=5.0e4, theta_max_c=85.0, v_ref_mps=2.0, time_budget_us=120_000_000
        )
        self._detour_m = detour_m
        self._dwell_us = dwell_timeout_us
        self._ttl_us = ttl_us
        self._tokens = (tokens_base, tokens_per_milestone)
        self._detour_primitive = detour_primitive
        self._n_features = n_rule_features
        self._min_free_index = min_free_index
        self._plan: list[tuple[str, tuple[float, ...]]] = []
        self._rules_drafted = 0
        self.calls = 0

    def _initial(self) -> list[tuple[str, tuple[float, ...]]]:
        return [(f"fly to waypoint {i + 1}", w) for i, w in enumerate(self._mission)]

    def path_blocked(self, request: PlanRequest, waypoint: Sequence[float]) -> bool:
        """Whether ``b_t`` of the request's interrupt shows the way to ``waypoint`` blocked.

        The sector that holds the waypoint's bearing (body frame) is blocked when its free
        range is below the D-bus minimum (the plan would be refused, A3), or shorter than both
        the distance to the waypoint and the freest sector: an obstacle sits between the
        vehicle and the waypoint. A histogram with equal ranges everywhere (nothing sensed),
        an unobserved bearing, or a request without an interrupt or a pose is not blocked.
        """
        interrupt, pose = request.interrupt, request.pose
        if interrupt is None or pose is None or interrupt.b.n_sectors == 0:
            return False
        dx = float(waypoint[0]) - float(pose.position_m[0])
        dy = float(waypoint[1]) - float(pose.position_m[1])
        distance = math.hypot(dx, dy)
        if distance < 1e-6:
            return False
        bearing = math.atan2(dy, dx) - pose.yaw_rad
        free = interrupt.b.free_range_at(bearing)
        if free is None:
            return False
        reach = min(distance, float(interrupt.b.free_range_m.max()))
        return free < max(self._min_free_m, reach)

    def _detour(self, request: PlanRequest) -> tuple[str, tuple[float, ...]] | None:
        interrupt, pose = request.interrupt, request.pose
        if interrupt is None or pose is None:
            return None
        free = interrupt.b.free_range_m.astype(np.float64)
        if free.size == 0:
            return None
        n = free.shape[0]
        span = interrupt.b.azimuth_max_rad - interrupt.b.azimuth_min_rad
        centers = interrupt.b.azimuth_min_rad + (np.arange(n) + 0.5) * span / n
        # Prefer free sectors; among equally free ones, the one closest to straight ahead.
        best = int(np.lexsort((np.abs(centers), -free))[0])
        if free[best] <= 0.0:
            return None
        leg = min(self._detour_m, float(free[best]))
        heading = pose.yaw_rad + float(centers[best])
        x = float(pose.position_m[0]) + leg * math.cos(heading)
        y = float(pose.position_m[1]) + leg * math.sin(heading)
        # A sidestep is flown along its leg: as a pose, it faces the leg's heading.
        yaw = (heading + math.pi) % (2.0 * math.pi) - math.pi if self._pose_yaw else pose.yaw_rad
        return (SIDESTEP, (x, y, float(pose.position_m[2]), yaw))

    def aimed(
        self, plan: Sequence[tuple[str, Sequence[float]]], pose: Pose | None
    ) -> list[tuple[str, tuple[float, ...]]]:
        """``plan`` with milestones as poses (Milestone 14): each waypoint's yaw becomes the
        bearing of the leg that approaches it, from the snapshot ``pose`` for the first
        milestone and from the milestone before it for the others. A leg shorter than
        ``reaim_min_leg_m`` keeps the waypoint's yaw, and so does the first milestone without a
        pose; a sidestep keeps the heading of its own leg (:meth:`_detour`)."""
        previous: tuple[float, float] | None = None
        if pose is not None:
            previous = (float(pose.position_m[0]), float(pose.position_m[1]))
        out: list[tuple[str, tuple[float, ...]]] = []
        for text, waypoint in plan:
            w = tuple(float(v) for v in waypoint)
            yaw = w[3]
            if text != SIDESTEP and previous is not None:
                bearing = leg_bearing(previous, w[:2], min_length_m=self._reaim_min_leg_m)
                yaw = yaw if bearing is None else bearing
            out.append((text, (w[0], w[1], w[2], yaw)))
            previous = (w[0], w[1])
        return out

    def _draft_rule(self, request: PlanRequest) -> RuleDraft | None:
        interrupt = request.interrupt
        if self._detour_primitive is None or interrupt is None or self._n_features <= 0:
            return None
        free = interrupt.b.free_range_m
        observed = float(free.min()) if free.size else 0.0
        guard = Guard(
            (
                SymbolicPrecondition.band(
                    self._n_features,
                    index=self._min_free_index,
                    low=0.0,
                    high=observed + 0.5,
                    label="min_free_range_m",
                ),
            )
        )
        self._rules_drafted += 1
        return RuleDraft(
            rule_id=f"mock-{interrupt.cause.name.lower()}-{self._rules_drafted}",
            cause=interrupt.cause,
            guard=guard,
            steps=((self._detour_primitive, 0),),
            shield_param_index=0,
            priority=self._rules_drafted,
        )

    def plan(self, request: PlanRequest) -> PlanResponse:
        self.calls += 1
        interrupt = request.interrupt
        rule: RuleDraft | None = None
        if interrupt is None or not self._plan:
            self._plan = self._initial()
        else:
            remaining = self._plan[max(interrupt.m - 1, 0) :] or self._plan[-1:]
            recoverable = interrupt.cause in (
                InterruptCause.BLOCKED,
                InterruptCause.DWELL,
                InterruptCause.UNCERTAINTY,
                InterruptCause.NOVEL,
            )
            if recoverable:
                # A sidestep is computed from one pose: one still ahead in the plan, or in a
                # proposal the D-bus refused (stale), says nothing about the present. Drop it,
                # then sidestep only where b_t shows the way to the next waypoint blocked; on a
                # clear path the remaining plan comes back (shorter, so a faster reply).
                remaining = [ms for ms in remaining if ms[0] != SIDESTEP] or remaining[-1:]
            blocked = recoverable and (
                self._sidestep == "always" or self.path_blocked(request, remaining[0][1])
            )
            detour = self._detour(request) if blocked else None
            if detour is not None:
                self._plan = [detour, *remaining]
                rule = self._draft_rule(request)
            else:
                self._plan = list(remaining)
        if self._pose_yaw:
            self._plan = self.aimed(self._plan, request.pose)
        milestones = tuple(
            MilestoneSpec(description=text, waypoint=wp, dwell_timeout_us=self._dwell_us)
            for text, wp in self._plan
        )
        base, each = self._tokens
        return PlanResponse(
            milestones=milestones,
            envelope=self._envelope,
            ttl_us=self._ttl_us,
            rule=rule,
            tokens=base + each * len(milestones),
        )


class PreconditionPlanner:
    """Planner wrapper that attaches a symbolic precondition to every milestone (A5); with the
    pose test of ``brain_vpa.eval.missions.goal_precondition`` it is the geometric gate."""

    def __init__(self, inner: Planner, precondition: SymbolicPrecondition) -> None:
        self._inner = inner
        self._precondition = precondition

    def plan(self, request: PlanRequest) -> PlanResponse:
        response = self._inner.plan(request)
        milestones = tuple(
            dataclasses.replace(ms, precondition=self._precondition) for ms in response.milestones
        )
        return dataclasses.replace(response, milestones=milestones)


def mission_planner(
    waypoints: Sequence[Sequence[float]],
    *,
    min_free_range_m: float = 1.0,
    precondition: SymbolicPrecondition | None = None,
) -> Planner:
    """The cortex of one evaluation or collection mission: :class:`MockCortex` over the
    scenario's waypoints, as the lockstep missions build it, and with ``precondition`` on every
    milestone when it is given. A process cortex builds it in its worker
    (``planner_path="brain_vpa.cortex.planner:mission_planner"``), which never imports torch."""
    planner: Planner = MockCortex(
        [(float(w[0]), float(w[1]), float(w[2]), float(w[3])) for w in waypoints],
        min_free_range_m=min_free_range_m,
    )
    return planner if precondition is None else PreconditionPlanner(planner, precondition)
