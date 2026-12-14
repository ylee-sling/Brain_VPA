# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""The cortex as a black box: ``C_Theta: PlanRequest -> PlanResponse`` (Eq. 9).

``Planner`` is the whole interface between the cortex and the rest of the system. Anything
behind it (a local VLM, a scripted planner, a remote test double) is interchangeable, and the
subcortex only ever sees the goal packets composed from its responses.

``MockCortex`` is a deterministic waypoint planner for offline runs and tests. It needs no
model: it flies a list of waypoints and, when interrupted, inserts a detour towards the
freest sector reported by the shield. It can also draft the recovery rule a real planner
would propose, so that consolidation has something to verify.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol

import numpy as np

from ..contracts.packets import AllostaticEnvelope, InterruptCause, SymbolicPrecondition
from ..contracts.rules import Guard, MilestoneSpec, PlanRequest, PlanResponse, RuleDraft

__all__ = ["MockCortex", "PlanError", "Planner"]

Waypoint = tuple[float, float, float, float]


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
    ) -> None:
        if not waypoints:
            raise ValueError("the mission needs at least one waypoint")
        self._mission = [tuple(float(v) for v in w) for w in waypoints]
        if any(len(w) != 4 for w in self._mission):
            raise ValueError("waypoints are (x, y, z, yaw)")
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
        return ("sidestep around the obstacle", (x, y, float(pose.position_m[2]), pose.yaw_rad))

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
            detour = self._detour(request) if recoverable else None
            if detour is not None:
                self._plan = [detour, *remaining]
                rule = self._draft_rule(request)
            else:
                self._plan = list(remaining)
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
