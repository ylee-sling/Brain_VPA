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

What a planner needs from its requests (Milestone 17). A planner that plans from the snapshot
(``requires_snapshot``) or reads its frames (``requires_frames``) says so in a class or function
attribute; :func:`requires_snapshot` and :func:`requires_frames` read it, and the assembly
refuses to attach such a planner to a cortex service that does not provide them. A planner
that can be cancelled (another thread superseding its request) has ``cancel()``.
:class:`FallbackPlanner` tries planners in order: a VLM, then a deterministic one.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
from collections.abc import Callable, Iterator, Sequence
from typing import Any, Protocol, TypeVar

import numpy as np

from ..contracts.packets import AllostaticEnvelope, InterruptCause, SymbolicPrecondition
from ..contracts.rules import Guard, MilestoneSpec, PlanRequest, PlanResponse, RuleDraft
from ..contracts.world import Pose, leg_bearing

__all__ = [
    "SIDESTEP",
    "CallScope",
    "FallbackPlanner",
    "MissingSnapshot",
    "MockCortex",
    "PlanCancelled",
    "PlanError",
    "PlanTimeout",
    "Planner",
    "PreconditionPlanner",
    "bound_call",
    "cancel_planner",
    "mission_planner",
    "planner_requirements",
    "requires_frames",
    "requires_snapshot",
]

Waypoint = tuple[float, float, float, float]

#: Description of a sidestep milestone (a local manoeuvre computed from one pose).
SIDESTEP = "sidestep around the obstacle"


class PlanError(RuntimeError):
    """The planner could not produce a valid plan for this request."""


class PlanTimeout(PlanError):
    """The planner ran past its deadline (its own reply budget)."""


class PlanCancelled(PlanError):
    """The plan was cancelled before it was done: its request was superseded. Not a failure of
    the planner, so a :class:`FallbackPlanner` does not try the next one."""


class MissingSnapshot(PlanError):
    """A planner that plans from the snapshot, or reads its frames, got a request without them
    (a cortex service built without ``require_snapshot`` or ``frames``)."""


class Planner(Protocol):
    """Black-box planner. May take seconds; it is never called from the fast or reflex tier."""

    def plan(self, request: PlanRequest) -> PlanResponse: ...


def requires_snapshot(planner: object) -> bool:
    """Whether ``planner`` (an instance, a class or a factory) plans from the request's
    snapshot: its ``requires_snapshot`` attribute, False without one."""
    return bool(getattr(planner, "requires_snapshot", False))


def requires_frames(planner: object) -> bool:
    """Whether ``planner`` reads the snapshot's frames: its ``requires_frames`` attribute."""
    return bool(getattr(planner, "requires_frames", False))


def cancel_planner(planner: object) -> bool:
    """Cancel the plan ``planner`` is working on, if it can be cancelled; whether it could."""
    cancel = getattr(planner, "cancel", None)
    if not callable(cancel):
        return False
    cancel()
    return True


class CallScope(Protocol):
    """A caller's hold on one plan: its cancellation and its deadline
    (:class:`~brain_vpa.cortex.chat.CallControl` is one)."""

    @property
    def cancelled(self) -> bool: ...

    def on_cancel(self, hook: Callable[[], None]) -> Callable[[], None]: ...

    def remaining_us(self) -> int | None: ...


@contextlib.contextmanager
def bound_call(planner: object, scope: CallScope) -> Iterator[None]:
    """Bind ``scope`` to the next plan of ``planner`` for the duration of the block: cancelling
    the scope cancels that plan, and the plan ends by the scope's deadline. The scope exists
    before the plan starts, so a cancellation can never miss its call or reach the next one (a
    worker cancels the call it means). A planner that cannot be bound plans as before."""
    bind = getattr(planner, "bind_scope", None)
    if not callable(bind):
        yield
        return
    bind(scope)
    try:
        yield
    finally:
        bind(None)


_Factory = TypeVar("_Factory", bound=Callable[..., Any])


def planner_requirements(
    *, snapshot: bool = False, frames: bool = False
) -> Callable[[_Factory], _Factory]:
    """Mark a planner factory (a ``"module:callable"`` a cortex worker builds its planner with)
    with what its planner needs, so that the flying process can check the cortex service before
    it starts the worker. Frames imply the snapshot."""

    def mark(factory: _Factory) -> _Factory:
        vars(factory).update(requires_snapshot=snapshot or frames, requires_frames=frames)
        return factory

    return mark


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
    pose test of ``brain_vpa.eval.missions.goal_precondition`` it is the geometric gate. It needs
    what its planner needs and cancels what its planner works on."""

    def __init__(self, inner: Planner, precondition: SymbolicPrecondition) -> None:
        self._inner = inner
        self._precondition = precondition

    @property
    def requires_snapshot(self) -> bool:
        return requires_snapshot(self._inner)

    @property
    def requires_frames(self) -> bool:
        return requires_frames(self._inner)

    def cancel(self) -> None:
        cancel_planner(self._inner)

    def bind_scope(self, scope: CallScope | None) -> None:
        bind = getattr(self._inner, "bind_scope", None)
        if callable(bind):
            bind(scope)

    def last_call(self) -> dict[str, Any]:
        report = getattr(self._inner, "last_call", None)
        return dict(report()) if callable(report) else {}

    def plan(self, request: PlanRequest) -> PlanResponse:
        response = self._inner.plan(request)
        milestones = tuple(
            dataclasses.replace(ms, precondition=self._precondition) for ms in response.milestones
        )
        return dataclasses.replace(response, milestones=milestones)


class FallbackPlanner:
    """Planners tried in order until one answers (Milestone 17): a VLM, then a deterministic
    planner, so that a request always gets a plan when any planner has one.

    ``PlanCancelled`` ends the chain at once: the request was superseded, and no planner should
    answer it. Any other ``PlanError`` (a timeout, no admissible plan, a transport error) moves
    on to the next planner. When every planner fails, the chain raises ``PlanError`` with each
    one's reason.

    A deterministic planner after a VLM plans from its own last plan: :class:`MockCortex`, never
    asked while the VLM answered, gives the mission's remaining waypoints from the start, which
    for a mission with one goal (run 6's) is the goal.

    Attributes:
        names: a name per planner, for reports.
        last_index: the planner that answered the last request, or None (none answered).
        answered: requests answered, per planner.
        failures: requests that no planner answered.
        errors: the last few reasons a planner failed, as ``"name: reason"``.
    """

    def __init__(self, planners: Sequence[Planner], *, names: Sequence[str] | None = None) -> None:
        if not planners:
            raise ValueError("a fallback chain needs at least one planner")
        self._planners = tuple(planners)
        self.names = (
            tuple(names) if names is not None else tuple(type(p).__name__ for p in self._planners)
        )
        if len(self.names) != len(self._planners) or len(set(self.names)) != len(self.names):
            raise ValueError("give one distinct name per planner")
        self.last_index: int | None = None
        self.answered = [0] * len(self._planners)
        self.failures = 0
        self.errors: list[str] = []

    @property
    def planners(self) -> tuple[Planner, ...]:
        return self._planners

    @property
    def requires_snapshot(self) -> bool:
        return any(requires_snapshot(p) for p in self._planners)

    @property
    def requires_frames(self) -> bool:
        return any(requires_frames(p) for p in self._planners)

    def cancel(self) -> None:
        """Cancel whatever the planners are working on."""
        for planner in self._planners:
            cancel_planner(planner)

    def bind_scope(self, scope: CallScope | None) -> None:
        """Bind ``scope`` to every planner of the chain that can be bound."""
        for planner in self._planners:
            bind = getattr(planner, "bind_scope", None)
            if callable(bind):
                bind(scope)

    def last_call(self) -> dict[str, Any]:
        """Which planner answered the last request (None: none did) and what it reports."""
        index = self.last_index
        if index is None:
            return {"planner": None}
        report = getattr(self._planners[index], "last_call", None)
        details = dict(report()) if callable(report) else {}
        return {"planner": self.names[index], "fallback": index > 0, **details}

    def plan(self, request: PlanRequest) -> PlanResponse:
        reasons: list[str] = []
        for index, (name, planner) in enumerate(zip(self.names, self._planners, strict=True)):
            try:
                response = planner.plan(request)
            except PlanCancelled:
                self.last_index = None
                raise
            except PlanError as exc:
                reasons.append(f"{name}: {exc}")
                self.errors = [*self.errors, reasons[-1]][-16:]
                continue
            self.last_index = index
            self.answered[index] += 1
            return response
        self.last_index = None
        self.failures += 1
        raise PlanError("every planner failed: " + "; ".join(reasons))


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
