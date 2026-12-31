# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Planners for drills and tests of the cortical link (Milestone 17, phase C).

A process cortex builds its planner from a ``"module:callable"`` path inside its worker, so
the doubles that drill the link live here, importable by the worker:

* :func:`scripted_vlm_planner`: :class:`~brain_vpa.cortex.vlm.VlmPlanner` on a scripted chat
  backend and the wall clock. Its latency is a real wait on the call's scope, so the worker can
  cancel it and its deadline ends it.
* :func:`failing_planner`: fails a given number of times, then plans the mission (the failure
  reply: a retry, then a hand-off).
* :func:`hung_planner`: never answers and cannot be bound or cancelled, as a planner stuck in a
  library call (the parent's deadline hands its epoch off).
* :func:`budget_echo_planner`: plans the mission and writes the pass budget it was given into
  its milestones' descriptions (the budget over the pipe, Proposition 1).

None of them touches torch.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Callable, Sequence

from ..contracts.packets import SymbolicPrecondition, quadrotor_px4_sitl_spec
from ..contracts.rules import PlanRequest, PlanResponse
from .admission import AdmissionBounds
from .chat import ScriptedChatBackend, ScriptedTurn, WallClock
from .planner import (
    FallbackPlanner,
    MockCortex,
    PlanError,
    Planner,
    PreconditionPlanner,
    planner_requirements,
)
from .prompt import PlanDefaults

__all__ = ["budget_echo_planner", "failing_planner", "hung_planner", "scripted_vlm_planner"]

Waypoints = Sequence[Sequence[float]]


def _mock(waypoints: Waypoints, min_free_range_m: float) -> MockCortex:
    return MockCortex(
        [(float(w[0]), float(w[1]), float(w[2]), float(w[3])) for w in waypoints],
        min_free_range_m=min_free_range_m,
    )


@planner_requirements(snapshot=True, frames=True)
def scripted_vlm_planner(
    waypoints: Waypoints,
    *,
    replies: Sequence[str],
    latency_us: int = 1_000_000,
    fallback: bool = True,
    max_attempts: int = 2,
    reply_budget_us: int = 12_000_000,
    min_free_range_m: float = 1.0,
    pass_budget: Callable[[], float] | None = None,
    precondition: SymbolicPrecondition | None = None,
) -> Planner:
    """A VLM planner whose server is scripted: each call answers the next of ``replies`` (the
    last repeats) after ``latency_us`` of wall time, on the call's scope (cancellable). With
    ``fallback`` the mock planner answers when the VLM has no plan. ``precondition`` (the arm's
    pose test, Milestone 17 phase D) is given to every milestone, as a mission's planner is."""
    from .vlm import DEFAULT_ENVELOPE, VlmPlanner  # local: vlm need not load for the others

    texts = list(replies) or ["{}"]
    turns = [ScriptedTurn(reply=text, latency_us=int(latency_us)) for text in texts]
    turns += [turns[-1]] * 64
    vlm = VlmPlanner(
        ScriptedChatBackend(turns),
        quadrotor_px4_sitl_spec(),
        PlanDefaults(envelope=DEFAULT_ENVELOPE),
        bounds=AdmissionBounds(min_free_range_m=float(min_free_range_m)),
        max_attempts=max_attempts,
        reply_budget_us=reply_budget_us,
        clock=WallClock(),
        pass_budget=pass_budget,
    )
    planner: Planner = vlm
    if fallback:
        planner = FallbackPlanner((vlm, _mock(waypoints, min_free_range_m)), names=("vlm", "mock"))
    return planner if precondition is None else PreconditionPlanner(planner, precondition)


class _Failing:
    def __init__(self, inner: MockCortex, fail_times: int) -> None:
        self._inner = inner
        self._left = fail_times
        self.calls = 0

    def plan(self, request: PlanRequest) -> PlanResponse:
        self.calls += 1
        if self._left != 0:
            self._left -= 1
            raise PlanError(f"drill: planner failure {self.calls}")
        return self._inner.plan(request)


def failing_planner(
    waypoints: Waypoints, *, fail_times: int = -1, min_free_range_m: float = 1.0
) -> Planner:
    """Fails its first ``fail_times`` plans (-1: every one), then plans the mission."""
    if fail_times < -1:
        raise ValueError("fail_times must be -1 or >= 0")
    return _Failing(_mock(waypoints, min_free_range_m), fail_times)


class _Hung:
    def __init__(self, hang_s: float) -> None:
        self._hang_s = hang_s

    def plan(self, request: PlanRequest) -> PlanResponse:
        end = time.monotonic() + self._hang_s
        while time.monotonic() < end:  # deaf to every cancellation: a stuck library call
            time.sleep(0.05)
        raise PlanError("drill: the hung planner woke up")


def hung_planner(*, hang_s: float = 3600.0) -> Planner:
    """Never answers within ``hang_s`` and cannot be cancelled."""
    if not hang_s > 0.0:
        raise ValueError("hang_s must be positive")
    return _Hung(float(hang_s))


class _BudgetEcho:
    def __init__(self, inner: MockCortex, pass_budget: Callable[[], float] | None) -> None:
        self._inner = inner
        self._budget = pass_budget

    def plan(self, request: PlanRequest) -> PlanResponse:
        response = self._inner.plan(request)
        text = "budget none" if self._budget is None else f"budget {self._budget():.3f}"
        milestones = tuple(dataclasses.replace(ms, description=text) for ms in response.milestones)
        return dataclasses.replace(response, milestones=milestones)


def budget_echo_planner(
    waypoints: Waypoints,
    *,
    min_free_range_m: float = 1.0,
    pass_budget: Callable[[], float] | None = None,
) -> Planner:
    """Plans the mission; every milestone's description is the pass budget it was given."""
    return _BudgetEcho(_mock(waypoints, min_free_range_m), pass_budget)
