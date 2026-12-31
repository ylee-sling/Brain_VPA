# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Cortex worker process: the planner and the text encoder behind a pipe.

The cortex runs in its own process so that a slow, crashed or killed planner cannot touch the
timing of the fast loop. The parent talks to it through one duplex pipe:

* parent -> worker: ``("plan", request_id, PlanRequest)``, ``("cancel", request_id)``,
  ``("budget", passes_per_s)`` and ``("stop",)``
* worker -> parent: ``("alive",)`` heartbeats, ``("plan", request_id, EncodedPlan, timing)``,
  ``("error", request_id, message, kind)`` with ``kind`` ``"failed"`` or ``"timeout"``, and
  ``("cancelled", request_id, message)``

``timing`` holds durations on the worker's clock (the parent's clock has its own origin): the
time the request waited in the worker (``queued_us``) and the time its plan took
(``planning_us``), with what the planner reports of its last call (``last_call``: the planner
that answered, its attempts, the time to the first token, the waits of Proposition 1).

Since Milestone 17 (phase C) the worker reads its pipe on a thread of its own:

* it keeps only the newest request: one that arrived while a call was running and has not
  started is superseded by a newer one and dropped;
* a newer request, or the parent's ``("cancel", id)``, cancels the call in flight. Each call is
  bound to a scope (:func:`~brain_vpa.cortex.planner.bound_call`) that exists before the call
  starts, so a cancellation always reaches the call it means and never the next one;
* each call ends by its request's ``reply_budget_us`` (``T_C^max``): the scope's deadline;
* the governor's pass budget (Proposition 1) reaches the planner: a factory that takes a
  ``pass_budget`` argument is given the newest ``("budget", ...)`` as a callable.

A planner that cannot be bound (one without ``bind_scope``) plans as before: its call is not
cancelled, its result is dropped by the parent, and the parent's own deadline hands its epoch
off. ``drain=False`` serves the requests in order without cancelling, as before Milestone 17
(the tests' control).

Messages are pickled by ``multiprocessing``; the pipe connects a parent and the child it
spawned on the same host and is not a network protocol.
"""

from __future__ import annotations

import importlib
import inspect
import threading
import time
from collections import deque
from collections.abc import Mapping
from multiprocessing.connection import Connection
from typing import Any

import numpy as np

from ..contracts.rules import EncodedPlan, PlanRequest
from .chat import CallControl
from .planner import PlanCancelled, PlanError, Planner, PlanTimeout, bound_call
from .text import TextEncoder

__all__ = ["PassBudget", "build_planner", "last_call", "plan_and_encode", "resolve", "serve"]


def resolve(path: str) -> Any:
    """Import ``"package.module:attribute"``."""
    module_name, _, attribute = path.partition(":")
    if not module_name or not attribute:
        raise ValueError(f"expected 'package.module:attribute', got {path!r}")
    return getattr(importlib.import_module(module_name), attribute)


def plan_and_encode(planner: Planner, encoder: TextEncoder, request: PlanRequest) -> EncodedPlan:
    """Run ``C_Theta`` and embed the instruction and the milestone descriptions."""
    response = planner.plan(request)
    codes = np.stack([encoder.encode(ms.description) for ms in response.milestones])
    return EncodedPlan(response, codes.astype(np.float32), encoder.encode(request.instruction))


class PassBudget:
    """The newest cortical pass budget the parent sent [passes/s] (Proposition 1): written by
    the worker's reader thread, read by the planner (a float is replaced in one store)."""

    def __init__(self, default_passes_per_s: float) -> None:
        if not default_passes_per_s >= 0.0:
            raise ValueError("default_passes_per_s must be >= 0")
        self._rate = float(default_passes_per_s)
        self.updates = 0

    def set(self, passes_per_s: float) -> None:
        rate = float(passes_per_s)
        if not rate >= 0.0:
            raise ValueError("a pass budget must be >= 0")
        self._rate = rate
        self.updates += 1

    def read(self) -> float:
        return self._rate


def build_planner(
    path: str, kwargs: Mapping[str, Any], budget: PassBudget | None = None
) -> Planner:
    """The planner of ``path`` built with ``kwargs``; with ``budget`` given, a factory that takes
    a ``pass_budget`` argument (and is not given one) receives ``budget.read``."""
    factory = resolve(path)
    arguments = dict(kwargs)
    if budget is not None and "pass_budget" not in arguments:
        try:
            parameters = inspect.signature(factory).parameters
        except (TypeError, ValueError):
            parameters = {}  # type: ignore[assignment]
        if "pass_budget" in parameters:
            arguments["pass_budget"] = budget.read
    planner: Planner = factory(**arguments)
    return planner


def last_call(planner: object) -> dict[str, Any]:
    """What ``planner`` reports of its last call (``last_call()``), or nothing."""
    report = getattr(planner, "last_call", None)
    if not callable(report):
        return {}
    value = report()
    return dict(value) if isinstance(value, Mapping) else {}


def _monotonic_us() -> int:
    return time.monotonic_ns() // 1_000


def serve(
    conn: Connection,
    planner_path: str,
    planner_kwargs: Mapping[str, Any],
    encoder_path: str,
    encoder_kwargs: Mapping[str, Any],
    heartbeat_s: float = 0.2,
    *,
    drain: bool = True,
    default_passes_per_s: float = 20.0,
) -> None:
    """Entry point of the worker process (module docstring)."""
    budget = PassBudget(default_passes_per_s)
    planner = build_planner(planner_path, planner_kwargs, budget)
    encoder: TextEncoder = resolve(encoder_path)(**encoder_kwargs)
    send_lock = threading.Lock()
    state = threading.Condition()
    stop = threading.Event()
    #: Requests not started: the newest only (drain), or all in order (drain=False).
    waiting: deque[tuple[int, PlanRequest, int]] = deque()
    #: The call in flight: (request id, its scope).
    running: list[tuple[int, CallControl]] = []

    def send(message: tuple[Any, ...]) -> None:
        with send_lock:
            conn.send(message)

    def heartbeat() -> None:
        while not stop.wait(heartbeat_s):
            try:
                send(("alive",))
            except (OSError, ValueError):
                return

    def cancel_running(below: int | None = None, only: int | None = None) -> None:
        for request_id, scope in running:
            if (below is not None and request_id < below) or request_id == only:
                scope.cancel()

    def read() -> None:
        try:
            while not stop.is_set():
                message = conn.recv()
                kind = message[0]
                with state:
                    if kind == "plan":
                        request_id, request = int(message[1]), message[2]
                        if drain:
                            waiting.clear()  # a request not yet started is superseded
                            cancel_running(below=request_id)
                        waiting.append((request_id, request, _monotonic_us()))
                        state.notify_all()
                    elif kind == "cancel":
                        request_id = int(message[1])
                        kept = [w for w in waiting if w[0] != request_id]
                        waiting.clear()
                        waiting.extend(kept)
                        cancel_running(only=request_id)
                    elif kind == "budget":
                        budget.set(float(message[1]))
                    elif kind == "stop":
                        stop.set()
                        cancel_running(below=2**62)
                        state.notify_all()
                        return
        except (EOFError, OSError):
            pass
        stop.set()
        with state:
            cancel_running(below=2**62)
            state.notify_all()

    threading.Thread(target=heartbeat, name="cortex-heartbeat", daemon=True).start()
    threading.Thread(target=read, name="cortex-reader", daemon=True).start()
    try:
        send(("alive",))
        while True:
            with state:
                while not waiting and not stop.is_set():
                    state.wait(0.5)
                if stop.is_set():
                    return
                request_id, request, received_us = waiting.popleft()
                started_us = _monotonic_us()
                deadline = (
                    None
                    if request.reply_budget_us is None
                    else received_us + int(request.reply_budget_us)
                )
                scope = CallControl(deadline)
                running.append((request_id, scope))
            try:
                if scope.cancelled:
                    raise PlanCancelled("the request was superseded before it started")
                with bound_call(planner, scope):
                    plan = plan_and_encode(planner, encoder, request)
                timing = {
                    "queued_us": started_us - received_us,
                    "planning_us": _monotonic_us() - started_us,
                    "last_call": last_call(planner),
                }
                send(("plan", request_id, plan, timing))
            except PlanCancelled as exc:
                send(("cancelled", request_id, str(exc)))
            except PlanTimeout as exc:
                send(("error", request_id, str(exc), "timeout"))
            except PlanError as exc:
                send(("error", request_id, str(exc), "failed"))
            finally:
                with state:
                    running[:] = [r for r in running if r[0] != request_id]
    except (EOFError, OSError):
        return
    finally:
        stop.set()
