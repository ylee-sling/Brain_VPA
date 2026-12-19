# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Cortex side of the D-bus and the I-bus.

``CortexService`` owns the two cortex-side endpoints: it is the only writer of the D-bus
(goal packets and keep-alives) and the reader of the cortex subscription of the I-bus. It
turns an interrupt into a plan request, and a plan into a goal packet with ``ack = j``.

Two drivers run it:

* ``InlineCortexLink`` for lockstep runs: the planner is called synchronously and its reply is
  delivered after a virtual latency of ``base + tokens / pass budget``, so the governor's cap
  on cortical weight passes (Proposition 1) shows up as deliberation time. Its
  :class:`CortexInvocation` selects when the cortex answers (ablation A1): on every raised
  interrupt (the full system), never after the first plan, or on a fixed clock.
* ``ProcessCortexLink`` for real runs: the planner lives in a worker process; a bridge thread
  relays between the pipe and the buses. If the worker stops answering, keep-alives stop, the
  D-bus link expires, and the fast loop goes through ``LINK`` to its terminal safe behavior.
  The fast loop itself never waits for any of this.
"""

from __future__ import annotations

import contextlib
import multiprocessing
import threading
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy.typing as npt

from ..association.composer import ComposedPlan, GoalComposer
from ..contracts.buses import (
    DBus,
    FeedbackKind,
    GoalFeedback,
    IBusSubscription,
    LatestValue,
    SpscRing,
)
from ..contracts.packets import InterruptPacket
from ..contracts.rules import CorticalTrace, EncodedPlan, PlanRequest
from ..contracts.world import GovernorSettings, Pose
from ..cortex.planner import PlanError, Planner
from ..cortex.text import TextEncoder
from ..cortex.worker import plan_and_encode, serve

__all__ = [
    "CortexInvocation",
    "CortexService",
    "CortexStats",
    "InlineCortexLink",
    "ProcessCortexLink",
]

Snapshot = LatestValue[tuple[int, npt.NDArray[Any]] | None]


@dataclass(slots=True)
class CortexStats:
    """Counters of the cortex side.

    ``ignored`` counts interrupts that an invocation policy left unanswered (ablation A1,
    fixed goal packet); ``unsolicited`` counts clocked re-plans that answered no interrupt.
    ``composed`` counts the milestones composed into goal packets and ``retrieved`` those of
    them whose projected goal fell outside the latent support and was replaced by retrieval
    (G1): their ratio is the retrieval fallback rate.
    """

    requests: int = 0
    submitted: int = 0
    plan_errors: int = 0
    superseded: int = 0
    acks: int = 0
    nacks: int = 0
    tokens: int = 0
    composed: int = 0
    retrieved: int = 0
    ignored: int = 0
    unsolicited: int = 0


@dataclass(frozen=True, slots=True)
class CortexInvocation:
    """When the cortex answers (Table 6, ablation A1).

    Attributes:
        mode: ``"surprise"`` answers every interrupt the fast loop raises, at once: the LC-NE
            gate and the hard causes decide (the full system). ``"fixed"`` delivers the first
            plan and never answers an interrupt; keep-alives continue, so the fast loop's own
            ladder ends a failed mission at L4. ``"clocked"`` plans every ``period_us``: the
            newest pending interrupt if there is one, otherwise a re-plan from the latest
            snapshot.
        period_us: period of the clocked mode [us].
    """

    mode: str = "surprise"
    period_us: int = 2_000_000

    def __post_init__(self) -> None:
        if self.mode not in ("surprise", "fixed", "clocked"):
            raise ValueError("cortex invocation must be 'surprise', 'fixed' or 'clocked'")
        if self.period_us <= 0:
            raise ValueError("period_us must be positive")


class CortexService:
    """Cortex-side endpoint; every method is called from the one cortex-side thread.

    Args:
        composer: goal composer (``P_down`` and the support test).
        dbus: the D-bus; this service is its only writer.
        inbox: the cortex subscription of the I-bus.
        instruction: the task instruction.
        pose: latest pose (read only).
        snapshot: latest latent published by the fast loop, for the initial plan.
        traces: ring towards the hippocampus for cortical traces.
    """

    def __init__(
        self,
        composer: GoalComposer,
        dbus: DBus,
        inbox: IBusSubscription,
        *,
        instruction: str,
        pose: LatestValue[Pose | None],
        snapshot: Snapshot,
        traces: SpscRing[CorticalTrace] | None = None,
    ) -> None:
        self._composer = composer
        self._dbus = dbus
        self._inbox = inbox
        self.instruction = instruction
        self._pose = pose
        self._snapshot = snapshot
        self._traces = traces
        self._k = 0
        self._epoch = 0
        self.stats = CortexStats()
        self.feedback: deque[GoalFeedback] = deque(maxlen=64)

    def keep_alive(self, now_us: int) -> None:
        self._dbus.keep_alive(now_us)

    def drain_feedback(self) -> None:
        while (item := self._dbus.poll_feedback()) is not None:
            self.feedback.append(item)
            if item.kind is FeedbackKind.ACK:
                self.stats.acks += 1
            else:
                self.stats.nacks += 1

    @property
    def epoch_seen(self) -> int:
        """Largest interrupt epoch this service has received (0 before the first)."""
        return self._epoch

    def initial_request(self) -> PlanRequest | None:
        """Request for the first plan, or ``None`` until the fast loop has published a latent."""
        return self.snapshot_request(epoch=0)

    def snapshot_request(self, epoch: int | None = None) -> PlanRequest | None:
        """Request that answers no interrupt: plan from the latest published latent, with
        ``ack`` = ``epoch`` (default: the newest epoch received, which epoch fencing accepts
        while no newer interrupt is outstanding). ``None`` until a latent is published."""
        snap = self._snapshot.read()
        if snap is None:
            return None
        t_cap_us, z = snap
        self.stats.requests += 1
        return PlanRequest(
            instruction=self.instruction,
            epoch=self._epoch if epoch is None else epoch,
            t_us=t_cap_us,
            z_snap=z,
            pose=self._pose.read(),
        )

    def pending_interrupt(self) -> InterruptPacket | None:
        """Drain the inbox and return the newest interrupt (older ones are superseded)."""
        pending = self._inbox.drain()
        if not pending:
            return None
        self.stats.superseded += len(pending) - 1
        self._epoch = max(self._epoch, *(packet.j for packet in pending))
        return pending[-1]

    def discard_interrupts(self) -> int:
        """Drain the inbox without answering (invocation mode ``"fixed"``); returns the count."""
        pending = self._inbox.drain()
        if pending:
            self._epoch = max(self._epoch, *(packet.j for packet in pending))
            self.stats.ignored += len(pending)
        return len(pending)

    def request_for(self, interrupt: InterruptPacket) -> PlanRequest:
        """Request that answers ``interrupt`` (``ack = j``)."""
        self.stats.requests += 1
        return PlanRequest(
            instruction=self.instruction,
            epoch=interrupt.j,
            t_us=interrupt.t_us,
            z_snap=interrupt.z,
            interrupt=interrupt,
            pose=self._pose.read(),
        )

    def next_request(self) -> PlanRequest | None:
        """Request for the newest pending interrupt (older ones are superseded), if any."""
        interrupt = self.pending_interrupt()
        return None if interrupt is None else self.request_for(interrupt)

    def submit(self, plan: EncodedPlan, request: PlanRequest, now_us: int) -> ComposedPlan:
        """Compose ``G_k`` with ``ack = request.epoch`` and put it on the D-bus."""
        self._k += 1
        composed = self._composer.compose(
            plan.response, request, k=self._k, h_milestones=plan.h_milestones, c_text=plan.c_text
        )
        self._dbus.submit(composed.packet, now_us)
        self.stats.submitted += 1
        self.stats.tokens += plan.response.tokens
        self.stats.composed += composed.packet.n_milestones
        self.stats.retrieved += len(composed.retrieved)
        if self._traces is not None:
            self._traces.try_push(
                CorticalTrace(
                    epoch=request.epoch,
                    t_us=now_us,
                    cause=None if request.interrupt is None else request.interrupt.cause,
                    k=self._k,
                    z_goals=composed.packet.z_goals,
                    descriptions=tuple(ms.description for ms in plan.response.milestones),
                    rule=composed.rule,
                    tokens=plan.response.tokens,
                )
            )
        return composed


class InlineCortexLink:
    """Cortex driver for lockstep runs; call it once per tick with the virtual time.

    Args:
        service: the cortex-side endpoint.
        planner, text: the black-box planner and the frozen text encoder.
        settings: governor mailbox; its pass budget sets the deliberation time.
        base_latency_us: fixed part of the deliberation time [us].
        default_passes_per_s: pass rate assumed when no governor is attached.
        invocation: when the cortex answers (default: every interrupt, at once).
    """

    def __init__(
        self,
        service: CortexService,
        planner: Planner,
        text: TextEncoder,
        *,
        settings: LatestValue[GovernorSettings] | None = None,
        base_latency_us: int = 100_000,
        default_passes_per_s: float = 20.0,
        invocation: CortexInvocation | None = None,
    ) -> None:
        self._service = service
        self._planner = planner
        self._text = text
        self._settings = settings
        self._base_us = base_latency_us
        self._default_rate = default_passes_per_s
        self._invocation = invocation if invocation is not None else CortexInvocation()
        self._started = False
        self._thinking: tuple[int, EncodedPlan, PlanRequest] | None = None
        self._held: InterruptPacket | None = None
        self._next_clock_us: int | None = None
        self.denied_ticks = 0

    @property
    def service(self) -> CortexService:
        return self._service

    @property
    def thinking(self) -> bool:
        return self._thinking is not None

    @property
    def invocation(self) -> CortexInvocation:
        return self._invocation

    def _rate(self) -> float:
        if self._settings is None:
            return self._default_rate
        return self._settings.read().cortical_passes_per_s

    def _begin(self, request: PlanRequest, now_us: int) -> None:
        try:
            plan = plan_and_encode(self._planner, self._text, request)
        except PlanError:
            self._service.stats.plan_errors += 1
            return
        rate = max(self._rate(), 1e-9)
        ready = now_us + self._base_us + round(plan.response.tokens / rate * 1e6)
        self._thinking = (ready, plan, request)

    def _restart(self, request: PlanRequest, now_us: int) -> None:
        """Start on ``request``; a plan still being worked on is superseded."""
        if self._thinking is not None:
            self._service.stats.superseded += 1
        self._thinking = None
        self._begin(request, now_us)

    def _clocked(self, now_us: int) -> PlanRequest | None:
        """Request due on the clock (mode ``"clocked"``), if a period has elapsed."""
        service = self._service
        interrupt = service.pending_interrupt()
        if interrupt is not None:
            if self._held is not None:
                service.stats.superseded += 1
            self._held = interrupt
        if self._next_clock_us is None or now_us < self._next_clock_us:
            return None
        period = self._invocation.period_us
        self._next_clock_us += period * ((now_us - self._next_clock_us) // period + 1)
        held, self._held = self._held, None
        if held is not None:
            return service.request_for(held)
        request = service.snapshot_request()
        if request is not None:
            service.stats.unsolicited += 1
        return request

    def __call__(self, now_us: int) -> None:
        service = self._service
        service.keep_alive(now_us)
        service.drain_feedback()
        if self._rate() <= 0.0:  # the governor has denied cortical compute: think later
            self.denied_ticks += 1
            return
        if not self._started:
            request = service.initial_request()
            if request is not None:
                self._started = True
                self._next_clock_us = now_us + self._invocation.period_us
                self._begin(request, now_us)
        mode = self._invocation.mode
        if mode == "surprise":
            newer = service.next_request()
            if newer is not None:  # a newer interrupt supersedes the plan being worked on
                self._restart(newer, now_us)
        elif mode == "fixed":
            service.discard_interrupts()
        else:
            due = self._clocked(now_us)
            if due is not None:
                self._restart(due, now_us)
        if self._thinking is not None and now_us >= self._thinking[0]:
            _, plan, request = self._thinking
            self._thinking = None
            service.submit(plan, request, now_us)


class ProcessCortexLink:
    """Planner in a worker process, bridged to the buses by one thread.

    Args:
        service: the cortex-side endpoint; all its calls happen on the bridge thread.
        clock_us: the stack's monotonic clock.
        planner_path, planner_kwargs: ``"module:callable"`` and arguments that build the
            planner inside the worker.
        encoder_path, encoder_kwargs: the same for the text encoder.
        poll_s: bridge polling period [s].
        liveness_us: the worker counts as alive if it sent anything within this time [us].
    """

    def __init__(
        self,
        service: CortexService,
        clock_us: Callable[[], int],
        *,
        planner_path: str,
        planner_kwargs: Mapping[str, Any],
        encoder_path: str = "brain_vpa.cortex.text:HashTextEncoder",
        encoder_kwargs: Mapping[str, Any] | None = None,
        poll_s: float = 0.02,
        liveness_us: int = 1_000_000,
    ) -> None:
        self._service = service
        self._clock = clock_us
        self._poll_s = poll_s
        self._liveness_us = liveness_us
        context = multiprocessing.get_context("spawn")
        self._conn, child = context.Pipe(duplex=True)
        self._process = context.Process(
            target=serve,
            args=(
                child,
                planner_path,
                dict(planner_kwargs),
                encoder_path,
                dict(encoder_kwargs or {}),
            ),
            name="brain-vpa-cortex",
            daemon=True,
        )
        self._child_conn = child
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._bridge, name="cortex-bridge", daemon=True)
        self._pending: dict[int, PlanRequest] = {}
        self._next_id = 0
        self._last_heard_us: int | None = None
        self.errors: list[str] = []

    @property
    def service(self) -> CortexService:
        return self._service

    @property
    def worker_pid(self) -> int | None:
        return self._process.pid

    def start(self) -> None:
        self._process.start()
        self._child_conn.close()
        self._thread.start()

    def worker_alive(self) -> bool:
        return self._process.is_alive()

    def kill_worker(self) -> None:
        """Kill the worker process (fault injection: the cortex crashes mid-flight)."""
        self._process.kill()
        self._process.join(timeout=5.0)

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)
        if self._process.is_alive():
            with contextlib.suppress(OSError, ValueError):
                self._conn.send(("stop",))
            self._process.join(timeout=2.0)
            if self._process.is_alive():
                self._process.kill()
                self._process.join(timeout=5.0)
        self._conn.close()

    def _send(self, request: PlanRequest) -> None:
        self._next_id += 1
        self._pending = {self._next_id: request}  # an older request is superseded
        try:
            self._conn.send(("plan", self._next_id, request))
        except (OSError, ValueError) as exc:
            self.errors.append(f"send failed: {exc}")

    def _receive(self, now_us: int) -> None:
        try:
            while self._conn.poll(0):
                message = self._conn.recv()
                self._last_heard_us = now_us
                if message[0] == "plan":
                    request = self._pending.pop(message[1], None)
                    if request is None:
                        self._service.stats.superseded += 1
                    else:
                        self._service.submit(message[2], request, now_us)
                elif message[0] == "error":
                    self._pending.pop(message[1], None)
                    self._service.stats.plan_errors += 1
                    self.errors.append(str(message[2]))
        except (EOFError, OSError):
            self._last_heard_us = None if not self._process.is_alive() else self._last_heard_us

    def _bridge(self) -> None:
        service, started = self._service, False
        while not self._stop.wait(self._poll_s):
            now = self._clock()
            self._receive(now)
            heard = self._last_heard_us
            alive = heard is not None and now - heard <= self._liveness_us
            if alive and self._process.is_alive():
                service.keep_alive(now)
            service.drain_feedback()
            if not started:
                request = service.initial_request()
                if request is not None:
                    started = True
                    self._send(request)
            newer = service.next_request()
            if newer is not None:
                self._send(newer)
