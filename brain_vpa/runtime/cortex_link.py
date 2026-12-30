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
  The fast loop itself never waits for any of this. With a :class:`Deliberation` it holds each
  plan until a planner of the modelled size would have finished it (``base + tokens / pass
  budget`` after the request, as the inline link computes it), so real-time missions with the
  mock planner take as long to replan as the lockstep runs they are compared with
  (Milestone 14, phase C).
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
from ..contracts.cortical import CortexSnapshot, SnapshotWindow, TaskSpec
from ..contracts.packets import InterruptPacket
from ..contracts.rules import CorticalTrace, EncodedPlan, PlanRequest
from ..contracts.world import GovernorSettings, Pose
from ..cortex.planner import PlanError, Planner, requires_frames, requires_snapshot
from ..cortex.text import TextEncoder
from ..cortex.worker import plan_and_encode, resolve, serve

__all__ = [
    "CortexInvocation",
    "CortexService",
    "CortexStats",
    "Deliberation",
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
    (G1): their ratio is the retrieval fallback rate. ``unpaired`` counts the requests for an
    interrupt whose context the snapshot window did not hold (Milestone 17): such a request
    carries no snapshot.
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
    unpaired: int = 0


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


@dataclass(frozen=True, slots=True)
class Deliberation:
    """How long a process cortex's plan takes to deliberate, as the inline link models it.

    A plan goes on the D-bus ``base_latency_us + tokens / rate`` after its request was sent,
    with ``rate`` the governor's cortical pass budget (``GovernorSettings.cortical_passes_per_s``;
    ``default_passes_per_s`` without a governor), read when the plan comes back. While the
    governor denies cortical compute (a rate of 0) the plan waits, and the time starts again
    once the budget returns. A planner slower than the model is never held back further.

    Attributes:
        settings: the governor's settings mailbox, or None.
        base_latency_us: fixed part of the deliberation time [us].
        default_passes_per_s: pass rate without a governor.
    """

    settings: LatestValue[GovernorSettings] | None = None
    base_latency_us: int = 100_000
    default_passes_per_s: float = 20.0

    def __post_init__(self) -> None:
        if self.base_latency_us < 0 or not self.default_passes_per_s > 0.0:
            raise ValueError("need base_latency_us >= 0 and default_passes_per_s > 0")

    def rate(self) -> float:
        if self.settings is None:
            return self.default_passes_per_s
        return self.settings.read().cortical_passes_per_s

    def delay_us(self, tokens: int) -> int | None:
        """The deliberation time of a plan of ``tokens`` at the current rate; None while the
        governor denies cortical compute."""
        rate = self.rate()
        if rate <= 0.0:
            return None
        return self.base_latency_us + round(tokens / rate * 1e6)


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
        snapshots: the fast loop's snapshot window (the cortical contract, Milestone 17). With
            it a request carries the snapshot it is made from (one read of one mailbox, so its
            latent, pose, state and frame belong to one decision) and the snapshots of the
            interrupt's keyframes. ``None``: requests as before Milestone 17.
        task: the task beside its instruction; passed on in every request.
        frames: pass the snapshots' frames on. Off, a request carries its snapshots without
            their ``views``, which is what a planner that reads no images needs and keeps the
            frames out of the pipe to a worker process.
        require_snapshot: a request that answers no interrupt waits for the window's first
            snapshot (for a planner that plans from the snapshot; implied by ``frames``). Off,
            such a request is made from the latent mailbox until the window holds a snapshot,
            as before Milestone 17: the fast loop publishes its latent at the start of a
            decision and its window at the end.

    The request's own fields are those of Milestone 16 either way: ``pose`` stays the newest
    pose when the request is built, which is what the goal composer and the mock planner read.
    Where the snapshot was taken is ``request.snapshot.pose``.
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
        snapshots: LatestValue[SnapshotWindow] | None = None,
        task: TaskSpec | None = None,
        frames: bool = False,
        require_snapshot: bool = False,
    ) -> None:
        if task is not None and task.instruction != instruction:
            raise ValueError("the task's instruction differs from the service's instruction")
        if (frames or require_snapshot) and snapshots is None:
            raise ValueError("frames and require_snapshot need the snapshot window")
        self._composer = composer
        self._dbus = dbus
        self._inbox = inbox
        self.instruction = instruction
        self._pose = pose
        self._snapshot = snapshot
        self._traces = traces
        self._snapshots = snapshots
        self._task = task
        self._frames = frames
        self._require_snapshot = require_snapshot or frames
        self._k = 0
        self._epoch = 0
        self.stats = CortexStats()
        self.feedback: deque[GoalFeedback] = deque(maxlen=64)

    def _shown(self, snapshot: CortexSnapshot) -> CortexSnapshot:
        """``snapshot`` as a planner receives it: with its frame only if frames are passed on."""
        return snapshot if self._frames else snapshot.without_views()

    @property
    def requires_snapshot(self) -> bool:
        """A request that answers no interrupt waits for the window's first snapshot."""
        return self._require_snapshot

    @property
    def passes_frames(self) -> bool:
        """Requests carry the snapshots' frames."""
        return self._frames

    def check_planner(self, planner: object) -> None:
        """Refuse a planner (an instance, a class or a factory) whose needs this service does
        not meet: one that reads frames without ``frames``, one that plans from the snapshot
        without ``require_snapshot`` (Milestone 17)."""
        if requires_frames(planner) and not self._frames:
            raise ValueError(
                "this planner reads the snapshot's frames: build the service with frames=True"
            )
        if requires_snapshot(planner) and not self._require_snapshot:
            raise ValueError(
                "this planner plans from the snapshot: build the service with require_snapshot=True"
            )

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
        while no newer interrupt is outstanding). ``None`` until a latent is published.

        With a snapshot window the request is made from its newest snapshot: capture time,
        latent and snapshot come from one read. Before the window holds one, the request is
        made from the latent mailbox, without a snapshot, or waits (``require_snapshot``).
        """
        shown: CortexSnapshot | None = None
        newest = None if self._snapshots is None else self._snapshots.read().newest
        if newest is not None:
            t_cap_us, z, shown = newest.t_cap_us, newest.z, self._shown(newest)
        elif self._require_snapshot:
            return None
        else:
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
            snapshot=shown,
            task=self._task,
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
        """Request that answers ``interrupt`` (``ack = j``).

        With a snapshot window it carries the context of the decision that raised the
        interrupt: that decision's snapshot, the snapshots of the interrupt's keyframes and why
        it was requested. A context the window no longer holds, or one that does not match the
        interrupt, is counted (``stats.unpaired``) and the request carries no snapshot.
        """
        self.stats.requests += 1
        context = None
        if self._snapshots is not None:
            context = self._snapshots.read().context_for(interrupt)
            if context is None:
                self.stats.unpaired += 1
        return PlanRequest(
            instruction=self.instruction,
            epoch=interrupt.j,
            t_us=interrupt.t_us,
            z_snap=interrupt.z,
            interrupt=interrupt,
            pose=self._pose.read(),
            snapshot=None if context is None else self._shown(context.snapshot),
            keyframes=()
            if context is None
            else tuple(self._shown(frame) for frame in context.keyframes),
            task=self._task,
            origin="" if context is None else context.origin,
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
        deliberation: hold each plan for its modelled deliberation time (module docstring);
            None submits a plan as soon as it comes back.

    A plan the composer cannot compose (an oracle that cannot render, a malformed plan) is
    counted as a plan error and kept in ``errors``; the bridge thread goes on. A planner whose
    factory says it plans from the snapshot or reads its frames
    (:func:`~brain_vpa.cortex.planner.planner_requirements`) is refused here, before the worker
    starts, unless the service provides them (:meth:`CortexService.check_planner`).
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
        deliberation: Deliberation | None = None,
    ) -> None:
        service.check_planner(resolve(planner_path))
        self._service = service
        self._clock = clock_us
        self._poll_s = poll_s
        self._liveness_us = liveness_us
        self._deliberation = deliberation
        #: A plan back from the worker that waits for its deliberation time:
        #: (sent [us], plan, request, ready [us] or None while the governor denies compute).
        self._parked: tuple[int, EncodedPlan, PlanRequest, int | None] | None = None
        self._sent_us: dict[int, int] = {}
        self.denied_polls = 0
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

    @property
    def started(self) -> bool:
        return self._thread.is_alive() or self._stop.is_set()

    def worker_alive(self) -> bool:
        return self._process.is_alive()

    def heard(self) -> bool:
        """Whether the worker has answered since it started (its first heartbeat): from then on
        the bridge keeps the D-bus link alive."""
        return self._last_heard_us is not None

    def wait_heard(self, timeout_s: float) -> bool:
        """Block (never on a runtime thread) until :meth:`heard` or the timeout: a worker that
        is still importing its planner keeps the D-bus link silent."""
        deadline = self._clock() + round(timeout_s * 1e6)
        while not self.heard() and self._clock() < deadline and self._process.is_alive():
            self._stop.wait(self._poll_s)
        return self.heard()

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
        self._sent_us = {self._next_id: self._clock()}
        if self._parked is not None:  # so is a plan that waits for its deliberation time
            self._parked = None
            self._service.stats.superseded += 1
        try:
            self._conn.send(("plan", self._next_id, request))
        except (OSError, ValueError) as exc:
            self.errors.append(f"send failed: {exc}")

    def _submit(self, plan: EncodedPlan, request: PlanRequest, now_us: int) -> None:
        try:
            self._service.submit(plan, request, now_us)
        except (RuntimeError, ValueError) as exc:
            self._service.stats.plan_errors += 1
            self.errors.append(f"compose failed: {type(exc).__name__}: {exc}")

    def _receive(self, now_us: int) -> None:
        try:
            while self._conn.poll(0):
                message = self._conn.recv()
                self._last_heard_us = now_us
                if message[0] == "plan":
                    request = self._pending.pop(message[1], None)
                    sent = self._sent_us.pop(message[1], now_us)
                    if request is None:
                        self._service.stats.superseded += 1
                    elif self._deliberation is None:
                        self._submit(message[2], request, now_us)
                    else:
                        self._park(sent, message[2], request, now_us)
                elif message[0] == "error":
                    self._pending.pop(message[1], None)
                    self._service.stats.plan_errors += 1
                    self.errors.append(str(message[2]))
        except (EOFError, OSError):
            self._last_heard_us = None if not self._process.is_alive() else self._last_heard_us

    def _park(self, sent_us: int, plan: EncodedPlan, request: PlanRequest, now_us: int) -> None:
        assert self._deliberation is not None
        delay = self._deliberation.delay_us(plan.response.tokens)
        self._parked = (sent_us, plan, request, None if delay is None else sent_us + delay)
        self._release(now_us)

    def _release(self, now_us: int) -> None:
        """Submit the parked plan once its deliberation time has passed."""
        parked = self._parked
        if parked is None or self._deliberation is None:
            return
        sent, plan, request, ready = parked
        if ready is None:  # denied so far: the time starts when the budget returns
            delay = self._deliberation.delay_us(plan.response.tokens)
            if delay is None:
                self.denied_polls += 1
                return
            ready = now_us + delay
            self._parked = (sent, plan, request, ready)
        if now_us >= ready:
            self._parked = None
            self._submit(plan, request, now_us)

    def _bridge(self) -> None:
        service, started = self._service, False
        while not self._stop.wait(self._poll_s):
            now = self._clock()
            self._receive(now)
            self._release(now)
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
