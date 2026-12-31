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
import dataclasses
import math
import multiprocessing
import threading
from collections import OrderedDict, deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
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
from ..contracts.cortical import CortexSnapshot, PlanVerdict, SnapshotWindow, TaskSpec
from ..contracts.packets import InterruptPacket
from ..contracts.rules import CorticalTrace, EncodedPlan, PlanRequest
from ..contracts.world import GovernorSettings, Pose
from ..cortex.chat import VirtualClock
from ..cortex.planner import (
    PlanCancelled,
    PlanError,
    Planner,
    PlanTimeout,
    requires_frames,
    requires_snapshot,
)
from ..cortex.text import TextEncoder
from ..cortex.worker import plan_and_encode, resolve, serve

__all__ = [
    "CortexInvocation",
    "CortexService",
    "CortexStats",
    "Deliberation",
    "InlineCortexLink",
    "PlanLedger",
    "PlanRecord",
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

    Milestone 17, phase C: ``cancelled`` counts the calls the worker cancelled (superseded),
    ``retries`` the failed plans tried again within their deadline, ``deadline_misses`` the
    requests that had no reply by their deadline, ``hand_offs`` the epochs handed off to the
    terminal safe behavior (Table 4), and ``ttl_clamped`` the plans whose TTL was lengthened to
    cover their reply time.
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
    cancelled: int = 0
    retries: int = 0
    deadline_misses: int = 0
    hand_offs: int = 0
    ttl_clamped: int = 0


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


@dataclass(slots=True)
class PlanRecord:
    """One request to the cortex and what became of it (Milestone 17, phase C): its times on
    the stack's clock [us], its plan and the D-bus's verdict.

    Attributes:
        request_id: the link's number of the request (a retry has a number of its own).
        epoch: the epoch it answers (0: the first plan).
        attempt: 1 for the first try, 2 for the first retry, ...
        answers: ``"first plan"``, ``"replan"``, or the interrupt's cause (``"STALL"``, ...).
        origin: why the interrupt was requested (``"kind:detail"``), or empty.
        sent_us, deadline_us: when the request was sent, and its reply's deadline.
        queued_us, planning_us: how long it waited in the worker and how long its plan took
            (the worker's durations).
        replied_us: when its plan or error came back.
        planner, first_token_us: which planner of the chain answered and its time to the first
            token, when the planner reports them.
        submitted_us, k, tokens, ttl_us, ttl_clamped: the goal packet put on the D-bus.
        verdict, verdict_us, d_stale: the D-bus's ACK or refusal reason, its time and
            ``D_stale``.
        displacement_m: how far the vehicle was from where the plan's snapshot was taken when
            the verdict came [m].
        outcome: ``"pending"``, ``"installed"``, ``"refused"``, ``"superseded"``,
            ``"cancelled"``, ``"failed"``, ``"timeout"``, ``"deadline"``, ``"handed_off"``.
        error: the planner's error, if any.
    """

    request_id: int
    epoch: int
    attempt: int
    answers: str
    origin: str
    sent_us: int
    deadline_us: int | None
    queued_us: int | None = None
    planning_us: int | None = None
    replied_us: int | None = None
    planner: str | None = None
    first_token_us: int | None = None
    submitted_us: int | None = None
    k: int | None = None
    tokens: int | None = None
    ttl_us: int | None = None
    ttl_clamped: bool = False
    verdict: str | None = None
    verdict_us: int | None = None
    d_stale: float | None = None
    displacement_m: float | None = None
    outcome: str = "pending"
    error: str = ""
    capture_m: tuple[float, float, float] | None = None

    def as_dict(self) -> dict[str, Any]:
        """The record for a report (without the capture position)."""
        record = dataclasses.asdict(self)
        record.pop("capture_m")
        return record


class PlanLedger:
    """The records of the last ``maxlen`` requests, oldest first; one thread writes it."""

    def __init__(self, maxlen: int = 512) -> None:
        if maxlen < 1:
            raise ValueError("maxlen must be >= 1")
        self._maxlen = maxlen
        self._records: OrderedDict[int, PlanRecord] = OrderedDict()
        self._by_k: dict[int, int] = {}

    def open(
        self,
        request_id: int,
        request: PlanRequest,
        sent_us: int,
        deadline_us: int | None,
        attempt: int = 1,
    ) -> PlanRecord:
        interrupt = request.interrupt
        if interrupt is not None:
            answers = interrupt.cause.name
        else:
            answers = "first plan" if request.epoch == 0 else "replan"
        pose = request.snapshot.pose if request.snapshot is not None else request.pose
        capture = None
        if pose is not None:
            x, y, z = (float(v) for v in pose.position_m[:3])
            capture = (x, y, z)
        record = PlanRecord(
            request_id=request_id,
            epoch=request.epoch,
            attempt=attempt,
            answers=answers,
            origin=request.origin,
            sent_us=sent_us,
            deadline_us=deadline_us,
            capture_m=capture,
        )
        self._records[request_id] = record
        while len(self._records) > self._maxlen:
            _, old = self._records.popitem(last=False)
            if old.k is not None:
                self._by_k.pop(old.k, None)
        return record

    def get(self, request_id: int) -> PlanRecord | None:
        return self._records.get(request_id)

    def close(self, request_id: int, outcome: str, error: str = "") -> None:
        """End a request that is still pending."""
        record = self._records.get(request_id)
        if record is not None and record.outcome == "pending":
            record.outcome = outcome
            record.error = error

    def replied(self, request_id: int, now_us: int, timing: Mapping[str, Any] | None) -> None:
        record = self._records.get(request_id)
        if record is None:
            return
        record.replied_us = now_us
        timing = timing or {}
        queued, planning = timing.get("queued_us"), timing.get("planning_us")
        record.queued_us = None if queued is None else int(queued)
        record.planning_us = None if planning is None else int(planning)
        details = timing.get("last_call") or {}
        planner, first = details.get("planner"), details.get("first_token_us")
        record.planner = None if planner is None else str(planner)
        record.first_token_us = None if first is None else int(first)

    def submitted(
        self, request_id: int, k: int, now_us: int, tokens: int, ttl_us: int, clamped: bool
    ) -> None:
        record = self._records.get(request_id)
        if record is None:
            return
        record.submitted_us, record.k, record.tokens = now_us, k, tokens
        record.ttl_us, record.ttl_clamped = ttl_us, clamped
        self._by_k[k] = request_id

    def verdict(self, feedback: GoalFeedback, pose: Pose | None) -> None:
        request_id = self._by_k.get(feedback.k)
        record = None if request_id is None else self._records.get(request_id)
        if record is None:
            return
        accepted = feedback.kind is FeedbackKind.ACK
        record.verdict = "ack" if accepted else _reason(feedback)
        record.verdict_us, record.d_stale = feedback.t_us, feedback.d_stale
        if pose is not None and record.capture_m is not None:
            here = np.asarray(pose.position_m[:3], dtype=np.float64)
            record.displacement_m = float(np.linalg.norm(here - np.asarray(record.capture_m)))
        if record.outcome == "pending":
            record.outcome = "installed" if accepted else "refused"

    def records(self) -> list[dict[str, Any]]:
        return [record.as_dict() for record in self._records.values()]


def _reason(feedback: GoalFeedback) -> str:
    return "nack" if feedback.reason is None else feedback.reason.value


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

        feedback_window: how many of the D-bus's last verdicts each request carries back
            (``PlanRequest.feedback``, phase C).
        reply_budget_us: each request's reply budget (``T_C^max`` by default: the D-bus's
            ``cortex_timeout_us``, a reply or keep-alive within it); ``PlanRequest``'s field.
        ttl_margin_us: a plan's TTL is lengthened to cover its reply time and this margin
            (phase C): a plan that took longer than its TTL would otherwise arrive expired, and
            its fresh interrupt would take as long again. The receiver's checks are unchanged
            (B5: the age is ``now - t_snap``); epoch fencing and ``D_stale`` still refuse a plan
            that a newer interrupt or a changed scene has overtaken.
        ttl_cover: lengthen the TTL so (False: the stated TTL, as before Milestone 17; the
            tests' control).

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
        feedback_window: int = 4,
        reply_budget_us: int | None = None,
        ttl_margin_us: int = 500_000,
        ttl_cover: bool = True,
    ) -> None:
        if feedback_window < 0 or ttl_margin_us < 0:
            raise ValueError("need feedback_window >= 0 and ttl_margin_us >= 0")
        if reply_budget_us is not None and reply_budget_us <= 0:
            raise ValueError("reply_budget_us must be positive")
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
        self._feedback_window = int(feedback_window)
        self.reply_budget_us = int(
            dbus.config.cortex_timeout_us if reply_budget_us is None else reply_budget_us
        )
        self.ttl_margin_us = int(ttl_margin_us)
        self._ttl_cover = bool(ttl_cover)
        self._retrieved_by_k: OrderedDict[int, tuple[int, ...]] = OrderedDict()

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

    def drain_feedback(self) -> list[GoalFeedback]:
        """Take the D-bus's new verdicts; returns them, oldest first."""
        new: list[GoalFeedback] = []
        while (item := self._dbus.poll_feedback()) is not None:
            self.feedback.append(item)
            new.append(item)
            if item.kind is FeedbackKind.ACK:
                self.stats.acks += 1
            else:
                self.stats.nacks += 1
        return new

    def recent_verdicts(self) -> tuple[PlanVerdict, ...]:
        """The last ``feedback_window`` verdicts, oldest first, as a request carries them."""
        if self._feedback_window == 0:
            return ()
        recent = list(self.feedback)[-self._feedback_window :]
        return tuple(
            PlanVerdict(
                k=item.k,
                ack=item.ack,
                t_us=item.t_us,
                verdict="ack" if item.kind is FeedbackKind.ACK else _reason(item),
                d_stale=None
                if item.d_stale is None or not math.isfinite(item.d_stale)
                else max(float(item.d_stale), 0.0),
                retrieved=self._retrieved_by_k.get(item.k, ()),
                detail=item.detail,
            )
            for item in recent
        )

    def hand_off(self, epoch: int, now_us: int, reason: str) -> None:
        """No plan for ``epoch``: the explicit hand-off of Table 4 (the fast loop goes to L4)."""
        self._dbus.hand_off(epoch, now_us, reason)
        self.stats.hand_offs += 1

    def newest_pose(self) -> Pose | None:
        return self._pose.read()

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
            feedback=self.recent_verdicts(),
            reply_budget_us=self.reply_budget_us,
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
            feedback=self.recent_verdicts(),
            reply_budget_us=self.reply_budget_us,
        )

    def next_request(self) -> PlanRequest | None:
        """Request for the newest pending interrupt (older ones are superseded), if any."""
        interrupt = self.pending_interrupt()
        return None if interrupt is None else self.request_for(interrupt)

    def submit(self, plan: EncodedPlan, request: PlanRequest, now_us: int) -> ComposedPlan:
        """Compose ``G_k`` with ``ack = request.epoch`` and put it on the D-bus; its TTL covers
        the plan's reply time (``ttl_margin_us``)."""
        cover = now_us - request.t_us + self.ttl_margin_us
        if self._ttl_cover and cover > plan.response.ttl_us:
            response = dataclasses.replace(plan.response, ttl_us=int(cover))
            plan = EncodedPlan(response, plan.h_milestones, plan.c_text)
            self.stats.ttl_clamped += 1
        self._k += 1
        composed = self._composer.compose(
            plan.response, request, k=self._k, h_milestones=plan.h_milestones, c_text=plan.c_text
        )
        self._dbus.submit(composed.packet, now_us)
        self._retrieved_by_k[composed.packet.k] = tuple(int(i) for i in composed.retrieved)
        while len(self._retrieved_by_k) > 64:
            self._retrieved_by_k.popitem(last=False)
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
        retry_interval_us: a failed plan is tried again after this long while its request's
            deadline (the service's ``reply_budget_us`` from the first try) allows; after
            that its epoch is handed off to the terminal safe behavior (Milestone 17, decision
            6). A planner that never fails (the mock) flies as before.
        planner_clock: the virtual clock the planner runs on (a scripted chat backend's), or
            None. With it a call's time is the time it took on that clock: its plan or its
            error comes back that long after the request, in place of the token model, and a
            reply that would come after the request's deadline is handed off at the deadline,
            as the process link does (Milestone 17, phase D). The clock is moved forward to the
            stack's time before each call and never back. Without it the token model applies
            and a planner's error counts at once, as before.

    ``ledger`` records every request and what became of it (:class:`PlanRecord`).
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
        retry_interval_us: int = 1_000_000,
        planner_clock: VirtualClock | None = None,
    ) -> None:
        if retry_interval_us <= 0:
            raise ValueError("retry_interval_us must be positive")
        self._service = service
        self._planner = planner
        self._text = text
        self._settings = settings
        self._base_us = base_latency_us
        self._default_rate = default_passes_per_s
        self._invocation = invocation if invocation is not None else CortexInvocation()
        self._retry_us = int(retry_interval_us)
        self._started = False
        self._thinking: tuple[int, EncodedPlan, PlanRequest, int] | None = None
        self._held: InterruptPacket | None = None
        self._next_clock_us: int | None = None
        #: The request being answered: (request, its deadline [us], attempt), while it lasts.
        self._attempt: tuple[PlanRequest, int, int] | None = None
        self._retry_at: int | None = None
        self._planner_clock = planner_clock
        #: A call on the planner's clock whose plan or error is still on its way:
        #: (when it comes back [us], request id, request, plan or None, error or None).
        self._reply: tuple[int, int, PlanRequest, EncodedPlan | None, PlanError | None] | None = (
            None
        )
        self._next_id = 0
        self.ledger = PlanLedger()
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

    def _begin(self, request: PlanRequest, now_us: int, *, attempt: int = 1) -> None:
        if attempt == 1:
            self._attempt = (request, now_us + self._service.reply_budget_us, 1)
        assert self._attempt is not None
        deadline = self._attempt[1]
        self._next_id += 1
        request_id = self._next_id
        self.ledger.open(request_id, request, now_us, deadline, attempt)
        clock = self._planner_clock
        started = 0
        if clock is not None:
            clock.wait_until(now_us)  # the planner's clock catches up with the stack's
            started = clock.now_us()
        plan: EncodedPlan | None = None
        error: PlanError | None = None
        try:
            plan = plan_and_encode(self._planner, self._text, request)
        except PlanCancelled as exc:
            self._service.stats.cancelled += 1
            self.ledger.close(request_id, "cancelled", str(exc))
            self._attempt, self._retry_at = None, None
            return
        except PlanError as exc:
            error = exc
        if clock is not None:  # the call comes back when its time on the planner's clock is up
            self._reply = (now_us + clock.now_us() - started, request_id, request, plan, error)
            return
        self._replied(request_id, request, plan, error, now_us, now_us)

    def _replied(
        self,
        request_id: int,
        request: PlanRequest,
        plan: EncodedPlan | None,
        error: PlanError | None,
        replied_us: int,
        now_us: int,
    ) -> None:
        """A call's plan or error is back (at ``replied_us``): an error is tried again while the
        request's deadline allows, else its epoch is handed off; a plan goes on to the D-bus
        after the token model's time (at once on the planner's clock)."""
        assert self._attempt is not None
        _, deadline, attempt = self._attempt
        self.ledger.replied(request_id, replied_us, None)
        if error is not None or plan is None:
            self._service.stats.plan_errors += 1
            kind = "timeout" if isinstance(error, PlanTimeout) else "failed"
            reason = str(error)
            if now_us + self._retry_us < deadline:
                self.ledger.close(request_id, kind, reason)
                self._attempt = (request, deadline, attempt + 1)
                self._retry_at = now_us + self._retry_us
                self._service.stats.retries += 1
            else:
                self.ledger.close(request_id, "handed_off", reason)
                self._service.hand_off(request.epoch, now_us, reason)
                self._attempt, self._retry_at = None, None
            return
        self._attempt, self._retry_at = None, None
        if self._planner_clock is not None:
            ready = now_us
        else:
            rate = max(self._rate(), 1e-9)
            ready = now_us + self._base_us + round(plan.response.tokens / rate * 1e6)
        self._thinking = (ready, plan, request, request_id)

    def _due(self, now_us: int) -> None:
        """Deliver the call on the planner's clock that has come back, or hand off its epoch
        when no reply has come by its request's deadline (the process link's ``_overdue``)."""
        reply = self._reply
        if reply is None or self._attempt is None:
            return
        at_us, request_id, request, plan, error = reply
        deadline = self._attempt[1]
        if at_us > deadline and now_us > deadline:
            self._reply = None
            self._attempt, self._retry_at = None, None
            self._service.stats.deadline_misses += 1
            reason = f"no reply within {self._service.reply_budget_us} us"
            self.ledger.close(request_id, "deadline", reason)
            self._service.hand_off(request.epoch, now_us, reason)
        elif at_us <= deadline and now_us >= at_us:
            self._reply = None
            self._replied(request_id, request, plan, error, at_us, now_us)

    def _restart(self, request: PlanRequest, now_us: int) -> None:
        """Start on ``request``; a plan still being worked on, or one waiting to be tried
        again, is superseded."""
        if self._thinking is not None:
            self._service.stats.superseded += 1
            self.ledger.close(self._thinking[3], "superseded")
        if self._reply is not None:  # so is a call still on its way
            self._service.stats.superseded += 1
            self.ledger.close(self._reply[1], "superseded")
        self._thinking, self._reply = None, None
        self._attempt, self._retry_at = None, None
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
        for item in service.drain_feedback():
            self.ledger.verdict(item, service.newest_pose())
        self._due(now_us)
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
        retry = self._attempt
        if self._retry_at is not None and now_us >= self._retry_at and retry is not None:
            self._retry_at = None
            self._begin(retry[0], now_us, attempt=retry[2])
        self._due(now_us)  # a call that took no time on the planner's clock
        if self._thinking is not None and now_us >= self._thinking[0]:
            _, plan, request, request_id = self._thinking
            self._thinking = None
            composed = service.submit(plan, request, now_us)
            packet = composed.packet
            self.ledger.submitted(
                request_id,
                packet.k,
                now_us,
                plan.response.tokens,
                packet.ttl_us,
                packet.ttl_us != plan.response.ttl_us,
            )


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
        settings: the governor's settings mailbox, whose pass budget (Proposition 1) the
            bridge sends the worker when it changes and every ``budget_period_us``; default:
            the deliberation's.
        retry_interval_us: a failed plan is tried again after this long while its deadline
            allows; then its epoch is handed off (Milestone 17, decision 6).
        budget_period_us: the longest time between two budget messages [us].
        drain: the worker keeps only the newest request and cancels a superseded call (False:
            requests in order, as before Milestone 17: the tests' control).

    Milestone 17, phase C. Every request has a deadline, ``service.reply_budget_us`` after it
    was first sent (``T_C^max``). A plan or an error must come back by then:

    * an error before the deadline is tried again (the same request, ``retry_interval_us``
      later); at the deadline, or with no time for another try, the epoch is handed off to
      the terminal safe behavior (:meth:`CortexService.hand_off`, Table 4);
    * no reply by the deadline (a hung call: the worker's heartbeat alone would keep the link
      alive for the whole L3 attempt) hands the epoch off as well, and the worker is told to
      cancel the call;
    * a newer request supersedes the pending one: the worker cancels its call.

    ``ledger`` records every request (:class:`PlanRecord`); :meth:`report` gives the records
    and the counters for a flight's report. A plan the composer cannot compose (an oracle that
    cannot render, a malformed plan) is counted as a plan error and kept in ``errors``; the
    bridge thread goes on. A planner whose factory says it plans from the snapshot or reads its
    frames (:func:`~brain_vpa.cortex.planner.planner_requirements`) is refused here, before the
    worker starts, unless the service provides them (:meth:`CortexService.check_planner`).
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
        settings: LatestValue[GovernorSettings] | None = None,
        retry_interval_us: int = 1_000_000,
        budget_period_us: int = 1_000_000,
        drain: bool = True,
    ) -> None:
        service.check_planner(resolve(planner_path))
        if retry_interval_us <= 0 or budget_period_us <= 0:
            raise ValueError("retry_interval_us and budget_period_us must be positive")
        self._service = service
        self._clock = clock_us
        self._poll_s = poll_s
        self._liveness_us = liveness_us
        self._deliberation = deliberation
        self._settings = (
            settings if settings is not None or deliberation is None else deliberation.settings
        )
        self._retry_us = int(retry_interval_us)
        self._budget_period_us = int(budget_period_us)
        #: A plan back from the worker that waits for its deliberation time:
        #: (sent [us], plan, request, ready [us] or None while the governor denies compute,
        #: request id).
        self._parked: tuple[int, EncodedPlan, PlanRequest, int | None, int] | None = None
        self._sent_us: dict[int, int] = {}
        self._deadline_us: dict[int, int] = {}
        #: A failed request waiting to be tried again: (when [us], request, deadline, attempt).
        self._retry: tuple[int, PlanRequest, int, int] | None = None
        self._budget_sent: tuple[float, int] | None = None
        self.budget_messages = 0
        self.denied_polls = 0
        self.ledger = PlanLedger()
        default_rate = 20.0 if deliberation is None else deliberation.default_passes_per_s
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
            kwargs={"drain": drain, "default_passes_per_s": default_rate},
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

    def report(self) -> dict[str, Any]:
        """The link's part of a flight's report: every request's record, the counters, the
        last errors and the budget messages sent."""
        return {
            "plans": self.ledger.records(),
            "stats": dataclasses.asdict(self._service.stats),
            "errors": list(self.errors[-8:]),
            "budget_messages": self.budget_messages,
        }

    def _post(self, message: tuple[Any, ...]) -> bool:
        try:
            self._conn.send(message)
        except (OSError, ValueError) as exc:
            self.errors.append(f"send failed: {exc}")
            return False
        return True

    def _send(
        self, request: PlanRequest, *, deadline_us: int | None = None, attempt: int = 1
    ) -> None:
        now = self._clock()
        self._next_id += 1
        request_id = self._next_id
        for older in self._pending:  # an older request is superseded: the worker cancels it
            self.ledger.close(older, "superseded")
        if attempt == 1:
            self._retry = None  # so is a failed one waiting to be tried again
        self._pending = {request_id: request}
        self._sent_us = {request_id: now}
        deadline = now + self._service.reply_budget_us if deadline_us is None else deadline_us
        self._deadline_us = {request_id: deadline}
        if self._parked is not None:  # so is a plan that waits for its deliberation time
            self.ledger.close(self._parked[4], "superseded")
            self._parked = None
            self._service.stats.superseded += 1
        self.ledger.open(request_id, request, now, deadline, attempt)
        self._post(("plan", request_id, request))

    def _submit(
        self, plan: EncodedPlan, request: PlanRequest, now_us: int, request_id: int
    ) -> None:
        try:
            composed = self._service.submit(plan, request, now_us)
        except (RuntimeError, ValueError) as exc:
            self._service.stats.plan_errors += 1
            self.errors.append(f"compose failed: {type(exc).__name__}: {exc}")
            self.ledger.close(request_id, "failed", str(exc))
            return
        packet = composed.packet
        self.ledger.submitted(
            request_id,
            packet.k,
            now_us,
            plan.response.tokens,
            packet.ttl_us,
            packet.ttl_us != plan.response.ttl_us,
        )

    def _failed(
        self, request_id: int, request: PlanRequest, now_us: int, error: str, kind: str
    ) -> None:
        """A request's plan failed: try it again while its deadline allows, else hand off."""
        deadline = self._deadline_us.pop(request_id, now_us)
        record = self.ledger.get(request_id)
        attempt = 1 if record is None else record.attempt
        if now_us + self._retry_us < deadline:
            self.ledger.close(request_id, kind, error)
            self._retry = (now_us + self._retry_us, request, deadline, attempt + 1)
            self._service.stats.retries += 1
        else:
            self.ledger.close(request_id, "handed_off", error)
            self._service.hand_off(request.epoch, now_us, error)

    def _receive(self, now_us: int) -> None:
        try:
            while self._conn.poll(0):
                message = self._conn.recv()
                self._last_heard_us = now_us
                kind = message[0]
                if kind == "plan":
                    request_id = message[1]
                    timing = message[3] if len(message) > 3 else None
                    request = self._pending.pop(request_id, None)
                    sent = self._sent_us.pop(request_id, now_us)
                    self._deadline_us.pop(request_id, None)
                    self.ledger.replied(request_id, now_us, timing)
                    if request is None:
                        self._service.stats.superseded += 1
                    elif self._deliberation is None:
                        self._submit(message[2], request, now_us, request_id)
                    else:
                        self._park(sent, message[2], request, now_us, request_id)
                elif kind == "error":
                    request_id = message[1]
                    reason = str(message[2])
                    request = self._pending.pop(request_id, None)
                    self._sent_us.pop(request_id, None)
                    self._service.stats.plan_errors += 1
                    self.errors.append(reason)
                    self.ledger.replied(request_id, now_us, None)
                    if request is not None:
                        failure = str(message[3]) if len(message) > 3 else "failed"
                        self._failed(request_id, request, now_us, reason, failure)
                elif kind == "cancelled":
                    self._service.stats.cancelled += 1
                    self.ledger.close(message[1], "cancelled")
        except (EOFError, OSError):
            self._last_heard_us = None if not self._process.is_alive() else self._last_heard_us

    def _park(
        self, sent_us: int, plan: EncodedPlan, request: PlanRequest, now_us: int, request_id: int
    ) -> None:
        assert self._deliberation is not None
        delay = self._deliberation.delay_us(plan.response.tokens)
        ready = None if delay is None else sent_us + delay
        self._parked = (sent_us, plan, request, ready, request_id)
        self._release(now_us)

    def _release(self, now_us: int) -> None:
        """Submit the parked plan once its deliberation time has passed."""
        parked = self._parked
        if parked is None or self._deliberation is None:
            return
        sent, plan, request, ready, request_id = parked
        if ready is None:  # denied so far: the time starts when the budget returns
            delay = self._deliberation.delay_us(plan.response.tokens)
            if delay is None:
                self.denied_polls += 1
                return
            ready = now_us + delay
            self._parked = (sent, plan, request, ready, request_id)
        if now_us >= ready:
            self._parked = None
            self._submit(plan, request, now_us, request_id)

    def _overdue(self, now_us: int) -> None:
        """A request without a reply by its deadline: hand its epoch off, cancel its call."""
        for request_id, deadline in list(self._deadline_us.items()):
            if now_us <= deadline or request_id not in self._pending:
                continue
            request = self._pending.pop(request_id)
            self._deadline_us.pop(request_id, None)
            self._sent_us.pop(request_id, None)
            self._service.stats.deadline_misses += 1
            reason = f"no reply within {self._service.reply_budget_us} us"
            self.ledger.close(request_id, "deadline", reason)
            self._service.hand_off(request.epoch, now_us, reason)
            self._post(("cancel", request_id))

    def _budget(self, now_us: int) -> None:
        """Send the governor's pass budget when it changed, and every ``budget_period_us``."""
        if self._settings is None:
            return
        rate = float(self._settings.read().cortical_passes_per_s)
        last = self._budget_sent
        due = last is None or rate != last[0] or now_us - last[1] >= self._budget_period_us
        if due and self._post(("budget", rate)):
            self._budget_sent = (rate, now_us)
            self.budget_messages += 1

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
            for item in service.drain_feedback():
                self.ledger.verdict(item, service.newest_pose())
            self._budget(now)
            self._overdue(now)
            retry = self._retry
            if retry is not None and now >= retry[0] and not self._pending:
                self._retry = None
                self._send(retry[1], deadline_us=retry[2], attempt=retry[3])
            if not started:
                request = service.initial_request()
                if request is not None:
                    started = True
                    self._send(request)
            newer = service.next_request()
            if newer is not None:
                self._send(newer)
