# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""The three asynchronous buses of Brain-VPA (contracts, M1).

Paper anchors
-------------
* Table 4: assume-guarantee contract of the D-bus, X-bus and I-bus.
* Algorithm 1, lines 16-18 and 23-29: raising an interrupt; installing a pending goal
  packet at a chunk boundary with ACK or NACK.
* Section 3.4.1 (J1, J4): capture-time-indexed chunks; goal staleness, Eq. (37).
* Section 3.4.2 (A3, A4): shield-aware replanning; epoch fencing.
* Section 3.4.3 (G1, G4): admissibility of proposed goals; link loss.

Who may call what (single-writer discipline)
--------------------------------------------
==============  ==========================  ==========================================
Structure       Writer (exactly one thread)  Readers
==============  ==========================  ==========================================
X-bus window    fast loop (f_d)              brainstem (f_b), anyone
I-bus epoch     fast loop (f_d)              anyone
I-bus rings     fast loop (f_d)              one consumer per subscription
D-bus pending   cortex bridge                fast loop (f_d)
D-bus feedback  fast loop (f_d)              cortex bridge
D-bus active    fast loop (f_d)              brainstem (f_b), governor (f_g), anyone
D-bus contact   cortex bridge                fast loop (f_d)
==============  ==========================  ==========================================

Non-blocking guarantee
----------------------
No method in this module takes a lock, waits on a condition, sleeps or performs I/O. Every
call finishes in a number of steps bounded by a configured capacity, whatever the other
endpoint does. A cortex that floods the D-bus is told ``QUEUE_FULL``. A consumer that
stops reading lets its ring fill; later items are then counted as dropped for that
consumer, and the current interrupt stays readable through :meth:`IBus.latest`. The reflex
(f_b) and subcortical (f_d) loops therefore cannot block on the cortex or on the governor.

Two primitives carry all cross-thread traffic:

* :class:`LatestValue`: single-writer mailbox. Publishing is one reference store of an
  immutable object; reading is one reference load. A reader sees the old object or the
  new one and never a mixture, which is the atomic swap the contract asks for.
* :class:`SpscRing`: bounded single-producer / single-consumer FIFO (Lamport ring). Each
  index is written by one side only.

Both rely on one property only: a reference store and a reference load are each atomic.
That holds in GIL builds of CPython, where this module is tested (3.11 and 3.13). The
design keeps one writer per variable so that it also suits free-threaded builds, but it
has not been tested there. The structures are wait-free at the level of the algorithm;
the interpreter still serialises bytecodes, so hard real-time bounds are a Stage S1
property of the C++20 port, where :class:`LatestValue` maps to an atomic pointer swap (or
a triple buffer) and :class:`SpscRing` to a ring with two ``std::atomic`` indices. The
debug-time ownership guard (:class:`OwnershipError`) catches the one misuse that would
break these structures, a second writer.
"""

from __future__ import annotations

import enum
import math
import threading
from dataclasses import dataclass
from typing import Final, Generic, Protocol, TypeVar

import numpy as np

from .clock import ChunkTiming, TierSchedule, as_count, as_duration_us, as_timestamp_us
from .packets import (
    EnergyThermalState,
    ExecutionChunk,
    FloatArray,
    GoalPacket,
    InterfaceSpec,
    InterruptCause,
    InterruptPacket,
    Keyframe,
    ShieldConstraintSummary,
)
from .timing import DurationHistogram

__all__ = [
    "METRIC_TOLERANCE_M",
    "AdmissibilityCheck",
    "BusSet",
    "ChunkWindow",
    "DBus",
    "DBusConfig",
    "DBusStats",
    "FeedbackKind",
    "GoalFeedback",
    "HandOff",
    "IBus",
    "IBusStats",
    "IBusSubscription",
    "LatestValue",
    "MilestoneBearing",
    "NackReason",
    "OwnershipError",
    "RaiseResult",
    "RaiseStatus",
    "Resolution",
    "SpscRing",
    "StampedChunk",
    "SubmitStatus",
    "SwapContext",
    "SwapOutcome",
    "SwapResult",
    "XBus",
    "XBusStats",
    "XPublishResult",
    "XPublishStatus",
    "XRead",
    "always_admissible",
    "latent_staleness",
    "make_buses",
    "no_spatial_bearing",
    "within_latent_staleness",
]

T = TypeVar("T")


# ---------------------------------------------------------------------------
# Cross-thread primitives
# ---------------------------------------------------------------------------
class OwnershipError(RuntimeError):
    """A single-writer or single-consumer endpoint was used from a second thread."""


class _Owner:
    """Pins one endpoint to the first thread that uses it. Debug aid, no synchronisation."""

    __slots__ = ("_enabled", "_ident", "_what")

    def __init__(self, what: str, enabled: bool) -> None:
        self._what = what
        self._enabled = enabled
        self._ident: int | None = None

    def check(self) -> None:
        if not self._enabled:
            return
        me = threading.get_ident()
        owner = self._ident
        if owner is None:
            self._ident = me
        elif owner != me:
            raise OwnershipError(
                f"{self._what} belongs to thread {owner} and was called from thread {me};"
                " this endpoint is single-threaded by contract"
            )

    def release(self) -> None:
        self._ident = None


class LatestValue(Generic[T]):
    """Wait-free single-writer, multi-reader mailbox holding the most recent value.

    The value must be immutable (a frozen dataclass, a tuple, an int): readers keep the
    reference they loaded for as long as they like.
    """

    __slots__ = ("_slot", "_writer")

    def __init__(self, initial: T, *, name: str, enforce_ownership: bool = True) -> None:
        self._slot: T = initial
        self._writer = _Owner(f"{name} (writer)", enforce_ownership)

    def publish(self, value: T) -> None:
        """Replace the value. Writer thread only."""
        self._writer.check()
        self._slot = value

    def read(self) -> T:
        """Load the current value. Any thread."""
        return self._slot

    def release_writer(self) -> None:
        """Hand the writer endpoint to another thread (call before that thread starts)."""
        self._writer.release()


class SpscRing(Generic[T]):
    """Bounded single-producer / single-consumer FIFO that never blocks.

    ``_tail`` is written by the producer only and ``_head`` by the consumer only. The
    producer stores the item before it advances ``_tail``; the consumer clears the slot
    before it advances ``_head``. A stale read of the other side's index is conservative:
    the producer may see a ring as full, the consumer as empty, one call too long.
    """

    __slots__ = ("_buf", "_cap", "_consumer", "_head", "_producer", "_rejected", "_tail")

    def __init__(self, capacity: int, *, name: str, enforce_ownership: bool = True) -> None:
        self._cap: int = as_count(capacity, "capacity", minimum=1)
        self._buf: list[T | None] = [None] * self._cap
        self._head = 0
        self._tail = 0
        self._rejected = 0
        self._producer = _Owner(f"{name} (producer)", enforce_ownership)
        self._consumer = _Owner(f"{name} (consumer)", enforce_ownership)

    @property
    def capacity(self) -> int:
        return self._cap

    @property
    def rejected(self) -> int:
        """Pushes refused because the ring was full."""
        return self._rejected

    def approx_size(self) -> int:
        """Number of queued items; exact for either endpoint's own thread, a lower or
        upper estimate by at most the concurrent traffic otherwise."""
        head = self._head
        return self._tail - head

    def try_push(self, item: T) -> bool:
        """Append ``item``; return ``False`` at once if the ring is full. Producer only."""
        self._producer.check()
        if item is None:
            raise ValueError("None cannot be queued: it is the empty-ring result of try_pop")
        tail = self._tail
        if tail - self._head >= self._cap:
            self._rejected += 1
            return False
        self._buf[tail % self._cap] = item
        self._tail = tail + 1
        return True

    def try_pop(self) -> T | None:
        """Remove and return the oldest item, or ``None`` if the ring is empty. Consumer only."""
        self._consumer.check()
        head = self._head
        if head >= self._tail:
            return None
        index = head % self._cap
        item = self._buf[index]
        self._buf[index] = None
        self._head = head + 1
        return item

    def drain(self, limit: int | None = None) -> list[T]:
        """Pop up to ``limit`` items (default: one ring's worth). Consumer only."""
        bound = self._cap if limit is None else as_count(limit, "limit")
        items: list[T] = []
        for _ in range(bound):
            item = self.try_pop()
            if item is None:
                break
            items.append(item)
        return items

    def release_endpoints(self) -> None:
        """Hand both endpoints to other threads (call before those threads start)."""
        self._producer.release()
        self._consumer.release()


# ---------------------------------------------------------------------------
# X-bus: thalamus/cerebellum -> brainstem, at f_d
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class StampedChunk:
    """A chunk with its bus envelope.

    Attributes:
        seq: bus-assigned sequence number, consecutive from 0.
        t_arrival_us: time the chunk became available to the brainstem [us]; this is the
            switching time ``tau_s`` of the cross-fade, Eq. (35).
        chunk: the payload.
    """

    seq: int
    t_arrival_us: int
    chunk: ExecutionChunk


@dataclass(frozen=True, slots=True)
class ChunkWindow:
    """Immutable snapshot of the most recent chunks, oldest first.

    The brainstem needs more than the newest chunk: during a cross-fade it reads the
    previous one too, and while fades overlap (Section 3.4.1) the one before that.
    """

    entries: tuple[StampedChunk, ...] = ()

    @property
    def newest(self) -> StampedChunk | None:
        return self.entries[-1] if self.entries else None

    @property
    def previous(self) -> StampedChunk | None:
        return self.entries[-2] if len(self.entries) >= 2 else None

    def covering(self, now_us: int, knot_spacing_us: int) -> tuple[StampedChunk, ...]:
        """Entries that have arrived by ``now_us`` and are still defined at ``now_us``."""
        return tuple(
            e
            for e in self.entries
            if e.t_arrival_us <= now_us and e.chunk.covers(now_us, knot_spacing_us)
        )


class XPublishStatus(enum.Enum):
    PUBLISHED = "published"
    SPEC_MISMATCH = "spec_mismatch"
    OUT_OF_ORDER = "out_of_order"
    FUTURE_CAPTURE = "future_capture"
    EXPIRED_ON_ARRIVAL = "expired_on_arrival"


@dataclass(frozen=True, slots=True)
class XPublishResult:
    """Outcome of :meth:`XBus.publish`.

    Attributes:
        status: published, or the reason for rejection.
        seq: sequence number given to the chunk, or ``-1`` if rejected.
        age_us: chunk age at publication, ``now - t_cap`` [us].
        late: the age exceeded ``ell_max`` (the chunk is still published; the sender's
            obligation is statistical and the receiver indexes by capture time).
        detail: human-readable explanation of a rejection.
    """

    status: XPublishStatus
    seq: int
    age_us: int
    late: bool
    detail: str = ""


@dataclass(frozen=True, slots=True)
class XRead:
    """What the brainstem gets on a tick.

    Attributes:
        window: snapshot of recent chunks.
        hold: no chunk that has arrived covers ``now``; Algorithm 1 lines 2-4 apply and the
            reference is ``r <- 0``.
        newest_age_us: ``now - t_cap`` of the newest chunk [us], or ``None`` if there is none.
    """

    window: ChunkWindow
    hold: bool
    newest_age_us: int | None


@dataclass(frozen=True, slots=True)
class XBusStats:
    published: int
    late: int
    max_age_us: int
    rejected: dict[XPublishStatus, int]


class XBus:
    """Fast execution bus. One producer (fast loop), any number of wait-free readers.

    Sender obligations checked here: chunks conform to the spec, capture times increase
    strictly, and a chunk is not already expired when it arrives. Ages above ``ell_max``
    are counted. Receiver side: :meth:`read` returns an atomic snapshot and the hold flag.

    Args:
        spec: interface specification of the embodiment.
        timing: chunk timing; must agree with ``spec`` on ``H`` and ``Delta``.
        history_depth: chunks kept in the window (``>= 2``). With non-overlapping fades two
            suffice; keep one more per fade that can overlap.
    """

    def __init__(
        self,
        spec: InterfaceSpec,
        timing: ChunkTiming,
        *,
        history_depth: int = 4,
        enforce_ownership: bool = True,
    ) -> None:
        if (
            timing.horizon_knots != spec.horizon_knots
            or timing.knot_spacing_us != spec.knot_spacing_us
        ):
            raise ValueError(
                "ChunkTiming and InterfaceSpec disagree on the chunk horizon: "
                f"H={timing.horizon_knots} x Delta={timing.knot_spacing_us} us versus "
                f"H={spec.horizon_knots} x Delta={spec.knot_spacing_us} us"
            )
        self._spec = spec
        self._timing = timing
        self._depth: int = as_count(history_depth, "history_depth", minimum=2)
        self._window: LatestValue[ChunkWindow] = LatestValue(
            ChunkWindow(), name="X-bus window", enforce_ownership=enforce_ownership
        )
        self._next_seq = 0
        self._late = 0
        self._max_age_us = 0
        self._ages: DurationHistogram | None = None
        self._rejected: dict[XPublishStatus, int] = {
            s: 0 for s in XPublishStatus if s is not XPublishStatus.PUBLISHED
        }

    def record_ages(self, histogram: DurationHistogram | None) -> None:
        """Record the age of every published chunk in ``histogram`` (None: stop). The
        histogram belongs to the fast-loop thread, like :meth:`publish`."""
        self._ages = histogram

    @property
    def timing(self) -> ChunkTiming:
        return self._timing

    def publish(self, chunk: ExecutionChunk, now_us: int) -> XPublishResult:
        """Publish a chunk that became available at ``now_us``. Fast-loop thread only."""
        if not isinstance(chunk, ExecutionChunk):
            raise TypeError(f"expected ExecutionChunk, got {type(chunk).__name__}")
        now = as_timestamp_us(now_us, "now_us")
        age = now - chunk.t_cap_us
        violation = chunk.spec_violation(self._spec)
        if violation is not None:
            return self._reject(XPublishStatus.SPEC_MISMATCH, age, violation)
        if age < 0:
            return self._reject(
                XPublishStatus.FUTURE_CAPTURE,
                age,
                f"t_cap={chunk.t_cap_us} us is later than now={now} us",
            )
        window = self._window.read()
        newest = window.newest
        if newest is not None and (
            chunk.t_cap_us <= newest.chunk.t_cap_us or now < newest.t_arrival_us
        ):
            return self._reject(
                XPublishStatus.OUT_OF_ORDER,
                age,
                f"t_cap={chunk.t_cap_us} us, arrival={now} us do not follow"
                f" t_cap={newest.chunk.t_cap_us} us, arrival={newest.t_arrival_us} us",
            )
        if age > self._timing.horizon_us:
            return self._reject(
                XPublishStatus.EXPIRED_ON_ARRIVAL,
                age,
                f"age {age} us exceeds the horizon H*Delta={self._timing.horizon_us} us",
            )
        seq = self._next_seq
        entry = StampedChunk(seq=seq, t_arrival_us=now, chunk=chunk)
        self._window.publish(ChunkWindow((*window.entries, entry)[-self._depth :]))
        self._next_seq = seq + 1
        late = age > self._timing.ell_max_us
        if late:
            self._late += 1
        self._max_age_us = max(self._max_age_us, age)
        if self._ages is not None:
            self._ages.record(age)
        return XPublishResult(XPublishStatus.PUBLISHED, seq, age, late)

    def window(self) -> ChunkWindow:
        """Atomic snapshot of the recent chunks. Any thread, wait-free."""
        return self._window.read()

    def read(self, now_us: int) -> XRead:
        """Snapshot plus the hold decision for a brainstem tick at ``now_us``. Any thread."""
        now = as_timestamp_us(now_us, "now_us")
        window = self._window.read()
        spacing = self._timing.knot_spacing_us
        hold = True
        for entry in window.entries:
            if entry.t_arrival_us <= now and entry.chunk.covers(now, spacing):
                hold = False
                break
        newest = window.newest
        return XRead(window, hold, None if newest is None else now - newest.chunk.t_cap_us)

    def stats(self) -> XBusStats:
        return XBusStats(self._next_seq, self._late, self._max_age_us, dict(self._rejected))

    def _reject(self, status: XPublishStatus, age: int, detail: str) -> XPublishResult:
        self._rejected[status] += 1
        return XPublishResult(status, -1, age, False, detail)


# ---------------------------------------------------------------------------
# I-bus: subcortex -> cortex and hippocampus, interrupt-driven
# ---------------------------------------------------------------------------
class RaiseStatus(enum.Enum):
    RAISED = "raised"
    SUPPRESSED_REFRACTORY = "suppressed_refractory"


@dataclass(frozen=True, slots=True)
class RaiseResult:
    """Outcome of :meth:`IBus.raise_interrupt`.

    Attributes:
        status: raised, or suppressed by the refractory period.
        epoch: current epoch ``j`` after the call (unchanged if suppressed).
        packet: the interrupt that was raised, else ``None``.
        retry_after_us: remaining refractory time [us]; 0 if raised.
        undelivered: names of subscriptions whose ring was full. The interrupt still
            counts and stays readable through :meth:`IBus.latest`.
    """

    status: RaiseStatus
    epoch: int
    packet: InterruptPacket | None
    retry_after_us: int
    undelivered: tuple[str, ...] = ()


class Resolution(enum.Enum):
    """How an interrupt ended (Table 4, receiver guarantees of the I-bus)."""

    GOAL_ACCEPTED = "goal_accepted"  #: a goal packet with ``ack == j`` was installed
    TERMINAL_HANDOFF = "terminal_handoff"  #: explicit hand-off to the terminal safe behavior


@dataclass(frozen=True, slots=True)
class IBusStats:
    raised: dict[InterruptCause, int]
    suppressed: int
    undelivered: dict[str, int]


class IBusSubscription:
    """Consumer endpoint of the I-bus for one subscriber (the cortex bridge, the hippocampus)."""

    __slots__ = ("_ring", "name")

    def __init__(self, name: str, ring: SpscRing[InterruptPacket]) -> None:
        self.name = name
        self._ring = ring

    def poll(self) -> InterruptPacket | None:
        """Next unread interrupt, or ``None``. Never blocks."""
        return self._ring.try_pop()

    def drain(self) -> list[InterruptPacket]:
        """All unread interrupts, oldest first, up to one ring's worth."""
        return self._ring.drain()

    @property
    def dropped(self) -> int:
        """Interrupts this subscriber missed because its ring was full."""
        return self._ring.rejected


class IBus:
    """Upward interrupt bus and owner of the epoch ``j``.

    Sender obligations enforced here: the cause is an element of ``C``; a refractory
    period ``T_ref`` separates consecutive interrupts; every raised interrupt increments
    the epoch. The bus also records whether the current interrupt is still outstanding,
    because the subcortex must hold a safe primitive until it is resolved or escalated.

    All mutating methods belong to the fast-loop thread. :attr:`epoch` and :meth:`latest`
    may be read from any thread.

    Args:
        spec: interface specification of the embodiment.
        refractory_us: ``T_ref`` [us]; 0 disables suppression.
    """

    def __init__(
        self, spec: InterfaceSpec, *, refractory_us: int, enforce_ownership: bool = True
    ) -> None:
        self._spec = spec
        self._refractory_us: int = as_duration_us(refractory_us, "refractory_us", allow_zero=True)
        self._enforce = enforce_ownership
        self._owner = _Owner("I-bus (fast loop)", enforce_ownership)
        self._epoch = 0
        self._last_raise_us: int | None = None
        self._outstanding: int | None = None
        self._latest: LatestValue[InterruptPacket | None] = LatestValue(
            None, name="I-bus latest", enforce_ownership=enforce_ownership
        )
        self._rings: list[tuple[str, SpscRing[InterruptPacket]]] = []
        self._live = False
        self._suppressed = 0
        self._raised: dict[InterruptCause, int] = {c: 0 for c in InterruptCause}

    # -- setup ------------------------------------------------------------
    def subscribe(self, name: str, *, capacity: int = 16) -> IBusSubscription:
        """Add a subscriber. Allowed only before the first interrupt is raised."""
        if self._live:
            raise RuntimeError("I-bus subscriptions are fixed once the first interrupt is raised")
        if any(existing == name for existing, _ in self._rings):
            raise ValueError(f"duplicate I-bus subscription name: {name!r}")
        ring: SpscRing[InterruptPacket] = SpscRing(
            capacity, name=f"I-bus -> {name}", enforce_ownership=self._enforce
        )
        self._rings.append((name, ring))
        return IBusSubscription(name, ring)

    # -- readers ----------------------------------------------------------
    @property
    def epoch(self) -> int:
        """Current epoch ``j``; 0 until the first interrupt."""
        return self._epoch

    @property
    def refractory_us(self) -> int:
        return self._refractory_us

    def latest(self) -> InterruptPacket | None:
        """The most recent interrupt, independent of any subscriber's ring."""
        return self._latest.read()

    @property
    def outstanding_epoch(self) -> int | None:
        """Epoch of the interrupt that is neither resolved nor superseded, else ``None``."""
        return self._outstanding

    def refractory_remaining_us(self, now_us: int) -> int:
        """Time until the next interrupt may be raised [us]; 0 if one may be raised now."""
        now = as_timestamp_us(now_us, "now_us")
        if self._last_raise_us is None:
            return 0
        return max(0, self._last_raise_us + self._refractory_us - now)

    # -- fast-loop side ---------------------------------------------------
    def raise_interrupt(
        self,
        *,
        cause: InterruptCause,
        t_us: int,
        z: FloatArray,
        m: int,
        sigma_bar_window: FloatArray,
        b: ShieldConstraintSummary,
        keyframes: tuple[Keyframe, ...],
        energy_thermal: EnergyThermalState,
    ) -> RaiseResult:
        """Raise ``I_{j+1}`` unless the refractory period is still running.

        The refractory clock is ``t_us``, the time of the raising decision. An interrupt is
        allowed when ``t_us - t_last >= T_ref``. A malformed payload raises
        :class:`~brain_vpa.contracts.packets.PacketValidationError` and leaves the epoch
        unchanged.
        """
        self._owner.check()
        now = as_timestamp_us(t_us, "t_us")
        last = self._last_raise_us
        if last is not None:
            if now < last:
                raise ValueError(f"interrupt time moved backwards: t_us={now} us after {last} us")
            remaining = last + self._refractory_us - now
            if remaining > 0:
                self._suppressed += 1
                return RaiseResult(RaiseStatus.SUPPRESSED_REFRACTORY, self._epoch, None, remaining)
        epoch = self._epoch + 1
        packet = InterruptPacket(
            j=epoch,
            cause=cause,
            t_us=now,
            z=z,
            m=m,
            sigma_bar_window=sigma_bar_window,
            b=b,
            keyframes=keyframes,
            energy_thermal=energy_thermal,
        )
        packet.check_spec(self._spec)
        # Commit. The epoch moves first so that no reader can hold I_j while epoch < j.
        self._live = True
        self._epoch = epoch
        self._last_raise_us = now
        self._outstanding = epoch
        self._raised[packet.cause] += 1
        self._latest.publish(packet)
        undelivered = tuple(name for name, ring in self._rings if not ring.try_push(packet))
        return RaiseResult(RaiseStatus.RAISED, epoch, packet, 0, undelivered)

    def resolve(self, epoch: int, how: Resolution) -> bool:
        """Mark interrupt ``epoch`` as resolved. Returns ``False`` (and changes nothing) if
        ``epoch`` is not the outstanding one, for example because it was superseded."""
        self._owner.check()
        if not isinstance(how, Resolution):
            raise TypeError(f"expected Resolution, got {type(how).__name__}")
        if self._outstanding is None or as_count(epoch, "epoch") != self._outstanding:
            return False
        self._outstanding = None
        return True

    def stats(self) -> IBusStats:
        return IBusStats(
            dict(self._raised), self._suppressed, {n: r.rejected for n, r in self._rings}
        )


# ---------------------------------------------------------------------------
# D-bus: cortex -> subcortex, event-driven
# ---------------------------------------------------------------------------
def _sum_sq_diff(z_now: FloatArray, z_snap: FloatArray) -> float:
    """``||z_now - z_snap||_2^2`` in float64. FP16 inputs are widened before subtracting,
    so the difference of two FP16 values is exact."""
    if z_now.shape != z_snap.shape or z_now.ndim != 1:
        raise ValueError(f"latent shapes differ or are not rank 1: {z_now.shape} vs {z_snap.shape}")
    diff = z_now.astype(np.float64) - z_snap.astype(np.float64)
    return float(np.dot(diff, diff))


def _check_scale(latent_scale: float) -> float:
    scale = float(latent_scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"latent_scale (gamma_bar*) must be finite and > 0, got {latent_scale}")
    return scale


def latent_staleness(z_now: FloatArray, z_snap: FloatArray, latent_scale: float) -> float:
    """``D_stale = ||z_now - z_snap||_2 / (sqrt(2 d) * gamma_bar*)`` of Eq. (37).

    Args:
        z_now: current latent, shape ``(d,)``.
        z_snap: latent of the snapshot the plan was computed from, shape ``(d,)``.
        latent_scale: frozen running latent scale ``gamma_bar*``, ``> 0``.
    """
    scale = _check_scale(latent_scale)
    return math.sqrt(_sum_sq_diff(z_now, z_snap)) / (math.sqrt(2.0 * z_now.shape[0]) * scale)


def within_latent_staleness(
    z_now: FloatArray, z_snap: FloatArray, latent_scale: float, kappa_stale: float
) -> bool:
    """Decision form of Eq. (37): ``D_stale <= kappa_stale``.

    Evaluated without square roots as ``||dz||^2 <= kappa^2 * 2 d * gamma_bar*^2``, so the
    verdict at the boundary does not depend on how two square roots happen to round.
    """
    scale = _check_scale(latent_scale)
    kappa = float(kappa_stale)
    if not math.isfinite(kappa) or kappa < 0.0:
        raise ValueError(f"kappa_stale must be finite and >= 0, got {kappa_stale}")
    bound = (kappa * kappa) * (2.0 * z_now.shape[0]) * (scale * scale)
    return bool(_sum_sq_diff(z_now, z_snap) <= bound)


class NackReason(enum.Enum):
    """Why a goal packet was refused. Checked in this order; the first failure is reported."""

    SPEC_MISMATCH = "spec_mismatch"  #: not well-typed for this embodiment
    NON_MONOTONE_K = "non_monotone_k"  #: ``k`` not above every ``k`` seen so far
    EPOCH_MISMATCH = "epoch_mismatch"  #: ``ack != j`` (A4); the plan answers another interrupt
    CLOCK_SKEW = "clock_skew"  #: snapshot time lies in the future
    TTL_EXPIRED = "ttl_expired"  #: age beyond TTL (A4)
    LATENT_STALE = "latent_stale"  #: ``D_stale > kappa_stale`` (J4, Eq. 37)
    INADMISSIBLE = "inadmissible"  #: milestones outside the latent support (G1)
    SHIELD_PARAMS_NOT_VERIFIED = "shield_params_not_verified"  #: ``xi_Pi`` not in ``Xi`` (A1)
    SHIELD_INFEASIBLE = "shield_infeasible"  #: first milestone in a blocked sector (A3)
    VALIDATOR_FAULT = "validator_fault"  #: an injected check raised; refused fail-closed
    SUPERSEDED_BY_NEWER = "superseded_by_newer"  #: valid, but a newer valid packet arrived
    #: at the same chunk boundary
    #: a waypoint farther from the odometry origin than the fence (opt-in, Milestone 17)
    OUTSIDE_FENCE = "outside_fence"
    #: a waypoint outside the altitude band (opt-in, Milestone 17)
    OUTSIDE_ALTITUDE = "outside_altitude"
    #: the mission's milestones would exceed ``M_max`` (Proposition 10; opt-in, Milestone 17)
    MILESTONE_BUDGET = "milestone_budget"


#: Refusals after which the plan cannot be repaired under the same snapshot: the paper
#: prescribes a fresh interrupt for staleness (J4); TTL expiry is the same situation.
_FRESH_INTERRUPT_REASONS: Final[frozenset[NackReason]] = frozenset(
    {NackReason.TTL_EXPIRED, NackReason.LATENT_STALE}
)
#: Refusals that ask the cortex to plan around the shield's constraints (A3, shield-aware
#: replanning): the subcortex raises ``BLOCKED`` with ``b_t``. Without it, a refused first
#: plan leaves the fast loop with no plan and no interrupt for the rest of the mission.
_REPLAN_BLOCKED_REASONS: Final[frozenset[NackReason]] = frozenset({NackReason.SHIELD_INFEASIBLE})
#: How far past the fence or the altitude band a waypoint may lie and still be met [m]: goal
#: features are float32, which rounds a waypoint at the 50 m fence by a few micrometres, so a
#: waypoint admission placed on a bound stays inside it.
METRIC_TOLERANCE_M: Final = 1e-3


class FeedbackKind(enum.Enum):
    ACK = "ack"
    NACK = "nack"


@dataclass(frozen=True, slots=True)
class GoalFeedback:
    """ACK or NACK for one goal packet, returned to the cortex within ``T_d``.

    Attributes:
        kind: ACK or NACK.
        k: sequence number of the packet answered.
        ack: epoch the packet claimed to answer.
        epoch: receiver's epoch ``j`` when the packet was judged.
        t_us: time of the verdict [us].
        reason: NACK reason, ``None`` for an ACK.
        detail: human-readable explanation.
        d_stale: ``D_stale`` of Eq. (37) if it was evaluated, else ``None``.
        fresh_interrupt: the subcortex will raise a fresh interrupt for this refusal.
    """

    kind: FeedbackKind
    k: int
    ack: int
    epoch: int
    t_us: int
    reason: NackReason | None = None
    detail: str = ""
    d_stale: float | None = None
    fresh_interrupt: bool = False


class SubmitStatus(enum.Enum):
    ENQUEUED = "enqueued"
    QUEUE_FULL = "queue_full"


class SwapOutcome(enum.Enum):
    NO_PENDING = "no_pending"  #: nothing to do
    DEFERRED = "deferred"  #: not a chunk boundary; pending packets were left untouched
    INSTALLED = "installed"  #: a packet became the active goal
    REJECTED = "rejected"  #: every pending packet was refused; behavior unchanged


@dataclass(frozen=True, slots=True)
class SwapResult:
    """Outcome of :meth:`DBus.try_swap`.

    Attributes:
        outcome: see :class:`SwapOutcome`.
        feedback: every ACK and NACK emitted by this call, in order.
        installed: the packet that became active, else ``None``. On installation the
            caller resets the milestone pointer, ``m <- 1`` (Algorithm 1, line 25).
        raise_fresh_interrupt: no packet was installed and at least one was refused for
            staleness or TTL, so the caller should raise a fresh interrupt (J4).
        replan_blocked: no packet was installed and at least one was refused because its
            first milestone lies in a sector with too little free range (A3), so the caller
            should raise ``BLOCKED`` with ``b_t`` and let the cortex plan around it.
    """

    outcome: SwapOutcome
    feedback: tuple[GoalFeedback, ...] = ()
    installed: GoalPacket | None = None
    raise_fresh_interrupt: bool = False
    replan_blocked: bool = False


class AdmissibilityCheck(Protocol):
    """Milestone admissibility (G1): ``True`` iff every proposed goal lies inside the
    latent support (k-NN distance to the episodic store below a calibrated quantile).
    Runs on the fast-loop thread and must be bounded-time and non-blocking."""

    def __call__(self, packet: GoalPacket) -> bool: ...


class MilestoneBearing(Protocol):
    """Body-frame azimuth [rad] of the first milestone, or ``None`` if it has no spatial
    bearing. Runs on the fast-loop thread and must be bounded-time and non-blocking."""

    def __call__(self, packet: GoalPacket) -> float | None: ...


def always_admissible(packet: GoalPacket) -> bool:
    """Explicit bypass of the admissibility check, for bring-up before M3 provides the
    k-NN support test. Naming the bypass keeps it visible at the composition root."""
    return True


def no_spatial_bearing(packet: GoalPacket) -> float | None:
    """Explicit statement that milestones carry no bearing, which makes the sector check
    of (A3) not applicable (fixed-base arm, or bring-up before M3)."""
    return None


@dataclass(frozen=True, slots=True, kw_only=True)
class DBusConfig:
    """Thresholds of the D-bus. None has a default: each is a calibrated quantity.

    Attributes:
        kappa_stale: staleness threshold ``kappa_stale`` of Eq. (37), dimensionless, ``> 0``.
        min_free_range_m: minimum free range of the first milestone's sector (A3) [m], ``>= 0``.
        cortex_timeout_us: ``T_C^max``, longest silence of the cortex before ``LINK`` [us].
        refuse_unobserved_sector: refuse a goal whose first milestone lies outside the
            free-range histogram. ``False`` accepts it: (A3) is a liveness aid, and safety
            rests on the shield alone (Proposition 9).
        pending_capacity: goal packets the cortex may queue between chunk boundaries.
        feedback_capacity: ACK/NACK records kept for a cortex that is slow to poll.
        fence_radius_m: refuse a packet with a waypoint (its goal features read as
            ``(x, y, z, ...)`` in the odometry frame, the quadrotor's) farther from the
            odometry origin than this, horizontally [m] (``OUTSIDE_FENCE``). Admission applies
            the same fence on the cortex's side; this is the receiver's own copy, for a cortex
            that skips admission. None (the default) checks no fence, as before Milestone 17.
        altitude_band_m: refuse a packet with a waypoint below the first or above the second
            altitude [m] (``OUTSIDE_ALTITUDE``); None (the default) checks no band. Both bounds
            are met within ``METRIC_TOLERANCE_M`` (goal features are float32) and are checked
            after the shield's (A3), before ``max_milestones``.
        max_milestones: ``M_max`` of Proposition 10's mission bound, enforced by the receiver:
            a packet whose milestones would bring the ones installed in this mission (this
            D-bus's life) above it is refused (``MILESTONE_BUDGET``), after every other check.
            None (the default) leaves the bound to the cortex, as before Milestone 17: a cortex
            that keeps installing plans restarts the progress record with each and can keep a
            mission from ever reaching L4.
    """

    kappa_stale: float
    min_free_range_m: float
    cortex_timeout_us: int
    refuse_unobserved_sector: bool = False
    pending_capacity: int = 4
    feedback_capacity: int = 16
    fence_radius_m: float | None = None
    altitude_band_m: tuple[float, float] | None = None
    max_milestones: int | None = None

    def __post_init__(self) -> None:
        kappa = float(self.kappa_stale)
        if not math.isfinite(kappa) or kappa <= 0.0:
            raise ValueError(f"kappa_stale must be finite and > 0, got {self.kappa_stale}")
        free = float(self.min_free_range_m)
        if not math.isfinite(free) or free < 0.0:
            raise ValueError(
                f"min_free_range_m must be finite and >= 0, got {self.min_free_range_m}"
            )
        object.__setattr__(self, "kappa_stale", kappa)
        object.__setattr__(self, "min_free_range_m", free)
        object.__setattr__(
            self, "cortex_timeout_us", as_duration_us(self.cortex_timeout_us, "cortex_timeout_us")
        )
        object.__setattr__(
            self, "pending_capacity", as_count(self.pending_capacity, "pending_capacity", minimum=1)
        )
        object.__setattr__(
            self,
            "feedback_capacity",
            as_count(self.feedback_capacity, "feedback_capacity", minimum=1),
        )
        if self.fence_radius_m is not None:
            fence = float(self.fence_radius_m)
            if not math.isfinite(fence) or fence <= 0.0:
                raise ValueError(f"fence_radius_m must be finite and > 0, got {fence}")
            object.__setattr__(self, "fence_radius_m", fence)
        if self.altitude_band_m is not None:
            band = tuple(float(v) for v in self.altitude_band_m)
            if len(band) != 2 or not all(map(math.isfinite, band)) or not band[0] < band[1]:
                raise ValueError(
                    f"altitude_band_m must be (lowest, highest) with lowest < highest, got "
                    f"{self.altitude_band_m}"
                )
            object.__setattr__(self, "altitude_band_m", band)
        if self.max_milestones is not None:
            object.__setattr__(
                self, "max_milestones", as_count(self.max_milestones, "max_milestones", minimum=1)
            )


@dataclass(frozen=True, slots=True, eq=False)
class SwapContext:
    """State of the fast loop at the moment it offers the D-bus a chunk boundary.

    Attributes:
        tick: brainstem tick index ``n``.
        now_us: current time [us].
        epoch: current epoch ``j`` (``IBus.epoch``).
        z_now: current latent ``z_now``, shape ``(d,)``, latent dtype.
        latent_scale: frozen running latent scale ``gamma_bar*``, ``> 0``.
        shield_summary: latest ``b_t``, or ``None`` before the shield has reported.
    """

    tick: int
    now_us: int
    epoch: int
    z_now: FloatArray
    latent_scale: float
    shield_summary: ShieldConstraintSummary | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "tick", as_count(self.tick, "tick"))
        object.__setattr__(self, "now_us", as_timestamp_us(self.now_us, "now_us"))
        object.__setattr__(self, "epoch", as_count(self.epoch, "epoch"))
        object.__setattr__(self, "latent_scale", _check_scale(self.latent_scale))
        if not isinstance(self.z_now, np.ndarray) or self.z_now.ndim != 1:
            raise ValueError("z_now must be a rank-1 numpy array")
        if self.shield_summary is not None and not isinstance(
            self.shield_summary, ShieldConstraintSummary
        ):
            raise TypeError("shield_summary must be a ShieldConstraintSummary or None")


@dataclass(frozen=True, slots=True)
class DBusStats:
    installed: int
    refused: dict[NackReason, int]
    feedback_dropped: int
    submit_rejected: int
    hand_offs: int = 0
    stale_hand_offs: int = 0
    milestones_installed: int = 0


@dataclass(frozen=True, slots=True)
class HandOff:
    """The cortex has no plan for an epoch: the explicit hand-off to the terminal safe behavior
    of Table 4 (the I-bus's guarantee: a goal packet with ``ack = j`` or this). The fast loop
    takes it at its next decision, for its current epoch only (epoch fencing), and goes to L4.

    Attributes:
        epoch: the epoch handed off (0: the first plan, before any interrupt).
        t_us: when the cortex gave up [us].
        reason: why (the planner's last error, or the reply's deadline).
    """

    epoch: int
    t_us: int
    reason: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.epoch, bool) or not isinstance(self.epoch, int) or self.epoch < 0:
            raise ValueError("epoch must be an int >= 0")
        object.__setattr__(self, "t_us", as_timestamp_us(self.t_us, "t_us"))
        if not isinstance(self.reason, str):
            raise TypeError("reason must be a string")


@dataclass(frozen=True, slots=True)
class _Verdict:
    reason: NackReason | None
    detail: str = ""
    d_stale: float | None = None


_ACCEPT: Final[_Verdict] = _Verdict(None)


class DBus:
    """Downward goal bus with validation, epoch fencing and atomic chunk-boundary swap.

    Cortex side (one thread: the cortex bridge): :meth:`submit`, :meth:`keep_alive`,
    :meth:`poll_feedback`. Subcortex side (one thread: the fast loop): :meth:`try_swap`,
    :meth:`link_age_us`, :meth:`link_expired`. :meth:`active` may be read from any thread.

    A packet is installed only at a decision tick (a chunk boundary), by one reference
    store, and only if all of the following hold (Algorithm 1 line 24; Section 3.4.2 A4):
    it is well-typed for the embodiment, ``k`` is monotone, ``ack == j``, its age is
    within TTL, ``D_stale <= kappa_stale``, its milestones are admissible, ``xi_Pi`` is in
    ``Xi``, and its first milestone does not lie in a blocked sector. Where the configuration
    asks for them (Milestone 17, opt-in), its waypoints also lie inside the fence and the
    altitude band, and the mission's milestones stay within ``M_max``. Otherwise the
    current behavior is kept and a NACK with the first failing reason is returned.

    Args:
        spec: interface specification of the embodiment.
        schedule: tier schedule; it defines which ticks are chunk boundaries.
        config: thresholds.
        admissibility: admissibility check (G1), or :func:`always_admissible`.
        milestone_bearing: bearing of the first milestone (A3), or :func:`no_spatial_bearing`.
        t0_us: creation time [us]; the cortical-link age is measured from here until the
            cortex first makes contact.
    """

    def __init__(
        self,
        spec: InterfaceSpec,
        schedule: TierSchedule,
        config: DBusConfig,
        *,
        admissibility: AdmissibilityCheck,
        milestone_bearing: MilestoneBearing,
        t0_us: int,
        enforce_ownership: bool = True,
    ) -> None:
        bounded = config.fence_radius_m is not None or config.altitude_band_m is not None
        if bounded and spec.d_goal_feature < 3:
            raise ValueError(
                f"a fence or an altitude band reads waypoints (x, y, z, ...) from the goal"
                f" features; this embodiment's are {spec.d_goal_feature} wide"
            )
        self._spec = spec
        self._schedule = schedule
        self._config = config
        self._admissibility = admissibility
        self._bearing = milestone_bearing
        self._pending: SpscRing[GoalPacket] = SpscRing(
            config.pending_capacity, name="D-bus pending", enforce_ownership=enforce_ownership
        )
        self._feedback: SpscRing[GoalFeedback] = SpscRing(
            config.feedback_capacity, name="D-bus feedback", enforce_ownership=enforce_ownership
        )
        self._active: LatestValue[GoalPacket | None] = LatestValue(
            None, name="D-bus active goal", enforce_ownership=enforce_ownership
        )
        self._contact: LatestValue[int] = LatestValue(
            as_timestamp_us(t0_us, "t0_us"),
            name="D-bus cortical contact",
            enforce_ownership=enforce_ownership,
        )
        self._highest_k = -1
        self._installed = 0
        self._milestones_installed = 0
        self._refused: dict[NackReason, int] = {r: 0 for r in NackReason}
        self._hand_off: LatestValue[HandOff | None] = LatestValue(
            None, name="D-bus hand-off", enforce_ownership=enforce_ownership
        )
        self._hand_off_taken: HandOff | None = None  # the fast loop's: the newest it judged
        self._hand_offs = 0
        self._stale_hand_offs = 0

    @property
    def config(self) -> DBusConfig:
        return self._config

    # -- cortex side ------------------------------------------------------
    def submit(self, packet: GoalPacket, now_us: int) -> SubmitStatus:
        """Queue a goal packet for the next chunk boundary. Returns at once; a full queue
        yields ``QUEUE_FULL`` and the cortex decides whether to retry."""
        if not isinstance(packet, GoalPacket):
            raise TypeError(f"expected GoalPacket, got {type(packet).__name__}")
        self._contact.publish(as_timestamp_us(now_us, "now_us"))
        if self._pending.try_push(packet):
            return SubmitStatus.ENQUEUED
        return SubmitStatus.QUEUE_FULL

    def keep_alive(self, now_us: int) -> None:
        """Record cortical contact without a packet ("a reply or keep-alive within T_C^max")."""
        self._contact.publish(as_timestamp_us(now_us, "now_us"))

    def poll_feedback(self) -> GoalFeedback | None:
        """Next unread ACK or NACK, or ``None``. Never blocks."""
        return self._feedback.try_pop()

    def hand_off(self, epoch: int, now_us: int, reason: str = "") -> HandOff:
        """Tell the subcortex there is no plan for ``epoch`` (Table 4): it goes to L4 at its
        next decision if ``epoch`` is still its current one. A hand-off is a reply, so it
        counts as contact. Never blocks; the newest hand-off replaces an older one unread."""
        record = HandOff(epoch, now_us, reason)
        self._hand_off.publish(record)
        self._contact.publish(record.t_us)
        return record

    # -- any thread -------------------------------------------------------
    def active(self) -> GoalPacket | None:
        """The installed goal packet, or ``None`` before the first installation."""
        return self._active.read()

    # -- subcortex side ---------------------------------------------------
    def link_age_us(self, now_us: int) -> int:
        """Time since the cortex last made contact [us]."""
        return max(0, as_timestamp_us(now_us, "now_us") - self._contact.read())

    def take_hand_off(self, epoch: int) -> HandOff | None:
        """The cortex's newest hand-off if it is new and for ``epoch``, the receiver's current
        epoch; a hand-off for an older epoch is stale (a newer interrupt has superseded it) and
        is counted and ignored. Fast-loop thread only."""
        record = self._hand_off.read()
        if record is None or record is self._hand_off_taken:
            return None
        self._hand_off_taken = record
        if record.epoch != epoch:
            self._stale_hand_offs += 1
            return None
        self._hand_offs += 1
        return record

    def link_expired(self, now_us: int) -> bool:
        """True iff the cortex has been silent for longer than ``T_C^max``; the fast loop
        then raises ``LINK`` and never waits on the link (G4)."""
        return self.link_age_us(now_us) > self._config.cortex_timeout_us

    def try_swap(self, ctx: SwapContext) -> SwapResult:
        """Judge pending packets and install the newest valid one. Fast-loop thread only.

        Call on every tick or on every decision tick; off a chunk boundary the call
        returns ``DEFERRED`` and touches nothing. The work is bounded by
        ``pending_capacity`` packets per call, whatever the cortex is doing.
        """
        if not isinstance(ctx, SwapContext):
            raise TypeError(f"expected SwapContext, got {type(ctx).__name__}")
        if not self._schedule.is_decision_tick(ctx.tick):
            return SwapResult(SwapOutcome.DEFERRED)
        z_now = ctx.z_now
        if z_now.shape != (self._spec.d_latent,) or z_now.dtype != self._spec.latent_dtype:
            # Our own side is malformed. Fail before any packet is taken off the queue.
            raise ValueError(
                f"SwapContext.z_now has shape {z_now.shape} and dtype {z_now.dtype}; expected"
                f" ({self._spec.d_latent},) and {self._spec.latent_dtype}"
            )
        feedback: list[GoalFeedback] = []
        winner: GoalPacket | None = None
        winner_d_stale: float | None = None
        want_fresh = want_blocked = False
        seen = 0
        for _ in range(self._config.pending_capacity):
            packet = self._pending.try_pop()
            if packet is None:
                break
            seen += 1
            verdict = self._validate(packet, ctx)
            if verdict.reason is not None:
                fresh = verdict.reason in _FRESH_INTERRUPT_REASONS
                blocked = verdict.reason in _REPLAN_BLOCKED_REASONS
                want_fresh = want_fresh or fresh
                want_blocked = want_blocked or blocked
                feedback.append(
                    self._nack(
                        packet,
                        ctx,
                        reason=verdict.reason,
                        detail=verdict.detail,
                        d_stale=verdict.d_stale,
                        fresh=fresh or blocked,
                    )
                )
                continue
            if winner is not None:
                feedback.append(
                    self._nack(
                        winner,
                        ctx,
                        reason=NackReason.SUPERSEDED_BY_NEWER,
                        detail=f"superseded by k={packet.k} at the same chunk boundary",
                        d_stale=winner_d_stale,
                        fresh=False,
                    )
                )
            winner, winner_d_stale = packet, verdict.d_stale
        if seen == 0:
            return SwapResult(SwapOutcome.NO_PENDING)
        if winner is None:
            return SwapResult(
                SwapOutcome.REJECTED, tuple(feedback), None, want_fresh, replan_blocked=want_blocked
            )
        self._active.publish(winner)
        self._installed += 1
        self._milestones_installed += int(winner.z_goals.shape[0])
        ack = GoalFeedback(
            kind=FeedbackKind.ACK,
            k=winner.k,
            ack=winner.ack,
            epoch=ctx.epoch,
            t_us=ctx.now_us,
            d_stale=winner_d_stale,
        )
        self._feedback.try_push(ack)
        feedback.append(ack)
        return SwapResult(SwapOutcome.INSTALLED, tuple(feedback), winner, False)

    def stats(self) -> DBusStats:
        return DBusStats(
            self._installed,
            dict(self._refused),
            self._feedback.rejected,
            self._pending.rejected,
            self._hand_offs,
            self._stale_hand_offs,
            self._milestones_installed,
        )

    # -- validation pipeline (order is part of the contract) ---------------
    def _validate(self, packet: GoalPacket, ctx: SwapContext) -> _Verdict:
        verdict = self._check_spec(packet, ctx)
        if verdict.reason is not None:
            return verdict
        verdict = self._check_monotone_k(packet, ctx)
        if verdict.reason is not None:
            return verdict
        verdict = self._check_epoch(packet, ctx)
        if verdict.reason is not None:
            return verdict
        verdict = self._check_ttl(packet, ctx)
        if verdict.reason is not None:
            return verdict
        stale = self._check_staleness(packet, ctx)
        if stale.reason is not None:
            return stale
        for check in (
            self._check_admissible,
            self._check_shield_params,
            self._check_shield_feasible,
            self._check_metric_bounds,
            self._check_milestone_budget,
        ):
            verdict = check(packet, ctx)
            if verdict.reason is not None:
                return _Verdict(verdict.reason, verdict.detail, stale.d_stale)
        return stale

    def _check_spec(self, packet: GoalPacket, ctx: SwapContext) -> _Verdict:
        violation = packet.spec_violation(self._spec)
        if violation is not None:
            return _Verdict(NackReason.SPEC_MISMATCH, violation)
        return _ACCEPT

    def _check_monotone_k(self, packet: GoalPacket, ctx: SwapContext) -> _Verdict:
        highest = self._highest_k
        if packet.k <= highest:
            return _Verdict(
                NackReason.NON_MONOTONE_K, f"k={packet.k} is not above the highest seen k={highest}"
            )
        self._highest_k = packet.k
        return _ACCEPT

    def _check_epoch(self, packet: GoalPacket, ctx: SwapContext) -> _Verdict:
        if packet.ack != ctx.epoch:
            return _Verdict(
                NackReason.EPOCH_MISMATCH,
                f"ack={packet.ack} but the current epoch is j={ctx.epoch}",
            )
        return _ACCEPT

    def _check_ttl(self, packet: GoalPacket, ctx: SwapContext) -> _Verdict:
        age = ctx.now_us - packet.t_snap_us
        if age < 0:
            return _Verdict(
                NackReason.CLOCK_SKEW,
                f"t_snap={packet.t_snap_us} us is later than now={ctx.now_us} us",
            )
        if age > packet.ttl_us:
            return _Verdict(NackReason.TTL_EXPIRED, f"age {age} us exceeds TTL {packet.ttl_us} us")
        return _ACCEPT

    def _check_staleness(self, packet: GoalPacket, ctx: SwapContext) -> _Verdict:
        z_now = ctx.z_now
        d_stale = latent_staleness(z_now, packet.z_snap, ctx.latent_scale)
        if not within_latent_staleness(
            z_now, packet.z_snap, ctx.latent_scale, self._config.kappa_stale
        ):
            return _Verdict(
                NackReason.LATENT_STALE,
                f"D_stale={d_stale:.6g} exceeds kappa_stale={self._config.kappa_stale:.6g}",
                d_stale,
            )
        return _Verdict(None, "", d_stale)

    def _check_admissible(self, packet: GoalPacket, ctx: SwapContext) -> _Verdict:
        try:
            admissible = bool(self._admissibility(packet))
        except Exception as exc:
            return _Verdict(
                NackReason.VALIDATOR_FAULT,
                f"admissibility check raised {type(exc).__name__}: {exc}",
            )
        if not admissible:
            return _Verdict(NackReason.INADMISSIBLE, "a milestone lies outside the latent support")
        return _ACCEPT

    def _check_shield_params(self, packet: GoalPacket, ctx: SwapContext) -> _Verdict:
        if packet.shield_param_index >= self._spec.n_shield_param_sets:
            return _Verdict(
                NackReason.SHIELD_PARAMS_NOT_VERIFIED,
                f"xi_Pi={packet.shield_param_index} is outside the pre-verified set"
                f" of size {self._spec.n_shield_param_sets}",
            )
        return _ACCEPT

    def _check_metric_bounds(self, packet: GoalPacket, ctx: SwapContext) -> _Verdict:
        fence, band = self._config.fence_radius_m, self._config.altitude_band_m
        points = packet.goal_features
        if points is None or (fence is None and band is None):
            return _ACCEPT
        for i, row in enumerate(points.astype(np.float64)):
            x, y, z = (float(v) for v in row[:3])
            radius = math.hypot(x, y)
            if fence is not None and radius > fence + METRIC_TOLERANCE_M:
                return _Verdict(
                    NackReason.OUTSIDE_FENCE,
                    f"milestone {i + 1} lies {radius:.3f} m from the origin, outside the fence"
                    f" of {fence:.3f} m",
                )
            if band is not None and not (
                band[0] - METRIC_TOLERANCE_M <= z <= band[1] + METRIC_TOLERANCE_M
            ):
                return _Verdict(
                    NackReason.OUTSIDE_ALTITUDE,
                    f"milestone {i + 1} at {z:.3f} m is outside {band[0]:.3f}-{band[1]:.3f} m",
                )
        return _ACCEPT

    def _check_milestone_budget(self, packet: GoalPacket, ctx: SwapContext) -> _Verdict:
        budget = self._config.max_milestones
        count = int(packet.z_goals.shape[0])
        if budget is not None and self._milestones_installed + count > budget:
            return _Verdict(
                NackReason.MILESTONE_BUDGET,
                f"{count} more milestones after {self._milestones_installed} installed exceed"
                f" M_max={budget}",
            )
        return _ACCEPT

    def _check_shield_feasible(self, packet: GoalPacket, ctx: SwapContext) -> _Verdict:
        summary = ctx.shield_summary
        if summary is None or summary.n_sectors == 0:
            return _ACCEPT
        try:
            bearing = self._bearing(packet)
            sector = None if bearing is None else summary.sector_of(bearing)
        except Exception as exc:
            return _Verdict(
                NackReason.VALIDATOR_FAULT, f"bearing resolver raised {type(exc).__name__}: {exc}"
            )
        if bearing is None:
            return _ACCEPT
        if sector is None:
            if self._config.refuse_unobserved_sector:
                return _Verdict(
                    NackReason.SHIELD_INFEASIBLE,
                    f"first milestone at azimuth {bearing:.3f} rad is outside the observed sectors",
                )
            return _ACCEPT
        free = float(summary.free_range_m[sector])
        if free < self._config.min_free_range_m:
            return _Verdict(
                NackReason.SHIELD_INFEASIBLE,
                f"first milestone lies in sector {sector} with free range {free:.3f} m,"
                f" below the minimum {self._config.min_free_range_m:.3f} m",
            )
        return _ACCEPT

    def _nack(
        self,
        packet: GoalPacket,
        ctx: SwapContext,
        *,
        reason: NackReason,
        detail: str,
        d_stale: float | None,
        fresh: bool,
    ) -> GoalFeedback:
        self._refused[reason] += 1
        record = GoalFeedback(
            kind=FeedbackKind.NACK,
            k=packet.k,
            ack=packet.ack,
            epoch=ctx.epoch,
            t_us=ctx.now_us,
            reason=reason,
            detail=detail,
            d_stale=d_stale,
            fresh_interrupt=fresh,
        )
        self._feedback.try_push(record)
        return record


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class BusSet:
    """The three buses of one subcortical process."""

    d: DBus
    x: XBus
    i: IBus

    def try_swap(
        self,
        *,
        tick: int,
        now_us: int,
        z_now: FloatArray,
        latent_scale: float,
        shield_summary: ShieldConstraintSummary | None = None,
    ) -> SwapResult:
        """Offer the D-bus a chunk boundary, with the epoch taken from its one authority.

        The fencing token is read from the I-bus here, so the fast loop never passes an
        epoch by hand. When a packet is installed, the interrupt it answers is marked
        resolved (Table 4: "a goal packet with ack = j"). Fast-loop thread only.
        """
        result = self.d.try_swap(
            SwapContext(
                tick=tick,
                now_us=now_us,
                epoch=self.i.epoch,
                z_now=z_now,
                latent_scale=latent_scale,
                shield_summary=shield_summary,
            )
        )
        if result.installed is not None:
            self.i.resolve(result.installed.ack, Resolution.GOAL_ACCEPTED)
        return result


def make_buses(
    spec: InterfaceSpec,
    schedule: TierSchedule,
    timing: ChunkTiming,
    dbus_config: DBusConfig,
    *,
    refractory_us: int,
    admissibility: AdmissibilityCheck,
    milestone_bearing: MilestoneBearing,
    t0_us: int,
    n_miss_required: int = 0,
    x_history_depth: int = 4,
    enforce_ownership: bool = True,
) -> BusSet:
    """Build the three buses after checking Eq. (36) for the configured schedule.

    Raises :class:`~brain_vpa.contracts.clock.ScheduleError` if the chunk horizon does not
    tolerate ``n_miss_required`` consecutive missed decisions at ``T_d``.
    """
    timing.require_tolerance(schedule.t_d_us, n_miss_required)
    return BusSet(
        d=DBus(
            spec,
            schedule,
            dbus_config,
            admissibility=admissibility,
            milestone_bearing=milestone_bearing,
            t0_us=t0_us,
            enforce_ownership=enforce_ownership,
        ),
        x=XBus(spec, timing, history_depth=x_history_depth, enforce_ownership=enforce_ownership),
        i=IBus(spec, refractory_us=refractory_us, enforce_ownership=enforce_ownership),
    )
