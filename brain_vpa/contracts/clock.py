# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Integer-microsecond time base and nested multi-rate clocks (Brain-VPA contracts, M1).

Paper anchors
-------------
* Section 2.4: the brainstem tick ``delta_b`` is the base clock, ``T_d = n_d * delta_b`` and
  ``T_g = n_g * T_d``, so fast cycles nest inside slow ones. All messages carry capture
  timestamps from ONE monotonic clock.
* Section 3.4.1 (J3): nested clocks remove beat frequencies between loops.
* Proposition 8(ii), Eq. (36): ``H * Delta >= (n_miss + 1) * T_d + ell_max + w``.
* Appendix A.3, row P8-h: evaluating Eq. (36) in binary floating point loses one tolerated
  miss when the condition holds with equality (``0.3 - 0.1 - 0.1 < 0.1`` in IEEE-754
  doubles). Every scheduling quantity in this module is therefore an exact integer.

Conventions
-----------
* A timestamp, period, horizon or timeout is a Python ``int`` holding microseconds. Values
  are range-checked to the signed 64-bit interval so that they cross unchanged into the
  C++20 reflex tier (``std::int64_t``) in Stage S1.
* Floats are rejected at this boundary, including integer-valued floats such as
  ``20000.0``. Human units are converted once, at configuration time, by the exact helpers
  below. :func:`us_to_seconds` exists for physics and logging and must never feed back
  into a scheduling decision.
* Nothing here sleeps, takes a lock or waits. Pacing a real-time loop is the job of the
  runtime layer (M2); this module only does the arithmetic.

Symbols: ``delta_b`` -> ``delta_b_us``; ``T_d`` -> ``t_d_us``; ``T_g`` -> ``t_g_us``;
``H * Delta`` -> ``horizon_us``; ``ell_max`` -> ``ell_max_us``; ``w`` -> ``fade_us``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Final, Protocol, SupportsIndex, runtime_checkable

__all__ = [
    "INT64_MAX",
    "INT64_MIN",
    "NOT_SCHEDULABLE",
    "US_PER_MS",
    "US_PER_S",
    "ChunkTiming",
    "ManualClock",
    "MonotonicClock",
    "MultiRateTicker",
    "ScheduleError",
    "SystemMonotonicClock",
    "TickEvent",
    "TierSchedule",
    "as_count",
    "as_duration_us",
    "as_int64",
    "as_timestamp_us",
    "chunk_validity_holds",
    "missed_decision_tolerance",
    "period_us_from_hz",
    "tail_start_knot",
    "us_from_ms",
    "us_to_seconds",
]

US_PER_MS: Final[int] = 1_000
US_PER_S: Final[int] = 1_000_000
INT64_MIN: Final[int] = -(2**63)
INT64_MAX: Final[int] = 2**63 - 1

#: Returned by :func:`missed_decision_tolerance` when Eq. (36) fails even for ``n_miss = 0``.
NOT_SCHEDULABLE: Final[int] = -1

# Table 2 operating ranges, expressed as periods so the check stays in integers.
_DELTA_B_RANGE_US: Final[tuple[int, int]] = (1_000, 10_000)  # f_b = 100 .. 1,000 Hz
_T_D_RANGE_US: Final[tuple[int, int]] = (10_000, 50_000)  # f_d = 20 .. 100 Hz
_T_G_RANGE_US: Final[tuple[int, int]] = (100_000, 1_000_000)  # f_g = 1 .. 10 Hz


class ScheduleError(ValueError):
    """A clock or chunk-timing configuration violates the multi-rate contract."""


# ---------------------------------------------------------------------------
# Strict integer coercion
# ---------------------------------------------------------------------------
def as_int64(value: object, name: str) -> int:
    """Return ``value`` as a Python ``int`` after checking that it is an int64 integer.

    Accepts ``int`` and integer scalars that implement ``__index__`` (``numpy.int64``).
    Rejects ``bool`` and every non-integer type. A float is rejected even when it is
    integer-valued: a float on a timing path is the bug this module exists to prevent.
    """
    if isinstance(value, bool) or not isinstance(value, SupportsIndex):
        raise TypeError(f"{name} must be an integer (int64), got {type(value).__name__}: {value!r}")
    try:
        result = value.__index__()
    except TypeError:
        raise TypeError(
            f"{name} must be an integer (int64), got {type(value).__name__}: {value!r}"
        ) from None
    if not INT64_MIN <= result <= INT64_MAX:
        raise OverflowError(f"{name}={result} does not fit in a signed 64-bit integer")
    return result


def as_timestamp_us(value: object, name: str) -> int:
    """A point on the monotonic clock: integer microseconds, ``>= 0``."""
    result = as_int64(value, name)
    if result < 0:
        raise ValueError(f"{name} must be a non-negative timestamp in microseconds, got {result}")
    return result


def as_duration_us(value: object, name: str, *, allow_zero: bool = False) -> int:
    """A span of time: integer microseconds, ``> 0`` (or ``>= 0`` with ``allow_zero``)."""
    result = as_int64(value, name)
    if result < 0 or (result == 0 and not allow_zero):
        bound = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{name} must be a duration in microseconds {bound}, got {result}")
    return result


def as_count(value: object, name: str, *, minimum: int = 0) -> int:
    """An integer count or index, ``>= minimum``."""
    result = as_int64(value, name)
    if result < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {result}")
    return result


# ---------------------------------------------------------------------------
# Exact unit conversion (configuration boundary only)
# ---------------------------------------------------------------------------
def us_from_ms(milliseconds: int) -> int:
    """Whole milliseconds to microseconds."""
    return as_int64(as_int64(milliseconds, "milliseconds") * US_PER_MS, "milliseconds")


def period_us_from_hz(rate_hz: int | Fraction, name: str = "rate_hz") -> int:
    """Exact period in microseconds of an integer or rational rate.

    Raises :class:`ScheduleError` when the period is not a whole number of microseconds
    (30 Hz has none: build that schedule from integer periods instead). Float rates are
    rejected; pass ``Fraction(100, 3)`` if a rational rate is intended.
    """
    if isinstance(rate_hz, bool) or not isinstance(rate_hz, (int, Fraction)):
        raise TypeError(
            f"{name} must be an int or fractions.Fraction, got {type(rate_hz).__name__}"
        )
    rate = Fraction(rate_hz)
    if rate <= 0:
        raise ScheduleError(f"{name} must be positive, got {rate_hz}")
    period = Fraction(US_PER_S) / rate
    if period.denominator != 1:
        raise ScheduleError(
            f"{name}={rate_hz} Hz has no exact integer-microsecond period ({float(period):.6f} us)"
        )
    return as_duration_us(period.numerator, name)


def us_to_seconds(t_us: int) -> float:
    """Microseconds to float seconds, for physics and logging only (never for scheduling)."""
    return as_int64(t_us, "t_us") / US_PER_S


# ---------------------------------------------------------------------------
# The one monotonic clock
# ---------------------------------------------------------------------------
@runtime_checkable
class MonotonicClock(Protocol):
    """Source of capture timestamps. One instance is shared by every module of a process."""

    def now_us(self) -> int:
        """Current time in integer microseconds; never decreases."""
        ...


class SystemMonotonicClock:
    """``CLOCK_MONOTONIC`` in integer microseconds, measured from a shared origin.

    On Linux ``time.monotonic_ns`` is system-wide, so a second process (the cortex
    process) reads the same time line when it is constructed with this clock's
    ``origin_ns``.
    """

    __slots__ = ("_origin_ns",)

    def __init__(self, origin_ns: int | None = None) -> None:
        self._origin_ns: int = (
            time.monotonic_ns() if origin_ns is None else as_int64(origin_ns, "origin_ns")
        )

    @property
    def origin_ns(self) -> int:
        """Raw ``time.monotonic_ns`` value that maps to ``now_us() == 0``."""
        return self._origin_ns

    def now_us(self) -> int:
        return (time.monotonic_ns() - self._origin_ns) // 1_000


class ManualClock:
    """Deterministic clock for lockstep simulation (Stage S0) and tests.

    Time moves only through :meth:`advance` and :meth:`set`, and never backwards.
    """

    __slots__ = ("_now_us",)

    def __init__(self, start_us: int = 0) -> None:
        self._now_us: int = as_timestamp_us(start_us, "start_us")

    def now_us(self) -> int:
        return self._now_us

    def advance(self, dt_us: int) -> int:
        """Move forward by ``dt_us >= 0`` and return the new time."""
        step = as_duration_us(dt_us, "dt_us", allow_zero=True)
        self._now_us = as_timestamp_us(self._now_us + step, "now_us")
        return self._now_us

    def set(self, t_us: int) -> int:
        """Jump to ``t_us``, which must not lie in the past."""
        target = as_timestamp_us(t_us, "t_us")
        if target < self._now_us:
            raise ValueError(
                f"monotonic clock cannot move backwards: now={self._now_us} us, target={target} us"
            )
        self._now_us = target
        return target


# ---------------------------------------------------------------------------
# Nested tiers: delta_b, T_d = n_d * delta_b, T_g = n_g * T_d
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class TierSchedule:
    """The three nested periods of Section 2.4.

    Attributes:
        delta_b_us: brainstem tick ``delta_b`` [us].
        n_d: decision divider, ``T_d = n_d * delta_b`` [ticks].
        n_g: governor divider, ``T_g = n_g * T_d`` [decisions].
        enforce_table2_ranges: reject periods outside the operating ranges of Table 2
            (``f_b`` 100-1,000 Hz, ``f_d`` 20-100 Hz, ``f_g`` 1-10 Hz).
    """

    delta_b_us: int
    n_d: int
    n_g: int
    enforce_table2_ranges: bool = field(default=True, kw_only=True)

    def __post_init__(self) -> None:
        object.__setattr__(self, "delta_b_us", as_duration_us(self.delta_b_us, "delta_b_us"))
        object.__setattr__(self, "n_d", as_count(self.n_d, "n_d", minimum=1))
        object.__setattr__(self, "n_g", as_count(self.n_g, "n_g", minimum=1))
        as_int64(self.delta_b_us * self.n_d * self.n_g, "T_g")
        if self.enforce_table2_ranges:
            for label, value, (low, high) in (
                ("delta_b", self.delta_b_us, _DELTA_B_RANGE_US),
                ("T_d", self.t_d_us, _T_D_RANGE_US),
                ("T_g", self.t_g_us, _T_G_RANGE_US),
            ):
                if not low <= value <= high:
                    raise ScheduleError(
                        f"{label}={value} us is outside the Table 2 range [{low}, {high}] us"
                    )

    # -- construction -----------------------------------------------------
    @classmethod
    def from_periods_us(
        cls, *, delta_b_us: int, t_d_us: int, t_g_us: int, enforce_table2_ranges: bool = True
    ) -> TierSchedule:
        """Build from three periods, which must nest exactly."""
        delta_b = as_duration_us(delta_b_us, "delta_b_us")
        t_d = as_duration_us(t_d_us, "t_d_us")
        t_g = as_duration_us(t_g_us, "t_g_us")
        if t_d % delta_b != 0:
            raise ScheduleError(
                f"T_d={t_d} us is not an integer multiple of delta_b={delta_b} us (Section 2.4)"
            )
        if t_g % t_d != 0:
            raise ScheduleError(
                f"T_g={t_g} us is not an integer multiple of T_d={t_d} us (Section 2.4)"
            )
        return cls(delta_b, t_d // delta_b, t_g // t_d, enforce_table2_ranges=enforce_table2_ranges)

    @classmethod
    def from_rates_hz(
        cls,
        *,
        f_b_hz: int | Fraction,
        f_d_hz: int | Fraction,
        f_g_hz: int | Fraction,
        enforce_table2_ranges: bool = True,
    ) -> TierSchedule:
        """Build from three rates whose periods are whole microseconds and nest exactly."""
        return cls.from_periods_us(
            delta_b_us=period_us_from_hz(f_b_hz, "f_b_hz"),
            t_d_us=period_us_from_hz(f_d_hz, "f_d_hz"),
            t_g_us=period_us_from_hz(f_g_hz, "f_g_hz"),
            enforce_table2_ranges=enforce_table2_ranges,
        )

    # -- periods ----------------------------------------------------------
    @property
    def t_d_us(self) -> int:
        """Decision period ``T_d = n_d * delta_b`` [us]."""
        return self.delta_b_us * self.n_d

    @property
    def t_g_us(self) -> int:
        """Governor period ``T_g = n_g * T_d`` [us]."""
        return self.delta_b_us * self.n_d * self.n_g

    @property
    def ticks_per_governor(self) -> int:
        """Brainstem ticks per governor period, ``n_d * n_g``."""
        return self.n_d * self.n_g

    # -- tick arithmetic --------------------------------------------------
    def is_decision_tick(self, n: int) -> bool:
        """Algorithm 1, line 6: ``n mod n_d == 0``."""
        return as_count(n, "n") % self.n_d == 0

    def is_governor_tick(self, n: int) -> bool:
        """Algorithm 1, line 20: ``n mod (n_d * n_g) == 0``."""
        return as_count(n, "n") % (self.n_d * self.n_g) == 0

    def decision_index(self, n: int) -> int:
        """Index of the decision period that contains tick ``n``."""
        return as_count(n, "n") // self.n_d

    def governor_index(self, n: int) -> int:
        """Index of the governor period that contains tick ``n``."""
        return as_count(n, "n") // (self.n_d * self.n_g)

    def tick_time_us(self, n: int, *, t0_us: int = 0) -> int:
        """Nominal time of tick ``n`` for a loop started at ``t0_us``."""
        return as_timestamp_us(
            as_timestamp_us(t0_us, "t0_us") + as_count(n, "n") * self.delta_b_us, "tick time"
        )

    def tick_index_at(self, t_us: int, *, t0_us: int = 0) -> int:
        """Index of the latest tick whose nominal time is ``<= t_us`` (exact floor)."""
        now = as_timestamp_us(t_us, "t_us")
        start = as_timestamp_us(t0_us, "t0_us")
        if now < start:
            raise ValueError(f"t_us={now} lies before the loop start t0_us={start}")
        return (now - start) // self.delta_b_us


@dataclass(frozen=True, slots=True)
class TickEvent:
    """One brainstem tick and the slower boundaries it reaches.

    Attributes:
        n: brainstem tick index.
        t_nominal_us: nominal time of tick ``n`` [us].
        is_decision: a decision boundary lies in ``(previous n, n]``.
        is_governor: a governor boundary lies in ``(previous n, n]``.
        decision_index: ``n // n_d``.
        governor_index: ``n // (n_d * n_g)``.
        skipped: ticks that elapsed unserved since the previous event (0 in lockstep).
    """

    n: int
    t_nominal_us: int
    is_decision: bool
    is_governor: bool
    decision_index: int
    governor_index: int
    skipped: int


class MultiRateTicker:
    """Nested tick counters for the three tiers, derived from one integer ``n``.

    :meth:`step` is the lockstep mode of Algorithm 1: one tick per call. :meth:`advance_to`
    is the real-time mode: it jumps to the tick that the clock has reached and reports how
    many ticks were skipped. A decision or governor boundary that falls inside a skipped
    span is still reported, so an overrun delays the slow tiers but never drops them or
    shifts their phase.

    Owned by exactly one thread (the loop it paces). It never sleeps.
    """

    __slots__ = ("_n", "_schedule", "_t0_us")

    def __init__(self, schedule: TierSchedule, *, t0_us: int = 0) -> None:
        self._schedule = schedule
        self._t0_us = as_timestamp_us(t0_us, "t0_us")
        self._n = -1

    @property
    def schedule(self) -> TierSchedule:
        return self._schedule

    @property
    def t0_us(self) -> int:
        return self._t0_us

    @property
    def n(self) -> int:
        """Index of the last emitted tick, or ``-1`` before the first."""
        return self._n

    def step(self) -> TickEvent:
        """Emit the next tick (lockstep)."""
        return self._emit(self._n + 1)

    def advance_to(self, now_us: int) -> TickEvent | None:
        """Emit the tick the clock has reached, or ``None`` if no new tick is due."""
        now = as_timestamp_us(now_us, "now_us")
        if now < self._t0_us:
            return None
        target = (now - self._t0_us) // self._schedule.delta_b_us
        if target <= self._n:
            return None
        return self._emit(target)

    def next_deadline_us(self) -> int:
        """Nominal time of the tick after the last emitted one."""
        return self._t0_us + (self._n + 1) * self._schedule.delta_b_us

    def lateness_us(self, now_us: int) -> int:
        """``now`` minus the nominal time of the last emitted tick (negative if early)."""
        if self._n < 0:
            raise RuntimeError("no tick has been emitted yet")
        return as_timestamp_us(now_us, "now_us") - (
            self._t0_us + self._n * self._schedule.delta_b_us
        )

    def _emit(self, n: int) -> TickEvent:
        schedule = self._schedule
        previous = self._n
        per_governor = schedule.n_d * schedule.n_g
        if previous < 0:
            # Tick 0 lies on every boundary, also when the first served tick is later.
            is_decision = True
            is_governor = True
        else:
            is_decision = n // schedule.n_d != previous // schedule.n_d
            is_governor = n // per_governor != previous // per_governor
        self._n = n
        return TickEvent(
            n=n,
            t_nominal_us=self._t0_us + n * schedule.delta_b_us,
            is_decision=is_decision,
            is_governor=is_governor,
            decision_index=n // schedule.n_d,
            governor_index=n // per_governor,
            skipped=n - previous - 1,
        )


# ---------------------------------------------------------------------------
# Proposition 8(ii): missed-decision tolerance of time-indexed chunks
# ---------------------------------------------------------------------------
def chunk_validity_holds(
    *, horizon_us: int, period_us: int, ell_max_us: int, fade_us: int, n_miss: int
) -> bool:
    """Eq. (36), exactly: ``H * Delta >= (n_miss + 1) * T_d + ell_max + w``.

    Args:
        horizon_us: chunk horizon ``H * Delta`` [us].
        period_us: decision period ``T_d`` [us].
        ell_max_us: largest chunk age ``ell_max`` [us].
        fade_us: cross-fade window ``w`` [us]; 0 means a hard switch.
        n_miss: consecutive missed decisions to tolerate.
    """
    horizon = as_duration_us(horizon_us, "horizon_us")
    period = as_duration_us(period_us, "period_us")
    ell_max = as_duration_us(ell_max_us, "ell_max_us", allow_zero=True)
    fade = as_duration_us(fade_us, "fade_us", allow_zero=True)
    misses = as_count(n_miss, "n_miss")
    return horizon >= (misses + 1) * period + ell_max + fade


def missed_decision_tolerance(
    *, horizon_us: int, period_us: int, ell_max_us: int, fade_us: int
) -> int:
    """Largest ``n_miss`` that satisfies Eq. (36), or :data:`NOT_SCHEDULABLE`.

    Closed form ``(H * Delta - ell_max - w) // T_d - 1`` in integer arithmetic, as in
    ``verify_brain_vpa.py`` (rows P8-f and P8-h). The negative case is decided before the
    division so that a C++ port, where ``/`` truncates toward zero, returns the same value.
    """
    horizon = as_duration_us(horizon_us, "horizon_us")
    period = as_duration_us(period_us, "period_us")
    ell_max = as_duration_us(ell_max_us, "ell_max_us", allow_zero=True)
    fade = as_duration_us(fade_us, "fade_us", allow_zero=True)
    slack = horizon - ell_max - fade
    if slack < period:
        return NOT_SCHEDULABLE
    return slack // period - 1


def tail_start_knot(*, ell_max_us: int, fade_us: int, knot_spacing_us: int) -> int:
    """First knot of ``T_tail``, the part of a chunk beyond the cross-fade window for every age
    up to ``ell_max`` (``L_swap``, Eq. 33, remedy K3, penalises the tail only).

    Knot ``j`` lies ``(j + 1) Delta`` after capture and the fade of a chunk of age ``ell`` ends
    ``ell + w`` after capture, so the tail starts at knot ``floor((ell_max + w) / Delta)``, in
    integer microseconds.
    """
    ell_max = as_duration_us(ell_max_us, "ell_max_us", allow_zero=True)
    fade = as_duration_us(fade_us, "fade_us", allow_zero=True)
    spacing = as_duration_us(knot_spacing_us, "knot_spacing_us")
    return (ell_max + fade) // spacing


@dataclass(frozen=True, slots=True)
class ChunkTiming:
    """Timing of time-indexed action chunks on the X-bus (Section 3.4.1).

    Attributes:
        horizon_knots: chunk length ``H`` [knots].
        knot_spacing_us: knot spacing ``Delta`` [us].
        fade_us: cross-fade window ``w`` of Eq. (35) [us]; 0 means a hard switch.
        ell_max_us: largest chunk age ``ell_max`` the sender commits to [us].
        capture_time_indexing: knot 0 of a chunk sits at its capture time (Section 3.4.1).
            ``False`` indexes from the arrival time instead, which ignores the chunk's age;
            it exists for ablation A9 only.
    """

    horizon_knots: int
    knot_spacing_us: int
    fade_us: int
    ell_max_us: int
    capture_time_indexing: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "horizon_knots", as_count(self.horizon_knots, "horizon_knots", minimum=1)
        )
        object.__setattr__(
            self, "knot_spacing_us", as_duration_us(self.knot_spacing_us, "knot_spacing_us")
        )
        object.__setattr__(
            self, "fade_us", as_duration_us(self.fade_us, "fade_us", allow_zero=True)
        )
        object.__setattr__(
            self, "ell_max_us", as_duration_us(self.ell_max_us, "ell_max_us", allow_zero=True)
        )
        as_int64(self.horizon_knots * self.knot_spacing_us, "horizon_us")

    @property
    def horizon_us(self) -> int:
        """Chunk horizon ``H * Delta`` [us]: a chunk captured at ``t`` is defined on
        ``[t, t + H * Delta]``."""
        return self.horizon_knots * self.knot_spacing_us

    @property
    def tail_start_knot(self) -> int:
        """First knot of ``T_tail`` for this timing (:func:`tail_start_knot`): every knot from
        it on lies beyond the cross-fade window for every chunk age up to ``ell_max``."""
        return tail_start_knot(
            ell_max_us=self.ell_max_us, fade_us=self.fade_us, knot_spacing_us=self.knot_spacing_us
        )

    def tolerates(self, period_us: int, n_miss: int) -> bool:
        """Eq. (36) for this chunk timing at decision period ``period_us``."""
        return chunk_validity_holds(
            horizon_us=self.horizon_us,
            period_us=period_us,
            ell_max_us=self.ell_max_us,
            fade_us=self.fade_us,
            n_miss=n_miss,
        )

    def missed_decision_tolerance(self, period_us: int) -> int:
        """Largest tolerated ``n_miss`` at decision period ``period_us``."""
        return missed_decision_tolerance(
            horizon_us=self.horizon_us,
            period_us=period_us,
            ell_max_us=self.ell_max_us,
            fade_us=self.fade_us,
        )

    def require_tolerance(self, period_us: int, n_miss: int) -> None:
        """Raise :class:`ScheduleError` unless ``n_miss`` missed decisions are tolerated."""
        if not self.tolerates(period_us, n_miss):
            raise ScheduleError(
                f"Eq. (36) fails: H*Delta={self.horizon_us} us < ({n_miss}+1)*{period_us} us"
                f" + ell_max={self.ell_max_us} us + w={self.fade_us} us"
                f" (tolerance is {self.missed_decision_tolerance(period_us)})"
            )

    def max_nonoverlapping_fade_us(self, period_us: int, ell_min_us: int) -> int:
        """Largest ``w`` for which successive fades never overlap:
        ``w <= T_d - (ell_max - ell_min)`` (end of Section 3.4.1). May be ``<= 0``."""
        period = as_duration_us(period_us, "period_us")
        ell_min = as_duration_us(ell_min_us, "ell_min_us", allow_zero=True)
        if ell_min > self.ell_max_us:
            raise ScheduleError(f"ell_min={ell_min} us exceeds ell_max={self.ell_max_us} us")
        return period - (self.ell_max_us - ell_min)

    def fades_can_overlap(self, period_us: int, ell_min_us: int) -> bool:
        """True when a new chunk can arrive while the previous fade is still running, in
        which case the single-fade Lipschitz constant ``L_a + eps_c / w`` of
        Proposition 8(i) does not apply."""
        return self.fade_us > self.max_nonoverlapping_fade_us(period_us, ell_min_us)
