# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""PX4's clock on ours: a clock map from timestamped telemetry, and TIMESYNC round trips.

PX4 stamps each ``ODOMETRY`` with its own time (``time_usec``, PX4's boot clock; in lockstep
SITL it follows the simulator, which may run slower or faster than the wall clock). The link
receives the sample a little later on its own monotonic clock. Every received pair satisfies::

    rx_us = alpha + beta * px4_us + d,    d >= 0,

where ``rate = 1 / beta`` is PX4's clock rate against ours (the real-time factor) and ``d`` is
the delay above the smallest one (transport, scheduling, a busy I/O thread). A delayed packet
lies above the line and nowhere else. :class:`ClockMap` fits the line below every pair that
minimises the pairs' mean distance to it (Moon, Skelly and Towsley, IEEE INFOCOM 1999): the
supporting line of the pairs' lower convex hull at their mean PX4 time. Delayed packets never
touch that hull, so they cannot move the estimate; a least-squares fit would follow them.

The line maps a PX4 timestamp to the earliest moment its sample could reach us: it folds
PX4's smallest latency from a sample's timestamp to its arrival here into the offset. PX4
stamps ``ODOMETRY`` with the estimator's sample time, and in SITL its clock advances in
simulator steps (4 ms under SIH and under Gazebo's default 250 Hz physics), so stamps lie on
that grid. :class:`TimesyncTracker` checks the map independently: it sends requests stamped
with our time, and PX4 answers with its time when it handled them, which, with symmetric paths,
belongs to the middle of the round trip. The map's arrival time of that PX4 time minus the
middle of the round trip (the *map check*) lies between minus one simulator step (PX4 answered
late in its step) and PX4's smallest sample-to-arrival latency; a value outside that band means
the map is wrong (a clock rate that drifted, a restart). Only replies inside the map's window
are compared, since the rate of a lockstep simulation follows the host's load.

Everything is in integer microseconds on the stack's clock (``now_us``), except the rate (a
ratio) and TIMESYNC's fields (nanoseconds, as MAVLink defines them). One writer: the link's
I/O thread. Per sample the map does amortised constant work; an estimate costs the size of
two hulls (tens of points).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from ...contracts.timing import DurationHistogram

__all__ = ["RESTART_US", "ClockEstimate", "ClockMap", "TimesyncEstimate", "TimesyncTracker"]

Point = tuple[int, int]  #: (px4_us, rx_us)

#: A PX4 timestamp this far behind the last one means PX4 restarted: the map starts over.
RESTART_US = 1_000_000


def _cross(o: Point, a: Point, b: Point) -> int:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _lower_hull(points: list[Point]) -> list[Point]:
    """Lower convex hull of points sorted by strictly increasing ``px4_us``."""
    hull: list[Point] = []
    for p in points:
        while len(hull) >= 2 and _cross(hull[-2], hull[-1], p) <= 0:
            hull.pop()
        hull.append(p)
    return hull


@dataclass(frozen=True, slots=True)
class ClockEstimate:
    """PX4's clock against the stack's, from the pairs of one window.

    Attributes:
        pairs: pairs in the window.
        span_us: PX4-time span of the window [us].
        rate: PX4 microseconds per stack microsecond (the real-time factor of PX4's clock).
        ref_px4_us, ref_local_us: a point of the line: a sample stamped ``ref_px4_us`` by
            PX4 reaches the stack at ``ref_local_us`` at the earliest [us].
        first_px4_us, last_px4_us: PX4-time range of the window's pairs [us].
    """

    pairs: int
    span_us: int
    rate: float
    ref_px4_us: int
    ref_local_us: int
    first_px4_us: int
    last_px4_us: int

    def to_local_us(self, px4_us: int) -> int:
        """Earliest arrival, on the stack's clock, of a sample PX4 stamped ``px4_us``."""
        return self.ref_local_us + round((px4_us - self.ref_px4_us) / self.rate)

    def to_px4_us(self, local_us: int) -> int:
        """PX4's time whose samples arrive at the earliest at ``local_us``."""
        return self.ref_px4_us + round((local_us - self.ref_local_us) * self.rate)

    def summary(self) -> dict[str, float | int]:
        return {
            "pairs": self.pairs,
            "span_s": round(self.span_us / 1e6, 3),
            "rate": round(self.rate, 6),
            "ref_px4_us": self.ref_px4_us,
            "ref_local_us": self.ref_local_us,
        }


class _Segment:
    __slots__ = ("first_px4", "hull", "n", "sum_px4")

    def __init__(self) -> None:
        self.hull: list[Point] = []
        self.n = 0
        self.sum_px4 = 0
        self.first_px4: int | None = None

    def add(self, p: Point) -> None:
        hull = self.hull
        while len(hull) >= 2 and _cross(hull[-2], hull[-1], p) <= 0:
            hull.pop()
        hull.append(p)
        self.n += 1
        self.sum_px4 += p[0]
        if self.first_px4 is None:
            self.first_px4 = p[0]


class ClockMap:
    """Minimum-delay line under ``(px4_us, rx_us)`` pairs (see the module docstring).

    Args:
        window_us: length of one segment in PX4 time; an estimate uses the last one or two
            segments, so between one and two windows of pairs.
        min_span_us: no estimate from pairs spanning less than this PX4 time.
        excess_name: name of the histogram of each pair's delay above the line.
    """

    def __init__(
        self,
        *,
        window_us: int = 10_000_000,
        min_span_us: int = 1_000_000,
        excess_name: str = "odometry.excess_delay_us",
    ) -> None:
        if window_us <= 0 or min_span_us <= 0:
            raise ValueError("window_us and min_span_us must be positive")
        self._window = window_us
        self._min_span = min_span_us
        self._previous = _Segment()
        self._current = _Segment()
        self._last_px4: int | None = None
        self._estimate: ClockEstimate | None = None
        self.excess = DurationHistogram(excess_name)
        self.out_of_order = 0
        self.restarts = 0

    @property
    def last(self) -> ClockEstimate | None:
        """The estimate of the last :meth:`estimate` call."""
        return self._estimate

    def add(self, px4_us: int, rx_us: int) -> None:
        """One pair: PX4's timestamp of a sample and its arrival on the stack's clock [us]."""
        last = self._last_px4
        if last is not None and px4_us <= last:
            if px4_us < last - RESTART_US:
                self.restarts += 1
                self._previous, self._current = _Segment(), _Segment()
                self._estimate = None
            else:
                self.out_of_order += 1
                return
        self._last_px4 = px4_us
        if self._estimate is not None:
            self.excess.record(rx_us - self._estimate.to_local_us(px4_us))
        current = self._current
        current.add((px4_us, rx_us))
        if current.first_px4 is not None and px4_us - current.first_px4 >= self._window:
            self._previous, self._current = current, _Segment()

    def estimate(self) -> ClockEstimate | None:
        """The line from the last one or two segments; None with too short a span."""
        points = self._previous.hull + self._current.hull
        n = self._previous.n + self._current.n
        if n < 2 or len(points) < 2 or points[-1][0] - points[0][0] < self._min_span:
            return self._estimate
        hull = _lower_hull(points)
        total = self._previous.sum_px4 + self._current.sum_px4
        # The edge of the hull above the mean PX4 time (exact integer comparison: n * x).
        edge = len(hull) - 2
        for i in range(len(hull) - 1):
            if hull[i + 1][0] * n >= total:
                edge = i
                break
        (x1, y1), (x2, y2) = hull[edge], hull[edge + 1]
        if x2 <= x1 or y2 <= y1:
            return self._estimate
        beta = (y2 - y1) / (x2 - x1)
        ref_px4 = total // n
        self._estimate = ClockEstimate(
            pairs=n,
            span_us=points[-1][0] - points[0][0],
            rate=1.0 / beta,
            ref_px4_us=ref_px4,
            ref_local_us=y1 + round((ref_px4 - x1) * beta),
            first_px4_us=points[0][0],
            last_px4_us=points[-1][0],
        )
        return self._estimate


@dataclass(frozen=True, slots=True)
class TimesyncEstimate:
    """TIMESYNC round trips and the check of the clock map (module docstring).

    Attributes:
        replies: answered requests.
        rtt_p50_us, rtt_p99_us, rtt_max_us: round trips [us].
        map_check_n: recent replies inside the map's window, which the check uses.
        map_check_min_us, map_check_p50_us, map_check_max_us: the map's earliest arrival of
            PX4's reply time minus the middle of the round trip, over those replies (None
            without any) [us].
    """

    replies: int
    rtt_p50_us: int | None
    rtt_p99_us: int | None
    rtt_max_us: int | None
    map_check_n: int = 0
    map_check_min_us: int | None = None
    map_check_p50_us: int | None = None
    map_check_max_us: int | None = None

    def summary(self) -> dict[str, int | None]:
        return {
            "replies": self.replies,
            "rtt_p50_us": self.rtt_p50_us,
            "rtt_p99_us": self.rtt_p99_us,
            "rtt_max_us": self.rtt_max_us,
            "map_check_n": self.map_check_n,
            "map_check_min_us": self.map_check_min_us,
            "map_check_p50_us": self.map_check_p50_us,
            "map_check_max_us": self.map_check_max_us,
        }


class TimesyncTracker:
    """Our TIMESYNC requests and PX4's replies (see the module docstring).

    Args:
        max_pending: requests remembered while unanswered (the oldest is dropped).
        recent: replies kept for the one-way check.
    """

    def __init__(self, *, max_pending: int = 16, recent: int = 32) -> None:
        if max_pending <= 0 or recent <= 0:
            raise ValueError("max_pending and recent must be positive")
        self._pending: dict[int, int] = {}
        self._max_pending = max_pending
        self._recent: deque[tuple[int, int]] = deque(maxlen=recent)  # (mid_local_us, px4_us)
        self.rtt = DurationHistogram("timesync.rtt_us")
        self.requests = 0
        self.unmatched = 0

    def request(self, now_us: int) -> int:
        """Register a request sent at ``now_us``; returns its ``ts1`` [ns]."""
        ts1_ns = now_us * 1000
        if len(self._pending) >= self._max_pending:
            del self._pending[next(iter(self._pending))]
        self._pending[ts1_ns] = now_us
        self.requests += 1
        return ts1_ns

    def reply(self, tc1_ns: int, ts1_ns: int, now_us: int) -> bool:
        """PX4's reply (its time ``tc1``, our ``ts1``) received at ``now_us``; False if it
        answers no request of ours."""
        sent = self._pending.pop(ts1_ns, None)
        if sent is None or now_us < sent:
            self.unmatched += 1
            return False
        rtt = now_us - sent
        self.rtt.record(rtt)
        self._recent.append((sent + rtt // 2, tc1_ns // 1000))
        return True

    def estimate(self, clock: ClockEstimate | None) -> TimesyncEstimate:
        """Round trips, and the map check over the recent replies whose PX4 time lies in the
        map's window (or at most ``RESTART_US`` after its newest pair)."""
        snap = self.rtt.snapshot()
        checks: list[int] = []
        if clock is not None:
            low, high = clock.first_px4_us, clock.last_px4_us + RESTART_US
            checks = sorted(
                clock.to_local_us(px4) - mid for mid, px4 in self._recent if low <= px4 <= high
            )
        return TimesyncEstimate(
            replies=snap.count,
            rtt_p50_us=snap.percentile_us(0.5),
            rtt_p99_us=snap.percentile_us(0.99),
            rtt_max_us=snap.max_us,
            map_check_n=len(checks),
            map_check_min_us=checks[0] if checks else None,
            map_check_p50_us=checks[len(checks) // 2] if checks else None,
            map_check_max_us=checks[-1] if checks else None,
        )
