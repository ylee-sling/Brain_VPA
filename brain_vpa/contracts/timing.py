# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Run-time timing statistics: fixed-bin histograms of integer-microsecond durations.

A :class:`DurationHistogram` belongs to the one thread that records into it (the reflex, fast,
slow or I/O thread), so recording takes no lock: one bit length, one index and one list
increment, with no allocation. Other threads read a :meth:`DurationHistogram.snapshot`, which
copies the counters; a snapshot taken while the writer records may miss the sample in flight,
which is the only inconsistency and is harmless for reports.

Bins follow HdrHistogram's layout: exact below 64 us, then 32 bins per octave, so a bin is at
most 1/32 (about 3 %) of its value wide, up to ``2**34`` us (about 4.8 h); larger values go
to an overflow count. A percentile is reported as the upper edge of its bin (never below the
true value, at most one bin above it) and never above the largest value recorded.

:class:`TimingRecorder` names the histograms of one run, keeps their owners apart, and turns
them into one report (Milestone 14, Phase A; the gates of Phase D read the same report).
"""

from __future__ import annotations

import math
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

__all__ = ["DurationHistogram", "HistogramSnapshot", "TimingRecorder"]

_SUB_BITS = 5  #: 32 bins per octave above the exact range
_EXACT = 1 << (_SUB_BITS + 1)  #: values below 64 us have a bin each
_MAX_SHIFT = 28  #: the largest bin starts at 63 * 2**28 us
_BINS = _EXACT + _MAX_SHIFT * (1 << _SUB_BITS)
_UNOWNED = -1


def _index(value_us: int) -> int:
    if value_us < _EXACT:
        return value_us
    shift = value_us.bit_length() - (_SUB_BITS + 1)
    if shift > _MAX_SHIFT:
        return _BINS
    return _EXACT + (shift - 1) * (1 << _SUB_BITS) + (value_us >> shift) - (1 << _SUB_BITS)


def _upper(index: int) -> int:
    """Largest value of bin ``index``."""
    if index < _EXACT:
        return index
    shift, sub = divmod(index - _EXACT, 1 << _SUB_BITS)
    shift += 1
    return ((sub + (1 << _SUB_BITS) + 1) << shift) - 1


def _lower(index: int) -> int:
    """Smallest value of bin ``index``."""
    return index if index < _EXACT else _upper(index - 1) + 1


@dataclass(frozen=True, slots=True)
class HistogramSnapshot:
    """Immutable copy of a histogram's counters.

    Attributes:
        name: what was measured (``"reflex.lateness_us"``).
        counts: one count per bin.
        count: samples recorded; ``negative`` of them were below zero and ``overflow`` above
            the bins (both are kept out of ``counts``).
        total_us, min_us, max_us: sum, smallest and largest value of the samples.
    """

    name: str
    counts: tuple[int, ...]
    count: int
    negative: int
    overflow: int
    total_us: int
    min_us: int | None
    max_us: int | None

    def percentile_us(self, q: float) -> int | None:
        """The upper edge of the bin that holds the ``q``-quantile (``0 <= q <= 1``), capped
        at the largest value; None without samples. Negative samples count as below every
        bin and overflowing ones above."""
        if not 0.0 <= q <= 1.0:
            raise ValueError("q must lie in [0, 1]")
        if self.count == 0 or self.max_us is None:
            return None
        rank = max(1, math.ceil(q * self.count - 1e-9))  # the sample at the q-quantile
        seen = self.negative
        if seen >= rank:
            return self.min_us
        for index, n in enumerate(self.counts):
            seen += n
            if seen >= rank:
                return min(_upper(index), self.max_us)
        return self.max_us

    def since(self, earlier: HistogramSnapshot) -> HistogramSnapshot:
        """The samples recorded after ``earlier``, an older snapshot of the same histogram (a
        window of a run, such as one mission of a session).

        Counts and sums are exact. The window's smallest and largest value are the edges of
        its lowest and highest occupied bins (within one bin of the true values, so its
        percentiles keep their bin's accuracy), capped by this snapshot's own extremes; with
        negative or overflowing samples in the window, the run's extremes are used.
        """
        if earlier.name != self.name or len(earlier.counts) != len(self.counts):
            raise ValueError("since() needs an earlier snapshot of the same histogram")
        counts = tuple(a - b for a, b in zip(self.counts, earlier.counts, strict=True))
        if self.count < earlier.count or min(counts, default=0) < 0:
            raise ValueError("since() needs a snapshot taken earlier")
        count = self.count - earlier.count
        negative = self.negative - earlier.negative
        overflow = self.overflow - earlier.overflow
        occupied = [i for i, n in enumerate(counts) if n]
        low: int | None = None
        high: int | None = None
        if count:
            if negative or not occupied:
                low = self.min_us
            else:
                low = _lower(occupied[0])
                if self.min_us is not None:
                    low = max(low, self.min_us)
            if overflow or not occupied:
                high = self.max_us
            else:
                high = _upper(occupied[-1])
                if self.max_us is not None:
                    high = min(high, self.max_us)
        return HistogramSnapshot(
            name=self.name,
            counts=counts,
            count=count,
            negative=negative,
            overflow=overflow,
            total_us=self.total_us - earlier.total_us,
            min_us=low,
            max_us=high,
        )

    @classmethod
    def empty(cls, name: str) -> HistogramSnapshot:
        """A snapshot of a histogram before its first sample."""
        return cls(name, (0,) * _BINS, 0, 0, 0, 0, None, None)

    def sparse(self) -> dict[str, Any]:
        """The counters with only the occupied bins, ``[[bin, count], ...]`` (JSON-ready): what
        a flight's record keeps so that several flights can be pooled (:meth:`pooled`)."""
        return {
            "bins": [[i, n] for i, n in enumerate(self.counts) if n],
            "count": self.count,
            "negative": self.negative,
            "overflow": self.overflow,
            "total_us": self.total_us,
            "min_us": self.min_us,
            "max_us": self.max_us,
        }

    @classmethod
    def from_sparse(cls, name: str, data: dict[str, Any]) -> HistogramSnapshot:
        """The snapshot that :meth:`sparse` wrote."""
        counts = [0] * _BINS
        for index, n in data["bins"]:
            if not 0 <= int(index) < _BINS or int(n) < 0:
                raise ValueError(f"{name}: bin {index} with count {n} is not a bin of this layout")
            counts[int(index)] = int(n)
        snapshot = cls(
            name=name,
            counts=tuple(counts),
            count=int(data["count"]),
            negative=int(data["negative"]),
            overflow=int(data["overflow"]),
            total_us=int(data["total_us"]),
            min_us=None if data["min_us"] is None else int(data["min_us"]),
            max_us=None if data["max_us"] is None else int(data["max_us"]),
        )
        if sum(counts) + snapshot.negative + snapshot.overflow != snapshot.count:
            raise ValueError(f"{name}: the bins do not add up to the count")
        return snapshot

    @classmethod
    def pooled(cls, name: str, snapshots: Iterable[HistogramSnapshot]) -> HistogramSnapshot:
        """One snapshot of the samples of several (flights of a sweep's cell): counts and sums
        add, the extremes are the extremes of the parts, so its percentiles keep their bin's
        accuracy over the pooled samples."""
        counts = [0] * _BINS
        count = negative = overflow = total = 0
        low: int | None = None
        high: int | None = None
        for snap in snapshots:
            if len(snap.counts) != _BINS:
                raise ValueError("pooled() needs snapshots of this bin layout")
            for i, n in enumerate(snap.counts):
                if n:
                    counts[i] += n
            count += snap.count
            negative += snap.negative
            overflow += snap.overflow
            total += snap.total_us
            if snap.min_us is not None:
                low = snap.min_us if low is None else min(low, snap.min_us)
            if snap.max_us is not None:
                high = snap.max_us if high is None else max(high, snap.max_us)
        return cls(name, tuple(counts), count, negative, overflow, total, low, high)

    def summary(self) -> dict[str, Any]:
        """Count, mean, median, 95th and 99th percentile and maximum [us]."""
        mean = None if self.count == 0 else self.total_us / self.count
        return {
            "n": self.count,
            "mean_us": None if mean is None else round(mean, 1),
            "p50_us": self.percentile_us(0.5),
            "p95_us": self.percentile_us(0.95),
            "p99_us": self.percentile_us(0.99),
            "max_us": self.max_us,
            "negative": self.negative,
            "overflow": self.overflow,
        }


class DurationHistogram:
    """Fixed-bin histogram of durations in integer microseconds, written by one thread.

    Args:
        name: what is measured; appears in reports.
    """

    __slots__ = ("_counts", "count", "max_us", "min_us", "name", "negative", "overflow", "total_us")

    def __init__(self, name: str) -> None:
        self.name = name
        self._counts = [0] * _BINS
        self.count = 0
        self.negative = 0
        self.overflow = 0
        self.total_us = 0
        self.min_us: int | None = None
        self.max_us: int | None = None

    def record(self, value_us: int) -> None:
        """Add one sample [us]. Integers only: a float duration would hide a unit error."""
        if not isinstance(value_us, int) or isinstance(value_us, bool):
            raise TypeError(f"{self.name}: durations are integer microseconds")
        self.count += 1
        self.total_us += value_us
        if self.min_us is None or value_us < self.min_us:
            self.min_us = value_us
        if self.max_us is None or value_us > self.max_us:
            self.max_us = value_us
        if value_us < 0:
            self.negative += 1
            return
        index = _index(value_us)
        if index >= _BINS:
            self.overflow += 1
            return
        self._counts[index] += 1

    def snapshot(self) -> HistogramSnapshot:
        """A copy for readers in any thread (see the module docstring). Its count is that of
        the counters it copied (bins, negative and overflowing samples), so a snapshot taken
        while the writer records is consistent in itself: the sample in flight is in all of
        them or in none (its sum and extremes may already hold it)."""
        negative, overflow = self.negative, self.overflow
        counts = tuple(self._counts)
        return HistogramSnapshot(
            name=self.name,
            counts=counts,
            count=sum(counts) + negative + overflow,
            negative=negative,
            overflow=overflow,
            total_us=self.total_us,
            min_us=self.min_us,
            max_us=self.max_us,
        )


class TimingRecorder:
    """The named histograms of one run.

    Each histogram is created by the thread that will write it (:meth:`histogram` records the
    creating thread as its owner); with ``enforce_ownership`` a second thread asking for the
    same name gets a :class:`RuntimeError` instead of a shared writer. Creating histograms is
    set-up work, done before the loops start; recording never touches the recorder.
    """

    def __init__(self, *, enforce_ownership: bool = True) -> None:
        self._histograms: dict[str, DurationHistogram] = {}
        self._owners: dict[str, int] = {}
        self._enforce = enforce_ownership

    def histogram(self, name: str) -> DurationHistogram:
        """The histogram ``name``, created on first use and owned by the calling thread."""
        caller = threading.get_ident()
        existing = self._histograms.get(name)
        if existing is not None:
            if self._enforce and self._owners[name] != caller:
                raise RuntimeError(f"timing histogram {name!r} belongs to another thread")
            return existing
        histogram = DurationHistogram(name)
        self._histograms[name] = histogram
        self._owners[name] = caller
        return histogram

    def release(self, name: str) -> None:
        """Hand ``name`` over: the next thread to :meth:`adopt` it becomes its writer (a loop
        that is built on one thread and run on another)."""
        if name in self._owners:
            self._owners[name] = _UNOWNED

    def adopt(self, name: str) -> DurationHistogram:
        """Take over ``name`` from the calling thread (created if it does not exist yet)."""
        if name not in self._histograms:
            return self.histogram(name)
        caller = threading.get_ident()
        if self._enforce and self._owners[name] not in (_UNOWNED, caller):
            raise RuntimeError(f"timing histogram {name!r} belongs to another thread")
        self._owners[name] = caller
        return self._histograms[name]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._histograms))

    def snapshots(self) -> dict[str, HistogramSnapshot]:
        return {name: self._histograms[name].snapshot() for name in self.names}

    def report(self) -> dict[str, dict[str, Any]]:
        """Summary per histogram, in name order (JSON-ready)."""
        return {name: snap.summary() for name, snap in self.snapshots().items()}
