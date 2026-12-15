# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Brainstem: capture-time indexing and cross-fade of action chunks (Section 3.4.1, J1).

A chunk computed from an image captured at ``t_k`` defines a reference ``a_k(tau)`` on
``[t_k, t_k + H Delta]`` by linear interpolation of its knots at ``(tau - t_k) / Delta``. Latency
shifts the read index and does not delay the action. When a newer chunk becomes available at
``tau_s`` the reference blends over a window ``w`` (Eq. 35):

    r(tau) = (1 - lambda) a_k(tau) + lambda a_{k+1}(tau),   lambda = clip((tau - tau_s) / w, 0, 1).

If a chunk arrives while the previous fade is still running, Eq. (35) is applied to the running
reference, ``r <- (1 - lambda) r + lambda a_{k+2}``, which :func:`fade_weights` evaluates in
closed form for any number of overlapping fades.

Knot placement. ``A_t`` has ``H`` rows and the reference spans ``H`` intervals, so it needs
``H + 1`` knots. Row ``i`` of ``A_t`` is the knot at ``t_cap + (i + 1) Delta``; the knot at
``t_cap`` is the command that was being executed at capture time (the efference copy), which
the brainstem takes from its own record. This is a project decision (see DECISIONS.md).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..contracts.buses import ChunkWindow, StampedChunk
from ..contracts.clock import ChunkTiming
from ..contracts.packets import InterfaceSpec
from ..contracts.world import F64

__all__ = ["ChunkReference", "TimeIndexer", "blend", "fade_weights"]


@dataclass(frozen=True, slots=True, eq=False)
class ChunkReference:
    """A chunk as a function of time.

    Attributes:
        seq: X-bus sequence number.
        t_cap_us: capture time [us]; knot ``i`` sits at ``t_cap_us + i * knot_spacing_us``.
        t_arrival_us: time the chunk became available, ``tau_s`` [us].
        knot_spacing_us: ``Delta`` [us].
        knots: knot values, shape ``(H + 1, d_a)``, float64, action units.
    """

    seq: int
    t_cap_us: int
    t_arrival_us: int
    knot_spacing_us: int
    knots: F64

    @property
    def t_end_us(self) -> int:
        """Last instant at which the reference is defined, ``t_cap + H Delta`` [us]."""
        return self.t_cap_us + (int(self.knots.shape[0]) - 1) * self.knot_spacing_us

    def defined_at(self, t_us: int) -> bool:
        return self.t_cap_us <= t_us <= self.t_end_us

    def value(self, t_us: int) -> F64:
        """``a_k(t)`` by linear interpolation; ``t`` must satisfy :meth:`defined_at`."""
        index, remainder = divmod(t_us - self.t_cap_us, self.knot_spacing_us)
        if remainder == 0:
            return np.array(self.knots[index], dtype=np.float64)
        fraction = remainder / self.knot_spacing_us
        return np.asarray(
            (1.0 - fraction) * self.knots[index] + fraction * self.knots[index + 1],
            dtype=np.float64,
        )

    @classmethod
    def from_chunk(
        cls,
        entry: StampedChunk,
        boundary: F64,
        knot_spacing_us: int,
        *,
        t0_us: int | None = None,
    ) -> ChunkReference:
        """Build the reference of an X-bus entry; ``boundary`` is the knot at knot 0.

        Knot 0 sits at the capture time unless ``t0_us`` moves it (ablation A9 indexes from
        the arrival time); the field ``t_cap_us`` then holds that time.
        """
        knots = np.vstack([boundary[None, :], entry.chunk.actions.astype(np.float64)])
        start = entry.chunk.t_cap_us if t0_us is None else int(t0_us)
        return cls(entry.seq, start, entry.t_arrival_us, knot_spacing_us, knots)


def fade_weights(arrivals_us: Sequence[int], now_us: int, fade_us: int) -> list[float]:
    """Weight of each chunk in the running reference at ``now_us``.

    ``arrivals_us`` are in order of arrival. With ``lambda_i = clip((now - arrival_i) / w, 0, 1)``
    (and ``lambda = 1`` for the oldest chunk, which has nothing to fade from) the weights are
    ``w_i = lambda_i * prod_{l > i} (1 - lambda_l)``; they sum to one once a chunk has arrived.
    """
    lam: list[float] = []
    for index, arrival in enumerate(arrivals_us):
        if now_us < arrival:
            lam.append(0.0)
        elif index == 0 or fade_us == 0:
            lam.append(1.0)
        else:
            lam.append(min(1.0, (now_us - arrival) / fade_us))
    weights = [0.0] * len(lam)
    keep = 1.0
    for index in range(len(lam) - 1, -1, -1):
        weights[index] = lam[index] * keep
        keep *= 1.0 - lam[index]
    return weights


def blend(
    refs: Sequence[ChunkReference], now_us: int, fade_us: int, d_action: int
) -> tuple[F64, bool]:
    """Blended reference ``r(now)`` and the hold flag.

    Chunks that have not arrived yet are ignored. A chunk past its horizon contributes nothing;
    if no chunk with positive weight is defined, the result is the zero command and
    ``hold = True`` (Algorithm 1, lines 2-4).
    """
    arrived = [ref for ref in refs if ref.t_arrival_us <= now_us]
    total = 0.0
    out = np.zeros(d_action, dtype=np.float64)
    if arrived:
        weights = fade_weights([ref.t_arrival_us for ref in arrived], now_us, fade_us)
        for ref, weight in zip(arrived, weights, strict=True):
            if weight > 0.0 and ref.defined_at(now_us):
                out += weight * ref.value(now_us)
                total += weight
    if total <= 0.0:
        return np.zeros(d_action, dtype=np.float64), True
    return out / total, False


class TimeIndexer:
    """Turns the X-bus window into the reference ``r(tau)``. Owned by the brainstem thread."""

    def __init__(
        self, spec: InterfaceSpec, timing: ChunkTiming, *, history_ticks: int = 128
    ) -> None:
        self._d_action = spec.d_action
        self._spacing = timing.knot_spacing_us
        self._fade_us = timing.fade_us
        self._capture = timing.capture_time_indexing
        self._refs: dict[int, ChunkReference] = {}
        self._executed: deque[tuple[int, F64]] = deque(maxlen=history_ticks)

    def record_executed(self, t_us: int, command: F64) -> None:
        """Remember the command executed at ``t_us``; it becomes the boundary knot of chunks
        captured around that time."""
        self._executed.append((t_us, np.array(command, dtype=np.float64)))

    def _boundary(self, t_cap_us: int) -> F64:
        for t_us, command in reversed(self._executed):
            if t_us <= t_cap_us:
                return command
        return np.zeros(self._d_action, dtype=np.float64)

    def reference(self, window: ChunkWindow, now_us: int) -> tuple[F64, bool]:
        """Reference ``r(now)`` and the hold flag for one brainstem tick."""
        live = {entry.seq for entry in window.entries}
        for seq in [seq for seq in self._refs if seq not in live]:
            del self._refs[seq]
        for entry in window.entries:
            if entry.seq not in self._refs:
                t0 = entry.chunk.t_cap_us if self._capture else entry.t_arrival_us
                self._refs[entry.seq] = ChunkReference.from_chunk(
                    entry, self._boundary(t0), self._spacing, t0_us=t0
                )
        ordered = [self._refs[entry.seq] for entry in window.entries]
        return blend(ordered, now_us, self._fade_us, self._d_action)
