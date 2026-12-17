# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Thalamic out-of-distribution score ``o_t`` and the salience routing gate.

``o_t`` is the k-nearest-neighbour distance of the pre-projection class token to a bank of
training features, normalised by a calibrated quantile (Section 3.4.3, G2). It enters the
LC-NE surprise score (Eq. 27), and a sustained ``o_t > 1`` raises ``NOVEL``.

The routing gate marks a step as salient (interrupts, shield activity, milestone transitions)
and otherwise admits one step in every ``reservoir_every`` to the episodic store (Section 2.3).
"""

from __future__ import annotations

from typing import Any

import numpy.typing as npt

from ...contracts.world import SALIENT_FLAGS, StepFlags
from ...numerics import KnnScore

__all__ = ["NOVEL_SUSTAIN", "OodMonitor", "RoutingGate"]

#: Decisions ``o_t`` must stay above 1 before ``NOVEL`` is raised; ``brain-vpa-calibrate``
#: calibrates the scale for this trigger and stores the value with the bank.
NOVEL_SUSTAIN = 5


class OodMonitor:
    """Tracks ``o_t`` and whether it has stayed above 1 for ``sustain`` decisions.

    With ``knn = None`` (no feature bank yet, before Stage 1 has run) the score is 0.
    """

    def __init__(self, knn: KnnScore | None, *, sustain: int = NOVEL_SUSTAIN) -> None:
        if sustain < 1:
            raise ValueError("sustain must be >= 1")
        self._knn = knn
        self._sustain = sustain
        self._run = 0
        self.score = 0.0

    def update(self, cls_token: npt.NDArray[Any]) -> float:
        self.score = 0.0 if self._knn is None else self._knn.score(cls_token)
        self._run = self._run + 1 if self.score > 1.0 else 0
        return self.score

    @property
    def sustain(self) -> int:
        """Decisions ``o_t`` must stay above 1 before :attr:`novel` holds."""
        return self._sustain

    @property
    def novel(self) -> bool:
        return self._run >= self._sustain

    @property
    def elevated(self) -> bool:
        """The last score was above 1 (a novel run is in progress, sustained or not)."""
        return self._run > 0


class RoutingGate:
    """Decides which decisions are written to the episodic store.

    Salient steps are always stored. Other steps are stored at the mean rate
    ``1 / reservoir_every``, in bursts of ``burst`` consecutive decisions so that routine data
    contains windows long enough to rebuild an action chunk (rehearsal needs them).
    """

    def __init__(self, reservoir_every: int = 25, burst: int = 1) -> None:
        if reservoir_every < 1 or burst < 1:
            raise ValueError("reservoir_every and burst must be >= 1")
        self._burst = burst
        self._period = reservoir_every * burst
        self._count = 0

    def admit(self, flags: StepFlags) -> tuple[bool, StepFlags]:
        """Return whether to store the step, and its flags (with ``RESERVOIR`` if sampled)."""
        self._count += 1
        sampled = (self._count - 1) % self._period >= self._period - self._burst
        if flags & SALIENT_FLAGS:
            return True, (flags | StepFlags.RESERVOIR if sampled else flags)
        if sampled:
            return True, flags | StepFlags.RESERVOIR
        return False, flags
