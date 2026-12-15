# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Plant supervisor: turns a terminal stack into a landing.

The runtime's answer to an exhausted escalation ladder or to a lost cortex (G4: finish the
milestones already held, then L4) is the terminal hold: zero-velocity chunks, cross-faded by
the brainstem. A multicopter cannot hold forever, so the supervisor asks the PX4 link to land
once the stack has been terminal for ``terminal_hover_us``. It runs as a background party
(the slow thread, or every lockstep tick) and only publishes ``supervisor_fallback``; it never
writes the actuators and never waits.
"""

from __future__ import annotations

from collections.abc import Callable

from ...contracts.buses import LatestValue
from .ports import Fallback

__all__ = ["PlantSupervisor"]


class PlantSupervisor:
    """Requests LAND after the stack has been terminal for ``terminal_hover_us``.

    Args:
        fallback: the link's ``supervisor_fallback`` mailbox (this supervisor is its writer).
        terminal: whether the stack is in its terminal safe behaviour (ladder level L4).
        terminal_hover_us: how long the terminal hold is flown before landing [us].
    """

    def __init__(
        self,
        fallback: LatestValue[Fallback],
        *,
        terminal: Callable[[], bool],
        terminal_hover_us: int,
    ) -> None:
        if terminal_hover_us < 0:
            raise ValueError("terminal_hover_us must be non-negative")
        self._fallback = fallback
        self._terminal = terminal
        self._hover_us = terminal_hover_us
        self._since: int | None = None
        self.terminal_since_us: int | None = None
        self.land_requested_us: int | None = None

    def __call__(self, now_us: int) -> None:
        if self.land_requested_us is not None:
            return
        if not self._terminal():
            self._since = None
            return
        if self._since is None:
            self._since = self.terminal_since_us = now_us
        if now_us - self._since >= self._hover_us:
            self._fallback.publish(Fallback.LAND)
            self.land_requested_us = now_us
