# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Reflex tier: one brainstem tick (Algorithm 1, lines 1-5).

Reads the X-bus and four mailboxes, runs the executor (time index, attenuation, speed cap,
stop line, shield) and writes the actuators. It never touches the D-bus or the I-bus and
contains no lock, wait or sleep; in Stage S1 this is the tier that moves to a C++20 real-time
thread behind the same interface.
"""

from __future__ import annotations

from collections.abc import Callable

from ..basal_ganglia.escalation import StopLine
from ..brainstem.executor import Executor, ExecutorOutput
from ..contracts.buses import LatestValue
from ..contracts.world import GovernorSettings, ShieldObservation

__all__ = ["ReflexLoop"]


class ReflexLoop:
    """Owned by the reflex thread.

    Args:
        executor: the sole actuator writer.
        sense: returns the shield state ``x`` (odometry and sensed obstacle points).
        settings: governor mailbox (speed cap ``v_bar``).
        stop_line: hyperdirect stop line (reduce-only).
        recover: fast-loop request for shield-local back-off (ladder level L1).
        shield_index: ``xi_Pi`` of the active plan.
        shield_active: published here; whether the shield altered the last command.
    """

    def __init__(
        self,
        executor: Executor,
        sense: Callable[[], ShieldObservation],
        *,
        settings: LatestValue[GovernorSettings],
        stop_line: StopLine,
        recover: LatestValue[bool],
        shield_index: LatestValue[int],
        shield_active: LatestValue[bool],
    ) -> None:
        self._executor = executor
        self._sense = sense
        self._settings = settings
        self._stop_line = stop_line
        self._recover = recover
        self._shield_index = shield_index
        self._shield_active = shield_active
        self.ticks = 0
        self.interventions = 0
        self.holds = 0

    def tick(self, now_us: int) -> ExecutorOutput:
        out = self._executor.tick(
            now_us,
            self._sense(),
            shield_index=self._shield_index.read(),
            speed_cap_mps=self._settings.read().speed_cap_mps,
            stop_scale=self._stop_line.scale(now_us),
            recover=self._recover.read(),
        )
        self._shield_active.publish(out.intervened)
        self.ticks += 1
        self.interventions += int(out.intervened)
        self.holds += int(out.hold)
        return out
