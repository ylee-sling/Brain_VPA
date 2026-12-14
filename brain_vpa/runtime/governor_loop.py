# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Governor tier: one hypothalamic step every ``T_g`` (Algorithm 1, lines 20-22).

Gathers measurements from mailboxes, runs the governor and publishes its settings. It is the
only writer of the settings and energy mailboxes and of the governor's source on the stop
line. Nothing waits for it: the tiers above read the last published value.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from ..basal_ganglia.escalation import StopLine
from ..contracts.buses import BusSet, LatestValue
from ..contracts.packets import ShieldConstraintSummary
from ..contracts.world import F64, GovernorSettings
from ..diencephalon.hypothalamus.governor import Governor, GovernorInputs, GovernorStep
from ..platform.resources import PowerThermalSensor, SimulatedPowerThermal
from .fast_loop import FastLoopPorts

__all__ = ["GovernorLoop", "free_range_along"]


def free_range_along(
    summary: ShieldConstraintSummary | None, velocity_body: F64, *, min_speed_mps: float = 0.05
) -> float:
    """Free range in the direction of travel [m].

    Uses the sector that contains the commanded velocity and its two neighbours. When the
    vehicle is not moving the direction is unknown and the minimum over all sectors is used.
    Returns ``inf`` when there is no summary yet (the governor clips it to the sensing range).
    """
    if summary is None or summary.free_range_m.size == 0:
        return math.inf
    free = summary.free_range_m.astype(np.float64)
    speed = float(np.hypot(velocity_body[0], velocity_body[1])) if velocity_body.size >= 2 else 0.0
    if speed < min_speed_mps:
        return float(free.min())
    n = free.shape[0]
    span = summary.azimuth_max_rad - summary.azimuth_min_rad
    azimuth = math.atan2(float(velocity_body[1]), float(velocity_body[0]))
    index = int((azimuth - summary.azimuth_min_rad) / span * n) % n
    return float(min(free[(index - 1) % n], free[index], free[(index + 1) % n]))


class GovernorLoop:
    """Owned by the governor thread (or called on governor ticks by the lockstep runner).

    Args:
        governor: the hypothalamic governor.
        sensor: source of ``(E_t, Theta_t)``.
        ports: mailboxes shared with the fast loop; this loop writes ``settings`` and ``energy``.
        buses: read-only use (active plan and interrupt state).
        stop_line: the governor's source is asserted while no configuration is admissible.
        e_reserve_j: ``E_res(x_t)`` [J]; a number or a callable.
        e_need_j: forecast ``E_need`` [J] (hippocampal statistics); default: no forecast.
        sleep_pressure: accumulated salience (written by the hippocampus).
        idle: whether the platform is docked, charging or idle.
        speed_channels: action channels that carry the translational velocity.
    """

    def __init__(
        self,
        governor: Governor,
        sensor: PowerThermalSensor,
        *,
        ports: FastLoopPorts,
        buses: BusSet,
        stop_line: StopLine,
        speed_channels: tuple[int, ...],
        e_reserve_j: float | Callable[[], float] = 0.0,
        e_need_j: Callable[[], float] | None = None,
        sleep_pressure: LatestValue[float] | None = None,
        idle: Callable[[], bool] | None = None,
    ) -> None:
        self._governor = governor
        self._sensor = sensor
        self._ports = ports
        self._buses = buses
        self._stop_line = stop_line
        self._channels = list(speed_channels)
        self._reserve = e_reserve_j
        self._need = e_need_j
        self._pressure = sleep_pressure
        self._idle = idle
        self._plan_k: int | None = None
        self._plan_floor_j = 0.0
        self._last_t_us: int | None = None
        self.last: GovernorStep | None = None
        self.steps = 0

    def _reserve_j(self, energy_j: float) -> float:
        base = self._reserve() if callable(self._reserve) else self._reserve
        plan = self._buses.d.active()
        if plan is None:
            self._plan_k = None
            return float(base)
        if plan.k != self._plan_k:  # a new plan: its envelope bounds what the plan may spend
            self._plan_k = plan.k
            self._plan_floor_j = energy_j - plan.envelope.energy_budget_j
        return float(max(base, self._plan_floor_j))

    def step(self, tick: int, now_us: int) -> GovernorSettings:
        """Run one governor step and publish the settings."""
        ports = self._ports
        velocity = ports.efference.read()[self._channels]
        previous = ports.settings.read()
        if isinstance(self._sensor, SimulatedPowerThermal) and self._last_t_us is not None:
            heat = 0.0 if self.last is None else self.last.heat_w
            self._sensor.advance(
                (now_us - self._last_t_us) / 1e6,
                speed_mps=min(float(np.linalg.norm(velocity)), previous.speed_cap_mps),
                heat_w=heat,
            )
        self._last_t_us = now_us
        state = self._sensor.read()
        ports.energy.publish(state)
        plan = self._buses.d.active()
        inputs = GovernorInputs(
            t_us=now_us,
            energy_j=state.energy_j,
            theta_c=state.theta_c,
            free_range_m=free_range_along(ports.shield_summary.read(), velocity),
            cortex_awake=self._buses.i.outstanding_epoch is not None,
            e_reserve_j=self._reserve_j(state.energy_j),
            e_need_j=0.0 if self._need is None else float(self._need()),
            v_ref_mps=2.0 if plan is None else plan.envelope.v_ref_mps,
            theta_max_c=None if plan is None else plan.envelope.theta_max_c,
            sleep_pressure=0.0 if self._pressure is None else self._pressure.read(),
            idle=False if self._idle is None else bool(self._idle()),
        )
        result = self._governor.step(inputs)
        if result.settings.budget_infeasible:
            self._stop_line.request("governor", 0.0, now_us=now_us, hold_us=2_000_000)
        else:
            self._stop_line.release("governor")
        ports.settings.publish(result.settings)
        self.last = result
        self.steps += 1
        return result.settings
