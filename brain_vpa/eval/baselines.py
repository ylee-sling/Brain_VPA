# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Baseline governors for ablation A4 (Table 6): fixed power mode and reactive throttling.

Both run in the governor tier through the same :class:`~brain_vpa.runtime.governor_loop.
GovernorLoop` as the allostatic governor, and publish the same settings. Only the policy
differs. They keep the coupling of Proposition 4 between decision age and safe speed: that
coupling is a safety bound, not allostasis, and it is not what A4 ablates.

* :class:`FixedModeGovernor` keeps one configuration (the one with the least quality loss;
  among equals, the most power) and always allows the cortex. It has no thermal barrier,
  no energy price and no budget stop.
* :class:`ReactiveGovernor` behaves the same until the junction temperature crosses
  ``theta_max - high_margin_c``. Then it drops to the lowest-power configuration and denies
  cortical compute, until the temperature falls below ``theta_max - low_margin_c``. It
  requests a stop only once the energy has reached the reserve, which is after the fact. It
  reacts to a crossing; it does not forecast one.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from ..contracts.world import GovernorSettings
from ..diencephalon.hypothalamus.barriers import ThermalBarrier
from ..diencephalon.hypothalamus.governor import (
    ConfigProfile,
    Governor,
    GovernorConfig,
    GovernorInputs,
    GovernorStep,
)
from ..platform.resources import ActuationPower
from ..platform.traffic import cortical_pass_budget

__all__ = ["FixedModeGovernor", "ReactiveGovernor"]


class FixedModeGovernor(Governor):
    """Ablation A4, "fixed power mode"."""

    def __init__(
        self,
        profiles: Sequence[ConfigProfile],
        barrier: ThermalBarrier,
        actuation: ActuationPower,
        cfg: GovernorConfig,
        *,
        decision_period_us: int,
        wake_threshold: Callable[[float], float],
    ) -> None:
        super().__init__(
            profiles,
            barrier,
            actuation,
            cfg,
            decision_period_us=decision_period_us,
            wake_threshold=wake_threshold,
            check_assumptions=False,
        )
        self.fixed_index = min(
            range(len(self.profiles)),
            key=lambda i: (self.profiles[i].quality_loss, -self.profiles[i].power_w),
        )

    def _settings(
        self, inputs: GovernorInputs, index: int, cortex_allowed: bool, *, stop: bool = False
    ) -> GovernorStep:
        cfg = self._cfg
        profile = self.profiles[index]
        v_bar = 0.0 if stop else self.speed_bound(profile, inputs.free_range_m)
        passes = 0.0
        if cortex_allowed:
            passes = cortical_pass_budget(
                bandwidth_bytes_per_s=profile.bandwidth_bytes_per_s,
                other_load_bytes_per_s=self.fast_load(profile),
                cortex_params=cfg.cortex_params,
                cortex_bytes_per_param=cfg.cortex_bytes_per_param,
                eta=cfg.eta_bw,
            )
        awake = inputs.cortex_awake and cortex_allowed
        settings = GovernorSettings(
            t_us=inputs.t_us,
            chi=profile.chi,
            speed_cap_mps=v_bar,
            theta_w=self._wake_threshold(0.0),
            mu_e=0.0,
            cortical_passes_per_s=passes,
            budget_infeasible=stop,
            consolidation_due=False,
        )
        return GovernorStep(
            settings=settings,
            profile=profile,
            objective=math.nan,
            heat_w=profile.power_w + (cfg.p_ctx_w if awake else 0.0),
            thermal_cap_w=math.inf,
            cortex_allowed=cortex_allowed,
            feasible=(index,),
        )

    def step(self, inputs: GovernorInputs) -> GovernorStep:
        return self._settings(inputs, self.fixed_index, True)


class ReactiveGovernor(FixedModeGovernor):
    """Ablation A4, "reactive throttling".

    Args:
        high_margin_c: throttle once ``theta >= theta_max - high_margin_c`` [K].
        low_margin_c: release once ``theta <= theta_max - low_margin_c`` [K]; must exceed
            ``high_margin_c`` (hysteresis).
    """

    def __init__(
        self,
        profiles: Sequence[ConfigProfile],
        barrier: ThermalBarrier,
        actuation: ActuationPower,
        cfg: GovernorConfig,
        *,
        decision_period_us: int,
        wake_threshold: Callable[[float], float],
        high_margin_c: float = 2.0,
        low_margin_c: float = 5.0,
    ) -> None:
        if not 0.0 <= high_margin_c < low_margin_c:
            raise ValueError("need 0 <= high_margin_c < low_margin_c")
        super().__init__(
            profiles,
            barrier,
            actuation,
            cfg,
            decision_period_us=decision_period_us,
            wake_threshold=wake_threshold,
        )
        self._lowest_power = min(range(len(self.profiles)), key=lambda i: self.profiles[i].power_w)
        self._high, self._low = high_margin_c, low_margin_c
        self.throttled = False

    def step(self, inputs: GovernorInputs) -> GovernorStep:
        limit = self._barrier.params.theta_max_c
        if inputs.theta_max_c is not None:
            limit = min(limit, inputs.theta_max_c)
        if inputs.theta_c >= limit - self._high:
            self.throttled = True
        elif inputs.theta_c <= limit - self._low:
            self.throttled = False
        stop = inputs.energy_j <= inputs.e_reserve_j
        if self.throttled:
            return self._settings(inputs, self._lowest_power, False, stop=stop)
        return self._settings(inputs, self.fixed_index, True, stop=stop)
