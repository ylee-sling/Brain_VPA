# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Hypothalamic governor: the runtime objective of Eq. (25), solved by enumeration.

Every ``T_g`` the governor picks a compute configuration ``chi`` and a speed cap ``v_bar``
subject to the thermal barrier (Eq. 22), the energy reserve, the latency deadline, the safe
speed (Eq. 24) and bandwidth schedulability (Proposition 1). It reaches the rest of the system
only through :class:`GovernorSettings`: the configuration of the fast loop, the speed cap of
Eq. (8) and the wake threshold of the LC-NE gate. It is advisory to nobody and it blocks
nobody: the tiers above it read a mailbox.

For a fixed ``chi`` the objective is convex in ``v_bar`` because ``P_act`` is convex and
increasing, so the best speed is the unconstrained minimiser clipped by the three upper
bounds, and enumeration over ``X`` is exact.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ...contracts.world import ComputeConfig, GovernorSettings
from ...platform.resources import ActuationPower
from ...platform.traffic import cortical_pass_budget
from .barriers import ThermalBarrier, price_update
from .speed import reaction_time_s, safe_speed

__all__ = ["ConfigProfile", "Governor", "GovernorConfig", "GovernorInputs", "GovernorStep"]


@dataclass(frozen=True, slots=True, kw_only=True)
class ConfigProfile:
    """Profiled properties of one configuration ``chi`` in ``X``.

    Attributes:
        chi: the configuration ``(p, K, n_e, f_d)``.
        power_w: compute power ``P_cmp(chi)`` [W].
        quality_loss: profiled loss of task quality ``q(chi)``, dimensionless.
        t_age_us: profiled decision age ``T_age(chi)`` [us].
        l99_us: 99th-percentile decision latency ``l_99(chi)`` [us].
        bandwidth_bytes_per_s: ``BW(p)`` [bytes/s].
        traffic_bytes: weight bytes the fast loop streams per decision in this configuration.
    """

    chi: ComputeConfig
    power_w: float
    quality_loss: float
    t_age_us: int
    l99_us: int
    bandwidth_bytes_per_s: float
    traffic_bytes: float

    def __post_init__(self) -> None:
        if self.power_w < 0.0 or self.quality_loss < 0.0 or self.traffic_bytes < 0.0:
            raise ValueError("power, quality loss and traffic must be non-negative")
        if self.t_age_us < self.l99_us or self.l99_us <= 0 or self.bandwidth_bytes_per_s <= 0.0:
            raise ValueError("need T_age >= l_99 > 0 and a positive bandwidth")


@dataclass(frozen=True, slots=True, kw_only=True)
class GovernorConfig:
    """Constants of the governor. Defaults are planning values; identify them per platform.

    Attributes:
        lambda_q: weight of the quality loss in Eq. (25).
        eta_bw: utilisation margin ``eta < 1`` of the bandwidth constraint.
        eta_e: step of the energy price (Eq. 26) [1/J^2].
        p_ctx_w: heat of the awake cortex ``P_ctx`` [W].
        cortex_params, cortex_bytes_per_param: size of the co-located planner (Proposition 1).
        c_b, a_max_mps2: braking profile of Proposition 4.
        t_dead_us, t_lag_us: identified plant delays [us].
        sense_free_m: free distance assumed when nothing is in range, ``d_sense - d_m`` [m].
        v_limit_mps: platform speed limit [m/s].
        sleep_threshold: sleep pressure above which consolidation is due.
        consolidation_headroom_c: thermal headroom required to start consolidation [K].
    """

    lambda_q: float = 1.0
    eta_bw: float = 0.8
    eta_e: float = 1.0e-9
    p_ctx_w: float = 8.0
    cortex_params: float = 3.0e9
    cortex_bytes_per_param: float = 0.5
    c_b: float = 0.75
    a_max_mps2: float = 3.0
    t_dead_us: int = 240_000
    t_lag_us: int = 500_000
    sense_free_m: float = 7.45
    v_limit_mps: float = math.inf
    sleep_threshold: float = 50.0
    consolidation_headroom_c: float = 10.0

    def __post_init__(self) -> None:
        if not 0.0 < self.eta_bw <= 1.0:
            raise ValueError("eta_bw must lie in (0, 1]")
        if self.eta_e < 0.0 or self.p_ctx_w < 0.0 or self.lambda_q < 0.0:
            raise ValueError("eta_e, p_ctx_w and lambda_q must be non-negative")


@dataclass(frozen=True, slots=True, kw_only=True)
class GovernorInputs:
    """Measurements and forecasts for one governor step.

    Attributes:
        t_us: time of the step [us].
        energy_j, theta_c: remaining energy [J] and junction temperature [deg C].
        free_range_m: free distance ``d_free - d_m`` reported by the shield along the direction
            of travel [m].
        cortex_awake: wake state ``w_t``.
        e_reserve_j: ``E_res(x_t)``, energy to reach a safe terminal state with margin [J].
        e_need_j: forecast ``E_need`` of Eq. (26) [J].
        v_ref_mps: reference speed of the active plan's envelope [m/s].
        theta_max_c: optional tighter limit from the plan's envelope [deg C].
        sleep_pressure: accumulated salience since the last consolidation.
        idle: the platform is docked, charging or idle.
    """

    t_us: int
    energy_j: float
    theta_c: float
    free_range_m: float
    cortex_awake: bool = False
    e_reserve_j: float = 0.0
    e_need_j: float = 0.0
    v_ref_mps: float = 2.0
    theta_max_c: float | None = None
    sleep_pressure: float = 0.0
    idle: bool = False


@dataclass(frozen=True, slots=True)
class GovernorStep:
    """Outcome of one step: the published settings and the reasoning behind them."""

    settings: GovernorSettings
    profile: ConfigProfile
    objective: float
    heat_w: float
    thermal_cap_w: float
    cortex_allowed: bool
    feasible: tuple[int, ...]


class Governor:
    """Allostatic governor.

    Args:
        profiles: the finite set ``X`` with profiled properties.
        barrier: thermal barrier (its ``t_g_s`` is the governor period).
        actuation: actuation power model.
        cfg: constants.
        decision_period_us: ``T_d`` at divider 1 [us].
        wake_threshold: maps the energy price ``mu_E`` to ``theta_w`` (Eq. 27).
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
        check_assumptions: bool = True,
    ) -> None:
        if not profiles:
            raise ValueError("the configuration set X must not be empty")
        self._profiles = tuple(profiles)
        self._barrier = barrier
        self._actuation = actuation
        self._cfg = cfg
        self._t_d_us = int(decision_period_us)
        self._wake_threshold = wake_threshold
        self._lowest = min(range(len(self._profiles)), key=lambda i: self._profiles[i].power_w)
        if check_assumptions:
            problems = barrier.assumption_violations(self._profiles[self._lowest].power_w)
            if problems:
                raise ValueError("Proposition 3 does not apply: " + "; ".join(problems))
        self.mu_e = 0.0

    @property
    def profiles(self) -> tuple[ConfigProfile, ...]:
        return self._profiles

    # -- pieces of Eq. (25) ------------------------------------------------------
    def decision_rate_hz(self, profile: ConfigProfile) -> float:
        return 1.0e6 / (self._t_d_us * profile.chi.decision_divider)

    def fast_load(self, profile: ConfigProfile) -> float:
        """Fast-loop weight traffic ``f_d B`` [bytes/s]."""
        return self.decision_rate_hz(profile) * profile.traffic_bytes

    def speed_bound(self, profile: ConfigProfile, free_range_m: float) -> float:
        """``v_max(chi, d_free)`` of Eq. (24) [m/s]."""
        cfg = self._cfg
        t_r = reaction_time_s(profile.t_age_us, cfg.t_dead_us, cfg.t_lag_us)
        free = min(free_range_m, cfg.sense_free_m)
        return min(safe_speed(t_r, free, cfg.a_max_mps2, cfg.c_b), cfg.v_limit_mps)

    def _best_speed(
        self, profile: ConfigProfile, inputs: GovernorInputs, awake: bool
    ) -> float | None:
        """Best ``v_bar`` for ``profile``, or ``None`` if a constraint cannot be met."""
        cfg, barrier, act = self._cfg, self._barrier, self._actuation
        heat = profile.power_w + (cfg.p_ctx_w if awake else 0.0)
        cap = barrier.cap_w(inputs.theta_c, inputs.theta_max_c)
        if heat > cap + 1e-12:
            return None
        if profile.l99_us > self._t_d_us * profile.chi.decision_divider:
            return None
        if self.fast_load(profile) > cfg.eta_bw * profile.bandwidth_bytes_per_s:
            return None
        spare_w = (inputs.energy_j - inputs.e_reserve_j) / barrier.t_g_s - heat
        if spare_w < act.p0_w:
            return None
        bounds = [self.speed_bound(profile, inputs.free_range_m)]
        if act.k_w_s2_per_m2 > 0.0:
            bounds.append(math.sqrt((spare_w - act.p0_w) / act.k_w_s2_per_m2))
            if self.mu_e > 0.0:
                bounds.append(
                    1.0 / (2.0 * self.mu_e * barrier.t_g_s * act.k_w_s2_per_m2 * inputs.v_ref_mps)
                )
        return max(0.0, min(bounds))

    def objective(self, profile: ConfigProfile, v_bar: float, v_ref_mps: float) -> float:
        """Eq. (25) for one candidate."""
        energy = self._barrier.t_g_s * (self._actuation(v_bar) + profile.power_w)
        return -v_bar / v_ref_mps + self._cfg.lambda_q * profile.quality_loss + self.mu_e * energy

    def _enumerate(self, inputs: GovernorInputs, awake: bool) -> list[tuple[float, float, int]]:
        out = []
        for index, profile in enumerate(self._profiles):
            v_bar = self._best_speed(profile, inputs, awake)
            if v_bar is not None:
                cost = self.objective(profile, v_bar, inputs.v_ref_mps)
                out.append((cost, profile.power_w, index))
        return out

    # -- one step ------------------------------------------------------------------
    def step(self, inputs: GovernorInputs) -> GovernorStep:
        """Update the energy price, enumerate ``X`` and publish the settings."""
        if inputs.v_ref_mps <= 0.0:
            raise ValueError("v_ref must be positive")
        cfg = self._cfg
        self.mu_e = price_update(
            self.mu_e,
            eta_e=cfg.eta_e,
            e_need_j=inputs.e_need_j,
            e_margin_j=inputs.energy_j - inputs.e_reserve_j,
        )
        cortex_allowed = True
        candidates = self._enumerate(inputs, inputs.cortex_awake)
        if not candidates and inputs.cortex_awake:
            # The heat or energy of an awake cortex does not fit: deny cortical compute and
            # keep the fast loop running. The cortex is throttled, never the loop.
            cortex_allowed = False
            candidates = self._enumerate(inputs, False)
        infeasible = not candidates
        if infeasible:
            index, v_bar = self._lowest, 0.0
            cost = self.objective(self._profiles[index], 0.0, inputs.v_ref_mps)
            cortex_allowed = False
        else:
            cost, _, index = min(candidates)
            best = self._best_speed(
                self._profiles[index], inputs, inputs.cortex_awake and cortex_allowed
            )
            v_bar = 0.0 if best is None else best
        profile = self._profiles[index]
        passes = 0.0
        if cortex_allowed:
            passes = cortical_pass_budget(
                bandwidth_bytes_per_s=profile.bandwidth_bytes_per_s,
                other_load_bytes_per_s=self.fast_load(profile),
                cortex_params=cfg.cortex_params,
                cortex_bytes_per_param=cfg.cortex_bytes_per_param,
                eta=cfg.eta_bw,
            )
        headroom = self._barrier.params.theta_max_c - inputs.theta_c
        due = (
            inputs.idle
            and inputs.sleep_pressure >= cfg.sleep_threshold
            and headroom >= cfg.consolidation_headroom_c
        )
        awake = inputs.cortex_awake and cortex_allowed
        settings = GovernorSettings(
            t_us=inputs.t_us,
            chi=profile.chi,
            speed_cap_mps=v_bar,
            theta_w=self._wake_threshold(self.mu_e),
            mu_e=self.mu_e,
            cortical_passes_per_s=passes,
            budget_infeasible=infeasible,
            consolidation_due=due,
        )
        return GovernorStep(
            settings=settings,
            profile=profile,
            objective=cost,
            heat_w=profile.power_w + (cfg.p_ctx_w if awake else 0.0),
            thermal_cap_w=self._barrier.cap_w(inputs.theta_c),
            cortex_allowed=cortex_allowed,
            feasible=tuple(sorted(i for _, _, i in candidates)),
        )
