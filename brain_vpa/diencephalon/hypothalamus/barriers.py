# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Thermal and energy barriers (Eq. 22, Proposition 3) and the energy price (Eq. 26)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ...platform.resources import ThermalParams

__all__ = ["ThermalBarrier", "energy_need", "price_update"]


@dataclass(frozen=True, slots=True)
class ThermalBarrier:
    """Discrete-time control barrier on ``h = Theta_max - Theta`` (Eq. 22).

    Attributes:
        params: thermal model.
        gamma: barrier gain ``gamma_Theta``.
        t_g_s: governor period [s].
    """

    params: ThermalParams
    gamma: float
    t_g_s: float

    def __post_init__(self) -> None:
        if self.t_g_s <= 0.0:
            raise ValueError("the governor period must be positive")

    @property
    def gamma_min(self) -> float:
        """Smallest admissible gain, ``T_g / (R_th C_th)``."""
        return self.t_g_s / self.params.time_constant_s

    @property
    def sustainable_w(self) -> float:
        """Heat that can be held forever, ``(Theta_max - Theta_amb) / R_th`` [W]."""
        return (self.params.theta_max_c - self.params.theta_amb_c) / self.params.r_th_k_per_w

    def cap_w(self, theta_c: float, theta_max_c: float | None = None) -> float:
        """Eq. (22): admissible heat ``P_th_max(Theta)`` [W].

        ``theta_max_c`` tightens the limit (a plan's envelope may ask for less than the
        device allows); a looser value is ignored.
        """
        p = self.params
        limit = p.theta_max_c if theta_max_c is None else min(p.theta_max_c, theta_max_c)
        leak = (theta_c - p.theta_amb_c) / p.r_th_k_per_w
        return leak + self.gamma * p.c_th_j_per_k * (limit - theta_c) / self.t_g_s

    def assumption_violations(self, p_min_w: float) -> tuple[str, ...]:
        """The hypotheses of Proposition 3 that do not hold (empty when all hold)."""
        tol = 1e-12
        problems = []
        if self.t_g_s > self.params.time_constant_s + tol:
            problems.append("T_g exceeds R_th C_th")
        if not self.gamma_min - tol <= self.gamma <= 1.0 + tol:
            problems.append("gamma_Theta is outside [T_g / (R_th C_th), 1]")
        if p_min_w > self.sustainable_w + tol:
            problems.append("the lowest-power configuration is not sustainable")
        return tuple(problems)


def energy_need(
    milestones: Sequence[tuple[float, float, float]],
    *,
    wake_rate_hz: float,
    t_remaining_s: float,
    e_wake_j: float,
) -> float:
    """Forecast ``E_need`` of Eq. (26) [J].

    Args:
        milestones: ``(P_act, P_cmp, duration)`` estimates [W, W, s] for the remaining milestones.
        wake_rate_hz: recent cortical wake rate ``lambda_w`` [1/s].
        t_remaining_s: estimated remaining mission time [s].
        e_wake_j: energy of one deliberation [J].
    """
    plan = sum((p_act + p_cmp) * duration for p_act, p_cmp, duration in milestones)
    return float(plan + wake_rate_hz * t_remaining_s * e_wake_j)


def price_update(mu_e: float, *, eta_e: float, e_need_j: float, e_margin_j: float) -> float:
    """Eq. (26): ``[mu_E + eta_E (E_need - (E - E_res))]_+`` [1/J]."""
    return max(0.0, mu_e + eta_e * (e_need_j - e_margin_j))
