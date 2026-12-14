# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Compute-aware safe speed (Proposition 4, Eqs. 23-24)."""

from __future__ import annotations

import math

__all__ = ["C_B_CONSTANT", "C_B_CUBIC", "reaction_time_s", "safe_speed", "stopping_distance"]

#: ``c_b`` of a constant-deceleration braking profile.
C_B_CONSTANT = 0.5
#: ``c_b`` of Aero-VPA's cubic braking profile.
C_B_CUBIC = 0.75


def reaction_time_s(t_age_us: int, t_dead_us: int, t_lag_us: int) -> float:
    """``T_r(chi) = T_age(chi) + T_dead + T_lag`` [s] from integer microseconds."""
    if min(t_age_us, t_dead_us, t_lag_us) < 0:
        raise ValueError("delays must be non-negative")
    return (t_age_us + t_dead_us + t_lag_us) / 1.0e6


def stopping_distance(v0_mps: float, t_r_s: float, a_max_mps2: float, c_b: float) -> float:
    """Eq. (23): ``D_stop = v0 T_r + c_b v0^2 / a_max`` [m]."""
    if a_max_mps2 <= 0.0 or c_b <= 0.0:
        raise ValueError("a_max and c_b must be positive")
    return v0_mps * t_r_s + c_b * v0_mps * v0_mps / a_max_mps2


def safe_speed(t_r_s: float, free_m: float, a_max_mps2: float, c_b: float) -> float:
    """Eq. (24): largest ``v0`` with ``D_stop(v0) <= free_m`` [m/s].

    Args:
        t_r_s: reaction time ``T_r(chi)`` [s].
        free_m: free distance ``d - d_m`` [m]; non-positive values give a cap of zero.
        a_max_mps2: commanded braking deceleration [m/s^2].
        c_b: shape constant of the braking profile.
    """
    if a_max_mps2 <= 0.0 or c_b <= 0.0 or t_r_s < 0.0:
        raise ValueError("a_max and c_b must be positive and T_r non-negative")
    if free_m <= 0.0:
        return 0.0
    root = math.sqrt(t_r_s * t_r_s + 4.0 * c_b * free_m / a_max_mps2)
    return a_max_mps2 / (2.0 * c_b) * (root - t_r_s)
