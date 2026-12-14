# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Closed forms of Section 3.3.1: reset radii, phase-wise composition bound, milestone density.

These are the quantities the cortex needs to decide how densely to place milestones
(Corollary 1). Every input is measurable in simulation (Section 4).
"""

from __future__ import annotations

import math

__all__ = ["composition_bound", "optimal_milestone_count", "reset_radii"]


def reset_radii(tau: float, delta_eta: float, mu_e: float, l_e: float) -> tuple[float, float]:
    """Sound and complete radii of the latent gate (Section 3.3.1, Eq. 29).

    Returns ``(r_bar, r)`` with ``r_bar = (tau + delta_eta) / mu_E`` (the gate fires only inside
    it) and ``r = (tau - delta_eta) / L_E`` (the gate fires everywhere inside it). Requires
    ``tau > delta_eta`` and ``0 < mu_E <= L_E``.
    """
    if not 0.0 < mu_e <= l_e or tau <= delta_eta:
        raise ValueError("need 0 < mu_E <= L_E and tau > delta_eta")
    return (tau + delta_eta) / mu_e, (tau - delta_eta) / l_e


def composition_bound(
    *, eps: float, horizon: float, n_milestones: float, l_v: float, r_bar: float, c_rec: float
) -> float:
    """Right side of Eq. (31) for equal phases ``T_m = T / M`` and ``eps_m = eps``:
    ``eps T^2 / M + eps T C_rec + 2 M L_V r_bar`` (Corollary 1)."""
    if n_milestones <= 0:
        raise ValueError("n_milestones must be positive")
    return (
        eps * horizon**2 / n_milestones + eps * horizon * c_rec + 2.0 * n_milestones * l_v * r_bar
    )


def optimal_milestone_count(
    *, eps: float, horizon: float, l_v: float, r_bar: float, c_rec: float = 0.0
) -> tuple[float, float]:
    """Corollary 1: ``M* = T sqrt(eps / (2 L_V r_bar))`` and the bound at ``M*``,
    ``2 T sqrt(2 eps L_V r_bar) + eps T C_rec``."""
    if min(eps, horizon, l_v, r_bar) <= 0.0:
        raise ValueError("eps, horizon, L_V and r_bar must be positive")
    m_star = horizon * math.sqrt(eps / (2.0 * l_v * r_bar))
    return m_star, 2.0 * horizon * math.sqrt(2.0 * eps * l_v * r_bar) + eps * horizon * c_rec
