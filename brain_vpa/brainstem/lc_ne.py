# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Brainstem: LC-NE wake gate and solver noise gain (Eq. 27).

    s_LC = w1 sigma_bar / sigma_crit + w2 dwell / T_dw + w3 n_bo / N_1 + w4 o_t
    w_t  = 1[s_LC >= theta_w],      theta_w = theta_0 + kappa_w mu_E E_wake

Cortical invocation is triggered by surprise and priced by the governor through ``mu_E``. Hard
causes in ``C`` bypass the threshold. Following adaptive-gain theory, the gate also sets the
exploration mode of the solver: persistent noise in the phasic (exploit) mode, fresh noise at
every decision in the tonic (explore) mode.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ..contracts.packets import InterruptCause

__all__ = ["LcNeConfig", "SolverNoise", "Surprise", "surprise", "wake_threshold"]


@dataclass(frozen=True, slots=True, kw_only=True)
class LcNeConfig:
    """Weights and prices of Eq. (27). Uncalibrated defaults.

    Attributes:
        w_sigma, w_dwell, w_backoff, w_ood: weights ``w1 .. w4`` (dimensionless).
        theta0: base wake threshold ``theta_0``.
        kappa_w: price sensitivity ``kappa_w``.
        e_wake_j: energy of one cortical deliberation ``E_wake`` [J].
        g_phasic, g_tonic: noise gain ``g_t`` in ``(0, 1]`` per mode; 1 recovers VPA.
        shadow: the fast loop computes and traces ``s_LC`` but never wakes the cortex on it
            (the flights that calibrate ``theta_0``, Milestone 12). Hard causes are unaffected.
    """

    w_sigma: float = 1.0
    w_dwell: float = 1.0
    w_backoff: float = 1.0
    w_ood: float = 1.0
    theta0: float = 2.0
    kappa_w: float = 1.0
    e_wake_j: float = 30.0
    g_phasic: float = 1.0
    g_tonic: float = 1.0
    shadow: bool = False

    def __post_init__(self) -> None:
        if not 0.0 < self.g_phasic <= 1.0 or not 0.0 < self.g_tonic <= 1.0:
            raise ValueError("noise gains must lie in (0, 1]")
        if min(self.w_sigma, self.w_dwell, self.w_backoff, self.w_ood, self.kappa_w) < 0.0:
            raise ValueError("weights must be non-negative")


@dataclass(frozen=True, slots=True)
class Surprise:
    """Surprise score, the threshold it met, and the cause its largest term maps to."""

    score: float
    threshold: float
    wake: bool
    dominant: InterruptCause


def wake_threshold(cfg: LcNeConfig, mu_e: float) -> float:
    """``theta_w = theta_0 + kappa_w mu_E E_wake``."""
    return cfg.theta0 + cfg.kappa_w * max(mu_e, 0.0) * cfg.e_wake_j


def surprise(
    cfg: LcNeConfig,
    *,
    sigma_bar: float,
    sigma_crit: float,
    dwell_us: int,
    dwell_timeout_us: int,
    backoffs: int,
    n1: int,
    ood: float,
    threshold: float,
) -> Surprise:
    """Evaluate Eq. (27).

    Args:
        sigma_bar, sigma_crit: filtered dispersion and its critical value (dimensionless).
        dwell_us, dwell_timeout_us: time on the current milestone and its timeout [us].
        backoffs: shield back-off cycles since the last progress event ``n_bo``.
        n1: back-off budget ``N_1`` of the ladder.
        ood: thalamic out-of-distribution score ``o_t``.
        threshold: wake threshold ``theta_w``.
    """
    terms = (
        (cfg.w_sigma * sigma_bar / sigma_crit, InterruptCause.UNCERTAINTY),
        (cfg.w_dwell * dwell_us / max(dwell_timeout_us, 1), InterruptCause.DWELL),
        (cfg.w_backoff * backoffs / max(n1, 1), InterruptCause.BLOCKED),
        (cfg.w_ood * ood, InterruptCause.NOVEL),
    )
    score = sum(value for value, _ in terms)
    dominant = max(terms, key=lambda term: term[0])[1]
    return Surprise(score, threshold, score >= threshold, dominant)


class SolverNoise:
    """Noise ``xi_t`` of the solver, ``(1, H, d_a)``.

    Phasic mode keeps one draw (noise persistence, as in Aero-VPA); tonic mode redraws at every
    decision so that the solver samples alternative chunks. Seeded and deterministic.
    """

    def __init__(self, horizon: int, d_action: int, *, seed: int = 0) -> None:
        self._shape = (1, horizon, d_action)
        self._generator = torch.Generator().manual_seed(seed)
        self._persistent = torch.randn(self._shape, generator=self._generator)

    def sample(self, *, tonic: bool, gain: float) -> Tensor:
        """Return ``g_t * xi_t``."""
        if tonic:
            self._persistent = torch.randn(self._shape, generator=self._generator)
        return gain * self._persistent
