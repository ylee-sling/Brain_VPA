# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Amygdala, uncertainty path: monotone attenuation of translational speed (Eq. 7).

``alpha(sigma_bar) = 1`` for ``sigma_bar <= sigma_lo``; it falls linearly to ``alpha_min`` at
``sigma_crit``; at and above ``sigma_crit`` it is ``alpha_min`` and the primitive is overridden
by brake-and-hold.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = ["Attenuation", "AttenuationConfig", "attenuate"]


@dataclass(frozen=True, slots=True, kw_only=True)
class AttenuationConfig:
    """Thresholds of Eq. (7), all dimensionless. They are recalibrated on real data by the
    conformal procedure (Section 3.3.4, S3); the defaults are uncalibrated starting values.

    Attributes:
        sigma_lo: dispersion below which speed is not attenuated.
        sigma_crit: dispersion at which the primitive is overridden by brake-and-hold.
        alpha_min: attenuation reached at ``sigma_crit``, in ``(0, 1]``.
        alpha_sigma: release rate of the dispersion filter of Eq. (5), in ``(0, 1]``.
    """

    sigma_lo: float = 0.10
    sigma_crit: float = 0.30
    alpha_min: float = 0.20
    alpha_sigma: float = 0.05

    def __post_init__(self) -> None:
        if not 0.0 <= self.sigma_lo < self.sigma_crit:
            raise ValueError("need 0 <= sigma_lo < sigma_crit")
        if not 0.0 < self.alpha_min <= 1.0 or not 0.0 < self.alpha_sigma <= 1.0:
            raise ValueError("alpha_min and alpha_sigma must lie in (0, 1]")


@dataclass(frozen=True, slots=True)
class Attenuation:
    """Result of Eq. (7): the speed factor and whether brake-and-hold overrides the primitive."""

    alpha: float
    brake_hold: bool


def attenuate(sigma_bar: float, cfg: AttenuationConfig) -> Attenuation:
    """Evaluate Eq. (7) for a filtered dispersion ``sigma_bar >= 0``."""
    if not math.isfinite(sigma_bar) or sigma_bar < 0.0:
        raise ValueError(f"sigma_bar must be finite and >= 0, got {sigma_bar}")
    if sigma_bar <= cfg.sigma_lo:
        return Attenuation(1.0, False)
    if sigma_bar >= cfg.sigma_crit:
        return Attenuation(cfg.alpha_min, True)
    fraction = (sigma_bar - cfg.sigma_lo) / (cfg.sigma_crit - cfg.sigma_lo)
    return Attenuation(1.0 - (1.0 - cfg.alpha_min) * fraction, False)
