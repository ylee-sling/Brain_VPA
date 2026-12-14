# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""The configuration set ``X`` with planning-grade profiles.

``T_age``, ``l_99``, ``P_cmp`` and ``q`` are profiled quantities (Section 3.2). Until they
have been measured on the board, :func:`planning_profiles` fills them from the roofline model
of Eq. (21) and stated assumptions, so that the governor can be exercised end to end.
``brain_vpa.training.calibrate`` measures the decision latency and writes real profiles.
"""

from __future__ import annotations

from collections.abc import Sequence

from ...contracts.world import ComputeConfig
from ...platform.jetson import DeviceProfile
from ...platform.traffic import roofline_latency_s, weight_traffic_bytes
from .governor import ConfigProfile

__all__ = ["planning_profiles"]


def planning_profiles(
    device: DeviceProfile,
    *,
    encoder: float,
    selector: float,
    predictor: float,
    solver: float,
    n_ensemble: int,
    euler_steps: Sequence[int] = (2, 1),
    ensemble_heads: Sequence[int] | None = None,
    dividers: Sequence[int] = (1, 2),
    compute_fraction: float = 0.6,
    flop_us_at_top_mode: int = 6_000,
    overhead_us: int = 1_500,
    sensor_age_us: int = 8_000,
    jitter_factor: float = 1.5,
) -> tuple[ConfigProfile, ...]:
    """Cartesian set ``X = modes x K x n_e x divider`` with model-based profiles.

    Assumptions (replace by measurements): compute power is ``compute_fraction`` of the mode
    budget; compute time scales inversely with the mode budget from ``flop_us_at_top_mode``
    and linearly with the share of weights read; ``l_99`` is ``jitter_factor`` times the
    roofline latency; ``T_age`` adds the sensor age; the quality loss grows by 0.05 per
    dropped Euler step, 0.02 per dropped head, 0.10 per halving of the decision rate.

    Args:
        encoder, selector, predictor, solver: parameter counts of the fast loop.
        n_ensemble: number of forward heads ``N_e``.
    """
    heads = tuple(ensemble_heads) if ensemble_heads is not None else (n_ensemble, 3)
    top_budget = max(mode.budget_w for mode in device.modes)
    k_max, full = max(euler_steps), None
    out = []
    for mode in device.modes:
        for k in euler_steps:
            for n_e in heads:
                traffic = weight_traffic_bytes(
                    encoder=encoder,
                    selector=selector,
                    predictor=predictor,
                    solver=solver,
                    euler_steps=k,
                    active_head_fraction=min(n_e, n_ensemble) / n_ensemble,
                )
                full = traffic if full is None else max(full, traffic)
                flop_s = flop_us_at_top_mode / 1e6 * (top_budget / mode.budget_w)
                flop_s *= traffic / full
                latency_s = roofline_latency_s(
                    traffic, mode.bandwidth_bytes_per_s, flop_s=flop_s, overhead_s=overhead_us / 1e6
                )
                l99_us = max(1, round(jitter_factor * latency_s * 1e6))
                for divider in dividers:
                    quality = (
                        0.05 * (k_max - k)
                        + 0.02 * (n_ensemble - min(n_e, n_ensemble))
                        + 0.10 * (divider - 1)
                    )
                    out.append(
                        ConfigProfile(
                            chi=ComputeConfig(
                                power_mode=mode.name,
                                euler_steps=k,
                                ensemble_heads=min(n_e, n_ensemble),
                                decision_divider=divider,
                            ),
                            power_w=compute_fraction * mode.budget_w / divider**0.5,
                            quality_loss=quality,
                            t_age_us=l99_us + sensor_age_us,
                            l99_us=l99_us,
                            bandwidth_bytes_per_s=mode.bandwidth_bytes_per_s,
                            traffic_bytes=traffic,
                        )
                    )
    return tuple(out)
