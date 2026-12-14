# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Weight traffic and bandwidth floors (Eq. 1, Eq. 21, Proposition 1).

All figures produced here are analytic floors that assume ideal bandwidth utilisation. They
are not measurements.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

__all__ = [
    "GB",
    "MB",
    "bandwidth_load",
    "cortical_pass_budget",
    "latency_floor_s",
    "roofline_latency_s",
    "schedulable",
    "weight_traffic_bytes",
]

MB = 1.0e6
GB = 1.0e9


def weight_traffic_bytes(
    *,
    encoder: float,
    selector: float,
    predictor: float,
    solver: float,
    euler_steps: int,
    bytes_per_param: float = 2.0,
    active_head_fraction: float = 1.0,
    adapter_solver: float = 0.0,
    adapter_predictor: float = 0.0,
) -> float:
    """Bytes of weights streamed per decision (numerator of Eq. 21).

    ``b * (|W_E| + |W_pi| + (n_e / N_e) |W_P| + K |W_v|)``, plus the selected primitive's adapter
    if it has one (read ``K`` times in the solver and once in the forward heads).

    Args:
        encoder, selector, predictor, solver: parameter counts.
        euler_steps: solver steps ``K``.
        bytes_per_param: ``b`` (2 for FP16).
        active_head_fraction: ``n_e / N_e``.
        adapter_solver, adapter_predictor: adapter parameter counts of the selected primitive.
    """
    params = (
        encoder
        + selector
        + active_head_fraction * (predictor + adapter_predictor)
        + euler_steps * (solver + adapter_solver)
    )
    return bytes_per_param * params


def latency_floor_s(traffic_bytes: float, bandwidth_bytes_per_s: float) -> float:
    """Eq. (1): ``T_dec >= N |W| b / BW`` [s]."""
    if bandwidth_bytes_per_s <= 0.0:
        raise ValueError("bandwidth must be positive")
    return traffic_bytes / bandwidth_bytes_per_s


def bandwidth_load(
    modules: Sequence[tuple[float, float]] | Mapping[str, tuple[float, float]],
) -> float:
    """Left side of Eq. (10), ``sum_j f_j B_j`` [bytes/s], for pairs ``(rate_hz, bytes)``."""
    pairs = modules.values() if isinstance(modules, Mapping) else modules
    return float(sum(rate * size for rate, size in pairs))


def schedulable(load_bytes_per_s: float, bandwidth_bytes_per_s: float, *, eta: float = 1.0) -> bool:
    """Eq. (10) with utilisation margin ``eta``: ``sum_j f_j B_j <= eta * BW``. Necessary only."""
    return load_bytes_per_s <= eta * bandwidth_bytes_per_s


def cortical_pass_budget(
    *,
    bandwidth_bytes_per_s: float,
    other_load_bytes_per_s: float,
    cortex_params: float,
    cortex_bytes_per_param: float,
    eta: float = 1.0,
) -> float:
    """Largest number of cortical weight passes per second (Proposition 1):
    ``(eta * BW - sum_{j != c} f_j B_j) / (|W_c| b_c)``, floored at zero."""
    bytes_per_pass = cortex_params * cortex_bytes_per_param
    if bytes_per_pass <= 0.0:
        raise ValueError("cortex size must be positive")
    return max(0.0, (eta * bandwidth_bytes_per_s - other_load_bytes_per_s) / bytes_per_pass)


def roofline_latency_s(
    traffic_bytes: float, bandwidth_bytes_per_s: float, *, flop_s: float, overhead_s: float
) -> float:
    """Eq. (21): ``l(chi) = max(memory time, compute time) + l_0`` [s]."""
    return max(latency_floor_s(traffic_bytes, bandwidth_bytes_per_s), flop_s) + overhead_s
