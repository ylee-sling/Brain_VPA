# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Readiness report: the static facts of this build against the paper's reference numbers.

    python -m brain_vpa.verification.report

Prints parameter counts (Table 3), weight traffic and bandwidth floors (Eq. 1, Proposition 1),
the memory plans of the two target boards, the timing contract of the default configuration
(Proposition 8), the three source scans, and two checks of the evaluation harness: its statistics
reproduce the paper's own numbers, and its ablation registry covers Table 6. Exit status 0
means every check passed. All traffic and latency figures are analytic floors, not
measurements.
"""

from __future__ import annotations

import json
import sys
from typing import Any

from ..config import StackConfig
from ..eval.registry import ARMS, FAMILIES
from ..eval.stats import two_proportion_sample_size, wilson_interval
from ..models import SubcorticalModels
from ..platform.jetson import (
    ORIN_NANO_SUPER_8GB,
    ORIN_NX_16GB,
    CortexFootprint,
    consolidation_memory_plan,
    online_memory_plan,
)
from ..platform.traffic import GB, MB, cortical_pass_budget, latency_floor_s, weight_traffic_bytes
from .source_scan import cross_region_imports, scan_device_path, scan_fast_path

__all__ = ["build_report", "main"]

REFERENCE = {"encoder": 11_171_200, "predictor": 2_720_000, "solver": 3_570_436}


def build_report() -> tuple[dict[str, Any], bool]:
    """Return the report and whether every check in it passed."""
    cfg = StackConfig()
    spec = cfg.spec()
    models = SubcorticalModels(spec, cfg.model)
    counts = models.parameter_report()
    total = sum(counts.values())
    traffic = weight_traffic_bytes(
        encoder=counts["encoder"],
        selector=counts["selector"],
        predictor=counts["predictor"],
        solver=counts["solver"],
        euler_steps=2,
    )
    schedule, timing = cfg.schedule.build(), cfg.chunk.build(spec)
    load = traffic * 1e6 / schedule.t_d_us
    checks = {
        "parameter counts match the reference architecture": all(
            counts[name] == value for name, value in REFERENCE.items()
        ),
        "fast loop within 18-30M parameters": 18.0e6 <= total <= 30.0e6,
        "fast path free of locks, waits and sleeps": scan_fast_path() == {},
        "regions do not import each other": cross_region_imports() == {},
        "training code reads device tensors through .cpu()": scan_device_path() == {},
        "chunk tolerates the required missed decisions (Prop. 8)": (
            timing.missed_decision_tolerance(schedule.t_d_us) >= cfg.chunk.n_miss_required
        ),
        "statistics reproduce Section 4.1 (167 per arm; Wilson 45.0-59.4%)": (
            two_proportion_sample_size(0.522, 0.672) == 167
            and _rounded(wilson_interval(94, 180)) == (0.450, 0.594)
        ),
        "ablation registry covers A1-A10 with their reference arms": (
            sorted(FAMILIES, key=lambda f: int(f[1:])) == [f"A{i}" for i in range(1, 11)]
            and all(f.reference in ARMS for f in FAMILIES.values())
        ),
    }
    boards: dict[str, Any] = {}
    for device, bits in ((ORIN_NANO_SUPER_8GB, 4.0), (ORIN_NX_16GB, 16.0)):
        online = online_memory_plan(
            device, fast_loop_params=total, cortex=CortexFootprint(bits_per_param=bits)
        )
        docked = consolidation_memory_plan(
            device,
            fast_loop_params=total,
            adapter_params=251_296,
            replay_latents=180_000,
            record_bytes=600,
        )
        checks[f"{device.name}: online memory plan fits"] = online.fits
        checks[f"{device.name}: consolidation memory plan fits"] = docked.fits
        boards[device.name] = {
            "cortex_bits_per_weight": bits,
            "online_gb": round(online.total_bytes / GB, 2),
            "consolidation_gb": round(docked.total_bytes / GB, 2),
            "limit_gb": round(device.runtime_limit_bytes / GB, 2),
            "cortical_passes_per_s_by_mode": {
                mode.name: round(
                    cortical_pass_budget(
                        bandwidth_bytes_per_s=mode.bandwidth_bytes_per_s,
                        other_load_bytes_per_s=load,
                        cortex_params=3.0e9,
                        cortex_bytes_per_param=bits / 8.0,
                    ),
                    2,
                )
                for mode in device.modes
            },
        }
    report = {
        "parameters": {**counts, "total": total},
        "weight_traffic_mb_per_decision_fp16": round(traffic / MB, 2),
        "latency_floor_ms_at_68_gb_s": round(1e3 * latency_floor_s(traffic, 68 * GB), 3),
        "fast_loop_load_gb_s": round(load / GB, 3),
        "timing": {
            "tick_us": schedule.delta_b_us,
            "decision_us": schedule.t_d_us,
            "governor_us": schedule.t_g_us,
            "fade_us": timing.fade_us,
            "missed_decisions_tolerated": timing.missed_decision_tolerance(schedule.t_d_us),
        },
        "boards": boards,
        "checks": checks,
    }
    return report, all(checks.values())


def _rounded(interval: Any) -> tuple[float, float]:
    return round(interval.lower, 3), round(interval.upper, 3)


def main() -> int:
    report, passed = build_report()
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
