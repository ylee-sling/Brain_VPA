# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Split-conformal calibration of the LC-NE wake threshold ``theta_0`` (Eq. 27, Milestone 12).

Eq. (27) leaves ``theta_0`` free (planning value 2.0). At a decision where a wake would
escalate (an active plan, the ladder below L3, the condition of the largest term not already
reported), the gate wakes the cortex when ``s_LC >= theta_0 + kappa_w mu_E E_wake``. A flight
therefore wakes the cortex on Eq. (27) at least once exactly when its statistic

    S = max over those decisions of (s_LC - kappa_w mu_E E_wake)

reaches ``theta_0`` (:func:`~brain_vpa.eval.runner.gate_peak`). In a flight whose gate only
records (``lcne.shadow``), everything up to the first wake is what the deployed stack does, so
``S`` is the same statistic. With ``n`` such held-out flights, ``theta_0`` just above the
``ceil((n + 1)(1 - alpha))``-th smallest ``S`` bounds the probability that a new exchangeable
flight wakes the cortex on Eq. (27) by ``1 - rank / (n + 1) <= alpha`` (the level reported).
Eq. (27), its weights, the price term and the hard causes (which bypass the threshold) are
unchanged; the shield and the ladder are not involved.

The flights follow the evaluation protocol (same stack, calibration, mock cortex and hard
triggers; by default the expert drives and the geometric milestone gate is used) on
development-split worlds that training, ``brain-vpa-calibrate``'s held-out set and the test
worlds do not use. The gate is calibrated on the same closed loop it runs in, holds and
replans around blockers included, not on interrupt-free replays.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import yaml

from ..app.calibration import CALIBRATION_BANKS, CALIBRATION_YAML
from ..config import StackConfig
from ..embodiments.rendering import RENDERER_VERSION
from ..training.calibrate import conformal_minimum
from .runner import EvalConfig, run_paired

__all__ = [
    "DEFAULT_FLIGHTS",
    "DEFAULT_SEED_BASE",
    "SHADOW_ARM",
    "WakeCalibration",
    "calibrate_wake",
    "wake_threshold",
    "write_wake_calibration",
]

F64 = npt.NDArray[np.float64]

#: The arm whose gate is calibrated: surprise-gated invocation, the default stack.
SHADOW_ARM = "A1.surprise"
#: Development-split worlds 600,000 onward: disjoint from DAgger rounds (0 and 100,000
#: onward in the pilot), the calibration set (500,000 onward) and the test split.
DEFAULT_SEED_BASE = 600_000
#: 50 flights put theta_0 above the 49th smallest statistic: level 2/51 = 0.039 at 0.05.
DEFAULT_FLIGHTS = 50


def wake_threshold(statistics: npt.ArrayLike, alpha: float) -> tuple[float, int, float, list[str]]:
    """Split-conformal ``theta_0`` from per-flight statistics ``S`` (NaN or ``-inf``: the flight
    never armed the gate, so it never wakes).

    Returns:
        ``(theta_0, rank, level, warnings)``: ``theta_0`` is the smallest float above the
        ``rank``-th smallest statistic, ``rank = ceil((n + 1)(1 - alpha))``, so a flight wakes
        (``S >= theta_0``) exactly when its statistic exceeds that order statistic, which an
        exchangeable flight does with probability at most ``level = 1 - rank / (n + 1)``. With
        fewer flights than ``alpha`` needs, ``rank = n`` and a warning says so.

    Raises:
        ValueError: no statistic, ``alpha`` outside ``(0, 1)``, or fewer than ``rank`` flights
            that ever armed the gate (no threshold follows from them).
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    values = np.asarray(statistics, dtype=np.float64).reshape(-1)
    if values.size == 0:
        raise ValueError("no flight statistics")
    values = np.where(np.isnan(values), -np.inf, values)
    n = int(values.size)
    warnings: list[str] = []
    rank = math.ceil((n + 1) * (1.0 - alpha))
    if rank > n:
        rank = n
        warnings.append(
            f"theta_0: {n} flights bound the share of flights that wake the cortex by "
            f"1/(n+1) = {1.0 / (n + 1):.3f} at best, above alpha = {alpha}; theta_0 lies above "
            f"their largest statistic. Fly at least {conformal_minimum(alpha)} flights."
        )
    order = float(np.sort(values)[rank - 1])
    if not math.isfinite(order):
        armed = int(np.isfinite(values).sum())
        raise ValueError(
            f"only {armed} of {n} flights ever armed the LC-NE gate, fewer than the {rank} "
            "a threshold at this alpha needs"
        )
    return float(np.nextafter(order, math.inf)), rank, 1.0 - rank / (n + 1), warnings


@dataclass(frozen=True, slots=True, eq=False)
class WakeCalibration:
    """What :func:`calibrate_wake` computed.

    Attributes:
        theta0: calibrated ``theta_0``.
        statistics: ``(n,)`` per-flight ``S`` in seed order (``-inf``: never armed).
        seeds: the flights' scenario seeds (development split).
        alpha, rank, level: see :func:`wake_threshold`.
        theta0_before: the ``theta_0`` the flights' stack had (planning value 2.0, or an
            earlier calibration); with ``flights_waking_before``, how many flights it woke.
        flights_waking: held-out flights at or above the calibrated ``theta_0`` (at most
            ``n - rank``).
        triggers: per trigger label (hard causes, dwell and rule timeouts), the flights it
            alarmed while the gate only recorded; ``any`` counts flights with any trigger.
        outcomes: H7 outcomes of the flights.
        execution: workers, threads and wall time of the flights.
        warnings: too few flights for ``alpha``.
        renderer: renderer of the flights' worlds (``scenario.renderer``).
    """

    theta0: float
    statistics: F64
    seeds: tuple[int, ...]
    alpha: float
    rank: int
    level: float
    theta0_before: float
    flights_waking_before: int
    flights_waking: int
    triggers: dict[str, int] = field(default_factory=dict)
    outcomes: dict[str, int] = field(default_factory=dict)
    execution: dict[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    renderer: int = RENDERER_VERSION

    def summary(self) -> dict[str, Any]:
        """The ``wake`` block of ``summary.json`` (JSON-ready)."""
        finite = self.statistics[np.isfinite(self.statistics)]
        return {
            "theta0": self.theta0,
            "alpha": self.alpha,
            "flights": int(self.statistics.shape[0]),
            "rank": self.rank,
            "level": self.level,
            "seeds": [self.seeds[0], self.seeds[-1]] if self.seeds else [],
            "theta0_before": self.theta0_before,
            "flights_waking_before": self.flights_waking_before,
            "flights_waking": self.flights_waking,
            "flights_never_armed": int(self.statistics.shape[0] - finite.shape[0]),
            "statistic_quantiles": {
                q: float(np.quantile(finite, float(q))) if finite.size else None
                for q in ("0.5", "0.9", "1.0")
            },
            "triggers_while_recording": dict(self.triggers),
            "outcomes": dict(self.outcomes),
            "execution": dict(self.execution),
            "warnings": list(self.warnings),
            "renderer": self.renderer,
        }


def calibrate_wake(
    cfg: EvalConfig,
    stack_cfg: StackConfig,
    *,
    alpha: float = 0.05,
    workers: int = 1,
    threads: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> WakeCalibration:
    """Fly ``cfg.episodes`` missions of ``cfg`` (its split and seeds) with the LC-NE gate
    recording only, and calibrate ``theta_0`` from their statistics.

    ``cfg`` is an evaluation configuration (policy, checkpoint, calibration, bootstrap gate,
    stop-then-snapshot); its arms are replaced by :data:`SHADOW_ARM`.
    """
    shadow = dataclasses.replace(
        cfg,
        arms=(SHADOW_ARM,),
        stack_overrides={**cfg.stack_overrides, "lcne.shadow": True},
    )
    result = run_paired(shadow, stack_cfg, progress=progress, workers=workers, threads=threads)
    episodes = result.episodes[SHADOW_ARM]
    statistics = np.array([e.gate_peak for e in episodes], dtype=np.float64)
    statistics = np.where(np.isnan(statistics), -np.inf, statistics)
    theta0, rank, level, warnings = wake_threshold(statistics, alpha)
    before = float(result.stack[SHADOW_ARM]["lcne.theta0"])
    triggers: dict[str, int] = {}
    for e in episodes:
        for label in e.triggers:
            triggers[label] = triggers.get(label, 0) + 1
    triggers["any"] = sum(bool(e.triggers) for e in episodes)
    outcomes: dict[str, int] = {}
    for e in episodes:
        outcomes[e.outcome] = outcomes.get(e.outcome, 0) + 1
    return WakeCalibration(
        theta0=theta0,
        statistics=statistics,
        seeds=tuple(result.seeds),
        alpha=alpha,
        rank=rank,
        level=level,
        theta0_before=before,
        flights_waking_before=int((statistics >= before).sum()),
        flights_waking=int((statistics >= theta0).sum()),
        triggers=dict(sorted(triggers.items())),
        outcomes=dict(sorted(outcomes.items())),
        execution=dict(result.execution),
        warnings=tuple(warnings),
        renderer=cfg.scenario.renderer,
    )


def write_wake_calibration(directory: str | Path, wake: WakeCalibration) -> dict[str, Any]:
    """Add the calibration to a directory written by ``brain-vpa-calibrate``: ``lcne.theta0`` in
    ``calibration.yaml`` (other keys kept), the statistics in ``calibration.npz`` (if present)
    and a ``wake`` block in ``summary.json``. Returns that block."""
    root = Path(directory)
    yaml_path = root / CALIBRATION_YAML
    if not yaml_path.is_file():
        raise FileNotFoundError(f"no {CALIBRATION_YAML} in {root}: run brain-vpa-calibrate first")
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{yaml_path}: expected a mapping of configuration sections")
    data["lcne"] = {**dict(data.get("lcne") or {}), "theta0": float(wake.theta0)}
    yaml_path.write_text(yaml.safe_dump(data, sort_keys=True), encoding="utf-8")
    banks_path = root / CALIBRATION_BANKS
    if banks_path.is_file():
        with np.load(banks_path) as banks:
            arrays = {name: banks[name] for name in banks.files}
        arrays.update(
            wake_statistics=wake.statistics,
            wake_seeds=np.asarray(wake.seeds, dtype=np.int64),
            wake_alpha=np.array(wake.alpha),
            wake_rank=np.array(wake.rank),
            wake_level=np.array(wake.level),
            wake_theta0=np.array(wake.theta0),
        )
        np.savez(banks_path, **arrays)
    block = wake.summary()
    summary_path = root / "summary.json"
    summary: dict[str, Any] = {}
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["wake"] = block
    # A calibration that recorded no renderer now has one: the flights' (a recorded one
    # already matches it; the flights refuse another).
    if summary.get("renderer") is None:
        summary["renderer"] = wake.renderer
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return block
