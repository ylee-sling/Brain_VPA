# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Promotion gate (Section 3.1): shadow mode, canary missions, three criteria.

A candidate registry version is committed only if
(a) a regression suite shows non-inferior success on existing skills: the one-sided confidence
    bound on the difference in success rate exceeds ``-delta_NI``;
(b) the false-recruitment rate and the shield-intervention rate do not increase;
(c) on held-out instances of the anomaly class, the cortical wake rate falls.

The suite itself (simulated missions) is supplied by the caller through
:class:`MissionSuite`; Stage S0 uses the lockstep mock, Stage S1 uses PX4 SITL.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Protocol

import numpy as np
import numpy.typing as npt

from ...contracts.rules import RecoveryRule
from ...models import SubcorticalModels

__all__ = [
    "MissionSuite",
    "PromotionConfig",
    "PromotionDecision",
    "SuiteResult",
    "decide",
    "non_inferiority_bound",
]


@dataclass(frozen=True, slots=True, eq=False)
class SuiteResult:
    """Aggregate of a batch of missions.

    Attributes:
        success: per-mission success, ``(n,)`` bool; missions are paired across arms by index
            (same seed, same scenario).
        shield_rate: shield interventions per brainstem tick.
        false_recruitment: share of routine decisions that selected a consolidated primitive.
        wake_rate: cortical wakes (interrupts raised) per mission.
    """

    success: npt.NDArray[np.bool_]
    shield_rate: float
    false_recruitment: float
    wake_rate: float

    @property
    def success_rate(self) -> float:
        return float(np.mean(self.success)) if self.success.size else 0.0


class MissionSuite(Protocol):
    """Runs simulated missions with a given registry state."""

    def run(
        self,
        models: SubcorticalModels,
        rules: Sequence[RecoveryRule],
        *,
        seeds: Sequence[int],
        anomalies: bool,
    ) -> SuiteResult:
        """``anomalies`` selects held-out instances of the anomaly class instead of the
        regression missions."""
        ...


@dataclass(frozen=True, slots=True, kw_only=True)
class PromotionConfig:
    """Thresholds of the promotion gate.

    Attributes:
        delta_ni: non-inferiority margin on the success rate.
        alpha: one-sided level of the confidence bound.
        canary_seeds: seeds of the canary missions (a fraction of the full suite).
        anomaly_seeds: seeds of the held-out anomaly instances.
        rate_tolerance: slack on "does not increase" for the two rates (measurement noise).
        min_wake_drop: required fall of the wake rate on anomalies, absolute.
    """

    delta_ni: float = 0.05
    alpha: float = 0.05
    canary_seeds: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7)
    anomaly_seeds: tuple[int, ...] = (100, 101, 102, 103, 104, 105, 106, 107)
    rate_tolerance: float = 0.0
    min_wake_drop: float = 1e-9


def non_inferiority_bound(
    baseline: npt.NDArray[np.bool_], candidate: npt.NDArray[np.bool_], *, alpha: float
) -> float:
    """One-sided lower ``1 - alpha`` confidence bound on ``success(candidate) -
    success(baseline)``; paired by mission when both arms ran the same missions."""
    base = np.asarray(baseline, dtype=np.float64)
    cand = np.asarray(candidate, dtype=np.float64)
    if base.size == 0 or cand.size == 0:
        raise ValueError("both arms need at least one mission")
    z = NormalDist().inv_cdf(1.0 - alpha)
    if base.shape == cand.shape:
        diff = cand - base
        se = float(diff.std(ddof=1)) / math.sqrt(diff.size) if diff.size > 1 else math.inf
        return float(diff.mean()) - z * se
    p1, p0 = float(cand.mean()), float(base.mean())
    se = math.sqrt(p1 * (1 - p1) / cand.size + p0 * (1 - p0) / base.size)
    return p1 - p0 - z * se


@dataclass(frozen=True, slots=True)
class PromotionDecision:
    """Outcome of the gate with the evidence for each criterion."""

    promoted: bool
    non_inferior: bool
    rates_ok: bool
    wake_rate_falls: bool
    ni_bound: float
    detail: str


def decide(
    baseline: SuiteResult,
    candidate: SuiteResult,
    anomaly_baseline: SuiteResult,
    anomaly_candidate: SuiteResult,
    cfg: PromotionConfig | None = None,
) -> PromotionDecision:
    """Apply criteria (a)-(c)."""
    cfg = cfg if cfg is not None else PromotionConfig()
    bound = non_inferiority_bound(baseline.success, candidate.success, alpha=cfg.alpha)
    non_inferior = bound > -cfg.delta_ni
    rates_ok = (
        candidate.false_recruitment <= baseline.false_recruitment + cfg.rate_tolerance
        and candidate.shield_rate <= baseline.shield_rate + cfg.rate_tolerance
    )
    falls = anomaly_candidate.wake_rate <= anomaly_baseline.wake_rate - cfg.min_wake_drop
    detail = (
        f"(a) NI bound {bound:+.3f} vs -{cfg.delta_ni:.3f}; "
        f"(b) false recruitment {baseline.false_recruitment:.4f} -> "
        f"{candidate.false_recruitment:.4f}, shield rate {baseline.shield_rate:.4f} -> "
        f"{candidate.shield_rate:.4f}; "
        f"(c) wake rate on anomalies {anomaly_baseline.wake_rate:.3f} -> "
        f"{anomaly_candidate.wake_rate:.3f}"
    )
    return PromotionDecision(
        promoted=non_inferior and rates_ok and falls,
        non_inferior=non_inferior,
        rates_ok=rates_ok,
        wake_rate_falls=falls,
        ni_bound=bound,
        detail=detail,
    )
