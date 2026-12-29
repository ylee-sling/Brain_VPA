# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Statistics of the evaluation protocol (Section 4.1).

All comparisons are paired: every arm flies the same missions with the same seeds.

* Proportions get Wilson score intervals [81].
* Paired binary outcomes are compared with McNemar's test [80]. The exact form is the
  two-sided binomial test on the discordant pairs. The asymptotic form is the chi-square test
  with one degree of freedom, with or without Edwards' continuity correction.
* Paired continuous outcomes get the exact sign test: the same binomial test, on the signs of
  the paired differences, with ties dropped.
* The primary family of hypotheses is corrected with Holm's step-down procedure [82].
* AUROC (Mann-Whitney) and the per-arm sample size of Section 4.1 are included as well.

Only the standard library is used. Binomial tails are exact integer sums.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = [
    "CochranResult",
    "Interval",
    "McNemarResult",
    "PairedBinary",
    "PairedContinuous",
    "SignTestResult",
    "auroc",
    "binomial_two_sided_p",
    "chi2_sf",
    "chi2_sf_1df",
    "cochran_q",
    "holm_adjust",
    "mcnemar",
    "paired_binary",
    "paired_continuous",
    "sign_test",
    "two_proportion_sample_size",
    "wilson_interval",
]

_MAX_EXACT_N = 20_000


@dataclass(frozen=True, slots=True)
class Interval:
    """A proportion and its confidence interval, all in ``[0, 1]``."""

    estimate: float
    lower: float
    upper: float
    successes: int
    n: int
    confidence: float


def _z(confidence: float) -> float:
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie in (0, 1)")
    return NormalDist().inv_cdf(0.5 + confidence / 2.0)


def wilson_interval(successes: int, n: int, *, confidence: float = 0.95) -> Interval:
    """Wilson score interval for ``successes`` out of ``n`` trials.

    ``n = 0`` gives the uninformative interval ``[0, 1]`` with estimate ``nan``.
    """
    if n < 0 or not 0 <= successes <= n:
        raise ValueError("need 0 <= successes <= n")
    if n == 0:
        return Interval(math.nan, 0.0, 1.0, 0, 0, confidence)
    z = _z(confidence)
    p = successes / n
    z2n = z * z / n
    denominator = 1.0 + z2n
    centre = (p + z2n / 2.0) / denominator
    half = z / denominator * math.sqrt(p * (1.0 - p) / n + z2n / (4.0 * n))
    lower = 0.0 if successes == 0 else max(0.0, centre - half)
    upper = 1.0 if successes == n else min(1.0, centre + half)
    return Interval(p, lower, upper, successes, n, confidence)


def binomial_two_sided_p(k: int, n: int) -> float:
    """Exact two-sided p-value of ``k`` successes in ``n`` fair coin flips:
    ``min(1, 2 P(X <= min(k, n - k)))`` with ``X ~ Bin(n, 1/2)``."""
    if n < 0 or not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n")
    if n == 0:
        return 1.0
    if n > _MAX_EXACT_N:
        raise ValueError(f"exact test limited to n <= {_MAX_EXACT_N}; use the asymptotic form")
    m = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(m + 1))
    return min(1.0, float(2 * tail / 2**n))


def chi2_sf_1df(statistic: float) -> float:
    """Survival function of the chi-square distribution with one degree of freedom."""
    if statistic < 0.0 or math.isnan(statistic):
        raise ValueError("a chi-square statistic is non-negative")
    return math.erfc(math.sqrt(statistic / 2.0))


def chi2_sf(statistic: float, df: int) -> float:
    """Survival function of the chi-square distribution with ``df`` (a positive integer)
    degrees of freedom, in closed form. With ``h = x / 2``: for even ``df``,
    ``exp(-h) sum_{i < df/2} h^i / i!``; for odd ``df``,
    ``erfc(sqrt(h)) + exp(-h) sum_{i=1}^{(df-1)/2} h^(i - 1/2) / Gamma(i + 1/2)``."""
    if df < 1:
        raise ValueError("degrees of freedom must be a positive integer")
    if statistic < 0.0 or math.isnan(statistic):
        raise ValueError("a chi-square statistic is non-negative")
    half = statistic / 2.0
    if df % 2 == 0:
        term = total = 1.0
        for i in range(1, df // 2):
            term *= half / i
            total += term
        return min(1.0, math.exp(-half) * total)
    total = math.erfc(math.sqrt(half))
    term = math.sqrt(half) / math.gamma(1.5)
    for i in range(1, (df - 1) // 2 + 1):
        if i > 1:
            term *= half / (i - 0.5)
        total += math.exp(-half) * term
    return min(1.0, total)


@dataclass(frozen=True, slots=True)
class CochranResult:
    """Cochran's Q test (:func:`cochran_q`): ``n`` blocks, ``k`` treatments, the statistic, its
    degrees of freedom ``k - 1`` and the asymptotic p-value."""

    n: int
    k: int
    q: float
    df: int
    p_value: float


def cochran_q(table: Sequence[Sequence[bool]] | npt.NDArray[Any]) -> CochranResult:
    """Cochran's Q test that ``k`` paired binary outcomes share one success rate: ``table``
    ``(n, k)`` bool, a row per block (a world) and a column per treatment (a seed).
    ``Q = (k - 1) (k sum_j C_j^2 - N^2) / (k N - sum_i R_i^2)`` with column totals ``C_j``,
    row totals ``R_i`` and ``N`` successes, against chi-square with ``k - 1`` degrees of
    freedom. Rows that agree throughout carry no information; with none left Q is 0 and the
    p-value 1. For ``k = 2`` it is McNemar's statistic without the continuity correction."""
    x = np.asarray(table, dtype=np.bool_)
    if x.ndim != 2 or x.shape[1] < 2:
        raise ValueError("Cochran's Q needs a (blocks, treatments >= 2) table")
    n, k = (int(v) for v in x.shape)
    columns = x.sum(axis=0).astype(np.int64)
    rows = x.sum(axis=1).astype(np.int64)
    total = int(rows.sum())
    denominator = k * total - int((rows**2).sum())
    if denominator == 0:
        return CochranResult(n, k, 0.0, k - 1, 1.0)
    q = (k - 1) * (k * int((columns**2).sum()) - total**2) / denominator
    q = max(float(q), 0.0)
    return CochranResult(n, k, q, k - 1, chi2_sf(q, k - 1))


@dataclass(frozen=True, slots=True)
class McNemarResult:
    """McNemar's test on discordant pairs ``b`` (only A succeeded) and ``c`` (only B).

    Attributes:
        p_exact: two-sided exact binomial p-value.
        statistic, p_asymptotic: chi-square statistic and p-value (1 df).
        corrected: whether Edwards' continuity correction was applied to the asymptotic form.
    """

    b: int
    c: int
    p_exact: float
    statistic: float
    p_asymptotic: float
    corrected: bool


def mcnemar(b: int, c: int, *, correction: bool = True) -> McNemarResult:
    """McNemar's test for the discordant counts ``b`` and ``c`` of a paired 2x2 table."""
    if b < 0 or c < 0:
        raise ValueError("discordant counts are non-negative")
    n = b + c
    if n == 0:
        return McNemarResult(b, c, 1.0, 0.0, 1.0, correction)
    diff = abs(b - c) - (1.0 if correction else 0.0)
    statistic = max(diff, 0.0) ** 2 / n
    return McNemarResult(
        b, c, binomial_two_sided_p(b, n), statistic, chi2_sf_1df(statistic), correction
    )


@dataclass(frozen=True, slots=True)
class SignTestResult:
    """Exact sign test of paired differences ``x - y`` (ties dropped)."""

    positive: int
    negative: int
    ties: int
    p_exact: float


def sign_test(
    x: Sequence[float] | npt.NDArray[Any], y: Sequence[float] | npt.NDArray[Any]
) -> SignTestResult:
    """Exact two-sided sign test for paired samples; pairs with a NaN are dropped."""
    a, b = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("paired samples must be one-dimensional and of equal length")
    keep = ~(np.isnan(a) | np.isnan(b))
    d = a[keep] - b[keep]
    positive, negative = int((d > 0).sum()), int((d < 0).sum())
    ties = int(d.shape[0]) - positive - negative
    return SignTestResult(
        positive, negative, ties, binomial_two_sided_p(positive, positive + negative)
    )


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the input order.

    With ``p_(1) <= ... <= p_(m)``, ``p~_(i) = max_{j <= i} min(1, (m - j + 1) p_(j))``.
    Rejecting every hypothesis with ``p~ <= alpha`` controls the family-wise error at
    ``alpha``. NaN entries are not tested: they are left out of ``m`` and returned as NaN.
    """
    values = [float(p) for p in p_values]
    if any(not math.isnan(p) and not 0.0 <= p <= 1.0 for p in values):
        raise ValueError("p-values lie in [0, 1]")
    tested = sorted((p, i) for i, p in enumerate(values) if not math.isnan(p))
    m = len(tested)
    adjusted = [math.nan] * len(values)
    running = 0.0
    for rank, (p, index) in enumerate(tested):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[index] = running
    return adjusted


def auroc(
    scores: Sequence[float] | npt.NDArray[Any], labels: Sequence[bool] | npt.NDArray[Any]
) -> float:
    """Area under the ROC curve, ``P(score_pos > score_neg) + P(=) / 2``; ``nan`` when a
    class is empty. Ties get average ranks (Mann-Whitney)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.bool_)
    if s.shape != y.shape or s.ndim != 1:
        raise ValueError("scores and labels must be one-dimensional and of equal length")
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return math.nan
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(s.shape[0], dtype=np.float64)
    sorted_scores = s[order]
    start = 0
    while start < s.shape[0]:
        stop = start
        while stop + 1 < s.shape[0] and sorted_scores[stop + 1] == sorted_scores[start]:
            stop += 1
        ranks[order[start : stop + 1]] = (start + stop) / 2.0 + 1.0
        start = stop + 1
    u = float(ranks[y].sum()) - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def two_proportion_sample_size(
    p1: float, p2: float, *, alpha: float = 0.05, power: float = 0.8
) -> int:
    """Per-arm size of two independent samples that detects ``p1 -> p2`` with a two-sided
    test at ``alpha`` and the given power (normal approximation, pooled variance under H0).

    Section 4.1: a 15-point gain over 52.2% at 80% power and two-sided 0.05 needs 167
    missions per arm.
    """
    if not (0.0 < p1 < 1.0 and 0.0 < p2 < 1.0) or p1 == p2:
        raise ValueError("need two different proportions in (0, 1)")
    normal = NormalDist()
    z_a = normal.inv_cdf(1.0 - alpha / 2.0)
    z_b = normal.inv_cdf(power)
    p_bar = (p1 + p2) / 2.0
    root = z_a * math.sqrt(2.0 * p_bar * (1.0 - p_bar)) + z_b * math.sqrt(
        p1 * (1.0 - p1) + p2 * (1.0 - p2)
    )
    return math.ceil(root * root / (p2 - p1) ** 2)


@dataclass(frozen=True, slots=True)
class PairedBinary:
    """Paired comparison of a binary outcome between arm A and arm B on the same missions.

    Attributes:
        n: number of pairs.
        a, b: Wilson intervals of the two arms.
        both, neither: concordant counts.
        a_only, b_only: discordant counts (outcome true for A only, for B only).
        test: McNemar's test on ``(a_only, b_only)``.
        difference: ``rate(A) - rate(B)``.
    """

    n: int
    a: Interval
    b: Interval
    both: int
    neither: int
    a_only: int
    b_only: int
    test: McNemarResult
    difference: float


def paired_binary(
    a: Sequence[bool] | npt.NDArray[Any],
    b: Sequence[bool] | npt.NDArray[Any],
    *,
    confidence: float = 0.95,
    correction: bool = True,
) -> PairedBinary:
    """Paired 2x2 summary, Wilson intervals and McNemar's test for outcomes ``a`` and ``b``."""
    x = np.asarray(a, dtype=np.bool_)
    y = np.asarray(b, dtype=np.bool_)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("paired outcomes must be one-dimensional and of equal length")
    n = int(x.shape[0])
    both = int((x & y).sum())
    neither = int((~x & ~y).sum())
    a_only = int((x & ~y).sum())
    b_only = int((~x & y).sum())
    test = mcnemar(a_only, b_only, correction=correction)
    difference = (a_only - b_only) / n if n else math.nan
    return PairedBinary(
        n,
        wilson_interval(int(x.sum()), n, confidence=confidence),
        wilson_interval(int(y.sum()), n, confidence=confidence),
        both,
        neither,
        a_only,
        b_only,
        test,
        difference,
    )


@dataclass(frozen=True, slots=True)
class PairedContinuous:
    """Paired comparison of a continuous outcome (differences ``A - B``, NaN pairs dropped)."""

    n: int
    mean_a: float
    mean_b: float
    mean_difference: float
    median_difference: float
    sd_difference: float
    test: SignTestResult


def paired_continuous(
    a: Sequence[float] | npt.NDArray[Any], b: Sequence[float] | npt.NDArray[Any]
) -> PairedContinuous:
    """Descriptive paired differences and the exact sign test."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    test = sign_test(x, y)
    keep = ~(np.isnan(x) | np.isnan(y))
    x, y = x[keep], y[keep]
    n = int(x.shape[0])
    if n == 0:
        return PairedContinuous(0, math.nan, math.nan, math.nan, math.nan, math.nan, test)
    d = x - y
    sd = float(d.std(ddof=1)) if n > 1 else math.nan
    return PairedContinuous(
        n, float(x.mean()), float(y.mean()), float(d.mean()), float(np.median(d)), sd, test
    )
