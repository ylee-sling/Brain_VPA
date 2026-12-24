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

The same flights calibrate two more thresholds (Milestone 13):

* ``tau`` of the milestone gate (Lemma 1) on the run-time goal route: the goals the cortex
  composed (``P_down``, its support fallback, or the oracle with ``--goal oracle``) and the
  gate's latent distance ``||z_t - z_g^(m)||`` at every decision with a milestone. The decisions
  farther than ``tolerance_m`` from their milestone's waypoint are the states outside the
  physical tolerance ball; ``tau`` is the ``k``-th smallest of their ``n`` distances with
  ``k = floor(eps (n + 1))``, so a new exchangeable such decision passes the latent term with
  probability at most ``k / (n + 1) <= eps`` (the certified false-pass level, per decision).
  The arrival power is the share of decisions at arrival whose distance is below ``tau``: how
  often the latent term holds where the milestone is reached. Arrival is the pose test since
  Milestone 14 (the geometric gate's precondition: the waypoint within ``arrival_m`` along
  both horizontal body axes and its yaw within the yaw tolerance), so that a goal view
  rendered at the waypoint's yaw is compared with views that face it; the tolerance ball of the
  false passes stays a distance.
  The geometric gate of the flights moves the pointer, so ``tau`` does not shape its own data.
  A flight asks the gate hundreds of times per milestone, and the gate fires after ``n_dw``
  consecutive passes, so a per-decision level says little about a milestone: the same order
  statistic is also taken over milestone segments (one per milestone of a packet), of each
  segment's smallest maximum over ``n_dw`` consecutive distances that end outside the ball.
  A new exchangeable segment then fires falsely with probability at most ``segment_k /
  (segments + 1) <= eps``. ``tau`` is the smaller of the two thresholds, so both hold.
* ``kappa_stale`` of Eq. (37): ``D_stale`` of every goal packet the D-bus judged is a draw of
  the staleness of an in-distribution plan; ``kappa_stale`` is the ``ceil((n + 1)(1 - alpha))``-th
  smallest of the ``n`` draws, so the D-bus refuses a plan of an exchangeable flight as stale
  with probability at most ``1 - rank / (n + 1) <= alpha``. The draws include plans made in
  motion, so the bound says nothing about what Eq. (37) still refuses: the calibration holds
  ``kappa_stale`` against ``D_stale`` between frames of different held-out worlds
  (``brain-vpa-calibrate``'s ``stale_reference``). At or above their 5 % quantile a stale
  snapshot is no longer distinguishable from another world's, and the value is reported but
  not written (``force_kappa_stale`` writes it).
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
from ..basal_ganglia.milestone_fsm import conformal_threshold
from ..config import StackConfig
from ..embodiments.rendering import RENDERER_VERSION
from ..training.calibrate import conformal_minimum
from .registry import ARRIVAL_M
from .report import inference_tally
from .runner import EvalConfig, run_paired

__all__ = [
    "ARRIVAL_M",
    "DEFAULT_FLIGHTS",
    "DEFAULT_SEED_BASE",
    "SHADOW_ARM",
    "TOLERANCE_M",
    "GateCalibration",
    "StaleCalibration",
    "WakeCalibration",
    "calibrate_wake",
    "debounced_minima",
    "gate_threshold",
    "stale_threshold",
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
#: Physical tolerance ball of Lemma 1 [m]: farther from the waypoint, a milestone must not pass.
TOLERANCE_M = 1.0


@dataclass(frozen=True, slots=True, eq=False)
class GateCalibration:
    """``tau`` of the milestone gate from held-out flights (module docstring).

    Attributes:
        tau: the calibrated threshold, ``min(tau_decision, tau_segment)``, or ``None`` when
            no positive one follows (too few decisions or segments, or a distance of zero).
        eps: target false-pass level of both certificates.
        k, n, level: per decision (Lemma 1): the order statistic, the decisions outside the
            ball and the certified level ``k / (n + 1)``; tau_decision: that threshold.
        n_dw: the gate's debounce [decisions].
        segment_k, segments, segment_level: per milestone segment: the order statistic, the
            segments flown and the certified level ``segment_k / (segments + 1)`` of a
            debounced false pass; tau_segment: that threshold.
        decision_pass_rate: share of decisions outside the ball below ``tau``.
        tolerance_m, arrival_m: radii of the ball and of arrival [m].
        arrival_yaw_rad: yaw tolerance of the pose test that defines arrival [rad] (``None``:
            arrival is ``offsets <= arrival_m``, the definition before Milestone 14).
        arrivals, arrival_power: decisions at arrival and the share of them whose distance is
            below ``tau``.
        arrival_segments, segment_arrival_power: segments with ``n_dw`` consecutive decisions
            ending at an arrival, and the share of them in which the debounced latent term
            holds there.
        route: the goal route the flights composed (``projected`` or ``oracle``).
        tau_before: the threshold the calibration directory held before (filled in by
            :func:`write_wake_calibration`).
        quantiles: of the distances outside the ball and at arrival.
        warnings: why no threshold was written.
    """

    tau: float | None
    eps: float
    k: int
    n: int
    level: float
    tolerance_m: float
    arrival_m: float
    arrivals: int
    arrival_power: float
    route: str
    tau_before: float | None = None
    quantiles: dict[str, dict[str, float]] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    tau_decision: float | None = None
    n_dw: int = 1
    segments: int = 0
    segment_k: int = 0
    segment_level: float = math.nan
    tau_segment: float | None = None
    decision_pass_rate: float = math.nan
    arrival_segments: int = 0
    segment_arrival_power: float = math.nan
    arrival_yaw_rad: float | None = None

    def summary(self) -> dict[str, Any]:
        """The ``gate`` block of ``summary.json`` (``None`` for undefined values)."""
        return {
            "tau": self.tau,
            "eps": self.eps,
            "n_dw": self.n_dw,
            "segments": self.segments,
            "segment_k": self.segment_k,
            "segment_level": _finite(self.segment_level),
            "tau_segment": self.tau_segment,
            "k": self.k,
            "decisions_outside": self.n,
            "level": _finite(self.level),
            "tau_decision": self.tau_decision,
            "decision_pass_rate": _finite(self.decision_pass_rate),
            "tolerance_m": self.tolerance_m,
            "arrival_m": self.arrival_m,
            "arrival_yaw_deg": (
                None if self.arrival_yaw_rad is None else math.degrees(self.arrival_yaw_rad)
            ),
            "decisions_at_arrival": self.arrivals,
            "arrival_power": _finite(self.arrival_power),
            "arrival_segments": self.arrival_segments,
            "segment_arrival_power": _finite(self.segment_arrival_power),
            "route": self.route,
            "tau_before": self.tau_before,
            "quantiles": self.quantiles,
            "warnings": list(self.warnings),
        }


def _finite(value: float) -> float | None:
    """``value``, or ``None`` when it is not finite (JSON has no NaN)."""
    return value if math.isfinite(value) else None


def debounced_minima(
    scores: npt.ArrayLike, ends: npt.ArrayLike, segments: npt.ArrayLike, n_dw: int
) -> F64:
    """Per segment, the smallest maximum of ``n_dw`` consecutive ``scores`` over the windows
    that end at a decision where ``ends`` holds (``+inf`` without such a window): the gate's
    debounced latent term passes there at a threshold ``tau`` iff the minimum is below
    ``tau``. ``segments`` numbers consecutive runs of decisions (one entry per decision)."""
    score = np.asarray(scores, dtype=np.float64).reshape(-1)
    end = np.asarray(ends, dtype=np.bool_).reshape(-1)
    segment = np.asarray(segments).reshape(-1)
    if not score.shape == end.shape == segment.shape:
        raise ValueError("one end flag and one segment per score")
    if n_dw < 1:
        raise ValueError("n_dw must be >= 1")
    if not score.size:
        return np.zeros(0, dtype=np.float64)
    starts = np.flatnonzero(np.concatenate([[True], segment[1:] != segment[:-1]]))
    stops = np.append(starts[1:], score.shape[0])
    out = np.full(starts.shape[0], np.inf, dtype=np.float64)
    for index, (a, b) in enumerate(zip(starts, stops, strict=True)):
        if b - a < n_dw:
            continue
        window = np.lib.stride_tricks.sliding_window_view(score[a:b], n_dw).max(axis=1)
        valid = end[a + n_dw - 1 : b]
        if valid.any():
            out[index] = float(window[valid].min())
    return out


def gate_threshold(
    scores: npt.ArrayLike,
    offsets: npt.ArrayLike,
    *,
    segments: npt.ArrayLike | None = None,
    n_dw: int = 1,
    eps: float = 0.05,
    tolerance_m: float = TOLERANCE_M,
    arrival_m: float = ARRIVAL_M,
    route: str = "projected",
    tau_before: float | None = None,
    arrived: npt.ArrayLike | None = None,
    arrival_yaw_rad: float | None = None,
) -> GateCalibration:
    """``tau`` from per-decision latent distances ``scores``, horizontal distances to the
    waypoint ``offsets`` [m] and milestone ``segments`` (module docstring).

    ``arrived`` marks the decisions at arrival, the pose test with radius ``arrival_m`` and yaw
    tolerance ``arrival_yaw_rad`` (:func:`~brain_vpa.eval.missions.pose_test`, recorded per
    flight as ``EpisodeMetrics.goal_arrived``); without it, arrival is ``offsets <=
    arrival_m``. It sets only the arrival power: ``tau`` comes from the draws outside the ball.

    Two split-conformal certificates at level ``eps``, both over draws outside the tolerance
    ball: per decision (Lemma 1: the ``k``-th smallest distance, ``k = floor(eps (n + 1))``)
    and per milestone segment (the same order statistic over the segments' debounced minima,
    :func:`debounced_minima` with windows ending outside the ball). ``tau`` is the smaller
    threshold, so both hold. Without ``segments`` only the per-decision certificate is made.
    """
    if not 0.0 < eps < 1.0 or not 0.0 < arrival_m <= tolerance_m:
        raise ValueError("need 0 < eps < 1 and 0 < arrival_m <= tolerance_m")
    score = np.asarray(scores, dtype=np.float64).reshape(-1)
    offset = np.asarray(offsets, dtype=np.float64).reshape(-1)
    if score.shape != offset.shape:
        raise ValueError("one waypoint distance per latent distance")
    segment = (
        np.arange(score.shape[0], dtype=np.int64)
        if segments is None
        else np.asarray(segments, dtype=np.int64).reshape(-1)
    )
    if segment.shape != score.shape:
        raise ValueError("one segment per latent distance")
    at_arrival = (
        offset <= arrival_m if arrived is None else np.asarray(arrived, dtype=np.bool_).reshape(-1)
    )
    if at_arrival.shape != score.shape:
        raise ValueError("one arrival flag per latent distance")
    if arrived is not None and bool(np.any(at_arrival & (offset > tolerance_m))):
        raise ValueError("a decision at arrival lies outside the tolerance ball")
    debounce = 1 if segments is None else n_dw
    outside = np.sort(score[offset > tolerance_m])
    arrival = score[at_arrival]
    n = int(outside.shape[0])
    k = math.floor(eps * (n + 1) + 1e-12)
    warnings: list[str] = []
    tau_decision: float | None = None
    try:
        tau_decision = conformal_threshold(outside, eps)
    except ValueError:
        warnings.append(
            f"tau: {n} decisions outside the {tolerance_m:g} m ball, fewer than the "
            f"{math.ceil(1.0 / eps) - 1} eps = {eps} needs; no threshold written"
        )
    # Per segment: a debounced pass outside the ball, at most segment_level of the time.
    n_segments = segment_k = 0
    tau_segment: float | None = None
    if segments is not None:
        minima = np.sort(debounced_minima(score, offset > tolerance_m, segment, debounce))
        n_segments = int(minima.shape[0])
        segment_k = math.floor(eps * (n_segments + 1) + 1e-12)
        if segment_k >= 1:
            # +inf: fewer than segment_k segments could pass outside at any threshold.
            tau_segment = float(minima[segment_k - 1])
        else:
            warnings.append(
                f"tau: {n_segments} milestone segments, fewer than the "
                f"{math.ceil(1.0 / eps) - 1} eps = {eps} needs to certify a debounced false "
                "pass"
            )
    candidates = [t for t in (tau_decision, tau_segment) if t is not None and math.isfinite(t)]
    tau = min(candidates) if candidates and tau_decision is not None else None
    if tau is not None and not tau > 0.0:
        warnings.append(
            "tau: the latent distance that bounds the false passes is zero (frames identical "
            "to their goal); no threshold written"
        )
        tau = None
    # The gate holds strictly below tau (M1), as Lemma 1 assumes.
    power = float(np.mean(arrival < tau)) if tau is not None and arrival.size else math.nan
    reached = (
        debounced_minima(score, at_arrival, segment, debounce)
        if segments is not None
        else np.zeros(0, dtype=np.float64)
    )
    reached = reached[np.isfinite(reached)]
    segment_power = float(np.mean(reached < tau)) if tau is not None and reached.size else math.nan

    def quantiles(values: F64) -> dict[str, float]:
        return {q: float(np.quantile(values, float(q))) for q in ("0.05", "0.5", "0.95")}

    return GateCalibration(
        tau=tau,
        eps=eps,
        k=k,
        n=n,
        level=k / (n + 1) if k >= 1 else math.nan,
        tolerance_m=tolerance_m,
        arrival_m=arrival_m,
        arrivals=int(arrival.shape[0]),
        arrival_power=power,
        route=route,
        tau_before=tau_before,
        quantiles={
            name: quantiles(values)
            for name, values in (("outside", outside), ("arrival", arrival))
            if values.size
        },
        warnings=tuple(warnings),
        tau_decision=tau_decision,
        n_dw=debounce,
        segments=n_segments,
        segment_k=segment_k,
        segment_level=segment_k / (n_segments + 1) if segment_k >= 1 else math.nan,
        tau_segment=tau_segment if tau_segment is None or math.isfinite(tau_segment) else None,
        decision_pass_rate=float(np.mean(outside < tau)) if tau is not None and n else math.nan,
        arrival_segments=int(reached.shape[0]),
        segment_arrival_power=segment_power,
        arrival_yaw_rad=None if arrived is None else arrival_yaw_rad,
    )


@dataclass(frozen=True, slots=True, eq=False)
class StaleCalibration:
    """``kappa_stale`` from held-out flights (module docstring).

    Attributes:
        kappa: the calibrated threshold (``None`` with fewer judged packets than ``alpha``
            needs: the calibration keeps its value).
        alpha: target refusal level; n, rank, level: the draws, the order statistic and the
            certified level ``1 - rank / (n + 1)`` (with too few draws, that of their
            largest, ``1 / (n + 1)``, which is not written).
        kappa_before: the threshold the flights ran with; refused_before, refused_after: the
            draws above it and above ``kappa``.
        quantiles: of the draws.
        warnings: too few draws for ``alpha``; a ``kappa`` that admits unrelated places.
        unrelated: quantiles of ``D_stale`` between held-out worlds (``stale_reference``);
            admits_unrelated: ``kappa`` reaches their 5 % quantile; written: ``kappa`` went
            into ``calibration.yaml`` (filled in by :func:`write_wake_calibration`).
    """

    kappa: float | None
    alpha: float
    n: int
    rank: int
    level: float
    kappa_before: float
    refused_before: int
    refused_after: int
    quantiles: dict[str, float] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    unrelated: dict[str, float] = field(default_factory=dict)
    admits_unrelated: bool = False
    written: bool = True

    def summary(self) -> dict[str, Any]:
        """The ``stale`` block of ``summary.json``."""
        return {
            "kappa_stale": self.kappa,
            "alpha": self.alpha,
            "packets": self.n,
            "rank": self.rank,
            "level": _finite(self.level),
            "kappa_stale_before": self.kappa_before,
            "refused_before": self.refused_before,
            "refused_after": self.refused_after,
            "quantiles": self.quantiles,
            "unrelated": self.unrelated,
            "admits_unrelated": self.admits_unrelated,
            "written": self.written and self.kappa is not None,
            "warnings": list(self.warnings),
        }

    def against(self, reference: dict[str, Any] | None, *, force: bool = False) -> StaleCalibration:
        """This calibration held against ``stale_reference`` of ``brain-vpa-calibrate``. When
        ``kappa`` reaches the 5 % quantile of ``D_stale`` between held-out worlds, Eq. (37)
        would admit one in twenty snapshots of another world: the calibration says so and is
        not written (``admits_unrelated``), unless ``force``."""
        if not reference or self.kappa is None:
            return self
        quantiles = {str(q): float(v) for q, v in dict(reference["unrelated_quantiles"]).items()}
        warnings = list(self.warnings)
        floor = quantiles.get("0.05")
        admits = floor is not None and self.kappa >= floor
        if admits:
            warnings.append(
                f"kappa_stale = {self.kappa:.4g} reaches the 5 % quantile of D_stale between "
                f"held-out worlds ({floor:.4g}): Eq. (37) would no longer tell a stale snapshot "
                "from another world's. "
                + (
                    "Written as asked (--force-kappa-stale)."
                    if force
                    else f"Not written: kappa_stale stays {self.kappa_before:g} "
                    "(--force-kappa-stale writes it)."
                )
            )
        return dataclasses.replace(
            self,
            unrelated=quantiles,
            warnings=tuple(warnings),
            admits_unrelated=admits,
            written=self.kappa is not None and (force or not admits),
        )


def stale_threshold(
    d_stale: npt.ArrayLike, *, alpha: float = 0.05, kappa_before: float
) -> StaleCalibration:
    """Split-conformal ``kappa_stale`` from ``D_stale`` of judged packets (module docstring)."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    values = np.sort(np.asarray(d_stale, dtype=np.float64).reshape(-1))
    n = int(values.shape[0])
    warnings: list[str] = []
    if n == 0:
        return StaleCalibration(
            None, alpha, 0, 0, math.nan, kappa_before, 0, 0, {}, ("kappa_stale: no judged packet",)
        )
    rank = math.ceil((n + 1) * (1.0 - alpha))
    kappa: float | None = None
    if rank > n:
        # Their largest draw would bound the refusals by 1/(n+1) only, and a handful of
        # packets judged at rest would refuse every plan made in motion: keep the old value.
        rank = n
        warnings.append(
            f"kappa_stale: {n} judged packets bound the stale refusals by 1/(n+1) = "
            f"{1.0 / (n + 1):.3f} at best, above alpha = {alpha}; no threshold written "
            f"(kappa_stale stays {kappa_before:g}). Judge at least {conformal_minimum(alpha)} "
            "packets (more flights)."
        )
    else:
        # The D-bus refuses above kappa (D_stale <= kappa passes, Eq. 37) and compares
        # squares: a relative margin of 1e-9 keeps the order statistic itself admitted
        # whatever the rounding, and only shrinks the refusal region the level bounds.
        kappa = max(float(values[rank - 1]) * (1.0 + 1e-9), 1e-6)
    level = 1.0 - rank / (n + 1)
    return StaleCalibration(
        kappa=kappa,
        alpha=alpha,
        n=n,
        rank=rank,
        level=level,
        kappa_before=kappa_before,
        refused_before=int((values > kappa_before).sum()),
        refused_after=int((values > (kappa_before if kappa is None else kappa)).sum()),
        quantiles={q: float(np.quantile(values, float(q))) for q in ("0.5", "0.9", "0.99", "1.0")},
        warnings=tuple(warnings),
    )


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
        gate, stale: ``tau`` and ``kappa_stale`` from the same flights (Milestone 13), or
            ``None`` when not asked for.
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
    gate: GateCalibration | None = None
    stale: StaleCalibration | None = None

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
    tau_eps: float | None = 0.05,
    tolerance_m: float = TOLERANCE_M,
    arrival_m: float = ARRIVAL_M,
    stale_alpha: float | None = 0.05,
) -> WakeCalibration:
    """Fly ``cfg.episodes`` missions of ``cfg`` (its split and seeds) with the LC-NE gate
    recording only, and calibrate ``theta_0`` from their statistics, ``tau`` (``tau_eps``) and
    ``kappa_stale`` (``stale_alpha``) from their decisions and judged packets (``None`` skips
    either).

    ``cfg`` is an evaluation configuration (policy, checkpoint, calibration, bootstrap gate,
    stop-then-snapshot, goal route); its arms are replaced by :data:`SHADOW_ARM`.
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
    flat = result.stack[SHADOW_ARM]
    execution = dict(result.execution)
    flights = [e for e in episodes if e.plant == "px4_gazebo"]
    if flights:  # where the flights' models ran (Milestone 14, E0), as in the evaluations
        execution["flights_inference"] = inference_tally(
            [
                ((e.real_time.get("timing") or {}).get("process") or {}).get("inference")
                for e in flights
            ]
        )
    gate = None
    if tau_eps is not None:
        # Segment numbers are per flight: offset them so that no two flights share one.
        offsets = np.cumsum([0] + [int(e.goal_segments.max(initial=-1)) + 1 for e in episodes])
        gate = gate_threshold(
            np.concatenate([e.goal_scores for e in episodes]),
            np.concatenate([e.goal_offsets for e in episodes]),
            segments=np.concatenate(
                [e.goal_segments + o for e, o in zip(episodes, offsets, strict=False)]
            ),
            n_dw=int(flat["fast.n_dw"]),
            eps=tau_eps,
            tolerance_m=tolerance_m,
            arrival_m=arrival_m,
            route=str(dict(cfg.runtime).get("goal", "projected")),
            arrived=(
                np.concatenate([e.goal_arrived for e in episodes])
                if arrival_m == ARRIVAL_M
                else None
            ),
            arrival_yaw_rad=cfg.base_runtime().precondition_yaw_rad,
        )
    stale = None
    if stale_alpha is not None:
        stale = stale_threshold(
            np.concatenate([e.stale_checks for e in episodes]),
            alpha=stale_alpha,
            kappa_before=float(flat["bus.kappa_stale"]),
        )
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
        execution=execution,
        warnings=tuple(warnings),
        renderer=cfg.scenario.renderer,
        gate=gate,
        stale=stale,
    )


def write_wake_calibration(
    directory: str | Path, wake: WakeCalibration, *, force_kappa_stale: bool = False
) -> dict[str, Any]:
    """Add the calibration to a directory written by ``brain-vpa-calibrate``: ``lcne.theta0`` in
    ``calibration.yaml`` (other keys kept), the statistics in ``calibration.npz`` (if present)
    and a ``wake`` block in ``summary.json``; with the flights' ``tau`` and ``kappa_stale``,
    ``fast.gate_threshold`` and ``bus.kappa_stale`` (when certified) and the ``gate`` and
    ``stale`` blocks (``kappa_stale`` held against the calibration's ``stale_reference`` and
    not written when it would admit unrelated places, unless ``force_kappa_stale``). Returns
    the ``wake`` block."""
    root = Path(directory)
    yaml_path = root / CALIBRATION_YAML
    if not yaml_path.is_file():
        raise FileNotFoundError(f"no {CALIBRATION_YAML} in {root}: run brain-vpa-calibrate first")
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{yaml_path}: expected a mapping of configuration sections")
    data["lcne"] = {**dict(data.get("lcne") or {}), "theta0": float(wake.theta0)}
    gate = wake.gate
    summary_path = root / "summary.json"
    summary: dict[str, Any] = {}
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    stale = (
        wake.stale.against(summary.get("stale_reference"), force=force_kappa_stale)
        if wake.stale
        else None
    )
    if gate is not None:
        previous = dict(data.get("fast") or {}).get("gate_threshold")
        gate = dataclasses.replace(gate, tau_before=None if previous is None else float(previous))
    if wake.gate is not None and wake.gate.tau is not None:
        data["fast"] = {**dict(data.get("fast") or {}), "gate_threshold": float(wake.gate.tau)}
    if stale is not None and stale.kappa is not None and stale.written:
        data["bus"] = {**dict(data.get("bus") or {}), "kappa_stale": float(stale.kappa)}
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
    summary["wake"] = block
    if gate is not None:
        summary["gate"] = gate.summary()
    if stale is not None:
        summary["stale"] = stale.summary()
    # A calibration that recorded no renderer now has one: the flights' (a recorded one
    # already matches it; the flights refuse another).
    if summary.get("renderer") is None:
        summary["renderer"] = wake.renderer
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return block
