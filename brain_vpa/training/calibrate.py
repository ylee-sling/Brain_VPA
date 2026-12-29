# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Calibration and readiness tools (run after training, before any closed-loop test).

* ``identify_delay``: fits the dead time ``T_dead`` and the first-order lag ``T_lag`` of the
  velocity loop from a logged command and response (remedy S2; inputs of Proposition 4).
* split-conformal gate threshold ``tau`` (Lemma 1) from held-out episodes; a threshold that
  is not positive (held-out frames identical to their milestone frame) is left out with a
  warning, so the stack keeps its variance-scaled default ``tau*``;
* dispersion thresholds ``sigma_lo`` and ``sigma_crit`` as quantiles of the statistic the
  amygdala compares: the filtered dispersion of Eq. (5), replayed over whole held-out
  episodes from zero as in a mission, standstill and hold decisions included. The release
  rate ``alpha_sigma`` is written with them;
* the sustain of the UNCERTAINTY cause per flight (Milestone 13; written as ``fast.sustain``
  by default since Milestone 14, ``--no-apply-uncertainty-sustain`` reports it only): the cause
  is "sustained ``sigma_bar >= sigma_crit``", and a flight raises it exactly when its longest
  run of such decisions reaches ``fast.sustain``, so the split-conformal quantile of the
  held-out episodes' longest runs bounds the share of in-distribution flights that raise it.
  The value written is clamped to ``UNCERTAINTY_SUSTAIN_RANGE`` (5 to 25 decisions), with a
  warning when clamped. ``sigma_crit`` stays the per-decision quantile (S3, Lemma 1), which also
  sets the brake-and-hold of Eq. (5);
* k-NN bank for the latent support test (G1). With a ``P_down`` in the checkpoint (Milestone
  13) its scale is split conformal for ``P_down``'s goals: the held-out episodes are split
  into bank episodes, whose frames form the bank, and calibration episodes, whose frames
  with a milestone are snapshots for ``P_down``; the scale is the ``ceil((n + 1)(1 - eps))``-th
  smallest k-NN distance of those ``n`` goals, so the composer replaces a goal of an
  exchangeable flight by retrieval with probability at most ``eps`` (the fallback rate).
  Without ``P_down`` the scale stays the leave-one-out quantile of sampled frames;
* thalamic OOD bank and scale (G2), calibrated for the trigger the runtime uses: ``NOVEL``
  fires when ``o_t > 1`` for ``sustain`` decisions in a row. The held-out episodes are split
  into bank episodes and calibration episodes, and the scale is a split-conformal quantile of
  each calibration episode's largest ``sustain``-decision running minimum of the k-NN
  distance, so that at most ``ood_eps`` of in-distribution missions raise ``NOVEL``. (The
  quantile of leave-one-out distances inside the bank, used before, was set by neighbours
  from the same episode and fired several times per in-distribution mission.);
* decision-latency profile of this machine for the governor's configuration set.

Thresholds are never transferred between domains (S3): rerun this on data from the domain
the stack will run in.

Launch::

    brain-vpa-calibrate --checkpoint runs/stage2/models.pt --data /data/brain_vpa/val \\
        --out runs/calibration --profile-latency 200 --delay-log logs/step_response.npz
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import yaml

from ..amygdala.attenuation import AttenuationConfig
from ..basal_ganglia.milestone_fsm import conformal_threshold
from ..cerebellum.forward import dispersion, filter_dispersion
from ..diencephalon.thalamus.ood import NOVEL_SUSTAIN
from ..embodiments.rendering import require_renderer
from ..models import TINY_MODEL, ModelConfig, SubcorticalModels, checkpoint_routing
from ..numerics import KnnScore
from ..runtime.fast_loop import FastLoopConfig
from ..runtime.placement import InferencePlacement, place_models
from .common import resolve_goal_features, resolve_spec
from .data import Episode, EpisodeSet, GoalFeatures, dataset_renderer, synthetic_episodes
from .shards import cached_episodes

__all__ = [
    "UNCERTAINTY_SUSTAIN_RANGE",
    "CalibrationResult",
    "DelayModel",
    "GoalSupportCalibration",
    "NoveltyCalibration",
    "UncertaintySustain",
    "calibrate_from_episodes",
    "calibrate_goal_support",
    "calibrate_novelty",
    "calibrate_uncertainty_sustain",
    "clamp_uncertainty_sustain",
    "dispersion_episodes",
    "dispersion_profile",
    "episode_tokens",
    "gate_scores",
    "identify_delay",
    "longest_run",
    "main",
    "profile_latency",
    "unrelated_staleness",
]

F64 = npt.NDArray[np.float64]

#: Bounds of the per-flight UNCERTAINTY sustain that is written into a calibration (Milestone
#: 14) [decisions]: never below the stack's sustain (5), so the calibration never makes the
#: alarm faster than the stack's own, and never above 25 (0.5 s at 50 Hz), so that a lasting
#: uncertainty still reaches the cortex within half a second. Eq. (5)'s brake does not wait for
#: the sustain.
UNCERTAINTY_SUSTAIN_RANGE: tuple[int, int] = (5, 25)


def clamp_uncertainty_sustain(
    sustain: int, bounds: tuple[int, int] = UNCERTAINTY_SUSTAIN_RANGE
) -> tuple[int, str | None]:
    """``sustain`` [decisions] clamped to ``bounds``, and a warning when the clamp changed it."""
    low, high = (int(b) for b in bounds)
    if not 1 <= low <= high:
        raise ValueError(f"sustain bounds must satisfy 1 <= low <= high, got {bounds}")
    value = int(sustain)
    clamped = min(max(value, low), high)
    if clamped == value:
        return value, None
    side = "floor" if value < low else "ceiling"
    return clamped, (
        f"UNCERTAINTY sustain: the per-flight sustain {value} lies outside [{low}, {high}] "
        f"decisions and is clamped to {clamped} (the {side})"
    )


@dataclass(frozen=True, slots=True)
class DelayModel:
    """First-order lag with dead time: ``T_lag v'(t) = u(t - T_dead) - v(t)``.

    Attributes:
        t_dead_us, t_lag_us: identified delays [us].
        residual: root-mean-square one-step prediction error in the units of the response.
    """

    t_dead_us: int
    t_lag_us: int
    residual: float


def identify_delay(
    t_us: npt.NDArray[Any],
    command: npt.NDArray[Any],
    response: npt.NDArray[Any],
    *,
    max_dead_us: int = 1_000_000,
) -> DelayModel:
    """Fit ``T_dead`` and ``T_lag`` to a uniformly sampled command/response log.

    The lag equation is discretised exactly for a command held over a sample,
    ``v[k+1] = a v[k] + (1 - a) u[k - n]`` with ``a = exp(-dt / T_lag)``. For each dead time
    ``n dt`` the coefficient ``a`` follows from least squares; the pair with the smallest
    residual is returned. The log must excite the loop (steps or a chirp).
    """
    times = np.asarray(t_us, dtype=np.int64)
    u = np.asarray(command, dtype=np.float64)
    v = np.asarray(response, dtype=np.float64)
    if not (times.shape == u.shape == v.shape) or times.ndim != 1 or times.shape[0] < 16:
        raise ValueError("need three equally long vectors with at least 16 samples")
    steps = np.diff(times)
    dt_us = int(np.median(steps))
    if dt_us <= 0 or int(np.abs(steps - dt_us).max()) > dt_us // 10:
        raise ValueError("the log must be uniformly sampled")
    best: tuple[float, int, float] | None = None
    for n in range(max_dead_us // dt_us + 1):
        if v.shape[0] - 1 - n < 8:
            break
        now, nxt = v[n:-1], v[n + 1 :]
        delayed = u[: v.shape[0] - 1 - n]
        # v[k+1] - u[k-n] = a (v[k] - u[k-n])
        x, y = now - delayed, nxt - delayed
        denominator = float(x @ x)
        if denominator <= 1e-12:
            continue
        a = min(max(float(x @ y) / denominator, 0.0), 1.0 - 1e-9)
        residual = float(np.sqrt(np.mean((y - a * x) ** 2)))
        if best is None or residual < best[0] - 1e-12:
            best = (residual, n, a)
    if best is None:
        raise ValueError("the command never differs from the response: nothing to identify")
    residual, n, a = best
    t_lag_us = 0 if a <= 0.0 else round(-dt_us / math.log(a))
    return DelayModel(t_dead_us=n * dt_us, t_lag_us=t_lag_us, residual=residual)


def _host(value: torch.Tensor) -> npt.NDArray[Any]:
    """``value`` as a host array, from any device."""
    out: npt.NDArray[Any] = value.detach().cpu().numpy()
    return out


@torch.no_grad()
def gate_scores(
    models: SubcorticalModels,
    data: EpisodeSet,
    *,
    batches: int,
    batch_size: int,
    rng: np.random.Generator,
) -> tuple[F64, F64, F64, npt.NDArray[np.float32]]:
    """Encode held-out samples and return the nonconformity scores ``||z_t - z_g||_2`` of
    states that have not reached their milestone (the sampler only draws steps at least
    ``max(nu, H)`` decisions before the end of an episode), the ensemble dispersion, the
    latents and the class tokens."""
    scores, sigmas, latents, tokens = [], [], [], []
    scale = float(models.latent_scale.item())
    device = models.latent_scale.device
    stream = data.batches(batch_size, rng)
    for _ in range(batches):
        batch = next(stream).to(device)
        z, cls = models.encode(batch.views)
        z_goal, _ = models.encode(batch.views_goal)
        heads = models.predict(z, batch.u, batch.a_bar)
        sigmas.append(_host(dispersion(heads, scale).double()))
        latents.append(_host(z.double()))
        tokens.append(_host(cls.float()))
        scores.append(_host(torch.linalg.vector_norm(z - z_goal, dim=-1).double()))
    return (
        np.concatenate(scores),
        np.concatenate(sigmas),
        np.concatenate(latents),
        np.concatenate(tokens),
    )


def episodes_within(lengths: Sequence[int], max_decisions: int | None, *, at_least: int) -> int:
    """How many leading whole episodes the calibration reads: all of them without a cap, else
    episodes in order until ``max_decisions`` decisions are reached, and at least ``at_least``
    when there are that many."""
    if max_decisions is None:
        return len(lengths)
    used = count = 0
    for length in lengths:
        if used >= max_decisions and count >= at_least:
            break
        used += int(length)
        count += 1
    return count


def conformal_minimum(eps: float) -> int:
    """Fewest calibration statistics ``n`` for which the ``ceil((n + 1)(1 - eps))``-th smallest
    exists, so that a split-conformal threshold bounds a false alarm by ``eps`` (19 at 0.05)."""
    if not 0.0 < eps < 1.0:
        raise ValueError("eps must lie in (0, 1)")
    return next(c for c in itertools.count(1) if math.ceil((c + 1) * (1.0 - eps)) <= c)


def dispersion_profile(
    models: SubcorticalModels,
    episodes: Sequence[Episode],
    *,
    alpha_sigma: float,
    batch_size: int = 64,
    max_decisions: int | None = None,
) -> tuple[F64, F64]:
    """The raw and filtered dispersion of every decision of :func:`dispersion_episodes`,
    concatenated in episode order: ``(sigma, sigma_bar)``, each ``(N,)`` float64."""
    per_episode = dispersion_episodes(
        models,
        episodes,
        alpha_sigma=alpha_sigma,
        batch_size=batch_size,
        max_decisions=max_decisions,
    )
    return (
        np.concatenate([raw for raw, _ in per_episode]),
        np.concatenate([filtered for _, filtered in per_episode]),
    )


@torch.no_grad()
def dispersion_episodes(
    models: SubcorticalModels,
    episodes: Sequence[Episode],
    *,
    alpha_sigma: float,
    batch_size: int = 64,
    max_decisions: int | None = None,
) -> list[tuple[F64, F64]]:
    """Dispersion of every decision of whole held-out episodes, raw and filtered, per episode.

    The amygdala compares the filtered dispersion of Eq. (5) with ``sigma_lo`` and
    ``sigma_crit``: a peak-holding filter that starts from zero at the start of a mission and
    is fed, decision after decision, with the dispersion of the forward heads on
    ``(z_t, u_t, a_bar_t)``. Each episode is replayed in decision order through the same filter
    (:func:`~brain_vpa.cerebellum.forward.filter_dispersion`), standstill and hold decisions
    included, so that quantiles of the result describe the statistic the runtime acts on.
    Every episode is used, or with ``max_decisions`` whole episodes in order until that many
    decisions are reached (at least one); see :func:`episodes_within`.

    Returns:
        one ``(sigma, sigma_bar)`` per episode read, in order: raw and filtered dispersion of
        its decisions, each ``(T_e,)`` float64.
    """
    if batch_size < 1 or (max_decisions is not None and max_decisions < 1):
        raise ValueError("batch_size and max_decisions must be positive")
    scale = float(models.latent_scale.item())
    device = models.latent_scale.device
    out: list[tuple[F64, F64]] = []
    count = episodes_within([len(e) for e in episodes], max_decisions, at_least=1)
    for episode in episodes[:count]:
        length = len(episode)
        sigma = np.empty(length, dtype=np.float64)
        for start in range(0, length, batch_size):
            stop = min(start + batch_size, length)
            frames = torch.from_numpy(np.array(episode.views[start:stop]))  # a writable copy
            views = frames.to(device).float().div_(255.0)  # the transform of Batch.to
            # Copies: the arrays of a memory-mapped shard are read-only.
            u = torch.from_numpy(np.array(episode.u[start:stop], dtype=np.int64)).to(device)
            command = np.array(episode.action[start:stop], dtype=np.float32)
            z, _ = models.encode(views)
            heads = models.predict(z, u, torch.from_numpy(command).to(device))
            sigma[start:stop] = _host(dispersion(heads, scale).double())
        out.append((sigma, filter_dispersion(sigma, alpha_sigma)))
    if not out:
        raise ValueError("no episodes to profile")
    return out


def longest_run(mask: npt.NDArray[np.bool_]) -> int:
    """Length of the longest run of consecutive ``True`` values (0 without any)."""
    flags = np.asarray(mask, dtype=np.bool_).reshape(-1)
    if not flags.any():
        return 0
    edges = np.flatnonzero(np.diff(np.concatenate([[0], flags.astype(np.int8), [0]])))
    return int((edges[1::2] - edges[0::2]).max())


@dataclass(frozen=True, slots=True)
class UncertaintySustain:
    """Per-flight calibration of the sustain of the UNCERTAINTY cause (Milestone 13).

    The runtime raises UNCERTAINTY when the filtered dispersion stays at or above
    ``sigma_crit`` for ``fast.sustain`` consecutive decisions, so a flight raises it exactly
    when its longest such run reaches the sustain. Over exchangeable held-out episodes, a
    sustain one decision longer than the ``ceil((n + 1)(1 - alpha))``-th smallest longest run
    bounds the share of flights that raise it by ``alpha`` (split conformal, as Lemma 1).

    Attributes:
        sigma_crit: the threshold the runs are measured against.
        sustain: the sustain the alarm count refers to (the stack's default).
        alpha: the bound on the share of flights that raise UNCERTAINTY.
        longest_runs: per held-out episode, its longest run [decisions].
        alarmed: episodes whose longest run reaches ``sustain``.
        conformal_sustain: the calibrated sustain [decisions].
        rank: the order statistic used (1-based).
        level: ``1 - rank / (n + 1)``, the bound certified (``nan`` with too few episodes).
        warnings: what limits the calibration.
        bounds: the range the written sustain is clamped to (Milestone 14).
        clamped_sustain: ``conformal_sustain`` clamped to ``bounds``: the value written as
            ``fast.sustain``. Above the ceiling the bound ``alpha`` is not certified.
    """

    sigma_crit: float
    sustain: int
    alpha: float
    longest_runs: npt.NDArray[np.int64]
    alarmed: int
    conformal_sustain: int
    rank: int
    level: float
    warnings: tuple[str, ...]
    bounds: tuple[int, int] = UNCERTAINTY_SUSTAIN_RANGE
    clamped_sustain: int = 0

    def summary(self, *, applied: bool) -> dict[str, Any]:
        """The ``uncertainty`` block of ``summary.json``."""
        runs = self.longest_runs
        n = int(runs.shape[0])
        return {
            "sigma_crit": self.sigma_crit,
            "alpha": self.alpha,
            "episodes": n,
            "sustain": self.sustain,
            "episodes_alarmed_at_sustain": self.alarmed,
            "alarmed_share": self.alarmed / n,
            "longest_run_quantiles": {str(q): float(np.quantile(runs, q)) for q in (0.5, 0.9, 0.95)}
            | {"max": int(runs.max())},
            "conformal_sustain": self.conformal_sustain,
            "rank": self.rank,
            "level": self.level,
            "episodes_alarmed_at_conformal_sustain": int((runs >= self.conformal_sustain).sum()),
            "sustain_bounds": list(self.bounds),
            "clamped_sustain": self.clamped_sustain,
            "clamped": self.clamped_sustain != self.conformal_sustain,
            "episodes_alarmed_at_clamped_sustain": int((runs >= self.clamped_sustain).sum()),
            "applied": applied,
            "warnings": list(self.warnings),
        }


def calibrate_uncertainty_sustain(
    filtered: Sequence[F64],
    sigma_crit: float,
    *,
    sustain: int,
    alpha: float = 0.05,
    bounds: tuple[int, int] = UNCERTAINTY_SUSTAIN_RANGE,
) -> UncertaintySustain:
    """The per-flight sustain of UNCERTAINTY from the filtered dispersion of held-out
    episodes (each replayed from zero, as in a mission); see :class:`UncertaintySustain`. The
    value to write is clamped to ``bounds``, with a warning when the clamp changes it."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    if sustain < 1:
        raise ValueError("sustain must be at least 1")
    runs = np.array(
        [longest_run(np.asarray(f, dtype=np.float64) >= sigma_crit) for f in filtered],
        dtype=np.int64,
    )
    if runs.size == 0:
        raise ValueError("no held-out episodes")
    n = int(runs.size)
    rank = math.ceil((n + 1) * (1.0 - alpha))
    warnings: list[str] = []
    if rank > n:
        warnings.append(
            f"UNCERTAINTY sustain: {n} held-out episodes, fewer than alpha = {alpha} needs "
            f"({conformal_minimum(alpha)}); the sustain is one more than the longest run, and "
            "no level is certified"
        )
        rank, level = n, math.nan
    else:
        level = 1.0 - rank / (n + 1)
    statistic = int(np.sort(runs)[rank - 1])
    clamped, note = clamp_uncertainty_sustain(statistic + 1, bounds)
    if note is not None:
        warnings.append(note)
    return UncertaintySustain(
        sigma_crit=float(sigma_crit),
        sustain=int(sustain),
        alpha=float(alpha),
        longest_runs=runs,
        alarmed=int((runs >= sustain).sum()),
        conformal_sustain=statistic + 1,
        rank=rank,
        level=level,
        warnings=tuple(warnings),
        bounds=(int(bounds[0]), int(bounds[1])),
        clamped_sustain=clamped,
    )


@torch.no_grad()
def episode_tokens(
    models: SubcorticalModels,
    episodes: Sequence[Episode],
    *,
    batch_size: int = 64,
    max_decisions: int | None = None,
) -> list[npt.NDArray[np.float32]]:
    """Class tokens (the input of ``o_t``) of every decision of whole held-out episodes, in
    decision order: one ``(T_e, D)`` array per episode. Every episode is used, or with
    ``max_decisions`` whole episodes in order until that many decisions are reached, and at
    least two when there are two; see :func:`episodes_within`."""
    if batch_size < 1 or (max_decisions is not None and max_decisions < 1):
        raise ValueError("batch_size and max_decisions must be positive")
    device = models.latent_scale.device
    out: list[npt.NDArray[np.float32]] = []
    count = episodes_within([len(e) for e in episodes], max_decisions, at_least=2)
    for episode in episodes[:count]:
        length = len(episode)
        rows = []
        for start in range(0, length, batch_size):
            frames = torch.from_numpy(np.array(episode.views[start : start + batch_size]))
            _, cls = models.encode(frames.to(device).float().div_(255.0))
            rows.append(_host(cls.float()))
        out.append(np.concatenate(rows).astype(np.float32))
    if not out:
        raise ValueError("no episodes to encode")
    return out


@dataclass(frozen=True, slots=True, eq=False)
class NoveltyCalibration:
    """Bank and scale of the thalamic OOD score ``o_t = d_k(cls_t) / scale`` (G2), for the
    trigger ``NOVEL``: ``o_t > 1`` on ``sustain`` decisions in a row.

    Attributes:
        bank: ``(N, D)`` class tokens drawn from the bank episodes.
        k: neighbour order of ``d_k``.
        scale: calibrated scale [token units].
        sustain: the runtime trigger the scale is calibrated for.
        statistics: ``(n_cal,)``, for each calibration episode the largest ``sustain``-decision
            running minimum of ``d_k``; the episode raises ``NOVEL`` exactly when this exceeds
            the scale (``-inf`` for an episode shorter than ``sustain``).
        rank: the order statistic of ``statistics`` that is the scale (1-based).
        level: bound on the probability that an exchangeable in-distribution episode raises
            ``NOVEL``, ``1 - rank / (n_cal + 1)``.
        loo_scale: the 95 % quantile of leave-one-out distances inside the bank (the scale
            used before Milestone 11), for reports.
        bank_episodes, calibration_episodes: sizes of the split.
    """

    bank: npt.NDArray[np.float32]
    k: int
    scale: float
    sustain: int
    statistics: F64
    rank: int
    level: float
    loo_scale: float
    bank_episodes: int
    calibration_episodes: int


def _resolution(x: npt.NDArray[Any]) -> float:
    """FP16 resolution of stored features: the floor of a k-NN scale."""
    return float(np.abs(x).max()) * 2.0**-10 * math.sqrt(x.shape[1]) + 1e-12


def calibrate_novelty(
    tokens: Sequence[npt.NDArray[Any]],
    *,
    k: int = 5,
    eps: float = 0.05,
    sustain: int = NOVEL_SUSTAIN,
    bank_frames: int = 2048,
    seed: int = 0,
) -> tuple[NoveltyCalibration, list[str]]:
    """Split-conformal calibration of ``NOVEL`` on whole held-out episodes.

    The episodes are split at random into bank episodes, whose class tokens (at most
    ``bank_frames``) form the bank, and calibration episodes, which are replayed against it in
    decision order. Each calibration episode gives one statistic, the largest ``sustain``-
    decision running minimum of the k-NN distance: it raises ``NOVEL`` exactly when that
    statistic exceeds the scale. The scale is the ``ceil((n + 1)(1 - eps))``-th smallest of the
    ``n`` statistics, so an exchangeable in-distribution episode raises ``NOVEL`` with
    probability at most ``eps``. No frame is compared with frames of its own episode, which is
    what made a quantile of leave-one-out distances inside the bank too small.

    Args:
        tokens: one ``(T_e, D)`` array of class tokens per held-out episode, in decision order.
        k: neighbour order (as the runtime uses it).
        eps: bound on the share of in-distribution missions that raise ``NOVEL``.
        sustain: decisions of the runtime trigger.
        bank_frames: most frames kept in the bank.
        seed: seed of the split and of the frame sampling.

    Returns:
        The calibration and the warnings (too few calibration episodes for ``eps``).
    """
    n = len(tokens)
    if n < 2:
        raise ValueError("NOVEL needs at least two held-out episodes: one bank, one to calibrate")
    if not 0.0 < eps < 1.0 or sustain < 1 or k < 1 or bank_frames <= k:
        raise ValueError("need 0 < eps < 1, sustain >= 1, k >= 1 and bank_frames > k")
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    split = (n + 1) // 2
    bank_ids, calibration_ids = np.sort(order[:split]), np.sort(order[split:])
    pool = np.concatenate([np.asarray(tokens[int(i)], dtype=np.float64) for i in bank_ids])
    if pool.shape[0] <= k:
        raise ValueError(f"the bank episodes hold {pool.shape[0]} frames, need more than k = {k}")
    pick = np.sort(rng.choice(pool.shape[0], size=min(bank_frames, pool.shape[0]), replace=False))
    bank = pool[pick]
    neighbours = min(k, bank.shape[0] - 1)
    knn = KnnScore(bank, k=neighbours, scale=1.0)
    statistics = np.full(calibration_ids.shape[0], -np.inf)
    for j, i in enumerate(calibration_ids):
        distance = knn.distances(np.asarray(tokens[int(i)], dtype=np.float64))
        if distance.shape[0] >= sustain:
            window = np.lib.stride_tricks.sliding_window_view(distance, sustain)
            statistics[j] = float(window.min(axis=1).max())
    m = int(statistics.shape[0])
    warnings: list[str] = []
    rank = math.ceil((m + 1) * (1.0 - eps))
    if rank > m:
        rank = m
        needed = conformal_minimum(eps)
        warnings.append(
            f"NOVEL: {m} calibration episodes bound the share of in-distribution missions that "
            f"raise NOVEL by 1/(n+1) = {1.0 / (m + 1):.3f} at best, above ood_eps = {eps}; the "
            f"scale is their largest statistic. Calibrate on at least {2 * needed} held-out "
            "episodes (half of them form the bank)."
        )
    floor = _resolution(bank)
    scale = float(np.sort(statistics)[rank - 1])
    if not math.isfinite(scale) or scale < floor:
        scale = floor
    loo = KnnScore(bank, k=neighbours, min_scale=floor).scale
    calibration = NoveltyCalibration(
        bank=bank.astype(np.float32),
        k=neighbours,
        scale=scale,
        sustain=sustain,
        statistics=statistics,
        rank=rank,
        level=1.0 - rank / (m + 1),
        loo_scale=float(loo),
        bank_episodes=int(bank_ids.shape[0]),
        calibration_episodes=m,
    )
    return calibration, warnings


def profile_latency(models: SubcorticalModels, *, repeats: int, seed: int = 0) -> dict[str, Any]:
    """Wall-clock latency of one decision (encode, select, predict, solve) on this machine,
    for each ``(K, n_e)``: median and 99th percentile [us]. Run it on the target board in the
    power mode of interest; the numbers of a workstation say nothing about a Jetson."""
    spec = models.spec
    device = models.latent_scale.device
    generator = torch.Generator().manual_seed(seed)  # CPU stream: the same inputs on any device
    views = torch.rand((1, spec.n_views, *spec.obs_shape), generator=generator).to(device)
    state = torch.zeros(1, spec.d_state, device=device)
    a_bar = torch.zeros(1, spec.d_action, device=device)
    c_text = torch.zeros(1, spec.d_text, device=device)
    noise = torch.randn((1, spec.horizon_knots, spec.d_action), generator=generator).to(device)
    goal_feature = (
        torch.zeros(1, spec.d_goal_feature, device=device) if spec.d_goal_feature else None
    )
    enabled = torch.ones(models.n_primitives, dtype=torch.bool, device=device)

    def settle() -> None:  # CUDA launches are asynchronous: wait before reading the clock
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    out: dict[str, Any] = {}
    with torch.no_grad():
        for k in (1, 2):
            for n_e in sorted({min(3, spec.n_ensemble), spec.n_ensemble}):
                samples = []
                for _ in range(repeats):
                    settle()
                    start = time.perf_counter_ns()
                    z, _ = models.encode(views)
                    models.act(
                        z, z, c_text, state, a_bar, noise,
                        enabled=enabled, goal_feature=goal_feature, euler_steps=k, n_active=n_e,
                    )  # fmt: skip
                    settle()
                    samples.append((time.perf_counter_ns() - start) / 1_000.0)
                out[f"K{k}_ne{n_e}"] = {
                    "median_us": round(float(np.median(samples))),
                    "p99_us": round(float(np.quantile(samples, 0.99))),
                }
    return out


@dataclass(frozen=True, slots=True, eq=False)
class CalibrationResult:
    """What :func:`calibrate_from_episodes` computed.

    Attributes:
        overrides: a mapping that overrides ``StackConfig`` fields (``calibration.yaml``).
        arrays: the arrays of ``calibration.npz`` (k-NN banks and their scales, the gate
            scores, the raw and filtered dispersion profile).
        warnings: thresholds that were left out, and why.
        episodes: held-out episodes available and read (dispersion profile, NOVEL), the
            decisions profiled, the cap, and the fewest episodes ``ood_eps`` needs.
        uncertainty: the per-flight sustain of UNCERTAINTY (Milestone 13), and whether it was
            written into the overrides (``fast.sustain``).
        goal_support: the support scale of ``P_down``'s goals, if the models carry one.
        stale_reference: ``D_stale`` (Eq. 37) between frames of different held-out episodes
            (:func:`unrelated_staleness`), the reference ``brain-vpa-calibrate-wake`` holds a
            calibrated ``kappa_stale`` against.
    """

    overrides: dict[str, Any]
    arrays: dict[str, Any]
    warnings: tuple[str, ...]
    episodes: dict[str, Any] = field(default_factory=dict)
    uncertainty: UncertaintySustain | None = None
    uncertainty_applied: bool = False
    goal_support: GoalSupportCalibration | None = None
    stale_reference: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True, eq=False)
class GoalSupportCalibration:
    """Split-conformal scale of the latent support test for ``P_down``'s goals (G1,
    Milestone 13; see :func:`calibrate_goal_support`).

    Attributes:
        bank: ``(N, d)`` latents of frames of the bank episodes (the FP16 values the D-bus
            carries), the support bank.
        k: neighbour order of the test.
        scale: the conformal scale: a goal is admitted when its k-NN distance is at most it.
        statistics: ``(n,)`` k-NN distances of the calibration goals.
        rank, level: the order statistic used and the certified fallback level
            ``1 - rank / (n + 1)`` (``nan`` with too few goals).
        loo_scale: the bank's leave-one-out scale, the test's scale before Milestone 13.
        admitted, admitted_loo: share of the calibration goals admitted at ``scale`` and at
            ``loo_scale`` (one minus the fallback rate each gives).
        goal_admitted: share of the calibration snapshots' milestone frames (the goals as
            seen on arrival) admitted at ``scale``.
        bank_episodes, calibration_episodes: the split.
        warnings: too few goals for ``eps``.
    """

    bank: F64
    k: int
    scale: float
    statistics: F64
    rank: int
    level: float
    loo_scale: float
    admitted: float
    admitted_loo: float
    goal_admitted: float
    bank_episodes: int
    calibration_episodes: int
    warnings: tuple[str, ...] = ()

    def summary(self) -> dict[str, Any]:
        """The ``support`` block of ``summary.json``."""
        return {
            "route": "P_down",
            "scale": self.scale,
            "k": self.k,
            "goals": int(self.statistics.shape[0]),
            "rank": self.rank,
            "level": self.level,
            "bank": int(self.bank.shape[0]),
            "bank_episodes": self.bank_episodes,
            "calibration_episodes": self.calibration_episodes,
            "admitted": self.admitted,
            "fallback": 1.0 - self.admitted,
            "loo_scale": self.loo_scale,
            "admitted_at_loo_scale": self.admitted_loo,
            "milestone_frames_admitted": self.goal_admitted,
            "warnings": list(self.warnings),
        }


@torch.no_grad()
def _encode_frames(
    models: SubcorticalModels, frames: npt.NDArray[np.uint8], batch_size: int
) -> F64:
    """Latents ``(N, d)`` float64 of uint8 frames ``(N, B_v, C, H, W)``."""
    device = models.latent_scale.device
    out = []
    for i in range(0, frames.shape[0], batch_size):
        views = torch.from_numpy(np.ascontiguousarray(frames[i : i + batch_size]))
        z, _ = models.encode(views.to(device).float().div_(255.0))
        out.append(_host(z.double()))
    return np.concatenate(out) if out else np.zeros((0, models.spec.d_latent))


@torch.no_grad()
def unrelated_staleness(
    models: SubcorticalModels,
    episodes: Sequence[Episode],
    *,
    pairs: int = 512,
    seed: int = 0,
    batch_size: int = 64,
) -> F64:
    """``D_stale`` (Eq. 37) between a random frame of one held-out episode and one of another
    (another world): how stale a snapshot of an unrelated place looks, ``(pairs,)``. A
    ``kappa_stale`` near its lower quantiles no longer separates a stale snapshot from a
    fresh one."""
    if len(episodes) < 2:
        raise ValueError("unrelated places need two held-out episodes")
    rng = np.random.default_rng([seed, 37])
    first = rng.integers(0, len(episodes), size=pairs)
    second = (first + rng.integers(1, len(episodes), size=pairs)) % len(episodes)
    frames = [
        episodes[int(i)].views[int(rng.integers(0, len(episodes[int(i)])))]
        for i in np.concatenate([first, second])
    ]
    z = _encode_frames(models, np.stack(frames), batch_size)
    z = z.astype(models.spec.latent_dtype).astype(np.float64)  # snapshots travel as FP16
    unit = math.sqrt(2.0 * models.spec.d_latent) * float(models.latent_scale.item())
    return np.asarray(np.linalg.norm(z[:pairs] - z[pairs:], axis=1) / unit, dtype=np.float64)


@torch.no_grad()
def calibrate_goal_support(
    models: SubcorticalModels,
    episodes: Sequence[Episode],
    *,
    k: int = 5,
    eps: float = 0.05,
    bank_frames: int = 4096,
    goals: int = 4096,
    seed: int = 0,
    batch_size: int = 64,
    goal_features: GoalFeatures | None = None,
) -> GoalSupportCalibration:
    """Split-conformal support scale for ``P_down``'s goals (module docstring).

    Episodes are split at random into bank episodes, whose frames (at most ``bank_frames``)
    form the bank, and calibration episodes, whose decisions with a milestone (at most
    ``goals``) give the goals as the composer proposes them at run time:
    ``P_down(c_text, g, z_snap)`` on each decision's goal route (its packet's snapshot and the
    goal feature of its milestone waypoint at the snapshot pose,
    :meth:`~brain_vpa.training.data.Episode.route_goals` with ``goal_features``). No goal is
    compared with frames of its own episode.
    """
    projector = models.goal_projector
    if projector is None:
        raise ValueError("the models carry no P_down")
    n = len(episodes)
    if n < 2:
        raise ValueError("the support needs two held-out episodes: one bank, one to calibrate")
    if not 0.0 < eps < 1.0 or k < 1 or bank_frames <= k or goals < 1:
        raise ValueError("need 0 < eps < 1, k >= 1, bank_frames > k and goals >= 1")
    spec = models.spec
    goal_idx = list(spec.goal_state_idx)
    rng = np.random.default_rng([seed, 13])
    order = rng.permutation(n)
    split = (n + 1) // 2
    bank_ids, calibration_ids = np.sort(order[:split]), np.sort(order[split:])
    pool = [(int(i), t) for i in bank_ids for t in range(len(episodes[int(i)]))]
    pick = np.sort(rng.choice(len(pool), size=min(bank_frames, len(pool)), replace=False))
    frames = np.stack([episodes[pool[j][0]].views[pool[j][1]] for j in pick])
    # Goal latents travel as FP16; the bank holds the same values (a retrieval is an entry).
    bank = _encode_frames(models, frames, batch_size).astype(spec.latent_dtype).astype(np.float64)
    if bank.shape[0] <= k:
        raise ValueError(f"the bank holds {bank.shape[0]} frames, need more than k = {k}")
    candidates: list[tuple[int, int, int]] = []
    features: list[npt.NDArray[np.float32]] = []
    for i in calibration_ids:
        episode = episodes[int(i)]
        steps = np.arange(len(episode), dtype=np.int64)
        snap, feature = episode.route_goals(steps, goal_idx=goal_idx, goal_features=goal_features)
        active = np.abs(feature).sum(axis=1) > 0.0
        candidates.extend((int(i), int(t), int(snap[t])) for t in np.flatnonzero(active))
        features.extend(feature[active])
    if not candidates:
        raise ValueError("no calibration decision has a milestone")
    chosen = np.sort(rng.choice(len(candidates), size=min(goals, len(candidates)), replace=False))
    picked = [candidates[j] for j in chosen]
    # The composer receives the snapshot latent as it travels on the buses (FP16).
    frames = np.stack([episodes[i].views[s] for i, _, s in picked])
    z = _encode_frames(models, frames, batch_size).astype(spec.latent_dtype)
    device = models.latent_scale.device
    code = torch.from_numpy(np.stack([episodes[i].c_text for i, _, _ in picked])).float()
    goal = torch.from_numpy(np.stack([features[j] for j in chosen])).float()
    projector.to(device).eval()
    proposed = _host(
        projector(code.to(device), torch.from_numpy(z).float().to(device), goal.to(device)).double()
    )
    arrival = _encode_frames(
        models,
        np.stack([episodes[i].views[int(episodes[i].milestone[t])] for i, t, _ in picked]),
        batch_size,
    )
    neighbours = min(k, bank.shape[0] - 1)
    knn = KnnScore(bank, k=neighbours, scale=1.0)
    statistics = knn.distances(proposed)
    count = int(statistics.shape[0])
    warnings: list[str] = []
    rank = math.ceil((count + 1) * (1.0 - eps))
    level = 1.0 - rank / (count + 1)
    if rank > count:
        rank, level = count, math.nan
        warnings.append(
            f"support: {count} goals cannot bound the fallback rate by eps = {eps}; the scale is "
            "their largest k-NN distance"
        )
    scale = max(float(np.sort(statistics)[rank - 1]), _resolution(bank))
    loo = KnnScore(bank, k=neighbours, min_scale=_resolution(bank)).scale
    return GoalSupportCalibration(
        bank=bank,
        k=neighbours,
        scale=scale,
        statistics=statistics,
        rank=rank,
        level=level,
        loo_scale=float(loo),
        admitted=float(np.mean(statistics <= scale)),
        admitted_loo=float(np.mean(statistics <= loo)),
        goal_admitted=float(np.mean(knn.distances(arrival) <= scale)),
        bank_episodes=int(bank_ids.shape[0]),
        calibration_episodes=int(calibration_ids.shape[0]),
        warnings=tuple(warnings),
    )


def calibrate_from_episodes(
    models: SubcorticalModels,
    data: EpisodeSet,
    *,
    eps: float = 0.05,
    sigma_quantiles: tuple[float, float] = (0.90, 0.99),
    alpha_sigma: float = AttenuationConfig().alpha_sigma,
    batches: int = 16,
    batch_size: int = 32,
    max_decisions: int | None = None,
    seed: int = 0,
    ood_eps: float = 0.05,
    ood_sustain: int = NOVEL_SUSTAIN,
    ood_bank_frames: int = 2048,
    uncertainty_alpha: float = 0.05,
    uncertainty_sustain: int = FastLoopConfig().sustain,
    apply_uncertainty_sustain: bool = True,
    support_eps: float = 0.05,
    support_bank_frames: int = 4096,
    support_goals: int = 4096,
) -> CalibrationResult:
    """Compute the calibrated thresholds and the k-NN banks.

    Args:
        eps: false-pass level of Lemma 1.
        sigma_quantiles: quantiles of the filtered dispersion that become ``sigma_lo`` and
            ``sigma_crit``.
        alpha_sigma: release rate of the runtime filter of Eq. (5); written with the
            thresholds, so that the stack filters with the constant they were set for.
        batches, batch_size: samples for the gate scores and the latent support bank.
        max_decisions: cap on the decisions read by the dispersion profile and by the NOVEL
            calibration (whole episodes, in order); ``None`` reads every episode. Episodes it
            leaves out, and fewer episodes than ``ood_eps`` needs (``2 conformal_minimum``,
            38 at 0.05: half form the bank), are reported as warnings.
        ood_eps, ood_sustain, ood_bank_frames: see :func:`calibrate_novelty`; with fewer than
            two held-out episodes the OOD scale falls back to the leave-one-out quantile of
            the sampled tokens, with a warning.
        uncertainty_alpha, uncertainty_sustain: the bound on the share of flights that raise
            UNCERTAINTY, and the stack's sustain the current alarm rate is reported for (see
            :func:`calibrate_uncertainty_sustain`).
        apply_uncertainty_sustain: write the calibrated sustain, clamped to
            ``UNCERTAINTY_SUSTAIN_RANGE``, as ``fast.sustain`` (the default since Milestone 14,
            after run 4's A/B; ``False`` reports it only).
        support_eps, support_bank_frames, support_goals: the bound on the fallback rate, and
            the sizes of the bank and the calibration goals of :func:`calibrate_goal_support`
            (used when the models carry a ``P_down``).
    """
    rng = np.random.default_rng(seed)
    spec_dtype = models.spec.latent_dtype
    scores, _, latents, tokens = gate_scores(
        models, data, batches=batches, batch_size=batch_size, rng=rng
    )
    warnings: list[str] = []
    lengths = [len(e) for e in data.episodes]
    read = {
        "dispersion": episodes_within(lengths, max_decisions, at_least=1),
        "novelty": episodes_within(lengths, max_decisions, at_least=2),
    }
    minimum = 2 * conformal_minimum(ood_eps)
    if min(read.values()) < len(lengths):
        warnings.append(
            f"max_decisions = {max_decisions} reads {read['dispersion']} of {len(lengths)} "
            f"held-out episodes for the dispersion profile and {read['novelty']} for NOVEL; "
            "the others are not used (leave max_decisions unset to read them all)"
        )
    if read["novelty"] < minimum:
        warnings.append(
            f"NOVEL reads {read['novelty']} held-out episodes: ood_eps = {ood_eps} needs at "
            f"least {minimum} (half form the bank, half calibrate)"
        )
    tau = conformal_threshold(scores, eps)
    fast: dict[str, Any] = {}
    if math.isfinite(tau) and tau > 0.0:
        fast["gate_threshold"] = float(tau)
    else:
        zero = float(np.mean(scores <= 0.0))
        warnings.append(
            f"conformal gate threshold tau = {tau:.6g} is not positive: {zero:.0%} of the "
            "held-out distances ||z_t - z_g|| are zero (frames identical to their milestone "
            "frame), so the latent gate cannot separate them. fast.gate_threshold is left "
            "out and the stack keeps its default tau* = gate_kappa sqrt(2 d) gamma_bar*; gate "
            "geometrically (runtime option preconditions) or calibrate on distinguishable "
            "frames."
        )
    # Goal latents travel as FP16 on the D-bus; the bank holds the same representable values,
    # so that a retrieved goal is a bank entry exactly.
    latents = latents.astype(spec_dtype).astype(np.float64)
    per_episode = dispersion_episodes(
        models,
        data.episodes,
        alpha_sigma=alpha_sigma,
        batch_size=max(batch_size, 64),
        max_decisions=max_decisions,
    )
    sigma = np.concatenate([raw for raw, _ in per_episode])
    sigma_bar = np.concatenate([filtered for _, filtered in per_episode])
    sigma_lo, sigma_crit = (float(np.quantile(sigma_bar, q)) for q in sigma_quantiles)
    if sigma_crit <= sigma_lo:
        sigma_crit = sigma_lo * 1.5 + 1e-6
    uncertainty = calibrate_uncertainty_sustain(
        [filtered for _, filtered in per_episode],
        sigma_crit,
        sustain=uncertainty_sustain,
        alpha=uncertainty_alpha,
    )
    warnings.extend(uncertainty.warnings)
    if apply_uncertainty_sustain:
        fast["sustain"] = uncertainty.clamped_sustain
    k = min(5, latents.shape[0] - 1)
    # The scale is never below the FP16 resolution of the stored features.
    support = KnnScore(latents, k=k, min_scale=_resolution(latents))
    support_bank, support_scale = latents, support.scale
    goal_support: GoalSupportCalibration | None = None
    if models.goal_projector is not None and len(data.episodes) >= 2:
        goal_support = calibrate_goal_support(
            models,
            data.episodes,
            k=k,
            eps=support_eps,
            bank_frames=support_bank_frames,
            goals=support_goals,
            seed=seed,
            batch_size=max(batch_size, 64),
            goal_features=data.goal_features,
        )
        warnings.extend(goal_support.warnings)
        support_bank, support_scale = goal_support.bank, goal_support.scale
    sequences = episode_tokens(
        models, data.episodes, batch_size=max(batch_size, 64), max_decisions=max_decisions
    )
    novelty: NoveltyCalibration | None = None
    if len(sequences) >= 2:
        novelty, novelty_warnings = calibrate_novelty(
            sequences,
            k=k,
            eps=ood_eps,
            sustain=ood_sustain,
            bank_frames=ood_bank_frames,
            seed=seed,
        )
        warnings.extend(novelty_warnings)
        ood_bank, ood_scale, ood_k = novelty.bank, novelty.scale, novelty.k
    else:
        warnings.append(
            "NOVEL: one held-out episode cannot be split into a bank and a calibration set; "
            "the OOD scale is the leave-one-out quantile of its sampled frames, which raises "
            "NOVEL too often on new worlds"
        )
        ood_bank = tokens.astype(np.float32)
        ood_scale = KnnScore(tokens, k=k, min_scale=_resolution(tokens)).scale
        ood_k = k
    overrides: dict[str, Any] = {
        "attenuation": {
            "sigma_lo": sigma_lo,
            "sigma_crit": sigma_crit,
            "alpha_sigma": float(alpha_sigma),
        },
    }
    if fast:
        overrides["fast"] = fast
    arrays: dict[str, Any] = {
        "support_bank": support_bank.astype(np.float32),
        "support_scale": np.array(support_scale),
        "ood_bank": ood_bank.astype(np.float32),
        "ood_scale": np.array(ood_scale),
        "ood_k": np.array(ood_k),
        "ood_sustain": np.array(ood_sustain),
        "gate_scores": scores,
        "eps": np.array(eps),
        "sigma_raw": sigma,
        "sigma_bar": sigma_bar,
        "uncertainty_runs": uncertainty.longest_runs,
        "uncertainty_sustain": np.array(uncertainty.conformal_sustain),
    }
    if goal_support is not None:
        arrays["support_statistics"] = goal_support.statistics
        arrays["support_level"] = np.array(goal_support.level)
        arrays["support_loo_scale"] = np.array(goal_support.loo_scale)
    if novelty is not None:
        arrays["ood_statistics"] = novelty.statistics
        arrays["ood_level"] = np.array(novelty.level)
        arrays["ood_loo_scale"] = np.array(novelty.loo_scale)
        arrays["ood_split"] = np.array([novelty.bank_episodes, novelty.calibration_episodes])
    episodes = {
        "available": len(lengths),
        "dispersion": read["dispersion"],
        "novelty": read["novelty"],
        "decisions": int(sigma_bar.shape[0]),
        "max_decisions": max_decisions,
        "minimum_for_ood_eps": minimum,
    }
    stale_reference = None
    if len(data.episodes) >= 2:
        unrelated = unrelated_staleness(
            models, data.episodes, seed=seed, batch_size=max(batch_size, 64)
        )
        stale_reference = {
            "pairs": int(unrelated.shape[0]),
            "unrelated_quantiles": {
                q: float(np.quantile(unrelated, float(q))) for q in ("0.01", "0.05", "0.5")
            },
        }
    return CalibrationResult(
        overrides,
        arrays,
        tuple(warnings),
        episodes,
        uncertainty=uncertainty,
        uncertainty_applied=apply_uncertainty_sustain,
        goal_support=goal_support,
        stale_reference=stale_reference,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Brain-VPA calibration and readiness tools")
    parser.add_argument("--checkpoint", type=Path, help="models.pt of stage 2")
    parser.add_argument("--data", type=Path, help="held-out episodes (.npz directory)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--tiny", action="store_true", help="tiny model, for smoke tests")
    parser.add_argument("--eps", type=float, default=0.05, help="false-pass level of Lemma 1")
    parser.add_argument(
        "--alpha-sigma",
        type=float,
        default=AttenuationConfig().alpha_sigma,
        help="release rate of the dispersion filter (Eq. 5) the thresholds are set for",
    )
    parser.add_argument(
        "--max-decisions",
        type=int,
        default=None,
        help="cap on the decisions (whole held-out episodes, in order) read by both the "
        "dispersion profile (sigma_lo, sigma_crit) and the NOVEL calibration (bank and "
        "scale); default: every episode",
    )
    parser.add_argument(
        "--ood-eps",
        type=float,
        default=0.05,
        help="bound on the share of in-distribution missions that raise NOVEL (G2)",
    )
    parser.add_argument(
        "--ood-bank-frames", type=int, default=2048, help="most class tokens in the OOD bank"
    )
    parser.add_argument(
        "--uncertainty-alpha",
        type=float,
        default=0.05,
        help="bound on the share of in-distribution flights that raise UNCERTAINTY, for the "
        "per-flight sustain (reported in summary.json)",
    )
    parser.add_argument(
        "--apply-uncertainty-sustain",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="write the per-flight sustain, clamped to "
        f"[{UNCERTAINTY_SUSTAIN_RANGE[0]}, {UNCERTAINTY_SUSTAIN_RANGE[1]}] decisions, as "
        "fast.sustain into calibration.yaml (default since Milestone 14; "
        "--no-apply-uncertainty-sustain reports it only and keeps the stack's sustain)",
    )
    parser.add_argument(
        "--support-eps",
        type=float,
        default=0.05,
        help="bound on the share of P_down goals the support test replaces by retrieval "
        "(split conformal; used when the checkpoint carries a P_down)",
    )
    parser.add_argument(
        "--support-bank-frames", type=int, default=4096, help="most frames in the support bank"
    )
    parser.add_argument(
        "--support-goals", type=int, default=4096, help="most held-out goals the scale reads"
    )
    parser.add_argument("--delay-log", type=Path, help=".npz with t_us, command, response")
    parser.add_argument("--profile-latency", type=int, default=0, metavar="N")
    parser.add_argument("--embodiment", default="quadrotor_px4_sitl")
    parser.add_argument(
        "--device",
        default="cpu",
        help="torch device of the models (cpu, cuda, cuda:N; CUDA in strict FP32 with TF32 off, "
        "as the flying tools run them)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        help="memory-mapped cache of --data (default DATA/.brain_vpa_cache)",
    )
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    spec = resolve_spec(args.embodiment)
    cfg = ModelConfig(**TINY_MODEL) if args.tiny else ModelConfig()
    payload: dict[str, Any] | None = None
    if args.checkpoint is not None:
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        # The checkpoint decides how its solver output is decoded (K1, K2).
        cfg = cfg.with_routing(checkpoint_routing(payload))
    models = SubcorticalModels(spec, cfg)
    if payload is not None:
        models.load_checkpoint(payload)
    # On CUDA in strict FP32 (TF32 off), as the flying tools run the models (Milestone 14, E0):
    # the thresholds are set on the numbers the flights compute.
    place_models(models, InferencePlacement(device=args.device))
    # The renderer of the held-out frames (shard sidecars) must be the checkpoint's: the
    # thresholds and banks below hold only for the frames the models were trained on.
    renderer = models.renderer
    if args.data is not None:
        try:
            held_out = dataset_renderer(sorted(Path(args.data).glob("*.npz")))
            if held_out is not None:
                require_renderer(
                    models.renderer,
                    held_out,
                    source="the checkpoint",
                    remedy="calibrate on held-out episodes collected with its renderer",
                )
                renderer = held_out
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
    summary: dict[str, Any] = {"renderer": renderer}
    if args.delay_log is not None:
        with np.load(args.delay_log) as log:
            delay = identify_delay(log["t_us"], log["command"], log["response"])
        summary["delay"] = {
            "t_dead_us": delay.t_dead_us,
            "t_lag_us": delay.t_lag_us,
            "residual": delay.residual,
        }
    if args.synthetic or args.data is not None:
        episodes = (
            synthetic_episodes(spec, n_episodes=4, length=48, seed=1)
            if args.synthetic
            else cached_episodes(args.data, spec, cache_dir=args.cache_dir, progress=print)
        )
        data = EpisodeSet(
            episodes, spec, nu=cfg.nu, goal_features=resolve_goal_features(args.embodiment)
        )
        result = calibrate_from_episodes(
            models,
            data,
            eps=args.eps,
            alpha_sigma=args.alpha_sigma,
            max_decisions=args.max_decisions,
            ood_eps=args.ood_eps,
            ood_bank_frames=args.ood_bank_frames,
            uncertainty_alpha=args.uncertainty_alpha,
            apply_uncertainty_sustain=args.apply_uncertainty_sustain,
            support_eps=args.support_eps,
            support_bank_frames=args.support_bank_frames,
            support_goals=args.support_goals,
        )
        used = result.episodes
        print(
            f"calibration: {used['dispersion']} of {used['available']} held-out episodes "
            f"({used['decisions']} decisions) in the dispersion profile, {used['novelty']} "
            "for NOVEL"
        )
        for warning in result.warnings:
            print(f"warning: {warning}", file=sys.stderr)
        (args.out / "calibration.yaml").write_text(
            yaml.safe_dump(result.overrides), encoding="utf-8"
        )
        np.savez(args.out / "calibration.npz", **result.arrays)
        summary["thresholds"] = result.overrides
        summary["warnings"] = list(result.warnings)
        summary["episodes"] = dict(result.episodes)
        profile = result.arrays["sigma_bar"]
        summary["dispersion"] = {
            "decisions": int(profile.shape[0]),
            "raw_quantiles": [
                float(np.quantile(result.arrays["sigma_raw"], q)) for q in (0.9, 0.99)
            ],
            "filtered_quantiles": [float(np.quantile(profile, q)) for q in (0.9, 0.99)],
        }
        arrays = result.arrays
        if result.stale_reference is not None:
            summary["stale_reference"] = result.stale_reference
            ref = result.stale_reference["unrelated_quantiles"]
            print(
                f"D_stale between held-out worlds (Eq. 37): 1 % {ref['0.01']:.3f}, 5 % "
                f"{ref['0.05']:.3f}, median {ref['0.5']:.3f} (kappa_stale must stay below)"
            )
        if result.goal_support is not None:
            summary["support"] = result.goal_support.summary()
            g = result.goal_support
            print(
                f"support (P_down goals): scale {g.scale:.4g} (leave-one-out "
                f"{g.loo_scale:.4g}), {g.admitted:.1%} of {g.statistics.shape[0]} held-out goals "
                f"admitted (fallback {1.0 - g.admitted:.1%}, level {g.level:.3f}; "
                f"{g.admitted_loo:.1%} at the leave-one-out scale), milestone frames "
                f"{g.goal_admitted:.1%}"
            )
        if result.uncertainty is not None:
            block = result.uncertainty.summary(applied=result.uncertainty_applied)
            summary["uncertainty"] = block
            print(
                f"UNCERTAINTY: {block['episodes_alarmed_at_sustain']} of {block['episodes']} "
                f"held-out episodes raise it at sustain {block['sustain']}; the per-flight "
                f"sustain at alpha = {block['alpha']} is {block['conformal_sustain']} decisions, "
                f"{block['clamped_sustain']} within [{block['sustain_bounds'][0]}, "
                f"{block['sustain_bounds'][1]}] "
                f"({'written as fast.sustain' if block['applied'] else 'reported only'})"
            )
        if "ood_statistics" in arrays:
            stats = arrays["ood_statistics"]
            scale, loo = float(arrays["ood_scale"]), float(arrays["ood_loo_scale"])
            summary["novelty"] = {
                "bank_frames": int(arrays["ood_bank"].shape[0]),
                "bank_episodes": int(arrays["ood_split"][0]),
                "calibration_episodes": int(arrays["ood_split"][1]),
                "k": int(arrays["ood_k"]),
                "sustain": int(arrays["ood_sustain"]),
                "scale": scale,
                "level": float(arrays["ood_level"]),
                # The scale of the leave-one-out method, and how many held-out episodes it
                # would have flagged NOVEL (the in-distribution false alarms it caused).
                "loo_scale": loo,
                "episodes_alarmed_at_loo_scale": float(np.mean(stats > loo)),
                "episodes_alarmed_at_scale": float(np.mean(stats > scale)),
            }
    if args.profile_latency > 0:
        summary["latency"] = profile_latency(models, repeats=args.profile_latency)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
