# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Segmentation and novelty (Eq. 15).

Replayed trajectories are cut at start/stop boundaries: where the normalised forward surprise
``delta_t = ||z_{t+nu} - z_hat_{t+nu}||_2 / (sqrt(d) gamma_bar)`` crosses a calibrated quantile,
where a proprioceptive event occurs, or where the cortex switched sub-goal. A segment is novel
if no existing primitive explains its actions.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor

from ...cerebellum.forward import ensemble_mean
from ...contracts.world import StepFlags
from ...models import SubcorticalModels
from .replay import Window

__all__ = [
    "Segment",
    "cluster_segments",
    "cut_segments",
    "flow_matching_loss",
    "forward_surprise",
    "novelty",
    "routine_baselines",
    "segment_feature",
]

#: Flags that place a segment boundary: proprioceptive events and sub-goal switches.
BOUNDARY_FLAGS = (
    StepFlags.CONTACT | StepFlags.SUBGOAL_SWITCH | StepFlags.MILESTONE | StepFlags.CORTICAL
)


def _tensors(window: Window, *names: str) -> list[Tensor]:
    return [torch.from_numpy(np.ascontiguousarray(getattr(window, name))) for name in names]


@torch.no_grad()
def forward_surprise(models: SubcorticalModels, window: Window) -> npt.NDArray[np.float64]:
    """``delta_t`` for every sample of the window, shape ``(N,)``, dimensionless."""
    z, z_next, a_bar, u = _tensors(window, "z", "z_next", "a_bar", "u")
    scale = float(models.latent_scale.item())
    error = torch.zeros(z.shape[0])
    for token in torch.unique(u).tolist():
        rows = u == token
        skill = token if token in models.skills else None
        heads = models.predict(z[rows], u[rows], a_bar[rows], skill=skill)
        error[rows] = torch.linalg.vector_norm(z_next[rows] - ensemble_mean(heads), dim=-1)
    return (error / (math.sqrt(z.shape[1]) * scale)).double().cpu().numpy()


def cut_segments(
    surprise: npt.NDArray[np.float64],
    flags: npt.NDArray[np.uint16],
    *,
    threshold: float,
    min_length: int,
) -> list[tuple[int, int]]:
    """Cut a window into segments ``[start, stop)`` at start/stop boundaries; drop short ones.

    A boundary is placed where the forward surprise crosses the threshold in either direction
    (the start and the stop of a surprising stretch), where a proprioceptive event occurs, and
    where the sub-goal switches. Using crossings instead of every step above the threshold
    keeps a stretch that is surprising throughout in one piece.
    """
    above = surprise > threshold
    boundary = np.zeros(surprise.shape[0], dtype=np.bool_)
    boundary[1:] = above[1:] != above[:-1]
    boundary |= (flags & np.uint16(int(BOUNDARY_FLAGS))) != 0
    edges = [0, *(np.flatnonzero(boundary[1:]) + 1).tolist(), int(surprise.shape[0])]
    return [(a, b) for a, b in itertools.pairwise(edges) if b - a >= min_length]


def flow_matching_loss(
    models: SubcorticalModels,
    window: Window,
    u: int,
    *,
    n_mc: int,
    generator: torch.Generator,
    grad: bool = False,
) -> Tensor:
    """Per-sample ``E_{xi,s} ||v_theta(A^(s), s | e_t(u)) - (A - xi)||_2^2`` with primitive
    ``u`` substituted into the conditioning, shape ``(N,)``.

    ``A^(s) = s A + (1 - s) xi`` is the flow-matching interpolant; ``A`` is the solver target
    of this model (the innovation-normalised chunk under remedy K2).
    """
    z, a_bar, chunk, state, c_text = _tensors(window, "z", "a_bar", "chunk", "state", "c_text")
    token = torch.full((z.shape[0],), u, dtype=torch.long)
    skill = u if u in models.skills else None
    with torch.set_grad_enabled(grad):
        embed: Tensor = models.embedding(token)
        heads: Tensor = models.predictor(z, embed, a_bar, skill=skill)
        z_hat = ensemble_mean(heads)
        cond = models.conditioning(embed, z, z_hat, state, c_text)
        target = models.codec.encode(chunk, a_bar)
        total = torch.zeros(z.shape[0])
        for _ in range(n_mc):
            xi = torch.randn(target.shape, generator=generator)
            s = torch.rand(z.shape[0], generator=generator)
            mixed = s[:, None, None] * target + (1.0 - s[:, None, None]) * xi
            velocity = models.solver.velocity(mixed, s, cond, skill=skill)
            total = total + ((velocity - (target - xi)) ** 2).flatten(1).sum(dim=1)
        return total / n_mc


def routine_baselines(
    models: SubcorticalModels, routine: Window, *, n_mc: int, generator: torch.Generator
) -> dict[int, float]:
    """``l_bar_u``: mean loss of each primitive on the routine steps where it was running.
    A primitive without routine data gets the mean over the others."""
    out: dict[int, float] = {}
    for u in range(models.n_primitives):
        rows = np.flatnonzero(routine.u == u)
        if rows.size:
            loss = flow_matching_loss(models, routine.take(rows), u, n_mc=n_mc, generator=generator)
            out[u] = float(loss.mean().item())
    fallback = float(np.mean(list(out.values()))) if out else 0.0
    return {u: out.get(u, fallback) for u in range(models.n_primitives)}


def novelty(
    models: SubcorticalModels,
    segment: Window,
    baselines: dict[int, float],
    *,
    n_mc: int,
    generator: torch.Generator,
) -> tuple[float, int]:
    """Eq. (15): ``nu(c) = min_u (mean loss of c under u - l_bar_u)`` and the minimising ``u``."""
    best, best_u = math.inf, 0
    for u in range(models.n_primitives):
        loss = flow_matching_loss(models, segment, u, n_mc=n_mc, generator=generator)
        value = float(loss.mean().item()) - baselines[u]
        if value < best:
            best, best_u = value, u
    return best, best_u


@dataclass(frozen=True, slots=True, eq=False)
class Segment:
    """A replayed segment with its novelty.

    Attributes:
        episode_id: episode it was cut from.
        window: its replay samples.
        novelty: ``nu(c)``.
        explained_by: the existing primitive that explains it best.
        feature: clustering feature (latent displacement and mean action chunk).
    """

    episode_id: int
    window: Window
    novelty: float
    explained_by: int
    feature: npt.NDArray[np.float64]


def segment_feature(
    window: Window, *, latent_scale: float, action_scale: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Clustering feature: normalised latent displacement over the segment, and the mean
    executed chunk in units of the innovation scale."""
    d = window.z.shape[1]
    displacement = (window.z_next[-1] - window.z[0]).astype(np.float64)
    displacement /= math.sqrt(2.0 * d) * latent_scale
    actions = window.chunk.astype(np.float64).mean(axis=0) / action_scale[None, :]
    return np.concatenate([displacement, actions.reshape(-1) / math.sqrt(actions.size)])


def cluster_segments(
    features: list[npt.NDArray[np.float64]], *, radius: float
) -> npt.NDArray[np.int64]:
    """Deterministic leader clustering: a segment joins the first cluster whose centroid is
    within ``radius`` (Euclidean), otherwise it starts a new one. Returns a label per segment."""
    centroids: list[npt.NDArray[np.float64]] = []
    counts: list[int] = []
    labels = np.zeros(len(features), dtype=np.int64)
    for i, feature in enumerate(features):
        distances = [float(np.linalg.norm(feature - c)) for c in centroids]
        if distances and min(distances) <= radius:
            j = int(np.argmin(distances))
            centroids[j] = (centroids[j] * counts[j] + feature) / (counts[j] + 1)
            counts[j] += 1
        else:
            j = len(centroids)
            centroids.append(feature.copy())
            counts.append(1)
        labels[i] = j
    return labels
