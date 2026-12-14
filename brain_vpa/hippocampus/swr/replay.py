# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Ripple selection and latent replay (Eq. 14).

Replay never runs the encoder and never touches a frame: everything is rebuilt from stored
records. A *window* is the set of training samples that one contiguous run of records yields:
for each usable step ``t`` the latent ``z_t``, the later latent ``z_{t+nu}``, the state, the
efference copy and the action chunk ``A_t`` that was actually executed after ``t``.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from ...contracts.packets import InterfaceSpec
from ...contracts.rules import rule_feature_dim
from ..store import EpisodicStore

__all__ = [
    "Window",
    "build_window",
    "contiguous_runs",
    "draw_replay",
    "replay_distribution",
    "routine_mask",
]

F32 = npt.NDArray[np.float32]


def replay_distribution(
    saliences: npt.NDArray[Any], ages_s: npt.NDArray[Any], *, eta: float, lambda_a: float
) -> npt.NDArray[np.float64]:
    """Eq. (14): ``q(i) = softmax_i(eta s_i - lambda_a age_i)``."""
    s = np.asarray(saliences, dtype=np.float64)
    age = np.asarray(ages_s, dtype=np.float64)
    if s.shape != age.shape or s.ndim != 1 or s.size == 0:
        raise ValueError("saliences and ages must be non-empty vectors of equal length")
    logits = eta * s - lambda_a * age
    logits -= logits.max()
    weights = np.exp(logits)
    return np.asarray(weights / weights.sum())


def draw_replay(
    probabilities: npt.NDArray[np.float64], n: int, rng: np.random.Generator
) -> npt.NDArray[np.int64]:
    """Draw ``n`` distinct records from ``q`` (all of them if fewer have positive mass)."""
    support = int(np.count_nonzero(probabilities > 0.0))
    size = min(n, support)
    picks = rng.choice(probabilities.shape[0], size=size, replace=False, p=probabilities)
    return np.sort(picks).astype(np.int64)


def contiguous_runs(t_us: npt.NDArray[np.int64], max_gap_us: int) -> list[tuple[int, int]]:
    """Split record times into runs ``[start, stop)`` without a gap larger than ``max_gap_us``."""
    if t_us.shape[0] == 0:
        return []
    cuts = np.flatnonzero(np.diff(t_us) > max_gap_us) + 1
    edges = [0, *cuts.tolist(), int(t_us.shape[0])]
    return list(itertools.pairwise(edges))


def routine_mask(flags: npt.NDArray[np.uint16], episode_bit: int) -> npt.NDArray[np.bool_]:
    """Records outside any episode (rehearsal data)."""
    return np.asarray((flags & np.uint16(episode_bit)) == 0)


@dataclass(frozen=True, slots=True, eq=False)
class Window:
    """Replay samples of one contiguous run. ``N`` samples; all arrays are float32 or int64.

    Attributes:
        index: record index of each sample in the store, ``(N,)``.
        z, z_next: latents ``z_t`` and ``z_{t+nu}``, ``(N, d)``.
        state: ``S_t``, ``(N, d_s)``.
        a_bar: efference copy (the command executed at ``t``), ``(N, d_a)``.
        chunk: executed action chunk ``A_t``, ``(N, H, d_a)``; row ``j`` is the command at
            ``t + (j + 1) Delta``.
        u, m, k: primitive token, milestone pointer and plan number, ``(N,)``.
        flags: step flags, ``(N,)``.
        z_goal: milestone latent ``z_g^(m_t)``, ``(N, d)`` (zeros when the plan is unknown).
        c_text: text code of the plan, ``(N, d_c)`` (zeros when the plan is unknown).
        features: guard features of Eq. (18), ``(N, d_s + 3 + n_sectors)``.
    """

    index: npt.NDArray[np.int64]
    z: F32
    z_next: F32
    state: F32
    a_bar: F32
    chunk: F32
    u: npt.NDArray[np.int64]
    m: npt.NDArray[np.int64]
    k: npt.NDArray[np.int64]
    flags: npt.NDArray[np.uint16]
    z_goal: F32
    c_text: F32
    features: F32

    def __len__(self) -> int:
        return int(self.index.shape[0])

    def take(self, picks: npt.NDArray[Any] | slice) -> Window:
        return Window(*(getattr(self, name)[picks] for name in self.__dataclass_fields__))

    @staticmethod
    def concatenate(windows: list[Window]) -> Window:
        if not windows:
            raise ValueError("nothing to concatenate")
        return Window(
            *(
                np.concatenate([getattr(w, name) for w in windows])
                for name in Window.__dataclass_fields__
            )
        )


def guard_features(records: npt.NDArray[np.void]) -> F32:
    """``[S, m, min free range, retrace flag, free range per sector]`` for each record."""
    free = np.asarray(records["free_range_m"], dtype=np.float32)
    head = np.stack(
        [
            records["m"].astype(np.float32),
            free.min(axis=1) if free.shape[1] else np.zeros(free.shape[0], np.float32),
            records["retrace"].astype(np.float32),
        ],
        axis=1,
    )
    return np.concatenate([np.asarray(records["state"], dtype=np.float32), head, free], axis=1)


def build_window(
    store: EpisodicStore,
    start: int,
    stop: int,
    *,
    nu: int,
    stride: int = 1,
) -> Window | None:
    """Replay samples of the contiguous run ``[start, stop)`` at temporal stride ``c``.

    A step ``t`` is usable if ``z_{t+nu}`` exists and the run covers the whole chunk horizon
    ``H Delta`` after ``t``. Returns ``None`` when the run is too short for a single sample.
    """
    spec: InterfaceSpec = store.spec
    records = store.read(start, stop)
    n = int(records.shape[0])
    if n < 2 or nu < 1 or stride < 1:
        return None
    times = records["t_us"].astype(np.int64)
    horizon_us = spec.horizon_knots * spec.knot_spacing_us
    last_with_chunk = int(np.searchsorted(times, times[-1] - horizon_us, side="right")) - 1
    usable = min(last_with_chunk, n - 1 - nu)
    if usable < 0:
        return None
    picks = np.arange(0, usable + 1, stride)
    a_exe = np.asarray(records["a_exe"], dtype=np.float32)
    offsets = (np.arange(spec.horizon_knots) + 1) * spec.knot_spacing_us
    knot_times = times[picks, None] + offsets[None, :]
    chunk = np.empty((picks.shape[0], spec.horizon_knots, spec.d_action), dtype=np.float32)
    seconds = (times - times[0]).astype(np.float64)
    query = (knot_times - times[0]).astype(np.float64)
    for channel in range(spec.d_action):
        chunk[:, :, channel] = np.interp(query, seconds, a_exe[:, channel])
    z = np.asarray(records["z"], dtype=np.float32)
    k = records["k"].astype(np.int64)
    m = records["m"].astype(np.int64)
    z_goal = np.zeros((n, spec.d_latent), dtype=np.float32)
    c_text = np.zeros((n, spec.d_text), dtype=np.float32)
    for plan_k in np.unique(k):
        context = store.plan(int(plan_k)) if plan_k > 0 else None
        if context is None:
            continue
        rows = k == plan_k
        pointer = np.clip(m[rows] - 1, 0, context.z_goals.shape[0] - 1)
        z_goal[rows] = context.z_goals[pointer]
        c_text[rows] = context.c_text
    features = guard_features(records)
    assert features.shape[1] == rule_feature_dim(spec)
    return Window(
        index=(start + picks).astype(np.int64),
        z=z[picks],
        z_next=z[picks + nu],
        state=np.asarray(records["state"], dtype=np.float32)[picks],
        a_bar=a_exe[picks],
        chunk=chunk,
        u=records["u"].astype(np.int64)[picks],
        m=m[picks],
        k=k[picks],
        flags=records["flags"].astype(np.uint16)[picks],
        z_goal=z_goal[picks],
        c_text=c_text[picks],
        features=features[picks],
    )
