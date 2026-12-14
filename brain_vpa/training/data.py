# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Training data: the on-disk episode format, a synthetic generator, and batch sampling.

One episode is one ``.npz`` file ("shard") with arrays over ``T`` decisions:

==================  ======================  ===============================================
key                 shape, dtype            meaning
==================  ======================  ===============================================
``views``           (T, B_v, C, H, W) u8    time-aligned views, 0..255 (depth scaled to u8)
``state``           (T, d_s) f4             proprioceptive state ``S_t``
``action``          (T, d_a) f4             command executed at each decision (after shield)
``u``               (T,) i8                 primitive label
``c_text``          (d_c,) f4               frozen text code of the instruction
``milestone``       (T,) i8                 index of the frame that is the current milestone
``expert_action``   (T, d_a) f4, optional   privileged expert's command on these states (K3)
``shield_active``   (T,) bool, optional     the shield altered the command (K5)
``geometry``        (T, 3 + n_sec) f4, opt  nearest clearance, cos/sin of its bearing, free
                                            range per sector, from the shield (K4)
``task_state``      (T, d_y) f4, optional   simulator task state ``y`` (Eq. 30)
==================  ======================  ===============================================

Frames are consecutive decisions at the decision period. The goal latent of a sample is the
encoding of the milestone frame (hindsight goals), so no goal images need to be stored.
Mount a directory of such files and pass it as ``--data``.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor

from ..contracts.packets import InterfaceSpec

__all__ = [
    "Batch",
    "Episode",
    "EpisodeSet",
    "load_episodes",
    "synthetic_episode",
    "synthetic_episodes",
    "write_synthetic_dataset",
]

REQUIRED = ("views", "state", "action", "u", "c_text", "milestone")
OPTIONAL = ("expert_action", "shield_active", "geometry", "task_state")


@dataclass(frozen=True, slots=True, eq=False)
class Episode:
    """One episode in memory (see the module docstring for the arrays)."""

    views: npt.NDArray[np.uint8]
    state: npt.NDArray[np.float32]
    action: npt.NDArray[np.float32]
    u: npt.NDArray[np.int64]
    c_text: npt.NDArray[np.float32]
    milestone: npt.NDArray[np.int64]
    expert_action: npt.NDArray[np.float32] | None = None
    shield_active: npt.NDArray[np.bool_] | None = None
    geometry: npt.NDArray[np.float32] | None = None
    task_state: npt.NDArray[np.float32] | None = None

    def __len__(self) -> int:
        return int(self.views.shape[0])

    def check(self, spec: InterfaceSpec) -> None:
        """Raise ``ValueError`` if the episode does not fit ``spec``."""
        t = len(self)
        expected = {
            "views": (t, spec.n_views, *spec.obs_shape),
            "state": (t, spec.d_state),
            "action": (t, spec.d_action),
            "u": (t,),
            "c_text": (spec.d_text,),
            "milestone": (t,),
        }
        for name, shape in expected.items():
            found = getattr(self, name).shape
            if tuple(found) != tuple(shape):
                raise ValueError(f"{name}: expected shape {shape}, got {tuple(found)}")
        if self.views.dtype != np.uint8:
            raise ValueError("views must be uint8")
        if t and (int(self.u.min()) < 0 or int(self.u.max()) >= spec.n_primitives):
            raise ValueError("primitive labels are outside the vocabulary")
        if t and (int(self.milestone.min()) < 0 or int(self.milestone.max()) >= t):
            raise ValueError("milestone indices must point into the episode")
        for name, width in (("expert_action", spec.d_action), ("geometry", 3 + spec.n_sectors)):
            value = getattr(self, name)
            if value is not None and value.shape != (t, width):
                raise ValueError(f"{name}: expected shape {(t, width)}, got {value.shape}")
        if self.shield_active is not None and self.shield_active.shape != (t,):
            raise ValueError("shield_active must have one entry per decision")
        if self.task_state is not None and self.task_state.shape[0] != t:
            raise ValueError("task_state must have one row per decision")

    def save(self, path: str | Path) -> None:
        arrays = {name: getattr(self, name) for name in REQUIRED}
        arrays.update({n: getattr(self, n) for n in OPTIONAL if getattr(self, n) is not None})
        np.savez_compressed(path, **arrays)

    @staticmethod
    def load(path: str | Path) -> Episode:
        with np.load(path) as data:
            missing = [name for name in REQUIRED if name not in data.files]
            if missing:
                raise ValueError(f"{path}: missing arrays {missing}")
            optional = {n: data[n] for n in OPTIONAL if n in data.files}
            return Episode(
                views=data["views"],
                state=data["state"].astype(np.float32),
                action=data["action"].astype(np.float32),
                u=data["u"].astype(np.int64),
                c_text=data["c_text"].astype(np.float32),
                milestone=data["milestone"].astype(np.int64),
                **optional,
            )


@dataclass(frozen=True, slots=True, eq=False)
class Batch:
    """A training batch. ``B`` samples; tensors are float32 unless noted.

    Attributes:
        views, views_next, views_goal: ``(B, B_v, C, H, W)`` in ``[0, 1]`` at ``t``, ``t + nu``
            and at the milestone frame.
        state: ``(B, d_s)``; a_bar: ``(B, d_a)`` command executed at ``t``.
        chunk: ``(B, H, d_a)`` target chunk (expert commands when available).
        executed: ``(B, H, d_a)`` commands actually executed after ``t``.
        u: ``(B,)`` int64; c_text: ``(B, d_c)``.
        shield: ``(B,)`` bool; geometry: ``(B, 3 + n_sec)`` or ``None``;
        task_state: ``(B, d_y)`` or ``None``.
    """

    views: Tensor
    views_next: Tensor
    views_goal: Tensor
    state: Tensor
    a_bar: Tensor
    chunk: Tensor
    executed: Tensor
    u: Tensor
    c_text: Tensor
    shield: Tensor
    geometry: Tensor | None
    task_state: Tensor | None


class EpisodeSet:
    """Episodes held in memory with uniform sampling of usable steps.

    A step ``t`` is usable if ``t + max(nu, H) < T`` (the later frame and the whole chunk
    exist). For large mounted datasets, load a subset per epoch: the set is a plain list.
    """

    def __init__(self, episodes: Sequence[Episode], spec: InterfaceSpec, *, nu: int) -> None:
        if not episodes:
            raise ValueError("no episodes")
        self.spec = spec
        self.nu = nu
        self._episodes = list(episodes)
        reach = max(nu, spec.horizon_knots)
        index: list[tuple[int, int]] = []
        for i, episode in enumerate(self._episodes):
            episode.check(spec)
            index.extend((i, t) for t in range(len(episode) - reach))
        if not index:
            raise ValueError(f"every episode is shorter than {reach + 1} decisions")
        self._index = np.array(index, dtype=np.int64)
        self.has_geometry = all(e.geometry is not None for e in self._episodes)
        self.has_task_state = all(e.task_state is not None for e in self._episodes)

    def __len__(self) -> int:
        return int(self._index.shape[0])

    def _frames(self, pairs: npt.NDArray[np.int64], offset: int = 0) -> Tensor:
        frames = np.stack([self._episodes[i].views[t + offset] for i, t in pairs])
        return torch.from_numpy(frames).float().div_(255.0)

    def batch(self, picks: npt.NDArray[np.int64]) -> Batch:
        """Assemble the samples with indices ``picks`` into the usable-step index."""
        pairs = self._index[picks]
        horizon = self.spec.horizon_knots
        episodes = [self._episodes[i] for i, _ in pairs]
        steps = [int(t) for _, t in pairs]

        def rows(name: str) -> Tensor:
            values = [getattr(e, name)[t] for e, t in zip(episodes, steps, strict=True)]
            return torch.from_numpy(np.stack(values))

        def later(name: str) -> Tensor:
            values = [
                getattr(e, name)[t + 1 : t + 1 + horizon]
                for e, t in zip(episodes, steps, strict=True)
            ]
            return torch.from_numpy(np.stack(values))

        expert = all(e.expert_action is not None for e in episodes)
        shield = [
            bool(e.shield_active[t]) if e.shield_active is not None else False
            for e, t in zip(episodes, steps, strict=True)
        ]
        goal = np.stack(
            [e.views[int(e.milestone[t])] for e, t in zip(episodes, steps, strict=True)]
        )
        return Batch(
            views=self._frames(pairs),
            views_next=self._frames(pairs, self.nu),
            views_goal=torch.from_numpy(goal).float().div_(255.0),
            state=rows("state"),
            a_bar=rows("action"),
            chunk=later("expert_action" if expert else "action"),
            executed=later("action"),
            u=rows("u"),
            c_text=torch.from_numpy(np.stack([e.c_text for e in episodes])),
            shield=torch.tensor(shield, dtype=torch.bool),
            geometry=rows("geometry") if self.has_geometry else None,
            task_state=rows("task_state") if self.has_task_state else None,
        )

    def batches(self, batch_size: int, rng: np.random.Generator) -> Iterator[Batch]:
        """Endless stream of uniformly sampled batches."""
        while True:
            yield self.batch(rng.integers(0, len(self), size=batch_size))


def load_episodes(root: str | Path, *, limit: int | None = None) -> list[Episode]:
    """Load the ``.npz`` episodes under ``root`` (sorted by name)."""
    paths = sorted(Path(root).glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"no .npz episodes under {root}")
    return [Episode.load(path) for path in (paths if limit is None else paths[:limit])]


def synthetic_episode(spec: InterfaceSpec, length: int, rng: np.random.Generator) -> Episode:
    """A random episode with the full schema, for smoke tests and dry runs. The content has
    no meaning: it exercises shapes, dtypes and every optional loss, nothing more."""
    t = length
    drift = np.cumsum(rng.standard_normal((t, spec.d_action)) * 0.05, axis=0)
    action = drift.astype(np.float32)
    shield = rng.random(t) < 0.2
    expert = (action + rng.standard_normal(action.shape) * 0.05).astype(np.float32)
    clearance = rng.uniform(0.5, 6.0, size=t)
    bearing = rng.uniform(-np.pi, np.pi, size=t)
    free = rng.uniform(0.5, 8.0, size=(t, spec.n_sectors))
    geometry = np.column_stack([clearance, np.cos(bearing), np.sin(bearing), free])
    return Episode(
        views=rng.integers(0, 256, size=(t, spec.n_views, *spec.obs_shape), dtype=np.uint8),
        state=rng.standard_normal((t, spec.d_state)).astype(np.float32),
        action=action,
        u=rng.integers(0, spec.n_primitives, size=t).astype(np.int64),
        c_text=rng.standard_normal(spec.d_text).astype(np.float32),
        milestone=np.full(t, t - 1, dtype=np.int64),
        expert_action=expert,
        shield_active=shield,
        geometry=geometry.astype(np.float32),
        task_state=np.cumsum(rng.standard_normal((t, 3)) * 0.1, axis=0).astype(np.float32),
    )


def synthetic_episodes(
    spec: InterfaceSpec, *, n_episodes: int, length: int, seed: int
) -> list[Episode]:
    rng = np.random.default_rng(seed)
    return [synthetic_episode(spec, length, rng) for _ in range(n_episodes)]


def write_synthetic_dataset(
    root: str | Path, spec: InterfaceSpec, *, n_episodes: int, length: int, seed: int
) -> list[Path]:
    """Write synthetic episodes in the mounted-dataset format and return their paths."""
    directory = Path(root)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    episodes = synthetic_episodes(spec, n_episodes=n_episodes, length=length, seed=seed)
    for i, episode in enumerate(episodes):
        path = directory / f"episode-{i:06d}.npz"
        episode.save(path)
        paths.append(path)
    return paths
