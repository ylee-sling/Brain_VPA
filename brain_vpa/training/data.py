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

Eq. (30) pairs (Milestone 13). With a :class:`PairSampling`, every sample also gets a partner
frame from its own episode, so from the same world: a near partner a few decisions away, or a
far one anywhere else in the episode. The partners are extra frames, outside the batch that
VICReg's split-batch estimator sees (Proposition 7 needs an i.i.d. batch).

A shard written by ``brain-vpa-collect`` has a JSON sidecar (``<name>.json``) whose
``scenario.renderer`` names the renderer of its frames; a sidecar from before Milestone 13
has none and means renderer 1. :func:`dataset_renderer` reads them, and the trainers record
the result in the checkpoint.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor

from ..contracts.packets import InterfaceSpec
from ..embodiments.rendering import LEGACY_RENDERER, RENDERERS

__all__ = [
    "Batch",
    "Episode",
    "EpisodeSet",
    "PairSampling",
    "dataset_renderer",
    "load_episodes",
    "shard_renderer",
    "synthetic_episode",
    "synthetic_episodes",
    "write_synthetic_dataset",
]

REQUIRED = ("views", "state", "action", "u", "c_text", "milestone")
OPTIONAL = ("expert_action", "shield_active", "geometry", "task_state")
# Canonical dtype of every array; loaders cast to it (a shard written with float64 geometry
# would otherwise reach the float32 losses).
DTYPES: dict[str, np.dtype[Any]] = {
    "views": np.dtype(np.uint8),
    "state": np.dtype(np.float32),
    "action": np.dtype(np.float32),
    "u": np.dtype(np.int64),
    "c_text": np.dtype(np.float32),
    "milestone": np.dtype(np.int64),
    "expert_action": np.dtype(np.float32),
    "shield_active": np.dtype(np.bool_),
    "geometry": np.dtype(np.float32),
    "task_state": np.dtype(np.float32),
}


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
        """Read one shard. Every array but ``views`` is cast to its canonical dtype
        (:data:`DTYPES`); ``views`` keeps its own, so that :meth:`check` refuses frames that
        are not ``uint8`` instead of wrapping them."""
        with np.load(path) as data:
            missing = [name for name in REQUIRED if name not in data.files]
            if missing:
                raise ValueError(f"{path}: missing arrays {missing}")
            present = [n for n in (*REQUIRED, *OPTIONAL) if n in data.files]
            arrays = {
                n: data[n] if n == "views" else data[n].astype(DTYPES[n], copy=False)
                for n in present
            }
        return Episode(**arrays)


VIEW_FIELDS = ("views", "views_next", "views_goal", "views_pair")


@dataclass(frozen=True, slots=True, kw_only=True)
class PairSampling:
    """Partners of Eq. (30) inside each sample's own episode (Milestone 13).

    Attributes:
        near_probability: share of near partners, ``1 .. near_steps`` decisions before or
            after the sample (reflected at the episode's ends): they measure the local stretch
            of ``E_psi`` (Eq. 30's upper term, and hover sensitivity).
        near_steps: largest offset of a near partner [decisions].

    The other partners are uniform over the episode's other frames: the same world, another
    place, for Eq. 30's lower term. Pairs across worlds, which a batch permutation mostly
    gives, compare task states whose frames have no relation.
    """

    near_probability: float = 0.5
    near_steps: int = 10

    def __post_init__(self) -> None:
        if not 0.0 <= self.near_probability <= 1.0 or self.near_steps < 1:
            raise ValueError("need 0 <= near_probability <= 1 and near_steps >= 1")

    def draw(
        self, lengths: npt.NDArray[np.int64], steps: npt.NDArray[np.int64], rng: np.random.Generator
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
        """Partner frame of each sample (``steps`` in episodes of ``lengths`` >= 2 frames),
        never the sample itself, and whether it was drawn near."""
        n = steps.shape[0]
        near: npt.NDArray[np.bool_] = np.asarray(rng.random(n) < self.near_probability)
        offset = rng.integers(1, self.near_steps + 1, size=n)
        sign = np.where(rng.random(n) < 0.5, -1, 1)
        far = rng.integers(0, lengths - 1)  # uniform over the other frames
        far = far + (far >= steps)
        close = steps + sign * offset
        outside = (close < 0) | (close >= lengths)
        close = np.where(outside, steps - sign * offset, close)  # reflect at the ends
        close = np.clip(close, 0, lengths - 1)
        close = np.where(close == steps, np.where(steps > 0, steps - 1, steps + 1), close)
        partners = np.where(near, close, far).astype(np.int64)
        return partners, near


@dataclass(frozen=True, slots=True, eq=False)
class Batch:
    """A training batch. ``B`` samples; tensors are float32 unless noted.

    Attributes:
        views, views_next, views_goal: ``(B, B_v, C, H, W)`` in ``[0, 1]`` at ``t``, ``t + nu``
            and at the milestone frame. In transport form (``EpisodeSet.batch(...,
            raw_views=True)``, what the data loader moves between processes) they are the
            ``uint8`` frames, a quarter of the bytes; :meth:`to` normalises them on the
            target device.
        state: ``(B, d_s)``; a_bar: ``(B, d_a)`` command executed at ``t``.
        chunk: ``(B, H, d_a)`` target chunk (expert commands where available, K3).
        executed: ``(B, H, d_a)`` commands actually executed after ``t``.
        u: ``(B,)`` int64; c_text: ``(B, d_c)``.
        shield: ``(B,)`` bool; geometry: ``(B, 3 + n_sec)`` or ``None``;
        task_state: ``(B, d_y)`` or ``None``.
        views_pair, task_state_pair: the Eq. (30) partner of each sample, from its own
            episode (``(B, B_v, C, H, W)``, ``(B, d_y)``), and pair_near: ``(B,)`` bool, drawn
            near; ``None`` without a :class:`PairSampling` or task states.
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
    views_pair: Tensor | None = None
    task_state_pair: Tensor | None = None
    pair_near: Tensor | None = None

    def _map(self, function: Any) -> Batch:
        values: dict[str, Any] = {}
        for item in fields(self):
            value = getattr(self, item.name)
            values[item.name] = None if value is None else function(item.name, value)
        return Batch(**values)

    def to(self, device: torch.device, *, non_blocking: bool = False) -> Batch:
        """The batch on ``device``, with ``uint8`` views converted to ``[0, 1]`` there.

        The conversion is the one :meth:`EpisodeSet.batch` applies on the host
        (``float()`` then ``/ 255``), so both forms give the same values.
        """

        def move(name: str, value: Tensor) -> Tensor:
            moved = value.to(device, non_blocking=non_blocking)
            if name in VIEW_FIELDS and moved.dtype == torch.uint8:
                return moved.float().div_(255.0)
            return moved

        return self._map(move)

    def pin_memory(self) -> Batch:
        """Page-locked copy, so that ``to(cuda, non_blocking=True)`` overlaps with compute.
        Called by ``torch.utils.data.DataLoader`` when ``pin_memory=True``."""
        return self._map(lambda _, value: value.pin_memory())


class EpisodeSet:
    """Episodes with uniform sampling of usable steps.

    A step ``t`` is usable if ``t + max(nu, H) < T`` (the later frame and the whole chunk
    exist). The episodes may hold their arrays in RAM or as views into memory maps
    (:mod:`brain_vpa.training.shards`); sampling reads only the frames it draws.
    """

    def __init__(self, episodes: Sequence[Episode], spec: InterfaceSpec, *, nu: int) -> None:
        if not episodes:
            raise ValueError("no episodes")
        self.spec = spec
        self.nu = nu
        self._episodes = list(episodes)
        reach = max(nu, spec.horizon_knots)
        for episode in self._episodes:
            episode.check(spec)
        # Usable steps, episode-major and in time order within an episode.
        counts = np.array([max(len(e) - reach, 0) for e in self._episodes], dtype=np.int64)
        total = int(counts.sum())
        if total == 0:
            raise ValueError(f"every episode is shorter than {reach + 1} decisions")
        starts = np.cumsum(counts) - counts
        episode_index = np.repeat(np.arange(len(self._episodes), dtype=np.int64), counts)
        step_index = np.arange(total, dtype=np.int64) - np.repeat(starts, counts)
        self._index = np.stack([episode_index, step_index], axis=1)
        self.has_geometry = all(e.geometry is not None for e in self._episodes)
        self.has_task_state = all(e.task_state is not None for e in self._episodes)

    def __len__(self) -> int:
        return int(self._index.shape[0])

    @property
    def episodes(self) -> list[Episode]:
        return list(self._episodes)

    def _frames(self, pairs: npt.NDArray[np.int64], offset: int, *, raw: bool) -> Tensor:
        frames = torch.from_numpy(np.stack([self._episodes[i].views[t + offset] for i, t in pairs]))
        return frames if raw else frames.float().div_(255.0)

    def batch(
        self,
        picks: npt.NDArray[np.int64],
        *,
        raw_views: bool = False,
        pairs: PairSampling | None = None,
        pair_rng: np.random.Generator | None = None,
    ) -> Batch:
        """Assemble the samples with indices ``picks`` into the usable-step index.

        ``raw_views`` keeps the frames as ``uint8`` (the transport form of :class:`Batch`).
        With ``pairs`` (and task states), each sample also gets its Eq. (30) partner from its
        own episode, drawn with ``pair_rng``.
        """
        index = self._index[picks]
        horizon = self.spec.horizon_knots
        episodes = [self._episodes[i] for i, _ in index]
        steps = [int(t) for _, t in index]
        samples = list(zip(episodes, steps, strict=True))

        def rows(name: str) -> Tensor:
            return torch.from_numpy(np.stack([getattr(e, name)[t] for e, t in samples]))

        def later(name: str) -> Tensor:
            return torch.from_numpy(
                np.stack([getattr(e, name)[t + 1 : t + 1 + horizon] for e, t in samples])
            )

        # K3: the expert's commands wherever the episode carries them, else the executed ones.
        targets = np.stack(
            [
                (e.expert_action if e.expert_action is not None else e.action)[
                    t + 1 : t + 1 + horizon
                ]
                for e, t in samples
            ]
        )
        shield = [
            bool(e.shield_active[t]) if e.shield_active is not None else False for e, t in samples
        ]
        goal = torch.from_numpy(np.stack([e.views[int(e.milestone[t])] for e, t in samples]))
        views_pair = task_state_pair = pair_near = None
        if pairs is not None and self.has_task_state:
            if pair_rng is None:
                raise ValueError("pair sampling needs a random generator")
            lengths = np.array([len(e) for e in episodes], dtype=np.int64)
            partner, near = pairs.draw(lengths, np.asarray(steps, dtype=np.int64), pair_rng)
            frames = torch.from_numpy(
                np.stack([e.views[int(p)] for e, p in zip(episodes, partner, strict=True)])
            )
            views_pair = frames if raw_views else frames.float().div_(255.0)
            task_state_pair = torch.from_numpy(
                np.stack(
                    [
                        e.task_state[int(p)]
                        for e, p in zip(episodes, partner, strict=True)
                        if e.task_state is not None
                    ]
                )
            )
            pair_near = torch.from_numpy(near)
        return Batch(
            views=self._frames(index, 0, raw=raw_views),
            views_next=self._frames(index, self.nu, raw=raw_views),
            views_goal=goal if raw_views else goal.float().div_(255.0),
            state=rows("state"),
            a_bar=rows("action"),
            chunk=torch.from_numpy(targets),
            executed=later("action"),
            u=rows("u"),
            c_text=torch.from_numpy(np.stack([e.c_text for e in episodes])),
            shield=torch.tensor(shield, dtype=torch.bool),
            geometry=rows("geometry") if self.has_geometry else None,
            task_state=rows("task_state") if self.has_task_state else None,
            views_pair=views_pair,
            task_state_pair=task_state_pair,
            pair_near=pair_near,
        )

    def batches(
        self, batch_size: int, rng: np.random.Generator, *, pairs: PairSampling | None = None
    ) -> Iterator[Batch]:
        """Endless stream of uniformly sampled batches (with Eq. 30 partners drawn by the
        same generator if ``pairs`` is given)."""
        while True:
            picks = rng.integers(0, len(self), size=batch_size)
            yield self.batch(picks, pairs=pairs, pair_rng=rng if pairs is not None else None)


def shard_renderer(path: str | Path) -> int | None:
    """Renderer of one shard's frames, from its JSON sidecar: the scenario's ``renderer``,
    :data:`~brain_vpa.embodiments.rendering.LEGACY_RENDERER` for a sidecar written before
    Milestone 13, and ``None`` without a sidecar or a scenario (synthetic or external data)."""
    sidecar = Path(path).with_suffix(".json")
    try:
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    scenario = meta.get("scenario") if isinstance(meta, dict) else None
    if not isinstance(scenario, dict):
        return None
    version = int(scenario.get("renderer", LEGACY_RENDERER))
    if version not in RENDERERS:
        raise ValueError(f"{sidecar}: unknown renderer {version}")
    return version


def dataset_renderer(paths: Iterable[str | Path]) -> int | None:
    """The one renderer of a set of shards (``None`` if none records one); shards of two
    renderers are refused, since a model must learn one camera."""
    found: dict[int, str] = {}
    for path in paths:
        version = shard_renderer(path)
        if version is not None:
            found.setdefault(version, Path(path).name)
    if len(found) > 1:
        example = ", ".join(f"{name} (renderer {v})" for v, name in sorted(found.items()))
        raise ValueError(f"the episodes mix frames of different renderers: {example}")
    return next(iter(found), None)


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
