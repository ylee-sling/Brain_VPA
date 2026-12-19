# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Training data pipeline: episode sources, the train/validation split, step-indexed batches
and the prefetching loader.

Batch ``k`` of a run is drawn by a generator seeded with ``(seed, stream, k)``, so it depends
on the episodes and on ``k`` only. Workers may assemble batches in any process and order, a
resumed run continues the exact sequence of the interrupted one, and the in-memory and the
memory-mapped sources give identical batches.

Batches leave the workers in transport form (``uint8`` frames, ``Batch.to`` normalises
them on the device), pinned when the target is CUDA, so that host-to-device copies are
asynchronous and a quarter of the size of float frames.
"""

from __future__ import annotations

import hashlib
import multiprocessing
import multiprocessing.context
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from torch.utils.data import DataLoader, Dataset

from ..contracts.packets import InterfaceSpec
from .data import Batch, Episode, EpisodeSet, GoalFeatures, PairSampling
from .shards import ShardCache

__all__ = [
    "LATER_STREAM",
    "PAIR_STREAM",
    "SCALE_STREAM",
    "TRAIN_STREAM",
    "VALIDATION_STREAM",
    "CachedSource",
    "EpisodeSource",
    "MemorySource",
    "StepBatches",
    "batch_loader",
    "holdout_unit",
    "split_names",
    "worker_context",
]

# Independent random streams of one run, keyed with the run's seed.
TRAIN_STREAM = 1  # training batches
VALIDATION_STREAM = 2  # the fixed validation batches
SCALE_STREAM = 3  # batches of the K2 innovation-scale estimate (stage 2)
VALIDATION_NOISE = 4  # noise of the validation losses (a fresh generator per pass)
PAIR_STREAM = 5  # Eq. (30) partners: a fourth seed word after (seed, stream, k)
LATER_STREAM = 6  # P_down's later decisions (Milestone 13): another fourth seed word


class EpisodeSource:
    """Named episodes that can be opened in any process (see :class:`StepBatches`)."""

    names: tuple[str, ...]

    def episodes(self) -> list[Episode]:
        raise NotImplementedError

    def subset(self, names: Iterable[str]) -> EpisodeSource:
        raise NotImplementedError

    def describe(self) -> str:
        raise NotImplementedError


class MemorySource(EpisodeSource):
    """Episodes held in RAM (synthetic data, tests, small sets)."""

    def __init__(self, episodes: Sequence[Episode], names: Sequence[str]) -> None:
        if len(episodes) != len(names) or len(set(names)) != len(names):
            raise ValueError("need one distinct name per episode")
        self._by_name = dict(zip(names, episodes, strict=True))
        self.names = tuple(names)

    def episodes(self) -> list[Episode]:
        return [self._by_name[name] for name in self.names]

    def subset(self, names: Iterable[str]) -> MemorySource:
        chosen = tuple(names)
        return MemorySource([self._by_name[n] for n in chosen], chosen)

    def describe(self) -> str:
        frames = sum(len(e) for e in self._by_name.values())
        return f"{len(self.names)} episodes ({frames} decisions) in RAM"


class CachedSource(EpisodeSource):
    """Episodes of a :class:`ShardCache`, memory-mapped in each process that opens them."""

    def __init__(self, cache: ShardCache, names: Sequence[str] | None = None) -> None:
        self.cache = cache
        self.names = tuple(cache.names if names is None else names)
        self._opened: list[Episode] | None = None

    def episodes(self) -> list[Episode]:
        if self._opened is None:
            self._opened = self.cache.episodes(self.names)
        return self._opened

    def subset(self, names: Iterable[str]) -> CachedSource:
        return CachedSource(self.cache, tuple(names))

    def describe(self) -> str:
        return (
            f"{len(self.names)} episodes, memory-mapped from {self.cache.root} "
            f"({self.cache.nbytes / 2**30:.2f} GiB cached)"
        )

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_opened"] = None  # the memory maps reopen in the receiving process
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)


def holdout_unit(name: str) -> float:
    """A uniform number in ``[0, 1)`` fixed by the episode name (SHA-256)."""
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2.0**64


def split_names(names: Sequence[str], fraction: float) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Deterministic train/validation split by episode.

    An episode is held out when :func:`holdout_unit` of its name is below ``fraction``, so
    adding episodes never moves an existing one across the split (DAgger grows the set
    between iterations) and the samples of one episode, which are strongly correlated, never
    straddle it. With ``fraction > 0`` at least one episode is held out, and at least one
    must remain for training.
    """
    if not 0.0 <= fraction < 1.0:
        raise ValueError("the validation fraction must lie in [0, 1)")
    if fraction == 0.0:
        return tuple(names), ()
    held = {n for n in names if holdout_unit(n) < fraction}
    if not held:
        held = {min(names, key=holdout_unit)}
    train = tuple(n for n in names if n not in held)
    if not train:
        raise ValueError("a validation split needs at least two episodes")
    return train, tuple(n for n in names if n in held)


class StepBatches(Dataset[Batch]):
    """Batch ``k`` = ``batch_size`` usable steps drawn uniformly by the generator seeded with
    ``(seed, stream, k)``; with ``pairs``, their Eq. (30) partners are drawn by the generator
    seeded with ``(seed, stream, k, PAIR_STREAM)``, so the steps are those of a batch without
    partners; with ``later_goal``, ``P_down``'s later decisions by the generator seeded with
    ``(seed, stream, k, LATER_STREAM)``. ``goal_features`` (the embodiment's vectorised goal
    feature) rebuilds run-time goal routes from recorded poses (:mod:`.data`).

    The episode set is built lazily in each process that indexes the object and is not
    pickled, so the object travels cheaply to data-loader workers (memory maps reopen there).
    """

    def __init__(
        self,
        source: EpisodeSource,
        spec: InterfaceSpec,
        *,
        nu: int,
        batch_size: int,
        seed: int,
        stream: int,
        raw_views: bool = True,
        pairs: PairSampling | None = None,
        goal_route: bool = False,
        later_goal: bool = False,
        goal_features: GoalFeatures | None = None,
    ) -> None:
        if seed < 0 or batch_size < 1:
            raise ValueError("need a non-negative seed and a positive batch size")
        self.source, self.spec, self.nu = source, spec, nu
        self.batch_size, self.seed, self.stream = batch_size, seed, stream
        self.raw_views = raw_views
        self.pairs = pairs
        self.goal_route = goal_route
        self.later_goal = later_goal
        self.goal_features = goal_features
        self._set: EpisodeSet | None = None

    @property
    def episode_set(self) -> EpisodeSet:
        if self._set is None:
            self._set = EpisodeSet(
                self.source.episodes(), self.spec, nu=self.nu, goal_features=self.goal_features
            )
        return self._set

    @property
    def usable_steps(self) -> int:
        return len(self.episode_set)

    def picks(self, k: int) -> npt.NDArray[np.int64]:
        """Indices into the usable-step index of batch ``k``."""
        rng = np.random.default_rng([self.seed, self.stream, k])
        return rng.integers(0, self.usable_steps, size=self.batch_size, dtype=np.int64)

    def __getitem__(self, k: int) -> Batch:
        pair_rng = later_rng = None
        if self.pairs is not None:
            pair_rng = np.random.default_rng([self.seed, self.stream, int(k), PAIR_STREAM])
        if self.later_goal:
            later_rng = np.random.default_rng([self.seed, self.stream, int(k), LATER_STREAM])
        return self.episode_set.batch(
            self.picks(int(k)),
            raw_views=self.raw_views,
            pairs=self.pairs,
            pair_rng=pair_rng,
            goal_route=self.goal_route,
            later_rng=later_rng,
        )

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_set"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)


def worker_context(method: str = "forkserver") -> multiprocessing.context.BaseContext:
    """Start method of data-loader workers: ``forkserver`` by default, ``spawn`` where that
    is unavailable. The trainer is multi-threaded (torch's pools) and may hold a CUDA context
    when workers start, and ``fork`` would copy both; :class:`StepBatches` pickles without its
    frames, so a fresh worker costs an import and a reopening of the memory maps."""
    available = multiprocessing.get_all_start_methods()
    context = multiprocessing.get_context(method if method in available else "spawn")
    if context.get_start_method() == "forkserver":
        # Imported once by the server, so that workers fork with torch already loaded.
        context.set_forkserver_preload([__name__])
    return context


def batch_loader(
    batches: StepBatches,
    *,
    start: int,
    stop: int,
    num_workers: int = 0,
    pin_memory: bool = False,
    prefetch_factor: int = 4,
    multiprocessing_context: str = "forkserver",
) -> DataLoader[Batch]:
    """Batches ``start .. stop - 1`` in order, assembled by ``num_workers`` processes with
    ``prefetch_factor`` batches in flight each (``0`` workers: on the calling thread)."""
    if not 0 <= start <= stop:
        raise ValueError("need 0 <= start <= stop")
    batches.episode_set  # noqa: B018 - validates the episodes before any worker starts
    options: dict[str, Any] = {}
    if num_workers > 0:
        options["prefetch_factor"] = prefetch_factor
        options["multiprocessing_context"] = worker_context(multiprocessing_context)
    # Its own generator: an iterator draws its workers' base seed from it, which would
    # otherwise advance the global torch stream that a training state saves and restores.
    return DataLoader(
        batches,
        batch_size=None,
        sampler=range(start, stop),
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=torch.Generator().manual_seed(batches.seed),
        **options,
    )
