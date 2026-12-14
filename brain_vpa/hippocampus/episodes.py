# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Tagging while awake: episodes, salience (Eq. 13) and sleep pressure.

An episode ``eps_i`` is a maximal run of consecutive records carrying the ``EPISODE`` flag: it
starts at the first sign of trouble (a stall, an interrupt) and ends shortly after progress
resumes. ``HippocampusWriter`` is the online part of the hippocampus. It runs beside the fast
loop, never inside it: it drains the bounded log ring, the hippocampus subscription of the
I-bus and the ring of cortical traces, appends to the store, closes episodes and publishes the
accumulated salience as sleep pressure for the governor.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from ..contracts.buses import DBus, IBusSubscription, LatestValue, SpscRing
from ..contracts.packets import InterruptCause
from ..contracts.rules import CorticalTrace, rule_to_json
from ..contracts.world import StepFlags, StepRecord
from .store import EpisodicStore

__all__ = [
    "Episode",
    "EpisodeBook",
    "HippocampusWriter",
    "SalienceWeights",
    "episode_runs",
    "salience",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class SalienceWeights:
    """Weights of Eq. (13).

    Attributes:
        w_sigma, w_cortical, w_shield, w_novelty: ``w_sigma, w_c, w_Pi, w_nu``.
        sigma_crit: critical dispersion used to normalise ``sigma_bar``.
    """

    w_sigma: float = 1.0
    w_cortical: float = 2.0
    w_shield: float = 1.0
    w_novelty: float = 1.0
    sigma_crit: float = 0.30


def salience(
    weights: SalienceWeights,
    *,
    max_sigma_bar: float,
    cortical: bool,
    shield_fraction: float,
    novelty: float = 0.0,
) -> float:
    """Eq. (13): ``w_sigma max_t sigma_bar / sigma_crit + w_c 1[cortical] + w_Pi #shield / L
    + w_nu nu``."""
    return (
        weights.w_sigma * max_sigma_bar / weights.sigma_crit
        + weights.w_cortical * float(cortical)
        + weights.w_shield * shield_fraction
        + weights.w_novelty * novelty
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class Episode:
    """Index entry of one episode record ``eps_i``.

    Attributes:
        episode_id: running number.
        start, stop: record range ``[start, stop)`` in the store.
        t_start_us, t_end_us: time span [us].
        causes: names of the interrupt causes raised during the episode.
        epochs: interrupt epochs raised during the episode.
        cortical: a cortical plan was installed during the episode (cortical recovery).
        outcome: ``o_i``: the recovery ended with a milestone advance and a quiet shield.
        max_sigma_bar: largest filtered dispersion in the episode.
        shield_fraction: share of steps with the shield active.
        salience: ``s_i`` of Eq. (13); the novelty term is added offline.
        rule: candidate rule from the cortical trace, as JSON, or ``None``.
        consolidated: the episode has been used by a committed consolidation cycle.
    """

    episode_id: int
    start: int
    stop: int
    t_start_us: int
    t_end_us: int
    causes: tuple[str, ...]
    epochs: tuple[int, ...]
    cortical: bool
    outcome: bool
    max_sigma_bar: float
    shield_fraction: float
    salience: float
    rule: dict[str, Any] | None = None
    consolidated: bool = False

    @property
    def length(self) -> int:
        return self.stop - self.start


def episode_runs(
    flags: npt.NDArray[np.uint16], t_us: npt.NDArray[np.int64], max_gap_us: int
) -> list[tuple[int, int]]:
    """Maximal runs ``[start, stop)`` of consecutive ``EPISODE`` records; a time gap larger
    than ``max_gap_us`` also ends a run."""
    marked = (flags & np.uint16(int(StepFlags.EPISODE))) != 0
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i in range(marked.shape[0]):
        gap = start is not None and i > 0 and int(t_us[i] - t_us[i - 1]) > max_gap_us
        if start is not None and (not marked[i] or gap):
            runs.append((start, i))
            start = None
        if marked[i] and start is None:
            start = i
    if start is not None:
        runs.append((start, int(marked.shape[0])))
    return runs


class EpisodeBook:
    """Persistent list of episodes (one JSON object per line)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.episodes: list[Episode] = []
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    data = json.loads(line)
                    data["causes"] = tuple(data["causes"])
                    data["epochs"] = tuple(data["epochs"])
                    self.episodes.append(Episode(**data))

    def __len__(self) -> int:
        return len(self.episodes)

    def add(self, episode: Episode) -> None:
        self.episodes.append(episode)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(asdict(episode)) + "\n")

    def rewrite(self, episodes: list[Episode]) -> None:
        """Replace the book (used to mark episodes as consolidated)."""
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(
            "".join(json.dumps(asdict(e)) + "\n" for e in episodes), encoding="utf-8"
        )
        temporary.replace(self.path)
        self.episodes = list(episodes)


class HippocampusWriter:
    """Online hippocampus; call it periodically from its own thread or the lockstep background.

    Args:
        store: the episodic store (this object is its only writer).
        book: the episode index.
        log: ring of step records written by the fast loop.
        interrupts: hippocampus subscription of the I-bus.
        traces: ring of cortical traces written by the cortex side.
        dbus: read-only access to the active plan, to keep its replay context.
        sleep_pressure: published here; accumulated salience since the last consolidation.
        weights: weights of Eq. (13).
        max_gap_us: largest time gap inside one episode [us].
        quiet_tail: final records of an episode that must be free of shield activity.
    """

    def __init__(
        self,
        store: EpisodicStore,
        book: EpisodeBook,
        *,
        log: SpscRing[StepRecord],
        interrupts: IBusSubscription | None = None,
        traces: SpscRing[CorticalTrace] | None = None,
        dbus: DBus | None = None,
        sleep_pressure: LatestValue[float] | None = None,
        weights: SalienceWeights | None = None,
        max_gap_us: int = 200_000,
        quiet_tail: int = 3,
    ) -> None:
        self._store = store
        self._book = book
        self._log = log
        self._interrupts = interrupts
        self._traces = traces
        self._dbus = dbus
        self._pressure_box = sleep_pressure
        self._weights = weights if weights is not None else SalienceWeights()
        self._max_gap_us = max_gap_us
        self._quiet_tail = quiet_tail
        self._open: list[StepRecord] = []
        self._open_start = 0
        self._causes: dict[int, InterruptCause] = {}
        self._rules: dict[int, dict[str, Any]] = {}
        self._saved_plans: set[int] = set()
        self.pressure = float(sum(e.salience for e in book.episodes if not e.consolidated))
        self.records = 0

    def reset_pressure(self) -> None:
        """Called after a consolidation cycle."""
        self.pressure = 0.0
        if self._pressure_box is not None:
            self._pressure_box.publish(0.0)

    def _close_episode(self) -> None:
        records = self._open
        if not records:
            return
        flags = [r.flags for r in records]
        epochs = sorted({r.epoch for r in records if r.flags & StepFlags.INTERRUPT})
        cortical = any(f & StepFlags.CORTICAL for f in flags)
        advanced = any(f & StepFlags.MILESTONE for f in flags)
        tail = flags[-self._quiet_tail :]
        quiet = not any(f & StepFlags.SHIELD_ACTIVE for f in tail)
        max_sigma = max(r.sigma_bar for r in records)
        shield = sum(1 for f in flags if f & StepFlags.SHIELD_ACTIVE) / len(flags)
        rule = next((self._rules[j] for j in reversed(epochs) if j in self._rules), None)
        episode = Episode(
            episode_id=len(self._book),
            start=self._open_start,
            stop=self._open_start + len(records),
            t_start_us=records[0].t_us,
            t_end_us=records[-1].t_us,
            causes=tuple(self._causes[j].name for j in epochs if j in self._causes),
            epochs=tuple(epochs),
            cortical=cortical,
            outcome=advanced and quiet,
            max_sigma_bar=float(max_sigma),
            shield_fraction=float(shield),
            salience=salience(
                self._weights, max_sigma_bar=max_sigma, cortical=cortical, shield_fraction=shield
            ),
            rule=rule,
        )
        self._book.add(episode)
        self.pressure += episode.salience
        self._open = []

    def __call__(self, now_us: int) -> None:
        """Drain the rings (bounded work per call); ``now_us`` is unused but keeps the
        signature of a lockstep background party."""
        if self._interrupts is not None:
            for packet in self._interrupts.drain():
                self._causes[packet.j] = packet.cause
        if self._traces is not None:
            for trace in self._traces.drain():
                if trace.rule is not None:
                    self._rules[trace.epoch] = rule_to_json(trace.rule)
        if self._dbus is not None:
            plan = self._dbus.active()
            if plan is not None and plan.k not in self._saved_plans:
                self._store.save_plan(plan)
                self._saved_plans.add(plan.k)
        for record in self._log.drain(1_024):
            index = self._store.append(record)
            self.records += 1
            in_episode = bool(record.flags & StepFlags.EPISODE)
            gap = bool(self._open) and record.t_us - self._open[-1].t_us > self._max_gap_us
            if self._open and (not in_episode or gap):
                self._close_episode()
            if in_episode:
                if not self._open:
                    self._open_start = index
                self._open.append(record)
        if self._pressure_box is not None:
            self._pressure_box.publish(self.pressure)

    def close(self) -> None:
        """Close an open episode and flush the store (end of a mission)."""
        self._close_episode()
        self._store.flush()
        if self._pressure_box is not None:
            self._pressure_box.publish(self.pressure)
