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
``snapshot``        (T,) i8, optional       index of the frame whose latent was the snapshot
                                            ``z_snap`` of the goal packet active at each
                                            decision (own index without one; Milestone 13)
``pose``            (T, 4) f4, optional     vehicle pose ``(x, y, z, yaw)`` [m, m, m, rad] in
                                            the odometry frame (privileged: builds run-time
                                            goal features for training, never a model input)
``waypoint``        (T, 4) f4, optional     waypoint of the milestone active at each decision
                                            (NaN without one)
``milestone_active`` (T,) bool, optional    a milestone was active: a plan, not complete, not
                                            terminal (the decisions DAgger labels with the
                                            expert's command; Milestone 16, D15)
==================  ======================  ===============================================

Shards written before ``pose`` and ``waypoint`` became fields carry the same arrays as the
extras ``x_pose`` and ``x_waypoint``; :meth:`Episode.load` reads those. Shards written before
``milestone_active`` carry the fast loop's hold flag ``x_hold``, and :meth:`Episode.load`
derives it: a decision without an active milestone is one with the hold label that the runtime
held (:func:`derive_milestone_active`; exact on run 5's shards, J37).

Frames are consecutive decisions at the decision period. The goal latent of a sample is the
encoding of the milestone frame (hindsight goals), so no goal images need to be stored.
Mount a directory of such files and pass it as ``--data``.

Run-time goals (Milestone 13). The cortex plans every remaining milestone in one packet,
and the composer projects each from the packet's snapshot: ``P_down(c_text, z_snap, g)`` with
``g`` the milestone waypoint's goal feature at the snapshot pose. :meth:`Episode.route_goals`
gives that route for any decision: its snapshot frame and ``g`` (from ``pose`` and
``waypoint`` with the embodiment's vectorised goal feature). An episode without poses, or a
set without the goal-feature function, takes the snapshot at the first frame of the
decision's milestone segment, where the goal slots of ``S`` hold ``g`` exactly. Every batch
carries the state at each sample's milestone frame (whether the milestone was reached). With
``goal_route`` it also carries the snapshot frame and ``g`` of each sample (Stage 2 on the
run-time goal); with ``later_goal`` a later decision ``t' >= t`` of the sample's episode,
drawn uniformly, whose milestone frame, state there and goal feature at the sample's pose
form ``P_down``'s training triple (instruction, current latent, later milestone latent; G1).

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
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor

from ..contracts.packets import InterfaceSpec
from ..embodiments.rendering import LEGACY_RENDERER, RECORDED_RENDERERS

__all__ = [
    "LEGACY_NAMES",
    "Batch",
    "Episode",
    "EpisodeSet",
    "GoalFeatures",
    "PairSampling",
    "dataset_renderer",
    "derive_milestone_active",
    "load_episodes",
    "shard_renderer",
    "synthetic_episode",
    "synthetic_episodes",
    "write_synthetic_dataset",
]

REQUIRED = ("views", "state", "action", "u", "c_text", "milestone")
OPTIONAL = (
    "expert_action",
    "shield_active",
    "geometry",
    "task_state",
    "snapshot",
    "pose",
    "waypoint",
    "milestone_active",
)
#: Where shards written before a field existed keep the same array.
LEGACY_NAMES = {"pose": "x_pose", "waypoint": "x_waypoint"}
#: Vectorised goal feature of an embodiment: poses and waypoints ``(N, 4)`` to ``(N, d_goal)``
#: float32 (zeros where a waypoint is not finite), e.g.
#: :func:`~brain_vpa.embodiments.quadrotor.planar_goal_features`.
GoalFeatures = Callable[[npt.NDArray[np.float32], npt.NDArray[np.float32]], npt.NDArray[np.float32]]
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
    "snapshot": np.dtype(np.int64),
    "pose": np.dtype(np.float32),
    "waypoint": np.dtype(np.float32),
    "milestone_active": np.dtype(np.bool_),
}
#: The primitive label of a decision without an active milestone (``eval.dagger``: the hold).
HOLD_LABEL = 0


def derive_milestone_active(u: npt.ArrayLike, x_hold: npt.ArrayLike) -> npt.NDArray[np.bool_]:
    """``milestone_active`` of a shard written before Milestone 16, from its labels ``u`` and
    the fast loop's hold flag ``x_hold`` ``(T,)``: a decision had no active milestone where
    it carries the hold label and the runtime held it (D15, approved 2026-12-29).

    DAgger labels every decision with an active milestone with the expert's command, also
    where the fast loop held at L3 (D1), and gives the others the hold. So a decision without
    an active milestone always has both; the converse fails only at an L3 wait whose expert
    command is itself a hold, and run 5's shards have none (every hold label there follows
    the episode's last move label, J37)."""
    labels = np.asarray(u, dtype=np.int64).reshape(-1)
    held = np.asarray(x_hold, dtype=np.bool_).reshape(-1)
    if labels.shape != held.shape:
        raise ValueError(f"u has {labels.shape[0]} decisions, x_hold {held.shape[0]}")
    out: npt.NDArray[np.bool_] = ~((labels == HOLD_LABEL) & held)
    return out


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
    snapshot: npt.NDArray[np.int64] | None = None
    pose: npt.NDArray[np.float32] | None = None
    waypoint: npt.NDArray[np.float32] | None = None
    milestone_active: npt.NDArray[np.bool_] | None = None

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
        if self.milestone_active is not None and self.milestone_active.shape != (t,):
            raise ValueError("milestone_active must have one entry per decision")
        if self.task_state is not None and self.task_state.shape[0] != t:
            raise ValueError("task_state must have one row per decision")
        if self.snapshot is not None and (
            self.snapshot.shape != (t,)
            or (t and (int(self.snapshot.min()) < 0 or int(self.snapshot.max()) >= t))
        ):
            raise ValueError("snapshot must hold one frame index into the episode per decision")
        for name in ("pose", "waypoint"):
            value = getattr(self, name)
            if value is not None and value.shape != (t, 4):
                raise ValueError(f"{name}: expected shape {(t, 4)}, got {value.shape}")

    def snapshots(self) -> npt.NDArray[np.int64]:
        """Snapshot frame of every decision: :attr:`snapshot`, or for shards written before
        it, the first frame of the decision's milestone segment (:meth:`segment_starts`)."""
        if self.snapshot is not None:
            return np.asarray(self.snapshot, dtype=np.int64)
        return self.segment_starts()

    def segment_starts(self) -> npt.NDArray[np.int64]:
        """First frame of every decision's milestone segment (a run of equal ``milestone``
        entries; a decision without a milestone is its own)."""
        milestone = np.asarray(self.milestone, dtype=np.int64)
        t_len = milestone.shape[0]
        start = np.arange(t_len, dtype=np.int64)
        same = np.zeros(t_len, dtype=np.bool_)
        same[1:] = milestone[1:] == milestone[:-1]
        # Forward-fill the index of each run's first frame.
        first = np.where(same, 0, start)
        return np.maximum.accumulate(first)

    def has_route(self, goal_features: GoalFeatures | None) -> bool:
        """Whether the run-time goal route can be rebuilt from poses (module docstring)."""
        return goal_features is not None and self.pose is not None and self.waypoint is not None

    def route_goals(
        self,
        steps: npt.ArrayLike,
        *,
        goal_idx: Sequence[int],
        goal_features: GoalFeatures | None = None,
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]:
        """The run-time goal route of decisions ``steps``: their snapshot frames ``(N,)`` and
        the goal feature ``(N, d_goal)`` each one's milestone waypoint has at its snapshot pose,
        what the composer gives ``P_down`` (module docstring). Without a route
        (:meth:`has_route`), the snapshot is the segment's first frame and the feature the goal
        slots ``goal_idx`` of ``S`` there."""
        index = np.asarray(steps, dtype=np.int64).reshape(-1)
        if self.has_route(goal_features):
            assert goal_features is not None and self.pose is not None
            assert self.waypoint is not None
            snaps = self.snapshots()[index]
            features = goal_features(
                np.asarray(self.pose[snaps], dtype=np.float32),
                np.asarray(self.waypoint[index], dtype=np.float32),
            )
            return snaps, np.asarray(features, dtype=np.float32)
        snaps = self.segment_starts()[index]
        slots = list(goal_idx)
        return snaps, np.asarray(self.state[snaps][:, slots], dtype=np.float32)

    def later_goals(
        self,
        steps: npt.ArrayLike,
        rng: np.random.Generator,
        *,
        goal_idx: Sequence[int],
        goal_features: GoalFeatures | None = None,
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]:
        """``P_down``'s triples for decisions ``steps``: a later decision ``t'`` drawn
        uniformly from ``t .. T - 1`` and the goal feature its milestone waypoint has at the pose
        of ``t`` (module docstring). Returns ``t'`` ``(N,)`` and the features ``(N, d_goal)``.
        Without a route (:meth:`has_route`), ``t' = t`` and the feature is ``S``'s goal slots."""
        index = np.asarray(steps, dtype=np.int64).reshape(-1)
        if not self.has_route(goal_features):
            slots = list(goal_idx)
            return index.copy(), np.asarray(self.state[index][:, slots], dtype=np.float32)
        assert goal_features is not None and self.pose is not None
        assert self.waypoint is not None
        span = len(self) - index
        later = index + np.minimum((rng.random(index.shape[0]) * span).astype(np.int64), span - 1)
        features = goal_features(
            np.asarray(self.pose[index], dtype=np.float32),
            np.asarray(self.waypoint[later], dtype=np.float32),
        )
        return later, np.asarray(features, dtype=np.float32)

    def save(self, path: str | Path) -> None:
        arrays = {name: getattr(self, name) for name in REQUIRED}
        arrays.update({n: getattr(self, n) for n in OPTIONAL if getattr(self, n) is not None})
        np.savez_compressed(path, **arrays)

    @staticmethod
    def load(path: str | Path) -> Episode:
        """Read one shard. Every array but ``views`` is cast to its canonical dtype
        (:data:`DTYPES`); ``views`` keeps its own, so that :meth:`check` refuses frames that
        are not ``uint8`` instead of wrapping them. A shard without ``milestone_active`` but
        with ``x_hold`` gets it derived (:func:`derive_milestone_active`)."""
        with np.load(path) as data:
            missing = [name for name in REQUIRED if name not in data.files]
            if missing:
                raise ValueError(f"{path}: missing arrays {missing}")
            present = {n: n for n in (*REQUIRED, *OPTIONAL) if n in data.files}
            for name, legacy in LEGACY_NAMES.items():
                if name not in present and legacy in data.files:
                    present[name] = legacy
            arrays = {
                n: data[key] if n == "views" else data[key].astype(DTYPES[n], copy=False)
                for n, key in present.items()
            }
            if "milestone_active" not in arrays and "x_hold" in data.files:
                arrays["milestone_active"] = derive_milestone_active(arrays["u"], data["x_hold"])
        return Episode(**arrays)


VIEW_FIELDS = ("views", "views_next", "views_goal", "views_pair", "views_snap", "views_later")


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
        milestone_active: ``(B,)`` bool, a milestone was active at the sample (``True`` where
            its episode has no record); Stage 2's ``selector_decisions: active`` trains the
            selector on these samples only (D15).
        shield: ``(B,)`` bool; geometry: ``(B, 3 + n_sec)`` or ``None``;
        task_state: ``(B, d_y)`` or ``None``.
        views_pair, task_state_pair: the Eq. (30) partner of each sample, from its own
            episode (``(B, B_v, C, H, W)``, ``(B, d_y)``), and pair_near: ``(B,)`` bool, drawn
            near; ``None`` without a :class:`PairSampling` or task states.
        views_snap, goal_snap: frame of each sample's snapshot ``(B, B_v, C, H, W)`` and the
            goal feature of its milestone there ``(B, d_goal)`` (:meth:`Episode.route_goals`);
            ``None`` without ``goal_route``.
        state_goal: ``S`` at each sample's milestone frame ``(B, d_s)``.
        views_later, state_later, goal_later: ``P_down``'s triple of each sample
            (:meth:`Episode.later_goals`): the milestone frame of a later decision, ``S``
            there (whether it was reached) and the goal feature of its waypoint at the
            sample's pose; ``None`` without ``later_goal``.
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
    views_snap: Tensor | None = None
    goal_snap: Tensor | None = None
    state_goal: Tensor | None = None
    views_later: Tensor | None = None
    state_later: Tensor | None = None
    goal_later: Tensor | None = None
    milestone_active: Tensor | None = None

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

    def __init__(
        self,
        episodes: Sequence[Episode],
        spec: InterfaceSpec,
        *,
        nu: int,
        goal_features: GoalFeatures | None = None,
    ) -> None:
        if not episodes:
            raise ValueError("no episodes")
        self.spec = spec
        self.nu = nu
        #: The embodiment's vectorised goal feature (run-time goal routes; module docstring).
        self.goal_features = goal_features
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
        self.has_milestone_active = all(e.milestone_active is not None for e in self._episodes)
        self._reach = reach

    def __len__(self) -> int:
        return int(self._index.shape[0])

    def active_steps(self) -> int:
        """Usable steps with an active milestone (``Episode.milestone_active``; a step of an
        episode without the record counts as active, as in :meth:`batch`)."""
        total = 0
        for episode in self._episodes:
            usable = max(len(episode) - self._reach, 0)
            if episode.milestone_active is None:
                total += usable
            else:
                total += int(np.count_nonzero(episode.milestone_active[:usable]))
        return total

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
        goal_route: bool = False,
        later_rng: np.random.Generator | None = None,
    ) -> Batch:
        """Assemble the samples with indices ``picks`` into the usable-step index.

        ``raw_views`` keeps the frames as ``uint8`` (the transport form of :class:`Batch`).
        With ``pairs`` (and task states), each sample also gets its Eq. (30) partner from its
        own episode, drawn with ``pair_rng``. With ``goal_route``, the frame of its snapshot
        and its run-time goal feature there; with ``later_rng``, ``P_down``'s triple drawn with
        that generator (module docstring).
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
        active = [
            bool(e.milestone_active[t]) if e.milestone_active is not None else True
            for e, t in samples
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
        views_snap = goal_snap = views_later = state_later = goal_later = None
        state_goal = torch.from_numpy(
            np.stack([e.state[int(e.milestone[t])] for e, t in samples])
        ).float()
        goal_idx = self.spec.goal_state_idx
        if goal_route:
            routes = [
                e.route_goals([t], goal_idx=goal_idx, goal_features=self.goal_features)
                for e, t in samples
            ]
            frames = torch.from_numpy(
                np.stack([e.views[int(s[0])] for e, (s, _) in zip(episodes, routes, strict=True)])
            )
            views_snap = frames if raw_views else frames.float().div_(255.0)
            goal_snap = torch.from_numpy(np.concatenate([g for _, g in routes]))
        if later_rng is not None:
            triples = [
                e.later_goals([t], later_rng, goal_idx=goal_idx, goal_features=self.goal_features)
                for e, t in samples
            ]
            targets_later = [
                int(e.milestone[int(t2[0])]) for e, (t2, _) in zip(episodes, triples, strict=True)
            ]
            frames = torch.from_numpy(
                np.stack([e.views[f] for e, f in zip(episodes, targets_later, strict=True)])
            )
            views_later = frames if raw_views else frames.float().div_(255.0)
            state_later = torch.from_numpy(
                np.stack([e.state[f] for e, f in zip(episodes, targets_later, strict=True)])
            ).float()
            goal_later = torch.from_numpy(np.concatenate([g for _, g in triples]))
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
            views_snap=views_snap,
            goal_snap=goal_snap,
            state_goal=state_goal,
            views_later=views_later,
            state_later=state_later,
            goal_later=goal_later,
            milestone_active=torch.tensor(active, dtype=torch.bool),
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
    if version not in RECORDED_RENDERERS:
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
    views = rng.integers(0, 256, size=(t, spec.n_views, *spec.obs_shape), dtype=np.uint8)
    state = rng.standard_normal((t, spec.d_state)).astype(np.float32)
    u = rng.integers(0, spec.n_primitives, size=t).astype(np.int64)
    c_text = rng.standard_normal(spec.d_text).astype(np.float32)
    task_state = np.cumsum(rng.standard_normal((t, 3)) * 0.1, axis=0).astype(np.float32)
    # The goal route draws nothing from rng (later episodes stay as they were): one packet,
    # planned at frame 0, whose one milestone is the last frame's position. Nor does
    # milestone_active: as in DAgger data, a decision without an active milestone carries the
    # hold label, here every one that does.
    pose = np.column_stack([task_state, np.zeros(t, dtype=np.float32)])
    return Episode(
        views=views,
        state=state,
        action=action,
        u=u,
        c_text=c_text,
        milestone=np.full(t, t - 1, dtype=np.int64),
        expert_action=expert,
        shield_active=shield,
        geometry=geometry.astype(np.float32),
        task_state=task_state,
        snapshot=np.zeros(t, dtype=np.int64),
        pose=pose,
        waypoint=np.repeat(pose[-1:], t, axis=0),
        milestone_active=u != HOLD_LABEL,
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
