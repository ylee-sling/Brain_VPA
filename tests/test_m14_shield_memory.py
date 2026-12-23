# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 14, D3: the shield's point memory walked with reused keys and one array.

``BarrierShield`` remembers 256 obstacle points (Eq. 8's reference shield). A depth memory hands
it the same points from one camera frame to the next while it ticks twice as often, so it reuses
the rounded keys of a repeated observation instead of rounding every coordinate again, and keeps
its memory as one array. Every observation is still walked, so nothing it computes changes: the
outputs and the memory equal the walk as it was before (control: skipping a repeat does not).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from brain_vpa.amygdala.shield import BarrierShield
from brain_vpa.config import StackConfig
from brain_vpa.contracts import InterfaceSpec
from brain_vpa.contracts.world import F64, Pose, ShieldObservation


class _ReferenceShield(BarrierShield):
    """The shield's memory as it was before D3: walked on every call."""

    def _active(self, obs: ShieldObservation, params: Any) -> F64:
        for point in obs.obstacles_m:
            key = (round(float(point[0]), 3), round(float(point[1]), 3), round(float(point[2]), 3))
            if key not in self._memory:
                if len(self._memory) >= self._capacity:
                    del self._memory[next(iter(self._memory))]
                self._memory[key] = np.array(point, dtype=np.float64)
        if not self._memory:
            return np.zeros((0, 3), dtype=np.float64)
        points = np.stack(list(self._memory.values()))
        near = np.linalg.norm(points - obs.pose.position_m[None, :], axis=1) <= params.sense_range_m
        return np.asarray(points[near], dtype=np.float64)


class _SkipsRepeats(BarrierShield):
    """A wrong shortcut (the control): an observation equal to the last one is not walked."""

    def _active(self, obs: ShieldObservation, params: Any) -> F64:
        obstacles, last = obs.obstacles_m, self._remembered
        if last is None or last.shape != obstacles.shape or not np.array_equal(last, obstacles):
            for row, point in zip(obstacles.tolist(), obstacles, strict=True):
                key = (round(row[0], 3), round(row[1], 3), round(row[2], 3))
                if key not in self._memory:
                    if len(self._memory) >= self._capacity:
                        del self._memory[next(iter(self._memory))]
                    self._memory[key] = np.array(point, dtype=np.float64)
            self._remembered = obstacles
        if not self._memory:
            return np.zeros((0, 3), dtype=np.float64)
        points = np.stack(list(self._memory.values()))
        near = np.linalg.norm(points - obs.pose.position_m[None, :], axis=1) <= params.sense_range_m
        return np.asarray(points[near], dtype=np.float64)


def _trace(cls: type[BarrierShield], spec: InterfaceSpec, seed: int) -> list[bytes]:
    cfg = StackConfig()
    shield = cls(spec, cfg.shield, tick_us=10_000)
    rng = np.random.default_rng(seed)
    out: list[bytes] = []
    points = np.zeros((0, 3))
    for tick in range(600):
        kind = rng.integers(6)
        if kind == 0:
            points = points.copy()  # the same points again (a depth memory between frames)
        elif kind == 1:
            n = int(rng.choice([0, 5, 64, 256, 300]))  # 300: more than the memory holds
            points = np.column_stack(
                [rng.uniform(-9, 9, n), rng.uniform(-9, 9, n), rng.uniform(0, 3, n)]
            )
        elif kind == 2 and points.shape[0]:
            points = np.vstack([points, points[:3] + 1e-5])  # keys that round alike
        elif kind == 3:
            points = rng.uniform(-3, 3, (5, 3))  # the known map's few points, new each tick
        elif kind == 4 and points.shape[0]:
            points = points.copy()
            points[0, 0] += 0.01  # one point moved: not the same observation
        pose = Pose(np.array([0.02 * tick, 0.01 * tick, 1.5]), 0.003 * tick)
        obs = ShieldObservation(pose, points)
        command = np.zeros(spec.d_action)
        command[list(spec.speed_idx)] = rng.uniform(-2, 2, 3)
        xi = int(rng.integers(len(cfg.shield)))
        executed, altered = shield.project(obs, command, xi)
        summary = shield.summary(obs, xi)
        held = list(shield._memory.values())  # the memory, in its order: the next ticks' input
        out.append(
            executed.tobytes()
            + bytes([altered, summary.retrace_available])
            + summary.barrier_points_body_m.tobytes()
            + summary.free_range_m.tobytes()
            + shield.backoff_command(obs, xi).tobytes()
            + (np.stack(held).tobytes() if held else b"")
        )
    return out


def test_the_shields_memory_computes_what_it_did_before(spec: InterfaceSpec) -> None:
    """Over seeded sequences (repeated, new, oversized, near-duplicate and moved points), every
    command, flag, constraint summary, back-off and the memory itself, in its order, equal the
    walk of every call with freshly rounded keys. Control: skipping a repeated observation is
    not the same (a full memory can lose points of it to its own new points, which a second
    walk puts back)."""
    for seed in (0, 1, 2):
        assert _trace(BarrierShield, spec, seed) == _trace(_ReferenceShield, spec, seed)
    assert _trace(_SkipsRepeats, spec, 0) != _trace(_ReferenceShield, spec, 0)
