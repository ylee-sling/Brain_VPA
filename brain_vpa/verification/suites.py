# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Mission suites for the promotion gate and for Stage S0 dry runs.

``LockstepSuite`` flies short waypoint missions on the mock quadrotor in virtual time, with
the full stack (shield, governor, mock cortex) and a given registry state. With
``anomalies=True`` an obstacle is placed on the straight line to the first waypoint, so the
mission needs a recovery. It is a functional harness for the consolidation pipeline; the mock
plant is not a flight simulator, and Stage S1 replaces it by PX4 SITL behind the same
``MissionSuite`` interface.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import numpy as np

from ..app.assembly import attach_cortex, attach_governor, build_stack
from ..basal_ganglia.escalation import RuleEngine
from ..config import StackConfig
from ..contracts.rules import RecoveryRule
from ..cortex.planner import MockCortex
from ..embodiments.quadrotor import MockQuadrotor
from ..hippocampus.swr.promotion import SuiteResult
from ..models import SubcorticalModels

__all__ = ["LockstepSuite"]


class LockstepSuite:
    """Simulated missions in lockstep on the mock plant.

    Args:
        cfg: stack configuration (its model section is ignored: models are passed to ``run``).
        duration_s: virtual duration of one mission [s].
        goal_distance_m: distance of the single waypoint ahead of the start [m].
        goal_tolerance_m: a mission succeeds if it ends this close to the waypoint, without
            contact and without reaching the terminal level.
    """

    def __init__(
        self,
        cfg: StackConfig | None = None,
        *,
        duration_s: float = 20.0,
        goal_distance_m: float = 4.0,
        goal_tolerance_m: float = 0.75,
    ) -> None:
        self._cfg = cfg if cfg is not None else StackConfig()
        self._duration_s = duration_s
        self._goal_m = goal_distance_m
        self._tolerance_m = goal_tolerance_m

    def _obstacles(self, rng: np.random.Generator, anomalies: bool) -> np.ndarray:
        side = rng.choice([-1.0, 1.0], size=4)
        scatter = np.column_stack(
            [rng.uniform(1.0, self._goal_m + 2.0, 4), side * rng.uniform(2.0, 4.0, 4)]
        )
        if not anomalies:
            return scatter
        blocker = np.array([[0.5 * self._goal_m, rng.uniform(-0.1, 0.1)]])
        return np.concatenate([scatter, blocker])

    def run(
        self,
        models: SubcorticalModels,
        rules: Sequence[RecoveryRule],
        *,
        seeds: Sequence[int],
        anomalies: bool,
    ) -> SuiteResult:
        success, shield, ticks, wakes, recruited, decisions = [], 0, 0, 0, 0, 0
        for seed in seeds:
            rng = np.random.default_rng(seed)
            cfg = dataclasses.replace(self._cfg, model=models.cfg, seed=int(seed))
            plant = MockQuadrotor(cfg.spec(), self._obstacles(rng, anomalies))
            stack = build_stack(
                cfg, plant, models=models, rules=RuleEngine(list(rules)) if rules else None
            )
            attach_governor(stack)
            goal = (self._goal_m, 0.0, plant.cfg.altitude_m, 0.0)
            cortex = MockCortex([goal], min_free_range_m=cfg.bus.min_free_range_m)
            attach_cortex(stack, cortex, instruction="fly to the waypoint")
            runner = stack.lockstep()
            n_ticks = round(self._duration_s * 1e6 / stack.schedule.delta_b_us)
            summary = runner.run(n_ticks, keep_reports=True)
            distance = float(np.linalg.norm(plant.position[:2] - np.array(goal[:2])))
            arrived = distance <= self._tolerance_m
            success.append(arrived and not plant.crashed and not summary.terminal)
            shield += summary.shield_interventions
            ticks += summary.ticks
            wakes += summary.interrupts
            routine = [r for r in summary.reports if not r.hold and r.level == 0]
            recruited += sum(1 for r in routine if r.u >= models.n_base)
            decisions += len(routine)
        return SuiteResult(
            success=np.array(success, dtype=np.bool_),
            shield_rate=shield / max(ticks, 1),
            false_recruitment=recruited / max(decisions, 1),
            wake_rate=wakes / max(len(seeds), 1),
        )
