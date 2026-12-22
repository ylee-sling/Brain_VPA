# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Deterministic mission worlds, shared by the paired runner and the DAgger collector.

A scenario is a function of its seed only, so every arm of a paired comparison flies the
same world, start and waypoints (Section 4.1). The worlds follow :class:`LockstepSuite`:
cylinders scattered beside the straight line to the goal and, with probability
``p_blocker``, one cylinder on that line, so that the mission needs a recovery.
Development and test worlds come from disjoint seed ranges.

Milestones are poses (Milestone 14): a waypoint's yaw is the bearing of the leg that
approaches it, from the start or from the previous waypoint, the heading a vehicle that flies
the route arrives with. The default worlds have one waypoint straight ahead, whose yaw stays
0, so they are the worlds of Milestone 13 bit for bit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from ..contracts.world import leg_bearing
from ..embodiments.rendering import RECORDED_RENDERERS, RENDERER_VERSION

__all__ = ["Scenario", "ScenarioConfig", "episode_seed", "make_scenario", "scenario_seeds"]

F64 = npt.NDArray[np.float64]

#: Test worlds start here, so they never coincide with development worlds.
TEST_SEED_OFFSET = 1_000_000


@dataclass(frozen=True, slots=True, kw_only=True)
class ScenarioConfig:
    """World generator.

    Attributes:
        goal_distance_m: distance of the final waypoint ahead of the start [m].
        n_waypoints: waypoints along the way; intermediate ones are offset sideways.
        side_offset_m: sideways offset of intermediate waypoints [m].
        n_scatter: cylinders beside the line to the goal.
        scatter_lateral_m: lateral distance range of those cylinders [m].
        p_blocker: probability that one cylinder sits on the line to the first waypoint.
        blocker_fraction: where along that line the blocker sits (range of fractions).
        blocker_jitter_m: lateral jitter of the blocker [m].
        obstacle_radius_m: cylinder radius [m] (must match the plant).
        waypoint_clearance_m: scattered cylinders keep this surface distance from every
            waypoint [m], so that every waypoint can be reached safely.
        altitude_m: flight altitude of the waypoints [m] (must match the plant).
        instruction: the task instruction given to the cortex.
        renderer: how the world looks to the camera: 2, the textured renderer (since
            Milestone 13; each world's seed is its texture seed), 1, the column renderer of
            Milestones 1-12 (for checkpoints trained on its frames), or 3, Gazebo's camera in
            the world's generated Gazebo world (Milestone 14; only the PX4 Gazebo plant draws
            it).
    """

    goal_distance_m: float = 4.0
    n_waypoints: int = 1
    side_offset_m: float = 1.5
    n_scatter: int = 4
    scatter_lateral_m: tuple[float, float] = (2.0, 4.0)
    p_blocker: float = 0.5
    blocker_fraction: tuple[float, float] = (0.45, 0.55)
    blocker_jitter_m: float = 0.1
    obstacle_radius_m: float = 0.3
    waypoint_clearance_m: float = 1.2
    altitude_m: float = 1.5
    instruction: str = "fly to the waypoints"
    renderer: int = RENDERER_VERSION

    def __post_init__(self) -> None:
        if self.renderer not in RECORDED_RENDERERS:
            raise ValueError(f"renderer must be one of {RECORDED_RENDERERS}, got {self.renderer}")
        if self.goal_distance_m <= 0.0 or self.n_waypoints < 1 or self.n_scatter < 0:
            raise ValueError("need a positive goal distance, waypoints >= 1, n_scatter >= 0")
        if not 0.0 <= self.p_blocker <= 1.0:
            raise ValueError("p_blocker must lie in [0, 1]")
        lo, hi = self.scatter_lateral_m
        if not 0.0 <= lo <= hi:
            raise ValueError("scatter_lateral_m must be an increasing pair of distances")
        if hi < self.side_offset_m + self.obstacle_radius_m + self.waypoint_clearance_m:
            raise ValueError("scatter_lateral_m leaves no room beside the waypoints")


@dataclass(frozen=True, slots=True, eq=False)
class Scenario:
    """One mission world.

    Attributes:
        seed: the seed it was generated from.
        obstacles_xy: cylinder centres in the odometry frame, shape ``(n, 2)`` [m].
        obstacle_radius_m: cylinder radius [m].
        waypoints: ``(x, y, z, yaw)`` in the odometry frame [m, m, m, rad]; the yaw is the
            bearing of the leg that approaches the waypoint (Milestone 14).
        start_xy, start_yaw_rad: initial pose.
        blocked: a cylinder sits on the straight line to the first waypoint.
        instruction: the task instruction.
        renderer: renderer version of the world's camera; ``seed`` is its texture seed.
    """

    seed: int
    obstacles_xy: F64
    obstacle_radius_m: float
    waypoints: tuple[tuple[float, float, float, float], ...]
    start_xy: tuple[float, float] = (0.0, 0.0)
    start_yaw_rad: float = 0.0
    blocked: bool = False
    instruction: str = "fly to the waypoints"
    renderer: int = RENDERER_VERSION

    @property
    def goal(self) -> F64:
        """The final waypoint, shape ``(4,)``."""
        return np.asarray(self.waypoints[-1], dtype=np.float64)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Scenario:
        """The scenario of :meth:`to_json` (a generated Gazebo world keeps it as its mission)."""
        return cls(
            seed=int(data["seed"]),
            obstacles_xy=np.asarray(data["obstacles_xy"], dtype=np.float64).reshape(-1, 2),
            obstacle_radius_m=float(data["obstacle_radius_m"]),
            waypoints=tuple(
                (float(w[0]), float(w[1]), float(w[2]), float(w[3])) for w in data["waypoints"]
            ),
            start_xy=(float(data["start_xy"][0]), float(data["start_xy"][1])),
            start_yaw_rad=float(data["start_yaw_rad"]),
            blocked=bool(data["blocked"]),
            instruction=str(data["instruction"]),
            renderer=int(data["renderer"]),
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "obstacles_xy": self.obstacles_xy.tolist(),
            "obstacle_radius_m": self.obstacle_radius_m,
            "waypoints": [list(w) for w in self.waypoints],
            "start_xy": list(self.start_xy),
            "start_yaw_rad": self.start_yaw_rad,
            "blocked": self.blocked,
            "instruction": self.instruction,
            "renderer": self.renderer,
        }


def make_scenario(seed: int, cfg: ScenarioConfig | None = None) -> Scenario:
    """The world of ``seed`` (a pure function of ``seed`` and ``cfg``)."""
    config = cfg if cfg is not None else ScenarioConfig()
    rng = np.random.default_rng([int(seed), 20261215])
    g, alt = config.goal_distance_m, config.altitude_m
    start_xy, start_yaw = (0.0, 0.0), 0.0
    waypoints: list[tuple[float, float, float, float]] = []
    previous, heading = start_xy, start_yaw
    for i in range(1, config.n_waypoints + 1):
        x = g * i / config.n_waypoints
        y = (
            0.0
            if i == config.n_waypoints
            else float(rng.choice([-1.0, 1.0])) * config.side_offset_m
        )
        # The yaw a vehicle arrives with when it flies the leg: its bearing.
        bearing = leg_bearing(previous, (x, y))
        heading = heading if bearing is None else bearing
        waypoints.append((x, y, alt, heading))
        previous = (x, y)
    lo, hi = config.scatter_lateral_m
    targets = np.array([w[:2] for w in waypoints], dtype=np.float64)
    keep_out = config.obstacle_radius_m + config.waypoint_clearance_m
    rows: list[F64] = []
    while len(rows) < config.n_scatter:
        side = float(rng.choice([-1.0, 1.0]))
        centre = np.array([rng.uniform(1.0, g + 2.0), side * rng.uniform(lo, hi)])
        if float(np.linalg.norm(targets - centre[None, :], axis=1).min()) >= keep_out:
            rows.append(centre)
    scatter = np.array(rows, dtype=np.float64).reshape(-1, 2)
    blocked = bool(rng.random() < config.p_blocker)
    obstacles = scatter
    if blocked:
        first = np.array(waypoints[0][:2])
        fraction = rng.uniform(*config.blocker_fraction)
        direction = first / max(float(np.linalg.norm(first)), 1e-9)
        normal = np.array([-direction[1], direction[0]])
        centre = fraction * first + rng.uniform(-1.0, 1.0) * config.blocker_jitter_m * normal
        obstacles = np.vstack([scatter, centre[None, :]])
    return Scenario(
        seed=int(seed),
        obstacles_xy=np.asarray(obstacles, dtype=np.float64).reshape(-1, 2),
        obstacle_radius_m=config.obstacle_radius_m,
        waypoints=tuple(waypoints),
        start_xy=start_xy,
        start_yaw_rad=start_yaw,
        blocked=blocked,
        instruction=config.instruction,
        renderer=config.renderer,
    )


def scenario_seeds(n: int, *, split: str = "test", base: int = 0) -> list[int]:
    """``n`` scenario seeds of the ``"dev"`` or ``"test"`` split (disjoint ranges)."""
    if n < 0:
        raise ValueError("n must be non-negative")
    if split not in ("dev", "test"):
        raise ValueError("split must be 'dev' or 'test'")
    offset = TEST_SEED_OFFSET if split == "test" else 0
    if base < 0 or base + n > TEST_SEED_OFFSET:
        raise ValueError(f"seeds must stay below {TEST_SEED_OFFSET} per split")
    return [offset + base + i for i in range(n)]


def episode_seed(seed: int, scenario_seed: int) -> int:
    """Seed of a per-episode random stream, derived from a stream seed and the scenario's."""
    return int(np.random.SeedSequence([int(seed), int(scenario_seed)]).generate_state(1)[0])
