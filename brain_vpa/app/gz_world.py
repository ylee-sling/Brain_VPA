# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""``brain-vpa-gz-world``: write the Gazebo world of a scenario (Milestone 14, phase B).

::

    brain-vpa-gz-world --seed 7 --out ~/brain-vpa-pilot/worlds/7
    scripts/sitl_sim.sh start -w ~/brain-vpa-pilot/worlds/7/world.sdf

The world holds the scenario's cylinders on a textured ground under a skyline, the x500 at the
scenario's start with Brain-VPA's RGB-D sensor and compass mounting, and the probe camera
(:mod:`brain_vpa.embodiments.gazebo.world`). ``world.json`` keeps the scenario (waypoints,
instruction), which ``brain-vpa-sitl --gazebo-world`` flies. PX4's world template and x500 come
from ``--px4`` (default ``$PX4`` or ``~/PX4-Autopilot``).
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path

from ..config import from_mapping, load_yaml
from ..embodiments.gazebo.world import GazeboScene, write_world
from ..embodiments.rendering import GAZEBO_RENDERER
from ..eval.scenarios import ScenarioConfig, make_scenario

__all__ = ["main", "scene_of"]


def scene_of(
    seed: int, cfg: ScenarioConfig | None = None, *, shadows: bool = True, cylinders: bool = True
) -> tuple[GazeboScene, dict[str, object]]:
    """The Gazebo scene of scenario ``seed`` and the mission to keep with it; without
    ``cylinders``, its ground and skyline only (for calibration flights)."""
    scenario = make_scenario(seed, cfg)
    obstacles = scenario.obstacles_xy if cylinders else scenario.obstacles_xy[:0]
    scene = GazeboScene(
        seed=scenario.seed,
        obstacles_xy=tuple((float(x), float(y)) for x, y in obstacles),
        obstacle_radius_m=scenario.obstacle_radius_m,
        start_xy=scenario.start_xy,
        start_yaw_rad=scenario.start_yaw_rad,
        shadows=shadows,
    )
    mission = scenario.to_json()
    mission["renderer"] = GAZEBO_RENDERER
    mission["obstacles_xy"] = [list(xy) for xy in scene.obstacles_xy]
    return scene, mission


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the Gazebo world of a scenario.")
    parser.add_argument("--seed", type=int, required=True, help="scenario seed (its world)")
    parser.add_argument("--out", type=Path, required=True, help="the world's directory")
    parser.add_argument("--config", type=Path, help="YAML with a 'scenario' block (default: none)")
    parser.add_argument(
        "--px4", type=Path, default=Path(os.environ.get("PX4", str(Path.home() / "PX4-Autopilot")))
    )
    parser.add_argument("--no-shadows", action="store_true", help="the sun casts no shadows")
    parser.add_argument(
        "--no-cylinders", action="store_true", help="ground and skyline only (calibration flights)"
    )
    args = parser.parse_args(argv)
    cfg = None
    if args.config is not None:
        block = load_yaml(args.config).get("scenario")
        cfg = from_mapping(ScenarioConfig, block or {})
    scene, mission = scene_of(
        args.seed, cfg, shadows=not args.no_shadows, cylinders=not args.no_cylinders
    )
    gz = args.px4 / "Tools" / "simulation" / "gz"
    files = write_world(
        scene,
        args.out,
        px4_models=gz / "models",
        template=gz / "worlds" / "default.sdf",
        mission=mission,
    )
    print(
        json.dumps(
            {
                "world": str(files.world),
                "seed": scene.seed,
                "cylinders": len(scene.obstacles_xy),
                "waypoints": mission["waypoints"],
                "blocked": mission["blocked"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
