# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Command-line options of the ``px4_gazebo`` plant, shared by ``brain-vpa-collect``,
``brain-vpa-eval`` and ``brain-vpa-calibrate-wake`` (Milestone 14, phase C).

``--plant px4_gazebo`` flies the missions in real time against PX4 SITL in Gazebo, on the
camera's frames (renderer 3, set for the worlds), one simulator per worker: worker ``k`` runs
``scripts/sitl_sim.sh`` instance ``--sim-instance + k``, started and stopped by the tool
(:mod:`brain_vpa.eval.realtime`). ``--simulator fake`` flies the fake PX4 and a fake camera
bridge instead, for a dry run without PX4 or Gazebo.

The flying process's interpreter (Milestone 14, phase D; :mod:`brain_vpa.runtime.interpreter`):
``--gc default|freeze|flight``, ``--switch-interval-us``, ``--affinity-reserve`` and
``--shadow-every``. What the shield reads: ``--shield-points depth|known`` (``depth`` by
default from Milestone 15, J22; a run with ``--shadow-every 0`` must say ``known``).
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path
from typing import Any

from ..embodiments.px4.config import SHIELD_POINTS
from ..embodiments.rendering import GAZEBO_RENDERER
from ..eval.realtime import GazeboPlantConfig
from .realtime_options import add_realtime_arguments, realtime_settings

__all__ = ["add_plant_arguments", "apply_plant_options"]


def add_plant_arguments(parser: argparse.ArgumentParser, *, plants: tuple[str, ...]) -> None:
    """``--plant`` and the ``px4_gazebo`` plant's options."""
    parser.add_argument(
        "--plant",
        choices=plants,
        help="what flies the missions (default: the config's, mock); px4_gazebo: PX4 SITL in "
        "Gazebo in real time on its camera's frames (renderer 3), one simulator per worker",
    )
    group = parser.add_argument_group("px4_gazebo plant (Milestone 14)")
    group.add_argument(
        "--simulator",
        choices=("script", "fake"),
        help="script: scripts/sitl_sim.sh starts Gazebo, the camera bridge and PX4 per worker "
        "(default); fake: the fake PX4 and camera bridge (a dry run without either)",
    )
    group.add_argument(
        "--sim-instance",
        type=int,
        help="simulator instance of the first worker (sitl_sim.sh -i; worker k uses I + k; "
        "UDP 14540 + I); default 0",
    )
    group.add_argument("--px4", type=Path, help="PX4-Autopilot checkout (default $PX4)")
    group.add_argument("--sim-dir", type=Path, help="sitl_sim.sh's SIM_DIR (default $SIM_DIR)")
    group.add_argument("--gz-python", help="the Python of Gazebo's bindings, for the bridge")
    group.add_argument(
        "--worlds", type=Path, help="where generated worlds are kept (~/brain-vpa-pilot/worlds)"
    )
    group.add_argument("--sitl-config", type=Path, help="adapter YAML (configs/sitl_px4.yaml)")
    group.add_argument(
        "--shield-points",
        choices=SHIELD_POINTS,
        help="what the shield reads: depth (the depth camera's memory, the nearest point of "
        "each column; default, J22; needs the depth shadow) or known (the world's cylinders, "
        "run 5's; say it to fly with --shadow-every 0)",
    )
    add_realtime_arguments(group)


def apply_plant_options(
    args: argparse.Namespace, plant: str, gazebo: GazeboPlantConfig, renderer: int
) -> dict[str, Any]:
    """The configuration changes of the plant options: ``plant``, ``gazebo`` and, for
    ``px4_gazebo``, the worlds' renderer (3); a renderer other than 3 with it is refused."""
    changes: dict[str, Any] = {}
    chosen = getattr(args, "plant", None) or plant
    if chosen != plant:
        changes["plant"] = chosen
    settings: dict[str, Any] = {}
    for name, key in (
        ("simulator", "simulator"),
        ("sim_instance", "instance"),
        ("px4", "px4"),
        ("sim_dir", "sim_dir"),
        ("gz_python", "gz_python"),
        ("worlds", "worlds"),
        ("sitl_config", "sitl_config"),
        ("shield_points", "shield_points"),
    ):
        value = getattr(args, name, None)
        if value is not None:
            settings[key] = str(value) if isinstance(value, Path) else value
    realtime = realtime_settings(args, gazebo.realtime)
    if realtime is not None:
        settings["realtime"] = realtime
    if settings:
        if chosen != "px4_gazebo":
            raise SystemExit("the px4_gazebo plant's options need --plant px4_gazebo")
        try:
            changes["gazebo"] = dataclasses.replace(gazebo, **settings)
        except ValueError as exc:  # e.g. --shield-points depth with --shadow-every 0
            raise SystemExit(f"px4_gazebo plant: {exc}") from exc
    if chosen == "px4_gazebo":
        requested = getattr(args, "renderer", None)
        if requested is not None and requested != GAZEBO_RENDERER:
            raise SystemExit(
                f"--plant px4_gazebo flies Gazebo's camera (renderer {GAZEBO_RENDERER})"
            )
        changes["renderer"] = GAZEBO_RENDERER
    elif renderer == GAZEBO_RENDERER:
        raise SystemExit(f"renderer {GAZEBO_RENDERER} is Gazebo's camera: pass --plant px4_gazebo")
    return changes
