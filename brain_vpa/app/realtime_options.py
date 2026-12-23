# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Command-line options of a flying process, shared by the tools that fly missions.

* The interpreter (Milestone 14, phase D): the tools that fly the ``px4_gazebo`` plant
  (``brain-vpa-collect``, ``-eval``, ``-calibrate-wake``, through
  :mod:`brain_vpa.app.gazebo_plant`) and ``brain-vpa-sitl --record``. What they set:
  :class:`~brain_vpa.runtime.interpreter.RealtimeSettings`.
* Where the fast-loop models run (Milestone 14, E0): ``--device`` and ``--precision`` on the
  same tools, on any plant. What they set:
  :class:`~brain_vpa.runtime.placement.InferencePlacement`.
"""

from __future__ import annotations

import argparse
import dataclasses

from ..runtime.interpreter import GC_MODES, RealtimeSettings
from ..runtime.placement import PRECISIONS, InferencePlacement

__all__ = [
    "add_inference_arguments",
    "add_realtime_arguments",
    "inference_placement",
    "realtime_settings",
]

#: ``(option attribute, RealtimeSettings field)`` of the interpreter's options.
_REALTIME = (
    ("gc", "gc"),
    ("switch_interval_us", "switch_interval_us"),
    ("affinity_reserve", "affinity_reserve"),
    ("shadow_every", "shadow_every"),
)


def add_realtime_arguments(group: argparse._ArgumentGroup) -> None:
    """The flying process's interpreter options (phase D)."""
    group.add_argument(
        "--gc",
        choices=GC_MODES,
        help="the garbage collector while flying: default (as CPython runs it), freeze (freeze "
        "everything alive after the first warm-up), flight (freeze, and no automatic collection "
        "while a stack flies; one collection after each flight)",
    )
    group.add_argument(
        "--switch-interval-us",
        type=int,
        help="the interpreter's switch interval [us] (default: the interpreter's, 5000)",
    )
    group.add_argument(
        "--affinity-reserve",
        type=int,
        help="reserve the last R CPUs for the threads that write commands (reflex, hold writer, "
        "MAVLink I/O; simulator instance I on reserved CPU I mod R); everything else, the "
        "simulators included, runs on the others (default 0: no affinity)",
    )
    group.add_argument(
        "--shadow-every",
        type=int,
        help="the depth shadow takes every n-th camera frame; 0 turns it off (default 1)",
    )


def realtime_settings(args: argparse.Namespace, base: RealtimeSettings) -> RealtimeSettings | None:
    """``base`` with the interpreter options given; None if none was."""
    given = {
        key: getattr(args, name) for name, key in _REALTIME if getattr(args, name, None) is not None
    }
    if not given:
        return None
    try:
        return dataclasses.replace(base, **given)
    except ValueError as exc:
        raise SystemExit(f"real-time settings: {exc}") from None


def add_inference_arguments(group: argparse._ArgumentGroup | argparse.ArgumentParser) -> None:
    """Where the fast-loop models run (E0)."""
    group.add_argument(
        "--device",
        help="where the fast-loop models run: cpu (default) or cuda (cuda:N); on CUDA in strict "
        "FP32 (TF32 off, cuDNN deterministic), the inputs and results moved per decision",
    )
    group.add_argument(
        "--precision",
        choices=tuple(PRECISIONS),
        help="the models' floating-point type: fp32 (default) or fp16 (the latent scale stays "
        "FP32; measured in E0, not flown in run 5)",
    )


def inference_placement(
    args: argparse.Namespace, base: InferencePlacement
) -> InferencePlacement | None:
    """``base`` with ``--device`` and ``--precision`` where given; None if neither was."""
    given = {
        key: getattr(args, key)
        for key in ("device", "precision")
        if getattr(args, key, None) is not None
    }
    if not given:
        return None
    try:
        return dataclasses.replace(base, **given)
    except ValueError as exc:
        raise SystemExit(f"inference placement: {exc}") from None
