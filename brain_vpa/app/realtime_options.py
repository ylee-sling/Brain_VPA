# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Command-line options of a flying process's interpreter (Milestone 14, phase D), shared by
the tools that fly the ``px4_gazebo`` plant (``brain-vpa-collect``, ``-eval``,
``-calibrate-wake``, through :mod:`brain_vpa.app.gazebo_plant`) and by ``brain-vpa-sitl
--record``. What they set: :class:`~brain_vpa.runtime.interpreter.RealtimeSettings`.
"""

from __future__ import annotations

import argparse
import dataclasses

from ..runtime.interpreter import GC_MODES, RealtimeSettings

__all__ = ["add_realtime_arguments", "realtime_settings"]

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
