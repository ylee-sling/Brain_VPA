# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""What held a flight: a post-flight record of where it ended and why (Milestone 15).

Milestone 14's reports kept each flight's ladder histogram, stalls and interrupts. They said what
held a flight that waited at L3, but not what kept a flight at L0 from arriving: D3's learner
timed out at L0 for the whole flight in three worlds, 3.7-4.8 m from the goal, with no gate
firing and the shield silent (Milestone 15, phase 0, part D). :func:`flight_diagnosis` reduces a
flight's recording (:class:`~brain_vpa.eval.recorder.RunLog`) to a small JSON-ready record. It
reads only what the recorder already kept, after the flight, so a flight with the record is the
flight without it.

* ``end``: the last decision. Its ladder level, the milestone it was on and whether that
  milestone's waypoint is the mission's goal, the horizontal distance and yaw error to that
  waypoint and its offset in the body frame (the pose test's box), the selected primitive, the
  hold, and how long the distance to the waypoint had not improved by ``IMPROVEMENT_M``.
* ``window``: the last ``window_s`` seconds. Measured speed (``S_t``'s velocity slots) and
  displacement; the command handed to the shield (after attenuation and the speed cap) and the
  executed one; the amygdala's attenuation, the hypothalamic speed factor and how often it bound;
  brake-and-hold, the shield, the back-off and the brainstem's holds; the decisions held and the
  primitives chosen while not held; the nearest clearance and the free range toward the active
  waypoint (``b_t``'s sector at the waypoint's body-frame bearing), and how often that range was
  below the D-bus's ``min_free_range_m`` (A3's refusal).
* ``segments``: the last ``max_segments`` milestone segments (the segments of
  :func:`milestone_segments`, as the reports count pose arrivals): the waypoint and whether it is
  the goal; the closest approach with its time, yaw error and speed; the decisions inside the
  pose test's box, those passing the pose test, the longest run of them against ``n_dw``; whether
  the gate fired; holds, primitives and the highest ladder level.
* ``plans``: the D-bus's verdicts on the cortex's packets (time, ACK or the refusal's reason,
  ``D_stale``), and ``interrupts``: the raised interrupts with their origin.
* ``stalls`` (Milestone 16): the ladder's stall declarations, each entry into L1 from L0 (the
  ladder's jumps go to L2 or L3, so every such entry is the stall clock's): their time, the
  distance and yaw error to the waypoint, whether it is the goal, and whether the vehicle was
  inside the pose test's box and passed the test; ``stalls_declared`` counts them all. Under
  D13 (c) (progress in metres) a declaration inside the box is a would-stall of C0, flown.

Times are seconds from the first decision; distances metres; angles degrees. A value that does
not exist (no waypoint, no tick in the window) is ``None``, never NaN, so the record is strict
JSON.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from ..basal_ganglia.escalation import Level
from ..contracts.buses import GoalFeedback
from .expert import PRIMITIVE_NAMES
from .missions import pose_test
from .recorder import DecisionLog, TickLog
from .registry import ARRIVAL_M

__all__ = [
    "IMPROVEMENT_M",
    "WINDOW_S",
    "flight_diagnosis",
    "milestone_segments",
    "sector_index",
]

F64 = npt.NDArray[np.float64]
I64 = npt.NDArray[np.int64]

#: The window at the end of a flight that ``window`` describes [s].
WINDOW_S = 5.0
#: A new closest distance to the active waypoint counts as an improvement by this much [m].
IMPROVEMENT_M = 0.05
#: State slots (I1): measured velocity in the heading frame, the goal offset in the body frame.
_VELOCITY = slice(0, 2)
_GOAL_XY = slice(9, 11)
_GOAL_YAW = 12


def _num(value: Any, digits: int = 3) -> float | None:
    """A finite float rounded to ``digits``, or None."""
    if value is None:
        return None
    v = float(value)
    return round(v, digits) if math.isfinite(v) else None


def _quantile(values: npt.NDArray[Any], q: float, digits: int = 3) -> float | None:
    a = np.asarray(values, dtype=np.float64)
    a = a[np.isfinite(a)]
    return None if not a.size else _num(np.quantile(a, q), digits)


def _share(flags: npt.NDArray[Any]) -> float | None:
    a = np.asarray(flags, dtype=np.bool_)
    return None if not a.size else _num(a.mean(), 4)


def _primitive(u: int) -> str:
    return PRIMITIVE_NAMES[u] if 0 <= u < len(PRIMITIVE_NAMES) else f"u{u}"


def _longest_run(flags: npt.NDArray[np.bool_]) -> int:
    best = run = 0
    for flag in flags:
        run = run + 1 if flag else 0
        best = max(best, run)
    return best


def sector_index(bearing_rad: float, n_sectors: int) -> int | None:
    """The sector of ``b_t``'s free-range histogram over ``[-pi, pi)`` (the shield's layout:
    sector ``i`` covers ``[-pi + i w, -pi + (i + 1) w)``, ``w = 2 pi / n``) that contains a
    body-frame bearing, or None for an empty histogram or a bearing that is not finite."""
    if n_sectors <= 0 or not math.isfinite(bearing_rad):
        return None
    wrapped = (bearing_rad + math.pi) % (2.0 * math.pi) - math.pi
    return min(int((wrapped + math.pi) / (2.0 * math.pi / n_sectors)), n_sectors - 1)


def milestone_segments(decisions: DecisionLog) -> tuple[I64, I64]:
    """The decisions with a milestone (``rows``) and the milestone segment of each: a segment
    ends where the goal packet or the gate's milestone changes, or decisions skip. The report's
    pointer has already moved at an advance, so the gate's milestone is ``m - advanced`` (the
    firing decision belongs to the milestone that fired). The segments of
    :func:`~brain_vpa.eval.runner.episode_metrics` (pose arrivals, the flight calibration of
    ``tau``)."""
    d = decisions
    with_goal = np.isfinite(d.goal_distance) & ~np.isnan(d.waypoint).any(axis=1)
    gate_m = d.m.astype(np.int64) - d.advanced.astype(np.int64)
    rows = np.flatnonzero(with_goal).astype(np.int64)
    fresh = np.ones(rows.shape[0], dtype=np.bool_)
    fresh[1:] = (
        (np.diff(rows) != 1)
        | (d.goal_t_snap_us[rows][1:] != d.goal_t_snap_us[rows][:-1])
        | (gate_m[rows][1:] != gate_m[rows][:-1])
    )
    segments = (np.cumsum(fresh) - 1).astype(np.int64)
    return rows, segments


def _waypoint_errors(pose: F64, waypoint: F64) -> tuple[F64, F64]:
    """Horizontal distance [m] and absolute yaw error [deg] to each row's waypoint (NaN where a
    row has none)."""
    offset = waypoint[:, :2] - pose[:, :2]
    distance = np.hypot(offset[:, 0], offset[:, 1])
    turn = (waypoint[:, 3] - pose[:, 3] + math.pi) % (2.0 * math.pi) - math.pi
    return distance, np.degrees(np.abs(turn))


def _is_goal(waypoint: F64, goal: F64) -> bool:
    return bool(np.all(np.isfinite(waypoint[:3]))) and bool(
        np.allclose(waypoint[:3], goal[:3], atol=1e-6)
    )


def _stalled_s(t_s: F64, distance: F64) -> float | None:
    """Time from the last improvement of the running closest distance by ``IMPROVEMENT_M`` to
    the last sample (None without a finite distance)."""
    finite = np.isfinite(distance)
    if not finite.any():
        return None
    times, values = t_s[finite], distance[finite]
    best, improved = float(values[0]), float(times[0])
    for time_s, value in zip(times[1:], values[1:], strict=True):
        if value <= best - IMPROVEMENT_M:
            best, improved = float(value), float(time_s)
    return _num(float(times[-1]) - improved, 2)


def flight_diagnosis(
    decisions: DecisionLog,
    ticks: TickLog,
    *,
    goal: npt.ArrayLike,
    feedback: Sequence[GoalFeedback] = (),
    yaw_rad: float | None,
    n_dw: int,
    min_free_range_m: float,
    n_sectors: int,
    window_s: float = WINDOW_S,
    max_segments: int = 6,
    max_events: int = 12,
) -> dict[str, Any]:
    """The record of the module docstring, from one flight's decision and tick logs.

    Args:
        decisions, ticks: the flight's recording.
        goal: the mission's final waypoint ``(x, y, z, yaw)``.
        feedback: the D-bus's verdicts on the cortex's packets, in order.
        yaw_rad: the pose test's yaw tolerance (None: position only).
        n_dw: the gate's debounce, against which the runs of pose-test decisions are read.
        min_free_range_m: the D-bus's minimum free range of a plan's first sector (A3).
        n_sectors: sectors of ``b_t``'s free-range histogram (the tick log's geometry).
        window_s: the window at the end of the flight [s].
        max_segments, max_events: how many of the last segments, verdicts and interrupts.
    """
    d, t = decisions, ticks
    goal4 = np.asarray(goal, dtype=np.float64).reshape(-1)
    n = len(d)
    out: dict[str, Any] = {"window_s": window_s, "decisions": n, "ticks": len(t)}
    if n == 0:
        return out
    t0 = int(d.t_us[0])
    t_s = (d.t_us.astype(np.int64) - t0) / 1e6
    distance, yaw_error = _waypoint_errors(d.pose, d.waypoint)
    # An array by construction; numpy 2.4's stubs type .all(axis=...) as scalar-or-array.
    has_waypoint: npt.NDArray[np.bool_] = np.asarray(
        np.isfinite(d.waypoint).all(axis=1), dtype=np.bool_
    )
    speed = np.hypot(d.state[:, _VELOCITY][:, 0], d.state[:, _VELOCITY][:, 1]).astype(np.float64)
    box = pose_test(d.pose, d.waypoint, radius_m=ARRIVAL_M, yaw_rad=None)
    posed = pose_test(d.pose, d.waypoint, radius_m=ARRIVAL_M, yaw_rad=yaw_rad)
    rows, segments = milestone_segments(d)

    # -- the last decision ---------------------------------------------------------------------
    last = n - 1
    final_segment_rows: npt.NDArray[np.int64] = np.zeros(0, dtype=np.int64)
    if rows.size and rows[-1] == last:
        final_segment_rows = rows[segments == segments[-1]]
    end: dict[str, Any] = {
        "t_s": _num(t_s[last], 2),
        "level": int(d.level[last]),
        "milestone": int(d.m[last]),
        "hold": bool(d.hold[last]),
        "complete": bool(d.complete[last]),
        "terminal": bool(d.terminal[last]),
        "primitive": _primitive(int(d.u[last])),
        "speed_mps": _num(speed[last]),
        "goal_distance_m": _num(math.hypot(*(d.pose[last, :2] - goal4[:2]))),
        "waypoint": None,
    }
    if has_waypoint[last]:
        end.update(
            waypoint=[_num(v) for v in d.waypoint[last]],
            waypoint_is_goal=_is_goal(d.waypoint[last], goal4),
            waypoint_distance_m=_num(distance[last]),
            waypoint_yaw_error_deg=_num(yaw_error[last], 1),
            waypoint_body_xy_m=[_num(v) for v in d.state[last, _GOAL_XY]],
            in_box=bool(box[last]),
            pose_test=bool(posed[last]),
            stalled_s=_stalled_s(t_s[final_segment_rows], distance[final_segment_rows])
            if final_segment_rows.size
            else None,
        )
    out["end"] = end

    # -- the last window_s seconds -------------------------------------------------------------
    t_end = int(d.t_us[last])
    start_us = t_end - round(window_s * 1e6)
    in_d = d.t_us >= start_us
    window: dict[str, Any] = {
        "decisions": int(in_d.sum()),
        "speed_p50_mps": _quantile(speed[in_d], 0.5),
        "speed_max_mps": _quantile(speed[in_d], 1.0),
        "displacement_m": None,
        "held": _share(d.hold[in_d]),
        "levels": {f"L{k}": int(v) for k, v in sorted(Counter(d.level[in_d].tolist()).items())},
    }
    first = int(np.flatnonzero(in_d)[0])
    window["displacement_m"] = _num(math.hypot(*(d.pose[last, :2] - d.pose[first, :2])))
    active = in_d & ~d.hold
    window["primitives"] = {
        _primitive(int(u)): int(c) for u, c in sorted(Counter(d.u[active].tolist()).items())
    }
    if len(t):
        in_t = (t.t_us >= start_us) & (t.t_us <= t_end + 20_000)
        if in_t.any():
            candidate = np.hypot(t.candidate[in_t, 0], t.candidate[in_t, 1])
            executed = np.hypot(t.a_exe[in_t, 0], t.a_exe[in_t, 1])
            window.update(
                ticks=int(in_t.sum()),
                candidate_p50_mps=_quantile(candidate, 0.5),
                executed_p50_mps=_quantile(executed, 0.5),
                executed_max_mps=_quantile(executed, 1.0),
                alpha_p50=_quantile(t.alpha[in_t], 0.5),
                alpha_allo_p50=_quantile(t.alpha_allo[in_t], 0.5),
                speed_cap_bound=_share(t.alpha_allo[in_t] < 0.999),
                brake_hold=_share(t.brake_hold[in_t]),
                shield=_share(t.intervened[in_t]),
                backoff=_share(t.backoff[in_t]),
                brainstem_hold=_share(t.hold[in_t]),
                clearance_p50_m=_quantile(t.geometry[in_t, 0], 0.5),
            )
            # Free range toward the active waypoint: the latest decision at or before each tick
            # gives the waypoint's body-frame bearing; b_t's sector there gives the range.
            if n_sectors > 0 and t.geometry.shape[1] >= 3 + n_sectors:
                tick_rows = np.flatnonzero(in_t)
                latest = np.searchsorted(d.t_us, t.t_us[tick_rows], side="right") - 1
                ok = latest >= 0
                ranges: list[float] = []
                for tick, row in zip(tick_rows[ok], latest[ok], strict=True):
                    if not has_waypoint[row]:
                        continue
                    dx, dy = (float(v) for v in d.state[row, _GOAL_XY])
                    sector = sector_index(math.atan2(dy, dx), n_sectors)
                    if sector is not None:
                        ranges.append(float(t.geometry[tick, 3 + sector]))
                if ranges:
                    free = np.asarray(ranges)
                    window.update(
                        free_range_to_waypoint_p50_m=_quantile(free, 0.5),
                        free_range_to_waypoint_min_m=_quantile(free, 0.0),
                        below_min_free_range=_share(free < min_free_range_m),
                    )
    out["window"] = window

    # -- milestone segments ----------------------------------------------------------------------
    complete_edge = d.complete & ~np.concatenate([[False], d.complete[:-1]])
    fired_at = d.advanced | complete_edge
    records: list[dict[str, Any]] = []
    ids = np.unique(segments)
    for seg in ids[-max_segments:]:
        r = rows[segments == seg]
        waypoint = d.waypoint[r[0]]
        closest = int(r[int(np.nanargmin(distance[r]))])
        not_held = r[~d.hold[r]]
        records.append(
            {
                "milestone": int(d.m[r[0]] - d.advanced[r[0]]),
                "waypoint": [_num(v) for v in waypoint],
                "waypoint_is_goal": _is_goal(waypoint, goal4),
                "start_s": _num(t_s[r[0]], 2),
                "end_s": _num(t_s[r[-1]], 2),
                "decisions": int(r.size),
                "closest_m": _num(distance[closest]),
                "closest_s": _num(t_s[closest], 2),
                "closest_yaw_error_deg": _num(yaw_error[closest], 1),
                "closest_speed_mps": _num(speed[closest]),
                "in_box": int(box[r].sum()),
                "pose_test": int(posed[r].sum()),
                "pose_test_longest_run": _longest_run(posed[r]),
                "n_dw": int(n_dw),
                "fired": bool(fired_at[r].any()),
                "held": _share(d.hold[r]),
                "primitives": {
                    _primitive(int(u)): int(c)
                    for u, c in sorted(Counter(d.u[not_held].tolist()).items())
                },
                "max_level": int(d.level[r].max()),
            }
        )
    out["segments_total"] = int(ids.size)
    out["segments"] = records

    # -- the cortex's packets and the interrupts -----------------------------------------------
    verdicts = []
    for fb in list(feedback)[-max_events:]:
        verdicts.append(
            {
                "t_s": _num((int(fb.t_us) - t0) / 1e6, 2),
                "verdict": fb.kind.value if fb.reason is None else fb.reason.name,
                "d_stale": _num(fb.d_stale),
            }
        )
    out["plans"] = {
        "judged": len(feedback),
        "installed": int(d.installed.sum()),
        "last": verdicts,
    }
    # Every entry into L1 from L0 is a stall declaration: the ladder's jumps go to L2 or L3.
    level = d.level.astype(np.int64)
    declared = np.flatnonzero((level[1:] == int(Level.L1)) & (level[:-1] == int(Level.L0))) + 1
    out["stalls_declared"] = int(declared.size)
    out["stalls"] = [
        {
            "t_s": _num(t_s[i], 2),
            "waypoint_distance_m": _num(distance[i]) if has_waypoint[i] else None,
            "waypoint_yaw_error_deg": _num(yaw_error[i], 1) if has_waypoint[i] else None,
            "waypoint_is_goal": _is_goal(d.waypoint[i], goal4) if has_waypoint[i] else None,
            "in_box": bool(box[i]),
            "pose_test": bool(posed[i]),
        }
        for i in declared[-max_events:]
    ]
    raised = [i for i, cause in enumerate(d.cause) if cause is not None]
    out["interrupts"] = [
        {
            "t_s": _num(t_s[i], 2),
            "cause": d.cause[i],
            "origin": d.origin[i] if i < len(d.origin) else None,
            "level": int(d.level[i]),
        }
        for i in raised[-max_events:]
    ]
    return out
