# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 16, C0: where D13 (c) would declare stalls on recorded flights (read-only).

Under D13 (c) the ladder's progress is a new best horizontal distance to the milestone's waypoint
by ``delta_p`` = 5 cm (``fast.progress: metres``), and the stall budget is the stack's 2 s
``T_det`` (J38). Metres count no yaw, so a vehicle that turns in place to meet the pose test's
yaw tolerance makes no progress: this audit measures how often that, or any other stretch
without a 5 cm gain, would have been declared a stall on flights that run 5 recorded under its
own settings (latent progress, 60 s).

It replays the runtime's own :class:`~brain_vpa.basal_ganglia.milestone_fsm.ProgressTracker`
and :class:`~brain_vpa.basal_ganglia.escalation.EscalationLadder` along each recorded milestone
segment of DAgger shards: a run of consecutive decisions with one finite waypoint, an active
milestone (``milestone_active``, derived from ``x_hold`` for run 5's shards), the ladder at L0
and the runtime not holding (where run 5's own ladder escalated, or the runtime held, the
recorded flight is no longer one D13 (c) would have flown, and the segment ends). Times are the
shards' capture times (``x_t_cap_us``, int64 microseconds). Only a segment's first would-stall is
counted: after it the flight would have gone differently.

For each would-stall it records the distance to the waypoint, whether the vehicle was inside the
pose test's box (position only) and whether it passed the whole test (yaw included), the yaw
error, the yaw turned and the horizontal displacement over the last ``T_det``, and whether the
recorded flight went on to reach that milestone (the segment ended with the waypoint changing or
the plan completing, and not with an escalation, a hold or the episode's end): a would-stall on
a milestone that was then reached is one D13 (c) would have interrupted on a flight that was
making it. A turn in place is a would-stall with less than ``delta_p`` of displacement and at
least the yaw tolerance turned over the last ``T_det``.

``python -m brain_vpa.eval.stall_audit --set NAME=GLOB [--set ...] [--out DIR]`` prints the
summary per set and writes ``stall_audit.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from ..basal_ganglia.escalation import EscalationLadder, LadderConfig, Level
from ..basal_ganglia.milestone_fsm import ProgressTracker
from ..training.data import LEGACY_NAMES, derive_milestone_active
from .missions import pose_test
from .registry import ARRIVAL_M, GAZEBO_POSE_YAW_RAD

__all__ = [
    "DELTA_P_M",
    "T_DET_US",
    "WouldStall",
    "audit_episode",
    "audit_paths",
    "main",
    "render",
    "segments",
    "summarize",
]

#: D13 (c)'s progress threshold [m] and stall budget [us] (J38).
DELTA_P_M = 0.05
T_DET_US = 2_000_000
#: Distance bands of a would-stall's position [m]: inside the pose test's box, near, far.
NEAR_M = 1.3
F64 = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class WouldStall:
    """The first would-stall of one milestone segment.

    Attributes:
        t_s: from the segment's first decision to the decision that declares it [s].
        distance_m: horizontal distance to the waypoint there [m].
        in_box: the vehicle inside the pose test's box (position only).
        pose_ok: the whole pose test held (yaw included).
        yaw_error_deg: the waypoint's yaw relative to the vehicle's, absolute, wrapped [deg].
        turned_deg: the yaw the vehicle turned over the last ``T_det``, absolute, wrapped [deg].
        moved_m: its horizontal displacement over the last ``T_det`` [m].
        turning: a turn in place (``moved_m < delta_p`` and ``turned_deg`` at least the yaw
            tolerance).
        reached: the recorded flight went on to reach this milestone.
    """

    t_s: float
    distance_m: float
    in_box: bool
    pose_ok: bool
    yaw_error_deg: float
    turned_deg: float
    moved_m: float
    turning: bool
    reached: bool


def _wrap(angle: F64) -> F64:
    out: F64 = np.abs((angle + math.pi) % (2.0 * math.pi) - math.pi)
    return out


def segments(waypoint: F64, audited: npt.NDArray[np.bool_]) -> list[tuple[int, int, bool]]:
    """The audited milestone segments ``(first, end, advanced)``: maximal runs
    ``[first, end)`` of consecutive ``audited`` decisions with one waypoint (rows of
    ``waypoint`` ``(T, 4)``). ``advanced``: the next decision is audited too and carries another
    finite waypoint, so the milestone advanced without an escalation in between. (A plan that
    completes on the segment's milestone is recognised by :func:`audit_episode`.)"""
    out: list[tuple[int, int, bool]] = []
    t = waypoint.shape[0]
    i = 0
    while i < t:
        if not audited[i]:
            i += 1
            continue
        j = i + 1
        while j < t and audited[j] and np.array_equal(waypoint[j], waypoint[i]):
            j += 1
        advanced = (
            j < t
            and audited[j]
            and bool(np.isfinite(waypoint[j]).all())
            and not np.array_equal(waypoint[j], waypoint[i])
        )
        out.append((i, j, advanced))
        i = j
    return out


def audit_episode(
    arrays: Mapping[str, npt.ArrayLike],
    *,
    t_det_us: int = T_DET_US,
    delta_p_m: float = DELTA_P_M,
    yaw_rad: float = GAZEBO_POSE_YAW_RAD,
) -> dict[str, Any]:
    """One episode's segments and first would-stalls.

    ``arrays`` holds ``pose`` and ``waypoint`` ``(T, 4)`` [m, m, m, rad], ``x_t_cap_us`` ``(T,)``
    int64 [us], ``x_level`` and ``x_hold`` ``(T,)``, ``u`` ``(T,)`` and, where recorded,
    ``milestone_active`` (else derived from ``u`` and ``x_hold``). A segment that ends where the
    next decision has the plan completed (no active milestone, run 5's ladder at L0, the waypoint
    unchanged, and the milestone never taken up again) counts as reached too: its milestone
    completed the plan.
    """
    pose = np.asarray(arrays["pose"], dtype=np.float64).reshape(-1, 4)
    waypoint = np.asarray(arrays["waypoint"], dtype=np.float64).reshape(-1, 4)
    t_us = np.asarray(arrays["x_t_cap_us"], dtype=np.int64).reshape(-1)
    level = np.asarray(arrays["x_level"], dtype=np.int64).reshape(-1)
    held = np.asarray(arrays["x_hold"], dtype=np.bool_).reshape(-1)
    u = np.asarray(arrays["u"], dtype=np.int64).reshape(-1)
    active = (
        np.asarray(arrays["milestone_active"], dtype=np.bool_).reshape(-1)
        if "milestone_active" in arrays
        else derive_milestone_active(u, held)
    )
    n = pose.shape[0]
    if not all(a.shape[0] == n for a in (waypoint, t_us, level, held, active)):
        raise ValueError("the episode's arrays differ in length")
    if n > 1 and np.any(np.diff(t_us) <= 0):
        raise ValueError("x_t_cap_us must increase")
    finite = np.asarray(np.isfinite(waypoint).all(axis=1), dtype=np.bool_)
    audited = finite & active & (level == int(Level.L0)) & ~held
    box = pose_test(pose, waypoint, radius_m=ARRIVAL_M, yaw_rad=None)
    full = pose_test(pose, waypoint, radius_m=ARRIVAL_M, yaw_rad=yaw_rad)
    distance = np.hypot(waypoint[:, 0] - pose[:, 0], waypoint[:, 1] - pose[:, 1])
    yaw_error = np.degrees(_wrap(waypoint[:, 3] - pose[:, 3]))
    ladder_cfg = LadderConfig(t_det_us=int(t_det_us))
    found: list[WouldStall] = []
    out_segments = []
    for first, end, advanced in segments(waypoint, audited):
        # The plan completed on this milestone: the next decision has no active milestone,
        # the same waypoint and run 5's ladder at L0, and the flight never takes this
        # milestone up again (a completed plan stays complete until another arrives).
        same = np.asarray(np.all(waypoint == waypoint[first], axis=1), dtype=np.bool_)
        completed = (
            end < n
            and not active[end]
            and finite[end]
            and bool(same[end])
            and level[end] == int(Level.L0)
            and not bool(np.any(audited[end:] & same[end:]))
        )
        reached = advanced or bool(completed)
        tracker = ProgressTracker(float(delta_p_m))
        ladder = EscalationLadder(ladder_cfg, int(t_us[first]))
        stall: WouldStall | None = None
        for i in range(first, end):
            progress = tracker.update(float(distance[i]), False)
            status = ladder.update(int(t_us[i]), progress=progress)
            if status.level is Level.L0:
                continue
            back = int(np.searchsorted(t_us, t_us[i] - int(t_det_us), side="left"))
            back = max(back, first)
            moved = float(np.hypot(*(pose[i, :2] - pose[back, :2])))
            turned = float(np.degrees(_wrap(np.array([pose[i, 3] - pose[back, 3]]))[0]))
            stall = WouldStall(
                t_s=float(t_us[i] - t_us[first]) / 1e6,
                distance_m=float(distance[i]),
                in_box=bool(box[i]),
                pose_ok=bool(full[i]),
                yaw_error_deg=float(yaw_error[i]),
                turned_deg=turned,
                moved_m=moved,
                turning=moved < delta_p_m and turned >= math.degrees(yaw_rad),
                reached=reached,
            )
            break
        out_segments.append(
            {
                "decisions": end - first,
                "duration_s": float(t_us[end - 1] - t_us[first]) / 1e6,
                "reached": reached,
                "would_stall": None if stall is None else asdict(stall),
            }
        )
        if stall is not None:
            found.append(stall)
    return {"segments": out_segments, "would_stalls": [asdict(s) for s in found]}


def _load(path: Path) -> dict[str, Any]:
    names = ("pose", "waypoint", "x_t_cap_us", "x_level", "x_hold", "u", "milestone_active")
    with np.load(path) as z:
        arrays = {k: z[k] for k in names if k in z.files}
        for name, legacy in LEGACY_NAMES.items():
            if name in names and name not in arrays and legacy in z.files:
                arrays[name] = z[legacy]
    missing = [k for k in names[:-1] if k not in arrays]
    if missing:
        raise ValueError(f"{path}: missing {missing}")
    return arrays


def _outcome(path: Path) -> str:
    side = path.with_suffix(".json")
    if not side.is_file():
        return "unknown"
    return str(json.loads(side.read_text(encoding="utf-8")).get("outcome", "unknown"))


def audit_paths(
    paths: Iterable[Path], *, t_det_us: int = T_DET_US, delta_p_m: float = DELTA_P_M
) -> list[dict[str, Any]]:
    """:func:`audit_episode` for every shard, with its name and outcome (its sidecar's)."""
    out = []
    for path in sorted(Path(p) for p in paths):
        record = audit_episode(_load(path), t_det_us=t_det_us, delta_p_m=delta_p_m)
        out.append({"episode": path.name, "outcome": _outcome(path), **record})
    return out


def _band(stall: Mapping[str, Any]) -> str:
    if stall["in_box"]:
        return "in the box, yaw ok" if stall["pose_ok"] else "in the box, yaw off"
    return f"0.5-{NEAR_M:g} m" if stall["distance_m"] <= NEAR_M else f"> {NEAR_M:g} m"


def summarize(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """One set's counts: segments, would-stalls (by where, reached or not, turns in place),
    and episodes with one by outcome."""
    segs = [s for e in episodes for s in e["segments"]]
    stalls = [s["would_stall"] for s in segs if s["would_stall"] is not None]
    by_outcome: dict[str, dict[str, int]] = {}
    for e in episodes:
        rec = by_outcome.setdefault(e["outcome"], {"episodes": 0, "with_would_stall": 0})
        rec["episodes"] += 1
        rec["with_would_stall"] += int(bool(e["would_stalls"]))
    bands = Counter(_band(s) for s in stalls)
    reached = [s for s in stalls if s["reached"]]

    def median(values: list[float]) -> float | None:
        return float(np.median(values)) if values else None

    return {
        "episodes": len(episodes),
        "segments": len(segs),
        "segments_reached": sum(bool(s["reached"]) for s in segs),
        "audited_s": float(sum(s["duration_s"] for s in segs)),
        "would_stalls": len(stalls),
        "on_reached_milestones": len(reached),
        "turning_in_place": sum(bool(s["turning"]) for s in stalls),
        "turning_on_reached": sum(bool(s["turning"]) for s in reached),
        "by_band": {
            band: bands.get(band, 0)
            for band in (
                "in the box, yaw ok",
                "in the box, yaw off",
                f"0.5-{NEAR_M:g} m",
                f"> {NEAR_M:g} m",
            )
        },
        "median_t_s": median([s["t_s"] for s in stalls]),
        "median_yaw_error_deg_in_box": median([s["yaw_error_deg"] for s in stalls if s["in_box"]]),
        "by_outcome": by_outcome,
    }


def render(summaries: Mapping[str, Mapping[str, Any]], *, t_det_us: int, delta_p_m: float) -> str:
    lines = [
        f"M16 C0: would-stalls under D13 (c) (delta_p {delta_p_m:g} m, T_det "
        f"{t_det_us / 1e6:g} s) on recorded flights, first per milestone segment"
    ]
    for name, s in summaries.items():
        n = s["would_stalls"]
        lines.append(
            f"  {name}: {s['episodes']} episodes, {s['segments']} segments at L0 with an active "
            f"milestone ({s['segments_reached']} reached; {s['audited_s']:.0f} s): {n} would-stalls, "
            f"{s['on_reached_milestones']} on milestones the flight then reached; turns in place "
            f"{s['turning_in_place']} ({s['turning_on_reached']} on reached milestones)"
        )
        lines.append(
            "    where: "
            + ", ".join(f"{band} {count}" for band, count in s["by_band"].items())
            + (
                f"; median {s['median_t_s']:.1f} s into the segment"
                if s["median_t_s"] is not None
                else ""
            )
            + (
                f"; median yaw error in the box {s['median_yaw_error_deg_in_box']:.0f} deg"
                if s["median_yaw_error_deg_in_box"] is not None
                else ""
            )
        )
        lines.append(
            "    episodes with one, by outcome: "
            + ", ".join(
                f"{k} {v['with_would_stall']} of {v['episodes']}"
                for k, v in sorted(s["by_outcome"].items())
            )
        )
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m brain_vpa.eval.stall_audit", description=__doc__.split("\n")[0]
    )
    parser.add_argument(
        "--set",
        action="append",
        required=True,
        metavar="NAME=GLOB",
        help="a set of DAgger shards (a glob of .npz files); repeatable",
    )
    parser.add_argument("--t-det-us", type=int, default=T_DET_US, help="stall budget [us]")
    parser.add_argument("--delta-p-m", type=float, default=DELTA_P_M, help="progress step [m]")
    parser.add_argument("--out", type=Path, help="directory for stall_audit.json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.t_det_us < 1 or not args.delta_p_m > 0.0:
        raise SystemExit("--t-det-us and --delta-p-m must be positive")
    summaries: dict[str, dict[str, Any]] = {}
    details: dict[str, list[dict[str, Any]]] = {}
    for item in args.set:
        name, sep, pattern = item.partition("=")
        if not sep or not name or not pattern:
            raise SystemExit(f"--set {item!r}: expected NAME=GLOB")
        if name in summaries:
            raise SystemExit(f"--set {name!r} given twice")
        base = Path(pattern).expanduser()
        paths = sorted(base.parent.glob(base.name))
        if not paths:
            raise SystemExit(f"--set {name}: no shards match {pattern}")
        details[name] = audit_paths(paths, t_det_us=args.t_det_us, delta_p_m=args.delta_p_m)
        summaries[name] = summarize(details[name])
    text = render(summaries, t_det_us=args.t_det_us, delta_p_m=args.delta_p_m)
    print(text)
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        payload = {
            "t_det_us": args.t_det_us,
            "delta_p_m": args.delta_p_m,
            "summaries": summaries,
            "episodes": details,
        }
        (args.out / "stall_audit.json").write_text(json.dumps(payload, indent=1) + "\n")
        (args.out / "stall_audit.txt").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
