# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Phase D's timing sweep (Milestone 14): the summary of ``scripts/timing_sweep.sh``.

The sweep flies the expert on the same development worlds once per *cell*, changing one factor
at a time from a baseline (the garbage collector, the switch interval, the depth shadow's rate,
torch threads, CPU affinity, the recorder of a collection, the number of simulators), each cell
in a directory of its own with a ``cell.env`` (name, simulators, tool, options, start, end,
exit status) and what the tool wrote: ``report.json`` (``brain-vpa-eval``) or shards with
sidecars (``brain-vpa-collect``). :func:`summarize` reads every cell and returns, per cell:

* outcomes (success, collisions) and timing validity under the run's gates (phase D's) and
  under phase C's strict gates, recomputed from the records;
* Hypothesis 1's quantities: flights whose longest setpoint gap stayed below two ticks, and
  pooled over the cell's flights (:meth:`~brain_vpa.contracts.timing.HistogramSnapshot.pooled`)
  the 99th percentile and the largest command gap, reflex period, decision compute and chunk
  age; late chunks, the longest run of missed decisions, the real-time factor;
* the garbage collector (flights with a pause of two ticks or more, the longest pause) and the
  command gaps of two ticks or more, with how many the collector's pauses cover;
* the box's CPU load, the process's CPU use and memory growth, seconds per flight;
* ``ell_max`` re-set from the cell's pooled chunk age (the 99th percentile rounded up to 5 ms),
  with Eq. (36)'s tolerance of missed decisions at that ``ell_max`` and Proposition 4's safe
  speed (Eq. 24) with the decision age at that ``ell_max``, beside the planning profiles'
  ``T_age``.

Besides, D1's repeatability check: the outcomes of the two baseline cells, world by world.

Usage::

    python -m brain_vpa.eval.timing_sweep SWEEP_DIR   # prints the summary, writes summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import StackConfig
from ..contracts.clock import missed_decision_tolerance
from ..diencephalon.hypothalamus.governor import GovernorConfig
from ..diencephalon.hypothalamus.profiles import planning_profiles
from ..diencephalon.hypothalamus.speed import reaction_time_s, safe_speed
from ..platform.jetson import ORIN_NANO_SUPER_8GB
from .missions import seeded_models
from .realtime import TimingGates, timing_validity
from .report import reason_kind, timing_pool

__all__ = [
    "X500_DELAYS_US",
    "Cell",
    "cell_summary",
    "ell_max_check",
    "load_cell",
    "main",
    "planning_t_age_us",
    "render",
    "repeatability",
    "summarize",
]

#: The x500's plant delays identified on the NCP L4 from Gazebo's true pose (phase A, block A2;
#: ``T_dead``, ``T_lag`` [us]), beside the governor's configured ones.
X500_DELAYS_US = (140_000, 538_000)
#: Free distances at which Proposition 4's safe speed is reported [m] (a cylinder at 3.5 m,
#: and the governor's free distance when nothing is in range).
FREE_DISTANCES_M = (3.5, GovernorConfig().sense_free_m)


@dataclass(slots=True)
class Cell:
    """One cell of a sweep: its settings and its flights' records."""

    name: str
    sims: int | None
    tool: str
    args: str
    wall_s: float | None
    exit: int | None
    flights: list[dict[str, Any]] = field(default_factory=list)
    outcomes: dict[int, str] = field(default_factory=dict)


def _env(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep:
                out[key.strip()] = value.strip()
    return out


def _int(value: str | None) -> int | None:
    try:
        return None if value is None or value == "" else int(value)
    except ValueError:
        return None


def load_cell(directory: Path) -> Cell:
    """A cell's settings (``cell.env``) and flights: an evaluation's ``report.json`` episodes,
    or a collection's sidecars (``**/dagger-*.json``)."""
    env = _env(directory / "cell.env")
    started, finished = _int(env.get("started")), _int(env.get("finished"))
    cell = Cell(
        name=env.get("name", directory.name),
        sims=_int(env.get("sims")),
        tool=env.get("tool", "eval"),
        args=env.get("args", ""),
        wall_s=None if started is None or finished is None else float(finished - started),
        exit=_int(env.get("exit")),
    )
    report = directory / "report.json"
    if report.is_file():
        data = json.loads(report.read_text(encoding="utf-8"))
        for episode in data.get("episodes", []):
            if episode.get("plant") != "px4_gazebo":
                continue
            real_time = dict(episode.get("real_time") or {})
            real_time["timing_valid"] = bool(episode.get("timing_valid", True))
            real_time["outcome"] = episode.get("outcome")
            real_time["seed"] = episode.get("seed")
            cell.flights.append(real_time)
            cell.outcomes[int(episode["seed"])] = str(episode.get("outcome"))
    for sidecar in sorted(directory.rglob("dagger-*.json")):
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        real_time = dict(data.get("real_time") or {})
        if not real_time:
            continue
        seed = int((data.get("scenario") or {}).get("seed", -1))
        real_time["outcome"] = data.get("outcome")
        real_time["seed"] = seed
        cell.flights.append(real_time)
        cell.outcomes[seed] = str(data.get("outcome"))
    return cell


def _ms(value: float | int | None, digits: int = 1) -> float | None:
    return None if value is None else round(float(value) / 1e3, digits)


def ell_max_check(
    chunk_age_p99_us: int,
    *,
    stack: StackConfig | None = None,
    governor: GovernorConfig | None = None,
    t_age_us: Sequence[int] = (),
) -> dict[str, Any]:
    """``ell_max`` re-set from a measured 99th percentile of chunk age (rounded up to 5 ms),
    checked against Eq. (36) in integer microseconds, and Proposition 4's safe speed (Eq. 24)
    with that decision age, with the governor's configured plant delays and the x500's, beside
    the speeds at ``t_age_us`` (the planning profiles' decision ages)."""
    cfg = stack if stack is not None else StackConfig()
    gov = governor if governor is not None else GovernorConfig()
    spec = cfg.spec()
    horizon_us = spec.horizon_knots * spec.knot_spacing_us
    period_us = cfg.schedule.build().t_d_us
    fade_us = cfg.chunk.fade_us
    n_miss = cfg.chunk.n_miss_required
    ell_max = -(-int(chunk_age_p99_us) // 5_000) * 5_000
    bound = horizon_us - (n_miss + 1) * period_us - fade_us
    tolerance = missed_decision_tolerance(
        horizon_us=horizon_us, period_us=period_us, ell_max_us=ell_max, fade_us=fade_us
    )

    def speeds(age_us: int) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for label, (dead, lag) in (
            ("configured", (gov.t_dead_us, gov.t_lag_us)),
            ("x500", X500_DELAYS_US),
        ):
            t_r = reaction_time_s(age_us, dead, lag)
            out[label] = {
                f"{d:g}m": round(
                    min(safe_speed(t_r, d, gov.a_max_mps2, gov.c_b), gov.v_limit_mps), 3
                )
                for d in FREE_DISTANCES_M
            }
        return out

    return {
        "chunk_age_p99_us": int(chunk_age_p99_us),
        "ell_max_us": ell_max,
        "configured_ell_max_us": cfg.chunk.ell_max_us,
        "eq36_bound_us": bound,
        "eq36_holds": ell_max <= bound,
        "n_miss_tolerated": tolerance,
        "n_miss_required": n_miss,
        "v_max_mps": speeds(ell_max),
        "v_max_at_planning_t_age_mps": {str(age): speeds(int(age)) for age in t_age_us},
    }


def planning_t_age_us(stack: StackConfig | None = None) -> tuple[int, int]:
    """The least and the largest decision age ``T_age`` of the governor's planning profiles
    for the stack's models on the Orin Nano Super (what the governor's speed cap assumes in a
    run without measured profiles) [us]."""
    cfg = stack if stack is not None else StackConfig()
    spec = cfg.spec()
    report = seeded_models(spec, cfg).parameter_report()
    ages = [
        p.t_age_us
        for p in planning_profiles(
            ORIN_NANO_SUPER_8GB,
            encoder=report["encoder"],
            selector=report["selector"],
            predictor=report["predictor"],
            solver=report["solver"],
            n_ensemble=spec.n_ensemble,
        )
    ]
    return min(ages), max(ages)


def cell_summary(
    cell: Cell, *, stack: StackConfig | None = None, t_age_us: Sequence[int] = ()
) -> dict[str, Any]:
    """The cell's row (see the module docstring); ``t_age_us``: the planning profiles' decision
    ages, at which Proposition 4's speeds are given too."""
    cfg = stack if stack is not None else StackConfig()
    schedule = cfg.schedule.build()
    tick_us, t_d_us = schedule.delta_b_us, schedule.t_d_us
    n_miss, ell_max = cfg.chunk.n_miss_required, cfg.chunk.ell_max_us
    timings = [dict(f.get("timing") or {}) for f in cell.flights]
    outcomes = Counter(str(f.get("outcome")) for f in cell.flights)
    strict = TimingGates(strict=True)
    invalid_strict = sum(
        not timing_validity(
            t,
            strict,
            delta_b_us=tick_us,
            t_d_us=t_d_us,
            ell_max_us=int(t.get("ell_max_us") or ell_max),
            n_miss=n_miss,
        )[0]
        for t in timings
    )
    pool = timing_pool(timings, tick_us=tick_us)
    pooled = pool.get("pooled", {})

    def p(name: str, key: str) -> float | None:
        return _ms((pooled.get(name) or {}).get(key))

    reasons: Counter[str] = Counter(
        kind
        for f in cell.flights
        for kind in {reason_kind(r) for r in f.get("timing_reasons") or []}
    )
    gaps = [(t.get("command_gap_us") or {}).get("max_us") for t in timings]
    rtf = [t["real_time_factor"] for t in timings if t.get("real_time_factor") is not None]
    late = sum(int(t.get("late_chunks") or 0) for t in timings)
    chunks = sum(int(t.get("chunks") or 0) for t in timings)
    missed = [int(t.get("max_missed_run") or 0) for t in timings]
    gc_stats = pool.get("gc") or {}
    long_gaps = pool.get("long_gaps") or {}
    load = pool.get("load") or {}
    row: dict[str, Any] = {
        "cell": cell.name,
        "sims": cell.sims,
        "tool": cell.tool,
        "args": cell.args,
        "exit": cell.exit,
        "flights": len(cell.flights),
        "success": outcomes.get("success", 0),
        "collisions": outcomes.get("collision", 0),
        "invalid": sum(not f.get("timing_valid", True) for f in cell.flights),
        "invalid_by": dict(sorted(reasons.items())),
        "invalid_phase_c": invalid_strict,
        "gap_below_two_ticks": sum(g is not None and g < 2 * tick_us for g in gaps),
        "gap_p99_ms": p("link.command_gap_us", "p99_us"),
        "gap_max_ms": p("link.command_gap_us", "max_us"),
        "reflex_period_p99_ms": p("reflex.period_us", "p99_us"),
        "reflex_period_max_ms": p("reflex.period_us", "max_us"),
        "compute_p99_ms": p("decision.compute_us", "p99_us"),
        "compute_max_ms": p("decision.compute_us", "max_us"),
        "chunk_age_p99_ms": p("chunk.age_us", "p99_us"),
        "chunk_age_max_ms": p("chunk.age_us", "max_us"),
        "camera_latency_p99_ms": p("camera.latency_us", "p99_us"),
        "shadow_p99_ms": p("camera.shadow_us", "p99_us"),
        "io_period_max_ms": p("io.loop_period_us", "max_us"),
        "late_chunk_share": None if not chunks else round(late / chunks, 5),
        "max_missed_run": max(missed, default=None),
        "rtf_min": min(rtf, default=None),
        "gc_flights_with_long_pause": gc_stats.get("flights_with_long_pause"),
        "gc_pause_max_ms": _ms(gc_stats.get("pause_max_us")),
        "gc_collections": gc_stats.get("collections"),
        "gc_after_flight_max_ms": _ms(gc_stats.get("after_flight_max_us")),
        "long_gaps": long_gaps.get("n"),
        "long_gaps_gc": long_gaps.get("gc"),
        "box_busy_median": _round(load.get("box_busy_median")),
        "box_busy_max": _round(load.get("box_busy_max")),
        "busiest_cpu_median": _round(load.get("busiest_cpu_median")),
        "process_cores_median": _round(load.get("process_cores_median")),
        "rss_growth_mb_max": _round(load.get("rss_growth_mb_max"), 1),
        "s_per_flight": None
        if cell.wall_s is None or not cell.flights
        else round(cell.wall_s / len(cell.flights), 1),
        "process": pool.get("process"),
    }
    age = (pooled.get("chunk.age_us") or {}).get("p99_us")
    if age is not None:
        row["ell_max"] = ell_max_check(int(age), stack=cfg, t_age_us=t_age_us)
    return row


def _round(value: Any, digits: int = 3) -> float | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return round(float(value), digits)


def repeatability(a: Cell, b: Cell) -> dict[str, Any]:
    """D1's check: on the worlds both cells flew, those whose outcome differs."""
    both = sorted(a.outcomes.keys() & b.outcomes.keys())
    differ = [seed for seed in both if a.outcomes[seed] != b.outcomes[seed]]
    return {"worlds": len(both), "differ": len(differ), "seeds": differ}


def summarize(root: Path, *, stack: StackConfig | None = None) -> dict[str, Any]:
    """Every cell under ``root/cells`` (in the order of ``root/cells.txt`` when present)."""
    cells_dir = root / "cells"
    order_file = root / "cells.txt"
    names = (
        [n.strip() for n in order_file.read_text(encoding="utf-8").splitlines() if n.strip()]
        if order_file.is_file()
        else sorted(p.name for p in cells_dir.iterdir() if p.is_dir())
    )
    cells = {n: load_cell(cells_dir / n) for n in names if (cells_dir / n).is_dir()}
    ages = planning_t_age_us(stack)
    out: dict[str, Any] = {
        "root": str(root),
        "planning_t_age_us": list(ages),
        "cells": [cell_summary(c, stack=stack, t_age_us=ages) for c in cells.values()],
    }
    if "base-a" in cells and "base-b" in cells:
        out["repeatability"] = repeatability(cells["base-a"], cells["base-b"])
    return out


def _fmt(value: Any, spec: str = "") -> str:
    if value is None:
        return "-"
    return format(value, spec) if spec else str(value)


def render(summary: dict[str, Any]) -> str:
    """The summary as text to paste back: a table, then ``ell_max`` and repeatability."""
    lines = [
        f"M14 phase D timing sweep: {summary['root']}",
        "cell | sims | ok/flights coll | invalid D (C) | gap<2t | gap p99/max | reflex period "
        "p99/max | compute p99/max | age p99/max | late % | missed | rtf min | GC long/max ms "
        "| long gaps (GC) | busy med/max, busiest | cores | rss+ | s/flight",
    ]
    for r in summary["cells"]:
        late = r["late_chunk_share"]
        lines.append(
            " | ".join(
                [
                    f"{r['cell']} [{r['args'] or 'baseline'}]",
                    _fmt(r["sims"]),
                    f"{r['success']}/{r['flights']} {r['collisions']}",
                    f"{r['invalid']} ({r['invalid_phase_c']})",
                    f"{r['gap_below_two_ticks']}/{r['flights']}",
                    f"{_fmt(r['gap_p99_ms'])}/{_fmt(r['gap_max_ms'])}",
                    f"{_fmt(r['reflex_period_p99_ms'])}/{_fmt(r['reflex_period_max_ms'])}",
                    f"{_fmt(r['compute_p99_ms'])}/{_fmt(r['compute_max_ms'])}",
                    f"{_fmt(r['chunk_age_p99_ms'])}/{_fmt(r['chunk_age_max_ms'])}",
                    "-" if late is None else f"{100 * late:.2f}",
                    _fmt(r["max_missed_run"]),
                    _fmt(r["rtf_min"]),
                    f"{_fmt(r['gc_flights_with_long_pause'])}/{_fmt(r['gc_pause_max_ms'])}",
                    f"{_fmt(r['long_gaps'])} ({_fmt(r['long_gaps_gc'])})",
                    f"{_fmt(r['box_busy_median'])}/{_fmt(r['box_busy_max'])}, "
                    f"{_fmt(r['busiest_cpu_median'])}",
                    _fmt(r["process_cores_median"]),
                    _fmt(r["rss_growth_mb_max"]),
                    _fmt(r["s_per_flight"]),
                ]
            )
        )
        if r["invalid_by"]:
            lines.append(
                f"  {r['cell']} invalid by: "
                + ", ".join(f"{k} {v}" for k, v in r["invalid_by"].items())
                + (f"; exit {r['exit']}" if r["exit"] not in (0, None) else "")
            )
        elif r["exit"] not in (0, None):
            lines.append(f"  {r['cell']}: exit {r['exit']}")
    lines.append(
        "ell_max from the pooled chunk age p99 (rounded up to 5 ms); Eq. (36): n_miss tolerated "
        "(needs 3, bound in ms); Prop. 4 v_max [m/s] at 3.5 m / 7.45 m free, configured delays "
        "(240/500 ms) | x500's (140/538 ms):"
    )
    for r in summary["cells"]:
        check = r.get("ell_max")
        if not check:
            continue
        v = check["v_max_mps"]
        lines.append(
            f"  {r['cell']}: age p99 {check['chunk_age_p99_us'] / 1e3:.1f} -> ell_max "
            f"{check['ell_max_us'] / 1e3:.0f} ms (now {check['configured_ell_max_us'] / 1e3:.0f}); "
            f"Eq. 36 {'holds' if check['eq36_holds'] else 'FAILS'}, n_miss {check['n_miss_tolerated']} "
            f"(bound {check['eq36_bound_us'] / 1e3:.0f} ms); v_max "
            + " / ".join(f"{x:.2f}" for x in v["configured"].values())
            + " | "
            + " / ".join(f"{x:.2f}" for x in v["x500"].values())
        )
    ages = summary.get("planning_t_age_us")
    checks = [r["ell_max"] for r in summary["cells"] if r.get("ell_max")]
    if ages and checks:
        planned = checks[0]["v_max_at_planning_t_age_mps"]
        lines.append(
            f"  the planning profiles' T_age {ages[0] / 1e3:.1f}-{ages[1] / 1e3:.1f} ms: v_max "
            + "; ".join(
                f"T_age {int(age) / 1e3:.1f} ms "
                + " / ".join(f"{x:.2f}" for x in v["configured"].values())
                + " | "
                + " / ".join(f"{x:.2f}" for x in v["x500"].values())
                for age, v in planned.items()
            )
        )
    rep = summary.get("repeatability")
    if rep:
        lines.append(
            f"repeatability (base-a vs base-b): {rep['differ']} of {rep['worlds']} worlds differ"
            + (f" ({', '.join(str(s) for s in rep['seeds'])})" if rep["seeds"] else "")
            + " (D1: at most 2 of 20)"
        )
    for r in summary["cells"][:1]:
        if r.get("process"):
            lines.append(f"baseline process: {json.dumps(r['process'], sort_keys=True)}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m brain_vpa.eval.timing_sweep", description=__doc__.split("\n")[0]
    )
    parser.add_argument("root", type=Path, help="the sweep's directory (with cells/)")
    parser.add_argument("--json", type=Path, help="where to write the summary (root/summary.json)")
    args = parser.parse_args(argv)
    if not (args.root / "cells").is_dir():
        raise SystemExit(f"{args.root}: no cells/ directory")
    summary = summarize(args.root)
    target = args.json if args.json is not None else args.root / "summary.json"
    target.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(render(summary))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
