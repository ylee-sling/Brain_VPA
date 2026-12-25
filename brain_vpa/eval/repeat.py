# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Repeatability of a real-time evaluation (Milestone 15, phase C), and what held its flights.

Real-time flights are not repeatable: the same policy on the same world can end differently. D3
(Milestone 14) found the round-1 learner's outcome different between the known map and depth in
8 of 50 worlds, with no measure of how often it differs between two flights on the same shield;
blocks D and E0 repeated only the expert (0 of 20 worlds). Phase C flies run 5's round-1 learner
again, once on the known map and once on depth, at run 5's settings. :func:`compare` pairs two
``brain-vpa-eval`` reports of the *same* evaluation world by world:

* first, that they are the same evaluation, the shield included (the settings
  :func:`~brain_vpa.eval.shield_ab.evaluation_settings` compares, and what each flight's shield
  read). Anything that differs is listed and the pair is refused;
* the worlds whose outcome differs, success as a paired 2x2 table with McNemar's exact test.

:func:`reading` applies phase C's registered rule (``M15_PLAN.md``, phase C) to the known-map
pair: if the two flights of a world differ in ``SAME_AS_AB`` worlds or more, the learner's
flights vary about as much as D3's depth and map did (8 worlds), and D3's gap needs no follow-up
before run 6; at fewer, run 6 includes a 200-world evaluation of the learner on depth against the
map.

:func:`failure_lines` prints, for every flight of a report that did not succeed, one line from
its post-flight record (:func:`~brain_vpa.eval.diagnosis.flight_diagnosis`): where it ended,
its last seconds, its closest approach and the D-bus's verdicts. Flights recorded before
Milestone 15 have no record; they are listed by outcome only.

``python -m brain_vpa.eval.repeat --pair NAME FIRST_DIR SECOND_DIR [--pair ...]
[--reading NAME] [--failures NAME DIR ...] [--json OUT]`` prints the comparisons and exits with 2
if a pair is refused.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .shield_ab import ARM, _flights, _shield_source, evaluation_settings, load_report
from .stats import paired_binary

__all__ = ["SAME_AS_AB", "compare", "failure_lines", "main", "reading", "render"]

#: Phase C's registered threshold: worlds whose two known-map flights differ, at and above which
#: the learner's flights vary about as much as D3's depth and map did (8 of 50 worlds).
SAME_AS_AB = 4


def compare(first: dict[str, Any], second: dict[str, Any], *, arm: str = ARM) -> dict[str, Any]:
    """Pair two reports of the same evaluation world by world (module docstring)."""
    mismatches: list[str] = []
    a, b = evaluation_settings(first, arm), evaluation_settings(second, arm)
    for key in a:
        if a[key] != b[key]:
            mismatches.append(f"{key}: first {a[key]!r}, second {b[key]!r}")
    flights_a, flights_b = _flights(first, arm), _flights(second, arm)
    if not flights_a or flights_a.keys() != flights_b.keys():
        only_a = sorted(flights_a.keys() - flights_b.keys())
        only_b = sorted(flights_b.keys() - flights_a.keys())
        mismatches.append(f"flights of {arm}: only first {only_a}, only second {only_b}")
    sources_a = Counter(_shield_source(f) for f in flights_a.values())
    sources_b = Counter(_shield_source(f) for f in flights_b.values())
    if len(sources_a) != 1 or sources_a.keys() != sources_b.keys():
        mismatches.append(f"shields read: first {dict(sources_a)}, second {dict(sources_b)}")
    out: dict[str, Any] = {
        "policy": a["policy"],
        "worlds": len(flights_a),
        "shield": next(iter(sources_a)) if len(sources_a) == 1 else dict(sources_a),
        "mismatches": mismatches,
    }
    if mismatches:
        return out
    seeds = sorted(flights_a)
    success_a = [bool(flights_a[s]["success"]) for s in seeds]
    success_b = [bool(flights_b[s]["success"]) for s in seeds]
    paired = paired_binary(success_a, success_b)
    out.update(
        success={
            "first": int(sum(success_a)),
            "second": int(sum(success_b)),
            "n": paired.n,
            "first_only": paired.a_only,
            "second_only": paired.b_only,
            "p_exact": paired.test.p_exact,
        },
        discordant=paired.a_only + paired.b_only,
        outcomes_differ=[
            {
                "seed": s,
                "first": flights_a[s]["outcome"],
                "second": flights_b[s]["outcome"],
                "first_final_m": _round(flights_a[s].get("final_distance_m")),
                "second_final_m": _round(flights_b[s].get("final_distance_m")),
            }
            for s in seeds
            if flights_a[s]["outcome"] != flights_b[s]["outcome"]
        ],
    )
    return out


def reading(discordant: int, *, threshold: int = SAME_AS_AB) -> str:
    """Phase C's registered reading of the known-map pair (module docstring)."""
    if discordant >= threshold:
        return (
            f"{discordant} worlds differ (>= {threshold}): the learner's flights vary about as "
            "much as depth and the known map did in D3 (8 worlds); D3's gap needs no follow-up "
            "before run 6"
        )
    return (
        f"{discordant} worlds differ (< {threshold}): run 6 includes a 200-world evaluation of "
        "the learner on depth against the known map"
    )


def _round(value: Any, digits: int = 2) -> float | None:
    if value is None:
        return None
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


def _fmt(value: Any, spec: str = ".2f", unit: str = "") -> str:
    if value is None:
        return "-"
    try:
        return f"{float(value):{spec}}{unit}"
    except (TypeError, ValueError):
        return str(value)


def _pct(value: Any) -> str:
    return "-" if value is None else f"{100.0 * float(value):.0f} %"


def failure_lines(report: dict[str, Any], *, arm: str = ARM, label: str = "") -> list[str]:
    """One line per flight of ``report`` that did not succeed, from its post-flight record."""
    lines = []
    tag = f" {label}" if label else ""
    for seed, f in sorted(_flights(report, arm).items()):
        if f.get("success"):
            continue
        head = (
            f"{seed}{tag}: {f.get('outcome')}, final {_fmt(f.get('final_distance_m'), '.2f', ' m')}, "
            f"{_fmt(f.get('duration_s'), '.1f', ' s')}"
        )
        record = f.get("diagnosis") or {}
        if not record.get("end"):
            lines.append(head + "; no post-flight record (flown before Milestone 15)")
            continue
        end, window = record["end"], record.get("window") or {}
        parts = [head, f"L{end['level']} at the end"]
        if end.get("waypoint") is not None:
            goal = "the goal" if end.get("waypoint_is_goal") else "not the goal"
            parts.append(
                f"on milestone {end['milestone']} ({goal}) "
                f"{_fmt(end.get('waypoint_distance_m'), '.2f', ' m')} away, yaw error "
                f"{_fmt(end.get('waypoint_yaw_error_deg'), '.0f', ' deg')}, in the box "
                f"{'yes' if end.get('in_box') else 'no'}, no 5 cm gain for "
                f"{_fmt(end.get('stalled_s'), '.1f', ' s')}"
            )
        else:
            state = (
                "complete" if end.get("complete") else "terminal" if end.get("terminal") else "none"
            )
            parts.append(f"no milestone at the end ({state})")
        primitives = window.get("primitives") or {}
        top = ", ".join(
            f"{k} {v}" for k, v in sorted(primitives.items(), key=lambda kv: -kv[1])[:3]
        )
        parts.append(
            f"last {record.get('window_s', 5):g} s: speed {_fmt(window.get('speed_p50_mps'), '.2f', ' m/s')}, "
            f"moved {_fmt(window.get('displacement_m'), '.2f', ' m')}, command to the shield "
            f"{_fmt(window.get('candidate_p50_mps'), '.2f', ' m/s')}, held {_pct(window.get('held'))}, "
            f"primitives {top or '-'}, shield {_pct(window.get('shield'))}, speed cap bound "
            f"{_pct(window.get('speed_cap_bound'))}, free range to the waypoint "
            f"{_fmt(window.get('free_range_to_waypoint_p50_m'), '.1f', ' m')} (below the "
            f"minimum {_pct(window.get('below_min_free_range'))})"
        )
        segments = record.get("segments") or []
        if segments:
            s = segments[-1]
            parts.append(
                f"last segment: closest {_fmt(s.get('closest_m'), '.2f', ' m')} at "
                f"{_fmt(s.get('closest_s'), '.1f', ' s')} (yaw error "
                f"{_fmt(s.get('closest_yaw_error_deg'), '.0f', ' deg')}), pose test "
                f"{s.get('pose_test')} decisions, longest run {s.get('pose_test_longest_run')} of "
                f"{s.get('n_dw')} needed, fired {'yes' if s.get('fired') else 'no'}"
            )
        verdicts = (record.get("plans") or {}).get("last") or []
        if verdicts:
            parts.append(
                "plans: "
                + ", ".join(f"{v['verdict']} {_fmt(v['t_s'], '.1f', ' s')}" for v in verdicts)
            )
        lines.append("; ".join(parts))
    return lines


def render(results: dict[str, dict[str, Any]], *, reading_pair: str | None = None) -> str:
    """The comparisons as text, one block per pair."""
    lines = ["Repeatability: the same evaluation flown twice, world by world"]
    for name, r in results.items():
        lines.append("")
        lines.append(
            f"== {name} ({r['policy']} drives, {r['worlds']} worlds, shield {r['shield']})"
        )
        if r["mismatches"]:
            lines.append("REFUSED: not the same evaluation:")
            lines += [f"  - {m}" for m in r["mismatches"]]
            continue
        s = r["success"]
        lines.append(
            f"success: first {s['first']}/{s['n']}, second {s['second']}/{s['n']}; worlds only the "
            f"first succeeded {s['first_only']}, only the second {s['second_only']} (McNemar exact "
            f"p {s['p_exact']:.3g}); outcomes differ in {len(r['outcomes_differ'])} worlds"
        )
        lines += [
            f"  {x['seed']}: {x['first']} ({_fmt(x['first_final_m'], '.2f', ' m')}) -> "
            f"{x['second']} ({_fmt(x['second_final_m'], '.2f', ' m')})"
            for x in r["outcomes_differ"]
        ]
        if name == reading_pair:
            lines.append(f"READING (phase C, registered): {reading(r['discordant'])}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m brain_vpa.eval.repeat",
        description="Repeatability: two brain-vpa-eval reports of the same evaluation, paired",
    )
    parser.add_argument(
        "--pair",
        nargs=3,
        action="append",
        metavar=("NAME", "FIRST_DIR", "SECOND_DIR"),
        default=[],
        help="a name and two brain-vpa-eval output directories of the same evaluation",
    )
    parser.add_argument("--reading", help="the pair to which phase C's registered rule applies")
    parser.add_argument(
        "--failures",
        nargs=2,
        action="append",
        metavar=("NAME", "DIR"),
        default=[],
        help="print what held each flight of this report that did not succeed",
    )
    parser.add_argument("--arm", default=ARM, help=f"the arm to pair (default {ARM})")
    parser.add_argument("--json", type=Path, help="write the comparisons here")
    args = parser.parse_args(argv)
    if not args.pair and not args.failures:
        parser.error("give at least one --pair or --failures")
    results: dict[str, dict[str, Any]] = {}
    for name, first_dir, second_dir in args.pair:
        results[name] = compare(load_report(first_dir), load_report(second_dir), arm=args.arm)
    if results:
        print(render(results, reading_pair=args.reading))
    failures: dict[str, list[str]] = {}
    for name, directory in args.failures:
        failures[name] = failure_lines(load_report(directory), arm=args.arm, label=name)
        print("")
        print(f"== what held the flights of {name} that did not succeed ({len(failures[name])})")
        print("\n".join(failures[name]) if failures[name] else "none")
    if args.json is not None:
        payload = {"pairs": results, "failures": failures}
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 2 if any(r["mismatches"] for r in results.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
