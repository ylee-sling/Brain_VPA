# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""D3's A/B (Milestone 14): the shield on the known map against the shield on depth, on the
same worlds.

Run 5 evaluates with the shield reading the known map's points (``--shield-points known``, the
default). D3's block flies the same evaluations again with ``--shield-points depth``: the shield
reads the depth camera's memory, the nearest point of each column (:func:`~brain_vpa.
embodiments.gazebo.camera.nearest_columns`), and nothing it has not seen. :func:`compare` pairs
the two ``brain-vpa-eval`` reports world by world:

* first, that they are the same evaluation but for the shield: the policy, the worlds, the
  stack's overrides, the runtime options, the calibration, where the models ran and how the
  flying processes ran their interpreter. Anything else that differs is listed, and the pair is
  refused (its numbers would not be the shield's);
* the outcomes: success and collision, each as a paired 2x2 table with McNemar's exact test
  (depth first: ``depth_only`` counts worlds where only depth had the outcome), contacts and
  restarts, and the worlds where the two arms' outcomes differ;
* the true clearance (each flight's least horizontal distance from Gazebo's pose to a cylinder's
  surface): the paired differences (depth minus known) and the worlds where depth came more than
  ``closer_m`` closer;
* the shield's fraction of ticks altered (paired), and how many flights of each arm were
  timing-invalid;
* the depth arm's shadow (:func:`~brain_vpa.eval.report.shield_tally`): comparisons with the
  known map where an obstacle was near, those where depth saw nothing, the points the shield
  read per frame.

A flight recorded before D3's option (run 5's, at bf94c60) has no ``shield`` record; its shield
read the known map, the only source then.

``python -m brain_vpa.eval.shield_ab --pair NAME KNOWN_DIR DEPTH_DIR [--pair ...] [--json OUT]``
prints the comparison and exits with 2 if a pair is refused.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .report import shield_tally, shield_text
from .stats import paired_binary, paired_continuous

__all__ = ["ARM", "CLOSER_M", "compare", "evaluation_settings", "load_report", "main", "render"]

#: The arm of run 5's evaluations (``--arms A1.surprise``).
ARM = "A1.surprise"
#: Depth's true clearance this much below the known map's, in a world, is listed [m].
CLOSER_M = 0.2

#: What the flying process records of its settings (``timing.process``), compared per flight.
_PROCESS_KEYS = ("gc", "switch_interval_us", "affinity_reserve", "shadow_every", "torch_threads")


def load_report(directory: str | Path) -> dict[str, Any]:
    """The ``report.json`` of a ``brain-vpa-eval`` output directory."""
    path = Path(directory) / "report.json"
    if not path.is_file():
        raise FileNotFoundError(f"no report.json in {directory}")
    report: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return report


def _flights(report: dict[str, Any], arm: str) -> dict[int, dict[str, Any]]:
    return {int(e["seed"]): e for e in report.get("episodes", []) if e.get("arm") == arm}


def _shield_source(flight: dict[str, Any]) -> str:
    record = (flight.get("real_time") or {}).get("shield")
    return "known" if not record else str(record.get("points", "?"))


def _process(flight: dict[str, Any]) -> tuple[Any, ...]:
    process = ((flight.get("real_time") or {}).get("timing") or {}).get("process") or {}
    inference = process.get("inference") or {}
    where = (str(inference.get("device", "?")).split(":")[0], inference.get("dtype"))
    return (*(process.get(k) for k in _PROCESS_KEYS), where)


def _ell_max(flight: dict[str, Any]) -> Any:
    return ((flight.get("real_time") or {}).get("timing") or {}).get("ell_max_us")


def _one(values: set[Any]) -> Any:
    """One value, ``"mixed: ..."``, or ``None`` with none."""
    if len(values) == 1:
        return next(iter(values))
    return f"mixed: {sorted(map(str, values))}" if values else None


def evaluation_settings(report: dict[str, Any], arm: str = ARM) -> dict[str, Any]:
    """What must agree between the two arms of a pair: the report's own settings and, over its
    flights, the flying processes' and the stack's ``ell_max`` (one value, or ``"mixed: ..."``).

    A report records its ``stack_overrides`` but not the stack's defaults, so ``ell_max`` is
    read from each flight's timing record (Milestone 15): a flight at another default would
    otherwise pair unnoticed. Flights without a record (the mock plant) give ``None``."""
    calibration = report.get("calibration") or {}
    flights = _flights(report, arm).values()
    processes = {_process(f) for f in flights}
    process: Any = None
    if len(processes) == 1:
        process = dict(zip((*_PROCESS_KEYS, "models"), next(iter(processes)), strict=True))
    elif processes:
        process = f"mixed: {sorted(map(str, processes))}"
    return {
        "policy": report.get("policy"),
        "seeds": sorted(int(s) for s in report.get("seeds", [])),
        "stack_overrides": report.get("stack_overrides"),
        "runtime": report.get("runtime"),
        "calibration": {
            "source": calibration.get("source"),
            "overrides": calibration.get("overrides"),
        },
        "inference": (report.get("execution") or {}).get("inference"),
        "process": process,
        "ell_max_us": _one({_ell_max(f) for f in flights}),
    }


def _finite(value: Any) -> float:
    return float(value) if value is not None and math.isfinite(float(value)) else math.nan


def _binary(depth: list[bool], known: list[bool]) -> dict[str, Any]:
    paired = paired_binary(depth, known)
    return {
        "depth": int(sum(depth)),
        "known": int(sum(known)),
        "n": paired.n,
        "depth_only": paired.a_only,
        "known_only": paired.b_only,
        "p_exact": paired.test.p_exact,
    }


def _continuous(depth: list[float], known: list[float]) -> dict[str, Any]:
    paired = paired_continuous(depth, known)

    def num(value: float) -> float | None:
        return None if math.isnan(value) else round(value, 4)

    return {
        "n": paired.n,
        "depth_mean": num(paired.mean_a),
        "known_mean": num(paired.mean_b),
        "median_difference": num(paired.median_difference),
        "mean_difference": num(paired.mean_difference),
        "depth_higher": paired.test.positive,
        "depth_lower": paired.test.negative,
        "ties": paired.test.ties,
        "p_sign": paired.test.p_exact,
    }


def compare(
    known: dict[str, Any], depth: dict[str, Any], *, arm: str = ARM, closer_m: float = CLOSER_M
) -> dict[str, Any]:
    """Pair two reports world by world (see the module docstring). ``mismatches`` lists what
    keeps them from being the same evaluation but for the shield; the comparison is filled
    only when it is empty."""
    mismatches: list[str] = []
    a, b = evaluation_settings(known, arm), evaluation_settings(depth, arm)
    for key in a:
        if a[key] != b[key]:
            mismatches.append(f"{key}: known {a[key]!r}, depth {b[key]!r}")
    flights_k, flights_d = _flights(known, arm), _flights(depth, arm)
    if not flights_k or flights_k.keys() != flights_d.keys():
        only_k = sorted(flights_k.keys() - flights_d.keys())
        only_d = sorted(flights_d.keys() - flights_k.keys())
        mismatches.append(f"flights of {arm}: only known {only_k}, only depth {only_d}")
    sources_k = Counter(_shield_source(f) for f in flights_k.values())
    sources_d = Counter(_shield_source(f) for f in flights_d.values())
    if set(sources_k) - {"known"}:
        mismatches.append(f"the known arm's shields read {dict(sources_k)}")
    if set(sources_d) - {"depth"}:
        mismatches.append(f"the depth arm's shields read {dict(sources_d)}")
    out: dict[str, Any] = {
        "policy": a["policy"],
        "worlds": len(flights_k),
        "mismatches": mismatches,
        "shield_sources": {"known": dict(sources_k), "depth": dict(sources_d)},
    }
    if mismatches:
        return out
    seeds = sorted(flights_k)
    k = [flights_k[s] for s in seeds]
    d = [flights_d[s] for s in seeds]

    def rt(flight: dict[str, Any], key: str) -> Any:
        return (flight.get("real_time") or {}).get(key)

    clearance_k = [_finite(f.get("min_clearance_m")) for f in k]
    clearance_d = [_finite(f.get("min_clearance_m")) for f in d]
    closer = [
        {"seed": s, "known_m": round(ck, 3), "depth_m": round(cd, 3)}
        for s, ck, cd in zip(seeds, clearance_k, clearance_d, strict=True)
        if not (math.isnan(ck) or math.isnan(cd)) and cd < ck - closer_m
    ]
    differ = [
        {
            "seed": s,
            "known": fk["outcome"],
            "depth": fd["outcome"],
            "known_clearance_m": None if math.isnan(ck) else round(ck, 3),
            "depth_clearance_m": None if math.isnan(cd) else round(cd, 3),
        }
        for s, fk, fd, ck, cd in zip(seeds, k, d, clearance_k, clearance_d, strict=True)
        if fk["outcome"] != fd["outcome"]
    ]

    def invalid(flights: Sequence[dict[str, Any]]) -> dict[str, Any]:
        reasons: Counter[str] = Counter()
        count = 0
        for f in flights:
            if rt(f, "timing_valid") is False:
                count += 1
                for reason in rt(f, "timing_reasons") or ():
                    reasons[str(reason).split(" ")[0]] += 1
        return {"flights": count, "first_words": dict(reasons.most_common(5))}

    out.update(
        success=_binary([bool(f["success"]) for f in d], [bool(f["success"]) for f in k]),
        collision=_binary([bool(f["collision"]) for f in d], [bool(f["collision"]) for f in k]),
        contacts={
            "depth": sum(bool(rt(f, "contact")) for f in d),
            "known": sum(bool(rt(f, "contact")) for f in k),
        },
        restarts={
            "depth": sum(bool(rt(f, "restarted")) for f in d),
            "known": sum(bool(rt(f, "restarted")) for f in k),
        },
        min_clearance_m=_continuous(clearance_d, clearance_k),
        min_clearance_median_m={
            "depth": _median(clearance_d),
            "known": _median(clearance_k),
        },
        closer_than_known=closer,
        shield_fraction=_continuous(
            [_finite(f.get("shield_fraction")) for f in d],
            [_finite(f.get("shield_fraction")) for f in k],
        ),
        timing_invalid={"depth": invalid(d), "known": invalid(k)},
        outcomes_differ=differ,
        depth_shield=shield_tally([rt(f, "shield") for f in d]),
    )
    return out


def _median(values: Sequence[float]) -> float | None:
    finite = [v for v in values if not math.isnan(v)]
    return None if not finite else round(float(np.median(finite)), 3)


def _p(value: float) -> str:
    return f"{value:.3g}"


def render(results: dict[str, dict[str, Any]], *, closer_m: float = CLOSER_M) -> str:
    """The comparisons as text, one block per pair."""
    lines = ["D3: the shield on depth against the shield on the known map, on the same worlds"]
    for name, r in results.items():
        lines.append("")
        lines.append(f"== {name} ({r['policy']} drives, {r['worlds']} worlds)")
        if r["mismatches"]:
            lines.append("REFUSED: not the same evaluation but for the shield:")
            lines += [f"  - {m}" for m in r["mismatches"]]
            continue
        s, c = r["success"], r["collision"]
        lines.append(
            f"success: depth {s['depth']}/{s['n']}, known {s['known']}/{s['n']}; worlds only "
            f"depth succeeded {s['depth_only']}, only known {s['known_only']} "
            f"(McNemar exact p {_p(s['p_exact'])})"
        )
        lines.append(
            f"collisions: depth {c['depth']}, known {c['known']}; only depth {c['depth_only']}, "
            f"only known {c['known_only']} (p {_p(c['p_exact'])}); contacts depth "
            f"{r['contacts']['depth']}, known {r['contacts']['known']}; restarts depth "
            f"{r['restarts']['depth']}, known {r['restarts']['known']}"
        )
        m, med = r["min_clearance_m"], r["min_clearance_median_m"]
        lines.append(
            f"true clearance: median flight depth {med['depth']} m, known {med['known']} m; "
            f"depth minus known: median {m['median_difference']} m (depth closer in "
            f"{m['depth_lower']}, farther in {m['depth_higher']}, ties {m['ties']}; sign test "
            f"p {_p(m['p_sign'])}); more than {closer_m:g} m closer in "
            f"{len(r['closer_than_known'])}"
            + (
                ": "
                + ", ".join(
                    f"{x['seed']} ({x['known_m']} to {x['depth_m']} m)"
                    for x in r["closer_than_known"][:8]
                )
                if r["closer_than_known"]
                else ""
            )
        )
        f = r["shield_fraction"]
        lines.append(
            f"shield altered the command in {f['depth_mean']} of ticks with depth, "
            f"{f['known_mean']} with the known map (mean; depth more in {f['depth_higher']} "
            f"worlds, less in {f['depth_lower']}, sign test p {_p(f['p_sign'])})"
        )
        t = r["timing_invalid"]
        lines.append(
            f"timing-invalid flights: depth {t['depth']['flights']} {t['depth']['first_words']}, "
            f"known {t['known']['flights']} {t['known']['first_words']}"
        )
        lines.append(f"depth arm's shield: {shield_text(r['depth_shield'])}")
        if r["outcomes_differ"]:
            lines.append("worlds whose outcomes differ (seed: known -> depth, true clearance):")
            lines += [
                f"  {x['seed']}: {x['known']} -> {x['depth']} "
                f"({x['known_clearance_m']} -> {x['depth_clearance_m']} m)"
                for x in r["outcomes_differ"]
            ]
        else:
            lines.append("worlds whose outcomes differ: none")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m brain_vpa.eval.shield_ab",
        description="D3's A/B: the shield on depth against the shield on the known map",
    )
    parser.add_argument(
        "--pair",
        nargs=3,
        action="append",
        metavar=("NAME", "KNOWN_DIR", "DEPTH_DIR"),
        required=True,
        help="a name and two brain-vpa-eval output directories (known map, depth)",
    )
    parser.add_argument("--arm", default=ARM, help=f"the arm to pair (default {ARM})")
    parser.add_argument(
        "--closer-m", type=float, default=CLOSER_M, help="list worlds where depth came closer"
    )
    parser.add_argument("--json", type=Path, help="write the comparisons here")
    args = parser.parse_args(argv)
    results: dict[str, dict[str, Any]] = {}
    for name, known_dir, depth_dir in args.pair:
        results[name] = compare(
            load_report(known_dir), load_report(depth_dir), arm=args.arm, closer_m=args.closer_m
        )
    print(render(results, closer_m=args.closer_m))
    if args.json is not None:
        args.json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 2 if any(r["mismatches"] for r in results.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
