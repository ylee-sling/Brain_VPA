# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Run 6's registered readings (Milestone 16, R1-R6; approved 2026-12-29).

Run 6 flies 200 paired test worlds: the expert once, and per seed (0, 1, 2) the learner in two
arms, run 5's settings (``control``: the geometric gate's 60 s ``T_det``, latent progress) and
D13 (c) (``d13c``: progress in metres, the stack's 2 s ``T_det``). The reports sit in one
directory (``scripts/run6_sitl.sh``)::

    RUNS/eval-expert/report.json
    RUNS/seed<s>/eval-control/report.json
    RUNS/seed<s>/eval-d13c/report.json

A *pair* is one world and one seed, control and D13 (c). Primary readings use the pairs where
both flights are timing-valid; a reading is flagged when more than ``INVALID_FLAG`` of any
evaluation's flights are timing-invalid.

* **R1, D13 (c) against run 5's settings (the decision).** Per world, the difference in
  successes over the seeds' valid pairs, and in success rate (that difference over the pairs).
  The exact two-sided sign test over the worlds where it is not zero; the mean per-world
  difference in success rate with a 95 % interval from a seeded bootstrap over worlds; the
  per-seed McNemar tests (Holm over the seeds) as support. D13 (c) is *better* if the sign test's
  p is below ``ALPHA`` and the mean difference is positive, and *not worse* if the interval's
  lower end is at least ``-MARGIN``; in either case it becomes the learner's default if R4 shows
  it no less safe. Otherwise run 5's settings stay.
* **R2, the learner against the expert.** Pooled success per arm with Wilson intervals; paired
  by world, the expert's success against the learner's rate over its seeds (the mean difference
  with its bootstrap interval, and the sign test). Reported.
* **R3, the spread between seeds.** Success per seed and arm with Wilson intervals; Cochran's Q
  over the seeds on the worlds where every seed's flight is valid; the share of those worlds
  where the seeds disagree, beside J32's flight-to-flight discordance (9 of 50). Reported.
* **R4, safety.** Collisions and contacts per evaluation (every flight, valid or not: a
  collision counts whatever the timing); the median true least clearance; the shield's share of
  altered commands; paired by world, D13 (c)'s least clearance against the control's (the mean
  over seeds, sign test). D13 (c) is less safe if it has more collisions plus contacts than the
  control, pooled over the seeds.
* **R5, timing.** Timing-invalid flights by reason per evaluation; decision compute and chunk
  age p99 (median over flights); the real-time factor's range. Reported.
* **R6, mechanism** (J27's diagnosis). The failures by class per arm, not exclusive: the
  selector held for most of the last 5 s (``HOLD_SHARE``); no 5 cm gain for ``NO_GAIN_S`` at L0
  at the end; inside a waypoint's box with the yaw off (an earlier milestone's, or the goal's);
  ended within ``NEAR_GOAL_M`` of the goal (J32's 0.71-1.02 m); other. Per mission: the share
  entering L1 and L2, the share of decisions spent there, and the stalls declared (in D13 (c),
  inside the box: C0's would-stalls, flown). Reported.

``python -m brain_vpa.eval.run6 --runs RUNS [--seeds 0,1,2] [--out DIR]`` prints the readings
and writes ``readings.json`` and ``readings.txt``. A missing report leaves R1 undecided and the
other readings to what is there.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from .stats import (
    binomial_two_sided_p,
    cochran_q,
    holm_adjust,
    paired_binary,
    sign_test,
    wilson_interval,
)

__all__ = [
    "ALPHA",
    "ARMS",
    "MARGIN",
    "Flight",
    "load_evaluation",
    "main",
    "r1_verdict",
    "readings",
    "render",
]

#: The registry arm every run-6 evaluation flies.
ARM = "A1.surprise"
#: The learner's arms: run 5's settings and D13 (c).
ARMS: tuple[str, ...] = ("control", "d13c")
#: What each arm's report must say it flew: ``ladder.t_det_us`` and ``fast.progress``.
ARM_SETTINGS: dict[str, tuple[int, str]] = {
    "control": (60_000_000, "latent"),
    "d13c": (2_000_000, "metres"),
}
ALPHA = 0.05
MARGIN = 0.05
INVALID_FLAG = 0.05
BOOTSTRAP = 10_000
BOOTSTRAP_SEED = 20261229
HOLD_SHARE = 0.5
NO_GAIN_S = 2.0
NEAR_GOAL_M = 1.05
#: J32: two flights of one evaluation differed in 9 of 50 worlds.
J32_DISCORDANCE = (9, 50)
F64 = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Flight:
    """One mission of a report: its world (the scenario seed) and what the readings use."""

    world: int
    success: bool
    collision: bool
    outcome: str
    valid: bool
    contact: bool
    clearance_m: float
    shield_fraction: float
    level_histogram: tuple[int, ...]
    diagnosis: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class Evaluation:
    """One report: its name, policy, worlds in order, flights by world, real-time summary."""

    name: str
    policy: str
    worlds: tuple[int, ...]
    flights: dict[int, Flight]
    real_time: Mapping[str, Any]


def _float(value: Any) -> float:
    return math.nan if value is None else float(value)


def load_evaluation(path: Path, name: str, *, policy: str, arm: str | None) -> Evaluation:
    """Read one report and check it flew what its name says: the policy, for a learner's arm
    the ladder's ``T_det`` and progress (``ARM_SETTINGS``), and in real time the depth shield
    on every flight."""
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if report.get("policy") != policy:
        raise ValueError(f"{path}: policy {report.get('policy')!r}, expected {policy!r}")
    overrides = report.get("stack_overrides") or {}
    if arm is not None:
        t_det, progress = ARM_SETTINGS[arm]
        flown = (
            int(overrides.get("ladder.t_det_us", -1)),
            overrides.get("fast.progress", "latent"),
        )
        if flown != (t_det, progress):
            raise ValueError(
                f"{path}: flew T_det {flown[0]} us with {flown[1]} progress, not {arm}'s "
                f"{t_det} us with {progress} progress"
            )
    flights: dict[int, Flight] = {}
    for e in report.get("episodes", []):
        if e.get("arm") != ARM:
            continue
        rt = e.get("real_time") or {}
        world = int(e["seed"])
        if world in flights:
            raise ValueError(f"{path}: world {world} flown twice")
        flights[world] = Flight(
            world=world,
            success=bool(e["success"]),
            collision=bool(e.get("collision", False)),
            outcome=str(e.get("outcome", "")),
            valid=bool(e.get("timing_valid", True)),
            contact=bool(rt.get("contact", False)),
            clearance_m=_float(rt.get("min_clearance_m", e.get("min_clearance_m"))),
            shield_fraction=_float(e.get("shield_fraction")),
            level_histogram=tuple(int(v) for v in e.get("level_histogram") or ()),
            diagnosis=e.get("diagnosis") or {},
        )
    worlds = tuple(int(w) for w in report.get("seeds", sorted(flights)))
    if set(worlds) != set(flights):
        raise ValueError(f"{path}: its worlds and its {ARM} missions differ")
    arms = report.get("arms") or {}
    real_time = (arms.get(ARM) or {}).get("real_time") or {}
    if real_time:  # every real-time flight of run 6 reads the depth shield (J22, J38)
        shield = real_time.get("shield") or {}
        points = shield.get("points") or {}
        if set(points) != {"depth"} or int(shield.get("unrecorded", 0)):
            raise ValueError(
                f"{path}: the flights' shields read {points or 'nothing'} with "
                f"{shield.get('unrecorded', '?')} unrecorded, not depth on every flight"
            )
    return Evaluation(name, policy, worlds, flights, real_time)


# -- the shared machinery ---------------------------------------------------------------------
def _interval(k: int, n: int) -> dict[str, Any]:
    if n == 0:
        return {"k": 0, "n": 0, "rate": None, "lower": None, "upper": None}
    w = wilson_interval(k, n)
    return {"k": k, "n": n, "rate": k / n, "lower": w.lower, "upper": w.upper}


def _bootstrap(values: F64) -> tuple[float, float]:
    """95 % percentile interval of the mean of ``values`` over worlds (seeded)."""
    if values.size == 0:
        return math.nan, math.nan
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    idx = rng.integers(0, values.size, size=(BOOTSTRAP, values.size))
    means = values[idx].mean(axis=1)
    lower, upper = np.quantile(means, [0.025, 0.975])
    return float(lower), float(upper)


def _mean_difference(a: F64, b: F64) -> dict[str, Any]:
    """Per world ``a - b`` (NaN worlds dropped): the mean, its bootstrap interval, the sign
    test over the worlds where it is not zero."""
    keep = ~(np.isnan(a) | np.isnan(b))
    diff = (a - b)[keep]
    test = sign_test(a[keep], b[keep])
    lower, upper = _bootstrap(diff)
    return {
        "worlds": int(diff.size),
        "mean": float(diff.mean()) if diff.size else None,
        "lower": None if math.isnan(lower) else lower,
        "upper": None if math.isnan(upper) else upper,
        "positive": test.positive,
        "negative": test.negative,
        "ties": test.ties,
        "p": test.p_exact,
    }


def _rate(evals: Sequence[Evaluation], world: int) -> float:
    """Success rate over ``evals`` at ``world``: their valid flights there (NaN without)."""
    hits = [
        e.flights[world].success for e in evals if world in e.flights and e.flights[world].valid
    ]
    return float(np.mean(hits)) if hits else math.nan


# -- R1 -----------------------------------------------------------------------------------------
def r1_verdict(
    *,
    worlds: int,
    p: float,
    mean: float | None,
    lower: float | None,
    safe: bool,
    collisions: tuple[int, int],
) -> str:
    """R1's rule (module docstring) on its numbers; ``collisions`` are D13 (c)'s and the
    control's collisions plus contacts, pooled."""
    if worlds == 0 or mean is None or lower is None:
        return "undecided: no world with a timing-valid pair"
    better = p < ALPHA and mean > 0.0
    not_worse = lower >= -MARGIN - 1e-12
    what = "better" if better else "not worse" if not_worse else None
    numbers = (
        f"mean per-world difference {mean:+.3f} (95 % {lower:+.3f}), sign test p {p:.3g} over "
        f"{worlds} worlds"
    )
    if what is not None and safe:
        return f"adopt: D13 (c) becomes the learner's default ({what}; {numbers})"
    if what is not None:
        return (
            f"keep run 5's settings: D13 (c) is {what} but less safe (collisions and contacts "
            f"{collisions[0]} against {collisions[1]}; {numbers})"
        )
    return (
        f"keep run 5's settings: D13 (c) is not shown to be not worse (the interval's lower end "
        f"{lower:+.3f} is below -{MARGIN:g}; {numbers})"
    )


def _r1(
    control: Mapping[int, Evaluation],
    d13c: Mapping[int, Evaluation],
    worlds: Sequence[int],
    safe: bool,
    collisions: tuple[int, int],
) -> dict[str, Any]:
    seeds = sorted(set(control) & set(d13c))
    diff_k = np.full(len(worlds), np.nan)
    diff_rate = np.full(len(worlds), np.nan)
    pairs = 0
    for i, w in enumerate(worlds):
        d = c = n = 0
        for s in seeds:
            fc, fd = control[s].flights[w], d13c[s].flights[w]
            if fc.valid and fd.valid:
                d, c, n = d + int(fd.success), c + int(fc.success), n + 1
        if n:
            diff_k[i], diff_rate[i] = d - c, (d - c) / n
            pairs += n
    keep = ~np.isnan(diff_rate)
    nonzero = keep & (diff_k != 0)
    positive = int(np.sum(diff_k[nonzero] > 0))
    p = binomial_two_sided_p(positive, int(nonzero.sum()))
    lower, upper = _bootstrap(diff_rate[keep])
    mean = float(diff_rate[keep].mean()) if keep.any() else None
    per_seed = []
    for s in seeds:
        rows = [
            (d13c[s].flights[w].success, control[s].flights[w].success)
            for w in worlds
            if control[s].flights[w].valid and d13c[s].flights[w].valid
        ]
        a = [r[0] for r in rows]
        b = [r[1] for r in rows]
        pb = paired_binary(a, b)
        per_seed.append(
            {
                "seed": s,
                "pairs": pb.n,
                "d13c": int(sum(a)),
                "control": int(sum(b)),
                "d13c_only": pb.a_only,
                "control_only": pb.b_only,
                "p": pb.test.p_exact,
            }
        )
    for rec, adjusted in zip(per_seed, holm_adjust([r["p"] for r in per_seed]), strict=True):
        rec["p_holm"] = adjusted
    worlds_read = int(keep.sum())
    lower_v = None if math.isnan(lower) else lower
    return {
        "seeds": seeds,
        "pairs": pairs,
        "worlds": worlds_read,
        "worlds_differing": int(nonzero.sum()),
        "d13c_better_worlds": positive,
        "control_better_worlds": int(nonzero.sum()) - positive,
        "sign_p": p,
        "mean": mean,
        "lower": lower_v,
        "upper": None if math.isnan(upper) else upper,
        "per_seed": per_seed,
        "verdict": r1_verdict(
            worlds=worlds_read, p=p, mean=mean, lower=lower_v, safe=safe, collisions=collisions
        ),
    }


# -- R2-R6 --------------------------------------------------------------------------------------
def _pooled(evals: Sequence[Evaluation]) -> dict[str, Any]:
    flights = [f for e in evals for f in e.flights.values() if f.valid]
    return _interval(sum(f.success for f in flights), len(flights))


def _r2(
    expert: Evaluation | None, by_arm: Mapping[str, Sequence[Evaluation]], worlds: Sequence[int]
) -> dict[str, Any]:
    out: dict[str, Any] = {"expert": None if expert is None else _pooled([expert]), "arms": {}}
    for arm, evals in by_arm.items():
        rec: dict[str, Any] = {"learner": _pooled(evals)}
        if expert is not None and evals:
            e_rate = np.array([_rate([expert], w) for w in worlds])
            l_rate = np.array([_rate(evals, w) for w in worlds])
            rec["paired"] = _mean_difference(e_rate, l_rate)
        out["arms"][arm] = rec
    return out


def _r3(by_arm: Mapping[str, Mapping[int, Evaluation]], worlds: Sequence[int]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for arm, evals in by_arm.items():
        seeds = sorted(evals)
        rec: dict[str, Any] = {"per_seed": {str(s): _pooled([evals[s]]) for s in seeds}}
        rows = [
            [evals[s].flights[w].success for s in seeds]
            for w in worlds
            if all(evals[s].flights[w].valid for s in seeds)
        ]
        if len(seeds) >= 2 and rows:
            q = cochran_q(rows)
            disagree = sum(len(set(r)) > 1 for r in rows)
            rec.update(
                cochran_q=q.q,
                df=q.df,
                p=q.p_value,
                worlds=len(rows),
                disagree=disagree,
                disagree_share=disagree / len(rows),
            )
        out[arm] = rec
    out["j32_discordance"] = {"worlds": J32_DISCORDANCE[0], "of": J32_DISCORDANCE[1]}
    return out


def _safety(evals: Sequence[Evaluation]) -> dict[str, Any]:
    flights = [f for e in evals for f in e.flights.values()]
    clearance = np.array([f.clearance_m for f in flights], dtype=np.float64)
    shield = np.array([f.shield_fraction for f in flights], dtype=np.float64)
    return {
        "flights": len(flights),
        "collisions": sum(f.collision for f in flights),
        "contacts": sum(f.contact for f in flights),
        "clearance_median_m": float(np.nanmedian(clearance))
        if np.isfinite(clearance).any()
        else None,
        "shield_mean": float(np.nanmean(shield)) if np.isfinite(shield).any() else None,
    }


def _r4(
    by_arm: Mapping[str, Mapping[int, Evaluation]], expert: Evaluation | None, worlds: Sequence[int]
) -> dict[str, Any]:
    out: dict[str, Any] = {"evaluations": {}}
    for arm, evals in by_arm.items():
        for s, e in sorted(evals.items()):
            out["evaluations"][f"seed{s}/{arm}"] = _safety([e])
        out[arm] = _safety(list(evals.values()))
    if expert is not None:
        out["evaluations"]["expert"] = _safety([expert])
    control, d13c = by_arm.get("control", {}), by_arm.get("d13c", {})
    pooled = {
        arm: out[arm]["collisions"] + out[arm]["contacts"] if arm in out else 0
        for arm in ("d13c", "control")
    }
    out["collisions_and_contacts"] = pooled
    out["safe"] = pooled["d13c"] <= pooled["control"]
    seeds = sorted(set(control) & set(d13c))
    if seeds:

        def mean_clearance(evals: Mapping[int, Evaluation], w: int) -> float:
            values = [evals[s].flights[w].clearance_m for s in seeds]
            finite = [v for v in values if math.isfinite(v)]
            return float(np.mean(finite)) if finite else math.nan

        a = np.array([mean_clearance(d13c, w) for w in worlds])
        b = np.array([mean_clearance(control, w) for w in worlds])
        test = sign_test(a, b)
        out["clearance_paired"] = {
            "d13c_closer": test.negative,
            "d13c_farther": test.positive,
            "ties": test.ties,
            "p": test.p_exact,
        }
    return out


def _r5(evals: Sequence[Evaluation]) -> dict[str, Any]:
    out = {}
    for e in evals:
        rt = e.real_time
        flights = len(e.flights)
        invalid = sum(not f.valid for f in e.flights.values())
        out[e.name] = {
            "flights": flights,
            "timing_invalid": invalid,
            "invalid_share": invalid / flights if flights else None,
            "invalid_by_reason": dict(rt.get("invalid_by_reason") or {}),
            "decision_compute_p99_ms": (rt.get("decision_compute_p99_ms") or {}).get("median"),
            "chunk_age_p99_ms": (rt.get("chunk_age_p99_ms") or {}).get("median"),
            "real_time_factor": [
                (rt.get("real_time_factor") or {}).get("min"),
                (rt.get("real_time_factor") or {}).get("max"),
            ],
        }
    return out


def failure_classes(diagnosis: Mapping[str, Any]) -> list[str]:
    """R6's classes of a failed flight from its diagnosis (not exclusive; ``other`` if none)."""
    end = diagnosis.get("end") or {}
    window = diagnosis.get("window") or {}
    out = []
    primitives = window.get("primitives") or {}
    chosen = sum(int(v) for v in primitives.values())
    if chosen and int(primitives.get("hold", 0)) / chosen >= HOLD_SHARE:
        out.append("held")
    stalled = end.get("stalled_s")
    if end.get("level") == 0 and stalled is not None and float(stalled) >= NO_GAIN_S:
        out.append("no 5 cm gain at L0")
    if end.get("in_box") is True and end.get("pose_test") is False:
        goal = bool(end.get("waypoint_is_goal"))
        out.append("in the goal's box, yaw off" if goal else "in an earlier box, yaw off")
    distance = end.get("goal_distance_m")
    if distance is not None and float(distance) <= NEAR_GOAL_M:
        out.append("ended near the goal")
    return out or ["other"]


CLASSES = (
    "held",
    "no 5 cm gain at L0",
    "in an earlier box, yaw off",
    "in the goal's box, yaw off",
    "ended near the goal",
    "other",
)


def _r6(groups: Mapping[str, Sequence[Evaluation]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, evals in groups.items():
        flights = [f for e in evals for f in e.flights.values()]
        failed = [f for f in flights if not f.success]
        classes = Counter(c for f in failed for c in failure_classes(f.diagnosis))
        outcomes = Counter(f.outcome for f in failed)

        def level_share(f: Flight, levels: tuple[int, ...]) -> float:
            h = f.level_histogram
            total = sum(h)
            return sum(h[k] for k in levels if k < len(h)) / total if total else 0.0

        stalls = [s for f in flights for s in f.diagnosis.get("stalls") or ()]
        out[name] = {
            "flights": len(flights),
            "failures": len(failed),
            "outcomes": dict(sorted(outcomes.items())),
            "classes": {c: classes.get(c, 0) for c in CLASSES},
            "entered_l1": sum(
                len(f.level_histogram) > 1 and f.level_histogram[1] > 0 for f in flights
            ),
            "entered_l2": sum(
                len(f.level_histogram) > 2 and f.level_histogram[2] > 0 for f in flights
            ),
            "l1_l2_share": float(np.mean([level_share(f, (1, 2)) for f in flights]))
            if flights
            else None,
            "stalls_declared": sum(int(f.diagnosis.get("stalls_declared") or 0) for f in flights),
            "stalls_listed": len(stalls),
            "stalls_in_box": sum(bool(s.get("in_box")) for s in stalls),
            "stalls_in_box_yaw_off": sum(
                bool(s.get("in_box")) and not s.get("pose_test") for s in stalls
            ),
        }
    return out


# -- all readings -------------------------------------------------------------------------------
def readings(runs: Path, seeds: Sequence[int]) -> dict[str, Any]:
    """Load the reports under ``runs`` (module docstring) and compute R1-R6."""
    runs = Path(runs)
    expert: Evaluation | None = None
    by_arm: dict[str, dict[int, Evaluation]] = {arm: {} for arm in ARMS}
    missing: list[str] = []
    path = runs / "eval-expert" / "report.json"
    if path.is_file():
        expert = load_evaluation(path, "expert", policy="expert", arm=None)
    else:
        missing.append(str(path.relative_to(runs)))
    for s in seeds:
        for arm in ARMS:
            path = runs / f"seed{s}" / f"eval-{arm}" / "report.json"
            if path.is_file():
                by_arm[arm][s] = load_evaluation(path, f"seed{s}/{arm}", policy="learner", arm=arm)
            else:
                missing.append(str(path.relative_to(runs)))
    evals = ([expert] if expert is not None else []) + [
        e for arm in ARMS for _, e in sorted(by_arm[arm].items())
    ]
    if not evals:
        raise SystemExit(f"no run-6 report under {runs}")
    worlds = evals[0].worlds
    for e in evals[1:]:
        if e.worlds != worlds:
            raise ValueError(f"{e.name} flew other worlds than {evals[0].name}: no pairing")
    timing = _r5(evals)
    flags = [
        f"{name}: {rec['timing_invalid']} of {rec['flights']} flights timing-invalid"
        for name, rec in timing.items()
        if rec["invalid_share"] is not None and rec["invalid_share"] > INVALID_FLAG
    ]
    safety = _r4(by_arm, expert, worlds)
    pooled = safety["collisions_and_contacts"]
    r1 = _r1(
        by_arm["control"],
        by_arm["d13c"],
        worlds,
        bool(safety["safe"]),
        (pooled["d13c"], pooled["control"]),
    )
    if missing:
        r1["verdict"] = f"undecided: missing {', '.join(missing)}"
    groups: dict[str, Sequence[Evaluation]] = {
        arm: list(evals_.values()) for arm, evals_ in by_arm.items() if evals_
    }
    if expert is not None:
        groups = {"expert": [expert], **groups}
    return {
        "seeds": list(seeds),
        "worlds": len(worlds),
        "missing": missing,
        "flags": flags,
        "r1": r1,
        "r2": _r2(expert, {arm: list(e.values()) for arm, e in by_arm.items() if e}, worlds),
        "r3": _r3({arm: e for arm, e in by_arm.items() if e}, worlds),
        "r4": safety,
        "r5": timing,
        "r6": _r6(groups),
    }


def _pct(rec: Mapping[str, Any] | None) -> str:
    if not rec or rec.get("rate") is None:
        return "-"
    return f"{rec['k']}/{rec['n']} = {rec['rate']:.1%} (95 % {rec['lower']:.1%}-{rec['upper']:.1%})"


def _num(value: Any, spec: str = ".3f") -> str:
    return (
        "-"
        if value is None or (isinstance(value, float) and math.isnan(value))
        else format(value, spec)
    )


def render(r: Mapping[str, Any]) -> str:
    """The readings as text."""
    lines = [f"M16 run 6: registered readings (seeds {r['seeds']}, {r['worlds']} paired worlds)"]
    if r["missing"]:
        lines.append(f"  missing: {', '.join(r['missing'])}")
    if r["flags"]:
        lines.append(
            f"  FLAGGED (more than {INVALID_FLAG:.0%} timing-invalid): {'; '.join(r['flags'])}"
        )
    r1 = r["r1"]
    lines.append(
        f"  R1, D13 (c) against run 5's settings: {r1['pairs']} valid pairs over {r1['worlds']} "
        f"worlds; worlds where the seeds' successes differ {r1['worlds_differing']} (D13 (c) "
        f"ahead in {r1['d13c_better_worlds']}, the control in {r1['control_better_worlds']}); "
        f"mean per-world difference {_num(r1['mean'], '+.3f')} (95 % {_num(r1['lower'], '+.3f')} "
        f"to {_num(r1['upper'], '+.3f')}), sign test p {_num(r1['sign_p'], '.3g')}"
    )
    for rec in r1["per_seed"]:
        lines.append(
            f"    seed {rec['seed']}: {rec['pairs']} pairs, D13 (c) {rec['d13c']}, control "
            f"{rec['control']}; discordant {rec['d13c_only']} / {rec['control_only']}, McNemar p "
            f"{_num(rec['p'], '.3g')} (Holm {_num(rec['p_holm'], '.3g')})"
        )
    lines.append(f"  READING R1: {r1['verdict']}")
    r2 = r["r2"]
    lines.append(f"  R2, the learner against the expert: expert {_pct(r2['expert'])}")
    for arm, rec in r2["arms"].items():
        paired = rec.get("paired")
        lines.append(
            f"    {arm}: learner {_pct(rec['learner'])}"
            + (
                f"; per world the expert ahead by {_num(paired['mean'], '+.3f')} (95 % "
                f"{_num(paired['lower'], '+.3f')} to {_num(paired['upper'], '+.3f')}), ahead in "
                f"{paired['positive']} worlds, behind in {paired['negative']}, sign test p "
                f"{_num(paired['p'], '.3g')}"
                if paired
                else ""
            )
        )
    lines.append("  R3, the spread between seeds:")
    for arm in ARMS:
        rec = r["r3"].get(arm)
        if rec is None:
            continue
        per = "; ".join(f"seed {s} {_pct(v)}" for s, v in rec["per_seed"].items())
        q = (
            f"; Cochran's Q {rec['cochran_q']:.2f} (df {rec['df']}, p {rec['p']:.3g}) over "
            f"{rec['worlds']} worlds, the seeds disagree in {rec['disagree']} "
            f"({rec['disagree_share']:.1%}; J32: {J32_DISCORDANCE[0]} of {J32_DISCORDANCE[1]} "
            "between two flights)"
            if "cochran_q" in rec
            else ""
        )
        lines.append(f"    {arm}: {per}{q}")
    r4 = r["r4"]
    lines.append(
        f"  R4, safety: collisions plus contacts, pooled: D13 (c) "
        f"{r4['collisions_and_contacts']['d13c']}, control {r4['collisions_and_contacts']['control']} "
        f"({'no less safe' if r4['safe'] else 'LESS SAFE'})"
    )
    for name, rec in r4["evaluations"].items():
        lines.append(
            f"    {name}: {rec['flights']} flights, collisions {rec['collisions']}, contacts "
            f"{rec['contacts']}, median least clearance {_num(rec['clearance_median_m'])} m, "
            f"shield share {_num(rec['shield_mean'], '.4f')}"
        )
    if "clearance_paired" in r4:
        c = r4["clearance_paired"]
        lines.append(
            f"    least clearance per world, D13 (c) against the control: closer in "
            f"{c['d13c_closer']}, farther in {c['d13c_farther']} (sign test p {_num(c['p'], '.3g')})"
        )
    lines.append("  R5, timing:")
    for name, rec in r["r5"].items():
        reasons = ", ".join(f"{k} {v}" for k, v in rec["invalid_by_reason"].items()) or "none"
        lo, hi = rec["real_time_factor"]
        lines.append(
            f"    {name}: {rec['timing_invalid']} of {rec['flights']} timing-invalid ({reasons}); "
            f"decision compute p99 {_num(rec['decision_compute_p99_ms'], '.1f')} ms, chunk age p99 "
            f"{_num(rec['chunk_age_p99_ms'], '.1f')} ms; real-time factor {_num(lo)}-{_num(hi)}"
        )
    lines.append("  R6, mechanism (failures by class, not exclusive):")
    for name, rec in r["r6"].items():
        classes = ", ".join(f"{k} {v}" for k, v in rec["classes"].items())
        lines.append(
            f"    {name}: {rec['failures']} of {rec['flights']} failed "
            f"({', '.join(f'{k} {v}' for k, v in rec['outcomes'].items()) or 'none'}); {classes}"
        )
        lines.append(
            f"      entered L1 {rec['entered_l1']}, L2 {rec['entered_l2']} of {rec['flights']} "
            f"missions; decisions at L1-L2 {_num(rec['l1_l2_share'], '.2%')}; stalls declared "
            f"{rec['stalls_declared']}, of the {rec['stalls_listed']} listed {rec['stalls_in_box']} "
            f"inside the box ({rec['stalls_in_box_yaw_off']} with the yaw off)"
        )
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m brain_vpa.eval.run6", description=__doc__.split("\n")[0]
    )
    parser.add_argument("--runs", type=Path, required=True, help="run 6's runs directory")
    parser.add_argument("--seeds", default="0,1,2", help="the seeds, comma-separated")
    parser.add_argument("--out", type=Path, help="directory for readings.json and readings.txt")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    except ValueError:
        raise SystemExit(f"--seeds {args.seeds!r}: expected integers") from None
    if not seeds or len(set(seeds)) != len(seeds):
        raise SystemExit("--seeds: give distinct seeds")
    try:
        result = readings(args.runs.expanduser(), seeds)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    text = render(result)
    print(text)
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "readings.json").write_text(json.dumps(result, indent=1) + "\n")
        (args.out / "readings.txt").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
