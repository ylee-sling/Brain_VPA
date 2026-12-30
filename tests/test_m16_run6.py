# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 16, phase C2: run 6's registered readings and what they read.

Seeded tests with controls. The flight diagnosis lists the ladder's stall declarations (entries
into L1 from L0; control: an L2 jump is none). The chi-square tail and Cochran's Q against
tables' quantiles, a table worked by hand and McNemar's statistic (controls: bad input refused).
``eval/run6.py``: R1's rule at its boundaries; R1 end to end on synthetic reports (better, no
different and worse; invalid pairs left out; a collision more makes D13 (c) less safe); R2-R6
against hand counts; reports that flew the wrong settings, other worlds or another shield than
depth are refused; missing reports leave R1 undecided; the command line writes the readings;
an evaluation's default record is the D13 (c) arm's, and run 5's named settings the control's
(J42)."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from conftest import rng_for

from brain_vpa.app import run_eval
from brain_vpa.contracts import InterfaceSpec
from brain_vpa.eval import run6
from brain_vpa.eval.diagnosis import flight_diagnosis
from brain_vpa.eval.recorder import DecisionLog, TickLog
from brain_vpa.eval.stats import chi2_sf, chi2_sf_1df, cochran_q, mcnemar

WORLDS = list(range(1_000_000, 1_000_200))
CONTROL = {"fast.gate_threshold": 1.0e9, "ladder.t_det_us": 60_000_000}
D13C = {**CONTROL, "ladder.t_det_us": 2_000_000, "fast.progress": "metres"}


# -- the diagnosis's stall declarations --------------------------------------------------------
def _logs(spec: InterfaceSpec, levels: list[int], xs: list[float]) -> tuple[DecisionLog, TickLog]:
    n = len(levels)
    wp = np.array([4.0, 0.0, 1.5, 0.0])
    t_cap = np.arange(n, dtype=np.int64) * 20_000
    decisions = DecisionLog(
        t_cap_us=t_cap,
        t_us=t_cap + 20_000,
        views=np.zeros((n, spec.n_views, *spec.obs_shape), dtype=np.uint8),
        state=np.zeros((n, spec.d_state), dtype=np.float32),
        z=np.zeros((n, spec.d_latent), dtype=spec.latent_dtype),
        pose=np.array([[x, 0.0, 1.5, 0.0] for x in xs]),
        waypoint=np.tile(wp, (n, 1)),
        u=np.ones(n, dtype=np.int64),
        m=np.ones(n, dtype=np.int64),
        level=np.array(levels),
        hold=np.zeros(n, dtype=bool),
        complete=np.zeros(n, dtype=bool),
        terminal=np.zeros(n, dtype=bool),
        advanced=np.zeros(n, dtype=bool),
        installed=np.zeros(n, dtype=bool),
        cause=(None,) * n,
        sigma_bar=np.zeros(n),
        ood=np.zeros(n),
        surprise=np.zeros(n),
        flags=np.zeros(n, dtype=np.int64),
        compute_ns=np.zeros(n, dtype=np.int64),
        goal_distance=np.ones(n),
        goal_t_snap_us=np.zeros(n, dtype=np.int64),
    )
    empty = np.zeros((0, 4))
    ticks = TickLog(
        t_us=np.zeros(0, dtype=np.int64),
        a_exe=empty,
        candidate=empty,
        hold=np.zeros(0, dtype=bool),
        intervened=np.zeros(0, dtype=bool),
        backoff=np.zeros(0, dtype=bool),
        brake_hold=np.zeros(0, dtype=bool),
        alpha=np.zeros(0),
        alpha_allo=np.zeros(0),
        expert=np.zeros(0, dtype=bool),
        perturbed=np.zeros(0, dtype=bool),
        omega=empty,
        geometry=np.zeros((0, 3 + spec.n_sectors)),
    )
    return decisions, ticks


def test_the_diagnosis_lists_the_ladders_stall_declarations(spec: InterfaceSpec) -> None:
    """Two entries into L1 from L0 (one 0.8 m short, one inside the box); the L2 that follows
    the first and a jump from L0 straight to L2 are no declarations (control)."""
    levels = [0, 0, 1, 1, 2, 0, 0, 1, 0, 2]
    xs = [0.0, 3.0, 3.2, 3.2, 3.2, 3.6, 3.7, 3.7, 3.7, 3.7]
    d, t = _logs(spec, levels, xs)
    record = flight_diagnosis(
        d, t, goal=[4.0, 0.0, 1.5, 0.0], yaw_rad=math.radians(10.0), n_dw=3,
        min_free_range_m=1.0, n_sectors=spec.n_sectors,
    )  # fmt: skip
    assert record["stalls_declared"] == 2
    first, second = record["stalls"]
    assert first["t_s"] == 0.04 and first["waypoint_distance_m"] == pytest.approx(0.8)
    assert not first["in_box"] and second["in_box"] and second["pose_test"]
    assert second["waypoint_is_goal"] is True
    json.dumps(record, allow_nan=False)


# -- C2: run 6's readings ------------------------------------------------------------------------
def _report(
    policy: str,
    success: dict[int, bool],
    overrides: dict[str, Any],
    *,
    invalid: set[int] = frozenset(),  # type: ignore[assignment]
    collisions: set[int] = frozenset(),  # type: ignore[assignment]
    contacts: set[int] = frozenset(),  # type: ignore[assignment]
    clearance: float = 1.0,
    diagnosis: dict[int, dict[str, Any]] | None = None,
    levels: dict[int, list[int]] | None = None,
    shield: dict[str, int] | None = None,
) -> dict[str, Any]:
    episodes = []
    for w in WORLDS:
        ok = success[w]
        episodes.append(
            {
                "arm": "A1.surprise",
                "seed": w,
                "success": ok,
                "collision": w in collisions,
                "outcome": "success" if ok else "collision" if w in collisions else "timeout",
                "timing_valid": w not in invalid,
                "real_time": {"contact": w in contacts, "min_clearance_m": clearance},
                "shield_fraction": 0.01,
                "level_histogram": (levels or {}).get(w, [100, 0, 0, 0, 0]),
                "diagnosis": (diagnosis or {}).get(w, {}),
            }
        )
    return {
        "policy": policy,
        "seeds": WORLDS,
        "episodes": episodes,
        "stack_overrides": overrides,
        "arms": {
            "A1.surprise": {
                "real_time": {
                    "flights": len(WORLDS),
                    "shield": {
                        "flights": len(WORLDS),
                        "unrecorded": 0,
                        "points": {"depth": len(WORLDS)} if shield is None else shield,
                    },
                    "invalid_by_reason": {"compute": len(invalid)} if invalid else {},
                    "decision_compute_p99_ms": {"median": 6.0},
                    "chunk_age_p99_ms": {"median": 41.0},
                    "real_time_factor": {"min": 0.98, "max": 1.0},
                }
            }
        },
    }


def _outcomes(rate: float, group: int) -> dict[int, bool]:
    rng = rng_for(group, 0)
    return {w: bool(rng.random() < rate) for w in WORLDS}


def _write(runs: Path, name: str, report: dict[str, Any]) -> None:
    path = runs / name / "report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report))


def _layout(
    runs: Path,
    control: dict[int, dict[int, bool]],
    d13c: dict[int, dict[int, bool]],
    *,
    expert: dict[int, bool] | None = None,
    per_seed: dict[int, dict[str, Any]] | None = None,
) -> None:
    """The seven reports; ``per_seed`` adds :func:`_report`'s options to a seed's D13 (c)."""
    _write(runs, "eval-expert", _report("expert", expert or _outcomes(0.95, 30), CONTROL))
    for s in (0, 1, 2):
        extra = (per_seed or {}).get(s, {})
        _write(runs, f"seed{s}/eval-control", _report("learner", control[s], CONTROL))
        _write(runs, f"seed{s}/eval-d13c", _report("learner", d13c[s], D13C, **extra))


def test_r1_rule_at_its_boundaries() -> None:
    """Better: p below 0.05 and a positive mean. Not worse: the lower end at -0.05 or above
    (inclusive). Either needs R4's safety; otherwise run 5's settings stay."""

    def verdict(p: float, mean: float, lower: float, safe: bool = True) -> str:
        return run6.r1_verdict(
            worlds=200, p=p, mean=mean, lower=lower, safe=safe, collisions=(1, 0)
        )

    assert verdict(0.049, 0.02, -0.2).startswith(
        "adopt: D13 (c) becomes the learner's default (better"
    )
    assert verdict(0.05, 0.02, -0.0501).startswith("keep run 5's settings: D13 (c) is not shown")
    assert verdict(0.5, 0.0, -0.05).startswith(
        "adopt: D13 (c) becomes the learner's default (not worse"
    )
    assert verdict(0.01, -0.03, -0.0499).startswith("adopt") and "not worse" in verdict(
        0.01, -0.03, -0.0499
    )
    assert verdict(0.01, -0.03, -0.06).startswith("keep run 5's settings: D13 (c) is not shown")
    assert verdict(0.001, 0.1, 0.05, safe=False).startswith(
        "keep run 5's settings: D13 (c) is better but less safe (collisions and contacts 1 against 0"
    )
    assert run6.r1_verdict(
        worlds=0, p=1.0, mean=None, lower=None, safe=True, collisions=(0, 0)
    ).startswith("undecided")


def test_r1_end_to_end(tmp_path: Path) -> None:
    """D13 (c) wins 30 extra worlds per seed: better, adopted. Control: identical arms are not
    worse (adopted as the stack's own); losing 40 worlds per seed keeps run 5's settings; one
    collision more makes D13 (c) less safe; invalid pairs are left out of R1 and, past 5 % of an
    evaluation's flights, flag the reading."""
    control = {s: _outcomes(0.7, 40 + s) for s in (0, 1, 2)}
    failures = {s: [w for w in WORLDS if not control[s][w]] for s in (0, 1, 2)}
    better = {s: {**control[s], **{w: True for w in failures[s][:30]}} for s in (0, 1, 2)}
    _layout(tmp_path / "better", control, better)
    r = run6.readings(tmp_path / "better", [0, 1, 2])
    assert r["r1"]["verdict"].startswith("adopt: D13 (c) becomes the learner's default (better")
    assert r["r1"]["pairs"] == 600 and r["r1"]["control_better_worlds"] == 0
    assert r["r1"]["mean"] == pytest.approx(30 / 200, abs=1e-12)
    assert all(rec["d13c_only"] == 30 and rec["control_only"] == 0 for rec in r["r1"]["per_seed"])
    _layout(tmp_path / "same", control, control)
    same = run6.readings(tmp_path / "same", [0, 1, 2])["r1"]
    assert same["mean"] == 0.0 and same["lower"] == 0.0 and same["sign_p"] == 1.0
    assert same["verdict"].startswith("adopt: D13 (c) becomes the learner's default (not worse")
    successes = {s: [w for w in WORLDS if control[s][w]] for s in (0, 1, 2)}
    worse = {s: {**control[s], **{w: False for w in successes[s][:40]}} for s in (0, 1, 2)}
    _layout(tmp_path / "worse", control, worse)
    assert run6.readings(tmp_path / "worse", [0, 1, 2])["r1"]["verdict"].startswith(
        "keep run 5's settings: D13 (c) is not shown to be not worse"
    )
    crash = {0: {"collisions": {failures[0][0]}}}
    _layout(tmp_path / "crash", control, better, per_seed=crash)
    crashed = run6.readings(tmp_path / "crash", [0, 1, 2])
    assert crashed["r4"]["collisions_and_contacts"] == {"d13c": 1, "control": 0}
    assert crashed["r1"]["verdict"].startswith(
        "keep run 5's settings: D13 (c) is better but less safe"
    )
    ten = {1: {"invalid": set(WORLDS[:10])}}
    _layout(tmp_path / "ten", control, better, per_seed=ten)
    r10 = run6.readings(tmp_path / "ten", [0, 1, 2])
    assert r10["r1"]["pairs"] == 590 and r10["flags"] == []  # exactly 5 %: not flagged
    eleven = {1: {"invalid": set(WORLDS[:11])}}
    _layout(tmp_path / "eleven", control, better, per_seed=eleven)
    r11 = run6.readings(tmp_path / "eleven", [0, 1, 2])
    assert r11["flags"] == ["seed1/d13c: 11 of 200 flights timing-invalid"]
    assert "FLAGGED" in run6.render(r11)


def test_chi_square_and_cochrans_q() -> None:
    """chi2_sf is 0.05 at the 95 % quantiles of 1-5 degrees of freedom and agrees with the 1-df
    form. Cochran's Q matches a table worked by hand, is McNemar's uncorrected statistic for two
    treatments, ignores blocks that agree throughout and the order of rows and columns, and is 0
    with p 1 when every block agrees (controls: bad degrees of freedom, statistics and tables
    are refused)."""
    quantiles = {
        1: 3.841458820694124,
        2: 5.991464547107979,
        3: 7.814727903251178,
        4: 9.487729036781154,
        5: 11.070497693516351,
    }
    for df, x in quantiles.items():
        assert chi2_sf(x, df) == pytest.approx(0.05, abs=1e-9)
    for x in (0.0, 0.5, 2.0, 10.0):
        assert chi2_sf(x, 1) == pytest.approx(chi2_sf_1df(x), abs=1e-14)
    assert chi2_sf(0.0, 4) == 1.0 and chi2_sf(1e4, 3) < 1e-12
    for df, x in ((0, 1.0), (2, -1.0), (2, math.nan)):
        with pytest.raises(ValueError):
            chi2_sf(x, df)
    # Four worlds, three seeds: C = (3, 2, 1), R = (2, 1, 3, 0), N = 6: Q = 2 * 6 / 4 = 3.
    worked = cochran_q([[1, 1, 0], [1, 0, 0], [1, 1, 1], [0, 0, 0]])
    assert (worked.n, worked.k, worked.df) == (4, 3, 2) and worked.q == pytest.approx(3.0)
    assert worked.p_value == pytest.approx(math.exp(-1.5), abs=1e-12)
    # Two treatments: b = 7 blocks where only the first succeeds, c = 2 where only the second.
    pairs = [[1, 0]] * 7 + [[0, 1]] * 2 + [[1, 1]] * 5 + [[0, 0]] * 6
    two = cochran_q(pairs)
    assert two.q == pytest.approx(25 / 9) and two.q == pytest.approx(
        mcnemar(7, 2, correction=False).statistic
    )
    assert two.p_value == pytest.approx(chi2_sf_1df(25 / 9), abs=1e-14)
    rng = rng_for(16, 3)
    table = rng.random((40, 3)) < 0.6
    base = cochran_q(table)
    shuffled = table[rng.permutation(40)][:, rng.permutation(3)]
    padded = np.vstack([table, np.ones((5, 3), bool), np.zeros((5, 3), bool)])
    assert cochran_q(shuffled).q == pytest.approx(base.q) and cochran_q(padded).q == pytest.approx(
        base.q
    )
    agree = cochran_q([[1, 1, 1], [0, 0, 0]])
    assert (agree.q, agree.p_value) == (0.0, 1.0)
    for bad in ([1, 0, 1], [[1], [0]]):
        with pytest.raises(ValueError):
            cochran_q(bad)


def test_r2_to_r5_against_hand_counts(tmp_path: Path) -> None:
    control = {s: _outcomes(0.6, 50 + s) for s in (0, 1, 2)}
    d13c = {s: _outcomes(0.65, 60 + s) for s in (0, 1, 2)}
    expert = _outcomes(0.9, 70)
    _layout(
        tmp_path,
        control,
        d13c,
        expert=expert,
        per_seed={2: {"contacts": {WORLDS[5]}, "clearance": 0.8}},
    )
    r = run6.readings(tmp_path, [0, 1, 2])
    assert r["r2"]["expert"]["k"] == sum(expert.values())
    learner = r["r2"]["arms"]["d13c"]["learner"]
    assert (learner["k"], learner["n"]) == (sum(sum(d13c[s].values()) for s in (0, 1, 2)), 600)
    rates = np.array([np.mean([d13c[s][w] for s in (0, 1, 2)]) for w in WORLDS])
    e = np.array([float(expert[w]) for w in WORLDS])
    paired = r["r2"]["arms"]["d13c"]["paired"]
    assert paired["mean"] == pytest.approx(float(np.mean(e - rates)))
    assert paired["positive"] == int(np.sum(e > rates)) and paired["negative"] == int(
        np.sum(e < rates)
    )
    table = [[d13c[s][w] for s in (0, 1, 2)] for w in WORLDS]
    q = cochran_q(table)
    assert r["r3"]["d13c"]["cochran_q"] == pytest.approx(q.q) and r["r3"]["d13c"][
        "p"
    ] == pytest.approx(q.p_value)
    assert r["r3"]["d13c"]["disagree"] == sum(len(set(row)) > 1 for row in table)
    assert r["r4"]["evaluations"]["seed2/d13c"]["contacts"] == 1
    assert r["r4"]["evaluations"]["seed2/d13c"]["clearance_median_m"] == pytest.approx(0.8)
    assert r["r4"]["clearance_paired"]["d13c_closer"] == 200  # 0.8 against 1.0 m everywhere
    assert r["r5"]["seed0/control"]["decision_compute_p99_ms"] == 6.0
    assert r["r5"]["expert"]["timing_invalid"] == 0


def test_r6_classes_and_stalls() -> None:
    """Each class at its boundary; ``other`` when none applies; the classes are not exclusive."""
    held = {"window": {"primitives": {"hold": 3, "forward": 3}}}
    assert run6.failure_classes(held) == ["held"]
    assert run6.failure_classes({"window": {"primitives": {"hold": 2, "forward": 3}}}) == ["other"]
    assert run6.failure_classes({"end": {"level": 0, "stalled_s": 2.0}}) == ["no 5 cm gain at L0"]
    assert run6.failure_classes({"end": {"level": 0, "stalled_s": 1.99}}) == ["other"]
    assert run6.failure_classes({"end": {"level": 1, "stalled_s": 9.0}}) == ["other"]
    box = {
        "end": {
            "in_box": True,
            "pose_test": False,
            "waypoint_is_goal": False,
            "goal_distance_m": 1.06,
        }
    }
    assert run6.failure_classes(box) == ["in an earlier box, yaw off"]
    near = {
        "end": {
            "in_box": True,
            "pose_test": False,
            "waypoint_is_goal": True,
            "goal_distance_m": 1.05,
        }
    }
    assert run6.failure_classes(near) == ["in the goal's box, yaw off", "ended near the goal"]
    assert run6.failure_classes({}) == ["other"]


def test_r6_end_to_end_and_the_refusals(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """R6 counts the failures' classes and the declared stalls per arm. A control report that
    flew metres, or one with other worlds, is refused; missing reports leave R1 undecided; the
    command line writes the readings."""
    control = {s: {w: w % 4 != 0 for w in WORLDS} for s in (0, 1, 2)}
    held = {"window": {"primitives": {"hold": 9, "forward": 1}}}
    stalls = {
        "stalls_declared": 3,
        "stalls": [{"in_box": True, "pose_test": False}] * 2 + [{"in_box": False}],
    }
    diag = {w: {**held, **stalls} for w in WORLDS if w % 4 == 0}
    levels = {w: [80, 10, 10, 0, 0] for w in WORLDS if w % 4 == 0}
    _layout(
        tmp_path / "a",
        control,
        control,
        per_seed={s: {"diagnosis": diag, "levels": levels} for s in (0, 1, 2)},
    )
    r = run6.readings(tmp_path / "a", [0, 1, 2])
    rec = r["r6"]["d13c"]
    assert rec["failures"] == 150 and rec["classes"]["held"] == 150 and rec["classes"]["other"] == 0
    assert rec["stalls_declared"] == 450 and rec["stalls_in_box"] == 300
    assert rec["stalls_in_box_yaw_off"] == 300 and rec["entered_l2"] == 150
    assert r["r6"]["control"]["classes"]["other"] == 150  # control: no diagnosis recorded
    bad = _report("learner", control[0], {**CONTROL, "fast.progress": "metres"})
    _write(tmp_path / "a", "seed0/eval-control", bad)
    with pytest.raises(ValueError, match="not control's"):
        run6.readings(tmp_path / "a", [0, 1, 2])
    other = _report("learner", control[0], CONTROL)
    other["seeds"] = other["seeds"][::-1]
    _write(tmp_path / "a", "seed0/eval-control", other)
    with pytest.raises(ValueError, match="other worlds"):
        run6.readings(tmp_path / "a", [0, 1, 2])
    _layout(tmp_path / "b", control, control)
    (tmp_path / "b" / "seed2" / "eval-d13c" / "report.json").unlink()
    partial = run6.readings(tmp_path / "b", [0, 1, 2])
    assert partial["r1"]["verdict"] == "undecided: missing seed2/eval-d13c/report.json"
    assert run6.main(["--runs", str(tmp_path / "b"), "--out", str(tmp_path / "out")]) == 0
    assert capsys.readouterr().out.startswith("M16 run 6: registered readings")
    written = json.loads((tmp_path / "out" / "readings.json").read_text())
    assert written["missing"] == ["seed2/eval-d13c/report.json"]
    with pytest.raises(SystemExit):
        run6.main(["--runs", str(tmp_path / "b"), "--seeds", "0,0"])


def test_the_loaded_flights_keep_what_the_readings_need(tmp_path: Path) -> None:
    report = _report(
        "learner", {w: True for w in WORLDS}, D13C, invalid={WORLDS[3]}, contacts={WORLDS[4]}
    )
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report))
    e = run6.load_evaluation(path, "seed0/d13c", policy="learner", arm="d13c")
    assert len(e.flights) == 200 and not e.flights[WORLDS[3]].valid and e.flights[WORLDS[4]].contact
    with pytest.raises(ValueError, match="policy"):
        run6.load_evaluation(path, "x", policy="expert", arm=None)
    assert dataclasses.is_dataclass(e.flights[WORLDS[0]])
    # Control: one flight on the known map's points, or one with no shield record, is refused.
    for shield in ({"depth": 199, "known": 1}, {"known": 200}):
        path.write_text(
            json.dumps(_report("learner", {w: True for w in WORLDS}, D13C, shield=shield))
        )
        with pytest.raises(ValueError, match="not depth on every flight"):
            run6.load_evaluation(path, "seed0/d13c", policy="learner", arm="d13c")
    unrecorded = _report("learner", {w: True for w in WORLDS}, D13C, shield={"depth": 199})
    unrecorded["arms"]["A1.surprise"]["real_time"]["shield"]["unrecorded"] = 1
    path.write_text(json.dumps(unrecorded))
    with pytest.raises(ValueError, match="1 unrecorded"):
        run6.load_evaluation(path, "seed0/d13c", policy="learner", arm="d13c")


def test_the_arms_are_read_from_what_an_evaluation_records(tmp_path: Path) -> None:
    """Since J42 an evaluation under the geometric gate flies D13 (c) unless told otherwise: its
    report is read as the D13 (c) arm's and refused as the control's, and one flown with run
    5's settings named (``scripts/run6_sitl.sh``'s control arm) the other way round."""

    def recorded(*argv: str) -> dict[str, Any]:
        args = run_eval._parser().parse_args(["--gate", "geometric", "--out", "x", *argv])
        cfg = run_eval.apply_shared_options(run_eval.load_eval_config(None), args)
        return dict(cfg.stack_overrides)

    flown = {
        "d13c": recorded(),
        "control": recorded("--progress", "latent", "--t-det-us", "60000000"),
    }
    assert flown["d13c"] == D13C and flown["control"] == {**CONTROL, "fast.progress": "latent"}
    for arm, other in (("d13c", "control"), ("control", "d13c")):
        path = tmp_path / f"{arm}.json"
        path.write_text(json.dumps(_report("learner", {w: True for w in WORLDS}, flown[arm])))
        assert len(run6.load_evaluation(path, arm, policy="learner", arm=arm).flights) == 200
        with pytest.raises(ValueError, match=f"not {other}'s"):
            run6.load_evaluation(path, other, policy="learner", arm=other)
