# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 15, phase C: two flights of the same evaluation, paired (``brain_vpa.eval.repeat``).

Synthetic reports with a known number of worlds whose outcome differs: the counts, McNemar's
test and phase C's registered reading at its threshold; a pair that differs in a setting or in
what its shields read is refused (the controls); a flight's post-flight record becomes one line,
and a flight recorded before Milestone 15 is listed without one."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from brain_vpa.eval import repeat


def _flight(seed: int, success: bool, *, shield: str | None = None) -> dict[str, Any]:
    real_time: dict[str, Any] = {
        "timing": {
            "process": {
                "gc": "flight",
                "switch_interval_us": 5000,
                "affinity_reserve": 1,
                "shadow_every": 1,
                "torch_threads": 1,
                "inference": {"device": "cuda:0", "dtype": "float32"},
            }
        }
    }
    if shield is not None:
        real_time["shield"] = {"points": shield}
    return {
        "arm": "A1.surprise",
        "seed": seed,
        "success": success,
        "outcome": "success" if success else "timeout",
        "final_distance_m": 0.3 if success else 3.7,
        "duration_s": 9.0 if success else 20.0,
        "real_time": real_time,
    }


def _report(outcomes: list[bool], *, shield: str | None = None) -> dict[str, Any]:
    seeds = [1_000_000 + i for i in range(len(outcomes))]
    return {
        "policy": "learner",
        "seeds": seeds,
        "stack_overrides": {"fast.gate_threshold": 1e9, "ladder.t_det_us": 60_000_000},
        "runtime": {"preconditions": True, "goal": "projected"},
        "calibration": {
            "source": "/run5/runs/it1/calibration",
            "overrides": {"bus.kappa_stale": 0.77},
        },
        "execution": {"inference": {"cuda float32": 50}},
        "episodes": [_flight(s, ok, shield=shield) for s, ok in zip(seeds, outcomes, strict=True)],
    }


def test_two_flights_of_an_evaluation_are_paired_world_by_world() -> None:
    first = [True] * 44 + [False] * 6
    second = list(first)
    second[0] = second[1] = second[2] = False  # three worlds lost
    second[44] = True  # one world won
    result = repeat.compare(_report(first), _report(second))
    assert result["mismatches"] == [] and result["worlds"] == 50 and result["shield"] == "known"
    s = result["success"]
    assert (s["first"], s["second"], s["first_only"], s["second_only"]) == (44, 42, 3, 1)
    assert s["p_exact"] == pytest.approx(0.625)  # exact McNemar, 3 against 1
    assert result["discordant"] == 4
    assert [x["seed"] for x in result["outcomes_differ"]] == [
        1_000_000,
        1_000_001,
        1_000_002,
        1_000_044,
    ]
    text = repeat.render({"known": result}, reading_pair="known")
    assert "READING (phase C, registered): 4 worlds differ (>= 4)" in text


def test_phase_cs_reading_at_its_threshold() -> None:
    assert repeat.SAME_AS_AB == 4
    assert "needs no follow-up" in repeat.reading(4)
    assert "200-world evaluation" in repeat.reading(3)
    assert "200-world evaluation" in repeat.reading(0)


def test_a_pair_that_differs_in_a_setting_or_a_shield_is_refused() -> None:
    a = _report([True] * 10)
    b = copy.deepcopy(a)
    b["stack_overrides"]["ladder.t_det_us"] = 2_000_000  # control: another evaluation
    refused = repeat.compare(a, b)
    assert any(m.startswith("stack_overrides") for m in refused["mismatches"])
    assert "success" not in refused
    depth = _report([True] * 10, shield="depth")  # control: the other shield
    refused = repeat.compare(a, depth)
    assert any("shields read" in m for m in refused["mismatches"])
    same_depth = repeat.compare(_report([True] * 10, shield="depth"), depth)
    assert same_depth["mismatches"] == [] and same_depth["shield"] == "depth"
    c = copy.deepcopy(a)
    c["episodes"] = c["episodes"][:9]  # control: a world missing
    assert any("flights of" in m for m in repeat.compare(a, c)["mismatches"])


def test_what_held_a_flight_is_one_line_from_its_record() -> None:
    report = _report([True, False, False])
    report["episodes"][1]["diagnosis"] = {
        "window_s": 5.0,
        "end": {
            "level": 0,
            "milestone": 1,
            "waypoint": [1.5, 1.5, 1.5, 0.78],
            "waypoint_is_goal": False,
            "waypoint_distance_m": 1.85,
            "waypoint_yaw_error_deg": 3.0,
            "in_box": False,
            "stalled_s": 12.3,
        },
        "window": {
            "speed_p50_mps": 0.03,
            "displacement_m": 0.05,
            "candidate_p50_mps": 0.02,
            "held": 0.0,
            "primitives": {"hold": 240, "forward": 10},
            "shield": 0.0,
            "speed_cap_bound": 0.0,
            "free_range_to_waypoint_p50_m": 8.0,
            "below_min_free_range": 0.0,
        },
        "segments": [
            {
                "closest_m": 0.62,
                "closest_s": 7.3,
                "closest_yaw_error_deg": 25.0,
                "pose_test": 0,
                "pose_test_longest_run": 0,
                "n_dw": 3,
                "fired": False,
            }
        ],
        "plans": {
            "last": [{"t_s": 0.4, "verdict": "SHIELD_INFEASIBLE"}, {"t_s": 2.9, "verdict": "ack"}]
        },
    }
    lines = repeat.failure_lines(report, label="known")
    assert len(lines) == 2  # the two flights that did not succeed
    held, old = lines
    assert held.startswith("1000001 known: timeout") and "L0 at the end" in held
    assert "milestone 1 (not the goal) 1.85 m away" in held and "primitives hold 240" in held
    assert "longest run 0 of 3 needed" in held and "SHIELD_INFEASIBLE 0.4 s, ack 2.9 s" in held
    assert old.endswith("no post-flight record (flown before Milestone 15)")


def test_the_command_line_prints_pairs_and_failures_and_refuses_with_exit_2(tmp_path: Path) -> None:
    def write(name: str, report: dict[str, Any]) -> Path:
        target = tmp_path / name
        target.mkdir()
        (target / "report.json").write_text(json.dumps(report))
        return target

    a = write("a", _report([True, False]))
    b = write("b", _report([False, False]))
    out = tmp_path / "repeat.json"
    status = repeat.main(
        [
            "--pair",
            "known",
            str(a),
            str(b),
            "--reading",
            "known",
            "--failures",
            "b",
            str(b),
            "--json",
            str(out),
        ]
    )
    assert status == 0
    payload = json.loads(out.read_text())
    assert payload["pairs"]["known"]["discordant"] == 1 and len(payload["failures"]["b"]) == 2
    c = write("c", _report([True, False], shield="depth"))
    assert repeat.main(["--pair", "mixed", str(a), str(c)]) == 2  # control: refused
