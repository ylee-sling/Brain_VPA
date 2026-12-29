# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 16, C0: D13 (c)'s would-stalls on recorded flights (``brain_vpa.eval.stall_audit``).

Deterministic synthetic recordings with controls: a steady approach that advances its milestone makes
no would-stall; a vehicle that stops 0.8 m short is caught 2 s after its last 5 cm gain, outside
the box, on a milestone it never reaches; a slow turn in place inside the box is a would-stall on
a milestone the flight then reached (a turn in place), and a fast one is not; stretches where
run 5's own ladder escalated or the runtime held are not audited, and the tracker starts again
after them; a plan that completes on its last milestone counts as reached; the 2 s boundary is
the ladder's; and the command line writes its summary."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from brain_vpa.eval import stall_audit as sa

DT_US = 20_000
WP1 = np.array([4.0, 0.0, 1.5, 0.0])
WP2 = np.array([4.0, 4.0, 1.5, math.pi / 2])


def _flight(
    x: np.ndarray,
    y: np.ndarray,
    yaw: np.ndarray,
    waypoints: np.ndarray,
    *,
    level: np.ndarray | None = None,
    hold: np.ndarray | None = None,
    u: np.ndarray | None = None,
) -> dict[str, Any]:
    t = x.shape[0]
    pose = np.column_stack([x, y, np.full(t, 1.5), yaw]).astype(np.float32)
    return {
        "pose": pose,
        "waypoint": np.asarray(waypoints, dtype=np.float32),
        "x_t_cap_us": np.arange(t, dtype=np.int64) * DT_US,
        "x_level": np.zeros(t, dtype=np.int64) if level is None else level,
        "x_hold": np.zeros(t, dtype=bool) if hold is None else hold,
        "u": np.ones(t, dtype=np.int64) if u is None else u,
    }


def test_a_steady_approach_that_advances_makes_no_would_stall() -> None:
    """1 cm per decision to the first waypoint's box, then on to the second: two segments, the
    first reached, no would-stall (control)."""
    first = np.linspace(0.0, 3.8, 191)
    second = np.linspace(0.0, 3.0, 151)
    x = np.concatenate([first, np.full(151, 4.0)])
    y = np.concatenate([np.zeros(191), second])
    yaw = np.concatenate([np.zeros(191), np.full(151, math.pi / 2)])
    waypoints = np.vstack([np.tile(WP1, (191, 1)), np.tile(WP2, (151, 1))])
    record = sa.audit_episode(_flight(x, y, yaw, waypoints))
    assert [s["reached"] for s in record["segments"]] == [True, False]
    assert record["would_stalls"] == []


def test_a_vehicle_stopped_short_is_caught_two_seconds_after_its_last_gain() -> None:
    """It closes at 1 cm per decision, then holds 0.8 m short for 3 s until the recording ends:
    one would-stall, 2 s after its last 5 cm gain, 0.8 m out, not on a reached milestone."""
    approach = np.linspace(0.0, 3.2, 161)  # 2 cm per decision
    x = np.concatenate([approach, np.full(150, 3.2)])
    t = x.shape[0]
    record = sa.audit_episode(_flight(x, np.zeros(t), np.zeros(t), np.tile(WP1, (t, 1))))
    (stall,) = record["would_stalls"]
    stopped_s = 160 * DT_US / 1e6
    assert stopped_s + 2.0 - 0.06 <= stall["t_s"] <= stopped_s + 2.0 + 1e-9
    assert stall["distance_m"] == pytest.approx(0.8, abs=1e-5)
    assert not stall["in_box"] and not stall["reached"] and not stall["turning"]
    assert stall["moved_m"] < 0.05 and stall["turned_deg"] == pytest.approx(0.0, abs=1e-6)


def _turn(rate_deg_s: float) -> dict[str, Any]:
    """Into the box 0.3 m short with the yaw 40 degrees off, then a turn in place at
    ``rate_deg_s``; once the yaw is within 10 degrees the gate fires (3 decisions) and the
    milestone advances."""
    approach = np.linspace(0.0, 3.7, 186)
    turn_steps = math.ceil((40.0 - 9.0) / (rate_deg_s * DT_US / 1e6)) + 3
    x = np.concatenate([approach, np.full(turn_steps, 3.7), np.full(40, 4.0)])
    off = math.radians(40.0)
    yaw = np.concatenate(
        [
            np.full(186, off),
            off - np.radians(rate_deg_s) * np.arange(1, turn_steps + 1) * DT_US / 1e6,
            np.full(40, math.pi / 2),
        ]
    )
    yaw = np.maximum(yaw, math.radians(9.0)) if rate_deg_s > 0 else yaw
    yaw[-40:] = math.pi / 2
    t = x.shape[0]
    y = np.concatenate([np.zeros(186 + turn_steps), np.linspace(0.0, 0.4, 40)])
    waypoints = np.vstack([np.tile(WP1, (186 + turn_steps, 1)), np.tile(WP2, (40, 1))])
    assert waypoints.shape[0] == t
    return _flight(x, y, yaw, waypoints)


def test_a_slow_turn_in_place_inside_the_box_is_a_would_stall_on_a_reached_milestone() -> None:
    """At 10 degrees/s the 40-degree error takes 3 s: D13 (c) declares a stall after 2 s inside
    the box with the yaw still off, on a milestone the flight then reached: a turn in place.
    Control: at 30 degrees/s the turn ends within 2 s and nothing is declared."""
    (stall,) = sa.audit_episode(_turn(10.0))["would_stalls"]
    assert stall["in_box"] and not stall["pose_ok"] and stall["reached"] and stall["turning"]
    assert stall["distance_m"] == pytest.approx(0.3, abs=1e-5)
    assert stall["yaw_error_deg"] == pytest.approx(20.0, abs=1.0)
    assert stall["turned_deg"] == pytest.approx(20.0, abs=1.0) and stall["moved_m"] < 0.05
    fast = sa.audit_episode(_turn(30.0))
    assert fast["would_stalls"] == [] and fast["segments"][0]["reached"]
    summary = sa.summarize(
        [
            {"episode": "slow", "outcome": "success", **sa.audit_episode(_turn(10.0))},
            {"episode": "fast", "outcome": "success", **fast},
        ]
    )
    assert summary["would_stalls"] == 1 and summary["on_reached_milestones"] == 1
    assert summary["turning_in_place"] == summary["turning_on_reached"] == 1
    assert summary["by_band"]["in the box, yaw off"] == 1
    assert summary["by_outcome"]["success"] == {"episodes": 2, "with_would_stall": 1}


def test_escalated_and_held_stretches_are_not_audited_and_the_tracker_starts_again() -> None:
    """Stopped 0.8 m short: 1 s at L0, then run 5's ladder at L1 for 1 s, then L0 again for 3 s.
    The first stretch is too short for a stall; the tracker and the ladder start again after
    the escalation, and the stall comes 2 s into the second stretch. Held decisions (the runtime
    holding) cut a segment the same way; a hold label the runtime held is no active milestone."""
    x = np.concatenate([np.linspace(0.0, 3.2, 100), np.full(250, 3.2)])
    t = x.shape[0]
    level = np.zeros(t, dtype=np.int64)
    level[150:200] = 1
    flight = _flight(x, np.zeros(t), np.zeros(t), np.tile(WP1, (t, 1)), level=level)
    record = sa.audit_episode(flight)
    assert [(s["decisions"], s["reached"]) for s in record["segments"]] == [
        (150, False),
        (150, False),
    ]
    (stall,) = record["would_stalls"]
    assert stall["t_s"] == pytest.approx(2.0)
    held = np.zeros(t, dtype=bool)
    held[150:200] = True
    record = sa.audit_episode(_flight(x, np.zeros(t), np.zeros(t), np.tile(WP1, (t, 1)), hold=held))
    assert [s["decisions"] for s in record["segments"]] == [150, 150]
    u = np.ones(t, dtype=np.int64)
    u[150:200] = 0  # the hold label where the runtime held: no active milestone
    derived = sa.audit_episode(
        _flight(x, np.zeros(t), np.zeros(t), np.tile(WP1, (t, 1)), hold=held, u=u)
    )
    assert derived["segments"] == record["segments"]


def test_a_plan_that_completes_on_its_last_milestone_counts_as_reached() -> None:
    """The last milestone's box, a 3 s wait for the yaw (a would-stall), then the plan completes:
    the next decision carries the hold label, held, with the same waypoint. Control: the same
    recording cut before completion is not reached."""
    x = np.concatenate([np.linspace(0.0, 3.7, 186), np.full(160, 3.7)])
    t = x.shape[0]
    yaw = np.concatenate([np.full(186, math.radians(40.0)), np.full(160, math.radians(40.0))])
    hold = np.zeros(t, dtype=bool)
    u = np.ones(t, dtype=np.int64)
    hold[-10:] = True
    u[-10:] = 0
    record = sa.audit_episode(_flight(x, np.zeros(t), yaw, np.tile(WP1, (t, 1)), hold=hold, u=u))
    (segment,) = record["segments"]
    assert segment["reached"] and segment["would_stall"]["reached"]
    cut = sa.audit_episode(_flight(x[:-10], np.zeros(t - 10), yaw[:-10], np.tile(WP1, (t - 10, 1))))
    assert not cut["segments"][0]["reached"]


def test_the_two_second_boundary_and_the_inputs() -> None:
    """No gain after the first sample: the stall is declared at exactly 2.0 s (the ladder's
    rule). Gains of 6 cm every 99 decisions keep it away (control). Times must increase."""
    t = 150
    still = sa.audit_episode(
        _flight(np.full(t, 3.0), np.zeros(t), np.zeros(t), np.tile(WP1, (t, 1)))
    )
    assert still["would_stalls"][0]["t_s"] == 2.0
    t = 250
    x = 2.0 + 0.06 * (np.arange(t) // 99)  # 6 cm at decisions 99 and 198
    gained = sa.audit_episode(_flight(x, np.zeros(t), np.zeros(t), np.tile(WP1, (t, 1))))
    assert gained["would_stalls"] == []
    bad = _flight(np.full(3, 3.0), np.zeros(3), np.zeros(3), np.tile(WP1, (3, 1)))
    bad["x_t_cap_us"] = np.array([0, 20_000, 20_000])
    with pytest.raises(ValueError, match="increase"):
        sa.audit_episode(bad)


def test_the_command_line_audits_sets_of_shards(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two sets of shards with sidecars: the summary per set and the JSON; a bad --set refused."""
    for name, flight, outcome in (
        ("dagger-cal-0", _turn(10.0), "success"),
        ("dagger-cal-1", _turn(30.0), "success"),
        (
            "dagger-it1-0",
            _flight(np.full(150, 3.2), np.zeros(150), np.zeros(150), np.tile(WP1, (150, 1))),
            "timeout",
        ),
    ):
        np.savez_compressed(tmp_path / f"{name}.npz", **flight)
        (tmp_path / f"{name}.json").write_text(json.dumps({"outcome": outcome}))
    out = tmp_path / "audit"
    code = sa.main(
        [
            "--set",
            f"held-out={tmp_path}/dagger-cal-*.npz",
            "--set",
            f"learner={tmp_path}/dagger-it1-*.npz",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    text = capsys.readouterr().out
    assert text.startswith("M16 C0: would-stalls under D13 (c)") and "held-out: 2 episodes" in text
    payload = json.loads((out / "stall_audit.json").read_text())
    assert payload["summaries"]["held-out"]["turning_on_reached"] == 1
    assert payload["summaries"]["learner"]["by_outcome"] == {
        "timeout": {"episodes": 1, "with_would_stall": 1}
    }
    for bad in (["--set", "x"], ["--set", f"a={tmp_path}/none-*.npz"]):
        with pytest.raises(SystemExit):
            sa.main(bad)
