# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 15: the post-flight record of what held a flight (``EpisodeMetrics.diagnosis``).

Synthetic decision and tick logs with a known history (a vehicle parked short of its waypoint, a
blocked sector toward it, a flight that ends without a milestone), each against a control that
differs in that one respect; the shield's sector layout; and one lockstep flight whose record is
strict JSON and agrees with the episode's own metrics."""

from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest

from brain_vpa.config import StackConfig
from brain_vpa.contracts.buses import FeedbackKind, GoalFeedback, NackReason
from brain_vpa.contracts.packets import ShieldConstraintSummary
from brain_vpa.eval.dagger import BOOTSTRAP_RUNTIME, BOOTSTRAP_STACK
from brain_vpa.eval.diagnosis import (
    IMPROVEMENT_M,
    flight_diagnosis,
    milestone_segments,
    sector_index,
)
from brain_vpa.eval.missions import MissionConfig
from brain_vpa.eval.recorder import DecisionLog, TickLog
from brain_vpa.eval.runner import EvalConfig, run_paired
from brain_vpa.eval.scenarios import ScenarioConfig
from brain_vpa.models import ModelConfig

N_SECTORS = 12
WAYPOINT = (4.0, 0.0, 1.5, 0.0)


def _logs(
    x: np.ndarray,
    *,
    y: np.ndarray | None = None,
    waypoint: tuple[float, float, float, float] | None = WAYPOINT,
    advanced_at: int | None = None,
    free: np.ndarray | None = None,
    hold_from: int | None = None,
) -> tuple[DecisionLog, TickLog]:
    """A flight along ``x`` (and ``y``) at 50 Hz with yaw 0, its ticks at 100 Hz."""
    n = x.shape[0]
    y = np.zeros(n) if y is None else y
    t_us = np.arange(n, dtype=np.int64) * 20_000
    pose = np.column_stack([x, y, np.full(n, 1.5), np.zeros(n)])
    velocity = np.gradient(x) / 0.02
    state = np.zeros((n, 17), dtype=np.float32)
    state[:, 0] = velocity
    state[:, 4] = 1.0
    wp = np.full((n, 4), np.nan)
    if waypoint is not None:
        wp[:] = waypoint
        state[:, 9] = waypoint[0] - x
        state[:, 10] = waypoint[1] - y
    advanced = np.zeros(n, dtype=np.bool_)
    complete = np.zeros(n, dtype=np.bool_)
    m = np.ones(n, dtype=np.int64)
    if advanced_at is not None:
        complete[advanced_at:] = True  # the last milestone fired: the plan is complete
        wp[advanced_at + 1 :] = np.nan
    hold = np.zeros(n, dtype=np.bool_)
    if hold_from is not None:
        hold[hold_from:] = True
    u = np.where(hold, 0, 1).astype(np.int64)
    cause: list[str | None] = [None] * n
    origin: list[str | None] = [None] * n
    cause[10], origin[10] = "BLOCKED", "refusal:SHIELD_INFEASIBLE"
    goal_distance = np.where(np.isfinite(wp).all(axis=1), 5.0, np.nan)
    decisions = DecisionLog(
        t_cap_us=t_us - 5_000,
        t_us=t_us,
        views=None,
        state=state,
        z=np.zeros((n, 8), dtype=np.float16),
        pose=pose,
        waypoint=wp,
        u=u,
        m=m,
        level=np.zeros(n, dtype=np.int64),
        hold=hold,
        complete=complete,
        terminal=np.zeros(n, dtype=np.bool_),
        advanced=advanced,
        installed=np.eye(1, n, 0, dtype=np.bool_).reshape(n),
        cause=tuple(cause),
        sigma_bar=np.zeros(n),
        ood=np.zeros(n),
        surprise=np.zeros(n),
        flags=np.zeros(n, dtype=np.int64),
        compute_ns=np.zeros(n, dtype=np.int64),
        trigger=tuple([None] * n),
        origin=tuple(origin),
        gate_price=np.zeros(n),
        gate_armed=np.zeros(n, dtype=np.bool_),
        settle_wait_us=np.full(n, -1, dtype=np.int64),
        settle_capped=np.zeros(n, dtype=np.bool_),
        goal_t_snap_us=np.zeros(n, dtype=np.int64),
        goal_distance=goal_distance,
    )
    k = 2 * n
    tick_t = np.arange(k, dtype=np.int64) * 10_000
    rows = np.clip(np.arange(k) // 2, 0, n - 1)
    command = np.zeros((k, 4))
    command[:, 0] = np.clip(velocity[rows], 0.0, None)
    geometry = np.zeros((k, 3 + N_SECTORS), dtype=np.float32)
    geometry[:, 0] = 3.0
    geometry[:, 1] = 1.0
    geometry[:, 3:] = 8.0 if free is None else free
    ticks = TickLog(
        t_us=tick_t,
        a_exe=command,
        candidate=command.copy(),
        hold=hold[rows].copy(),
        intervened=np.zeros(k, dtype=np.bool_),
        backoff=np.zeros(k, dtype=np.bool_),
        brake_hold=np.zeros(k, dtype=np.bool_),
        alpha=np.ones(k),
        alpha_allo=np.ones(k),
        expert=np.zeros(k, dtype=np.bool_),
        perturbed=np.zeros(k, dtype=np.bool_),
        omega=np.zeros((k, 4)),
        geometry=geometry,
    )
    return decisions, ticks


def _diagnose(decisions: DecisionLog, ticks: TickLog, **kwargs: object) -> dict[str, object]:
    feedback = [
        GoalFeedback(FeedbackKind.NACK, 1, 0, 0, 200_000, NackReason.SHIELD_INFEASIBLE),
        GoalFeedback(FeedbackKind.ACK, 2, 1, 1, 2_900_000, d_stale=0.31),
    ]
    record = flight_diagnosis(
        decisions,
        ticks,
        goal=np.asarray(WAYPOINT),
        feedback=feedback,
        yaw_rad=math.radians(10.0),
        n_dw=3,
        min_free_range_m=1.0,
        n_sectors=N_SECTORS,
        **kwargs,  # type: ignore[arg-type]
    )
    json.dumps(record, allow_nan=False)  # strict JSON: no NaN anywhere
    return record


def test_a_vehicle_parked_short_of_its_waypoint_is_recorded_as_parked() -> None:
    """Approach at 0.5 m/s, then parked 0.6 m short for 13 s: the record says where, how long
    and that the pose test never held. Control: the same approach continued to the waypoint,
    where the gate fires."""
    n = 1000
    x = np.minimum(np.arange(n) * 0.0094, 3.4)  # 0.47 m/s until 7.24 s, then parked at 3.4 m
    parked_at = int(np.flatnonzero(x >= 3.4)[0])
    parked = _diagnose(*_logs(x))
    end = parked["end"]
    assert end["waypoint_is_goal"] and end["waypoint_distance_m"] == pytest.approx(0.6)
    assert not end["in_box"] and not end["pose_test"]
    # The last 5 cm improvement came at most 6 samples (0.12 s) before the vehicle parked.
    assert (n - 1 - parked_at) * 0.02 <= end["stalled_s"] <= (n - 1 - parked_at + 6) * 0.02
    window = parked["window"]
    assert window["speed_p50_mps"] == pytest.approx(0.0, abs=1e-6)
    assert window["displacement_m"] == pytest.approx(0.0, abs=1e-6)
    assert window["executed_p50_mps"] == pytest.approx(0.0, abs=1e-6)
    (segment,) = parked["segments"]
    assert segment["closest_m"] == pytest.approx(0.6) and not segment["fired"]
    assert segment["pose_test"] == 0 and segment["pose_test_longest_run"] == 0
    assert segment["closest_s"] == pytest.approx(parked_at * 0.02, abs=1e-6)
    assert parked["plans"]["last"][0] == {
        "t_s": 0.2,
        "verdict": "SHIELD_INFEASIBLE",
        "d_stale": None,
    }
    assert parked["plans"]["last"][1]["verdict"] == "ack" and parked["plans"]["judged"] == 2
    assert parked["interrupts"] == [
        {"t_s": 0.2, "cause": "BLOCKED", "origin": "refusal:SHIELD_INFEASIBLE", "level": 0}
    ]
    # Control: the vehicle goes on to the waypoint, where the plan completes.
    x2 = np.minimum(np.arange(n) * 0.01, 4.0)
    arrive = int(np.flatnonzero(x2 >= 4.0)[0]) + 3
    flown = _diagnose(*_logs(x2, advanced_at=arrive))
    (segment2,) = flown["segments"]
    assert segment2["fired"] and segment2["closest_m"] == pytest.approx(0.0, abs=1e-9)
    assert segment2["pose_test"] > 0 and segment2["pose_test_longest_run"] >= 3
    assert flown["end"]["complete"] and flown["end"]["waypoint"] is None


def test_the_stall_clock_restarts_only_on_an_improvement_of_five_centimetres() -> None:
    """Creeping 4 cm after the last improvement keeps the stall clock running from it; 20 cm of
    creep (control) improves four more times and restarts the clock late in the flight."""
    approach = np.linspace(0.0, 3.0, 7)  # steps of 0.5 m: every sample improves
    x = np.concatenate([approach, 3.0 + np.linspace(0.0, 0.04, 300)])
    record = _diagnose(*_logs(x))
    assert record["end"]["stalled_s"] == pytest.approx((x.shape[0] - 1 - 6) * 0.02, abs=1e-6)
    x_more = np.concatenate([approach, 3.0 + np.linspace(0.0, 0.2, 300)])
    moved = _diagnose(*_logs(x_more))
    assert moved["end"]["stalled_s"] < 0.5 * record["end"]["stalled_s"]
    assert IMPROVEMENT_M == 0.05


def test_the_free_range_toward_the_waypoint_reads_its_sector_of_b_t() -> None:
    """A sector blocked at 0.4 m around bearing 0: the record reads it toward a waypoint ahead,
    and A3's minimum is breached. Control: a waypoint at +90 degrees reads its own, free sector."""
    n = 300
    x = np.linspace(0.0, 1.0, n)
    free = np.full(N_SECTORS, 8.0, dtype=np.float32)
    ahead = sector_index(0.0, N_SECTORS)
    assert ahead is not None
    free[ahead] = 0.4
    blocked = _diagnose(*_logs(x, free=free))
    assert blocked["window"]["free_range_to_waypoint_p50_m"] == pytest.approx(0.4)
    assert blocked["window"]["below_min_free_range"] == 1.0
    side = _diagnose(*_logs(x, waypoint=(0.5, 3.0, 1.5, math.pi / 2), free=free))
    assert side["window"]["free_range_to_waypoint_p50_m"] == pytest.approx(8.0)
    assert side["window"]["below_min_free_range"] == 0.0


def test_sector_index_follows_the_shields_layout_and_the_d_bus_lookup() -> None:
    """Every sector's centre maps to that sector, as ``ShieldConstraintSummary.sector_of``
    (the D-bus's A3 lookup) maps it; a bearing just past an edge falls in the next sector."""
    summary = ShieldConstraintSummary(
        barrier_points_body_m=np.zeros((0, 3), dtype=np.float32),
        free_range_m=np.zeros(N_SECTORS, dtype=np.float32),
        azimuth_min_rad=-math.pi,
        azimuth_max_rad=math.pi,
        retrace_available=False,
    )
    width = 2.0 * math.pi / N_SECTORS
    for i in range(N_SECTORS):
        centre = -math.pi + (i + 0.5) * width
        assert sector_index(centre, N_SECTORS) == summary.sector_of(centre) == i
        assert sector_index(centre + 2.0 * math.pi, N_SECTORS) == i  # wrapped
    edge = -math.pi + 3 * width
    assert sector_index(edge + 1e-9, N_SECTORS) == 3 and sector_index(edge - 1e-9, N_SECTORS) == 2
    assert sector_index(math.nan, N_SECTORS) is None and sector_index(0.0, 0) is None


def test_a_flight_without_a_milestone_at_the_end_has_no_waypoint_fields_and_no_nan() -> None:
    """Held from 2 s on with the plan's waypoint gone: ``end`` has no waypoint, the window
    counts the held decisions, and nothing is NaN (strict JSON is checked by the helper)."""
    n = 400
    x = np.minimum(np.arange(n) * 0.01, 1.0)
    decisions, ticks = _logs(x, waypoint=None, hold_from=100)
    record = _diagnose(decisions, ticks)
    assert record["end"]["waypoint"] is None and "waypoint_distance_m" not in record["end"]
    assert record["window"]["held"] == 1.0 and record["window"]["primitives"] == {}
    assert record["segments"] == [] and record["segments_total"] == 0
    assert "free_range_to_waypoint_p50_m" not in record["window"]
    empty = flight_diagnosis(  # control: an empty log gives the header only
        dataclasses.replace(decisions, t_us=decisions.t_us[:0], t_cap_us=decisions.t_cap_us[:0]),
        ticks,
        goal=np.asarray(WAYPOINT),
        yaw_rad=None,
        n_dw=3,
        min_free_range_m=1.0,
        n_sectors=N_SECTORS,
    )
    assert empty == {"window_s": 5.0, "decisions": 0, "ticks": ticks.t_us.shape[0]}


def test_milestone_segments_split_at_a_new_packet_and_at_an_advance() -> None:
    """A new snapshot time and an advance each open a segment; the firing decision stays in the
    segment of the milestone that fired."""
    n = 30
    decisions, _ = _logs(np.linspace(0.0, 1.0, n))
    snap = np.zeros(n, dtype=np.int64)
    snap[10:] = 1  # a new packet at decision 10
    m = np.ones(n, dtype=np.int64)
    m[20:] = 2
    advanced = np.zeros(n, dtype=np.bool_)
    advanced[20] = True  # milestone 1 fires at decision 20 (the pointer already reads 2)
    d = dataclasses.replace(decisions, goal_t_snap_us=snap, m=m, advanced=advanced)
    rows, segments = milestone_segments(d)
    assert rows.tolist() == list(range(n))
    assert segments[:10].tolist() == [0] * 10 and segments[10:21].tolist() == [1] * 11
    assert segments[21:].tolist() == [2] * 9


def test_a_lockstep_flight_carries_its_record_in_the_export(tiny_cfg: ModelConfig) -> None:
    """The expert on two mock worlds: each episode exports a diagnosis that is strict JSON, and
    it agrees with the episode's own metrics (firings, the distance to the goal)."""
    cfg = EvalConfig(
        arms=("A1.surprise",),
        episodes=2,
        policy="expert",
        mission=MissionConfig(duration_s=12.0),
        stack_overrides=dict(BOOTSTRAP_STACK),
        runtime=dict(BOOTSTRAP_RUNTIME),
        scenario=ScenarioConfig(p_blocker=0.0),
    )
    result = run_paired(cfg, StackConfig(model=tiny_cfg))
    for episode in result.episodes["A1.surprise"]:
        exported = episode.export()
        record = exported["diagnosis"]
        json.dumps(record, allow_nan=False)
        assert record["decisions"] > 0 and record["ticks"] > 0
        fired = sum(s["fired"] for s in record["segments"])
        assert (fired > 0) == (episode.gate_firings > 0)
        if episode.success:
            assert record["end"]["goal_distance_m"] < cfg.mission.goal_tolerance_m + 0.2
        assert record["segments_total"] >= len(record["segments"]) >= 1
