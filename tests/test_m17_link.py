# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 17, phase C: the cortical link under latency and faults.

The worker keeps the newest request and cancels a superseded call. Every request has a deadline
(``T_C^max``): a failed plan is tried again within it, and at its end the epoch is handed off to
the terminal safe behavior (Table 4), which the fast loop takes at its next decision, before a
first plan too. A lost link before a first plan is terminal (G4). The next request carries the
D-bus's verdicts; a plan's TTL covers its reply time; the governor's pass budget reaches the
worker; every request is recorded; a tape replays a live exchange. Each test has its control.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import multiprocessing
import time
from collections.abc import Callable
from multiprocessing.connection import Connection
from typing import Any

import numpy as np
import pytest
from test_m17_vlm_planner import (
    DEFAULTS,
    INSTRUCTION,
    _reply,
    _request,
    _scripted_stack,
    _subgoal,
)

from brain_vpa.app.assembly import Stack, attach_cortex, build_stack, cortex_service
from brain_vpa.basal_ganglia.escalation import LadderConfig, Level
from brain_vpa.config import BusConfig, ChunkConfig, FastLoopConfig, StackConfig
from brain_vpa.contracts import PlanVerdict
from brain_vpa.contracts.buses import FeedbackKind, GoalFeedback, NackReason, SwapOutcome
from brain_vpa.contracts.packets import PacketValidationError, quadrotor_px4_sitl_spec
from brain_vpa.contracts.rules import PlanRequest
from brain_vpa.contracts.world import Pose
from brain_vpa.cortex.admission import AdmissionBounds
from brain_vpa.cortex.chat import CallControl, ScriptedChatBackend, ScriptedTurn, VirtualClock
from brain_vpa.cortex.doubles import failing_planner
from brain_vpa.cortex.planner import (
    MockCortex,
    PlanCancelled,
    PlanTimeout,
    PreconditionPlanner,
    bound_call,
)
from brain_vpa.cortex.tape import RecordingChatBackend, load_tape, replay_turns
from brain_vpa.cortex.text import HashTextEncoder
from brain_vpa.cortex.vlm import VlmPlanner, render_vlm_request
from brain_vpa.cortex.worker import plan_and_encode, serve
from brain_vpa.embodiments.quadrotor import MockQuadrotor
from brain_vpa.eval.missions import goal_precondition, seeded_models
from brain_vpa.eval.registry import ARRIVAL_M
from brain_vpa.models import ModelConfig
from brain_vpa.runtime.cortex_link import CortexService, ProcessCortexLink

SITL = quadrotor_px4_sitl_spec()
WAYPOINTS = [[2.0, 0.0, 1.5, 0.0]]


def _wall_us() -> int:
    return time.monotonic_ns() // 1_000


def _decisions(stack: Stack, seconds: float) -> list[Any]:
    n = round(seconds * 1e6 / stack.schedule.delta_b_us)
    return list(stack.lockstep().run(n, keep_reports=True).reports)


def _t_s(stack: Stack, report: Any) -> float:
    return float(report.tick * stack.schedule.delta_b_us) / 1e6


def _linked_stack(tiny_cfg: ModelConfig, timeout_us: int) -> Stack:
    """The scripted stack with the cortical link required and a short ``T_C^max``."""
    cfg = StackConfig(
        model=tiny_cfg,
        ladder=LadderConfig(t_det_us=60_000_000),
        fast=FastLoopConfig(cortex_link_required=True, gate_threshold=1.0e9),
        bus=BusConfig(refractory_us=100_000, cortex_timeout_us=timeout_us),
        chunk=ChunkConfig(latency_ticks=2),
    )
    plant = MockQuadrotor(cfg.spec(), np.zeros((0, 2)))
    return build_stack(cfg, plant, models=seeded_models(cfg.spec(), cfg))


# ---------------------------------------------------------------------------
# The contract and the D-bus
# ---------------------------------------------------------------------------
def test_a_verdict_and_a_reply_budget_travel_in_a_request(spec: Any) -> None:
    verdict = PlanVerdict(
        k=3, ack=2, t_us=5_000_000, verdict="latent_stale", d_stale=0.62, retrieved=(1,)
    )
    request = dataclasses.replace(_request(spec), feedback=[verdict], reply_budget_us=15_000_000)
    assert request.feedback == (verdict,) and request.reply_budget_us == 15_000_000
    assert not verdict.accepted and PlanVerdict(k=1, ack=0, t_us=1, verdict="ack").accepted
    base: dict[str, Any] = {"k": 1, "ack": 0, "t_us": 1, "verdict": "ack"}
    for bad in (
        {"k": -1},
        {"verdict": ""},
        {"d_stale": float("nan")},
        {"d_stale": -0.1},
        {"retrieved": [1]},
    ):
        with pytest.raises(PacketValidationError):
            PlanVerdict(**{**base, **bad})
    with pytest.raises(PacketValidationError):
        dataclasses.replace(_request(spec), feedback=("ack",))
    for budget in (0, -5, True, 1.5):
        with pytest.raises(PacketValidationError):
            dataclasses.replace(_request(spec), reply_budget_us=budget)


def test_a_hand_off_counts_once_and_only_for_the_current_epoch(tiny_cfg: ModelConfig) -> None:
    dbus = _scripted_stack(tiny_cfg).buses.d
    assert dbus.take_hand_off(0) is None
    record = dbus.hand_off(2, 3_000_000, "no plan")
    assert dbus.link_age_us(3_000_000) == 0  # a hand-off is a reply: it counts as contact
    assert dbus.take_hand_off(2) == record and dbus.take_hand_off(2) is None  # once
    dbus.hand_off(1, 3_100_000, "late")  # the control: an epoch a newer interrupt superseded
    assert dbus.take_hand_off(2) is None
    stats = dbus.stats()
    assert (stats.hand_offs, stats.stale_hand_offs) == (1, 1)
    with pytest.raises(ValueError):
        dbus.hand_off(-1, 3_200_000)


# ---------------------------------------------------------------------------
# The failure reply (decision 6)
# ---------------------------------------------------------------------------
def test_a_hand_off_takes_the_fast_loop_to_l4_within_one_decision_before_a_first_plan(
    tiny_cfg: ModelConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A planner that always fails: three tries 0.3 s apart within the 1 s deadline, then the
    hand-off of epoch 0, and the fast loop is terminal at L4 at its next decision, without
    ever having had a plan. L4 is never left. Control: without the hand-off (Milestone 16) the
    vehicle hovers with a live link and no plan, at L0, for good."""
    stack = _scripted_stack(tiny_cfg)
    link = attach_cortex(
        stack,
        failing_planner(WAYPOINTS),
        instruction=INSTRUCTION,
        reply_budget_us=1_000_000,
        retry_interval_us=300_000,
    )
    reports = _decisions(stack, 2.0)
    stats = link.service.stats
    assert (stats.plan_errors, stats.retries, stats.hand_offs) == (4, 3, 1)
    assert stack.buses.d.stats().installed == 0 and stack.buses.d.stats().hand_offs == 1
    records = link.ledger.records()
    assert [r["outcome"] for r in records] == ["failed", "failed", "failed", "handed_off"]
    assert [r["attempt"] for r in records] == [1, 2, 3, 4] and records[0]["answers"] == "first plan"
    handed_us = records[-1]["replied_us"]
    first = next(i for i, r in enumerate(reports) if r.terminal)
    assert reports[first].level is Level.L4
    t_terminal_us = reports[first].tick * stack.schedule.delta_b_us
    assert 0 <= t_terminal_us - handed_us <= stack.schedule.t_d_us  # within one decision
    assert all(r.level is Level.L4 and r.terminal for r in reports[first:])  # never lowered
    assert all(r.level is Level.L0 and not r.terminal for r in reports[:first])

    monkeypatch.setattr(CortexService, "hand_off", lambda self, epoch, now_us, reason: None)
    stack = _scripted_stack(tiny_cfg)
    attach_cortex(
        stack,
        failing_planner(WAYPOINTS),
        instruction=INSTRUCTION,
        reply_budget_us=1_000_000,
        retry_interval_us=300_000,
    )
    reports = _decisions(stack, 2.0)
    assert not any(r.terminal for r in reports) and all(r.level is Level.L0 for r in reports)


def test_a_failed_first_plan_is_tried_again_within_its_deadline(tiny_cfg: ModelConfig) -> None:
    """Two failures, then a plan: installed after two retries, no hand-off. Control: with no
    time for a second try the first failure hands the epoch off."""
    stack = _scripted_stack(tiny_cfg)
    link = attach_cortex(
        stack,
        failing_planner(WAYPOINTS, fail_times=2),
        instruction=INSTRUCTION,
        reply_budget_us=2_000_000,
        retry_interval_us=300_000,
    )
    reports = _decisions(stack, 4.0)
    assert stack.buses.d.stats().installed == 1
    assert (link.service.stats.retries, link.service.stats.hand_offs) == (2, 0)
    records = link.ledger.records()
    assert [r["outcome"] for r in records] == ["failed", "failed", "installed"]
    assert records[-1]["verdict"] == "ack" and records[-1]["k"] == 1
    assert not any(r.terminal for r in reports)

    stack = _scripted_stack(tiny_cfg)
    link = attach_cortex(
        stack,
        failing_planner(WAYPOINTS, fail_times=2),
        instruction=INSTRUCTION,
        reply_budget_us=200_000,
        retry_interval_us=300_000,
    )
    reports = _decisions(stack, 1.0)
    assert stack.buses.d.stats().installed == 0 and link.service.stats.hand_offs == 1
    assert [r["outcome"] for r in link.ledger.records()] == ["handed_off"]
    assert reports[-1].terminal and reports[-1].level is Level.L4


def test_a_lost_link_before_a_first_plan_is_terminal(tiny_cfg: ModelConfig) -> None:
    """G4: with nothing held, a silent link ends the mission when it expires. Control: with a
    plan being flown (its milestone 30 m out behind the pose test, so it is never passed) and
    no wait at L3, the expiry raises LINK and the vehicle goes on with what it holds (the rule
    before Milestone 17, which still holds after a first plan)."""
    stack = _linked_stack(tiny_cfg, 500_000)  # no cortex at all
    reports = _decisions(stack, 1.0)
    first = next(i for i, r in enumerate(reports) if r.terminal)
    # the first decision whose own time is past the 0.5 s of silence (its tick's time is 0.5 s)
    assert 0.5 <= _t_s(stack, reports[first]) <= 0.5 + 2 * stack.schedule.t_d_us / 1e6
    assert all(not r.terminal for r in reports[:first])
    assert all(r.terminal for r in reports[first:])

    stack = _linked_stack(tiny_cfg, 500_000)
    far = PreconditionPlanner(
        MockCortex([(30.0, 0.0, 1.5, 0.0)]), goal_precondition(stack.spec.d_state, ARRIVAL_M)
    )
    link = attach_cortex(stack, far, instruction=INSTRUCTION)
    _decisions(stack, 2.6)  # the mock's modelled reply: 0.1 s and 40 tokens at 20 per second
    assert stack.buses.d.stats().installed == 1
    stack.background.remove(link)  # the cortex falls silent
    reports = _decisions(stack, 1.0)
    assert any(r.raised is not None and r.raised.name == "LINK" for r in reports)
    assert not any(r.terminal or r.complete for r in reports)


# ---------------------------------------------------------------------------
# Feedback and the TTL
# ---------------------------------------------------------------------------
def test_the_next_request_carries_the_last_verdicts_and_the_model_reads_them(
    spec: Any, tiny_cfg: ModelConfig
) -> None:
    stack = _scripted_stack(tiny_cfg)
    service = cortex_service(stack, instruction=INSTRUCTION)
    z = np.zeros(stack.spec.d_latent, dtype=stack.spec.latent_dtype)
    stack.ports.latent.publish((900_000, z))
    plain = service.snapshot_request()
    assert plain is not None and plain.feedback == ()  # the control: no verdict yet
    assert plain.reply_budget_us == BusConfig().cortex_timeout_us  # T_C^max
    service.feedback.extend(
        [
            GoalFeedback(FeedbackKind.ACK, k=1, ack=0, epoch=0, t_us=1_000_000, d_stale=0.21),
            GoalFeedback(
                FeedbackKind.NACK,
                k=2,
                ack=1,
                epoch=1,
                t_us=2_000_000,
                reason=NackReason.LATENT_STALE,
                detail="D_stale 0.93 > 0.86",
                d_stale=0.93,
            ),
        ]
    )
    request = service.snapshot_request()
    assert request is not None
    assert [(v.k, v.verdict) for v in request.feedback] == [(1, "ack"), (2, "latent_stale")]
    assert request.feedback[1].d_stale == pytest.approx(0.93)
    assert request.feedback[1].detail == "D_stale 0.93 > 0.86"
    service.feedback.extend(
        GoalFeedback(FeedbackKind.ACK, k=k, ack=1, epoch=1, t_us=3_000_000 + k) for k in (3, 4, 5)
    )
    later = service.snapshot_request()
    assert later is not None and [v.k for v in later.feedback] == [2, 3, 4, 5]  # the last four
    shown = dataclasses.replace(_request(spec), feedback=request.feedback)
    text = render_vlm_request(shown, spec, AdmissionBounds()).user.text
    assert (
        "Your last plans, oldest first: plan 1 (epoch 0) was installed, scene change 0.21; plan 2 "
        "(epoch 1) was refused: latent stale, scene change 0.93." in text
    )
    assert (
        "Your last plans"
        not in render_vlm_request(_request(spec), spec, AdmissionBounds()).user.text
    )


def test_a_plans_ttl_covers_its_reply_time(tiny_cfg: ModelConfig) -> None:
    """A plan back 8 s after its snapshot with a TTL of 5 s: the cortex lengthens its TTL to
    the reply time and the margin, and the D-bus installs it. Control: with the stated TTL it
    arrives expired."""
    outcomes = {}
    for cover in (True, False):
        stack = _scripted_stack(tiny_cfg)
        service = cortex_service(stack, instruction=INSTRUCTION, ttl_cover=cover)
        z = np.zeros(stack.spec.d_latent, dtype=stack.spec.latent_dtype)
        request = PlanRequest(
            instruction=INSTRUCTION, epoch=0, t_us=1_000_000, z_snap=z, pose=Pose(np.zeros(3), 0.0)
        )
        plan = plan_and_encode(MockCortex(WAYPOINTS), HashTextEncoder(stack.spec.d_text), request)
        assert plan.response.ttl_us == 5_000_000
        composed = service.submit(plan, request, 9_000_000)
        expected_ttl = 8_000_000 + service.ttl_margin_us if cover else 5_000_000
        assert composed.packet.ttl_us == expected_ttl
        assert service.stats.ttl_clamped == int(cover)
        swap = stack.buses.try_swap(tick=0, now_us=9_020_000, z_now=z, latent_scale=1.0)
        outcomes[cover] = swap
    assert outcomes[True].outcome is SwapOutcome.INSTALLED
    assert outcomes[False].outcome is SwapOutcome.REJECTED
    assert outcomes[False].feedback[0].reason is NackReason.TTL_EXPIRED


# ---------------------------------------------------------------------------
# A bound scope and the tape
# ---------------------------------------------------------------------------
def test_a_bound_scope_cancels_its_own_plan_and_never_the_next(spec: Any) -> None:
    clock = VirtualClock()
    turns = [ScriptedTurn(reply=_reply(_subgoal(2.0)), latency_us=500_000)] * 2
    planner = VlmPlanner(ScriptedChatBackend(turns), spec, DEFAULTS, clock=clock)
    cancelled = CallControl(None, clock=clock)
    cancelled.cancel()  # before the plan starts: a scope exists before its call does
    with bound_call(planner, cancelled), pytest.raises(PlanCancelled):
        planner.plan(_request(spec))
    with bound_call(planner, CallControl(None, clock=clock)):
        response = planner.plan(_request(spec))  # the control: the next scope is untouched
    assert response.milestones and planner.last_call()["outcome"] == "admitted"
    short = CallControl(clock.now_us() + 100_000, clock=clock)  # the scope's deadline binds
    with bound_call(planner, short), pytest.raises(PlanTimeout):
        planner.plan(_request(spec))


def test_a_taped_exchange_replays_to_the_same_plan(spec: Any, tmp_path: Any) -> None:
    path = tmp_path / "tape.jsonl"
    live = ScriptedChatBackend(
        [
            ScriptedTurn(reply=_reply(_subgoal(30.0)), latency_us=1_200_000),  # refused
            ScriptedTurn(
                reply=_reply(_subgoal(3.0, 0.5)), latency_us=900_000, completion_tokens=40
            ),
        ]
    )
    taped = VlmPlanner(RecordingChatBackend(live, path), spec, DEFAULTS, clock=VirtualClock())
    first = taped.plan(_request(spec))
    entries = load_tape(path)
    assert [e.call for e in entries] == [0, 1] and entries[1].completion_tokens == 40
    images = entries[0].messages[1]["images"]
    assert images and all(len(i["sha256"]) == 64 and i["bytes"] > 0 for i in images)
    assert "base64" not in path.read_text()  # images by their hash, never their bytes
    replay = VlmPlanner(
        ScriptedChatBackend(replay_turns(entries)), spec, DEFAULTS, clock=VirtualClock()
    )
    second = replay.plan(_request(spec))
    assert second.milestones[0].waypoint == pytest.approx(first.milestones[0].waypoint, abs=1e-12)
    assert replay.last_trace is not None and taped.last_trace is not None
    assert replay.last_trace.elapsed_us == taped.last_trace.elapsed_us == 2_100_000
    assert replay.last_trace.outcome == taped.last_trace.outcome == "admitted"
    altered = [entries[0], dataclasses.replace(entries[1], reply=_reply(_subgoal(2.0, -0.5)))]
    other = VlmPlanner(
        ScriptedChatBackend(replay_turns(altered)), spec, DEFAULTS, clock=VirtualClock()
    ).plan(_request(spec))
    assert other.milestones[0].waypoint != pytest.approx(first.milestones[0].waypoint, abs=1e-3)
    record = json.loads(path.read_text().splitlines()[0])
    record["version"] = 99
    (tmp_path / "old.jsonl").write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="contract version 99"):
        load_tape(tmp_path / "old.jsonl")


# ---------------------------------------------------------------------------
# The worker process
# ---------------------------------------------------------------------------
def _worker(drain: bool, latency_us: int) -> tuple[Any, Connection]:
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe(duplex=True)
    process = context.Process(
        target=serve,
        args=(
            child,
            "brain_vpa.cortex.doubles:scripted_vlm_planner",
            {"waypoints": WAYPOINTS, "replies": [_reply(_subgoal(2.0))], "latency_us": latency_us},
            "brain_vpa.cortex.text:HashTextEncoder",
            {"dim": SITL.d_text},
        ),
        kwargs={"drain": drain},
        daemon=True,
    )
    process.start()
    child.close()
    return process, parent


def _events(
    conn: Connection, seconds: float, done: Callable[[list[tuple[float, Any]]], bool]
) -> list[tuple[float, Any]]:
    events: list[tuple[float, Any]] = []
    end = time.monotonic() + seconds
    while time.monotonic() < end and not done(events):
        if conn.poll(0.01):
            message = conn.recv()
            if message[0] != "alive":
                events.append((time.monotonic(), message))
    return events


def _stop(process: Any, conn: Connection) -> None:
    with contextlib.suppress(OSError, ValueError):
        conn.send(("stop",))
    process.join(timeout=5.0)
    if process.is_alive():
        process.kill()
        process.join(timeout=5.0)


def _answered(request_id: int) -> Callable[[list[tuple[float, Any]]], bool]:
    return lambda events: any(m[0] == "plan" and m[1] == request_id for _, m in events)


def test_a_superseded_call_is_cancelled_and_the_newest_request_answered() -> None:
    """A newer request arrives 0.5 s into a 2 s call: the call is cancelled at once and the
    newer one is answered one reply time after it arrived; the stale plan never comes back.
    Control: the worker in order (Milestone 16) answers the newer request one reply time
    later, behind the stale plan."""
    a = _request(SITL)
    b = dataclasses.replace(a, epoch=4)
    timings = {}
    for drain in (True, False):
        process, conn = _worker(drain, 2_000_000)
        try:
            assert conn.poll(60.0) and conn.recv() == ("alive",)  # imported and serving
            conn.send(("plan", 1, a))
            time.sleep(0.5)
            t_b = time.monotonic()
            conn.send(("plan", 2, b))
            events = _events(conn, 12.0, _answered(2))
        finally:
            _stop(process, conn)
        kinds = {(m[0], m[1]): t - t_b for t, m in events}
        timings[drain] = kinds
        assert ("plan", 2) in kinds
    cancelled, answered = timings[True].get(("cancelled", 1)), timings[True][("plan", 2)]
    assert cancelled is not None and cancelled < 0.5
    assert ("plan", 1) not in timings[True]
    assert 1.8 < answered < 3.0
    assert ("plan", 1) in timings[False] and timings[False][("plan", 2)] > answered + 1.0


def test_a_hung_call_ends_at_its_deadline_with_a_hand_off(tiny_cfg: ModelConfig) -> None:
    """A planner stuck in a call it cannot leave: its heartbeat keeps the link alive, and the
    request's deadline (1.5 s) hands the epoch off. Control: with a deadline past the window,
    the heartbeat alone keeps the link alive and nothing ends the wait."""
    for budget_us, handed in ((1_500_000, True), (30_000_000, False)):
        stack = _scripted_stack(tiny_cfg)
        service = cortex_service(stack, instruction=INSTRUCTION, reply_budget_us=budget_us)
        z = np.zeros(stack.spec.d_latent, dtype=stack.spec.latent_dtype)
        stack.ports.latent.publish((_wall_us(), z))
        link = ProcessCortexLink(
            service,
            _wall_us,
            planner_path="brain_vpa.cortex.doubles:hung_planner",
            planner_kwargs={"hang_s": 60.0},
            encoder_kwargs={"dim": stack.spec.d_text},
        )
        try:
            link.start()
            assert link.wait_heard(60.0)
            while not link.ledger.records():
                time.sleep(0.01)
            sent_us = link.ledger.records()[0]["sent_us"]
            ages, hand_us = [], None
            while _wall_us() - sent_us < 3_000_000:
                ages.append(stack.buses.d.link_age_us(_wall_us()))
                if hand_us is None and stack.buses.d.take_hand_off(0) is not None:
                    hand_us = _wall_us()
                time.sleep(0.05)
        finally:
            link.stop()
        assert max(ages) < 600_000  # the worker's heartbeat keeps the link alive throughout
        if handed:
            assert hand_us is not None and 1.5 <= (hand_us - sent_us) / 1e6 < 2.0
            assert service.stats.deadline_misses == 1
            assert link.ledger.records()[0]["outcome"] == "deadline"
        else:
            assert hand_us is None and service.stats.deadline_misses == 0


def test_the_governors_pass_budget_reaches_the_worker_and_each_request_is_recorded(
    tiny_cfg: ModelConfig,
) -> None:
    """The bridge sends the governor's budget (7.5 passes per second) before the first request;
    the worker's planner reads it. The request's record runs from its sending to its verdict.
    Control: without the governor's mailbox the planner reads the worker's default (20)."""
    for settings, expected in ((True, "budget 7.500"), (False, "budget 20.000")):
        stack = _scripted_stack(tiny_cfg)
        mailbox = stack.ports.settings
        mailbox.publish(dataclasses.replace(mailbox.read(), cortical_passes_per_s=7.5))
        service = cortex_service(stack, instruction=INSTRUCTION)
        z = np.zeros(stack.spec.d_latent, dtype=stack.spec.latent_dtype)
        stack.ports.pose.publish(Pose(np.array([0.0, 0.0, 1.5]), 0.0))
        stack.ports.latent.publish((_wall_us(), z))
        submitted: list[Any] = []
        original = service.submit

        def capture(
            plan: Any, request: Any, now_us: int, original: Any = original, seen: Any = submitted
        ) -> Any:
            composed = original(plan, request, now_us)  # on the D-bus before it is seen
            seen.append(plan.response)
            return composed

        service.submit = capture  # type: ignore[method-assign]
        link = ProcessCortexLink(
            service,
            _wall_us,
            planner_path="brain_vpa.cortex.doubles:budget_echo_planner",
            planner_kwargs={"waypoints": WAYPOINTS},
            encoder_kwargs={"dim": stack.spec.d_text},
            settings=mailbox if settings else None,
        )
        try:
            link.start()
            assert link.wait_heard(60.0)
            end = time.monotonic() + 20.0
            while not submitted and time.monotonic() < end:
                time.sleep(0.02)
            assert submitted, "no plan came back"
            swap = stack.buses.try_swap(tick=0, now_us=_wall_us(), z_now=z, latent_scale=1.0)
            assert swap.outcome is SwapOutcome.INSTALLED
            end = time.monotonic() + 5.0
            while link.ledger.records()[-1]["verdict"] is None and time.monotonic() < end:
                time.sleep(0.02)
        finally:
            link.stop()
        assert submitted[0].milestones[0].description == expected
        assert (link.budget_messages >= 1) == settings
        (record,) = link.ledger.records()
        assert record["outcome"] == "installed" and record["verdict"] == "ack" and record["k"] == 1
        assert record["sent_us"] <= record["replied_us"] <= record["submitted_us"]
        assert record["submitted_us"] <= record["verdict_us"]
        assert record["queued_us"] >= 0 and record["planning_us"] >= 0 and record["tokens"] > 0
        assert record["displacement_m"] == pytest.approx(0.0)
        assert record["d_stale"] is None or record["d_stale"] == pytest.approx(0.0)
        report = link.report()
        assert report["plans"] == link.ledger.records() and report["stats"]["submitted"] == 1
