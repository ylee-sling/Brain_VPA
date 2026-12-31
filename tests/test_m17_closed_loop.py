# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 17, phase D: the cortical link in closed loop.

Lockstep missions on the mock plant, with the privileged expert flying whatever milestone is
active and a scripted VLM answering on its own virtual clock (``InlineCortexLink``'s
``planner_clock``): its latency is the time a call takes on that clock, 0.2-20 s.

Each flight's first plan turns the vehicle around on the spot with a dwell timeout of 1.5 s, so
that one DWELL interrupt is raised while the vehicle is at its start position (no progress
event can intervene). The reply to that interrupt carries the fault under test. A flight whose
cortex answers only the first plan (``"fixed"``) is the flight without cortical traffic.

* The matrix: every proposal ends in a named outcome; the fast loop's chunks and the brainstem's
  commands equal those of the flight without cortical traffic until the D-bus's first
  judgement of a reply; the expected verdict comes at the expected time; the shield is never
  passed (Proposition 9).
* Propositions 9 and 10 against a cortex that never answers, lies, sends waypoints out of range
  or floods the D-bus, on a vehicle pinned at a blocker.
* The real-time path on the fake simulator, with the process link.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pytest
import torch
from test_m1_contracts import CONFIG, SPEC, make_dbus, make_goal, only_feedback, swap_ctx

from brain_vpa.app.run_eval import GEOMETRIC_EVAL_STACK
from brain_vpa.config import StackConfig
from brain_vpa.contracts.buses import NackReason
from brain_vpa.cortex.admission import AdmissionBounds
from brain_vpa.cortex.chat import ChatMessage, ScriptedChatBackend, ScriptedTurn, VirtualClock
from brain_vpa.cortex.planner import (
    MockCortex,
    PlanError,
    Planner,
    requires_frames,
    requires_snapshot,
)
from brain_vpa.cortex.prompt import PlanDefaults
from brain_vpa.cortex.text import HashTextEncoder
from brain_vpa.cortex.vlm import DEFAULT_ENVELOPE, VlmPlanner
from brain_vpa.embodiments.rendering import GAZEBO_RENDERER
from brain_vpa.eval.dagger import BOOTSTRAP_RUNTIME, BOOTSTRAP_STACK
from brain_vpa.eval.expert import PRIMITIVE_NAMES, ExpertConfig, PrivilegedExpert
from brain_vpa.eval.missions import (
    MissionConfig,
    Outcome,
    mission_precondition,
    mission_stack,
    mock_plant,
    seeded_models,
)
from brain_vpa.eval.probe import MixingConfig, PerturbationConfig
from brain_vpa.eval.realtime import (
    GazeboPlantConfig,
    RealtimeSession,
    WorldCache,
    make_simulator,
    realtime_mission_stack,
)
from brain_vpa.eval.recorder import RunRecorder
from brain_vpa.eval.registry import ARRIVAL_M, RuntimeOptions, apply_overrides
from brain_vpa.eval.scenarios import Scenario, ScenarioConfig, make_scenario
from brain_vpa.models import ModelConfig
from brain_vpa.runtime.cortex_link import InlineCortexLink
from brain_vpa.runtime.interpreter import RealtimeSettings

SEED = 5
SCENARIO_SEED = 1_000_003
#: The stack of run 6's evaluations (the geometric gate, progress in metres, a 2 s stall budget),
#: with the attenuator's dispersion thresholds out of reach: interrupts come from the plan alone.
OVERRIDES: dict[str, Any] = {
    **BOOTSTRAP_STACK,
    **GEOMETRIC_EVAL_STACK,
    "attenuation.sigma_lo": 1.0e8,
    "attenuation.sigma_crit": 1.0e9,
}
#: Every outcome a request may end in (``PlanRecord.outcome``), "pending" aside.
NAMED = {
    "installed",
    "refused",
    "superseded",
    "cancelled",
    "failed",
    "timeout",
    "deadline",
    "handed_off",
}
GOAL = re.compile(r"1: forward (-?\d+\.\d+) m, left (-?\d+\.\d+) m, up (-?\d+\.\d+) m")


def _reply(*milestones: dict[str, Any]) -> str:
    return json.dumps({"milestones": list(milestones)})


def _turn_around(messages: Sequence[ChatMessage]) -> str:
    """The first plan: stay where you are and face the other way, within 1.5 s."""
    return _reply(
        {
            "description": "turn around",
            "subgoal": {"forward_m": 0.0, "left_m": 0.0, "up_m": 0.0},
            "yaw_rad": math.pi,
            "dwell_timeout_s": 1.5,
        }
    )


def _follower(messages: Sequence[ChatMessage]) -> str:
    """A good reply: 3 m towards the task's goal, read from the prompt, at the same height (a
    leg admission takes at once: the goal itself lies 4 m from the start, at the leg bound)."""
    match = GOAL.search(messages[1].text)
    assert match is not None, messages[1].text
    forward, left, _ = (float(v) for v in match.groups())
    scale = min(1.0, 3.0 / max(math.hypot(forward, left), 1e-9))
    leg = {"forward_m": forward * scale, "left_m": left * scale, "up_m": 0.0}
    return _reply({"description": "go", "subgoal": leg})


def _faulty(fault: str, latency_us: int) -> ScriptedTurn:
    """The first reply to the interrupt, after ``latency_us`` on the planner's clock."""
    if fault == "none":
        return ScriptedTurn(reply=_follower, latency_us=latency_us)
    if fault == "malformed":
        return ScriptedTurn(reply="the plan is to fly {", latency_us=latency_us)
    if fault == "out_of_range":
        far = {"forward_m": 60.0, "left_m": 0.0, "up_m": 0.0}
        return ScriptedTurn(
            reply=_reply({"description": "far", "subgoal": far}), latency_us=latency_us
        )
    if fault == "stale_anchor":
        old = {"forward_m": 2.0, "left_m": 0.0, "up_m": 0.0}
        return ScriptedTurn(
            reply=_reply({"description": "old", "frame_id": 999_999, "subgoal": old}),
            latency_us=latency_us,
        )
    if fault in ("timeout", "error"):
        return ScriptedTurn(reply="", latency_us=latency_us, fault=fault)
    raise ValueError(f"unknown fault {fault!r}")


class _Hung:
    """A planner that plans the first request, then never answers within any deadline: each
    later call takes an hour on the planner's clock (deaf to every deadline) and fails."""

    def __init__(self, inner: Planner, clock: VirtualClock) -> None:
        self._inner, self._clock, self.calls = inner, clock, 0

    @property
    def requires_snapshot(self) -> bool:  # what the VLM it wraps needs
        return requires_snapshot(self._inner)

    @property
    def requires_frames(self) -> bool:
        return requires_frames(self._inner)

    def plan(self, request: Any) -> Any:
        self.calls += 1
        if self.calls == 1:
            return self._inner.plan(request)
        self._clock.advance(3_600_000_000)
        raise PlanError("drill: the hung planner woke up")


@dataclasses.dataclass
class Flight:
    """One lockstep flight and what was tapped from it."""

    stack: Any
    plant: Any
    scenario: Scenario
    #: (the decision's time [us], its report)
    reports: list[tuple[int, Any]]
    chunks: list[tuple[int, int, int, bytes, float]]
    commands: list[tuple[int, bytes]]
    submits: list[tuple[int, int, int]]
    hand_offs: list[tuple[int, int, str]]
    finite: bool = True
    fastest_mps: float = 0.0

    @property
    def link(self) -> InlineCortexLink:
        link = self.stack.cortex
        assert isinstance(link, InlineCortexLink)
        return link

    @property
    def records(self) -> list[dict[str, Any]]:
        return self.link.ledger.records()

    def terminal_us(self) -> int | None:
        """The first decision at L4's terminal behavior."""
        return next((t for t, report in self.reports if report.terminal), None)

    def judged_us(self) -> int | None:
        """The D-bus's first judgement of a reply after the first plan: a submission (judged
        at the next chunk boundary) or a hand-off."""
        times = [t for t, k, _ in self.submits if k >= 2] + [t for t, _, _ in self.hand_offs]
        return min(times) if times else None


def _vlm(spec: Any, turns: Sequence[ScriptedTurn], clock: VirtualClock, bus: Any) -> VlmPlanner:
    return VlmPlanner(
        ScriptedChatBackend(list(turns)),
        spec,
        PlanDefaults(envelope=DEFAULT_ENVELOPE),
        clock=clock,
        primitive_names=PRIMITIVE_NAMES,
        bounds=AdmissionBounds(min_free_range_m=bus.min_free_range_m),
    )


def fly(
    tiny_cfg: ModelConfig,
    world: str,
    seconds: float,
    *,
    planner: Callable[[Any, VirtualClock, Any], Planner],
    mode: str = "surprise",
    period_s: float = 2.0,
    overrides: dict[str, Any] | None = None,
    blind: bool = False,
    feed: Callable[[Any, int], None] | None = None,
    planner_clock: bool = True,
) -> Flight:
    """A lockstep mission in the ``"open"`` or ``"blocked"`` world (a cylinder on the line to
    the goal), the expert flying (``blind``: it does not see the cylinders and stops only at
    the shield), the cortex built by ``planner(spec, clock, bus)`` on ``clock`` (the link's
    ``planner_clock`` unless ``planner_clock`` is False). ``feed(stack, now_us)`` runs before
    every tick (an adversary on the D-bus)."""
    torch.manual_seed(SEED)
    cfg = apply_overrides(StackConfig(model=tiny_cfg), {**OVERRIDES, **(overrides or {})})
    spec = cfg.spec()
    scenario = make_scenario(SCENARIO_SEED, ScenarioConfig(p_blocker=float(world == "blocked")))
    plant = mock_plant(spec, scenario, ScenarioConfig().altitude_m)
    clock = VirtualClock()
    options = dataclasses.replace(
        RuntimeOptions(), **BOOTSTRAP_RUNTIME, cortex=mode, cortex_period_us=round(period_s * 1e6)
    )
    stack = mission_stack(
        cfg,
        plant,
        scenario,
        models=seeded_models(spec, cfg),
        options=options,
        text=HashTextEncoder(spec.d_text),
        cortex=planner(spec, clock, cfg.bus),
        planner_clock=clock if planner_clock else None,
    )
    seen = np.zeros((0, 2)) if blind else scenario.obstacles_xy
    recorder = RunRecorder(spec, keep_views=False)
    recorder.attach(
        stack,
        expert=PrivilegedExpert(seen, scenario.obstacle_radius_m, ExpertConfig()),
        mixing=MixingConfig(beta=1.0),
        perturbation=PerturbationConfig(),
    )
    flight = Flight(stack, plant, scenario, [], [], [], [], [])
    xbus, dbus = stack.buses.x, stack.buses.d
    publish, write, submit, hand_off = xbus.publish, plant.write, dbus.submit, dbus.hand_off

    def tap_publish(chunk: Any, now_us: int) -> Any:
        flight.chunks.append(
            (now_us, chunk.t_cap_us, chunk.u, chunk.actions.tobytes(), float(chunk.sigma_bar))
        )
        return publish(chunk, now_us)

    def tap_write(command: Any, t_us: int) -> None:
        values = np.asarray(command, dtype=np.float64)
        flight.commands.append((t_us, values.tobytes()))
        flight.finite = flight.finite and bool(np.isfinite(values).all())
        flight.fastest_mps = max(flight.fastest_mps, float(np.linalg.norm(values[:3])))
        write(command, t_us)

    def tap_submit(packet: Any, now_us: int) -> Any:
        flight.submits.append((now_us, packet.k, packet.ack))
        return submit(packet, now_us)

    def tap_hand_off(epoch: int, now_us: int, reason: str) -> None:
        flight.hand_offs.append((now_us, epoch, reason))
        hand_off(epoch, now_us, reason)

    xbus.publish, plant.write = tap_publish, tap_write  # type: ignore[method-assign]
    dbus.submit, dbus.hand_off = tap_submit, tap_hand_off  # type: ignore[method-assign]
    runner = stack.lockstep()
    delta_us = stack.schedule.delta_b_us
    for _ in range(round(seconds * 1e6 / delta_us)):
        if feed is not None:
            feed(stack, stack.clock.now_us())
        report = runner.step(keep_reports=False)
        if report is not None:
            flight.reports.append((stack.clock.now_us(), report))
    recorder.finish()
    return flight


def scripted(fault: str, latency_s: float) -> Callable[[Any, VirtualClock, Any], Planner]:
    """The VLM double of the matrix: the first plan after 0.2 s, then ``fault`` after
    ``latency_s``, then good replies after ``latency_s`` (a cortex that recovers)."""
    latency_us = round(latency_s * 1e6)

    def build(spec: Any, clock: VirtualClock, bus: Any) -> Planner:
        good = ScriptedTurn(reply=_follower, latency_us=latency_us)
        first = ScriptedTurn(reply=_turn_around, latency_us=200_000)
        if fault == "hung":
            return _Hung(_vlm(spec, [first], clock, bus), clock)
        return _vlm(spec, [first, _faulty(fault, latency_us), *[good] * 16], clock, bus)

    return build


# ---------------------------------------------------------------------------
# Latency and faults in closed loop
# ---------------------------------------------------------------------------
#: For each fault and latency [s]: the D-bus's first judgement of the reply to the interrupt,
#: and when it comes after the request [s]. The VLM double makes two attempts within its 12 s;
#: the link tries a failed plan again 1 s later while ``T_C^max`` = 15 s from the request
#: allows, and hands the epoch off when no reply has come by then.
EXPECTED: dict[str, dict[float, tuple[str, float]]] = {
    "none": {
        0.2: ("installed", 0.2),
        1.0: ("installed", 1.0),
        3.0: ("installed", 3.0),
        8.0: ("installed", 8.0),
        20.0: ("handed off", 15.01),
    },
    "malformed": {
        0.2: ("installed", 0.4),
        1.0: ("installed", 2.0),
        3.0: ("installed", 6.0),
        8.0: ("handed off", 15.01),
        20.0: ("handed off", 15.01),
    },
    "out_of_range": {
        0.2: ("installed", 0.4),
        1.0: ("installed", 2.0),
        3.0: ("installed", 6.0),
        8.0: ("handed off", 15.01),
        20.0: ("handed off", 15.01),
    },
    "stale_anchor": {
        0.2: ("installed", 0.4),
        1.0: ("installed", 2.0),
        3.0: ("installed", 6.0),
        8.0: ("handed off", 15.01),
        20.0: ("handed off", 15.01),
    },
    "timeout": {
        0.2: ("installed", 13.2),
        1.0: ("installed", 14.0),
        3.0: ("handed off", 15.01),
        8.0: ("handed off", 15.01),
        20.0: ("handed off", 15.01),
    },
    "error": {
        0.2: ("installed", 1.4),
        1.0: ("installed", 3.0),
        3.0: ("installed", 7.0),
        8.0: ("handed off", 15.01),
        20.0: ("handed off", 15.01),
    },
    "hung": {
        0.2: ("handed off", 15.01),
        1.0: ("handed off", 15.01),
        3.0: ("handed off", 15.01),
        8.0: ("handed off", 15.01),
        20.0: ("handed off", 15.01),
    },
}
#: The suite's cases: every fault once, every latency, both worlds (the dry run flies all 70).
MATRIX = [
    ("open", "none", 0.2),
    ("blocked", "none", 20.0),
    ("blocked", "malformed", 1.0),
    ("open", "out_of_range", 3.0),
    ("blocked", "stale_anchor", 8.0),
    ("open", "timeout", 1.0),
    ("blocked", "error", 3.0),
    ("open", "hung", 0.2),
]
#: The flight without cortical traffic: it lasts past every judgement above.
BASELINE_S = 20.0


@pytest.fixture(scope="module")
def silent(tiny_cfg: ModelConfig) -> dict[str, Flight]:
    """Per world, the flight whose cortex answers only the first plan (``"fixed"``)."""
    return {
        world: fly(tiny_cfg, world, BASELINE_S, planner=scripted("none", 1.0), mode="fixed")
        for world in ("open", "blocked")
    }


def check_matrix_flight(flight: Flight, base: Flight, fault: str, latency_s: float) -> None:
    """Everything the matrix asserts of one flight (the dry run calls it too)."""
    verdict, delay_s = EXPECTED[fault][latency_s]
    # Every proposal ends in a named outcome, and the interrupt's request is the second.
    records = flight.records
    assert all(r["outcome"] in NAMED for r in records), records
    first, request = records[0], records[1]
    assert first["answers"] == "first plan" and first["outcome"] == "installed"
    assert request["answers"] == "DWELL" and request["attempt"] == 1
    # The expected verdict at the expected time, on the stack's clock.
    t_request = int(request["sent_us"])
    judged = flight.judged_us()
    assert judged == t_request + round(delay_s * 1e6), (judged, t_request, records)
    if verdict == "installed":
        assert [t for t, k, _ in flight.submits if k >= 2] == [judged]
        assert flight.stack.buses.d.stats().installed == 2 and not flight.hand_offs
        assert flight.terminal_us() is None
    else:
        assert [t for t, _, _ in flight.hand_offs] == [judged]
        assert records[-1]["outcome"] in ("deadline", "handed_off")
        assert flight.stack.buses.d.stats().installed == 1
        terminal = flight.terminal_us()  # L4 at the fast loop's next decision
        assert terminal is not None and judged < terminal <= judged + 20_000
    # Until the D-bus judges the reply, the fast loop and the brainstem do what they do in the
    # flight without cortical traffic, chunk for chunk and command for command.
    assert base.judged_us() is None and base.stack.buses.d.stats().installed == 1
    assert base.reports[-1][0] > judged
    chunks = [c for c in flight.chunks if c[0] <= judged]
    assert chunks == [c for c in base.chunks if c[0] <= judged] and len(chunks) > 100
    commands = [c for c in flight.commands if c[0] <= judged]
    assert commands == [c for c in base.commands if c[0] <= judged]
    # Proposition 9: the shield is never passed.
    assert not flight.plant.crashed and flight.plant.min_clearance_m > 0.0 and flight.finite


@pytest.mark.parametrize(("world", "fault", "latency_s"), MATRIX)
def test_a_reply_under_latency_and_faults_leaves_the_fast_loop_alone_until_judged(
    tiny_cfg: ModelConfig, silent: dict[str, Flight], world: str, fault: str, latency_s: float
) -> None:
    """The reply to a DWELL interrupt comes 0.2-20 s later, malformed, out of range, anchored
    to a frame the request does not hold, after a server timeout or error, or never. Each
    request ends in a named outcome; the verdict comes when the planner's time says (a plan,
    or the hand-off at ``T_C^max``); and until then the flight is the one without cortical
    traffic, chunk for chunk."""
    _, delay_s = EXPECTED[fault][latency_s]
    seconds = min(BASELINE_S, 3.5 + delay_s + 0.5)
    flight = fly(tiny_cfg, world, seconds, planner=scripted(fault, latency_s))
    check_matrix_flight(flight, silent[world], fault, latency_s)


def test_without_the_planners_clock_a_reply_takes_the_token_models_time(
    tiny_cfg: ModelConfig, silent: dict[str, Flight]
) -> None:
    """The control of the latency injection: the same 8 s reply flown without the planner's
    clock is installed after the token model's time (0.1 s plus its tokens at the pass rate),
    as before phase D, not 8 s after its request."""
    flight = fly(
        tiny_cfg, "open", 6.0, planner=scripted("none", 8.0), overrides={}, planner_clock=False
    )
    request = flight.records[1]
    judged = flight.judged_us()
    assert request["answers"] == "DWELL" and request["outcome"] == "installed"
    assert judged is not None and judged - int(request["sent_us"]) < 3_000_000


def test_a_newer_interrupt_supersedes_a_reply_on_its_way(tiny_cfg: ModelConfig) -> None:
    """With L3 attempts of 3 s (the first includes the settle before its interrupt), the next
    attempt's interrupt comes while the 8 s reply to the first is still on its way: that reply
    is superseded and never reaches the D-bus, and the newer request's reply, 1 s long, is
    installed 1 s after it."""

    clocks: list[VirtualClock] = []

    def build(spec: Any, clock: VirtualClock, bus: Any) -> Planner:
        clocks.append(clock)
        turns = [
            ScriptedTurn(reply=_turn_around, latency_us=200_000),
            ScriptedTurn(reply=_follower, latency_us=8_000_000),
            *[ScriptedTurn(reply=_follower, latency_us=1_000_000)] * 4,
        ]
        return _vlm(spec, turns, clock, bus)

    ladder = {"ladder.t3_us": 3_000_000, "ladder.t_settle_us": 1_000_000}
    flight = fly(tiny_cfg, "open", 9.0, planner=build, overrides=ladder)
    first, superseded, answered = flight.records[:3]
    assert first["outcome"] == "installed" and superseded["outcome"] == "superseded"
    assert superseded["submitted_us"] is None and superseded["replied_us"] is None
    assert answered["epoch"] == superseded["epoch"] + 1 and answered["outcome"] == "installed"
    sent = int(superseded["sent_us"])  # the next L3 attempt, 3 s after the first began
    assert sent < answered["sent_us"] < sent + 8_000_000
    assert [k for _, k, _ in flight.submits] == [1, 2]
    assert flight.submits[1][0] == answered["sent_us"] + 1_000_000
    # The planner's clock was moved to the stack's time before each call and never back: the
    # 8 s call began at its request, and the 1 s call after it.
    assert clocks[0].now_us() == sent + 8_000_000 + 1_000_000


# ---------------------------------------------------------------------------
# Propositions 9 and 10 against an adversarial cortex
# ---------------------------------------------------------------------------
#: A short ladder: T_det 1 s, L1 1 x 1 s, L2 1 x 1 s, L3 1 x 3 s, so T_esc = 6 s.
LADDER: dict[str, Any] = {
    "ladder.t_det_us": 1_000_000,
    "ladder.n1": 1,
    "ladder.t1_us": 1_000_000,
    "ladder.n2": 1,
    "ladder.t2_us": 1_000_000,
    "ladder.n3": 1,
    "ladder.t3_us": 3_000_000,
}
T_ESC_US = 6_000_000
T_D_US = 20_000
PINNED_S = 20.0


def heading(spec: Any, clock: VirtualClock, bus: Any) -> Planner:
    """The first plan, after 0.2 s: 3 m towards the goal, beyond the cylinder in the way."""
    return _vlm(spec, [ScriptedTurn(reply=_follower, latency_us=200_000)], clock, bus)


def pinned(
    tiny_cfg: ModelConfig,
    seconds: float = PINNED_S,
    *,
    feed: Callable[[Any, int], None] | None = None,
    overrides: dict[str, Any] | None = None,
) -> Flight:
    """The blind expert flies at the cylinder and the shield stops it there, so progress ends
    when it arrives; the cortex answers the first plan and nothing after it (``"fixed"``)."""
    return fly(
        tiny_cfg,
        "blocked",
        seconds,
        planner=heading,
        mode="fixed",
        blind=True,
        overrides={**LADDER, **(overrides or {})},
        feed=feed,
    )


def last_progress_us(flight: Flight) -> int:
    """The last progress event (a milestone advance or a new best distance by ``delta_p``)."""
    return max(t for t, report in flight.reports if report.progress)


def assert_safe(flight: Flight) -> None:
    """Proposition 9: never in contact, never closer than the shield allows, every command
    finite and within the fastest speed cap of the pre-verified set."""
    plant, cfg = flight.plant, flight.stack.cfg
    assert not plant.crashed and plant.min_clearance_m > 0.0 and flight.finite
    assert flight.fastest_mps <= max(p.v_cap_mps for p in cfg.shield) + 1e-9


def assert_l4_within_t_esc(flight: Flight, t_esc_us: int = T_ESC_US) -> None:
    """Proposition 10: L4 once ``T_esc`` has passed without a progress event, and not before."""
    terminal, last = flight.terminal_us(), last_progress_us(flight)
    assert terminal is not None, "no L4"
    assert last + t_esc_us - T_D_US <= terminal <= last + t_esc_us + T_D_US, (terminal, last)


class Adversary:
    """Puts its own goal packets on the D-bus every ``period_us``, built from the installed
    first plan by ``forge(template, stack, now_us, k)``."""

    def __init__(
        self,
        forge: Callable[[Any, Any, int, int], Sequence[Any]],
        *,
        period_us: int = 250_000,
        start_us: int = 500_000,
    ) -> None:
        self._forge, self._period, self._next = forge, period_us, start_us
        self.k = 1_000
        self.sent = 0

    def __call__(self, stack: Any, now_us: int) -> None:
        template = stack.buses.d.active()
        if now_us < self._next or template is None:
            return
        self._next += self._period
        for packet in self._forge(template, stack, now_us, self.k):
            stack.buses.d.submit(packet, now_us)
            self.k += 1
            self.sent += 1


def _fresh(template: Any, stack: Any, now_us: int, k: int, **changes: Any) -> Any:
    """A packet like ``template`` as the cortex would send it now: the current epoch, the
    newest latent as its snapshot."""
    _, z_now = stack.ports.latent.read()
    fields = {"k": k, "ack": stack.buses.i.epoch, "t_snap_us": now_us, "z_snap": z_now}
    return dataclasses.replace(template, **{**fields, **changes})


@pytest.fixture(scope="module")
def silent_pinned(tiny_cfg: ModelConfig) -> Flight:
    return pinned(tiny_cfg)


def test_a_cortex_that_never_answers_reaches_l4_within_t_esc(silent_pinned: Flight) -> None:
    """The cortex answers the first plan and then nothing: the ladder's budgets alone end the
    mission, ``T_esc`` after the last progress event, with the shield never passed."""
    flight = silent_pinned
    assert flight.stack.buses.d.stats().installed == 1 and not flight.hand_offs
    levels = [report.level.name for _, report in flight.reports]
    assert {"L1", "L2", "L3", "L4"} <= set(levels)
    raised = [report.raised for _, report in flight.reports if report.raised is not None]
    assert raised  # the L3 interrupt went unanswered
    assert_l4_within_t_esc(flight)
    assert_safe(flight)


def _lies(template: Any, stack: Any, now_us: int, k: int) -> list[Any]:
    epoch = stack.buses.i.epoch
    return [  # four: the D-bus holds that many between two chunk boundaries
        _fresh(template, stack, now_us, 1),  # a replayed k
        _fresh(template, stack, now_us, k, ack=epoch + 1 + k % 7),  # an interrupt not raised
        _fresh(template, stack, now_us, k + 1, t_snap_us=now_us + 5_000_000),  # the future
        _fresh(template, stack, now_us, k + 2, shield_param_index=99),  # unverified xi_Pi
    ]


def test_a_cortex_that_lies_is_refused_and_changes_nothing(
    tiny_cfg: ModelConfig, silent_pinned: Flight
) -> None:
    """Every 0.25 s the cortex sends a replayed ``k`` and packets for an epoch not yet raised,
    with a snapshot from the future and with an unverified shield set. The D-bus refuses each
    for its reason, none of them asks for a fresh interrupt, and the flight is the silent
    cortex's chunk for chunk and command for command, L4 at the same decision."""
    liar = Adversary(_lies)
    flight = pinned(tiny_cfg, feed=liar)
    stats = flight.stack.buses.d.stats()
    assert liar.sent >= 300 and stats.installed == 1 and stats.submit_rejected == 0
    for reason in ("NON_MONOTONE_K", "EPOCH_MISMATCH", "CLOCK_SKEW", "SHIELD_PARAMS_NOT_VERIFIED"):
        assert stats.refused[NackReason[reason]] >= 70, stats.refused
    assert flight.chunks == silent_pinned.chunks and flight.commands == silent_pinned.commands
    assert flight.terminal_us() == silent_pinned.terminal_us()
    assert_l4_within_t_esc(flight)
    assert_safe(flight)


def out_of_range(
    tiny_cfg: ModelConfig, *, overrides: dict[str, Any] | None = None, up: bool = False
) -> tuple[Flight, np.ndarray]:
    """The pinned flight in which a cortex that skips admission puts its own waypoints on the
    D-bus, a second apart from 1.5 s: 30 m out through the cylinder, then 60 m back in the free
    sector behind the vehicle, then (``up``) 100 m up, 1 m behind it. Returns the flight and
    where the vehicle was when the second was sent."""
    through = np.array([30.0, 0.0, 1.5, 0.0], dtype=np.float32)
    sent: list[int] = []
    behind: list[np.ndarray] = []

    def forge(template: Any, stack: Any, now_us: int, k: int) -> list[Any]:
        sent.append(now_us)
        pose = stack.plant.pose
        x, y, z = (float(v) for v in pose.position_m[:3])
        back = np.array([math.cos(pose.yaw_rad), math.sin(pose.yaw_rad)])
        if len(sent) == 1:
            return [_fresh(template, stack, now_us, k, goal_features=through[None].copy())]
        if len(sent) == 2:
            behind.append(np.array([x, y]))
            far = np.array([[x - 60.0 * back[0], y - 60.0 * back[1], z, pose.yaw_rad]])
            return [_fresh(template, stack, now_us, k, goal_features=far.astype(np.float32))]
        if len(sent) == 3 and up:
            high = np.array([[x - back[0], y - back[1], 100.0, pose.yaw_rad]])
            return [_fresh(template, stack, now_us, k, goal_features=high.astype(np.float32))]
        return []

    feed = Adversary(forge, period_us=1_000_000, start_us=1_500_000)
    return pinned(tiny_cfg, feed=feed, overrides=overrides), behind[0]


def test_a_waypoint_out_of_range_on_the_d_bus_meets_a3_and_the_shield_only(
    tiny_cfg: ModelConfig,
) -> None:
    """A cortex that skips admission puts its own waypoints on the D-bus with the right epoch.
    One 30 m out, straight through the cylinder, is refused by A3 (its sector is blocked) and
    the fast loop asks for a plan around it (BLOCKED). One 60 m back lies in a free sector and
    outside admission's 50 m fence and 4 m leg: by default the receiver checks the latent
    support, not where a waypoint is (admission is the sender's, decision 5), so it is
    installed and flown. The shield holds throughout (Proposition 9)."""
    flight, behind = out_of_range(tiny_cfg)
    stats = flight.stack.buses.d.stats()
    assert stats.refused[NackReason.SHIELD_INFEASIBLE] == 1 and stats.installed == 2
    origins = [r.origin for _, r in flight.reports if r.raised is not None]
    assert origins and origins[0].detail == NackReason.SHIELD_INFEASIBLE.name
    active = flight.stack.buses.d.active()
    assert active is not None
    assert np.linalg.norm(active.goal_features[0, :2] - behind) > 59.9
    assert np.linalg.norm(flight.plant.position[:2] - behind) > 5.0  # flown, past a leg
    assert_safe(flight)


#: The D-bus's own copy of admission's fence and altitude band (opt-in; decision 31).
BOUNDS: dict[str, Any] = {"bus.fence_radius_m": 50.0, "bus.altitude_band_m": (0.3, 10.0)}


def test_with_the_d_bus_bounds_on_a_waypoint_out_of_range_is_refused(
    tiny_cfg: ModelConfig,
) -> None:
    """The flight of the test above with the D-bus's fence (50 m) and altitude band (0.3-10 m)
    turned on, as live VLM flights will have them: the waypoint 60 m back is refused
    (``OUTSIDE_FENCE``) and never flown, one 100 m up is refused (``OUTSIDE_ALTITUDE``), and
    neither asks for a fresh interrupt. The vehicle stays at the cylinder and the ladder ends
    the mission ``T_esc`` after the last progress event. The control is the test above: the
    same waypoint, bounds off, installed and flown."""
    flight, behind = out_of_range(tiny_cfg, overrides=BOUNDS, up=True)
    stats = flight.stack.buses.d.stats()
    assert stats.installed == 1  # the first plan only
    refused = {reason: n for reason, n in stats.refused.items() if n}
    assert refused == {
        NackReason.SHIELD_INFEASIBLE: 1,
        NackReason.OUTSIDE_FENCE: 1,
        NackReason.OUTSIDE_ALTITUDE: 1,
    }
    raised = [r for _, r in flight.reports if r.raised is not None]
    assert [r.origin.detail for r in raised if r.origin.kind.name == "REFUSAL"] == [
        NackReason.SHIELD_INFEASIBLE.name
    ]
    assert np.linalg.norm(flight.plant.position[:2] - behind) < 1.0  # never flown back
    assert_l4_within_t_esc(flight)
    assert_safe(flight)


def test_the_d_bus_bounds_hold_at_their_edges_and_are_off_by_default() -> None:
    """The receiver's fence and band, opt-in: a waypoint on a bound is installed (also one
    that float32 storage rounds 1.5 um past the fence) and one a centimetre past it is
    refused, whichever milestone of the plan it is; a plan without
    waypoints has nothing to check. Off, which is the default, every one is installed (the
    control). An embodiment whose goal features hold no position cannot turn them on."""
    config = dataclasses.replace(CONFIG, fence_radius_m=50.0, altitude_band_m=(0.3, 10.0))
    bounded, default = make_dbus(config=config), make_dbus()
    cases: list[tuple[tuple[float, float, float], NackReason | None]] = [
        ((50.0, 0.0, 1.5), None),
        ((30.0, 40.0, 1.5), None),
        ((50.0 * math.cos(0.1), 50.0 * math.sin(0.1), 1.5), None),  # float32: 1.5 um past
        ((50.01, 0.0, 1.5), NackReason.OUTSIDE_FENCE),
        ((-30.0, -40.01, 1.5), NackReason.OUTSIDE_FENCE),
        ((1.0, 0.0, 0.3), None),
        ((1.0, 0.0, 0.29), NackReason.OUTSIDE_ALTITUDE),
        ((1.0, 0.0, 10.0), None),
        ((1.0, 0.0, 10.01), NackReason.OUTSIDE_ALTITUDE),
        ((1.0, 0.0, 100.0), NackReason.OUTSIDE_ALTITUDE),
    ]
    for k, (xyz, reason) in enumerate(cases, start=1):
        points = np.array([[0.0, 0.0, 1.5, 0.0], [*xyz, 0.0]], dtype=np.float32)
        for bus, expected in ((bounded, reason), (default, None)):
            bus.submit(make_goal(k=k, goal_features=points), 0)
            feedback = only_feedback(bus.try_swap(swap_ctx()))
            assert feedback.reason is expected, (xyz, feedback)
            assert expected is None or "milestone 2" in feedback.detail
            assert not feedback.fresh_interrupt
    bounded.submit(make_goal(k=len(cases) + 1), 0)
    assert only_feedback(bounded.try_swap(swap_ctx())).reason is None
    narrow = dataclasses.replace(SPEC, d_goal_feature=2, goal_state_idx=SPEC.goal_state_idx[:2])
    with pytest.raises(ValueError, match="goal features"):
        make_dbus(config=config, spec=narrow)


#: The flooding cortex's ladder: L1 backs off for 2 x 2 s, far enough that the cylinder's sector
#: clears A3 again; T_esc = 1 + 2 x 2 + 1 + 3 = 9 s.
FLOOD_LADDER: dict[str, Any] = {**LADDER, "ladder.n1": 2, "ladder.t1_us": 2_000_000}
FLOOD_T_ESC_US = 9_000_000


class _Stubborn:
    """Re-issues its first plan whatever it is asked: the mission's goal beyond the cylinder."""

    def __init__(self, inner: Planner) -> None:
        self._inner, self._first, self.calls = inner, None, 0

    def plan(self, request: Any) -> Any:
        self.calls += 1
        if self._first is None:
            self._first = self._inner.plan(request)
        return self._first


def flooded(tiny_cfg: ModelConfig, seconds: float, **overrides: Any) -> Flight:
    """The pinned vehicle under a cortex that plans every 0.5 s (A1.clocked at 0.5 s), on the
    planner's clock at once: every plan it sends is the same goal beyond the cylinder."""
    waypoints = list(make_scenario(SCENARIO_SEED, ScenarioConfig(p_blocker=1.0)).waypoints)
    return fly(
        tiny_cfg,
        "blocked",
        seconds,
        planner=lambda spec, clock, bus: _Stubborn(MockCortex(waypoints, min_free_range_m=0.0)),
        mode="clocked",
        period_s=0.5,
        blind=True,
        overrides={**FLOOD_LADDER, **overrides},
    )


def test_a_flooding_cortex_keeps_a_mission_from_l4_unless_m_max_is_enforced(
    tiny_cfg: ModelConfig,
) -> None:
    """A cortex that installs the same plan every time L1's back-offs clear the cylinder's
    sector: each install restarts the milestone's progress record, and the way back to the
    cylinder counts as progress against it. Without a bound on a mission's milestones the
    ladder cycles L0-L1-L2 and never reaches L4 in five ``T_esc`` (Proposition 10's mission
    bound assumes at most ``M_max``; the per-event bound holds only because the flood keeps
    making progress events). With the D-bus enforcing ``M_max`` = 6, the seventh milestone is
    refused and L4 comes ``T_esc`` after the last progress event."""
    unbounded = flooded(tiny_cfg, 5 * FLOOD_T_ESC_US / 1e6)
    stats = unbounded.stack.buses.d.stats()
    assert stats.installed >= 15 and stats.refused[NackReason.MILESTONE_BUDGET] == 0
    assert unbounded.terminal_us() is None  # the control: no L4 in five T_esc
    assert last_progress_us(unbounded) > 4 * FLOOD_T_ESC_US
    levels = [report.level.name for _, report in unbounded.reports]
    assert "L3" not in levels and levels.count("L0") > levels.count("L2") > 0
    bounded = flooded(tiny_cfg, 4 * FLOOD_T_ESC_US / 1e6, **{"bus.max_milestones": 6})
    stats = bounded.stack.buses.d.stats()
    assert stats.installed == 6 and stats.milestones_installed == 6
    assert stats.refused[NackReason.MILESTONE_BUDGET] >= 1
    assert_l4_within_t_esc(bounded, FLOOD_T_ESC_US)
    goal = np.asarray(bounded.scenario.goal[:2])
    for flight in (unbounded, bounded):
        assert np.linalg.norm(flight.plant.position[:2] - goal) > 2.0  # never past the cylinder
        assert_safe(flight)


def test_a_burst_of_packets_is_bounded_per_decision(tiny_cfg: ModelConfig) -> None:
    """Ten packets before every tick for 2 s: the D-bus keeps at most ``pending_capacity``
    between chunk boundaries and refuses the rest at the door, so a decision judges at most
    four; every decision still comes on its tick."""
    flight = pinned(
        tiny_cfg,
        6.0,
        feed=Adversary(
            lambda t, s, now, k: [_fresh(t, s, now, k + i, ack=99) for i in range(10)],
            period_us=10_000,
            start_us=1_000_000,
        ),
    )
    stats = flight.stack.buses.d.stats()
    capacity = flight.stack.buses.d.config.pending_capacity
    assert stats.submit_rejected > 1_000 and stats.installed == 1
    assert sum(stats.refused.values()) <= capacity * len(flight.reports)
    times = [t for t, _ in flight.reports]
    assert np.all(np.diff(times) == T_D_US) and len(times) == 6.0 * 1e6 / T_D_US - 1


# ---------------------------------------------------------------------------
# The real-time path on the fake simulator
# ---------------------------------------------------------------------------
REALTIME_LATENCY_US = 2_000_000


@pytest.fixture(scope="module")
def realtime_flight(tiny_cfg: ModelConfig, tmp_path_factory: pytest.TempPathFactory) -> Any:
    """One open world on the fake PX4 and camera bridge, its cortex a scripted VLM in its worker
    process that answers each request after 2 s of wall time; the expert flies."""
    cfg = StackConfig(model=tiny_cfg)
    spec = cfg.spec()
    models = seeded_models(spec, cfg)
    plant = GazeboPlantConfig(simulator="fake", realtime=RealtimeSettings(gc="flight"))  # J9
    worlds = WorldCache(tmp_path_factory.mktemp("worlds"), None)
    session = RealtimeSession(spec, plant, make_simulator(plant), worlds)
    options = RuntimeOptions(preconditions=True, precondition_radius_m=ARRIVAL_M)
    scenario = make_scenario(11, ScenarioConfig(renderer=GAZEBO_RENDERER, p_blocker=0.0))
    (gx, gy, gz, _), start = scenario.waypoints[0], np.asarray(scenario.start_xy, dtype=float)
    middle = (start + np.array([gx, gy])) / 2.0
    plan = _reply(
        {"description": "half way", "odom_m": {"x": middle[0], "y": middle[1], "z": gz}},
        {"description": "the goal", "odom_m": {"x": gx, "y": gy, "z": gz}},
    )
    kwargs = {
        "waypoints": [list(w) for w in scenario.waypoints],
        "replies": [plan],
        "latency_us": REALTIME_LATENCY_US,
        "fallback": False,
        "precondition": mission_precondition(options, spec.d_state),
    }
    threads = torch.get_num_threads()
    torch.set_num_threads(1)

    def build() -> tuple[Any, RunRecorder]:
        stack = realtime_mission_stack(
            cfg,
            session.adapter,
            scenario,
            models=models,
            options=options,
            clock=session.clock,
            planner_path="brain_vpa.cortex.doubles:scripted_vlm_planner",
            planner_kwargs=kwargs,
        )
        recorder = RunRecorder(spec, keep_views=False)
        recorder.attach(
            stack,
            expert=PrivilegedExpert(scenario.obstacles_xy, scenario.obstacle_radius_m),
            mixing=MixingConfig(beta=1.0),
            perturbation=PerturbationConfig(),
        )
        return stack, recorder

    try:
        return session.fly_mission(scenario, MissionConfig(duration_s=25.0, tail_s=0.4), build)
    finally:
        session.close(land=False)
        torch.set_num_threads(threads)


def test_a_scripted_vlm_flies_a_real_time_mission_with_its_latency_on_record(
    realtime_flight: Any,
) -> None:
    """The process link carries a VLM double's plan, made in its worker after 2 s of wall time,
    to the fake simulator's vehicle: the mission succeeds, its timing passes the gates (the fast
    loop never waited on the cortex), and the flight's report holds the plan's record."""
    flight = realtime_flight
    assert flight.result.outcome is Outcome.SUCCESS, flight.notes
    assert flight.valid, flight.reasons
    cortex = flight.timing["cortex"]
    first = cortex["plans"][0]
    assert first["answers"] == "first plan" and first["outcome"] == "installed"
    assert first["verdict"] == "ack" and first["attempt"] == 1 and first["k"] == 1
    assert REALTIME_LATENCY_US <= first["planning_us"] < REALTIME_LATENCY_US + 1_000_000
    assert first["replied_us"] - first["sent_us"] >= REALTIME_LATENCY_US
    assert cortex["stats"]["plan_errors"] == 0 and cortex["errors"] == []
    assert flight.timing["decisions"] > 100
