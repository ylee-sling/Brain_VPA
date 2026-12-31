# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 14, phase C: real-time missions on the PX4 Gazebo plant.

Units of the mission harness (the outcome from the true pose, timing validity, the hold
writer's controller, windows of timing histograms, the frames of Gazebo's true pose, the world
cache, the process cortex's deliberation time, missed decisions of a stalled fast thread, a
chunk's arrival at its publication on a wall clock (phase D), the executor's hand-over, the
bridge's scenery requests, the plant options), then missions in real
time against the fake PX4 over loopback UDP and the fake camera bridge (renderer 2 at the fake
vehicle's pose), each in a process of their own: the expert completes open worlds, the recorded
shards train both stages, their labels are the expert's at the recorded states, the hand-overs
leave no command gap (control: without the hold writer the link hovers, then lands), and an
injected stall makes a flight timing-invalid.
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from test_m14_gazebo_camera import _bridge_module, _fake_gz, _FakeNode

from brain_vpa.app import collect_dagger, run_eval
from brain_vpa.app.assembly import build_stack, cortex_service
from brain_vpa.app.gazebo_plant import add_plant_arguments, apply_plant_options
from brain_vpa.brainstem.executor import Executor
from brain_vpa.config import StackConfig
from brain_vpa.contracts import InterfaceSpec
from brain_vpa.contracts.clock import SystemMonotonicClock
from brain_vpa.contracts.timing import DurationHistogram, HistogramSnapshot
from brain_vpa.contracts.world import Pose
from brain_vpa.embodiments.gazebo.camera import (
    GROUND_Z_M,
    X500_REACH_M,
    stack_to_truth,
    truth_in_stack,
)
from brain_vpa.embodiments.px4.adapter import PX4SITLPlantAdapter
from brain_vpa.embodiments.px4.config import PerceptionConfig
from brain_vpa.embodiments.px4.perception import GazeboPerception
from brain_vpa.embodiments.px4.ports import Fallback, LinkState
from brain_vpa.embodiments.quadrotor import MockQuadrotor
from brain_vpa.embodiments.rendering import GAZEBO_RENDERER, RENDERER_VERSION
from brain_vpa.eval.dagger import DaggerConfig, collect
from brain_vpa.eval.expert import PrivilegedExpert
from brain_vpa.eval.missions import MissionConfig, Outcome, mission_stack, mock_plant, seeded_models
from brain_vpa.eval.probe import MixingConfig, PerturbationConfig
from brain_vpa.eval.realtime import (
    FerryConfig,
    GazeboPlantConfig,
    HoldWriter,
    OutcomeMonitor,
    RealtimeSession,
    TimingGates,
    WorldCache,
    inject_decision_stall,
    make_simulator,
    realtime_mission_stack,
    timing_targets,
    timing_validity,
)
from brain_vpa.eval.recorder import RunRecorder
from brain_vpa.eval.registry import RuntimeOptions
from brain_vpa.eval.runner import EvalConfig
from brain_vpa.eval.scenarios import (
    TEST_SEED_OFFSET,
    Scenario,
    ScenarioConfig,
    make_scenario,
    scenario_seeds,
)
from brain_vpa.models import ModelConfig, checkpoint_renderer
from brain_vpa.runtime.cortex_link import Deliberation, ProcessCortexLink
from brain_vpa.runtime.interpreter import RealtimeSettings
from brain_vpa.training import train_stage1_jepa, train_stage2_flow
from brain_vpa.training.data import Episode, dataset_renderer

REPO = Path(__file__).resolve().parents[1]
#: Open worlds of renderer 3: no blocker, so the expert flies straight to the goal.
OPEN = ScenarioConfig(renderer=GAZEBO_RENDERER, p_blocker=0.0)
#: The collector the real runs fly with (J9: ``--gc flight``): none runs while a stack flies.
#: Under the interpreter's default a full collection stops every thread of the flying process
#: (here pytest's, which holds the whole suite) for 130-285 ms, past the link's 100 ms command
#: timeout, and the link hovers; ``tests/test_m14_timing.py`` flies the default on purpose.
FLIGHT_GC = RealtimeSettings(gc="flight")


def _world(obstacles: list[tuple[float, float]] | None = None) -> Scenario:
    return Scenario(
        seed=5,
        obstacles_xy=np.asarray(obstacles or [(2.0, 2.0)], dtype=np.float64).reshape(-1, 2),
        obstacle_radius_m=0.3,
        waypoints=((4.0, 0.0, 1.5, 0.0),),
        renderer=GAZEBO_RENDERER,
    )


# -- the outcome from the true pose -------------------------------------------------------------


def test_the_outcome_follows_fly_on_true_poses() -> None:
    mission = MissionConfig(duration_s=5.0, goal_tolerance_m=0.75, settle_s=1.0)
    monitor = OutcomeMonitor(_world(), mission, reach_m=X500_REACH_M, t0_us=1_000_000)
    assert monitor.update(1_100_000, (3.5, 0.0), terminal=False) is None  # inside: the stay starts
    assert monitor.update(1_600_000, (4.9, 0.0), terminal=False) is None  # outside: it resets
    assert monitor.update(2_000_000, (4.2, 0.1), terminal=False) is None
    assert monitor.update(2_999_999, (4.1, 0.0), terminal=False) is None
    assert monitor.update(3_000_000, (4.0, 0.0), terminal=False) is Outcome.SUCCESS
    assert monitor.completion_s == pytest.approx(1.0) and monitor.duration_s == pytest.approx(2.0)
    assert monitor.update(3_100_000, (2.0, 2.0), terminal=True) is Outcome.SUCCESS  # it stands
    # A contact: within the x500's reach of the surface, checked before terminal (as fly does).
    near = 2.0 - (0.3 + X500_REACH_M - 0.01)
    contact = OutcomeMonitor(_world(), mission, reach_m=X500_REACH_M, t0_us=0)
    assert contact.update(10_000, (2.0, near), terminal=True) is Outcome.COLLISION
    assert contact.contact and contact.min_clearance_m == pytest.approx(X500_REACH_M - 0.01)
    # Control: just beyond the reach it is not a contact.
    clear = OutcomeMonitor(_world(), mission, reach_m=X500_REACH_M, t0_us=0)
    assert clear.update(10_000, (2.0, near - 0.02), terminal=False) is None
    assert clear.update(20_000, (2.0, near - 0.02), terminal=True) is Outcome.TERMINAL
    late = OutcomeMonitor(_world(), mission, reach_m=X500_REACH_M, t0_us=0)
    assert late.update(4_999_999, (0.0, 0.0), terminal=False) is None
    assert late.update(5_000_000, (0.0, 0.0), terminal=False) is Outcome.TIMEOUT
    assert math.isnan(late.completion_s) and late.final_distance_m == pytest.approx(4.0)


def test_timing_validity_passes_a_nominal_flight_and_names_each_failure() -> None:
    nominal: dict[str, Any] = {
        "real_time_factor": 1.0,
        "decisions": 500,
        "max_missed_run": 1,
        "command_gap_us": {"max_us": 13_000},
        "decision_compute_us": {"p99_us": 4_000},
        "chunk_age_us": {"p99_us": 14_000},
        "link_events": [],
        "dropped": 0,
        "handover_in_us": 12_000,
        "handover_out_us": 25_000,
    }
    kwargs = {"delta_b_us": 10_000, "t_d_us": 20_000, "ell_max_us": 45_000, "n_miss": 3}
    strict = TimingGates(strict=True)  # phase C's provisional gates
    assert timing_validity(nominal, TimingGates(), **kwargs) == (True, ())
    assert timing_validity(nominal, strict, **kwargs) == (True, ())
    failures = {
        "real-time factor": {"real_time_factor": 0.5},
        "chunk age": {"chunk_age_us": {"p99_us": 50_000}},
        "consecutive missed": {"max_missed_run": 4},
        "link HOVER": {
            "link_events": [{"t_s": 1.0, "state": "active", "override": "HOVER", "reason": "x"}]
        },
        "dropped": {"dropped": 3},
        "hand-over out": {"handover_out_us": 150_000},
        "no decision": {"decisions": 0},
    }
    for words, change in failures.items():
        for gates in (TimingGates(), strict):
            valid, reasons = timing_validity({**nominal, **change}, gates, **kwargs)
            assert not valid and len(reasons) == 1, (words, reasons)
            assert all(word in reasons[0] for word in words.split()), reasons
    # Phase D: H1's quantities are targets, reported; they invalidate only with strict gates.
    targets = {
        "command gap": ("setpoint_gap", {"command_gap_us": {"max_us": 20_000}}),
        "decision compute": ("decision_compute", {"decision_compute_us": {"p99_us": 25_000}}),
    }
    met = timing_targets(nominal, TimingGates(), delta_b_us=10_000, t_d_us=20_000)
    assert met == {"setpoint_gap": True, "decision_compute": True, "decision_age": True}
    for words, (name, change) in targets.items():
        record = {**nominal, **change}
        assert timing_validity(record, TimingGates(), **kwargs) == (True, ()), words
        missed = timing_targets(record, TimingGates(), delta_b_us=10_000, t_d_us=20_000)
        assert missed[name] is False and sum(v is False for v in missed.values()) == 1, missed
        valid, reasons = timing_validity(record, strict, **kwargs)
        assert not valid and len(reasons) == 1 and words in reasons[0], (words, reasons)
    # A decision age over H1's 50 ms is a target too, beyond an ell_max re-set above it.
    old = {**nominal, "chunk_age_us": {"p99_us": 55_000}}
    wide = TimingGates(chunk_age_p99_us=60_000)
    assert timing_validity(old, wide, **kwargs)[0]
    assert timing_targets(old, wide, delta_b_us=10_000, t_d_us=20_000)["decision_age"] is False
    assert timing_targets({}, wide, delta_b_us=10_000, t_d_us=20_000)["setpoint_gap"] is None


def test_a_histogram_window_counts_only_its_own_samples() -> None:
    histogram = DurationHistogram("x_us")
    for value in (5, 70, 900):
        histogram.record(value)
    before = histogram.snapshot()
    for value in (20_000, 21_000, 40):
        histogram.record(value)
    window = histogram.snapshot().since(before)
    assert window.count == 3 and window.total_us == 41_040
    assert window.min_us == 40 and window.max_us == 21_000
    assert window.percentile_us(0.5) is not None and 20_000 <= window.percentile_us(0.5) <= 20_700
    assert HistogramSnapshot.empty("x_us").count == 0
    assert histogram.snapshot().since(HistogramSnapshot.empty("x_us")).count == 6
    with pytest.raises(ValueError):  # control: the window's end before its start
        before.since(histogram.snapshot())


def test_gazebos_true_pose_maps_to_the_stack_frame_and_back() -> None:
    yaw = 0.7
    level = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
    resting = (0.0, 0.0, 0.0)  # the model's origin on the ground at the world's origin
    base, heading = truth_in_stack((0.0, 0.0, -GROUND_Z_M - 0.24), level)
    assert np.allclose(base, 0.0, atol=1e-9) and heading == pytest.approx(yaw)
    assert np.allclose(truth_in_stack(resting, level)[0], [0.0, 0.0, 0.24 + GROUND_Z_M])
    rolled = (math.cos(0.1), math.sin(0.1), 0.0, 0.0)  # base_link swings with the attitude
    position = np.array([1.0, -2.0, 1.5])
    back, _ = truth_in_stack(stack_to_truth(position, rolled), rolled)
    assert np.allclose(back, position, atol=1e-12)
    assert not np.allclose(stack_to_truth(position, rolled), stack_to_truth(position, level))


def test_the_hold_writer_flies_towards_its_target_within_its_limits(spec: InterfaceSpec) -> None:
    adapter = PX4SITLPlantAdapter(
        spec, GazeboPerception(spec, PerceptionConfig(source="gazebo", renderer=3))
    )
    writer = HoldWriter(adapter, SystemMonotonicClock(), FerryConfig())
    far = writer.command(np.zeros(3), 0.0, (10.0, 0.0, 1.5, 0.0))
    assert far[0] == pytest.approx(1.0) and far[1] == pytest.approx(0.0)  # capped at 1 m/s
    assert far[2] == pytest.approx(0.5)  # climb capped
    near = writer.command(np.array([3.9, 0.0, 1.5]), 0.0, (4.0, 0.0, 1.5, 0.0))
    assert near[0] == pytest.approx(0.08) and near[2] == pytest.approx(0.0)
    # The command is in the heading frame: facing north, a target east is to the right.
    side = writer.command(np.zeros(3), math.pi / 2, (0.5, 0.0, 0.0, math.pi / 2))
    assert side[0] == pytest.approx(0.0, abs=1e-12) and side[1] == pytest.approx(-0.4)
    turn = writer.command(np.zeros(3), 0.0, (0.0, 0.0, 0.0, math.pi))
    assert abs(turn[3]) == pytest.approx(0.8)  # the yaw rate is capped too


# -- simulators, worlds and the stack's parts --------------------------------------------------


def test_the_world_cache_writes_a_world_once_and_serves_given_ones(tmp_path: Path) -> None:
    cache = WorldCache(tmp_path / "worlds", None)
    scenario = make_scenario(3, OPEN)
    world = cache.world(scenario)
    manifest = json.loads((world / "world.json").read_text())
    assert manifest["renderer"] == GAZEBO_RENDERER and manifest["mission"]["seed"] == 3
    assert manifest["scene"]["obstacles_xy"] == scenario.obstacles_xy.tolist()
    stamp = (world / "world.json").stat().st_mtime_ns
    assert cache.world(scenario) == world and cache.written == 1  # reused, not rewritten
    assert (world / "world.json").stat().st_mtime_ns == stamp
    assert (
        json.loads((cache.base(scenario) / "world.json").read_text())["scene"]["obstacles_xy"] == []
    )
    assert not list((tmp_path / "worlds").glob(".*"))  # no staging directory is left
    given = WorldCache(tmp_path / "other", None, given={3: tmp_path / "mine"})
    assert given.world(scenario) == tmp_path / "mine" and given.written == 0


def test_a_process_cortex_holds_each_plan_for_its_deliberation_time(
    tiny_cfg: ModelConfig,
) -> None:
    def submitted_after(deliberation: Deliberation | None) -> float:
        cfg = StackConfig(model=tiny_cfg)
        clock = SystemMonotonicClock()
        stack = build_stack(cfg, MockQuadrotor(cfg.spec(), np.zeros((0, 2))), clock=clock)
        link = ProcessCortexLink(
            cortex_service(stack, instruction="fly to the waypoints"),
            clock.now_us,
            planner_path="brain_vpa.cortex.planner:mission_planner",
            planner_kwargs={"waypoints": [[4.0, 0.0, 1.5, 0.0]]},
            encoder_kwargs={"dim": stack.spec.d_text},
            deliberation=deliberation,
        )
        link.start()
        try:
            assert link.wait_heard(60.0)
            stack.ports.pose.publish(Pose(np.zeros(3), 0.0))
            start = time.monotonic()
            stack.ports.latent.publish((clock.now_us(), np.zeros(stack.spec.d_latent)))
            while link.service.stats.submitted == 0 and time.monotonic() - start < 20.0:
                time.sleep(0.01)
            assert link.service.stats.submitted == 1 and not link.errors
            return time.monotonic() - start
        finally:
            link.stop()

    # MockCortex's plan of one milestone is 40 tokens: 0.3 s + 40 / 40 s = 1.3 s.
    model = Deliberation(base_latency_us=300_000, default_passes_per_s=40.0)
    assert model.delay_us(40) == 1_300_000
    assert submitted_after(model) >= 1.29
    assert submitted_after(None) < 1.0  # control: submitted as soon as the worker answers
    denied = Deliberation(base_latency_us=0, default_passes_per_s=1.0)
    assert denied.delay_us(10) == 10_000_000


def test_skipped_decision_periods_count_as_missed_decisions(tiny_cfg: ModelConfig) -> None:
    cfg = StackConfig(model=tiny_cfg)
    models = seeded_models(cfg.spec(), cfg)
    clock = SystemMonotonicClock()
    obstacles = np.zeros((0, 2))
    warm = build_stack(cfg, MockQuadrotor(cfg.spec(), obstacles), clock=clock, models=models)
    warm.threaded().run(0.5)  # the models' first inferences
    stack = build_stack(cfg, MockQuadrotor(cfg.spec(), obstacles), clock=clock, models=models)
    inject_decision_stall(stack, at_decision=5, stall_us=300_000)
    runner = stack.threaded()
    runner.run(1.5)
    # 300 ms at 20 ms per decision: 14-15 periods skipped in one run (Eq. 36 counts them).
    assert runner.max_missed_run >= 13 and runner.missed_decisions >= runner.skipped_periods >= 13
    assert runner.reflex_stopped.is_set()
    control = build_stack(cfg, MockQuadrotor(cfg.spec(), obstacles), clock=clock, models=models)
    calm = control.threaded()
    calm.run(1.0)
    assert calm.max_missed_run < 13  # control: no stall, no long run


def test_a_chunk_arrives_when_it_is_published_on_a_wall_clock(tiny_cfg: ModelConfig) -> None:
    cfg = StackConfig(model=tiny_cfg)
    spec = cfg.spec()
    scenario = make_scenario(0)
    stack = mission_stack(
        cfg, mock_plant(spec, scenario), scenario, models=seeded_models(spec, cfg)
    )
    ages = DurationHistogram("chunk.age_us")
    stack.fast.record_chunk_ages(ages)
    runner = stack.lockstep()
    latency_us = cfg.chunk.latency_ticks * stack.schedule.delta_b_us
    runner.run(5 * stack.schedule.n_d)
    newest = stack.buses.x.window().newest
    assert newest is not None
    # Control: in lockstep the decision runs when its emulated latency has passed, so its time
    # is the chunk's arrival.
    assert newest.t_arrival_us - newest.chunk.t_cap_us == latency_us
    assert ages.max_us == latency_us
    # A wall-clock runner publishes the chunk after the decision's compute: the arrival (Eq.
    # 35's switching time) and the age (Eq. 36's) are read as it is published.
    compute_us = 7_000
    clock = stack.clock
    stack.fast.stamp_arrivals(lambda: clock.now_us() + compute_us)
    runner.run(5 * stack.schedule.n_d)
    newest = stack.buses.x.window().newest
    assert newest is not None
    assert newest.t_arrival_us - newest.chunk.t_cap_us == latency_us + compute_us
    assert ages.max_us == latency_us + compute_us
    stack.fast.stamp_arrivals(lambda: 0)  # a clock behind the decision never moves it back
    runner.run(stack.schedule.n_d)
    newest = stack.buses.x.window().newest
    assert newest is not None and newest.t_arrival_us - newest.chunk.t_cap_us == latency_us


def test_an_executor_gives_its_actuator_up_for_the_next_stack(tiny_cfg: ModelConfig) -> None:
    cfg = StackConfig(model=tiny_cfg)
    plant = MockQuadrotor(cfg.spec(), np.zeros((0, 2)))
    first = build_stack(cfg, plant)
    with pytest.raises(RuntimeError, match="one writer"):  # control: still claimed
        build_stack(cfg, plant)
    first.executor.release_actuator()
    second = build_stack(cfg, plant)
    assert isinstance(second.executor, Executor)
    second.executor.release_actuator()


def test_the_bridge_removes_or_creates_scenery_alone() -> None:
    gz_bridge = _bridge_module()
    args = argparse.Namespace(world="default", model="x500_0", hfov=1.5, near=0.4, far=8.0)
    node = _FakeNode()
    gz = _fake_gz(node)

    class Entity(SimpleNamespace):
        MODEL = 2

    gz.msgs.Entity = Entity
    bridge = gz_bridge.Bridge(args, gz_bridge.load_wire(), gz)
    assert bridge.handle({"op": "swap_scenery", "remove": "scenery", "sdf_filename": None}) == {
        "ok": True,
        "removed": True,
    }
    assert node.requests == ["/world/default/remove/blocking"]
    reply = bridge.handle({"op": "swap_scenery", "remove": None, "sdf_filename": "/w/model.sdf"})
    assert reply == {"ok": True, "removed": None, "created": True}
    assert node.requests[-1] == "/world/default/create/blocking" and len(node.requests) == 2
    reply = bridge.handle({"op": "swap_scenery", "sdf_filename": "/w/model.sdf"})  # both
    assert reply["ok"] and node.requests[-2:] == [
        "/world/default/remove/blocking",
        "/world/default/create/blocking",
    ]


def test_the_plant_options_fly_gazebos_renderer_and_refuse_mixtures() -> None:
    parser = argparse.ArgumentParser()
    add_plant_arguments(parser, plants=("mock", "px4_gazebo"))
    parser.add_argument("--renderer", type=int)
    args = parser.parse_args(
        ["--plant", "px4_gazebo", "--simulator", "fake", "--sim-instance", "2"]
    )
    changes = apply_plant_options(args, "mock", GazeboPlantConfig(), RENDERER_VERSION)
    assert changes["plant"] == "px4_gazebo" and changes["renderer"] == GAZEBO_RENDERER
    assert changes["gazebo"].simulator == "fake" and changes["gazebo"].instance == 2
    with pytest.raises(SystemExit):  # Gazebo's camera is renderer 3
        apply_plant_options(
            parser.parse_args(["--plant", "px4_gazebo", "--renderer", "2"]),
            "mock",
            GazeboPlantConfig(),
            RENDERER_VERSION,
        )
    with pytest.raises(SystemExit):  # the plant's options without the plant
        apply_plant_options(
            parser.parse_args(["--sim-instance", "1"]), "mock", GazeboPlantConfig(), 2
        )
    with pytest.raises(ValueError, match="renderer"):  # control: the mock cannot draw it
        EvalConfig(scenario=ScenarioConfig(renderer=GAZEBO_RENDERER))
    with pytest.raises(ValueError, match="renderer"):
        DaggerConfig(plant="px4_gazebo")
    assert EvalConfig(plant="px4_gazebo", scenario=OPEN).plant == "px4_gazebo"
    collect_parser = collect_dagger._parser()
    assert "px4_gazebo" in collect_parser.format_help()


def test_evaluations_fly_development_worlds_on_request(tmp_path: Path) -> None:
    out = tmp_path / "dev"
    args = ["--tiny", "--episodes", "1", "--arms", "A1.surprise", "--policy", "expert"]
    dev = ["--split", "dev", "--seed-base", "700000", "--out", str(out)]
    assert run_eval.main([*args, "--gate", "geometric", *dev]) == 0
    report = json.loads((out / "report.json").read_text())
    assert [e["seed"] for e in report["episodes"]] == [700_000]
    entry = report["arms"]["A1.surprise"]["goals"]["goal_entry_yaw_deg"]
    assert entry["n"] == int(report["episodes"][0]["goal_entry_yaw_deg"] is not None)
    # Control: without them an evaluation flies the test worlds.
    defaults = EvalConfig()
    assert scenario_seeds(1, split=defaults.split, base=defaults.seed_base) == [TEST_SEED_OFFSET]


def test_a_real_time_stack_answers_every_interrupt_and_needs_its_oracle(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    cfg = StackConfig(model=tiny_cfg)
    models = seeded_models(cfg.spec(), cfg)
    perception = GazeboPerception(spec, PerceptionConfig(source="gazebo", renderer=3))
    adapter = PX4SITLPlantAdapter(spec, perception)
    clock = SystemMonotonicClock()
    for options in (RuntimeOptions(cortex="clocked"), RuntimeOptions(goal="oracle")):
        with pytest.raises(ValueError):
            realtime_mission_stack(
                cfg, adapter, _world(), models=models, options=options, clock=clock
            )
    stack = realtime_mission_stack(
        cfg, adapter, _world(), models=models, options=RuntimeOptions(), clock=clock
    )
    assert isinstance(stack.cortex, ProcessCortexLink) and not stack.cortex.started
    stack.executor.release_actuator()


# -- missions in real time against the fake simulator ---------------------------------------------


@pytest.fixture(scope="module")
def collected(tmp_path_factory: pytest.TempPathFactory, tiny_cfg: ModelConfig) -> Path:
    """Two open worlds collected in real time through the collector's px4_gazebo path (the
    fake PX4 and camera bridge in a process of their own; the expert drives)."""
    root = tmp_path_factory.mktemp("realtime")
    cfg = DaggerConfig(
        episodes=2,
        plant="px4_gazebo",
        scenario=OPEN,
        mission=MissionConfig(duration_s=25.0, tail_s=0.4),
        gazebo=GazeboPlantConfig(simulator="fake", worlds=str(root / "worlds"), realtime=FLIGHT_GC),
    )
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        summary = collect(cfg, StackConfig(model=tiny_cfg), root / "data")
    finally:
        torch.set_num_threads(threads)
    assert len(summary.written) == 2 and not summary.skipped
    return root / "data"


def _sidecars(data: Path) -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted(data.glob("dagger-*.json"))]


def test_the_expert_completes_open_worlds_in_real_time(collected: Path) -> None:
    for sidecar in _sidecars(collected):
        assert sidecar["plant"] == "px4_gazebo" and sidecar["outcome"] == "success", sidecar
        real_time = sidecar["real_time"]
        assert math.isfinite(sidecar["completion_s"]) and sidecar["final_distance_m"] < 0.75
        assert not real_time["contact"] and not real_time["restarted"]
        assert real_time["min_clearance_m"] > 1.0  # scattered cylinders, never near
        assert real_time["simulator"]["simulator"] == "fake"
        timing = real_time["timing"]
        assert timing["decisions"] > 50 and 0.9 < timing["real_time_factor"] < 1.1
    assert dataset_renderer(sorted(collected.glob("*.npz"))) == GAZEBO_RENDERER
    # E0: the manifest says where the collection's models ran.
    (manifest,) = sorted(collected.glob("manifest-*.json"))
    assert json.loads(manifest.read_text())["inference"] == {"device": "cpu", "dtype": "float32"}


def test_the_hand_overs_between_missions_leave_no_command_gap(collected: Path) -> None:
    sidecars = _sidecars(collected)
    timeout_us = 100_000  # configs/sitl_px4.yaml: link.command_timeout_us
    for sidecar in sidecars:
        timing = sidecar["real_time"]["timing"]
        assert timing["handover_in_us"] is not None and timing["handover_out_us"] is not None
        assert 0 < timing["handover_in_us"] < timeout_us, timing["handover_in_us"]
        assert 0 < timing["handover_out_us"] < timeout_us, timing["handover_out_us"]
        assert timing["link_events"] == []  # the link never fell back to HOVER or LAND


def test_recorded_labels_are_the_experts_at_the_recorded_states(collected: Path) -> None:
    for path, sidecar in zip(
        sorted(collected.glob("dagger-*.npz")), _sidecars(collected), strict=True
    ):
        episode = Episode.load(path)
        scenario = Scenario.from_json(sidecar["scenario"])
        expert = PrivilegedExpert(scenario.obstacles_xy, scenario.obstacle_radius_m)
        assert episode.expert_action is not None and episode.pose is not None
        assert episode.waypoint is not None
        labelled = np.flatnonzero(np.abs(episode.expert_action).sum(axis=1) > 0)
        assert labelled.size > 50
        moved = 0
        for i in labelled:
            pose = np.asarray(episode.pose[i], dtype=np.float64)
            waypoint = np.asarray(episode.waypoint[i], dtype=np.float64)
            command = expert.command(Pose(pose[:3].copy(), float(pose[3])), waypoint)
            assert np.allclose(episode.expert_action[i], command, atol=2e-4), i
            # Control: the label of another state differs (the test sees the state).
            shifted = expert.command(
                Pose(pose[:3] + np.array([0.0, 0.5, 0.0]), float(pose[3])), waypoint
            )
            moved += int(not np.allclose(episode.expert_action[i], shifted, atol=2e-4))
        assert moved > labelled.size // 2
        # E14, D1: a decision with a milestone that flies (not held: no plan complete, no L4)
        # always has the expert's label; the zero label is left to the holds.
        with np.load(path) as raw:
            held = raw["x_hold"].astype(bool)
        unlabelled = np.setdiff1d(np.arange(len(episode)), labelled)
        has_goal = ~np.isnan(episode.waypoint).any(axis=1)
        assert np.all(held[unlabelled[has_goal[unlabelled]]]), unlabelled


def test_recorded_shards_train_stage1_and_stage2(collected: Path, tmp_path: Path) -> None:
    small = ["--tiny", "--max-steps", "1", "--batch-size", "8"]
    stage1, stage2 = tmp_path / "stage1", tmp_path / "stage2"
    assert train_stage1_jepa.main(["--data", str(collected), "--out", str(stage1), *small]) == 0
    first = json.loads((stage1 / "train.jsonl").read_text().splitlines()[0])
    assert math.isfinite(first["total"])
    arguments = ["--data", str(collected), "--stage1", str(stage1 / "models.pt")]
    assert train_stage2_flow.main([*arguments, "--out", str(stage2), *small]) == 0
    second = json.loads((stage2 / "train.jsonl").read_text().splitlines()[0])
    assert math.isfinite(second["total"]) and math.isfinite(second["flow"])
    payload = torch.load(stage2 / "models.pt", map_location="cpu", weights_only=True)
    assert checkpoint_renderer(payload) == GAZEBO_RENDERER  # the frames' renderer is recorded


@pytest.fixture(scope="module")
def stalled_and_abandoned(
    tiny_cfg: ModelConfig, tmp_path_factory: pytest.TempPathFactory
) -> dict[str, Any]:
    """One session on the fake simulator: a flight whose fast thread stalls 0.4 s once, then a
    flight after which the hold writer is not started (the control of the hand-over)."""
    cfg = StackConfig(model=tiny_cfg)
    spec = cfg.spec()
    models = seeded_models(spec, cfg)
    plant = GazeboPlantConfig(simulator="fake", realtime=FLIGHT_GC)
    worlds = WorldCache(tmp_path_factory.mktemp("worlds"), None)
    session = RealtimeSession(spec, plant, make_simulator(plant), worlds)
    options = RuntimeOptions(preconditions=True, precondition_radius_m=0.5)
    out: dict[str, Any] = {}
    threads = torch.get_num_threads()
    torch.set_num_threads(1)

    def build(scenario: Scenario, stall: bool) -> Any:
        def make() -> tuple[Any, RunRecorder]:
            stack = realtime_mission_stack(
                cfg, session.adapter, scenario, models=models, options=options, clock=session.clock
            )
            if stall:
                inject_decision_stall(stack, at_decision=100, stall_us=400_000)
            recorder = RunRecorder(spec, keep_views=False)
            recorder.attach(
                stack,
                expert=PrivilegedExpert(scenario.obstacles_xy, scenario.obstacle_radius_m),
                mixing=MixingConfig(beta=1.0),
                perturbation=PerturbationConfig(),
            )
            return stack, recorder

        return make

    try:
        scenario = make_scenario(11, OPEN)
        mission = MissionConfig(duration_s=25.0, tail_s=0.4)
        out["stalled"] = session.fly_mission(scenario, mission, build(scenario, True))
        # The control: the stack stops and nothing writes the commands any more.
        session.hold.start = lambda target: None  # type: ignore[method-assign]
        states: list[tuple[float, str, str]] = []
        stop = threading.Event()

        def watch() -> None:
            t0 = time.monotonic()
            while not stop.is_set():
                status = session.adapter.status
                key = (status.state.value, status.override.name)
                if not states or states[-1][1:] != key:
                    states.append((round(time.monotonic() - t0, 3), *key))
                time.sleep(0.01)

        scenario = make_scenario(12, OPEN)
        session.ensure_open(scenario)
        stack, recorder = build(scenario, False)()
        assert isinstance(stack.cortex, ProcessCortexLink)
        stack.cortex.start()
        session.prepare(scenario)
        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        flight = session.fly(
            stack, scenario, MissionConfig(duration_s=6.0, tail_s=0.4), recorder=recorder
        )
        deadline = time.monotonic() + 30.0
        while session.link.state is LinkState.ACTIVE and time.monotonic() < deadline:
            time.sleep(0.05)
        deadline = time.monotonic() + 30.0
        while session.link.state is not LinkState.LANDED and time.monotonic() < deadline:
            time.sleep(0.05)
        stop.set()
        watcher.join(2.0)
        out["abandoned"], out["states"] = flight, states
        out["final"] = session.link.state
    finally:
        session.close(land=False)
        torch.set_num_threads(threads)
    return out


def test_an_injected_stall_makes_a_flight_timing_invalid(
    stalled_and_abandoned: dict[str, Any],
) -> None:
    flight = stalled_and_abandoned["stalled"]
    assert not flight.valid
    assert any("consecutive missed decisions" in r for r in flight.reasons), flight.reasons
    assert flight.timing["max_missed_run"] >= 15  # 0.4 s at 20 ms per decision
    assert flight.result.outcome is Outcome.SUCCESS  # the vehicle flew on: only timing failed
    # Control: the session's next flight, without the stall, has no such run.
    assert stalled_and_abandoned["abandoned"].timing["max_missed_run"] < 15


def test_without_the_hold_writer_the_link_hovers_then_lands(
    stalled_and_abandoned: dict[str, Any],
) -> None:
    states = stalled_and_abandoned["states"]
    keys = [(state, override) for _, state, override in states]
    assert ("active", Fallback.HOVER.name) in keys, states  # commands stale: hover
    hover = next(t for t, s, o in states if (s, o) == ("active", Fallback.HOVER.name))
    landing = [t for t, s, _ in states if s in ("landing", "landed")]
    assert landing and landing[0] - hover >= 4.5, states  # command_loss_land_us: 5 s
    assert stalled_and_abandoned["final"] is LinkState.LANDED, states
