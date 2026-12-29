# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 14, phase D: the real-time behaviour of a flying process.

Units: histograms pooled over flights; the depth shadow's voxel memory in arrays against phase
B's dictionary; the shadow's rate; the interpreter's settings (the garbage collector's modes,
the switch interval, CPU affinity) applied and restored; the collector's pauses and the command
gaps they cover; the command-line options; the sweep's
summary (pooling, D1's repeatability, ``ell_max`` against Eq. (36) and Proposition 4).

Then two flights in real time against the fake PX4 and camera bridge: one with the collector in
``flight`` mode, a 1 ms switch interval, one reserved CPU and the shadow on every second frame,
in which the reflex thread stalls 80 ms once (by sleeping) and the fast thread forces one
collection; and a control flight with the defaults.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from test_m14_gazebo_camera import CAMERA, _FakeBridge

from brain_vpa.app import collect_dagger
from brain_vpa.app.gazebo_plant import add_plant_arguments, apply_plant_options
from brain_vpa.config import StackConfig
from brain_vpa.contracts import InterfaceSpec
from brain_vpa.contracts.clock import SystemMonotonicClock
from brain_vpa.contracts.timing import DurationHistogram, HistogramSnapshot, TimingRecorder
from brain_vpa.drivers.gz_camera import DepthShadow, GazeboCameraReceiver
from brain_vpa.embodiments.gazebo.camera import VoxelMemory
from brain_vpa.embodiments.px4.config import PerceptionConfig
from brain_vpa.embodiments.px4.perception import GazeboPerception
from brain_vpa.embodiments.rendering import GAZEBO_RENDERER
from brain_vpa.eval.expert import PrivilegedExpert
from brain_vpa.eval.missions import MissionConfig, seeded_models
from brain_vpa.eval.probe import MixingConfig, PerturbationConfig
from brain_vpa.eval.realtime import (
    POOLED_HISTOGRAMS,
    GazeboPlantConfig,
    RealtimeSession,
    WorldCache,
    long_gap_record,
    make_simulator,
    realtime_mission_stack,
)
from brain_vpa.eval.recorder import RunRecorder
from brain_vpa.eval.registry import RuntimeOptions
from brain_vpa.eval.scenarios import ScenarioConfig, make_scenario
from brain_vpa.eval.timing_sweep import ell_max_check, render, summarize
from brain_vpa.models import TINY_MODEL, ModelConfig
from brain_vpa.runtime import interpreter
from brain_vpa.runtime.interpreter import CpuLayout, GcMonitor, RealtimeSettings

OPEN = ScenarioConfig(renderer=GAZEBO_RENDERER, p_blocker=0.0)
CPUS = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []


# -- histograms pooled over flights ---------------------------------------------------------------
def test_pooled_histograms_equal_one_histogram_of_every_sample() -> None:
    rng = np.random.default_rng(14)
    flights = [rng.gamma(2.0, 4_000.0, size=int(rng.integers(50, 400))) for _ in range(7)]
    whole = DurationHistogram("chunk.age_us")
    parts = []
    for samples in flights:
        part = DurationHistogram("chunk.age_us")
        for value in samples.astype(np.int64).tolist():
            part.record(int(value))
            whole.record(int(value))
        sparse = json.loads(json.dumps(part.snapshot().sparse()))  # as a record keeps it
        parts.append(HistogramSnapshot.from_sparse("chunk.age_us", sparse))
    pooled = HistogramSnapshot.pooled("chunk.age_us", parts)
    assert pooled == whole.snapshot()
    for q in (0.5, 0.95, 0.99, 1.0):
        assert pooled.percentile_us(q) == whole.snapshot().percentile_us(q)
    # Controls: one flight alone has another 99th percentile; bins that do not add up are
    # refused.
    assert parts[0].percentile_us(0.99) != pooled.percentile_us(0.99)
    broken = parts[0].sparse()
    broken["count"] += 1
    with pytest.raises(ValueError, match="add up"):
        HistogramSnapshot.from_sparse("chunk.age_us", broken)


def test_a_snapshot_taken_while_its_writer_records_is_consistent_in_itself() -> None:
    histogram = DurationHistogram("link.command_gap_us")
    stop = threading.Event()

    def write() -> None:
        value = 0
        while not stop.is_set():
            value = (value * 1_103_515_245 + 12_345) % 2**31
            histogram.record(value % 300_000 - 1_000)  # some negative, many bins

    writer = threading.Thread(target=write)
    writer.start()
    try:
        previous = histogram.snapshot()
        for _ in range(3_000):
            snap = histogram.snapshot()
            assert snap.count == sum(snap.counts) + snap.negative + snap.overflow
            HistogramSnapshot.from_sparse(snap.name, snap.sparse())  # never refused
            assert snap.since(previous).count >= 0  # bins only grow
            previous = snap
    finally:
        stop.set()
        writer.join()
    assert previous.count > 1_000 and previous.negative > 0


# -- the depth shadow -------------------------------------------------------------------------------
class _DictVoxelMemory:
    """Phase B's voxel memory (a dictionary in insertion order), the reference."""

    def __init__(self, *, voxel_m: float, ttl_us: int, capacity: int) -> None:
        self.voxel_m, self.ttl_us, self.capacity = voxel_m, ttl_us, capacity
        self.seen: dict[tuple[int, ...], int] = {}
        self.evicted = 0

    def update(self, points: np.ndarray, t_us: int) -> np.ndarray:
        if points.shape[0]:
            keys = np.unique(np.floor(points / self.voxel_m).astype(np.int64), axis=0)
            for key in map(tuple, keys.tolist()):
                self.seen.pop(key, None)
                self.seen[key] = t_us
        horizon = t_us - self.ttl_us
        for key in [k for k, s in self.seen.items() if s < horizon]:
            del self.seen[key]
        excess = len(self.seen) - self.capacity
        if excess > 0:
            for key in list(self.seen)[:excess]:
                del self.seen[key]
            self.evicted += excess
        if not self.seen:
            return np.zeros((0, 3))
        return (np.array(list(self.seen), dtype=np.float64) + 0.5) * self.voxel_m


def test_the_array_voxel_memory_keeps_the_dictionarys_voxels_in_its_order() -> None:
    rng = np.random.default_rng(7)
    steps = 0
    for trial in range(12):
        kwargs = {
            "voxel_m": float(rng.choice([0.05, 0.1, 0.25])),
            "ttl_us": int(rng.integers(50_000, 400_000)),
            "capacity": int(rng.integers(40, 500)),
        }
        memory, reference = VoxelMemory(**kwargs), _DictVoxelMemory(**kwargs)
        t = 0
        for step in range(50):
            t += int(rng.integers(0, 40_000))
            n = int(rng.integers(0, 300))
            points = rng.normal(0.0, 3.0, size=3) + rng.normal(0.0, 1.0, size=(n, 3))
            memory.update(points, t)
            expected = reference.update(points, t)
            assert np.array_equal(memory.points(), expected), (trial, step)
            assert len(memory) == len(reference.seen) and memory.evicted == reference.evicted
            steps += 1
    assert steps == 600 and memory.out_of_range == 0
    # Control: one microsecond more of lifetime keeps a voxel the reference forgets.
    a = VoxelMemory(voxel_m=0.1, ttl_us=100_000, capacity=10)
    b = VoxelMemory(voxel_m=0.1, ttl_us=100_001, capacity=10)
    for memory in (a, b):
        memory.update(np.array([[0.05, 0.05, 1.0]]), 0)
        memory.update(np.array([[5.05, 0.05, 1.0]]), 100_001)
    assert len(a) == 1 and len(b) == 2
    # Points beyond the packed range, or not finite, are dropped and counted.
    c = VoxelMemory(voxel_m=0.1)
    c.update(np.array([[1e6, 0.0, 1.0], [np.nan, 0.0, 1.0], [1.0, 1.0, 1.0]]), 0)
    assert len(c) == 1 and c.out_of_range == 2


def test_the_shadow_takes_every_nth_frame_and_the_receiver_says_where_it_ran(
    spec: InterfaceSpec, tmp_path: Path
) -> None:
    for every in (3, 1):  # 1: the control, every frame
        clock = SystemMonotonicClock()
        path = str(tmp_path / f"camera-{every}.sock")
        bridge = _FakeBridge(path, clock)
        bridge.start()
        perception = GazeboPerception(
            spec, PerceptionConfig(source="gazebo", renderer=3, obstacles_xy=((3.0, 0.0),))
        )
        timing = TimingRecorder(enforce_ownership=False)
        shadow = DepthShadow(CAMERA, perception.clearance_m)
        started: list[str] = []
        receiver = GazeboCameraReceiver(
            path,
            perception,
            clock=clock,
            camera=CAMERA,
            timing=timing,
            pose_at=lambda t: (np.array([0.0, 0.0, 1.5]), np.array([1.0, 0.0, 0.0, 0.0])),
            shadow=shadow,
            shadow_every=every,
            on_start=lambda started=started: started.append(threading.current_thread().name),
        )
        receiver.start()
        try:
            assert receiver.wait_for_frames(20, 10.0), receiver.status()
            time.sleep(0.3)
        finally:
            bridge.done.set()
            receiver.stop()
        published = receiver.counts["frames_published"]
        assert shadow.frames == published // every, (every, shadow.frames, published)
        assert timing.report()["camera.shadow_us"]["n"] == shadow.frames
        assert started == ["gz-camera"]
    with pytest.raises(ValueError, match="shadow_every"):
        GazeboCameraReceiver(path, perception, clock=clock, camera=CAMERA, shadow_every=0)


# -- the interpreter's settings ---------------------------------------------------------------------
def test_settings_are_checked_and_the_layout_keeps_cpus_shared() -> None:
    for bad in (
        {"gc": "off"},
        {"switch_interval_us": 10},
        {"switch_interval_us": 200_000},
        {"affinity_reserve": -1},
        {"shadow_every": -1},
    ):
        with pytest.raises(ValueError):
            RealtimeSettings(**bad)  # type: ignore[arg-type]
    layout = CpuLayout.plan(range(8), 1)
    assert layout is not None and layout.reserved == (7,) and layout.shared == tuple(range(7))
    assert layout.shared_list == "0-6" and layout.writer_cpu(0) == layout.writer_cpu(3) == 7
    two = CpuLayout.plan([0, 1, 2, 3, 5, 6, 7], 2)
    assert two is not None and two.reserved == (6, 7) and two.shared_list == "0-3,5"
    assert [two.writer_cpu(i) for i in range(4)] == [6, 7, 6, 7]
    assert CpuLayout.plan(range(8), 0) is None  # control: no affinity
    with pytest.raises(ValueError, match="leaves none"):
        CpuLayout.plan(range(2), 2)


def test_the_collectors_modes_and_the_switch_interval_apply_and_restore() -> None:
    switch = sys.getswitchinterval()
    tuning = interpreter.acquire(RealtimeSettings(gc="flight", switch_interval_us=1_000))
    try:
        assert interpreter.current() is tuning
        assert math.isclose(sys.getswitchinterval(), 0.001)
        assert tuning.after_warm_up() and gc.get_freeze_count() > 0
        assert not tuning.after_warm_up()  # once
        with tuning.flight():
            assert not gc.isenabled()
        assert gc.isenabled()
        assert isinstance(tuning.collect(), int)
        with pytest.raises(RuntimeError, match="already"):
            interpreter.acquire(RealtimeSettings(gc="default"))
        assert interpreter.acquire(RealtimeSettings(gc="flight", switch_interval_us=1_000)) is (
            tuning
        )
        interpreter.release(tuning)  # the second user; the first still holds the settings
        assert math.isclose(sys.getswitchinterval(), 0.001)
    finally:
        interpreter.release(tuning)
    assert interpreter.current() is None and gc.get_freeze_count() == 0
    assert sys.getswitchinterval() == switch and tuning.monitor not in gc.callbacks
    # Control: the defaults freeze nothing, never turn the collector off, collect nothing.
    default = interpreter.acquire(RealtimeSettings())
    try:
        assert not default.after_warm_up() and gc.get_freeze_count() == 0
        with default.flight():
            assert gc.isenabled()
        assert default.collect() is None and sys.getswitchinterval() == switch
    finally:
        interpreter.release(default)


@pytest.mark.skipif(len(CPUS) < 2, reason="needs two CPUs")
def test_affinity_puts_the_command_writers_on_the_reserved_cpu() -> None:
    seen: dict[str, list[int]] = {}

    def run(tuning: interpreter.ProcessTuning, role: str) -> None:
        tuning.thread_started(role, slot=0)
        seen[role] = sorted(os.sched_getaffinity(0))

    tuning = interpreter.acquire(RealtimeSettings(affinity_reserve=1))
    try:
        assert tuning.layout is not None
        reserved, shared = list(tuning.layout.reserved), list(tuning.layout.shared)
        assert sorted(os.sched_getaffinity(0)) == shared  # the process's own threads
        for role in ("reflex", "io", "hold", "fast", "camera"):
            thread = threading.Thread(target=run, args=(tuning, role))
            thread.start()
            thread.join()
        assert seen["reflex"] == seen["io"] == seen["hold"] == reserved
        assert seen["fast"] == seen["camera"] == shared
        assert tuning.describe()["affinity"]["reflex"] == reserved
    finally:
        interpreter.release(tuning)
    assert sorted(os.sched_getaffinity(0)) == CPUS  # restored
    # Control: without affinity a writer keeps every CPU.
    tuning = interpreter.acquire(RealtimeSettings())
    try:
        thread = threading.Thread(target=run, args=(tuning, "reflex"))
        thread.start()
        thread.join()
        assert seen["reflex"] == CPUS
    finally:
        interpreter.release(tuning)


def test_collector_pauses_are_recorded_and_cover_their_command_gaps() -> None:
    monitor = GcMonitor()
    monitor.install()
    try:
        before = time.monotonic_ns()
        gc.collect(2)
        after = time.monotonic_ns()
    finally:
        monitor.uninstall()
    pauses = monitor.between(before, after)
    assert pauses and pauses[-1][2] == 2 and before <= pauses[-1][0] <= pauses[-1][1] <= after
    assert monitor.counts[2] >= 1 and monitor.between(after + 1, after + 2) == []
    tick = 10_000
    gaps = [(1_000_000, 1_060_000), (2_000_000, 2_090_000), (3_000_000, 3_015_000)]
    collector = [(1_005_000, 1_055_000, 2)]  # covers the first gap
    # Short young-generation pauses inside the second gap (the fast thread allocating while
    # the reflex thread slept): they do not make it the collector's (control).
    young = [(2_000_000 + 10_000 * k, 2_000_000 + 10_000 * k + 400, 0) for k in range(8)]
    record = long_gap_record(gaps, collector + young, t0_us=900_000, t1_us=3_100_000, tick_us=tick)
    assert record["n"] == 2 and record["gc"] == 1  # the 15 ms gap is under two ticks
    assert record["longest_at_s"] == 1.1
    assert record["list"] == [[0.1, 60.0, 50.0], [1.1, 90.0, 3.2]]
    outside = long_gap_record(gaps, collector, t0_us=2_500_000, t1_us=4_000_000, tick_us=tick)
    assert outside["n"] == 0 and outside["longest_at_s"] is None


# -- command-line options -------------------------------------------------------------------------
def test_the_interpreter_options_reach_the_plant_and_collect_sets_its_threads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    parser = argparse.ArgumentParser()
    add_plant_arguments(parser, plants=("mock", "px4_gazebo"))
    base = GazeboPlantConfig()
    args = parser.parse_args(
        [
            "--plant",
            "px4_gazebo",
            "--gc",
            "flight",
            "--switch-interval-us",
            "1000",
            "--affinity-reserve",
            "1",
            "--shadow-every",
            "0",
            "--shield-points",
            "known",  # without the shadow (J22)
        ]
    )
    changes = apply_plant_options(args, "mock", base, 2)
    assert changes["gazebo"].realtime == RealtimeSettings(
        gc="flight", switch_interval_us=1000, affinity_reserve=1, shadow_every=0
    )
    unchanged = apply_plant_options(parser.parse_args(["--plant", "px4_gazebo"]), "mock", base, 2)
    assert "gazebo" not in unchanged  # control: no option, no change
    with pytest.raises(SystemExit):  # an interpreter option without the plant
        apply_plant_options(parser.parse_args(["--gc", "freeze"]), "mock", base, 2)
    with pytest.raises(SystemExit, match="real-time settings"):
        apply_plant_options(
            parser.parse_args(["--plant", "px4_gazebo", "--switch-interval-us", "5"]),
            "mock",
            base,
            2,
        )
    threads = torch.get_num_threads()
    seen: list[int] = []

    def collect(*args: Any, **kwargs: Any) -> Any:
        seen.append(torch.get_num_threads())
        raise SystemExit(0)

    monkeypatch.setattr(collect_dagger, "collect", collect)
    try:
        for count in (1, 2):
            with pytest.raises(SystemExit):
                collect_dagger.main(["--out", str(tmp_path), "--tiny", "--threads", str(count)])
        assert seen == [1, 2]
        with pytest.raises(SystemExit, match="at least 1"):
            collect_dagger.main(["--out", str(tmp_path), "--threads", "0"])
    finally:
        torch.set_num_threads(threads)


# -- the sweep's summary --------------------------------------------------------------------------
def _record(rng: np.random.Generator, *, gap_ms: float, age_ms: float, seed: int) -> dict[str, Any]:
    histograms: dict[str, Any] = {}
    for name, centre in (
        ("link.command_gap_us", 10.0),
        ("chunk.age_us", age_ms),
        ("decision.compute_us", 9.0),
        ("reflex.period_us", 10.0),
    ):
        h = DurationHistogram(name)
        for value in rng.normal(centre, 1.0, size=200):
            h.record(max(1, round(value * 1e3)))
        if name == "link.command_gap_us":
            h.record(round(gap_ms * 1e3))
        histograms[name] = h.snapshot().sparse()
    return {
        "seed": seed,
        "timing": {
            "real_time_factor": 1.0,
            "decisions": 400,
            "max_missed_run": 1,
            "command_gap_us": {"max_us": round(gap_ms * 1e3)},
            "decision_compute_us": {"p99_us": 12_000},
            "chunk_age_us": {"p99_us": round(age_ms * 1e3) + 2_000},
            "late_chunks": 0,
            "chunks": 400,
            "ell_max_us": 45_000,
            "link_events": [],
            "dropped": 0,
            "histograms": histograms,
            "gc": {
                "mode": "default",
                "collections": [30, 3, 1],
                "pause_total_us": 9_000,
                "pause_max_us": 3_000,
                "pause_max_generation": 2,
                "frozen": 0,
                "after_flight_us": None,
            },
            "long_gaps": {"n": int(gap_ms >= 20), "gc": 0, "longest_at_s": 1.0, "list": []},
            "targets": {
                "setpoint_gap": gap_ms < 20,
                "decision_compute": True,
                "decision_age": True,
            },
        },
    }


def _cell(root: Path, name: str, outcomes: list[str], gaps: list[float], *, sims: int) -> None:
    rng = np.random.default_rng(len(name))
    directory = root / "cells" / name
    directory.mkdir(parents=True)
    episodes = []
    for k, (outcome, gap) in enumerate(zip(outcomes, gaps, strict=True)):
        record = _record(rng, gap_ms=gap, age_ms=20.0, seed=700_000 + k)
        episodes.append(
            {
                "seed": 700_000 + k,
                "plant": "px4_gazebo",
                "outcome": outcome,
                "timing_valid": True,
                "real_time": {"timing": record["timing"], "timing_reasons": []},
            }
        )
    (directory / "report.json").write_text(json.dumps({"episodes": episodes}))
    (directory / "cell.env").write_text(
        f"name={name}\nsims={sims}\ntool=eval\nargs=\nstarted=100\nfinished=160\nexit=0\n"
    )


def test_the_sweep_pools_its_cells_and_checks_ell_max(tmp_path: Path) -> None:
    _cell(tmp_path, "base-a", ["success"] * 4, [12.0, 25.0, 14.0, 13.0], sims=2)
    _cell(tmp_path, "base-b", ["success", "timeout", "success", "success"], [12.0] * 4, sims=2)
    (tmp_path / "cells.txt").write_text("base-a\nbase-b\n")
    tiny = StackConfig(model=ModelConfig(**TINY_MODEL))
    summary = summarize(tmp_path, stack=tiny)
    a, b = summary["cells"]
    assert a["flights"] == 4 and a["gap_below_two_ticks"] == 3 and b["gap_below_two_ticks"] == 4
    assert a["gap_max_ms"] == 25.0 and a["invalid_phase_c"] == 1 and a["invalid"] == 0
    assert 21.0 <= a["chunk_age_p99_ms"] <= 24.0 and a["s_per_flight"] == 15.0
    assert summary["repeatability"] == {"worlds": 4, "differ": 1, "seeds": [700_001]}
    text = render(summary)
    assert "base-a" in text and "1 of 4 worlds differ" in text and "Eq. 36 holds" in text
    # ell_max: rounded up to 5 ms; Eq. (36) in integer microseconds (H Delta 320 ms, T_d 20 ms,
    # w 10 ms, n_miss 3: ell_max at most 230 ms); a larger decision age lowers Proposition 4's
    # speed (control).
    check = ell_max_check(26_100)
    assert check["ell_max_us"] == 30_000 and check["eq36_bound_us"] == 230_000
    assert check["n_miss_tolerated"] == (320_000 - 30_000 - 10_000) // 20_000 - 1 == 13
    assert ell_max_check(231_000)["eq36_holds"] is False
    slower = ell_max_check(80_000)["v_max_mps"]["x500"]
    assert all(
        s < f for s, f in zip(slower.values(), check["v_max_mps"]["x500"].values(), strict=True)
    )


# -- in real time on the fake simulator ---------------------------------------------------------------
def _ballast_for(target_s: float) -> list[list[int]]:
    """Objects the collector must walk for a full collection of about ``target_s``."""
    ballast: list[list[int]] = [[] for _ in range(200_000)]
    started = time.perf_counter()
    gc.collect()
    elapsed = max(1e-4, time.perf_counter() - started)
    wanted = min(4_000_000, int(len(ballast) * target_s / elapsed))
    ballast.extend([] for _ in range(max(0, wanted - len(ballast))))
    return ballast


@pytest.fixture(scope="module")
def tuned_and_default(
    tiny_cfg: ModelConfig, tmp_path_factory: pytest.TempPathFactory
) -> dict[str, Any]:
    """Two missions on the fake simulator: one tuned (collector in flight mode, 1 ms switch
    interval, one reserved CPU if there are two, shadow on every second frame) with an 80 ms
    reflex stall and a forced collection; one with the defaults (the control)."""
    cfg = StackConfig(model=tiny_cfg)
    spec = cfg.spec()
    models = seeded_models(spec, cfg)
    worlds = WorldCache(tmp_path_factory.mktemp("worlds"), None)
    options = RuntimeOptions(preconditions=True, precondition_radius_m=0.5)
    reserve = 1 if len(CPUS) >= 2 else 0
    out: dict[str, Any] = {"reserve": reserve}
    threads = torch.get_num_threads()
    torch.set_num_threads(1)

    def fly(settings: RealtimeSettings, seed: int, *, faults: bool) -> Any:
        plant = GazeboPlantConfig(simulator="fake", realtime=settings)
        session = RealtimeSession(spec, plant, make_simulator(plant), worlds)
        scenario = make_scenario(seed, OPEN)
        ballast: list[Any] = []

        def build() -> tuple[Any, RunRecorder]:
            stack = realtime_mission_stack(
                cfg, session.adapter, scenario, models=models, options=options, clock=session.clock
            )
            if faults:
                ballast.append(_ballast_for(0.05))  # after the freeze: the collector walks it
                tick = stack.reflex.tick
                decide = stack.fast.decide
                ticks, decisions = [0], [0]

                def stalled_tick(*args: Any, **kwargs: Any) -> Any:
                    ticks[0] += 1
                    if ticks[0] == 100:  # 1 s in
                        time.sleep(0.08)  # the reflex thread alone; the lock is released
                    return tick(*args, **kwargs)

                def collecting_decide(*args: Any, **kwargs: Any) -> Any:
                    decisions[0] += 1
                    if decisions[0] == 100:  # 2 s in, or later when decisions are missed
                        out["forced_at_decision"] = decisions[0]
                        gc.collect()  # every thread waits for it
                    return decide(*args, **kwargs)

                stack.reflex.tick = stalled_tick  # type: ignore[method-assign]
                stack.fast.decide = collecting_decide  # type: ignore[method-assign]
            recorder = RunRecorder(spec, keep_views=False)
            recorder.attach(
                stack,
                expert=PrivilegedExpert(scenario.obstacles_xy, scenario.obstacle_radius_m),
                mixing=MixingConfig(beta=1.0),
                perturbation=PerturbationConfig(),
            )
            return stack, recorder

        try:
            flight = session.fly_mission(
                scenario, MissionConfig(duration_s=25.0, tail_s=0.4), build
            )
        finally:
            session.close(land=False)
            ballast.clear()
        return flight

    try:
        out["tuned"] = fly(
            RealtimeSettings(
                gc="flight", switch_interval_us=1_000, affinity_reserve=reserve, shadow_every=2
            ),
            21,
            faults=True,
        )
        out["default"] = fly(RealtimeSettings(), 22, faults=False)
    finally:
        torch.set_num_threads(threads)
    return out


def test_the_tuned_process_flies_with_its_settings(tuned_and_default: dict[str, Any]) -> None:
    flight = tuned_and_default["tuned"]
    timing = flight.timing
    process = timing["process"]
    assert process["gc"] == "flight" and process["switch_interval_in_effect_us"] == 1_000
    assert process["shadow_every"] == 2 and process["torch_threads"] == 1
    affinity = process["affinity"]
    assert {"reflex", "fast", "slow", "io", "camera", "hold"} <= set(affinity)
    if tuned_and_default["reserve"]:
        reserved, shared = process["cpus"]["reserved"], process["cpus"]["shared"]
        assert affinity["reflex"] == affinity["io"] == affinity["hold"] == reserved
        assert affinity["fast"] == affinity["slow"] == affinity["camera"] == shared
    # E0: no other thread on the reserved CPU, and where the models ran.
    assert process["strays"] == []
    assert process["inference"] == {"device": "cpu", "dtype": "float32"}
    # No automatic collection while the stack flew: the only one is the forced one; the
    # flight's garbage is collected after it.
    gc_record = timing["gc"]
    assert gc_record["mode"] == "flight" and gc_record["frozen"] > 0
    assert gc_record["collections"][0] == 0 and gc_record["collections"][2] >= 1
    assert gc_record["after_flight_us"] is not None
    # The depth shadow took every second frame.
    frames = timing["camera_latency_us"]["n"]
    assert 0.35 * frames <= timing["camera_shadow_us"]["n"] <= 0.65 * frames
    assert set(POOLED_HISTOGRAMS) <= set(timing["histograms"])
    assert set(timing["targets"]) == {"setpoint_gap", "decision_compute", "decision_age"}
    # A chunk's age runs to its publication: the observation's age plus the decision's compute
    # up to then.
    published = timing["histograms"]["chunk.age_us"]
    observed = timing["histograms"]["decision.observation_age_us"]
    assert published["count"] == observed["count"] > 0
    assert published["total_us"] - observed["total_us"] >= 200 * published["count"]
    assert timing["load"]["process_cores"] > 0.0 and timing["load"]["rss_mb"]["end"] > 0.0


def test_a_reflex_stall_shows_in_its_period_and_a_collection_is_named(
    tuned_and_default: dict[str, Any],
) -> None:
    timing = tuned_and_default["tuned"].timing
    assert tuned_and_default.get("forced_at_decision") == 100, timing["decisions"]
    # The 80 ms sleep: the reflex period and the skipped ticks show it, the lateness cannot
    # (it is measured from the newest tick due).
    assert timing["reflex_period_us"]["max_us"] >= 80_000
    assert timing["skipped_ticks"] >= 7
    assert timing["max_reflex_lateness_us"] < 10_000
    gaps = timing["long_gaps"]["list"]
    stall = [g for g in gaps if g[1] >= 75.0 and 2 * g[2] < g[1] - 10.0]
    assert stall, gaps  # the sleep: a long gap the collector does not cover
    assert timing["long_gaps"]["gc"] >= 1, gaps  # the forced collection: one it covers
    covered = [g for g in gaps if 2 * g[2] >= g[1] - 10.0]
    assert covered and all(g[2] >= 10.0 for g in covered), gaps


def test_the_default_process_collects_while_flying_control(
    tuned_and_default: dict[str, Any],
) -> None:
    timing = tuned_and_default["default"].timing
    process = timing["process"]
    assert process["gc"] == "default" and process["cpus"] is None
    assert process["strays"] == []  # no reserved CPU, nothing to stray onto
    assert process["affinity"]["reflex"] == CPUS or not CPUS  # every CPU: no affinity
    assert timing["gc"]["collections"][0] > 0  # the young generation, while flying
    assert timing["gc"]["after_flight_us"] is None and timing["gc"]["frozen"] == 0
    frames = timing["camera_latency_us"]["n"]
    assert timing["camera_shadow_us"]["n"] >= 0.9 * frames
    assert tuned_and_default["default"].result.outcome.value == "success"
    assert interpreter.current() is None  # the sessions gave their settings back
