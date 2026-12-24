# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 14, phase B: Gazebo frames in the stack.

Views and depth points of the pinhole camera, the voxel memory, the simulation clock, the
capture-time pairing of poses, the receiver against a fake bridge, the new-frame rule of the
threaded runner, and the bridge's own logic with a stand-in for Gazebo's bindings.
"""

from __future__ import annotations

import math
import os
import socket
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from brain_vpa.app.assembly import build_stack
from brain_vpa.config import StackConfig
from brain_vpa.contracts import InterfaceSpec
from brain_vpa.contracts.clock import SystemMonotonicClock
from brain_vpa.contracts.timing import TimingRecorder
from brain_vpa.contracts.world import Observation
from brain_vpa.drivers.gz_camera import DepthShadow, GazeboCameraReceiver
from brain_vpa.embodiments.gazebo import wire
from brain_vpa.embodiments.gazebo.camera import (
    CameraFrame,
    PinholeCamera,
    SimClockTrack,
    VoxelMemory,
    depth_points,
    frame_views,
    horizontal_clearance,
    quaternion_matrix,
    remove_ground,
    synthetic_depth,
)
from brain_vpa.embodiments.px4.adapter import PX4SITLPlantAdapter, telemetry_at
from brain_vpa.embodiments.px4.config import PerceptionConfig
from brain_vpa.embodiments.px4.perception import GazeboPerception
from brain_vpa.embodiments.px4.ports import Px4Telemetry
from brain_vpa.embodiments.quadrotor import MockQuadrotor
from brain_vpa.embodiments.rendering import surface_points
from brain_vpa.models import ModelConfig
from brain_vpa.verification.source_scan import fast_path_files, scan_fast_path

REPO = Path(__file__).resolve().parents[1]
CAMERA = PinholeCamera(160, 128, 1.5, 0.4, 8.0)
LEVEL = np.eye(3)


def _yaw_matrix(yaw: float) -> np.ndarray:
    return quaternion_matrix((math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)))


# -- views and points --------------------------------------------------------------------------


def test_views_hold_colour_and_range_from_planar_depth() -> None:
    rgb = np.zeros((128, 160, 3), dtype=np.uint8)
    rgb[..., 0], rgb[..., 1], rgb[..., 2] = 255, 51, 0
    depth = np.full((128, 160), 4.0, dtype=np.float32)
    depth[0, 0], depth[0, 1], depth[0, 2] = np.inf, -np.inf, np.nan
    views = frame_views(CAMERA, rgb, depth, n_views=2)
    assert views.shape == (2, 4, 128, 160) and views.dtype == np.float32
    assert np.allclose(views[0, :3, 5, 5], [1.0, 0.2, 0.0])
    ray = CAMERA.ray_length()
    assert views[0, 3, 64, 80] == pytest.approx(4.0 * ray[64, 80] / 8.0, rel=1e-6)
    assert views[0, 3, 127, 159] == pytest.approx(4.0 * ray[127, 159] / 8.0, rel=1e-6)
    assert ray[127, 159] > 1.3 and ray[64, 80] < 1.0001  # the corners' rays are long
    assert tuple(views[0, 3, 0, :3]) == (1.0, 0.0, 1.0)  # beyond far, nearer than near, no return
    assert np.array_equal(views[0], views[1])


def test_depth_points_reproduce_the_known_clearance_within_a_voxel() -> None:
    obstacles = np.array([[3.0, 0.4], [2.2, -1.6], [5.5, 2.0]])
    for k, (x, y, yaw) in enumerate(((0.0, 0.0, 0.0), (0.5, 0.3, 0.2), (1.0, -0.5, -0.3))):
        position = np.array([x, y, 1.5])
        rotation = _yaw_matrix(yaw)
        depth = synthetic_depth(CAMERA, position, rotation, obstacles, radius_m=0.3)
        points = remove_ground(depth_points(CAMERA, depth, position, rotation))
        assert points.shape[0] > 200 and points[:, 2].min() > -0.23 + 0.15  # no ground returns
        axis = np.min(np.linalg.norm(points[:, None, :2] - obstacles[None], axis=2), axis=1)
        assert np.allclose(axis, 0.3, atol=1e-6)  # every point lies on a cylinder's surface
        known = surface_points(position, obstacles, radius_m=0.3, depth_range_m=8.0)
        bearing = np.arctan2(known[:, 1] - position[1], known[:, 0] - position[0])
        in_view = known[np.abs(np.remainder(bearing - yaw + math.pi, 2 * math.pi) - math.pi) < 0.7]
        truth = horizontal_clearance(in_view, position)
        memory = VoxelMemory(voxel_m=0.1)
        memory.update(points, 1_000 * k)
        assert abs(horizontal_clearance(memory.points(), position) - truth) <= 0.1
        # Control: the wrong intrinsics put the points elsewhere.
        wrong = PinholeCamera(160, 128, 1.2, 0.4, 8.0)
        bad = remove_ground(depth_points(wrong, depth, position, rotation))
        bad_axis = np.min(np.linalg.norm(bad[:, None, :2] - obstacles[None], axis=2), axis=1)
        assert np.percentile(np.abs(bad_axis - 0.3), 90) > 0.1


def test_the_camera_axes_follow_the_attitude() -> None:
    position = np.array([0.0, 0.0, 1.5])
    pitch_down = quaternion_matrix((math.cos(0.15), 0.0, math.sin(0.15), 0.0))  # +y: nose down
    depth = synthetic_depth(CAMERA, position, pitch_down, np.zeros((0, 2)), radius_m=0.3)
    points = depth_points(CAMERA, depth, position, pitch_down)
    assert points.shape[0] > 1000 and np.allclose(points[:, 2], -0.23, atol=1e-6)  # the ground
    assert points[:, 0].min() > 0.0  # ahead of the camera
    level = synthetic_depth(CAMERA, position, LEVEL, np.zeros((0, 2)), radius_m=0.3)
    assert np.isfinite(depth).sum() > np.isfinite(level).sum()  # nose down sees more ground


def test_voxel_memory_forgets_and_stays_bounded() -> None:
    memory = VoxelMemory(voxel_m=0.5, ttl_us=1_000, capacity=3)
    memory.update(np.array([[0.1, 0.1, 0.1], [0.2, 0.2, 0.2], [1.1, 0.1, 0.1]]), 0)
    assert len(memory) == 2 and np.allclose(sorted(memory.points()[:, 0]), [0.25, 1.25])
    memory.update(np.array([[2.1, 0.1, 0.1], [3.1, 0.1, 0.1]]), 500)
    assert len(memory) == 3 and memory.evicted == 1  # the oldest went first
    memory.update(np.zeros((0, 3)), 1_600)
    assert len(memory) == 0  # all older than the time to live


# -- the simulation clock ----------------------------------------------------------------------


def test_sim_clock_track_follows_a_changing_rate_and_ignores_late_messages() -> None:
    rng = np.random.default_rng(5)
    track = SimClockTrack(window_us=100_000)
    sims, truth = [], []
    local = 1_000_000.0
    for k in range(2_000):  # 8 s of a 250 Hz clock; the real-time factor falls from 1 to 0.4
        sim = 4_000 * k
        rtf = 1.0 if k < 1_000 else 0.4
        local += 4_000 / rtf
        delay = 100 + (rng.exponential(300) if rng.random() < 0.9 else 20_000)  # some very late
        track.add(sim, round(local + delay))
        sims.append(sim)
        truth.append(local + 100)
    errors = [
        abs(track.to_local_us(s) - t) for s, t in zip(sims[50:-50], truth[50:-50], strict=True)
    ]  # type: ignore[operator]
    assert max(errors) < 1_500
    assert track.rate() == pytest.approx(0.4, rel=0.02)
    assert track.to_local_us(-1) is None and track.to_local_us(sims[-1] + 1) is None
    # Control: one line through all pairs misses the change by tens of milliseconds.
    slope, offset = np.polyfit(sims, truth, 1)
    assert max(abs(slope * s + offset - t) for s, t in zip(sims, truth, strict=True)) > 50_000


# -- capture-time pairing ----------------------------------------------------------------------


def _sample(t_us: int, rx_us: int, *, speed: float = 2.0, yaw: float = 0.0) -> Px4Telemetry:
    q = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
    return Px4Telemetry(
        rx_us=rx_us,
        position_enu=(speed * t_us / 1e6, 0.0, 1.5),
        velocity_enu=(speed, 0.0, 0.0),
        attitude=q,
        yaw_enu=yaw,
        yaw_rate_enu=0.0,
        px4_time_us=t_us,
    )


def _history(
    n: int = 64, *, start: int = 1_000_000, latency: int = 2_000
) -> tuple[Px4Telemetry, ...]:
    rng = np.random.default_rng(9)
    out = []
    for k in range(n):
        t = start + 10_000 * k
        late = int(rng.exponential(1_500)) + (15_000 if k % 9 == 4 else 0)
        out.append(_sample(t, t + latency + late))
    return tuple(out)


def test_telemetry_at_interpolates_on_the_arrival_envelope() -> None:
    history = _history()
    # A state that existed at PX4 time T reached the stack at T + 2 ms at the earliest.
    for state_t in (1_200_000, 1_234_567, 1_500_005):
        found, how = telemetry_at(history, state_t + 2_000)
        assert how == "interpolated" and found is not None
        assert found.position_enu[0] == pytest.approx(2.0 * state_t / 1e6, abs=2e-4)
    newest, how = telemetry_at(history, 99_000_000)
    assert how == "after_newest" and newest is history[-1]
    oldest, how = telemetry_at(history, 0)
    assert how == "before_history" and oldest is history[0]
    assert telemetry_at((), 5) == (None, "no_telemetry")
    # PX4 restarted: samples before the jump back are not used.
    restarted = history[:10] + tuple(
        _sample(5_000 + 10_000 * k, 3_000_000 + 10_000 * k) for k in range(5)
    )
    found, _ = telemetry_at(restarted, 2_000_000)
    assert found is not None and found.px4_time_us < 10_000
    # The yaw interpolates across +-pi, the attitude along the shorter arc.
    a, b = _sample(0, 0, yaw=math.pi - 0.1), _sample(10_000, 10_000, yaw=-math.pi + 0.1)
    assert sum(x * y for x, y in zip(a.attitude, b.attitude, strict=True)) < 0.0
    mid, _ = telemetry_at((a, b), 5_000)
    assert mid is not None and abs(abs(mid.yaw_enu) - math.pi) < 1e-9
    assert abs(mid.attitude[3]) == pytest.approx(1.0, abs=1e-9)


def _gazebo_adapter(spec: InterfaceSpec) -> tuple[PX4SITLPlantAdapter, GazeboPerception]:
    perception = GazeboPerception(
        spec, PerceptionConfig(source="gazebo", renderer=3), enforce_ownership=False
    )
    return PX4SITLPlantAdapter(spec, perception, enforce_ownership=False), perception


def test_observe_pairs_each_frame_with_the_pose_at_its_capture_time(spec: InterfaceSpec) -> None:
    adapter, perception = _gazebo_adapter(spec)
    blank = adapter.observe(5)
    assert blank.t_cap_us == 0 and not blank.views.any()  # no frame yet: never decided on
    history = _history()
    adapter.ports.history.publish(history)
    adapter.ports.telemetry.publish(history[-1])
    views = np.full((spec.n_views, *spec.obs_shape), 0.5, dtype=np.float32)
    state_t = 1_400_000
    perception.frames.publish(
        CameraFrame(state_t + 2_000, 7, 1, views, np.zeros((128, 160), np.float32))
    )
    obs = adapter.observe(history[-1].rx_us)
    assert obs.t_cap_us == state_t + 2_000 and obs.views is views
    assert obs.pose.position_m[0] == pytest.approx(2.0 * state_t / 1e6, abs=2e-4)
    assert obs.state[0] == pytest.approx(2.0)  # body velocity of that sample
    assert adapter.pairings["interpolated"] == 1
    # Control: the newest pose is off by the speed times the frame's age.
    newest = history[-1].position_enu[0]
    assert newest - obs.pose.position_m[0] == pytest.approx(
        2.0 * (history[-1].px4_time_us - state_t) / 1e6, abs=2e-4
    )
    assert newest - obs.pose.position_m[0] > 0.4


# -- the receiver against a fake bridge ----------------------------------------------------------


class _FakeBridge:
    """A Unix-socket server that speaks the wire format: clock, frames and poses at a simulated
    50 Hz, one corrupt packet, and replies to requests."""

    def __init__(self, path: str, clock: SystemMonotonicClock, *, frames: int = 30) -> None:
        self.path, self.clock, self.frames = path, clock, frames
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(path)
        self.server.listen(1)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.sent: list[tuple[int, int]] = []  # (sim_us, mono_ns at "render")
        self.requests: list[dict[str, Any]] = []
        self.done = threading.Event()

    def start(self) -> None:
        self.thread.start()

    def _run(self) -> None:
        conn, _ = self.server.accept()
        conn.sendall(wire.encode_json(wire.Kind.HELLO, {"model": "x500_0"}, seq=1))
        rng = np.random.default_rng(2)
        rgb = rng.integers(0, 256, size=(128, 160, 3), dtype=np.uint8).tobytes()
        depth = np.full((128, 160), 3.0, dtype="<f4").tobytes()
        sim = 0
        for k in range(self.frames * 5):
            sim += 4_000
            now = time.monotonic_ns()
            conn.sendall(wire.encode(wire.Kind.CLOCK, b"", seq=k, sim_us=sim, mono_ns=now))
            if k % 5 == 4:
                if k == 24:  # one corrupt frame
                    bad = bytearray(
                        wire.encode_frame(
                            rgb,
                            depth,
                            width=160,
                            height=128,
                            hfov_rad=1.5,
                            near_m=0.4,
                            far_m=8.0,
                            seq=k,
                            sim_us=sim,
                            mono_ns=now,
                        )
                    )
                    bad[100] ^= 0xFF
                    conn.sendall(bytes(bad))
                else:
                    self.sent.append((sim, now))
                    conn.sendall(
                        wire.encode_frame(
                            rgb,
                            depth,
                            width=160,
                            height=128,
                            hfov_rad=1.5,
                            near_m=0.4,
                            far_m=8.0,
                            seq=k,
                            sim_us=sim,
                            mono_ns=now + 3_000_000,
                        )
                    )
                conn.sendall(
                    wire.encode_pose(
                        (sim / 1e6, 0.0, 0.24), (1.0, 0.0, 0.0, 0.0), seq=k, sim_us=sim, mono_ns=now
                    )
                )
            time.sleep(0.004)
        conn.settimeout(2.0)
        decoder = wire.StreamDecoder()
        try:
            while not self.done.is_set():
                data = conn.recv(65536)
                if not data:
                    break
                for packet in decoder.feed(data):
                    message = wire.decode_json(packet.payload)
                    self.requests.append(message)
                    conn.sendall(
                        wire.encode_json(
                            wire.Kind.REPLY,
                            {"id": message["id"], "ok": True, "op": message["op"]},
                            seq=message["id"],
                        )
                    )
        except OSError:
            pass
        conn.close()


def test_receiver_publishes_frames_at_their_capture_time(
    spec: InterfaceSpec, tmp_path: Path
) -> None:
    clock = SystemMonotonicClock()
    path = str(tmp_path / "camera.sock")
    bridge = _FakeBridge(path, clock)
    bridge.start()
    perception = GazeboPerception(
        spec, PerceptionConfig(source="gazebo", renderer=3, obstacles_xy=((3.0, 0.0),))
    )
    timing = TimingRecorder(enforce_ownership=False)
    shadow = DepthShadow(CAMERA, perception.clearance_m)
    receiver = GazeboCameraReceiver(
        path,
        perception,
        clock=clock,
        camera=CAMERA,
        timing=timing,
        pose_at=lambda t: (np.array([0.0, 0.0, 1.5]), np.array([1.0, 0.0, 0.0, 0.0])),
        shadow=shadow,
    )
    receiver.start()
    try:
        assert receiver.wait_for_frames(20, 10.0), receiver.status()
        reply = receiver.request("stats", timeout_s=2.0)
        assert reply["ok"] and reply["op"] == "stats" and bridge.requests[-1]["op"] == "stats"
    finally:
        bridge.done.set()
        receiver.stop()
    status = receiver.status()
    assert status["corrupt_packets"] == 1 and status["protocol_errors"] == 0
    assert status["frames_published"] + status["frames_before_clock"] == len(bridge.sent)
    frame = perception.frames.read()
    assert frame is not None and frame.views.shape == (spec.n_views, *spec.obs_shape)
    _, mono_ns = next(item for item in bridge.sent if item[0] == frame.sim_us)
    # The capture time is when the simulation was at the frame's time (its clock message),
    # not when the frame arrived (3 ms later here).
    assert abs(frame.t_cap_us - (mono_ns - clock.origin_ns) // 1000) <= 1
    assert receiver.hello == {"model": "x500_0"} and len(receiver.truth) > 10
    report = timing.report()
    assert report["camera.transport_us"]["n"] > 10
    assert shadow.frames > 10 and perception.depth_points.read().shape[1] == 3


def test_the_receiver_reconnects_after_a_lost_framing(spec: InterfaceSpec, tmp_path: Path) -> None:
    path = str(tmp_path / "c.sock")
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(path)
    server.listen(2)
    perception = GazeboPerception(spec, PerceptionConfig(source="gazebo", renderer=3))
    receiver = GazeboCameraReceiver(
        path, perception, clock=SystemMonotonicClock(), camera=CAMERA, reconnect_s=0.05
    )
    receiver.start()
    try:
        first, _ = server.accept()
        first.sendall(b"garbage that is no packet header at all")
        server.settimeout(5.0)
        second, _ = server.accept()  # it came back
        assert receiver.status()["protocol_errors"] == 1
        second.close()
        first.close()
    finally:
        receiver.stop()
        server.close()
    assert receiver.request("ping")["ok"] is False  # not connected: an error, no wait


# -- the new-frame rule --------------------------------------------------------------------------


class _FrozenCamera:
    """The mock plant, whose observations stop advancing after ``fresh`` of them."""

    def __init__(self, plant: MockQuadrotor, fresh: int) -> None:
        self._plant, self._fresh, self.calls = plant, fresh, 0
        self._last: Observation | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._plant, name)

    def observe(self, now_us: int) -> Observation:
        self.calls += 1
        if self._last is None or self.calls <= self._fresh:
            self._last = self._plant.observe(now_us)
        return self._last


@pytest.mark.parametrize("fresh", [10**9, 5])
def test_the_threaded_runner_decides_only_on_a_new_observation(
    tiny_cfg: ModelConfig, fresh: int
) -> None:
    cfg = StackConfig(model=tiny_cfg)
    plant = _FrozenCamera(MockQuadrotor(cfg.spec(), np.zeros((0, 2))), fresh)
    stack = build_stack(cfg, plant, clock=SystemMonotonicClock())  # type: ignore[arg-type]
    runner = stack.threaded()
    runner.run(1.5)
    periods = runner.decisions + runner.missed_decisions
    assert periods >= 15
    if fresh == 5:
        assert runner.decisions == 5 and runner.missed_decisions == periods - 5
    else:  # control: a camera that keeps capturing misses a period only by an overrun
        assert runner.missed_decisions == runner.skipped_periods


# -- the bridge's own logic (Gazebo's bindings stood in for) -------------------------------------


def _bridge_module() -> Any:
    sys.path.insert(0, str(REPO / "scripts"))
    try:
        import gz_bridge  # type: ignore[import-not-found]
    finally:
        sys.path.pop(0)
    return gz_bridge


def _image(stamp_us: int, kind: str, *, width: int = 4, height: int = 3) -> SimpleNamespace:
    size = width * height * (3 if kind == "rgb" else 4)
    return SimpleNamespace(
        header=SimpleNamespace(
            stamp=SimpleNamespace(sec=stamp_us // 1_000_000, nsec=(stamp_us % 1_000_000) * 1000)
        ),
        width=width,
        height=height,
        pixel_format_type=3 if kind == "rgb" else 13,
        data=bytes(size),
    )


class _FakeNode:
    def __init__(self, bridge: Any = None) -> None:
        self.bridge, self.requests, self.published = bridge, [], []
        self.subscribed: set[str] = set()

    def subscribe(self, kind: Any, topic: str, callback: Any) -> bool:
        self.subscribed.add(topic)
        return True

    def unsubscribe(self, topic: str) -> None:
        self.subscribed.discard(topic)

    def advertise(self, topic: str, kind: Any) -> Any:
        node = self

        class Publisher:
            def publish(self, msg: Any) -> None:
                node.published.append(topic)
                if node.bridge is not None:  # the probe renders on the trigger
                    which = "rgb" if "rgb" in topic else "depth"
                    getattr(node.bridge, f"on_probe_{which}")(_image(9_000_000, which))

        return Publisher()

    def request(
        self, service: str, request: Any, req_type: Any, rep_type: Any, timeout: int
    ) -> tuple[bool, Any]:
        self.requests.append(service)
        return True, SimpleNamespace(data=True)


def _fake_gz(node: _FakeNode) -> Any:
    class Msg(SimpleNamespace):
        def __init__(self) -> None:
            super().__init__(position=SimpleNamespace(), orientation=SimpleNamespace(), data=False)

    msgs = SimpleNamespace(
        Image=None,
        Clock=None,
        Pose_V=None,
        Pose=Msg,
        Boolean=Msg,
        Entity=SimpleNamespace(MODEL=2),
        EntityFactory=Msg,
    )
    return SimpleNamespace(transport=SimpleNamespace(Node=lambda: node), msgs=msgs)


def test_the_bridge_pairs_colour_and_depth_and_answers_requests() -> None:
    gz_bridge = _bridge_module()
    wire_module = gz_bridge.load_wire()
    args = SimpleNamespace(world="default", model="x500_0", hfov=1.5, near=0.4, far=8.0)
    node = _FakeNode()
    bridge = gz_bridge.Bridge(args, wire_module, _fake_gz(node))
    node.bridge = bridge
    bridge.subscribe()
    camera = {gz_bridge.TOPICS["rgb"], gz_bridge.TOPICS["depth"]}
    assert not camera & node.subscribed  # no client: Gazebo need not render the camera
    bridge.on_rgb(_image(20_000, "rgb"))
    assert bridge.queue.empty()  # without a client nothing is queued
    bridge.camera(True)
    assert camera <= node.subscribed
    bridge.connected = True
    bridge.on_rgb(_image(40_000, "rgb"))
    bridge.on_depth(_image(40_000, "depth"))
    bridge.on_depth(_image(60_000, "depth"))
    bridge.on_rgb(_image(80_000, "rgb"))
    bridge.on_depth(_image(80_000, "depth"))  # the half frame of 60 ms is given up
    bad = _image(100_000, "rgb")
    bad.data = b"short"
    bridge.on_rgb(bad)
    bridge.on_clock(SimpleNamespace(sim=SimpleNamespace(sec=0, nsec=84_000_000)))
    pose = SimpleNamespace(
        name="x500_0",
        position=SimpleNamespace(x=1.0, y=2.0, z=0.24),
        orientation=SimpleNamespace(w=1.0, x=0.0, y=0.0, z=0.0),
    )
    other = SimpleNamespace(
        name="probe_camera", position=pose.position, orientation=pose.orientation
    )
    bridge.on_pose(SimpleNamespace(header=_image(84_000, "rgb").header, pose=[other, pose]))
    packets = []
    while not bridge.queue.empty():
        packets += wire.StreamDecoder().feed(bridge.queue.get_nowait()[0])
    kinds = [(p.kind, p.sim_us) for p in packets]
    assert kinds == [(2, 40_000), (2, 80_000), (3, 84_000), (4, 84_000)]
    assert bridge.stats["frames_paired"] == 2 and bridge.stats["frames_unpaired"] >= 1
    assert bridge.stats["images_bad"] == 1
    assert wire.decode_pose(packets[3].payload)[0] == (1.0, 2.0, 0.24)
    # Requests: the blocking set_pose service, and the probe rendered on its triggers.
    assert bridge.handle(
        {"op": "set_pose", "name": "x", "position": [0, 0, 1], "orientation": [1, 0, 0, 0]}
    ) == {"ok": True}
    assert node.requests[-1] == "/world/default/set_pose/blocking"
    reply = bridge.handle(
        {
            "op": "render_probe",
            "id": 7,
            "position": [1, 0, 1.5],
            "orientation": [1, 0, 0, 0],
            "timeout_s": 1.0,
        }
    )
    assert reply["ok"] and len(node.published) == 2
    (probe,) = wire.StreamDecoder().feed(reply["frame"])
    assert probe.flags == wire.FLAG_PROBE and probe.seq == 7 and probe.sim_us == 9_000_000
    assert bridge.handle({"op": "nope"})["ok"] is False
    # Back pressure: frames beyond the limit are dropped, not queued (the sender, absent
    # here, counts written frames out).
    bridge.frames_queued = 0
    for k in range(10):
        bridge.on_rgb(_image(200_000 + 20_000 * k, "rgb"))
        bridge.on_depth(_image(200_000 + 20_000 * k, "depth"))
    assert bridge.stats["frames_dropped"] == 10 - gz_bridge.QUEUE_FRAMES
    bridge.camera(False)
    assert not camera & node.subscribed


# -- the fast path ------------------------------------------------------------------------------


def test_gazebo_modules_are_scanned_and_the_receiver_is_off_the_fast_path() -> None:
    assert scan_fast_path() == {}
    names = {p.relative_to(REPO / "brain_vpa").as_posix() for p in fast_path_files()}
    for module in ("camera", "textures", "world", "wire"):
        assert f"embodiments/gazebo/{module}.py" in names
    assert "drivers/gz_camera.py" not in names and "eval/imagery.py" not in names
    assert os.access(REPO / "scripts" / "gz_bridge.py", os.X_OK)


# -- imagery checks ---------------------------------------------------------------------------


def test_imagery_checks_tell_renderer_1_from_renderer_2(spec: InterfaceSpec) -> None:
    from brain_vpa.embodiments.rendering import SceneRenderer
    from brain_vpa.eval.imagery import frame_aliasing, random_poses, sensitivity

    obstacles = np.array([[3.0, 0.0], [2.0, 3.0]])
    # Facing away from every cylinder along a line, and twice at rest at one place.
    poses = np.array(
        [[-x, 0.0, 1.5, math.pi] for x in (0.0, 0.5, 1.0, 1.5)] + [[-2.0, 0.0, 1.5, math.pi]] * 2
    )
    results = {}
    for version in (1, 2):
        camera = SceneRenderer(
            spec,
            obstacles,
            radius_m=0.3,
            fov_rad=1.5,
            depth_range_m=8.0,
            renderer=version,
            texture_seed=4,
        )

        def render(pose: np.ndarray, camera: SceneRenderer = camera) -> np.ndarray:
            return camera.render(pose[:3], float(pose[3]))

        views = np.stack([render(p) for p in poses])
        results[version] = (
            frame_aliasing(views, poses),
            sensitivity(render, random_poses(6, seed=2), repeat=True),
        )
    aliasing_1, sens_1 = results[1]
    aliasing_2, sens_2 = results[2]
    # Renderer 1 draws one frame wherever no cylinder is in view: all six are one frame.
    assert aliasing_1["aliased"] == 6 and aliasing_1["most_common_share"] == 1.0
    # Renderer 2: only the two frames at rest at one place are equal, and that is no aliasing.
    assert aliasing_2["aliased"] == 0 and aliasing_2["distinct"] == 5
    assert sens_2["move"]["unchanged"] == 0 and sens_2["turn"]["unchanged"] == 0
    assert sens_2["move"]["poses_with_jump"] == 0 and sens_2["noise"]["max_change"] == 0.0
    assert sens_2["move"]["max_change_colour"] > 0.0 and "max_change_depth" in sens_2["move"]
    assert sens_1["move"]["unchanged"] > 0  # control: renderer 1 often does not see the move
