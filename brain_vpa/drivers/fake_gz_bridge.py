# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""A fake simulator for dry runs and tests of real-time missions (Milestone 14, phase C).

:class:`FakeGazeboBridge` speaks the camera bridge's wire format
(:mod:`brain_vpa.embodiments.gazebo.wire`) on a Unix socket, as ``scripts/gz_bridge.py`` does,
for a :class:`~brain_vpa.embodiments.px4.fake.FakePx4Vehicle` instead of Gazebo:

* CLOCK at 250 Hz: the vehicle's PX4 time, which stands for Gazebo's simulation time;
* POSE at 50 Hz: the vehicle model's true pose in the world (ENU), placed as Gazebo places the
  x500 (:func:`~brain_vpa.embodiments.gazebo.camera.stack_to_truth`);
* FRAME at 50 Hz while a client is connected: renderer 2's colour at the vehicle's pose in the
  current world, and the planar depth that :func:`~brain_vpa.embodiments.gazebo.camera.
  synthetic_depth` casts for the camera's pinhole model, so the points from depth agree with the
  known map;
* the requests ``ping``, ``stats``, ``set_pose``, ``render_probe`` (the probe camera: a FRAME
  with ``FLAG_PROBE`` and the request's id, then the reply) and ``swap_scenery``: the world
  comes from the request's ``scene`` (cylinders, their radius, the texture seed); ``remove``
  null only creates, ``sdf_filename`` null only removes (an empty world).

It is not Gazebo: no physics and so no contacts, no shadows, and colour from renderer 2's
equiangular camera over the pinhole depth. :func:`serve_fake_simulator` runs it with the
fake PX4 behind UDP (:class:`~brain_vpa.drivers.fake_px4_udp.FakePx4UdpServer`) in a process
of its own, a stand-in for ``scripts/sitl_sim.sh``'s Gazebo, bridge and PX4.
"""

from __future__ import annotations

import contextlib
import math
import os
import select
import socket
import threading
import time
from multiprocessing.connection import Connection
from typing import Any

import numpy as np
import numpy.typing as npt

from ..contracts.clock import SystemMonotonicClock
from ..contracts.packets import InterfaceSpec, quadrotor_px4_sitl_spec
from ..embodiments.gazebo import wire
from ..embodiments.gazebo.camera import (
    GROUND_Z_M,
    PinholeCamera,
    quaternion_matrix,
    stack_to_truth,
    synthetic_depth,
)
from ..embodiments.gazebo.world import GazeboCamera
from ..embodiments.px4.fake import FakePx4Config, FakePx4Vehicle
from ..embodiments.px4.frames import attitude_enu_flu, swap_enu_ned
from ..embodiments.rendering import RENDERER_VERSION, SceneRenderer
from .fake_px4_udp import FakePx4UdpServer

__all__ = ["FakeGazeboBridge", "serve_fake_simulator"]

F64 = npt.NDArray[np.float64]


class FakeGazeboBridge:
    """The camera bridge of a fake vehicle (see the module docstring).

    Args:
        socket_path: the Unix socket to serve.
        vehicle: the fake vehicle; read here, stepped by its UDP server's thread.
        clock: the clock its UDP server steps it with (``CLOCK_MONOTONIC``, as the real bridge's
            stamps).
        spec: the stack's interface (view shape).
        camera: the vehicle's camera (Gazebo's: 160 x 128, 1.5 rad, 50 Hz).
        scene: the first world: ``obstacles_xy``, ``obstacle_radius_m`` and ``seed``.
        model: the vehicle model's name in HELLO.
    """

    def __init__(
        self,
        socket_path: str,
        vehicle: FakePx4Vehicle,
        clock: SystemMonotonicClock,
        *,
        spec: InterfaceSpec,
        camera: GazeboCamera | None = None,
        scene: dict[str, Any] | None = None,
        model: str = "x500_0",
    ) -> None:
        self._path = socket_path
        self._vehicle = vehicle
        self._clock = clock
        self._spec = spec
        self._camera_cfg = camera if camera is not None else GazeboCamera()
        cam = self._camera_cfg
        self._pinhole = PinholeCamera(
            cam.width, cam.height, cam.hfov_rad, cam.near_m, cam.depth_far_m
        )
        self._model = model
        self._frame_period_ns = round(1e9 / cam.rate_hz)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="fake-gz-bridge", daemon=True)
        self._world: tuple[F64, float, SceneRenderer] | None = None
        self.stats: dict[str, int] = dict.fromkeys(
            ("clients", "clock_sent", "poses_sent", "frames_sent", "requests", "probes", "swaps"),
            0,
        )
        self.errors: list[str] = []
        self.set_scene(scene)

    # -- the world ---------------------------------------------------------------------------
    def set_scene(self, scene: dict[str, Any] | None) -> None:
        """Show ``scene`` (cylinders, radius, texture seed); None: no scenery."""
        if scene is None:
            self._world = None
            return
        obstacles = np.asarray(scene.get("obstacles_xy", []), dtype=np.float64).reshape(-1, 2)
        radius = float(scene.get("obstacle_radius_m", 0.3))
        renderer = SceneRenderer(
            self._spec,
            obstacles,
            radius_m=radius,
            fov_rad=self._camera_cfg.hfov_rad,
            depth_range_m=self._camera_cfg.depth_far_m,
            renderer=RENDERER_VERSION,
            texture_seed=int(scene.get("seed", 0)),
        )
        self._world = (obstacles, radius, renderer)

    # -- what the vehicle looks like -----------------------------------------------------------
    def _pose(self) -> tuple[F64, F64]:
        """The vehicle's ``base_link`` in the stack's frame and its attitude (FLU in ENU)."""
        vehicle = self._vehicle
        position = swap_enu_ned(vehicle.position_ned)
        attitude = attitude_enu_flu(np.asarray(vehicle.quaternion(), dtype=np.float64))
        return position, attitude

    def _render(self, position: F64, attitude: F64) -> tuple[bytes, bytes]:
        """Colour (8-bit RGB, rows from the top) and planar depth (float32) at a pose."""
        cam = self._pinhole
        rotation = quaternion_matrix(attitude)
        yaw = math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))
        world = self._world
        if world is None:
            obstacles: F64 = np.zeros((0, 2))
            radius = 0.3
            rgb = np.full((cam.height, cam.width, 3), 128, dtype=np.uint8)
        else:
            obstacles, radius, renderer = world
            views = renderer.render(position, yaw)
            colour = np.clip(np.rint(views[0, :3] * 255.0), 0, 255).astype(np.uint8)
            rgb = np.ascontiguousarray(np.moveaxis(colour, 0, 2))
            if rgb.shape[:2] != (cam.height, cam.width):
                rgb = np.resize(rgb, (cam.height, cam.width, 3))
        depth = synthetic_depth(cam, position, rotation, obstacles, radius_m=radius)
        return rgb.tobytes(), np.ascontiguousarray(depth, dtype="<f4").tobytes()

    def _frame_packet(
        self, position: F64, attitude: F64, *, seq: int, sim_us: int, flags: int = 0
    ) -> bytes:
        rgb, depth = self._render(position, attitude)
        cam = self._pinhole
        return wire.encode_frame(
            rgb,
            depth,
            width=cam.width,
            height=cam.height,
            hfov_rad=cam.hfov_rad,
            near_m=cam.near_m,
            far_m=cam.depth_range_m,
            seq=seq,
            sim_us=sim_us,
            mono_ns=time.monotonic_ns(),
            flags=flags,
        )

    # -- lifecycle -----------------------------------------------------------------------------
    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop.set()
        self._thread.join(timeout_s)

    def _run(self) -> None:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(self._path)
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(self._path)
        server.listen(1)
        server.settimeout(0.1)
        try:
            while not self._stop.is_set():
                try:
                    conn, _ = server.accept()
                except TimeoutError:
                    continue
                self.stats["clients"] += 1
                try:
                    self._serve(conn)
                except (OSError, wire.ProtocolError) as exc:
                    self.errors.append(str(exc))
                finally:
                    conn.close()
        finally:
            server.close()
            with contextlib.suppress(FileNotFoundError):
                os.unlink(self._path)

    def _sim_us(self) -> int:
        vehicle = self._vehicle
        if vehicle.now_us is None:  # PX4 has not stepped yet: its boot time
            return vehicle.cfg.boot_time_us
        return vehicle.px4_time_us(self._clock.now_us())

    def _serve(self, conn: socket.socket) -> None:
        hello = {
            "world": "default",
            "model": self._model,
            "fake": True,
            "wire_version": wire.VERSION,
        }
        conn.settimeout(2.0)  # sends block while the client is behind, as backpressure
        conn.sendall(wire.encode_json(wire.Kind.HELLO, hello, seq=1))
        decoder = wire.StreamDecoder(max_payload=1024 * 1024)
        clock_period = 4_000_000  # 250 Hz [ns]
        next_clock = next_frame = time.monotonic_ns()
        seq = {"clock": 0, "pose": 0, "frame": 0}

        def tick_clock(now: int) -> int:
            """A CLOCK packet for this moment; returns its simulation time."""
            sim_us = self._sim_us()
            seq["clock"] += 1
            conn.sendall(
                wire.encode(wire.Kind.CLOCK, b"", seq=seq["clock"], sim_us=sim_us, mono_ns=now)
            )
            self.stats["clock_sent"] += 1
            return sim_us

        while not self._stop.is_set():
            now = time.monotonic_ns()
            if now >= next_clock:
                tick_clock(now)
                next_clock += clock_period * max(1, (now - next_clock) // clock_period + 1)
            if now >= next_frame:
                # Gazebo publishes the clock of a step before the step's images: the receiver
                # places a frame on the stack's clock between clock messages.
                sim_us = tick_clock(now)
                position, attitude = self._pose()
                seq["pose"] += 1
                conn.sendall(
                    wire.encode_pose(
                        tuple(stack_to_truth(position, attitude)),
                        tuple(attitude),
                        seq=seq["pose"],
                        sim_us=sim_us,
                        mono_ns=now,
                    )
                )
                self.stats["poses_sent"] += 1
                seq["frame"] += 1
                conn.sendall(
                    self._frame_packet(position, attitude, seq=seq["frame"], sim_us=sim_us)
                )
                self.stats["frames_sent"] += 1
                period = self._frame_period_ns
                next_frame += period * max(1, (now - next_frame) // period + 1)
            readable, _, _ = select.select([conn], [], [], 0.001)
            if readable:
                data = conn.recv(65536)
                if not data:
                    return
                for packet in decoder.feed(data):
                    if packet.kind == wire.Kind.REQUEST:
                        self._answer(conn, wire.decode_json(packet.payload), packet.seq)

    def _answer(self, conn: socket.socket, message: dict[str, Any], seq: int) -> None:
        request_id = int(message.get("id", seq))
        self.stats["requests"] += 1
        try:
            reply = self._handle(conn, message, request_id)
        except (KeyError, TypeError, ValueError) as exc:
            reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        reply["id"] = request_id
        conn.sendall(wire.encode_json(wire.Kind.REPLY, reply, seq=request_id))

    def _handle(
        self, conn: socket.socket, message: dict[str, Any], request_id: int
    ) -> dict[str, Any]:
        op = message.get("op")
        if op == "ping":
            return {"ok": True, "sim_us": self._sim_us()}
        if op == "stats":
            return {"ok": True, "sim_us": self._sim_us(), **self.stats}
        if op == "set_pose":
            return {"ok": True}
        if op == "swap_scenery":
            self.stats["swaps"] += 1
            removed = None
            if message.get("remove", "scenery"):
                removed = self._world is not None
                self.set_scene(None)
            if message.get("sdf_filename") is None:
                return {"ok": bool(removed), "removed": removed}
            scene = message.get("scene")
            if not isinstance(scene, dict):
                return {"ok": False, "error": "the fake bridge needs the request's scene"}
            self.set_scene(scene)
            return {"ok": removed is not False, "removed": removed, "created": True}
        if op == "render_probe":
            self.stats["probes"] += 1
            position = np.asarray(message["position"], dtype=np.float64).reshape(3)
            orientation = np.asarray(message["orientation"], dtype=np.float64).reshape(4)
            # The probe camera sits at its model's origin, placed in the world; the stack's
            # frame is GROUND_Z_M lower (PX4's altitude is 0 at base_link on the ground).
            stack_position = position + np.array([0.0, 0.0, GROUND_Z_M])
            conn.sendall(
                self._frame_packet(
                    stack_position,
                    orientation,
                    seq=request_id,
                    sim_us=self._sim_us(),
                    flags=wire.FLAG_PROBE,
                )
            )
            return {"ok": True}
        return {"ok": False, "error": f"unknown op {op!r}"}


def serve_fake_simulator(
    conn: Connection,
    socket_path: str,
    *,
    scene: dict[str, Any] | None = None,
    vehicle: dict[str, Any] | None = None,
) -> None:
    """Entry point of a fake simulator process: the fake PX4 on a UDP port of its own (it
    answers whoever sends to it first, the link with ``udpout``) and its camera bridge on
    ``socket_path``. Sends ``("ready", udp_port)`` on ``conn`` and runs until ``("stop",)`` or
    until the pipe closes."""
    clock = SystemMonotonicClock()
    fake = FakePx4Vehicle(FakePx4Config(**(vehicle or {})))
    server = FakePx4UdpServer(fake, None, clock.now_us)
    bridge = FakeGazeboBridge(socket_path, fake, clock, spec=quadrotor_px4_sitl_spec(), scene=scene)
    server.start()
    deadline = time.monotonic() + 10.0
    while fake.now_us is None and time.monotonic() < deadline:  # PX4's clock is running
        time.sleep(0.01)
    bridge.start()
    try:
        conn.send(("ready", server.local_address[1]))
        while True:
            message = conn.recv()
            if message[0] == "stop":
                return
    except (EOFError, OSError):
        return
    finally:
        bridge.stop()
        server.stop()
