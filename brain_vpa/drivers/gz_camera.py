# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""The stack's end of the Gazebo camera bridge (Milestone 14, phase B): one I/O thread.

The thread connects to the bridge's Unix socket (``scripts/gz_bridge.py``; ``sitl_sim.sh``
serves it on ``SIM_DIR/I/camera.sock``), reads its packets
(:mod:`brain_vpa.embodiments.gazebo.wire`) and:

* maps Gazebo's simulation time onto the stack's clock from the CLOCK packets
  (:class:`~brain_vpa.embodiments.gazebo.camera.SimClockTrack`: the lower envelope of the pairs
  (simulation time, arrival at the bridge) near the time asked). The bridge stamps on
  ``CLOCK_MONOTONIC`` and the stack's clock is ``CLOCK_MONOTONIC`` from its own origin, so a
  frame's simulation time maps to the moment the simulation was there: its capture time;
* turns each FRAME into a :class:`~brain_vpa.embodiments.gazebo.camera.CameraFrame` and
  publishes it in :attr:`GazeboPerception.frames
  <brain_vpa.embodiments.px4.perception.GazeboPerception.frames>`;
* keeps the vehicle's true pose (POSE packets) for reports;
* in shadow (D3), unprojects each frame's depth at the pose of its capture time
  (``pose_at``) into world points, keeps them in a voxel memory, publishes them in
  ``GazeboPerception.depth_points``, and compares their clearance with the known map's; when
  the shield reads depth (``GazeboPerception.depth_shield``, D3's A/B), it also publishes the
  memory's nearest point of each column, the nearest ``ShadowConfig.shield_points`` of them,
  in ``GazeboPerception.shield_points``;
* answers :meth:`GazeboCameraReceiver.request` calls from other threads (never the hot path):
  ``ping``, ``stats``, ``set_pose``, ``render_probe`` (a frame of the probe camera) and
  ``swap_scenery``.

A frame is dropped and counted when it does not have the encoder's size, when no clock
message brackets its simulation time yet, or when its capture time would precede the stack's
clock origin. A corrupt packet
is dropped; a stream that lost its framing is closed and reconnected.

Timing (this thread's histograms): ``camera.latency_us`` (capture to receipt here),
``camera.transport_us`` (receipt at the bridge to receipt here), ``camera.period_us`` (between
capture times), ``camera.convert_us`` (conversion and publication), ``camera.shadow_us`` (the
depth shadow's update of a frame). The shadow runs on every ``shadow_every``-th published frame
(Milestone 14, phase D: its cost competes with the reflex thread for the interpreter lock).
"""

from __future__ import annotations

import contextlib
import itertools
import socket
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from ..contracts.clock import SystemMonotonicClock
from ..contracts.timing import DurationHistogram, TimingRecorder
from ..embodiments.gazebo import wire
from ..embodiments.gazebo.camera import (
    GROUND_Z_M,
    CameraFrame,
    PinholeCamera,
    SimClockTrack,
    VoxelMemory,
    depth_points,
    frame_views,
    horizontal_clearance,
    nearest_columns,
    quaternion_matrix,
    remove_ground,
)
from ..embodiments.px4.perception import GazeboPerception

__all__ = ["DepthShadow", "GazeboCameraReceiver", "ProbeFrame", "ShadowConfig"]

F32 = npt.NDArray[np.float32]
F64 = npt.NDArray[np.float64]
#: (position (3,) [m], attitude quaternion (w, x, y, z) of FLU in ENU)
PoseAt = Callable[[int], tuple[F64, F64] | None]


@dataclass(frozen=True, slots=True, kw_only=True)
class ShadowConfig:
    """The depth points in shadow (D3).

    Attributes:
        voxel_m, ttl_us, capacity: the voxel memory.
        ground_z_m, ground_margin_m: returns lower than ``ground_z_m + ground_margin_m`` are
            ground.
        stride: every ``stride``-th row and column of the depth image is unprojected.
        near_obstacle_m: clearances are compared when the known map's is below this [m].
        samples: comparisons kept for the report.
        shield_points, shield_column_m: what the shield reads when it reads depth (D3's A/B):
            the nearest point of each vertical column of ``shield_column_m``, the
            ``shield_points`` nearest of them (the shield's memory holds 256 points).
        shield_band_m: of those, only points within this height of the vehicle [m]. The
            shield's constraint summary (``b_t``: free range per sector) is horizontal, as the
            known map's points are at the vehicle's height; a return far below or above it, such
            as the ground lifted by an attitude a degree off at the frame's capture, would block
            every sector, and the shield's memory keeps it until 256 newer points push it out.
    """

    voxel_m: float = 0.1
    ttl_us: int = 2_000_000
    capacity: int = 4096
    ground_z_m: float = GROUND_Z_M
    ground_margin_m: float = 0.15
    stride: int = 2
    near_obstacle_m: float = 4.0
    samples: int = 100_000
    shield_points: int = 256
    shield_column_m: float = 0.1
    shield_band_m: float = 1.0


class DepthShadow:
    """Points from depth, kept in voxels and compared with the known map (one writer).

    Args:
        camera: the depth camera.
        known_clearance: the known map's horizontal clearance at a position [m].
        cfg: settings.
    """

    def __init__(
        self,
        camera: PinholeCamera,
        known_clearance: Callable[[npt.NDArray[Any]], float],
        cfg: ShadowConfig | None = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else ShadowConfig()
        self.camera = camera
        self._known = known_clearance
        self.memory = VoxelMemory(
            voxel_m=self.cfg.voxel_m, ttl_us=self.cfg.ttl_us, capacity=self.cfg.capacity
        )
        self.frames = 0
        self.points_per_frame: deque[int] = deque(maxlen=self.cfg.samples)
        #: (known clearance, clearance of the depth points) [m] where an obstacle is near
        self.comparisons: deque[tuple[float, float]] = deque(maxlen=self.cfg.samples)
        #: points handed to the shield per frame, when it reads depth
        self.shield_counts: deque[int] = deque(maxlen=self.cfg.samples)

    def reset(self) -> None:
        """Forget the memory and the statistics (a new world: the next mission of a session).
        The writer's thread calls it (:meth:`GazeboCameraReceiver.reset_shadow` asks it to)."""
        self.memory = VoxelMemory(
            voxel_m=self.cfg.voxel_m, ttl_us=self.cfg.ttl_us, capacity=self.cfg.capacity
        )
        self.frames = 0
        self.points_per_frame.clear()
        self.comparisons.clear()
        self.shield_counts.clear()

    def update(self, depth_m: npt.NDArray[Any], position: F64, attitude: F64, t_us: int) -> F64:
        """Unproject one frame at the camera's pose, update the memory, compare, and return the
        memory's points ``(M, 3)`` [m]."""
        rotation = quaternion_matrix(attitude)
        points = depth_points(self.camera, depth_m, position, rotation, stride=self.cfg.stride)
        points = remove_ground(
            points, ground_z_m=self.cfg.ground_z_m, margin_m=self.cfg.ground_margin_m
        )
        self.memory.update(points, t_us)
        self.frames += 1
        self.points_per_frame.append(int(points.shape[0]))
        held = self.memory.points()
        known = self._known(position)
        if known < self.cfg.near_obstacle_m:
            self.comparisons.append((known, horizontal_clearance(held, position)))
        return held

    def shield_selection(self, held: F64, position: F64) -> F64:
        """What the shield reads from ``held`` (the memory's points) at ``position``: of the
        points within ``shield_band_m`` of its height, the nearest point of each column, nearest
        first (:func:`~brain_vpa.embodiments.gazebo.camera.nearest_columns`)."""
        level = held[np.abs(held[:, 2] - float(position[2])) <= self.cfg.shield_band_m]
        selected = nearest_columns(
            level, position, column_m=self.cfg.shield_column_m, limit=self.cfg.shield_points
        )
        self.shield_counts.append(int(selected.shape[0]))
        return selected

    def summary(self) -> dict[str, Any]:
        """Frames, points per frame and the clearance comparison of a run."""
        out: dict[str, Any] = {"frames": self.frames, "voxels": len(self.memory)}
        # list() copies a deque in one step under the interpreter lock: the writer may go on.
        points_per_frame, comparisons = list(self.points_per_frame), list(self.comparisons)
        shield_counts = list(self.shield_counts)
        if points_per_frame:
            counts = np.asarray(points_per_frame)
            out["points_per_frame_p50"] = int(np.percentile(counts, 50))
        if shield_counts:
            handed = np.asarray(shield_counts)
            out["shield_points_p50"] = int(np.percentile(handed, 50))
            out["shield_points_min"] = int(handed.min())
            out["shield_points_max"] = int(handed.max())
        if comparisons:
            pairs = np.asarray(comparisons, dtype=np.float64)
            known, seen = pairs[:, 0], pairs[:, 1]
            error = np.abs(np.where(np.isfinite(seen), seen, np.inf) - known)
            finite = error[np.isfinite(error)]
            out.update(
                compared=int(pairs.shape[0]),
                unseen=int(np.count_nonzero(~np.isfinite(seen))),
                farther_by_1m=int(np.count_nonzero(seen > known + 1.0)),
            )
            if finite.size:
                out.update(
                    clearance_error_p50_m=round(float(np.percentile(finite, 50)), 3),
                    clearance_error_p95_m=round(float(np.percentile(finite, 95)), 3),
                    clearance_error_max_m=round(float(finite.max()), 3),
                )
        return out


@dataclass(frozen=True, slots=True, eq=False)
class ProbeFrame:
    """A frame of the probe camera (``render_probe``)."""

    sim_us: int
    rgb: npt.NDArray[np.uint8]  #: (H, W, 3)
    depth_m: F32  #: (H, W) planar depth
    views: F32  #: (B_v, 4, H, W)


@dataclass(slots=True)
class _Pending:
    done: threading.Event = field(default_factory=threading.Event)
    reply: dict[str, Any] | None = None
    frame: ProbeFrame | None = None


class GazeboCameraReceiver:
    """The I/O thread of the camera bridge (see the module docstring).

    Args:
        socket_path: the bridge's Unix socket.
        perception: where frames (and shadow points) are published; this thread becomes the
            writer of its mailboxes.
        clock: the stack's clock (its origin places the bridge's stamps on it).
        camera: the camera's intrinsics and depth range; frames of another size are dropped.
        n_views: views per observation (``InterfaceSpec.n_views``).
        timing: where this thread records its histograms (``camera.*``).
        pose_at: the vehicle's position and attitude at a time on the stack's clock (shadow).
        shadow: the depth points in shadow; None turns them off.
        shadow_every: the shadow takes every ``shadow_every``-th published frame (1: all).
        reconnect_s: wait between connection attempts [s].
        on_start: called by the thread before it connects (phase D: where it runs).
    """

    def __init__(
        self,
        socket_path: str,
        perception: GazeboPerception,
        *,
        clock: SystemMonotonicClock,
        camera: PinholeCamera,
        n_views: int = 1,
        timing: TimingRecorder | None = None,
        pose_at: PoseAt | None = None,
        shadow: DepthShadow | None = None,
        shadow_every: int = 1,
        reconnect_s: float = 0.5,
        name: str = "gz-camera",
        on_start: Callable[[], None] | None = None,
    ) -> None:
        if shadow_every < 1:
            raise ValueError("shadow_every must be at least 1 (pass shadow=None to turn it off)")
        self._path = socket_path
        self._perception = perception
        self._clock = clock
        self._camera = camera
        self._n_views = n_views
        self._timing = timing
        self._pose_at = pose_at
        self.shadow = shadow
        self.shadow_every = int(shadow_every)
        self._shadow_count = 0
        self._on_start = on_start
        self._reconnect_s = reconnect_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._socket: socket.socket | None = None
        self._send_lock = threading.Lock()
        self._pending: dict[int, _Pending] = {}
        self._ids = itertools.count(1)
        self.sim_clock = SimClockTrack()
        self.hello: dict[str, Any] | None = None
        self.truth: deque[tuple[int, tuple[float, ...], tuple[float, ...]]] = deque(maxlen=4096)
        #: Arrival of the newest true pose on the stack's clock [us].
        self.truth_rx_us: int | None = None
        self._reset_shadow = False
        self.counts: dict[str, int] = dict.fromkeys(
            (
                "connections",
                "packets",
                "frames",
                "frames_published",
                "frames_wrong_size",
                "frames_before_clock",
                "frames_before_origin",
                "frames_out_of_order",
                "clock",
                "poses",
                "replies",
                "probe_frames",
                "protocol_errors",
            ),
            0,
        )
        self.corrupt = 0
        self.last_frame_sim_us: int | None = None
        self.errors: list[str] = []

    # -- lifecycle ---------------------------------------------------------------------------
    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop.set()
        sock = self._socket
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
        self._thread.join(timeout_s)

    @property
    def connected(self) -> bool:
        return self._socket is not None

    def real_time_factor(self) -> float | None:
        """Gazebo's simulation time per stack time over the last simulated second."""
        return self.sim_clock.rate()

    def latest_truth(self) -> tuple[int, tuple[float, ...], tuple[float, ...]] | None:
        """The newest true pose ``(simulation time [us], position, orientation)`` of the
        vehicle's model (world frame), or None; any thread."""
        truth = self.truth
        return truth[-1] if truth else None

    def reset_shadow(self) -> None:
        """Ask this thread to reset the depth shadow before its next frame (a new world)."""
        self._reset_shadow = True

    def wait_for_frames(self, n: int, timeout_s: float) -> bool:
        """Block (not on the hot path) until ``n`` frames were published or the timeout."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.counts["frames_published"] >= n:
                return True
            time.sleep(0.02)
        return self.counts["frames_published"] >= n

    # -- requests (other threads) -----------------------------------------------------------
    def request(self, op: str, timeout_s: float = 5.0, **fields: Any) -> dict[str, Any]:
        """Send a request to the bridge and wait for its reply (``{"ok": False, "error": ...}``
        on a timeout or without a connection); a ``render_probe`` reply carries ``"frame"``, a
        :class:`ProbeFrame`."""
        sock = self._socket
        if sock is None:
            return {"ok": False, "error": "not connected to the camera bridge"}
        request_id = next(self._ids)
        pending = _Pending()
        self._pending[request_id] = pending
        message = {"id": request_id, "op": op, "timeout_s": timeout_s, **fields}
        packet = wire.encode_json(wire.Kind.REQUEST, message, seq=request_id)
        try:
            with self._send_lock:
                sock.sendall(packet)
            if not pending.done.wait(timeout_s + 2.0):
                return {"ok": False, "error": f"no reply to {op} in {timeout_s + 2.0} s"}
        except OSError as exc:
            return {"ok": False, "error": f"{op}: {exc}"}
        finally:
            self._pending.pop(request_id, None)
        reply = dict(pending.reply or {})
        if pending.frame is not None:
            reply["frame"] = pending.frame
        return reply

    # -- the thread ----------------------------------------------------------------------------
    def _histograms(self) -> dict[str, DurationHistogram] | None:
        timing = self._timing
        if timing is None:
            return None
        return {
            name: timing.histogram(f"camera.{name}_us")
            for name in ("latency", "transport", "period", "convert", "shadow")
        }

    def _run(self) -> None:
        if self._on_start is not None:
            try:
                self._on_start()
            except Exception as exc:  # where the thread runs is not worth its frames
                self.errors.append(f"on_start: {type(exc).__name__}: {exc}")
        histograms = self._histograms()
        while not self._stop.is_set():
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                sock.connect(self._path)
            except OSError:
                sock.close()
                self._stop.wait(self._reconnect_s)
                continue
            sock.settimeout(0.2)
            self._socket = sock
            self.counts["connections"] += 1
            decoder = wire.StreamDecoder()
            try:
                while not self._stop.is_set():
                    try:
                        data = sock.recv(1 << 20)
                    except TimeoutError:
                        continue
                    if not data:
                        break
                    for packet in decoder.feed(data):
                        self.counts["packets"] += 1
                        self._handle(packet, histograms)
                    self.corrupt = decoder.corrupt
            except wire.ProtocolError as exc:
                self.counts["protocol_errors"] += 1
                self.errors.append(str(exc))
            except OSError as exc:
                self.errors.append(str(exc))
            finally:
                self._socket = None
                sock.close()
                for pending in list(self._pending.values()):
                    pending.reply = {"ok": False, "error": "the camera bridge disconnected"}
                    pending.done.set()
            self._stop.wait(self._reconnect_s)

    def _local_us(self, mono_ns: int) -> int:
        return (mono_ns - self._clock.origin_ns) // 1000

    def _handle(self, packet: wire.Packet, histograms: dict[str, DurationHistogram] | None) -> None:
        kind = packet.kind
        if kind == wire.Kind.CLOCK:
            self.counts["clock"] += 1
            self.sim_clock.add(packet.sim_us, self._local_us(packet.mono_ns))
        elif kind == wire.Kind.FRAME:
            if packet.flags & wire.FLAG_PROBE:
                self._probe(packet)
            else:
                self._frame(packet, histograms)
        elif kind == wire.Kind.POSE:
            self.counts["poses"] += 1
            position, orientation = wire.decode_pose(packet.payload)
            self.truth.append((packet.sim_us, position, orientation))
            self.truth_rx_us = self._clock.now_us()
        elif kind == wire.Kind.REPLY:
            self.counts["replies"] += 1
            reply = wire.decode_json(packet.payload)
            pending = self._pending.get(int(reply.get("id", packet.seq)))
            if pending is not None:
                pending.reply = reply
                pending.done.set()
        elif kind == wire.Kind.HELLO:
            self.hello = wire.decode_json(packet.payload)

    def _decode(self, packet: wire.Packet) -> tuple[npt.NDArray[np.uint8], F32] | None:
        frame = wire.decode_frame(packet.payload)
        camera = self._camera
        if (frame.width, frame.height) != (camera.width, camera.height):
            self.counts["frames_wrong_size"] += 1
            return None
        rgb = np.frombuffer(frame.rgb, dtype=np.uint8).reshape(camera.height, camera.width, 3)
        depth = np.frombuffer(frame.depth, dtype="<f4").reshape(camera.height, camera.width)
        return rgb, depth.astype(np.float32)

    def _frame(self, packet: wire.Packet, histograms: dict[str, DurationHistogram] | None) -> None:
        arrived = self._clock.now_us()
        self.counts["frames"] += 1
        if self.last_frame_sim_us is not None and packet.sim_us <= self.last_frame_sim_us:
            self.counts["frames_out_of_order"] += 1
            return
        t_cap = self.sim_clock.to_local_us(packet.sim_us)
        if t_cap is None:
            self.counts["frames_before_clock"] += 1
            return
        if t_cap <= 0:
            self.counts["frames_before_origin"] += 1
            return
        decoded = self._decode(packet)
        if decoded is None:
            return
        rgb, depth = decoded
        views = frame_views(self._camera, rgb, depth, self._n_views)
        previous = self._perception.frames.read()
        self._perception.frames.publish(CameraFrame(t_cap, packet.sim_us, packet.seq, views, depth))
        self.counts["frames_published"] += 1
        self.last_frame_sim_us = packet.sim_us
        if histograms is not None:
            histograms["latency"].record(max(arrived - t_cap, 0))
            histograms["transport"].record(max(arrived - self._local_us(packet.mono_ns), 0))
            if previous is not None:
                histograms["period"].record(max(t_cap - previous.t_cap_us, 0))
            histograms["convert"].record(self._clock.now_us() - arrived)
        depth_shield = self._perception.depth_shield
        if self.shadow is not None and self._reset_shadow:
            self._reset_shadow = False
            self.shadow.reset()
            self._perception.depth_points.publish(np.zeros((0, 3)))
            if depth_shield:
                self._perception.shield_points.publish(np.zeros((0, 3)))
        if self.shadow is not None and self._pose_at is not None:
            self._shadow_count += 1
            if self._shadow_count >= self.shadow_every:
                pose = self._pose_at(t_cap)
                if pose is not None:
                    self._shadow_count = 0
                    started = self._clock.now_us()
                    points = self.shadow.update(depth, pose[0], pose[1], t_cap)
                    self._perception.depth_points.publish(points)
                    if depth_shield:
                        selected = self.shadow.shield_selection(points, pose[0])
                        self._perception.shield_points.publish(selected)
                    if histograms is not None:
                        histograms["shadow"].record(self._clock.now_us() - started)

    def _probe(self, packet: wire.Packet) -> None:
        self.counts["probe_frames"] += 1
        pending = self._pending.get(packet.seq)
        decoded = self._decode(packet)
        if pending is None or decoded is None:
            return
        rgb, depth = decoded
        views = frame_views(self._camera, rgb, depth, self._n_views)
        pending.frame = ProbeFrame(packet.sim_us, rgb.copy(), depth, views)

    def status(self) -> dict[str, Any]:
        """Counters, the clock line and the shadow's summary, for reports."""
        rate = self.sim_clock.rate()
        out: dict[str, Any] = dict(self.counts)
        out.update(
            connected=self.connected,
            corrupt_packets=self.corrupt,
            last_frame_sim_us=self.last_frame_sim_us,
            real_time_factor=None if rate is None else round(rate, 4),
            clock_out_of_order=self.sim_clock.out_of_order,
            hello=self.hello,
            errors=self.errors[-5:],
        )
        if self.shadow is not None:
            out["shadow"] = self.shadow.summary()
        return out
