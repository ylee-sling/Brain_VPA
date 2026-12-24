#!/usr/bin/env python3
# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Brain-VPA camera bridge (Milestone 14, phase B): Gazebo's camera and clock to a Unix socket.

Runs under the Python of Gazebo's Python bindings (``gz.transport13``, ``gz.msgs10``; the
system Python on Ubuntu), not in the stack's environment: the standard library and the bindings
only, with syntax valid from Python 3.8. The wire format is the repository's
``brain_vpa/embodiments/gazebo/wire.py``, loaded by path.

What it sends to the one connected client (the stack's receiver, ``brain_vpa.drivers.gz_camera``):

* HELLO on connection: the world, the vehicle and the topics;
* FRAME for each simulation time at which both the colour and the depth image arrived
  (Gazebo renders the two sensors at the same times), with that time and the bridge's
  CLOCK_MONOTONIC when the second image arrived; the bridge subscribes to the camera only while
  a client is connected, so Gazebo renders it only then;
* CLOCK for each message of Gazebo's clock: its simulation time and when it arrived, from which
  the receiver maps simulation time onto CLOCK_MONOTONIC (the capture time of a frame);
* POSE for each pose message of Gazebo: the vehicle model's true pose.

It answers REQUEST packets (JSON with ``id`` and ``op``) in order: ``ping``, ``stats``,
``set_pose`` (a model's pose), ``render_probe`` (move the probe camera, render one frame: a FRAME
packet with FLAG_PROBE and the request's id), ``swap_scenery`` (remove a model, create one from an
SDF file; ``remove`` null creates only, ``sdf_filename`` null removes only). Gazebo's callbacks
only queue packets; one sender thread writes them. When the client falls behind, frames are
dropped (and counted) before anything else.

    gz_bridge.py --world default --model x500_0 --socket SIM_DIR/I/camera.sock
"""

import argparse
import contextlib
import importlib.util
import json
import os
import queue
import signal
import socket
import sys
import threading
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WIRE_PATH = os.path.join(REPO, "brain_vpa", "embodiments", "gazebo", "wire.py")

#: Topics of the generated world (brain_vpa.embodiments.gazebo.world.TOPICS).
TOPICS = {
    "rgb": "/brain_vpa/camera/rgb/image",
    "depth": "/brain_vpa/camera/depth/image",
    "probe_rgb": "/brain_vpa/probe/rgb/image",
    "probe_depth": "/brain_vpa/probe/depth/image",
    "probe_rgb_trigger": "/brain_vpa/probe/rgb/trigger",
    "probe_depth_trigger": "/brain_vpa/probe/depth/trigger",
}
QUEUE_PACKETS = 256  #: packets waiting for the client at most
QUEUE_FRAMES = 4  #: frames waiting for the client at most (newer ones are dropped)
PENDING_STAMPS = 16  #: half-frames (colour without depth or the reverse) kept for pairing
R8G8B8 = 3  #: gz.msgs.PixelFormatType
R_FLOAT32 = 13


def load_wire():
    spec = importlib.util.spec_from_file_location("brain_vpa_gz_wire", WIRE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load " + WIRE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def stamp_us(header):
    return header.stamp.sec * 1000000 + header.stamp.nsec // 1000


def log(message):
    sys.stdout.write(f"[gz_bridge] {message}\n")
    sys.stdout.flush()


class Bridge:
    """Gazebo subscriptions, the outgoing queue and the request handlers."""

    def __init__(self, args, wire, gz):
        self.args = args
        self.wire = wire
        self.gz = gz
        self.node = gz.transport.Node()
        self.queue = queue.Queue(maxsize=QUEUE_PACKETS)
        self.lock = threading.Lock()  # guards the counters, the pairing and the probe state
        self.connected = False
        self.stop = threading.Event()
        self.frames_queued = 0
        self.stats = {
            "frames_paired": 0,
            "frames_sent": 0,
            "frames_dropped": 0,
            "frames_unpaired": 0,
            "images_bad": 0,
            "clock_sent": 0,
            "poses_sent": 0,
            "packets_dropped": 0,
            "clients": 0,
            "requests": 0,
        }
        self.pending = {}
        self.seq = {}
        self.last_clock_us = None
        self.probe_waiting = None  # (request id, earliest stamp, {"rgb": msg, "depth": msg}, Event)

    # -- outgoing packets (Gazebo's threads) -----------------------------------------------
    def _next_seq(self, kind):
        value = self.seq.get(kind, 0) + 1
        self.seq[kind] = value
        return value

    def _put(self, packet, frame=False):
        """Queue a packet for the client, or drop it (counted) without a client or room."""
        if not self.connected:
            return
        if frame and self.frames_queued >= QUEUE_FRAMES:
            self.stats["frames_dropped"] += 1
            return
        try:
            self.queue.put_nowait((packet, frame))
        except queue.Full:
            self.stats["frames_dropped" if frame else "packets_dropped"] += 1
            return
        if frame:
            self.frames_queued += 1

    def _image(self, msg, kind):
        mono_ns = time.monotonic_ns()
        width, height = msg.width, msg.height
        expect = R8G8B8 if kind == "rgb" else R_FLOAT32
        size = width * height * (3 if kind == "rgb" else 4)
        with self.lock:
            if msg.pixel_format_type != expect or len(msg.data) != size:
                self.stats["images_bad"] += 1
                return
            stamp = stamp_us(msg.header)
            entry = self.pending.setdefault(stamp, {})
            entry[kind] = (msg, mono_ns)
            if "rgb" not in entry or "depth" not in entry:
                while len(self.pending) > PENDING_STAMPS:
                    oldest = min(self.pending)
                    del self.pending[oldest]
                    self.stats["frames_unpaired"] += 1
                return
            del self.pending[stamp]
            for older in [s for s in self.pending if s < stamp]:
                del self.pending[older]
                self.stats["frames_unpaired"] += 1
            self.stats["frames_paired"] += 1
            rgb, _ = entry["rgb"]
            depth, _ = entry["depth"]
            packet = self.wire.encode_frame(
                bytes(rgb.data),
                bytes(depth.data),
                width=width,
                height=height,
                hfov_rad=self.args.hfov,
                near_m=self.args.near,
                far_m=self.args.far,
                seq=self._next_seq("frame"),
                sim_us=stamp,
                mono_ns=max(entry["rgb"][1], entry["depth"][1]),
            )
            self._put(packet, frame=True)

    def on_rgb(self, msg):
        self._image(msg, "rgb")

    def on_depth(self, msg):
        self._image(msg, "depth")

    def on_clock(self, msg):
        mono_ns = time.monotonic_ns()
        sim_us = msg.sim.sec * 1000000 + msg.sim.nsec // 1000
        with self.lock:
            self.last_clock_us = sim_us
            packet = self.wire.encode(
                self.wire.Kind.CLOCK,
                b"",
                seq=self._next_seq("clock"),
                sim_us=sim_us,
                mono_ns=mono_ns,
            )
            self.stats["clock_sent"] += 1
            self._put(packet)

    def on_pose(self, msg):
        mono_ns = time.monotonic_ns()
        for pose in msg.pose:
            if pose.name != self.args.model:
                continue
            p, q = pose.position, pose.orientation
            with self.lock:
                packet = self.wire.encode_pose(
                    (p.x, p.y, p.z),
                    (q.w, q.x, q.y, q.z),
                    seq=self._next_seq("pose"),
                    sim_us=stamp_us(msg.header),
                    mono_ns=mono_ns,
                )
                self.stats["poses_sent"] += 1
                self._put(packet)
            return

    def _probe_image(self, msg, kind):
        with self.lock:
            waiting = self.probe_waiting
            if waiting is None or stamp_us(msg.header) < waiting[1]:
                return
            waiting[2][kind] = msg
            if "rgb" in waiting[2] and "depth" in waiting[2]:
                waiting[3].set()

    def on_probe_rgb(self, msg):
        self._probe_image(msg, "rgb")

    def on_probe_depth(self, msg):
        self._probe_image(msg, "depth")

    def subscribe(self):
        """Gazebo's clock, poses and the probe camera; the vehicle's camera only while a client
        is connected (:meth:`camera`), since Gazebo renders a camera that has a subscriber."""
        msgs = self.gz.msgs
        world = self.args.world
        for topic, kind, callback in (
            (TOPICS["probe_rgb"], msgs.Image, self.on_probe_rgb),
            (TOPICS["probe_depth"], msgs.Image, self.on_probe_depth),
            (f"/world/{world}/clock", msgs.Clock, self.on_clock),
            (f"/world/{world}/pose/info", msgs.Pose_V, self.on_pose),
        ):
            if not self.node.subscribe(kind, topic, callback):
                raise RuntimeError("cannot subscribe to " + topic)
        self.triggers = (
            self.node.advertise(TOPICS["probe_rgb_trigger"], msgs.Boolean),
            self.node.advertise(TOPICS["probe_depth_trigger"], msgs.Boolean),
        )

    def camera(self, on):
        """Subscribe to the vehicle's camera (``on``) or leave it."""
        for topic, callback in ((TOPICS["rgb"], self.on_rgb), (TOPICS["depth"], self.on_depth)):
            if on:
                if not self.node.subscribe(self.gz.msgs.Image, topic, callback):
                    raise RuntimeError("cannot subscribe to " + topic)
            else:
                self.node.unsubscribe(topic)
        with self.lock:
            self.pending.clear()

    # -- requests (main thread) ------------------------------------------------------------
    def _service(self, name, request, request_type, response_type, timeout_s):
        service = f"/world/{self.args.world}/{name}"
        ok, response = self.node.request(
            service, request, request_type, response_type, int(timeout_s * 1000)
        )
        return bool(ok) and bool(getattr(response, "data", True))

    def _set_pose(self, name, position, orientation, timeout_s):
        msgs = self.gz.msgs
        request = msgs.Pose()
        request.name = name
        request.position.x, request.position.y, request.position.z = (float(v) for v in position)
        w, x, y, z = (float(v) for v in orientation)
        request.orientation.w, request.orientation.x = w, x
        request.orientation.y, request.orientation.z = y, z
        return self._service("set_pose/blocking", request, msgs.Pose, msgs.Boolean, timeout_s)

    def handle(self, message):
        op = message.get("op")
        timeout_s = float(message.get("timeout_s", 5.0))
        with self.lock:
            self.stats["requests"] += 1
        if op == "ping":
            return {"ok": True, "sim_us": self.last_clock_us}
        if op == "stats":
            with self.lock:
                out = dict(self.stats)
            out.update(ok=True, sim_us=self.last_clock_us, queued=self.queue.qsize())
            return out
        if op == "set_pose":
            ok = self._set_pose(
                message["name"], message["position"], message["orientation"], timeout_s
            )
            return {"ok": ok}
        if op == "swap_scenery":
            # remove: the model to remove first (null: none); sdf_filename: the model to create
            # (null: none, so the request only removes; between missions).
            msgs = self.gz.msgs
            removed = None
            remove = message.get("remove", "scenery")
            if remove:
                entity = msgs.Entity()
                entity.name = str(remove)
                entity.type = msgs.Entity.MODEL
                removed = self._service(
                    "remove/blocking", entity, msgs.Entity, msgs.Boolean, timeout_s
                )
            if message.get("sdf_filename") is None:
                return {"ok": bool(removed), "removed": removed}
            factory = msgs.EntityFactory()
            factory.sdf_filename = str(message["sdf_filename"])
            factory.name = str(message.get("name", "scenery"))
            factory.allow_renaming = False
            created = self._service(
                "create/blocking", factory, msgs.EntityFactory, msgs.Boolean, timeout_s
            )
            ok = removed is not False and created
            return {"ok": ok, "removed": removed, "created": created}
        if op == "render_probe":
            return self._render_probe(message, timeout_s)
        return {"ok": False, "error": f"unknown op {op!r}"}

    def _render_probe(self, message, timeout_s):
        name = message.get("name", "probe_camera")
        if not self._set_pose(name, message["position"], message["orientation"], timeout_s):
            return {"ok": False, "error": "set_pose refused"}
        # Frames rendered after the move: later than the clock at the moment set_pose returned.
        done = threading.Event()
        with self.lock:
            earliest = (self.last_clock_us or 0) + 1
            self.probe_waiting = (message["id"], earliest, {}, done)
        flag = self.gz.msgs.Boolean()
        flag.data = True
        deadline = time.monotonic() + timeout_s
        while not done.is_set() and time.monotonic() < deadline:
            for publisher in self.triggers:
                publisher.publish(flag)
            done.wait(0.25)
        with self.lock:
            images = self.probe_waiting[2]
            self.probe_waiting = None
        if not done.is_set():
            return {"ok": False, "error": f"no probe frame in {timeout_s} s"}
        # The probe stands still and does not see the vehicle, so colour and depth rendered
        # after the move show the same view even when the two sensors rendered a step apart.
        rgb, depth = images["rgb"], images["depth"]
        packet = self.wire.encode_frame(
            bytes(rgb.data),
            bytes(depth.data),
            width=rgb.width,
            height=rgb.height,
            hfov_rad=self.args.hfov,
            near_m=self.args.near,
            far_m=self.args.far,
            seq=int(message["id"]),
            sim_us=max(stamp_us(rgb.header), stamp_us(depth.header)),
            mono_ns=time.monotonic_ns(),
            flags=self.wire.FLAG_PROBE,
        )
        return {"ok": True, "frame": packet}

    # -- the client connection ---------------------------------------------------------------
    def _sender(self, conn):
        while not self.stop.is_set():
            try:
                packet, frame = self.queue.get(timeout=0.2)
            except queue.Empty:
                if not self.connected:
                    return
                continue
            if packet is None:
                return
            try:
                conn.sendall(packet)
            except OSError:
                self.connected = False
                return
            finally:
                if frame:
                    with self.lock:
                        self.frames_queued -= 1
            if frame:
                with self.lock:
                    self.stats["frames_sent"] += 1

    def _send_reply(self, request_id, reply):
        frame = reply.pop("frame", None)
        if frame is not None:
            self.queue.put((frame, False))
        reply["id"] = request_id
        self.queue.put((self.wire.encode_json(self.wire.Kind.REPLY, reply, seq=request_id), False))

    def serve(self, conn):
        decoder = self.wire.StreamDecoder(max_payload=1024 * 1024)
        while not self.queue.empty():
            self.queue.get_nowait()
        with self.lock:
            self.frames_queued = 0
            self.stats["clients"] += 1
        hello = {
            "world": self.args.world,
            "model": self.args.model,
            "topics": TOPICS,
            "pid": os.getpid(),
            "python": sys.version.split()[0],
            "wire_version": self.wire.VERSION,
        }
        self.queue.put((self.wire.encode_json(self.wire.Kind.HELLO, hello, seq=1), False))
        self.connected = True
        self.camera(True)
        sender = threading.Thread(
            target=self._sender, args=(conn,), name="gz-bridge-send", daemon=True
        )
        sender.start()
        conn.settimeout(0.5)
        try:
            while not self.stop.is_set() and self.connected:
                try:
                    data = conn.recv(65536)
                except socket.timeout:
                    continue
                if not data:
                    break
                for packet in decoder.feed(data):
                    if packet.kind != self.wire.Kind.REQUEST:
                        continue
                    message = self.wire.decode_json(packet.payload)
                    request_id = int(message.get("id", packet.seq))
                    message["id"] = request_id
                    try:
                        reply = self.handle(message)
                    except Exception as exc:  # a request never ends the bridge
                        reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                    self._send_reply(request_id, reply)
        except (OSError, self.wire.ProtocolError) as exc:
            log(f"client dropped: {exc}")
        finally:
            self.connected = False
            self.camera(False)
            self.queue.put((None, False))
            sender.join(timeout=2.0)
            conn.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--world", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--hfov", type=float, default=1.5, help="the camera's field of view [rad]")
    parser.add_argument("--near", type=float, default=0.4, help="near plane [m]")
    parser.add_argument("--far", type=float, default=8.0, help="far plane of the depth image [m]")
    args = parser.parse_args(argv)
    wire = load_wire()
    import gz.msgs10 as gz_msgs  # noqa: F401  (Gazebo's bindings: only in the bridge's Python)
    import gz.transport13 as gz_transport
    from gz.msgs10 import (
        boolean_pb2,
        clock_pb2,
        entity_factory_pb2,
        entity_pb2,
        image_pb2,
        pose_pb2,
        pose_v_pb2,
    )

    class Msgs:
        Image = image_pb2.Image
        Clock = clock_pb2.Clock
        Pose_V = pose_v_pb2.Pose_V
        Pose = pose_pb2.Pose
        Boolean = boolean_pb2.Boolean
        Entity = entity_pb2.Entity
        EntityFactory = entity_factory_pb2.EntityFactory

    class Gz:
        transport = gz_transport
        msgs = Msgs

    bridge = Bridge(args, wire, Gz)
    bridge.subscribe()
    if os.path.exists(args.socket):
        os.unlink(args.socket)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(args.socket)
    os.chmod(args.socket, 0o600)
    server.listen(1)
    server.settimeout(0.5)

    def stop(signum, frame):
        bridge.stop.set()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    log(f"serving {args.socket} for world {args.world} and model {args.model}")
    while not bridge.stop.is_set():
        try:
            conn, _ = server.accept()
        except socket.timeout:
            continue
        log("client connected")
        bridge.serve(conn)
        log(f"client gone; stats {json.dumps(bridge.stats, sort_keys=True)}")
    server.close()
    with contextlib.suppress(OSError):
        os.unlink(args.socket)
    log(f"stopped; stats {json.dumps(bridge.stats, sort_keys=True)}")
    # gz-transport's node can crash the interpreter at exit: leave without the teardown.
    os._exit(0)


if __name__ == "__main__":
    main()
