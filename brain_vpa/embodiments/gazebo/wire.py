# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""The camera bridge's wire format (Milestone 14, phase B): Gazebo, a Unix socket, the stack.

The bridge (``scripts/gz_bridge.py``) and the stack's receiver
(:mod:`brain_vpa.drivers.gz_camera`) exchange a stream of packets over one ``SOCK_STREAM``
Unix socket. A packet is a 36-byte little-endian header and a payload::

    offset size field
         0    4 magic b"BVGZ"
         4    1 version (1)
         5    1 kind (HELLO, FRAME, CLOCK, POSE, REQUEST, REPLY)
         6    2 flags (FLAG_PROBE: a frame of the probe camera, the answer to a request)
         8    4 seq: the sender's count of packets of this kind, or a request's id
        12    8 sim_us: Gazebo's simulation time of the content [us], int64
        20    8 mono_ns: CLOCK_MONOTONIC when the bridge received it from Gazebo [ns], int64
        28    4 length of the payload [bytes], at most MAX_PAYLOAD
        32    4 crc32 of the first 32 header bytes and the payload

Payloads: FRAME is a 20-byte frame header (width, height, colour format, depth format, the
horizontal field of view [rad], near and far planes of the depth image [m]) followed by the
colour image (8-bit RGB, rows from the top) and the depth image (float32, planar depth along the
optical axis [m], ``+inf`` beyond the far plane); POSE is the vehicle's true pose (position [m],
quaternion ``w, x, y, z``; ENU); CLOCK is empty (the header carries the pair of times);
HELLO, REQUEST and REPLY are UTF-8 JSON objects.

A reader refuses a packet whose checksum fails and counts it, and keeps reading: the length
field placed the next header. A wrong magic or version, or a length above MAX_PAYLOAD, means the
stream lost its framing: :class:`ProtocolError`, and the receiver reconnects.

Standard library only, and syntax valid from Python 3.8: the bridge loads this file by path
under the Python of Gazebo's bindings.
"""

from __future__ import annotations

import json
import struct
import zlib
from typing import Any, NamedTuple

__all__ = [
    "FLAG_PROBE",
    "HEADER",
    "MAGIC",
    "MAX_PAYLOAD",
    "VERSION",
    "Frame",
    "Kind",
    "Packet",
    "ProtocolError",
    "StreamDecoder",
    "decode_frame",
    "decode_json",
    "decode_pose",
    "encode",
    "encode_frame",
    "encode_json",
    "encode_pose",
]

MAGIC = b"BVGZ"
VERSION = 1
HEADER = struct.Struct("<4sBBHIqqII")
_CHECKED = HEADER.size - 4  #: header bytes before the checksum
FRAME_HEADER = struct.Struct("<HHBBHfff")
POSE = struct.Struct("<7d")
MAX_PAYLOAD = 64 * 1024 * 1024
FLAG_PROBE = 1
RGB8 = 1
DEPTH_F32_PLANAR = 1


class Kind:
    """Packet kinds."""

    HELLO = 1  #: bridge to stack, once per connection: its settings (JSON)
    FRAME = 2  #: bridge to stack: one RGB-D frame
    CLOCK = 3  #: bridge to stack: one simulation time and when it arrived
    POSE = 4  #: bridge to stack: the vehicle's true pose
    REQUEST = 5  #: stack to bridge (JSON with "id" and "op")
    REPLY = 6  #: bridge to stack (JSON with the request's "id")

    ALL = (HELLO, FRAME, CLOCK, POSE, REQUEST, REPLY)


class ProtocolError(Exception):
    """The stream is not this format any more: the connection must be closed."""


class Packet(NamedTuple):
    kind: int
    flags: int
    seq: int
    sim_us: int
    mono_ns: int
    payload: bytes


class Frame(NamedTuple):
    """One RGB-D frame as the bridge sent it."""

    width: int
    height: int
    hfov_rad: float
    near_m: float
    far_m: float
    rgb: bytes  #: height * width * 3, rows from the top
    depth: bytes  #: height * width * 4, little-endian float32 planar depth [m]


def encode(
    kind: int, payload: bytes, *, seq: int, sim_us: int, mono_ns: int, flags: int = 0
) -> bytes:
    """One packet (header and payload)."""
    if kind not in Kind.ALL:
        raise ValueError(f"unknown packet kind {kind}")
    if len(payload) > MAX_PAYLOAD:
        raise ValueError(f"payload of {len(payload)} bytes exceeds {MAX_PAYLOAD}")
    head = HEADER.pack(
        MAGIC, VERSION, kind, flags, seq & 0xFFFFFFFF, sim_us, mono_ns, len(payload), 0
    )[:_CHECKED]
    crc = zlib.crc32(payload, zlib.crc32(head)) & 0xFFFFFFFF
    return head + struct.pack("<I", crc) + payload


def encode_frame(
    rgb: bytes,
    depth: bytes,
    *,
    width: int,
    height: int,
    hfov_rad: float,
    near_m: float,
    far_m: float,
    seq: int,
    sim_us: int,
    mono_ns: int,
    flags: int = 0,
) -> bytes:
    """A FRAME packet; ``rgb`` and ``depth`` must have the sizes of ``width`` x ``height``."""
    if len(rgb) != width * height * 3 or len(depth) != width * height * 4:
        raise ValueError(f"colour or depth image does not match {width} x {height}")
    head = FRAME_HEADER.pack(width, height, RGB8, DEPTH_F32_PLANAR, 0, hfov_rad, near_m, far_m)
    return encode(
        Kind.FRAME, head + rgb + depth, seq=seq, sim_us=sim_us, mono_ns=mono_ns, flags=flags
    )


def decode_frame(payload: bytes) -> Frame:
    """The frame in a FRAME payload; ``ValueError`` if the sizes or formats do not add up."""
    if len(payload) < FRAME_HEADER.size:
        raise ValueError("frame payload shorter than its header")
    width, height, rgb_format, depth_format, _, hfov, near, far = FRAME_HEADER.unpack_from(payload)
    if rgb_format != RGB8 or depth_format != DEPTH_F32_PLANAR:
        raise ValueError(f"unknown image formats {rgb_format} / {depth_format}")
    n = width * height
    if len(payload) != FRAME_HEADER.size + 7 * n:
        raise ValueError(f"frame payload of {len(payload)} bytes is not {width} x {height} RGB-D")
    start = FRAME_HEADER.size
    return Frame(
        width, height, hfov, near, far, payload[start : start + 3 * n], payload[start + 3 * n :]
    )


def encode_pose(position: Any, orientation: Any, *, seq: int, sim_us: int, mono_ns: int) -> bytes:
    """A POSE packet: ``position`` (x, y, z) [m], ``orientation`` (w, x, y, z)."""
    values = [float(v) for v in position] + [float(v) for v in orientation]
    if len(values) != 7:
        raise ValueError("a pose is 3 coordinates and a quaternion")
    return encode(Kind.POSE, POSE.pack(*values), seq=seq, sim_us=sim_us, mono_ns=mono_ns)


def decode_pose(payload: bytes) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """``((x, y, z), (w, x, y, z))`` of a POSE payload."""
    if len(payload) != POSE.size:
        raise ValueError(f"pose payload of {len(payload)} bytes")
    values = POSE.unpack(payload)
    return values[:3], values[3:]


def encode_json(
    kind: int,
    message: dict[str, Any],
    *,
    seq: int,
    sim_us: int = 0,
    mono_ns: int = 0,
    flags: int = 0,
) -> bytes:
    """A HELLO, REQUEST or REPLY packet."""
    body = json.dumps(message, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return encode(kind, body, seq=seq, sim_us=sim_us, mono_ns=mono_ns, flags=flags)


def decode_json(payload: bytes) -> dict[str, Any]:
    message = json.loads(payload.decode("utf-8"))
    if not isinstance(message, dict):
        raise ValueError("a JSON packet must hold an object")
    return {str(k): v for k, v in message.items()}


class StreamDecoder:
    """Packets from a byte stream fed in pieces of any size (one reader).

    Counters: ``packets`` decoded, ``corrupt`` dropped for their checksum, ``bytes`` fed.
    """

    def __init__(self, max_payload: int = MAX_PAYLOAD) -> None:
        self._buffer = bytearray()
        self._max = max_payload
        self.packets = 0
        self.corrupt = 0
        self.bytes = 0

    def feed(self, data: bytes) -> list[Packet]:
        """The packets that ``data`` completes, in order; :class:`ProtocolError` if the stream
        lost its framing (nothing after that point is decoded)."""
        self._buffer += data
        self.bytes += len(data)
        out: list[Packet] = []
        buffer = self._buffer
        offset = 0
        size = HEADER.size
        while len(buffer) - offset >= size:
            magic, version, kind, flags, seq, sim_us, mono_ns, length, crc = HEADER.unpack_from(
                buffer, offset
            )
            if magic != MAGIC or version != VERSION:
                raise ProtocolError(
                    f"bad magic or version at byte {self.bytes - len(buffer) + offset}"
                )
            if length > self._max or kind not in Kind.ALL:
                raise ProtocolError(f"bad length {length} or kind {kind}")
            end = offset + size + length
            if len(buffer) < end:
                break
            payload = bytes(buffer[offset + size : end])
            check = zlib.crc32(payload, zlib.crc32(bytes(buffer[offset : offset + _CHECKED])))
            offset = end
            if check & 0xFFFFFFFF != crc:
                self.corrupt += 1
                continue
            self.packets += 1
            out.append(Packet(kind, flags, seq, sim_us, mono_ns, payload))
        if offset:
            del buffer[:offset]
        return out

    @property
    def pending(self) -> int:
        """Bytes held for an incomplete packet."""
        return len(self._buffer)
