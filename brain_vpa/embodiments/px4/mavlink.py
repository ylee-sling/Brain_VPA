# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Typed MAVLink 2 codec for the messages the PX4 adapter uses.

pymavlink does the wire format (framing, CRC with ``CRC_EXTRA``, sequence numbers, MAVLink 2
payload truncation). This module confines its untyped objects to two functions and exposes
frozen dataclasses instead, so the link and the fake PX4 are strictly typed and the MAVLink
library could be replaced in one place.

Units follow MAVLink: metres, metres per second, radians, radians per second; times are the
sender's boot time (``time_boot_ms``) or epoch time (``time_usec``). Frames are NED and FRD.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Any

from pymavlink.dialects.v20 import common as _mav

__all__ = [
    "MAV_AUTOPILOT_INVALID",
    "MAV_AUTOPILOT_PX4",
    "MAV_FRAME_BODY_FRD",
    "MAV_FRAME_BODY_NED",
    "MAV_FRAME_LOCAL_FRD",
    "MAV_FRAME_LOCAL_NED",
    "MAV_MODE_FLAG_CUSTOM_MODE_ENABLED",
    "MAV_MODE_FLAG_SAFETY_ARMED",
    "MAV_STATE_ACTIVE",
    "MAV_STATE_STANDBY",
    "MAV_TYPE_GCS",
    "MAV_TYPE_ONBOARD_CONTROLLER",
    "MAV_TYPE_QUADROTOR",
    "MSG_ID_ODOMETRY",
    "TYPE_MASK_VELOCITY_YAW_RATE",
    "AttitudeQuaternion",
    "Command",
    "CommandAck",
    "CommandLong",
    "ExtendedSysState",
    "Heartbeat",
    "Incoming",
    "LandedState",
    "LocalPositionNed",
    "MavResult",
    "MavlinkCodec",
    "Odometry",
    "Outgoing",
    "Px4MainMode",
    "Px4SubMode",
    "SetPositionTargetLocalNed",
    "Severity",
    "StatusText",
    "SysStatus",
    "Timesync",
    "px4_custom_mode",
    "px4_modes",
]

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]

MAV_FRAME_LOCAL_NED = 1
MAV_FRAME_BODY_NED = 8
MAV_FRAME_BODY_FRD = 12
MAV_FRAME_LOCAL_FRD = 20
MAV_TYPE_QUADROTOR = 2
MAV_TYPE_GCS = 6
MAV_TYPE_ONBOARD_CONTROLLER = 18
MAV_AUTOPILOT_INVALID = 8
MAV_AUTOPILOT_PX4 = 12
MAV_MODE_FLAG_CUSTOM_MODE_ENABLED = 1
MAV_MODE_FLAG_SAFETY_ARMED = 128
MAV_STATE_STANDBY = 3
MAV_STATE_ACTIVE = 4
MSG_ID_ODOMETRY = 331
#: ``SET_POSITION_TARGET_LOCAL_NED.type_mask`` that keeps velocity and yaw rate and ignores
#: position, acceleration and yaw: bits 0-2, 6-8 and 10 set (1 + 2 + 4 + 64 + 128 + 256 + 1024).
TYPE_MASK_VELOCITY_YAW_RATE = 1479


class Command(enum.IntEnum):
    """MAV_CMD values used by the adapter."""

    NAV_LAND = 21
    DO_SET_MODE = 176
    COMPONENT_ARM_DISARM = 400
    SET_MESSAGE_INTERVAL = 511


class MavResult(enum.IntEnum):
    ACCEPTED = 0
    TEMPORARILY_REJECTED = 1
    DENIED = 2
    UNSUPPORTED = 3
    FAILED = 4
    IN_PROGRESS = 5
    CANCELLED = 6


class Severity(enum.IntEnum):
    """``MAV_SEVERITY`` of a ``STATUSTEXT``: lower is more severe."""

    EMERGENCY = 0
    ALERT = 1
    CRITICAL = 2
    ERROR = 3
    WARNING = 4
    NOTICE = 5
    INFO = 6
    DEBUG = 7


class LandedState(enum.IntEnum):
    UNDEFINED = 0
    ON_GROUND = 1
    IN_AIR = 2
    TAKEOFF = 3
    LANDING = 4


class Px4MainMode(enum.IntEnum):
    """PX4 main modes as carried in ``HEARTBEAT.custom_mode``."""

    MANUAL = 1
    ALTCTL = 2
    POSCTL = 3
    AUTO = 4
    ACRO = 5
    OFFBOARD = 6
    STABILIZED = 7


class Px4SubMode(enum.IntEnum):
    """PX4 sub-modes of ``AUTO``."""

    NONE = 0
    READY = 1
    TAKEOFF = 2
    LOITER = 3
    MISSION = 4
    RTL = 5
    LAND = 6


def px4_custom_mode(main: int, sub: int = 0) -> int:
    """PX4's ``custom_mode`` word: main mode in bits 16-23, sub-mode in bits 24-31."""
    return ((int(main) & 0xFF) << 16) | ((int(sub) & 0xFF) << 24)


def px4_modes(custom_mode: int) -> tuple[int, int]:
    """``(main, sub)`` from PX4's ``custom_mode`` word."""
    return (int(custom_mode) >> 16) & 0xFF, (int(custom_mode) >> 24) & 0xFF


# ---------------------------------------------------------------------------
# Messages. ``src_system`` and ``src_component`` come from the MAVLink header and are
# ignored when encoding (the codec's own ids are used).
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Heartbeat:
    type: int
    autopilot: int
    base_mode: int
    custom_mode: int
    system_status: int
    src_system: int = 0
    src_component: int = 0

    @property
    def armed(self) -> bool:
        return bool(self.base_mode & MAV_MODE_FLAG_SAFETY_ARMED)

    @property
    def main_mode(self) -> int:
        return px4_modes(self.custom_mode)[0]

    @property
    def sub_mode(self) -> int:
        return px4_modes(self.custom_mode)[1]


@dataclass(frozen=True, slots=True)
class Odometry:
    """``ODOMETRY`` (331). Velocity and rates are expressed in ``child_frame_id``."""

    time_usec: int
    frame_id: int
    child_frame_id: int
    position: Vec3
    q: Quat
    velocity: Vec3
    body_rates: Vec3
    src_system: int = 0
    src_component: int = 0


@dataclass(frozen=True, slots=True)
class LocalPositionNed:
    time_boot_ms: int
    position: Vec3
    velocity: Vec3
    src_system: int = 0
    src_component: int = 0


@dataclass(frozen=True, slots=True)
class AttitudeQuaternion:
    """Attitude of FRD in NED and FRD body rates."""

    time_boot_ms: int
    q: Quat
    body_rates: Vec3
    src_system: int = 0
    src_component: int = 0


@dataclass(frozen=True, slots=True)
class ExtendedSysState:
    landed_state: int
    src_system: int = 0
    src_component: int = 0


@dataclass(frozen=True, slots=True)
class SysStatus:
    """Battery fields of ``SYS_STATUS``: millivolts, centiamperes, percent (-1 unknown)."""

    voltage_mv: int
    current_ca: int
    battery_remaining: int
    src_system: int = 0
    src_component: int = 0


@dataclass(frozen=True, slots=True)
class CommandAck:
    command: int
    result: int
    target_system: int
    target_component: int
    src_system: int = 0
    src_component: int = 0


@dataclass(frozen=True, slots=True)
class CommandLong:
    target_system: int
    target_component: int
    command: int
    confirmation: int
    params: tuple[float, float, float, float, float, float, float]
    src_system: int = 0
    src_component: int = 0


@dataclass(frozen=True, slots=True)
class SetPositionTargetLocalNed:
    time_boot_ms: int
    target_system: int
    target_component: int
    coordinate_frame: int
    type_mask: int
    position: Vec3
    velocity: Vec3
    acceleration: Vec3
    yaw: float
    yaw_rate: float
    src_system: int = 0
    src_component: int = 0


@dataclass(frozen=True, slots=True)
class StatusText:
    """``STATUSTEXT`` (253): a message for the operator, at most 50 characters. PX4 sends a
    longer text as consecutive chunks that share ``chunk_id`` (one id per text, counted up from
    0), with ``chunk_seq`` counting them from 0. A text of exactly 50 characters, or a multiple,
    ends in a full chunk, so nothing in a full chunk says whether another follows."""

    severity: int
    text: str
    chunk_id: int = 0
    chunk_seq: int = 0
    src_system: int = 0
    src_component: int = 0


@dataclass(frozen=True, slots=True)
class Timesync:
    """``TIMESYNC`` (111), in nanoseconds of each side's clock. A request carries ``tc1 = 0``
    and the sender's time in ``ts1``; the reply carries the responder's time in ``tc1`` and
    echoes ``ts1``."""

    tc1_ns: int
    ts1_ns: int
    src_system: int = 0
    src_component: int = 0


Incoming = (
    Heartbeat
    | Odometry
    | LocalPositionNed
    | AttitudeQuaternion
    | ExtendedSysState
    | SysStatus
    | CommandAck
    | CommandLong
    | SetPositionTargetLocalNed
    | StatusText
    | Timesync
)
Outgoing = Incoming

_NAN21 = [float("nan")] + [0.0] * 20


def _vec(msg: Any, *names: str) -> tuple[float, ...]:
    return tuple(float(getattr(msg, name)) for name in names)


def _to_typed(msg: Any) -> Incoming | None:
    kind = msg.get_type()
    head = {"src_system": int(msg.get_srcSystem()), "src_component": int(msg.get_srcComponent())}
    if kind == "HEARTBEAT":
        return Heartbeat(
            int(msg.type), int(msg.autopilot), int(msg.base_mode), int(msg.custom_mode),
            int(msg.system_status), **head,
        )  # fmt: skip
    if kind == "ODOMETRY":
        return Odometry(
            int(msg.time_usec), int(msg.frame_id), int(msg.child_frame_id),
            _vec(msg, "x", "y", "z"), tuple(float(v) for v in msg.q),  # type: ignore[arg-type]
            _vec(msg, "vx", "vy", "vz"), _vec(msg, "rollspeed", "pitchspeed", "yawspeed"),  # type: ignore[arg-type]
            **head,
        )  # fmt: skip
    if kind == "LOCAL_POSITION_NED":
        return LocalPositionNed(
            int(msg.time_boot_ms), _vec(msg, "x", "y", "z"), _vec(msg, "vx", "vy", "vz"),  # type: ignore[arg-type]
            **head,
        )  # fmt: skip
    if kind == "ATTITUDE_QUATERNION":
        return AttitudeQuaternion(
            int(msg.time_boot_ms), _vec(msg, "q1", "q2", "q3", "q4"),  # type: ignore[arg-type]
            _vec(msg, "rollspeed", "pitchspeed", "yawspeed"), **head,  # type: ignore[arg-type]
        )  # fmt: skip
    if kind == "EXTENDED_SYS_STATE":
        return ExtendedSysState(int(msg.landed_state), **head)
    if kind == "SYS_STATUS":
        return SysStatus(
            int(msg.voltage_battery), int(msg.current_battery), int(msg.battery_remaining), **head
        )
    if kind == "COMMAND_ACK":
        return CommandAck(
            int(msg.command), int(msg.result), int(msg.target_system), int(msg.target_component),
            **head,
        )  # fmt: skip
    if kind == "COMMAND_LONG":
        params = _vec(msg, *(f"param{i}" for i in range(1, 8)))
        return CommandLong(
            int(msg.target_system), int(msg.target_component), int(msg.command),
            int(msg.confirmation), params, **head,  # type: ignore[arg-type]
        )  # fmt: skip
    if kind == "STATUSTEXT":
        raw = msg.text
        text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
        return StatusText(
            int(msg.severity), text.split("\x00", 1)[0], int(getattr(msg, "id", 0)),
            int(getattr(msg, "chunk_seq", 0)), **head,
        )  # fmt: skip
    if kind == "TIMESYNC":
        return Timesync(int(msg.tc1), int(msg.ts1), **head)
    if kind == "SET_POSITION_TARGET_LOCAL_NED":
        return SetPositionTargetLocalNed(
            int(msg.time_boot_ms), int(msg.target_system), int(msg.target_component),
            int(msg.coordinate_frame), int(msg.type_mask), _vec(msg, "x", "y", "z"),  # type: ignore[arg-type]
            _vec(msg, "vx", "vy", "vz"), _vec(msg, "afx", "afy", "afz"),  # type: ignore[arg-type]
            float(msg.yaw), float(msg.yaw_rate), **head,
        )  # fmt: skip
    return None


def _to_wire(mav: Any, message: Outgoing) -> Any:
    if isinstance(message, Heartbeat):
        return mav.heartbeat_encode(
            message.type, message.autopilot, message.base_mode, message.custom_mode,
            message.system_status, 3,
        )  # fmt: skip
    if isinstance(message, Odometry):
        return mav.odometry_encode(
            message.time_usec, message.frame_id, message.child_frame_id, *message.position,
            list(message.q), *message.velocity, *message.body_rates, _NAN21, _NAN21, 0, 0, 100,
        )  # fmt: skip
    if isinstance(message, LocalPositionNed):
        return mav.local_position_ned_encode(
            message.time_boot_ms, *message.position, *message.velocity
        )
    if isinstance(message, AttitudeQuaternion):
        return mav.attitude_quaternion_encode(
            message.time_boot_ms, *message.q, *message.body_rates, [0.0, 0.0, 0.0, 0.0]
        )
    if isinstance(message, ExtendedSysState):
        return mav.extended_sys_state_encode(0, message.landed_state)
    if isinstance(message, SysStatus):
        return mav.sys_status_encode(
            0, 0, 0, 0, message.voltage_mv, message.current_ca, message.battery_remaining,
            0, 0, 0, 0, 0, 0, 0, 0, 0,
        )  # fmt: skip
    if isinstance(message, CommandAck):
        return mav.command_ack_encode(
            message.command, message.result, 0, 0, message.target_system, message.target_component
        )
    if isinstance(message, CommandLong):
        return mav.command_long_encode(
            message.target_system, message.target_component, message.command,
            message.confirmation, *message.params,
        )  # fmt: skip
    if isinstance(message, StatusText):
        text = message.text.encode("utf-8")[:50]
        return mav.statustext_encode(message.severity, text, message.chunk_id, message.chunk_seq)
    if isinstance(message, Timesync):
        return mav.timesync_encode(message.tc1_ns, message.ts1_ns)
    return mav.set_position_target_local_ned_encode(
        message.time_boot_ms, message.target_system, message.target_component,
        message.coordinate_frame, message.type_mask, *message.position, *message.velocity,
        *message.acceleration, message.yaw, message.yaw_rate,
    )  # fmt: skip


class MavlinkCodec:
    """MAVLink 2 encoder and decoder for one endpoint ``(system_id, component_id)``.

    Not thread-safe: one codec per thread that encodes or decodes (the link's I/O thread, or
    the fake vehicle).
    """

    def __init__(self, system_id: int, component_id: int) -> None:
        if not (0 < system_id < 256 and 0 < component_id < 256):
            raise ValueError("system and component ids must lie in 1..255")
        self.system_id = system_id
        self.component_id = component_id
        self._tx: Any = _mav.MAVLink(None, srcSystem=system_id, srcComponent=component_id)
        self._rx: Any = _mav.MAVLink(None)
        self._rx.robust_parsing = True
        self.bad_packets = 0
        self.ignored_messages = 0
        self.packets_sent = 0

    def encode(self, message: Outgoing) -> bytes:
        """One MAVLink 2 packet; advances the sequence number."""
        packet: bytes = bytes(_to_wire(self._tx, message).pack(self._tx))
        self._tx.seq = (self._tx.seq + 1) % 256
        self.packets_sent += 1
        return packet

    def decode(self, data: bytes) -> list[Incoming]:
        """Every complete packet in ``data`` (a datagram may hold several); packets with a bad
        checksum and message types the adapter does not use are counted and dropped."""
        out: list[Incoming] = []
        for msg in self._rx.parse_buffer(data) or ():
            if msg.get_type() == "BAD_DATA":
                self.bad_packets += 1
                continue
            typed = _to_typed(msg)
            if typed is None:
                self.ignored_messages += 1
            else:
                out.append(typed)
        return out
