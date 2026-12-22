# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Mailboxes between the runtime and the PX4 link, and what travels through them.

Every crossing between a runtime thread and the link's I/O thread is one
:class:`~brain_vpa.contracts.buses.LatestValue` (a reference store and a reference load, no
lock, no wait). Each mailbox has exactly one writer:

=====================  ==========================  ======================================
mailbox                writer                      reader
=====================  ==========================  ======================================
``commands``           reflex thread (``write``)   link
``telemetry``          link                        fast and reflex threads (``observe``)
``status``             link                        anyone
``engage``             operator                    link
``operator_fallback``  operator                    link
``supervisor_fallback`` plant supervisor           link
=====================  ==========================  ======================================
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

from ...contracts.buses import LatestValue
from .clock import ClockEstimate, TimesyncEstimate

__all__ = [
    "HISTORY_SAMPLES",
    "ActuatorCommand",
    "Fallback",
    "LinkPorts",
    "LinkState",
    "LinkStatus",
    "Px4Telemetry",
]

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]


class LinkState(enum.Enum):
    """Where the offboard link stands."""

    WAITING = "waiting"  #: no autopilot heartbeat yet
    CONNECTED = "connected"  #: heartbeat seen; nothing is streamed until engage()
    ENGAGING = "engaging"  #: streaming hold setpoints, requesting OFFBOARD, then arming
    TAKEOFF = "takeoff"  #: offboard climb to the takeoff altitude
    ACTIVE = "active"  #: forwarding the runtime's commands
    LANDING = "landing"  #: PX4 land mode requested
    LANDED = "landed"  #: on the ground after a landing
    PREEMPTED = "preempted"  #: PX4 or the operator left offboard or disarmed; never re-engaged
    FAILED = "failed"  #: bring-up failed (a command was refused after all retries)


class Fallback(enum.IntEnum):
    """Override requested by the operator or the plant supervisor; the larger one wins."""

    NONE = 0
    HOVER = 1  #: zero velocity (faded over the cross-fade window), runtime commands ignored
    LAND = 2  #: PX4 land mode; the runtime does not get the vehicle back


@dataclass(frozen=True, slots=True)
class ActuatorCommand:
    """One executor output.

    Attributes:
        seq: increases by one per ``write``.
        t_us: time the executor wrote it [us].
        values: ``(v_x, v_y, v_z, yaw_rate)`` in the FLU heading frame [m/s, rad/s].
        yaw_enu: yaw of the pose the shield checked this command against [rad].
    """

    seq: int
    t_us: int
    values: tuple[float, float, float, float]
    yaw_enu: float


@dataclass(frozen=True, slots=True)
class Px4Telemetry:
    """One pose sample of the vehicle in the stack's frames.

    Attributes:
        rx_us: time the sample arrived, on the stack's clock [us].
        position_enu: position relative to the EKF origin [m].
        velocity_enu: world-frame velocity [m/s].
        attitude: quaternion ``(w, x, y, z)`` of the FLU body in ENU.
        yaw_enu: heading, counter-clockwise from east [rad].
        yaw_rate_enu: rate of ``yaw_enu`` [rad/s].
        px4_time_us: PX4's own timestamp of the sample (boot or epoch time) [us].
    """

    rx_us: int
    position_enu: Vec3
    velocity_enu: Vec3
    attitude: Quat
    yaw_enu: float
    yaw_rate_enu: float
    px4_time_us: int


@dataclass(frozen=True, slots=True)
class LinkStatus:
    """Snapshot of the link for the operator, the supervisor and the logs.

    ``px4_text`` is PX4's last ``STATUSTEXT`` (``"CRITICAL: Arming denied ..."``), ``clock``
    the map of PX4's clock onto the stack's and ``timesync`` its round-trip check
    (:mod:`~brain_vpa.embodiments.px4.clock`).
    """

    state: LinkState
    reason: str
    t_us: int
    heartbeat_rx_us: int | None = None
    telemetry_rx_us: int | None = None
    armed: bool = False
    main_mode: int = 0
    sub_mode: int = 0
    landed_state: int = 0
    battery_remaining: int = -1
    override: Fallback = Fallback.NONE
    override_reason: str = ""
    target_system: int = 0
    target_component: int = 0
    setpoints_sent: int = 0
    commands_forwarded: int = 0
    envelope_interventions: int = 0
    px4_text: str = ""
    clock: ClockEstimate | None = None
    timesync: TimesyncEstimate | None = None


#: Pose samples the link keeps for capture-time pairing (about 0.6 s of ``ODOMETRY`` at 100 Hz).
HISTORY_SAMPLES = 64


@dataclass(frozen=True, slots=True)
class LinkPorts:
    """The seven mailboxes of one adapter (see the module docstring for their writers).

    ``history`` holds the last :data:`HISTORY_SAMPLES` telemetry samples, oldest first, written
    by the link together with ``telemetry``: the adapter pairs a camera frame with the pose
    and state at its capture time from it (Milestone 14).
    """

    commands: LatestValue[ActuatorCommand | None]
    telemetry: LatestValue[Px4Telemetry | None]
    status: LatestValue[LinkStatus]
    engage: LatestValue[bool]
    operator_fallback: LatestValue[Fallback]
    supervisor_fallback: LatestValue[Fallback]
    history: LatestValue[tuple[Px4Telemetry, ...]]

    @staticmethod
    def create(*, enforce_ownership: bool = True) -> LinkPorts:
        def box(initial: object, name: str) -> LatestValue[object]:
            return LatestValue(initial, name=name, enforce_ownership=enforce_ownership)

        return LinkPorts(
            commands=box(None, "px4 commands"),  # type: ignore[arg-type]
            telemetry=box(None, "px4 telemetry"),  # type: ignore[arg-type]
            status=box(  # type: ignore[arg-type]
                LinkStatus(LinkState.WAITING, "waiting for an autopilot heartbeat", 0),
                "px4 link status",
            ),
            engage=box(False, "px4 engage request"),  # type: ignore[arg-type]
            operator_fallback=box(Fallback.NONE, "px4 operator fallback"),  # type: ignore[arg-type]
            supervisor_fallback=box(Fallback.NONE, "px4 supervisor fallback"),  # type: ignore[arg-type]
            history=box((), "px4 telemetry history"),  # type: ignore[arg-type]
        )
