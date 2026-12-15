# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Deterministic fake PX4 for tests and dry runs, and a lockstep loopback plant.

:class:`FakePx4Vehicle` speaks real MAVLink 2 through the same codec as the link and models
what the adapter relies on, in PX4's frames (NED, FRD):

* a vehicle whose velocity and yaw rate follow the commanded ones through a dead time and a
  first-order lag (the mock plant's model), with a quasi-static tilt from the acceleration so
  that attitude and body-frame velocities are not trivial;
* the telemetry PX4 streams on its onboard link: ``HEARTBEAT``, ``ODOMETRY`` (local NED pose,
  body FRD velocity), ``LOCAL_POSITION_NED``, ``ATTITUDE_QUATERNION``, ``EXTENDED_SYS_STATE``
  and ``SYS_STATUS``, with ``SET_MESSAGE_INTERVAL`` support;
* offboard semantics: OFFBOARD is granted only while setpoints stream; setpoints that stop for
  ``offboard_loss_timeout_us`` trigger a failsafe to land or hold (PX4's ``COM_OF_LOSS_T``);
  ``MAV_CMD_NAV_LAND`` lands, and the vehicle disarms on the ground;
* operator hooks: a mode change or disarm from outside, refused arming, refused landing.

It is not a flight model: there is no thrust, drag, wind, battery or failure model, and a
vehicle disarmed in the air keeps its altitude. Its purpose is the protocol and the frames.

:class:`LoopbackPx4Plant` wires adapter, link and fake vehicle in one thread and advances
them in virtual time, so the full stack runs against "PX4" under the lockstep runner.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from ...contracts.clock import ManualClock
from ...contracts.packets import InterfaceSpec
from ...contracts.world import Observation, ShieldObservation
from ...numerics import wrap_angle
from .adapter import PX4SITLPlantAdapter
from .config import Px4SitlConfig
from .frames import quaternion_to_matrix
from .link import Px4Link
from .mavlink import (
    MAV_AUTOPILOT_INVALID,
    MAV_AUTOPILOT_PX4,
    MAV_FRAME_BODY_FRD,
    MAV_FRAME_LOCAL_NED,
    MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
    MAV_MODE_FLAG_SAFETY_ARMED,
    MAV_STATE_ACTIVE,
    MAV_STATE_STANDBY,
    MAV_TYPE_QUADROTOR,
    MSG_ID_ODOMETRY,
    TYPE_MASK_VELOCITY_YAW_RATE,
    AttitudeQuaternion,
    Command,
    CommandAck,
    CommandLong,
    ExtendedSysState,
    Heartbeat,
    LandedState,
    LocalPositionNed,
    MavlinkCodec,
    MavResult,
    Odometry,
    Outgoing,
    Px4MainMode,
    Px4SubMode,
    SetPositionTargetLocalNed,
    SysStatus,
    px4_custom_mode,
)
from .perception import Perception, make_perception

__all__ = ["FakePx4Config", "FakePx4Vehicle", "LoopbackPx4Plant"]

F64 = npt.NDArray[np.float64]
_GRAVITY = 9.81
#: MAVLink message ids of the streams the fake can rate-control.
_STREAM_IDS = {
    "heartbeat": 0,
    "sys_status": 1,
    "local_position": 32,
    "attitude": 31,
    "extended_sys_state": 245,
    "odometry": MSG_ID_ODOMETRY,
}
_FORCE_DISARM = 21196.0


@dataclass(frozen=True, slots=True, kw_only=True)
class FakePx4Config:
    """Fake vehicle parameters. Times are integer microseconds, angles radians.

    Attributes:
        system_id, component_id: the autopilot's MAVLink ids.
        start_ned: initial position (on the ground at ``z = 0``) [m].
        yaw_ned_rad: initial heading, clockwise from north.
        t_dead_us, t_lag_us: dead time and first-order lag of the velocity response.
        physics_step_us: integration step.
        *_period_us: default stream periods (0 disables a stream).
        offboard_entry_timeout_us: setpoints must be this fresh to enter OFFBOARD.
        offboard_loss_timeout_us: setpoint silence that triggers the offboard failsafe.
        offboard_loss_action: ``"land"`` or ``"hold"``.
        land_speed_mps: descent speed of the land mode.
        disarm_after_landing_us: auto-disarm delay on the ground after a flight.
        max_tilt_rad: tilt limit of the attitude model.
    """

    system_id: int = 1
    component_id: int = 1
    start_ned: tuple[float, float, float] = (0.0, 0.0, 0.0)
    yaw_ned_rad: float = 0.0
    t_dead_us: int = 240_000
    t_lag_us: int = 500_000
    physics_step_us: int = 1_000
    heartbeat_period_us: int = 1_000_000
    odometry_period_us: int = 33_000
    local_position_period_us: int = 33_000
    attitude_period_us: int = 20_000
    extended_sys_state_period_us: int = 200_000
    sys_status_period_us: int = 500_000
    offboard_entry_timeout_us: int = 500_000
    offboard_loss_timeout_us: int = 1_000_000
    offboard_loss_action: str = "land"
    land_speed_mps: float = 0.7
    disarm_after_landing_us: int = 2_000_000
    max_tilt_rad: float = 0.6

    def __post_init__(self) -> None:
        if self.physics_step_us <= 0 or self.t_dead_us < 0 or self.t_lag_us < 0:
            raise ValueError("physics step must be positive, dead time and lag non-negative")
        if self.offboard_loss_action not in ("land", "hold"):
            raise ValueError("offboard_loss_action must be 'land' or 'hold'")


@dataclass(frozen=True, slots=True)
class _Desired:
    t_us: int
    velocity: tuple[float, float, float]
    yaw_rate: float


class FakePx4Vehicle:
    """Sans-IO fake PX4 (see the module docstring).

    ``receive`` takes datagrams from the companion; ``step`` advances the vehicle to a time
    and returns the datagrams PX4 would have sent by then (telemetry and acknowledgements).
    """

    def __init__(self, cfg: FakePx4Config | None = None) -> None:
        self.cfg = cfg if cfg is not None else FakePx4Config()
        c = self.cfg
        self._codec = MavlinkCodec(c.system_id, c.component_id)
        self._t_us: int | None = None
        self._boot_us = 0
        self._position = np.array(c.start_ned, dtype=np.float64)
        self._velocity = np.zeros(3, dtype=np.float64)
        self._accel = np.zeros(3, dtype=np.float64)
        self._yaw = float(c.yaw_ned_rad)
        self._yaw_rate = 0.0
        self.armed = False
        self.main_mode = int(Px4MainMode.AUTO)
        self.sub_mode = int(Px4SubMode.LOITER)
        self._setpoint: tuple[tuple[float, float, float], float] | None = None
        self._setpoint_rx_us: int | None = None
        self._queue: deque[_Desired] = deque()
        self._has_flown = False
        self._ground_since_us: int | None = None
        self._outbox: list[bytes] = []
        self._periods = {
            "heartbeat": c.heartbeat_period_us,
            "odometry": c.odometry_period_us,
            "local_position": c.local_position_period_us,
            "attitude": c.attitude_period_us,
            "extended_sys_state": c.extended_sys_state_period_us,
            "sys_status": c.sys_status_period_us,
        }
        self._defaults = dict(self._periods)
        self._due: dict[str, int] = {}
        # Test hooks and logs.
        self.deny_arming = False
        self.refuse_land = False
        self.setpoints: list[tuple[int, SetPositionTargetLocalNed]] = []
        self.commands: list[tuple[int, CommandLong]] = []
        self.companion_heartbeats = 0
        self.rejected_setpoints = 0
        self.failsafes: list[tuple[int, str]] = []

    # -- ground truth (NED) ------------------------------------------------------------------
    @property
    def now_us(self) -> int | None:
        return self._t_us

    @property
    def position_ned(self) -> F64:
        return self._position.copy()

    @property
    def velocity_ned(self) -> F64:
        return self._velocity.copy()

    @property
    def yaw_ned(self) -> float:
        return self._yaw

    @property
    def yaw_rate_ned(self) -> float:
        return self._yaw_rate

    @property
    def altitude_m(self) -> float:
        return -float(self._position[2])

    @property
    def on_ground(self) -> bool:
        return bool(self._position[2] >= 0.0 and self._velocity[2] >= 0.0)

    @property
    def landed_state(self) -> LandedState:
        if self.on_ground:
            return LandedState.ON_GROUND
        land = self.main_mode == Px4MainMode.AUTO and self.sub_mode == Px4SubMode.LAND
        return LandedState.LANDING if land else LandedState.IN_AIR

    def stream_period_us(self, name: str) -> int:
        return self._periods[name]

    def attitude(self) -> tuple[float, float, float]:
        """Roll, pitch and yaw (ZYX) of the FRD body in NED [rad]."""
        a_n, a_e = float(self._accel[0]), float(self._accel[1])
        forward = math.cos(self._yaw) * a_n + math.sin(self._yaw) * a_e
        right = -math.sin(self._yaw) * a_n + math.cos(self._yaw) * a_e
        limit = self.cfg.max_tilt_rad
        pitch = min(max(math.atan2(-forward, _GRAVITY), -limit), limit)
        roll = min(max(math.atan2(right, _GRAVITY), -limit), limit)
        return roll, pitch, self._yaw

    def quaternion(self) -> tuple[float, float, float, float]:
        roll, pitch, yaw = self.attitude()
        cr, sr = math.cos(roll / 2), math.sin(roll / 2)
        cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
        cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
        return (
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        )

    def body_rates(self) -> tuple[float, float, float]:
        """FRD body rates of a vehicle that only turns about its yaw axis [rad/s]."""
        roll, pitch, _ = self.attitude()
        r = self._yaw_rate
        return (
            -r * math.sin(pitch),
            r * math.cos(pitch) * math.sin(roll),
            r * math.cos(pitch) * math.cos(roll),
        )

    # -- operator hooks ----------------------------------------------------------------------
    def operator_set_mode(self, main: int, sub: int = 0) -> None:
        """A mode change from outside the companion (RC switch, ground station)."""
        self.main_mode, self.sub_mode = int(main), int(sub)

    def operator_disarm(self) -> None:
        self.armed = False

    # -- I/O ---------------------------------------------------------------------------------
    def receive(self, data: bytes, now_us: int) -> None:
        for message in self._codec.decode(data):
            if isinstance(message, Heartbeat):
                if message.autopilot == MAV_AUTOPILOT_INVALID:
                    self.companion_heartbeats += 1
            elif isinstance(message, SetPositionTargetLocalNed):
                self._on_setpoint(message, now_us)
            elif isinstance(message, CommandLong):
                self._on_command(message, now_us)

    def step(self, now_us: int) -> list[bytes]:
        """Advance to ``now_us``; returns what PX4 sent meanwhile."""
        dt = self.cfg.physics_step_us
        if self._t_us is None:
            self._t_us = self._boot_us = now_us
            self._due = {name: now_us for name in self._periods}
            self._emit(now_us)
        while self._t_us + dt <= now_us:
            self._t_us += dt
            self._physics(self._t_us, dt)
            self._emit(self._t_us)
        out, self._outbox = self._outbox, []
        return out

    # -- commands ----------------------------------------------------------------------------
    def _addressed(self, target_system: int, target_component: int) -> bool:
        return target_system == self.cfg.system_id and target_component in (
            0,
            self.cfg.component_id,
        )

    def _on_setpoint(self, message: SetPositionTargetLocalNed, now_us: int) -> None:
        if not self._addressed(message.target_system, message.target_component):
            return
        self.setpoints.append((now_us, message))
        values = (*message.velocity, message.yaw_rate)
        if (
            message.coordinate_frame != MAV_FRAME_LOCAL_NED
            or message.type_mask != TYPE_MASK_VELOCITY_YAW_RATE
            or not all(math.isfinite(v) for v in values)
        ):
            self.rejected_setpoints += 1
            return
        self._setpoint = (message.velocity, message.yaw_rate)
        self._setpoint_rx_us = now_us

    def _setpoints_fresh(self, now_us: int, timeout_us: int) -> bool:
        return self._setpoint_rx_us is not None and now_us - self._setpoint_rx_us <= timeout_us

    def _on_command(self, message: CommandLong, now_us: int) -> None:
        if not self._addressed(message.target_system, message.target_component):
            return
        self.commands.append((now_us, message))
        result = self._execute(message, now_us)
        ack = CommandAck(message.command, int(result), message.src_system, message.src_component)
        self._outbox.append(self._codec.encode(ack))

    def _execute(self, message: CommandLong, now_us: int) -> MavResult:
        p = message.params
        if message.command == Command.DO_SET_MODE:
            main, sub = int(p[1]), int(p[2])
            if main == Px4MainMode.OFFBOARD and not self._setpoints_fresh(
                now_us, self.cfg.offboard_entry_timeout_us
            ):
                return MavResult.TEMPORARILY_REJECTED
            if main not in {int(mode) for mode in Px4MainMode}:
                return MavResult.DENIED
            self.main_mode, self.sub_mode = main, sub
            return MavResult.ACCEPTED
        if message.command == Command.COMPONENT_ARM_DISARM:
            if p[0] >= 0.5:
                if self.armed:
                    return MavResult.ACCEPTED
                if self.deny_arming:
                    return MavResult.DENIED
                if self.main_mode == Px4MainMode.OFFBOARD and not self._setpoints_fresh(
                    now_us, self.cfg.offboard_entry_timeout_us
                ):
                    return MavResult.DENIED
                self.armed = True
                return MavResult.ACCEPTED
            if self.on_ground or p[1] == _FORCE_DISARM:
                self.armed = False
                return MavResult.ACCEPTED
            return MavResult.DENIED
        if message.command == Command.NAV_LAND:
            if self.refuse_land:
                return MavResult.DENIED
            self.main_mode, self.sub_mode = int(Px4MainMode.AUTO), int(Px4SubMode.LAND)
            return MavResult.ACCEPTED
        if message.command == Command.SET_MESSAGE_INTERVAL:
            names = [name for name, ident in _STREAM_IDS.items() if ident == int(p[0])]
            if not names:
                return MavResult.UNSUPPORTED
            interval = int(p[1])
            period = self._defaults[names[0]] if interval == 0 else max(interval, 0)
            self._periods[names[0]] = period
            self._due[names[0]] = now_us
            return MavResult.ACCEPTED
        return MavResult.UNSUPPORTED

    # -- vehicle -----------------------------------------------------------------------------
    def _desired(self, now_us: int) -> tuple[tuple[float, float, float], float]:
        if self.main_mode == Px4MainMode.OFFBOARD and not self._setpoints_fresh(
            now_us, self.cfg.offboard_loss_timeout_us
        ):
            if self.cfg.offboard_loss_action == "land":
                self.main_mode, self.sub_mode = int(Px4MainMode.AUTO), int(Px4SubMode.LAND)
            else:
                self.main_mode, self.sub_mode = int(Px4MainMode.AUTO), int(Px4SubMode.LOITER)
            self.failsafes.append((now_us, f"offboard loss: {self.cfg.offboard_loss_action}"))
        if not self.armed:
            return (0.0, 0.0, 0.0), 0.0
        if self.main_mode == Px4MainMode.OFFBOARD and self._setpoint is not None:
            return self._setpoint
        if self.main_mode == Px4MainMode.AUTO and self.sub_mode == Px4SubMode.LAND:
            return (0.0, 0.0, self.cfg.land_speed_mps), 0.0
        return (0.0, 0.0, 0.0), 0.0

    def _physics(self, now_us: int, dt_us: int) -> None:
        cfg = self.cfg
        velocity, yaw_rate = self._desired(now_us)
        last = self._queue[-1] if self._queue else None
        if last is None or last.velocity != velocity or last.yaw_rate != yaw_rate:
            self._queue.append(_Desired(now_us, velocity, yaw_rate))
        while len(self._queue) > 1 and self._queue[1].t_us + cfg.t_dead_us <= now_us:
            self._queue.popleft()
        active = self._queue[0]
        if active.t_us + cfg.t_dead_us > now_us:
            command, command_rate = np.zeros(3), 0.0
        else:
            command, command_rate = np.asarray(active.velocity, dtype=np.float64), active.yaw_rate
        dt = dt_us / 1e6
        gain = 1.0 if cfg.t_lag_us <= 0 else 1.0 - math.exp(-dt_us / cfg.t_lag_us)
        previous = self._velocity.copy()
        self._velocity = self._velocity + gain * (command - self._velocity)
        self._yaw_rate += gain * (command_rate - self._yaw_rate)
        self._position = self._position + self._velocity * dt
        if self._position[2] >= 0.0 and self._velocity[2] >= 0.0:  # on the ground
            self._position[2] = 0.0
            self._velocity[:] = 0.0
            self._yaw_rate = 0.0
        self._accel = (self._velocity - previous) / dt
        self._yaw = wrap_angle(self._yaw + self._yaw_rate * dt)
        if self.altitude_m > 0.1:
            self._has_flown = True
        if self.armed and self.on_ground and self._has_flown:
            if self._ground_since_us is None:
                self._ground_since_us = now_us
            elif now_us - self._ground_since_us >= cfg.disarm_after_landing_us:
                self.armed, self._has_flown, self._ground_since_us = False, False, None
        else:
            self._ground_since_us = None

    def _emit(self, now_us: int) -> None:
        for name, period in self._periods.items():
            if period <= 0 or now_us < self._due[name]:
                continue
            self._due[name] = max(self._due[name] + period, now_us + 1)
            self._outbox.append(self._codec.encode(self._message(name, now_us)))

    def _message(self, name: str, now_us: int) -> Outgoing:
        boot_us = now_us - self._boot_us
        boot_ms = (boot_us // 1000) & 0xFFFF_FFFF
        position = (float(self._position[0]), float(self._position[1]), float(self._position[2]))
        velocity = (float(self._velocity[0]), float(self._velocity[1]), float(self._velocity[2]))
        if name == "heartbeat":
            base = MAV_MODE_FLAG_CUSTOM_MODE_ENABLED | (
                MAV_MODE_FLAG_SAFETY_ARMED if self.armed else 0
            )
            return Heartbeat(
                MAV_TYPE_QUADROTOR,
                MAV_AUTOPILOT_PX4,
                base,
                px4_custom_mode(self.main_mode, self.sub_mode),
                MAV_STATE_ACTIVE if self.armed else MAV_STATE_STANDBY,
            )
        if name == "odometry":
            q = self.quaternion()
            body = quaternion_to_matrix(np.asarray(q)).T @ self._velocity
            return Odometry(
                time_usec=boot_us,
                frame_id=MAV_FRAME_LOCAL_NED,
                child_frame_id=MAV_FRAME_BODY_FRD,
                position=position,
                q=q,
                velocity=(float(body[0]), float(body[1]), float(body[2])),
                body_rates=self.body_rates(),
            )
        if name == "local_position":
            return LocalPositionNed(boot_ms, position, velocity)
        if name == "attitude":
            return AttitudeQuaternion(boot_ms, self.quaternion(), self.body_rates())
        if name == "extended_sys_state":
            return ExtendedSysState(int(self.landed_state))
        return SysStatus(voltage_mv=16_200, current_ca=1_200, battery_remaining=87)


class LoopbackPx4Plant:
    """Adapter, link and fake vehicle in one thread, advanced in virtual time.

    It is the ``Plant`` (and the actuator port) of a lockstep stack: ``observe``,
    ``shield_observation`` and ``write`` go to the adapter, and ``step`` delivers the
    datagrams between link and vehicle every ``substep_us`` (the I/O thread's poll period).

    Args:
        adapter, link, vehicle: the three parts; ``link`` must use ``adapter.ports``.
        t0_us: current virtual time.
        substep_us: delivery and poll period [us].
    """

    def __init__(
        self,
        adapter: PX4SITLPlantAdapter,
        link: Px4Link,
        vehicle: FakePx4Vehicle,
        *,
        t0_us: int = 0,
        substep_us: int = 1_000,
    ) -> None:
        if substep_us <= 0:
            raise ValueError("substep_us must be positive")
        self.adapter = adapter
        self.link = link
        self.vehicle = vehicle
        self._t = t0_us
        self._substep = substep_us
        #: Fault injection: drop every datagram from PX4 (downlink) or to PX4 (uplink).
        self.drop_downlink = False
        self.drop_uplink = False
        self.downlink_datagrams = 0
        self.uplink_datagrams = 0

    @classmethod
    def create(
        cls,
        spec: InterfaceSpec,
        cfg: Px4SitlConfig | None = None,
        *,
        vehicle: FakePx4Config | None = None,
        perception: Perception | None = None,
        t0_us: int = 0,
        enforce_ownership: bool = True,
    ) -> LoopbackPx4Plant:
        config = cfg if cfg is not None else Px4SitlConfig()
        source = perception if perception is not None else make_perception(spec, config.perception)
        adapter = PX4SITLPlantAdapter(spec, source, enforce_ownership=enforce_ownership)
        return cls(
            adapter,
            Px4Link(config, adapter.ports),
            FakePx4Vehicle(vehicle),
            t0_us=t0_us,
            substep_us=config.link.poll_period_us,
        )

    @property
    def now_us(self) -> int:
        return self._t

    # -- Plant protocol ----------------------------------------------------------------------
    def observe(self, now_us: int) -> Observation:
        return self.adapter.observe(now_us)

    def shield_observation(self) -> ShieldObservation:
        return self.adapter.shield_observation()

    def write(self, command: npt.NDArray[Any], t_us: int) -> None:
        self.adapter.write(command, t_us)

    def step(self, dt_us: int) -> None:
        self.advance_to(self._t + dt_us)

    # -- driving -----------------------------------------------------------------------------
    def advance_to(self, end_us: int, clock: ManualClock | None = None) -> None:
        """Deliver datagrams and poll the link up to ``end_us`` (moving ``clock`` along)."""
        while self._t < end_us:
            self._t = min(end_us, self._t + self._substep)
            if clock is not None:
                clock.set(self._t)
            for packet in self.vehicle.step(self._t):
                if not self.drop_downlink:
                    self.downlink_datagrams += 1
                    self.link.receive(packet, self._t)
            for packet in self.link.poll(self._t):
                if not self.drop_uplink:
                    self.uplink_datagrams += 1
                    self.vehicle.receive(packet, self._t)

    def run_until(
        self, condition: Callable[[], bool], timeout_us: int, clock: ManualClock | None = None
    ) -> bool:
        """Advance substep by substep until ``condition()`` holds or ``timeout_us`` passes."""
        deadline = self._t + timeout_us
        while not condition():
            if self._t >= deadline:
                return False
            self.advance_to(self._t + self._substep, clock)
        return True
