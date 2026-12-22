# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""PX4 SITL plant adapter: frames, MAVLink codec, offboard link, fallbacks, full stack.

No PX4 binary is needed. The link runs against :class:`FakePx4Vehicle`, which speaks real
MAVLink 2, either in virtual time (:class:`LoopbackPx4Plant`, deterministic) or over loopback
UDP with the real I/O thread.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
import torch
from conftest import rng_for

from brain_vpa.amygdala.shield import BarrierShield
from brain_vpa.app.assembly import attach_governor, build_stack, cortex_service
from brain_vpa.association.projectors import GoalProjector
from brain_vpa.basal_ganglia.escalation import LadderConfig
from brain_vpa.config import BusConfig, StackConfig, default_shield_set
from brain_vpa.contracts import InterfaceSpec
from brain_vpa.contracts.buses import LatestValue
from brain_vpa.contracts.clock import ManualClock, SystemMonotonicClock
from brain_vpa.contracts.packets import InterruptCause, manipulator_spec
from brain_vpa.contracts.world import Pose, ShieldObservation
from brain_vpa.cortex.planner import MockCortex
from brain_vpa.cortex.text import HashTextEncoder
from brain_vpa.drivers.fake_px4_udp import FakePx4UdpServer
from brain_vpa.drivers.mavlink_udp import MavlinkUdpDriver, parse_connection
from brain_vpa.embodiments.px4 import frames
from brain_vpa.embodiments.px4.adapter import PX4SITLPlantAdapter, state_from_telemetry
from brain_vpa.embodiments.px4.config import (
    PerceptionConfig,
    Px4LinkConfig,
    Px4SitlConfig,
    SafetyEnvelope,
)
from brain_vpa.embodiments.px4.fake import FakePx4Config, FakePx4Vehicle, LoopbackPx4Plant
from brain_vpa.embodiments.px4.link import Px4Link, apply_envelope
from brain_vpa.embodiments.px4.mavlink import (
    MAV_AUTOPILOT_PX4,
    MAV_FRAME_BODY_FRD,
    MAV_FRAME_LOCAL_NED,
    MAV_TYPE_QUADROTOR,
    TYPE_MASK_VELOCITY_YAW_RATE,
    AttitudeQuaternion,
    Command,
    CommandAck,
    CommandLong,
    ExtendedSysState,
    Heartbeat,
    LocalPositionNed,
    MavlinkCodec,
    Odometry,
    Px4MainMode,
    Px4SubMode,
    SetPositionTargetLocalNed,
    SysStatus,
    px4_custom_mode,
    px4_modes,
)
from brain_vpa.embodiments.px4.perception import (
    ExternalPerception,
    KnownMapPerception,
    depth_scan_points,
)
from brain_vpa.embodiments.px4.ports import Fallback, LinkState
from brain_vpa.embodiments.px4.supervisor import PlantSupervisor
from brain_vpa.embodiments.quadrotor import MockQuadrotor
from brain_vpa.models import ModelConfig
from brain_vpa.numerics import rot_z, wrap_angle
from brain_vpa.runtime.cortex_link import InlineCortexLink
from brain_vpa.verification.source_scan import blocking_constructs, fast_path_files, scan_fast_path

REPO = Path(__file__).resolve().parents[1]
F64 = npt.NDArray[np.float64]


def _cfg(*, safety: SafetyEnvelope | None = None, **link: Any) -> Px4SitlConfig:
    """Adapter configuration with a short bring-up (0.2 s prestream, 0.8 m takeoff)."""
    fields: dict[str, Any] = {"prestream_us": 200_000, "takeoff_altitude_m": 0.8}
    fields.update(link)
    return Px4SitlConfig(
        link=Px4LinkConfig(**fields), safety=safety if safety is not None else SafetyEnvelope()
    )


def _loopback(
    spec: InterfaceSpec,
    cfg: Px4SitlConfig | None = None,
    vehicle: FakePx4Config | None = None,
) -> tuple[LoopbackPx4Plant, ManualClock]:
    clock = ManualClock()
    plant = LoopbackPx4Plant.create(spec, cfg or _cfg(), vehicle=vehicle, t0_us=clock.now_us())
    return plant, clock


def _active(plant: LoopbackPx4Plant, clock: ManualClock) -> None:
    assert plant.run_until(lambda: plant.link.state is LinkState.CONNECTED, 2_000_000, clock)
    plant.adapter.engage()
    assert plant.run_until(lambda: plant.link.state is LinkState.ACTIVE, 10_000_000, clock), (
        plant.link.reason
    )


def _fly(
    plant: LoopbackPx4Plant,
    clock: ManualClock,
    command: Callable[[int], tuple[float, float, float, float]] | tuple[float, ...],
    duration_us: int,
    log: list[tuple[int, tuple[float, ...], float]] | None = None,
) -> None:
    """Stand in for the reflex tier: sense, then write, every 10 ms."""
    end = plant.now_us + duration_us
    while plant.now_us < end:
        values = command(plant.now_us) if callable(command) else command
        yaw = plant.shield_observation().pose.yaw_rad
        plant.write(np.asarray(values, dtype=np.float64), plant.now_us)
        if log is not None:
            log.append((plant.now_us, tuple(values), yaw))
        plant.advance_to(plant.now_us + 10_000, clock)


def _setpoints(
    plant: LoopbackPx4Plant, since_us: int = 0
) -> list[tuple[int, SetPositionTargetLocalNed]]:
    return [(t, m) for t, m in plant.vehicle.setpoints if t >= since_us]


def _vector(message: SetPositionTargetLocalNed) -> F64:
    return np.array([*message.velocity, message.yaw_rate])


# ===========================================================================
# Frames
# ===========================================================================
def test_frame_maps_are_involutions_and_yaw_conventions_match() -> None:
    v = np.array([1.0, 2.0, 3.0])
    assert np.array_equal(frames.swap_enu_ned(frames.swap_enu_ned(v)), v)
    assert np.array_equal(frames.swap_enu_ned(v), [2.0, 1.0, -3.0])
    assert np.array_equal(frames.swap_flu_frd(v), [1.0, -2.0, -3.0])
    # PX4 facing north (yaw 0) is the stack facing +y (yaw pi/2); facing east is yaw 0.
    assert math.isclose(frames.yaw_enu_from_ned(0.0), math.pi / 2)
    assert math.isclose(frames.yaw_enu_from_ned(math.pi / 2), 0.0, abs_tol=1e-12)
    for yaw in np.linspace(-3.0, 3.0, 13):
        assert math.isclose(
            wrap_angle(frames.yaw_ned_from_enu(frames.yaw_enu_from_ned(yaw)) - yaw),
            0.0,
            abs_tol=1e-12,
        )


def test_quaternions_attitudes_and_yaw_rates() -> None:
    rng = rng_for(40)
    for _ in range(50):
        q = rng.normal(size=4)
        q = q / np.linalg.norm(q) * (1.0 if q[0] >= 0 else -1.0)
        back = frames.matrix_to_quaternion(frames.quaternion_to_matrix(q))
        np.testing.assert_allclose(back, q, atol=1e-12)
    # A pure heading: the ENU <- FLU attitude is the mock plant's (cos(y/2), 0, 0, sin(y/2)).
    for yaw_ned in (0.0, 0.7, -2.5):
        q_ned = np.array([math.cos(yaw_ned / 2), 0.0, 0.0, math.sin(yaw_ned / 2)])
        yaw_enu = frames.yaw_enu_from_ned(yaw_ned)
        expected = np.array([math.cos(yaw_enu / 2), 0.0, 0.0, math.sin(yaw_enu / 2)])
        got = frames.attitude_enu_flu(q_ned)
        np.testing.assert_allclose(got * np.sign(got[0] * expected[0]), expected, atol=1e-12)
    # Euler angles and the yaw-rate inversion agree with the fake vehicle's attitude model.
    vehicle = FakePx4Vehicle()
    vehicle._accel = np.array([2.0, -1.0, 0.0])  # tilted: accelerating north-west
    vehicle._yaw, vehicle._yaw_rate = 0.4, -0.3
    roll, pitch, yaw = frames.euler_ned(np.asarray(vehicle.quaternion()))
    np.testing.assert_allclose((roll, pitch, yaw), vehicle.attitude(), atol=1e-12)
    assert abs(roll) > 0.05 and abs(pitch) > 0.05
    rate = frames.yaw_rate_ned(roll, pitch, np.asarray(vehicle.body_rates()))
    assert math.isclose(rate, -0.3, abs_tol=1e-12)


def test_commands_map_to_the_world_velocity_the_shield_checked() -> None:
    # Facing east (yaw 0): forward is +east; facing north (pi/2): forward is +north.
    np.testing.assert_allclose(
        frames.command_to_local_ned(np.array([1.0, 0.0, 0.0, 0.0]), 0.0),
        [0.0, 1.0, 0.0, 0.0],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        frames.command_to_local_ned(np.array([1.0, 0.0, 0.0, 0.0]), math.pi / 2),
        [1.0, 0.0, 0.0, 0.0],
        atol=1e-12,
    )
    # Left is +north when facing east; up is -down; a counter-clockwise turn is negative in NED.
    np.testing.assert_allclose(
        frames.command_to_local_ned(np.array([0.0, 2.0, 0.5, 0.3]), 0.0),
        [2.0, 0.0, -0.5, -0.3],
        atol=1e-12,
    )
    rng = rng_for(41)
    for _ in range(20):
        command, yaw = rng.normal(size=4), float(rng.uniform(-math.pi, math.pi))
        local = frames.command_to_local_ned(command, yaw)
        world = rot_z(yaw) @ command[:3]
        np.testing.assert_allclose(frames.swap_enu_ned(local[:3]), world, atol=1e-12)


# ===========================================================================
# MAVLink codec
# ===========================================================================
def test_codec_round_trips_every_message_the_adapter_uses() -> None:
    px4, companion = MavlinkCodec(1, 1), MavlinkCodec(1, 191)
    messages = [
        Heartbeat(MAV_TYPE_QUADROTOR, MAV_AUTOPILOT_PX4, 129, px4_custom_mode(6), 4),
        Odometry(123_456, MAV_FRAME_LOCAL_NED, MAV_FRAME_BODY_FRD, (1.5, -2.25, -1.0),
                 (0.5, 0.5, -0.5, 0.5), (0.25, 0.125, -0.5), (0.0, 0.0625, -0.25)),
        LocalPositionNed(77, (1.0, 2.0, -3.0), (0.5, -0.5, 0.0)),
        AttitudeQuaternion(78, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.5)),
        ExtendedSysState(2),
        SysStatus(16_200, 1_200, 87),
        CommandAck(int(Command.DO_SET_MODE), 0, 1, 191),
        CommandLong(1, 1, int(Command.COMPONENT_ARM_DISARM), 2, (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
        SetPositionTargetLocalNed(42, 1, 1, MAV_FRAME_LOCAL_NED, TYPE_MASK_VELOCITY_YAW_RATE,
                                  (0.0, 0.0, 0.0), (0.5, -1.25, 0.125), (0.0, 0.0, 0.0), 0.0, -0.75),
    ]  # fmt: skip
    for message in messages:
        sender = companion if isinstance(message, (CommandLong, SetPositionTargetLocalNed)) else px4
        decoded = MavlinkCodec(9, 9).decode(sender.encode(message))
        assert len(decoded) == 1
        expected = type(message)(  # type: ignore[call-arg]
            *[getattr(message, f) for f in message.__dataclass_fields__ if not f.startswith("src")],
            src_system=sender.system_id,
            src_component=sender.component_id,
        )
        assert decoded[0] == expected


def test_codec_sequence_batches_bad_crc_and_unknown_messages() -> None:
    codec = MavlinkCodec(1, 1)
    heartbeat = Heartbeat(MAV_TYPE_QUADROTOR, MAV_AUTOPILOT_PX4, 0, 0, 3)
    packets = [codec.encode(heartbeat) for _ in range(300)]
    assert all(p[0] == 0xFD for p in packets)  # MAVLink 2
    assert [p[4] for p in packets] == [i % 256 for i in range(300)]  # sequence numbers
    reader = MavlinkCodec(2, 2)
    batch = b"".join(packets[:3]) + codec.encode(ExtendedSysState(1))
    assert [type(m).__name__ for m in reader.decode(batch)] == ["Heartbeat"] * 3 + [
        "ExtendedSysState"
    ]
    corrupt = bytearray(packets[5])
    corrupt[-1] ^= 0xFF  # checksum
    assert reader.decode(bytes(corrupt)) == [] and reader.bad_packets == 1
    from pymavlink.dialects.v20 import common as mav

    other = mav.MAVLink(None, srcSystem=1, srcComponent=1)
    assert reader.decode(bytes(other.system_time_encode(1, 2).pack(other))) == []
    assert reader.ignored_messages == 1
    assert px4_modes(px4_custom_mode(Px4MainMode.AUTO, Px4SubMode.LAND)) == (4, 6)
    with pytest.raises(ValueError):
        MavlinkCodec(0, 1)


# ===========================================================================
# Safety envelope
# ===========================================================================
def test_envelope_scales_clips_fences_and_zeroes_non_finite_setpoints() -> None:
    safety = SafetyEnvelope()
    assert apply_envelope((0.5, -0.5, 0.2, 0.1), (0.0, 0.0, 2.0), safety) == (
        (0.5, -0.5, 0.2, 0.1),
        False,
    )
    out, changed = apply_envelope((6.0, 0.0, 0.5, 0.0), (0.0, 0.0, 2.0), safety)
    assert changed and np.allclose(out, (3.0, 0.0, 0.25, 0.0))  # one factor for all axes
    out, changed = apply_envelope((0.5, 0.0, -2.0, 3.0), (0.0, 0.0, 2.0), safety)
    assert changed and np.allclose(out, (0.25, 0.0, -1.0, 1.5))
    assert apply_envelope((math.nan, 0.0, 0.0, 0.0), None, safety) == ((0.0, 0.0, 0.0, 0.0), True)
    # Altitude band and horizontal fence (position is ENU: east, north, up).
    assert apply_envelope((0.0, 0.0, 0.3, 0.2), (0.0, 0.0, 0.3), safety)[0] == (0.0, 0.0, 0.0, 0.2)
    assert (
        apply_envelope((0.0, 0.0, -0.3, 0.0), (0.0, 0.0, 0.3), safety)[1] is False
    )  # climbing out
    assert apply_envelope((0.0, 0.0, -0.3, 0.0), (0.0, 0.0, 10.0), safety)[0] == (
        0.0,
        0.0,
        0.0,
        0.0,
    )
    assert apply_envelope((1.0, 0.0, 0.0, 0.0), (0.0, 50.0, 2.0), safety)[0] == (0.0, 0.0, 0.0, 0.0)
    assert apply_envelope((-1.0, 0.0, 0.0, 0.0), (0.0, 50.0, 2.0), safety)[1] is False  # inward


def test_envelope_keeps_every_barrier_constraint_of_the_shield(spec: InterfaceSpec) -> None:
    tight = SafetyEnvelope(max_horizontal_speed_mps=0.4, max_vertical_speed_mps=0.1)
    rng = rng_for(42)
    params = default_shield_set()[0]
    dt = 0.01
    checked = 0
    for trial in range(200):
        shield = BarrierShield(spec, default_shield_set(), tick_us=10_000)
        position = np.array([0.0, 0.0, 1.5])
        offsets = rng.uniform(-3.0, 3.0, size=(6, 3)) * np.array([1.0, 1.0, 0.2])
        points = position + offsets
        points = points[np.linalg.norm(offsets, axis=1) > params.margin_m + 0.05]
        yaw = float(rng.uniform(-math.pi, math.pi))
        obs = ShieldObservation(Pose(position, yaw), points)
        command = np.concatenate([rng.normal(scale=2.0, size=3), [rng.normal()]])
        safe, _ = shield.project(obs, command, 0)
        setpoint = tuple(frames.command_to_local_ned(safe, yaw))
        limited, _ = apply_envelope(setpoint, (0.0, 0.0, 1.5), tight)  # type: ignore[arg-type]
        world = frames.swap_enu_ned(np.asarray(limited[:3]))
        for point in points:
            normal = position - point
            distance = float(np.linalg.norm(normal))
            if distance > params.sense_range_m:
                continue
            clearance = distance - params.margin_m
            assert float(normal / distance @ world) >= -params.gamma * clearance / dt - 1e-9, trial
            checked += 1
    assert checked > 300


# ===========================================================================
# Link: bring-up
# ===========================================================================
def test_link_connects_requests_odometry_and_streams_nothing_until_engaged(
    spec: InterfaceSpec,
) -> None:
    plant, clock = _loopback(spec)
    plant.advance_to(3_000_000, clock)
    link, vehicle = plant.link, plant.vehicle
    assert link.state is LinkState.CONNECTED and link.target == (1, 1)
    assert vehicle.setpoints == [] and not vehicle.armed
    assert [int(m.command) for _, m in vehicle.commands] == [int(Command.SET_MESSAGE_INTERVAL)]
    assert link.interval_outcome == "accepted" and vehicle.stream_period_us("odometry") == 10_000
    assert vehicle.companion_heartbeats >= 5  # 2 Hz
    telemetry = plant.adapter.ports.telemetry.read()
    assert telemetry is not None and plant.now_us - telemetry.rx_us <= 10_000
    status = plant.adapter.status
    assert status.state is LinkState.CONNECTED and status.heartbeat_rx_us is not None


def test_engage_prestreams_switches_to_offboard_arms_and_climbs(spec: InterfaceSpec) -> None:
    plant, clock = _loopback(spec)
    assert plant.run_until(lambda: plant.link.state is LinkState.CONNECTED, 2_000_000, clock)
    engaged_at = plant.now_us
    plant.adapter.engage()
    states: list[LinkState] = []
    assert plant.run_until(
        lambda: states.append(plant.link.state) or plant.link.state is LinkState.ACTIVE,
        10_000_000,
        clock,
    )
    order = [s for i, s in enumerate(states) if i == 0 or s is not states[i - 1]]
    assert order == [LinkState.CONNECTED, LinkState.ENGAGING, LinkState.TAKEOFF, LinkState.ACTIVE]
    vehicle = plant.vehicle
    first_setpoint = vehicle.setpoints[0][0]
    mode_at = next(t for t, m in vehicle.commands if m.command == Command.DO_SET_MODE)
    arm_at = next(t for t, m in vehicle.commands if m.command == Command.COMPONENT_ARM_DISARM)
    assert engaged_at < first_setpoint and mode_at - first_setpoint >= 200_000 - 1_000
    assert mode_at < arm_at and vehicle.armed and vehicle.main_mode == Px4MainMode.OFFBOARD
    for _, message in vehicle.setpoints:
        assert (message.target_system, message.target_component) == (1, 1)
        assert message.coordinate_frame == MAV_FRAME_LOCAL_NED
        assert message.type_mask == TYPE_MASK_VELOCITY_YAW_RATE
    prestream = [m for t, m in vehicle.setpoints if t < arm_at]
    assert all(np.allclose(_vector(m), 0.0) for m in prestream)
    times = [t for t, _ in vehicle.setpoints]
    assert max(np.diff(times)) <= 50_000 + 1_000  # keep-alive above PX4's 2 Hz
    climbs = [m.velocity[2] for t, m in vehicle.setpoints if t > arm_at]
    assert min(climbs) < -0.5 and max(climbs) <= 0.8 + 1e-6  # up, at most climb_rate
    assert vehicle.altitude_m >= 0.7


def test_offboard_request_is_retried_with_increasing_confirmation(spec: InterfaceSpec) -> None:
    plant, clock = _loopback(spec, _cfg(command_retry_us=100_000))
    assert plant.run_until(lambda: plant.link.state is LinkState.CONNECTED, 2_000_000, clock)
    plant.adapter.engage()
    plant.advance_to(plant.now_us + 200_000, clock)
    plant.drop_uplink = True  # the first requests are lost
    plant.advance_to(plant.now_us + 350_000, clock)
    plant.drop_uplink = False
    assert plant.run_until(lambda: plant.link.state is LinkState.ACTIVE, 10_000_000, clock)
    modes = [m for _, m in plant.vehicle.commands if m.command == Command.DO_SET_MODE]
    assert modes[0].confirmation >= 2  # the attempts that were dropped counted


def test_arming_refused_fails_the_bring_up_and_stops_streaming(spec: InterfaceSpec) -> None:
    plant, clock = _loopback(spec)
    plant.vehicle.deny_arming = True
    assert plant.run_until(lambda: plant.link.state is LinkState.CONNECTED, 2_000_000, clock)
    plant.adapter.engage()
    assert plant.run_until(lambda: plant.link.state is LinkState.FAILED, 5_000_000, clock)
    assert plant.link.reason == "PX4 refused to arm (result DENIED)"
    count = len(plant.vehicle.setpoints)
    plant.advance_to(plant.now_us + 2_000_000, clock)
    assert len(plant.vehicle.setpoints) == count and not plant.vehicle.armed


def test_unanswered_requests_exhaust_their_retries(spec: InterfaceSpec) -> None:
    plant, clock = _loopback(spec, _cfg(command_retry_us=100_000, max_command_retries=2))
    assert plant.run_until(lambda: plant.link.state is LinkState.CONNECTED, 2_000_000, clock)
    plant.adapter.engage()
    plant.advance_to(plant.now_us + 150_000, clock)
    plant.drop_uplink = True
    assert plant.run_until(lambda: plant.link.state is LinkState.FAILED, 3_000_000, clock)
    assert plant.link.reason == "PX4 refused offboard mode (exhausted after 3 attempts)"


# ===========================================================================
# Link: forwarding and frames in ACTIVE
# ===========================================================================
def test_each_runtime_command_becomes_exactly_one_setpoint(spec: InterfaceSpec) -> None:
    plant, clock = _loopback(spec)
    _active(plant, clock)
    rng = rng_for(43)
    commands = rng.uniform(-0.8, 0.8, size=(150, 4)) * np.array([1.0, 1.0, 0.2, 1.0])
    log: list[tuple[int, tuple[float, ...], float]] = []
    index = iter(range(len(commands)))
    _fly(plant, clock, lambda _: tuple(commands[next(index)]), 1_500_000, log)
    received = {t: m for t, m in _setpoints(plant, log[5][0])}
    matched = 0
    for t_us, command, yaw in log[5:]:
        message = received.pop(t_us + 1_000)  # forwarded on the I/O poll after the write
        expected = frames.command_to_local_ned(np.asarray(command), yaw)
        np.testing.assert_allclose(_vector(message), expected, rtol=1e-6, atol=1e-6)
        matched += 1
    assert matched == len(log) - 5 and received == {}  # nothing else was sent: no keep-alives
    assert plant.link.envelope_interventions == 0


def test_observation_carries_px4_state_in_the_stack_frames(spec: InterfaceSpec) -> None:
    plant, clock = _loopback(spec, vehicle=FakePx4Config(yaw_ned_rad=0.6))
    _active(plant, clock)
    # Accelerate forward-left while turning: the vehicle tilts and its heading changes.
    _fly(plant, clock, (1.2, 0.4, 0.0, 0.25), 1_200_000)
    vehicle = plant.vehicle
    _, pitch, _ = vehicle.attitude()
    assert abs(pitch) > 0.01  # tilted, so the body-frame odometry velocity is not trivial
    obs = plant.observe(plant.now_us)
    yaw_enu = frames.yaw_enu_from_ned(vehicle.yaw_ned)
    world = frames.swap_enu_ned(vehicle.velocity_ned)
    np.testing.assert_allclose(obs.state[0:3], rot_z(yaw_enu).T @ world, atol=2e-3)
    assert math.isclose(float(obs.state[3]), -vehicle.yaw_rate_ned, abs_tol=2e-3)
    q = frames.attitude_enu_flu(np.asarray(vehicle.quaternion()))
    np.testing.assert_allclose(np.abs(obs.state[4:8] @ q), 1.0, atol=1e-4)
    assert math.isclose(float(obs.state[8]), vehicle.altitude_m, abs_tol=0.05)
    assert math.isclose(wrap_angle(obs.pose.yaw_rad - yaw_enu), 0.0, abs_tol=2e-3)
    np.testing.assert_allclose(
        obs.pose.position_m, frames.swap_enu_ned(vehicle.position_ned), atol=0.05
    )
    assert obs.views.shape == (spec.n_views, *spec.obs_shape) and obs.views.dtype == np.float32
    assert plant.now_us - obs.t_cap_us <= 10_000  # capture time = arrival of the pose sample
    # The commanded rates arrived with the right signs: counter-clockwise turn, forward-left.
    assert -vehicle.yaw_rate_ned > 0.1 and obs.state[0] > 0.3 and obs.state[1] > 0.05


def test_state_layout_matches_the_mock_plant(spec: InterfaceSpec) -> None:
    mock = MockQuadrotor(spec, np.zeros((0, 2)), yaw_rad=0.9)
    mock.write(np.array([0.7, -0.2, 0.1, 0.3]), 0)
    for _ in range(100):
        mock.step(10_000)
    expected = mock.observe(1_000_000).state
    from brain_vpa.embodiments.px4.ports import Px4Telemetry

    yaw = mock.yaw
    telemetry = Px4Telemetry(
        rx_us=0,
        position_enu=tuple(mock.position),  # type: ignore[arg-type]
        velocity_enu=tuple(mock.velocity),  # type: ignore[arg-type]
        attitude=(math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)),
        yaw_enu=yaw,
        yaw_rate_enu=mock.yaw_rate,
        px4_time_us=0,
    )
    np.testing.assert_allclose(state_from_telemetry(spec, telemetry), expected, atol=1e-6)


# ===========================================================================
# Link: fallbacks
# ===========================================================================
def test_command_loss_fades_to_hover_then_lands(spec: InterfaceSpec) -> None:
    plant, clock = _loopback(spec)
    _active(plant, clock)
    _fly(plant, clock, (1.0, 0.0, 0.0, 0.2), 600_000)
    last_write = plant.now_us - 10_000
    assert plant.run_until(lambda: plant.adapter.status.override is Fallback.HOVER, 200_000, clock)
    assert plant.adapter.status.override_reason == "runtime commands stale"
    assert plant.now_us - last_write > 100_000
    plant.advance_to(plant.now_us + 30_000, clock)
    fade = [_vector(m) for _, m in _setpoints(plant, last_write + 100_000)][:12]
    speeds = [float(np.linalg.norm(v)) for v in fade]
    assert speeds[0] > 0.5 and speeds[-1] == 0.0 and np.all(np.diff(speeds) <= 1e-9)
    assert 9 <= len([s for s in speeds if s > 0.0]) <= 11  # one per poll across w = 10 ms
    assert plant.run_until(lambda: plant.link.state is LinkState.LANDING, 5_100_000, clock)
    assert plant.now_us - last_write >= 5_000_000
    assert "runtime commands lost" in plant.link.reason
    assert plant.run_until(lambda: plant.link.state is LinkState.LANDED, 15_000_000, clock)
    vehicle = plant.vehicle
    assert not vehicle.armed and vehicle.on_ground and vehicle.sub_mode == Px4SubMode.LAND
    assert any(m.command == Command.NAV_LAND for _, m in vehicle.commands)


def test_commands_resume_after_a_short_gap(spec: InterfaceSpec) -> None:
    plant, clock = _loopback(spec)
    _active(plant, clock)
    _fly(plant, clock, (0.5, 0.0, 0.0, 0.0), 300_000)
    plant.advance_to(plant.now_us + 400_000, clock)
    assert plant.adapter.status.override is Fallback.HOVER
    log: list[tuple[int, tuple[float, ...], float]] = []
    _fly(plant, clock, (0.0, 0.6, 0.0, 0.0), 300_000, log)
    assert plant.adapter.status.override is Fallback.NONE and plant.link.state is LinkState.ACTIVE
    t_us, command, yaw = log[-1]
    message = dict(_setpoints(plant))[t_us + 1_000]
    np.testing.assert_allclose(
        _vector(message), frames.command_to_local_ned(np.asarray(command), yaw), atol=1e-6
    )


def test_telemetry_loss_hovers_lands_and_a_glitch_recovers(spec: InterfaceSpec) -> None:
    plant, clock = _loopback(spec)
    _active(plant, clock)
    forward = (0.8, 0.0, 0.0, 0.0)
    _fly(plant, clock, forward, 300_000)
    plant.drop_downlink = True  # a short glitch first
    _fly(plant, clock, forward, 500_000)
    assert plant.adapter.status.override is Fallback.HOVER
    assert plant.adapter.status.override_reason.startswith("telemetry stale")
    plant.drop_downlink = False
    _fly(plant, clock, forward, 200_000)
    assert plant.adapter.status.override is Fallback.NONE
    plant.drop_downlink = True  # now for good
    _fly(plant, clock, forward, 3_200_000)
    assert plant.link.state is LinkState.LANDING and "telemetry lost" in plant.link.reason
    # The uplink still works: PX4 got NAV_LAND, landed and disarmed on its own.
    assert plant.run_until(lambda: not plant.vehicle.armed, 15_000_000, clock)
    assert plant.vehicle.on_ground and plant.vehicle.sub_mode == Px4SubMode.LAND
    plant.drop_downlink = False
    assert plant.run_until(lambda: plant.link.state is LinkState.LANDED, 3_000_000, clock)


def test_operator_hover_resume_and_land(spec: InterfaceSpec) -> None:
    plant, clock = _loopback(spec)
    _active(plant, clock)
    plant.adapter.request_fallback(Fallback.HOVER)
    _fly(plant, clock, (1.0, 0.0, 0.0, 0.0), 300_000)
    tail = [_vector(m) for _, m in _setpoints(plant, plant.now_us - 200_000)]
    assert tail and all(np.allclose(v, 0.0) for v in tail)
    assert plant.adapter.status.override_reason == "operator requested hover"
    plant.adapter.request_fallback(Fallback.NONE)
    _fly(plant, clock, (1.0, 0.0, 0.0, 0.0), 100_000)
    assert np.linalg.norm(_vector(plant.vehicle.setpoints[-1][1])) > 0.9
    plant.adapter.request_fallback(Fallback.LAND)
    assert plant.run_until(lambda: plant.link.state is LinkState.LANDED, 15_000_000, clock)
    assert plant.link.reason == "landed and disarmed (operator requested land)"


def test_refused_land_mode_falls_back_to_an_offboard_descent(spec: InterfaceSpec) -> None:
    plant, clock = _loopback(spec, _cfg(command_retry_us=100_000))
    plant.vehicle.refuse_land = True
    _active(plant, clock)
    plant.adapter.request_fallback(Fallback.LAND)
    assert plant.run_until(lambda: plant.link.state is LinkState.LANDED, 15_000_000, clock)
    assert "descending in offboard" in plant.link.reason
    vehicle = plant.vehicle
    descents = [m.velocity[2] for _, m in vehicle.setpoints if m.velocity[2] > 0.0]
    assert descents and max(descents) == pytest.approx(0.5)
    disarms = [
        m
        for _, m in vehicle.commands
        if m.command == Command.COMPONENT_ARM_DISARM and m.params[0] == 0.0
    ]
    assert disarms and vehicle.main_mode == Px4MainMode.OFFBOARD and not vehicle.armed


def test_operator_takeover_preempts_the_link_for_good(spec: InterfaceSpec) -> None:
    plant, clock = _loopback(spec)
    _active(plant, clock)
    _fly(plant, clock, (0.5, 0.0, 0.0, 0.0), 300_000)
    plant.vehicle.operator_set_mode(Px4MainMode.POSCTL)
    _fly(plant, clock, (0.5, 0.0, 0.0, 0.0), 1_500_000)
    assert plant.link.state is LinkState.PREEMPTED
    assert plant.link.reason == "PX4 left offboard mode (now POSCTL)"
    count = len(plant.vehicle.setpoints)
    plant.adapter.engage()
    _fly(plant, clock, (0.5, 0.0, 0.0, 0.0), 2_000_000)
    assert len(plant.vehicle.setpoints) == count  # never re-engaged


def test_px4_offboard_loss_failsafe_backs_up_a_dead_uplink(spec: InterfaceSpec) -> None:
    # Negative control: with the uplink dead the link cannot act, and PX4's own failsafe does.
    plant, clock = _loopback(spec)
    _active(plant, clock)
    plant.drop_uplink = True
    _fly(plant, clock, (0.5, 0.0, 0.0, 0.0), 2_500_000)
    vehicle = plant.vehicle
    assert vehicle.failsafes and vehicle.failsafes[0][1] == "offboard loss: land"
    assert plant.link.state is LinkState.PREEMPTED and "left offboard" in plant.link.reason


def test_bring_up_without_telemetry_fails_instead_of_arming(spec: InterfaceSpec) -> None:
    plant, clock = _loopback(spec)
    assert plant.run_until(lambda: plant.link.state is LinkState.CONNECTED, 2_000_000, clock)
    plant.adapter.engage()
    plant.drop_downlink = True
    assert plant.run_until(lambda: plant.link.state is LinkState.FAILED, 5_000_000, clock)
    assert plant.link.reason == "no telemetry from PX4: not taking off"
    assert not plant.vehicle.armed
    assert not any(m.command == Command.COMPONENT_ARM_DISARM for _, m in plant.vehicle.commands)


def test_landing_before_takeoff_and_config_validation(spec: InterfaceSpec) -> None:
    plant, clock = _loopback(spec)
    assert plant.run_until(lambda: plant.link.state is LinkState.CONNECTED, 2_000_000, clock)
    plant.adapter.request_fallback(Fallback.LAND)
    plant.adapter.engage()
    plant.advance_to(plant.now_us + 100_000, clock)
    assert plant.link.state is LinkState.LANDED and not plant.vehicle.armed
    with pytest.raises(ValueError, match="keepalive"):
        Px4LinkConfig(keepalive_period_us=600_000)
    with pytest.raises(ValueError, match="climb and descent"):
        Px4SitlConfig(link=Px4LinkConfig(climb_rate_mps=2.0))
    with pytest.raises(ValueError, match="altitude fence"):
        Px4SitlConfig(link=Px4LinkConfig(takeoff_altitude_m=0.1))
    with pytest.raises(ValueError, match="perception source"):
        PerceptionConfig(source="lidar")


# ===========================================================================
# Adapter facade, perception, hot-path discipline
# ===========================================================================
def test_adapter_write_only_publishes_and_never_touches_the_link(spec: InterfaceSpec) -> None:
    adapter = PX4SITLPlantAdapter(spec, KnownMapPerception(spec, PerceptionConfig()))
    start = time.perf_counter()
    for i in range(10_000):
        adapter.write(np.array([0.1, 0.0, 0.0, 0.0]), i)
    elapsed = time.perf_counter() - start
    command = adapter.ports.commands.read()
    assert command is not None and command.seq == 10_000 and command.t_us == 9_999
    assert elapsed < 2.0  # a mailbox store per write; no socket, no wait
    adapter.write(np.array([1.0, 2.0]), 10_000)  # a malformed command becomes zero
    malformed = adapter.ports.commands.read()
    assert malformed is not None and malformed.values == (0.0, 0.0, 0.0, 0.0)
    obs = adapter.observe(5)  # before any telemetry: the origin pose, captured now
    assert obs.t_cap_us == 5 and obs.state[4] == 1.0
    arm = manipulator_spec(
        d_action=7,
        d_state=9,
        d_primitive_embed=16,
        action_labels=[f"q{i}" for i in range(7)],
        action_units=["rad/s"] * 7,
    )
    with pytest.raises(ValueError, match="quadrotor interface"):
        PX4SITLPlantAdapter(arm, KnownMapPerception(spec, PerceptionConfig()))


def test_known_map_and_external_perception(spec: InterfaceSpec) -> None:
    cfg = PerceptionConfig(obstacles_xy=((3.0, 0.0),))
    known = KnownMapPerception(spec, cfg)
    pose = Pose(np.array([0.0, 0.0, 1.5]), 0.0)
    t_cap, views = known.views(pose, 123)
    assert t_cap == 123 and views.shape == (spec.n_views, *spec.obs_shape)
    points = known.obstacles(pose)
    assert points.shape[1] == 3 and np.min(
        np.linalg.norm(points[:, :2] - [3.0, 0.0], axis=1)
    ) == pytest.approx(0.3)
    assert known.clearance_m(np.array([0.0, 0.0, 1.5])) == pytest.approx(2.7)
    external = ExternalPerception(spec)
    assert external.timed and not known.timed
    # Before its first frame a timed source is captured at time 0, which no runner decides on.
    assert external.views(pose, 7)[0] == 0 and external.obstacles(pose).shape == (0, 3)
    frame = np.full((spec.n_views, *spec.obs_shape), 0.5, dtype=np.float32)
    external.frames.publish((99, frame))
    assert external.views(pose, 7)[0] == 99
    scan = depth_scan_points(np.array([2.0, 8.0, 1.0]), pose, fov_rad=1.0, depth_range_m=8.0)
    np.testing.assert_allclose(scan[:, 2], 1.5)
    assert scan.shape == (2, 3)  # the return at the range limit is no obstacle


def test_px4_modules_are_on_the_scanned_fast_path_and_drivers_are_not() -> None:
    assert scan_fast_path() == {}
    names = {p.relative_to(REPO / "brain_vpa").as_posix() for p in fast_path_files()}
    for module in (
        "adapter",
        "link",
        "mavlink",
        "fake",
        "frames",
        "ports",
        "perception",
        "supervisor",
    ):
        assert f"embodiments/px4/{module}.py" in names
    assert not any(name.startswith("drivers/") for name in names)
    # Negative control: the scan does see the blocking constructs of the drivers.
    found = blocking_constructs((REPO / "brain_vpa/drivers/mavlink_udp.py").read_text("utf-8"))
    assert {"select", "socket", "threading.Event", "threading.Thread"} <= set(found)


# ===========================================================================
# Full stack in lockstep: cortex loss -> LINK -> terminal hold -> supervisor lands
# ===========================================================================
class _RecordingLoopback(LoopbackPx4Plant):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.writes: list[tuple[int, F64, float]] = []
        self.altitudes: list[tuple[int, float]] = []
        self._yaw = 0.0

    def shield_observation(self) -> ShieldObservation:
        obs = super().shield_observation()
        self._yaw = obs.pose.yaw_rad
        return obs

    def write(self, command: npt.NDArray[Any], t_us: int) -> None:
        self.writes.append((t_us, np.array(command, dtype=np.float64), self._yaw))
        self.altitudes.append((t_us, self.vehicle.altitude_m))
        super().write(command, t_us)


MISSION = [(1.5, 0.0, 1.5, 0.0), (1.5, 1.5, 1.5, 0.0)]


def test_full_stack_flies_px4_and_lands_after_the_cortex_dies(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    cfg = StackConfig(
        model=tiny_cfg,
        ladder=LadderConfig(
            t_det_us=2_000_000,
            n1=1,
            t1_us=300_000,
            n2=1,
            t2_us=300_000,
            n3=1,
            t3_us=300_000,
            t_settle_us=0,
        ),
        bus=BusConfig(refractory_us=100_000, cortex_timeout_us=1_000_000),
    )
    clock = ManualClock()
    px4 = _cfg(takeoff_altitude_m=1.5, safety=SafetyEnvelope(terminal_hover_us=1_000_000))
    base = LoopbackPx4Plant.create(cfg.spec(), px4, t0_us=0)
    plant = _RecordingLoopback(base.adapter, base.link, base.vehicle, t0_us=0)
    _active(plant, clock)  # the runtime takes over once the link is ACTIVE
    t_active = plant.now_us
    stack = build_stack(cfg, plant, clock=clock)
    attach_governor(stack)
    interrupts = stack.buses.i.subscribe("hippocampus")
    projector = GoalProjector(stack.spec.d_text, stack.spec.d_latent, hidden=32)
    with torch.no_grad():
        projector.fc2.bias.fill_(50.0)  # milestones the untrained policy never reaches
    cortex = InlineCortexLink(
        cortex_service(stack, instruction="survey", projector=projector),
        MockCortex(MISSION),
        HashTextEncoder(stack.spec.d_text),
        settings=stack.ports.settings,
    )
    alive = [True]
    supervisor = PlantSupervisor(
        plant.adapter.ports.supervisor_fallback,
        terminal=lambda: stack.fast.terminal,
        terminal_hover_us=px4.safety.terminal_hover_us,
    )

    def background(now_us: int) -> None:
        if alive[0]:
            cortex(now_us)
        supervisor(now_us)

    runner = stack.lockstep(background=background)

    def run_until(condition: Callable[[], bool], max_ticks: int) -> bool:
        for _ in range(max_ticks):
            if condition():
                return True
            runner.step()
        return condition()

    assert run_until(lambda: stack.buses.d.active() is not None, 300)
    t_plan = plant.now_us
    assert run_until(lambda: plant.now_us >= t_plan + 1_500_000, 200)
    # One setpoint per executor command, equal to it in PX4's frame after the platform
    # envelope: the brainstem's cross-faded reference reaches PX4 sample for sample.
    received = dict(_setpoints(plant, t_active + 50_000))
    window = [w for w in plant.writes if t_plan <= w[0] <= plant.now_us - 20_000]
    assert len(window) > 100
    assert max(float(np.abs(c[:3]).max()) for _, c, _ in window) > 0.05  # real commands
    inside = [a for t, a in plant.altitudes if t_plan <= t <= plant.now_us]
    assert min(inside) > 0.35 and max(inside) < 9.9  # the altitude fence never binds here
    for t_us, command, yaw in window:
        message = received.pop(t_us + 1_000)
        local = tuple(frames.command_to_local_ned(command, yaw))
        expected, _ = apply_envelope(local, None, px4.safety)  # type: ignore[arg-type]
        np.testing.assert_allclose(_vector(message), expected, rtol=1e-6, atol=1e-6)
    # The untrained policy asks for yaw rates the shield does not bound; the envelope clips.
    assert plant.link.envelope_interventions > 0
    assert not stack.fast.terminal and not stack.fast.complete

    alive[0] = False  # the cortex dies
    t_dead = plant.now_us
    assert run_until(lambda: plant.link.state is LinkState.LANDED, 4_000), plant.link.reason
    causes = [packet.cause for packet in interrupts.drain()]
    assert InterruptCause.LINK in causes
    assert stack.fast.terminal and not stack.fast.complete
    assert supervisor.terminal_since_us is not None and supervisor.land_requested_us is not None
    assert supervisor.terminal_since_us >= t_dead + 1_000_000  # the link expired first
    assert supervisor.land_requested_us - supervisor.terminal_since_us >= 1_000_000
    # While terminal, the runtime's hold reached PX4: zero setpoints after the cross-fade.
    hold = [
        _vector(m)
        for t, m in _setpoints(plant, supervisor.terminal_since_us + 50_000)
        if t < supervisor.land_requested_us
    ]
    assert hold and max(float(np.abs(v).max()) for v in hold) < 1e-6
    vehicle = plant.vehicle
    assert not vehicle.armed and vehicle.on_ground and vehicle.sub_mode == Px4SubMode.LAND
    assert plant.link.reason.startswith("landed and disarmed (plant supervisor requested land")


def test_supervisor_waits_for_a_sustained_terminal_state() -> None:
    box: LatestValue[Fallback] = LatestValue(Fallback.NONE, name="supervisor fallback")
    terminal = [False]
    supervisor = PlantSupervisor(box, terminal=lambda: terminal[0], terminal_hover_us=1_000)
    supervisor(0)
    terminal[0] = True
    supervisor(10)
    supervisor(500)
    assert box.read() is Fallback.NONE
    terminal[0] = False
    supervisor(900)  # the timer restarts
    terminal[0] = True
    supervisor(1_000)
    supervisor(1_999)
    assert box.read() is Fallback.NONE
    supervisor(2_000)
    assert box.read() is Fallback.LAND and supervisor.land_requested_us == 2_000


# ===========================================================================
# Real UDP: the I/O thread, the fake PX4 server, connection strings
# ===========================================================================
def _until(condition: Callable[[], bool], timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if condition():
            return True
        threading.Event().wait(0.01)
    return condition()


def test_parse_connection() -> None:
    assert parse_connection("udpin:0.0.0.0:14540") == parse_connection("udp:0.0.0.0:14540")
    endpoint = parse_connection("udpout:127.0.0.1:14580")
    assert (endpoint.mode, endpoint.host, endpoint.port) == ("udpout", "127.0.0.1", 14580)
    for bad in ("tcp:127.0.0.1:5760", "udpin:14540", "udpout:host:0", "udpin:h:99999", "serial"):
        with pytest.raises(ValueError):
            parse_connection(bad)


@pytest.mark.parametrize("mode", ["udpin", "udpout"])
def test_udp_driver_flies_the_fake_px4_with_a_reflex_thread(spec: InterfaceSpec, mode: str) -> None:
    clock = SystemMonotonicClock()
    cfg = _cfg(connection="udpin:127.0.0.1:0")
    adapter = PX4SITLPlantAdapter(spec, KnownMapPerception(spec, cfg.perception))
    link = Px4Link(cfg, adapter.ports)
    vehicle = FakePx4Vehicle()
    if mode == "udpin":
        driver = MavlinkUdpDriver(link, cfg.link.connection, clock.now_us)
        driver.start()
        server = FakePx4UdpServer(vehicle, ("127.0.0.1", driver.local_address[1]), clock.now_us)
        server.start()
    else:
        server = FakePx4UdpServer(vehicle, None, clock.now_us)
        server.start()
        driver = MavlinkUdpDriver(link, f"udpout:127.0.0.1:{server.local_address[1]}", clock.now_us)
        driver.start()
    stop = threading.Event()
    writes = [0]

    def reflex() -> None:  # the runtime's reflex tier at 100 Hz
        while not stop.is_set():
            adapter.shield_observation()
            adapter.write(np.array([0.6, 0.0, 0.0, 0.0]), clock.now_us())
            writes[0] += 1
            stop.wait(0.01)

    thread = threading.Thread(target=reflex, daemon=True)
    try:
        assert _until(lambda: adapter.status.state is LinkState.CONNECTED, 5.0)
        assert _until(lambda: adapter.ports.telemetry.read() is not None, 2.0)
        thread.start()
        adapter.engage()
        assert _until(lambda: adapter.status.state is LinkState.ACTIVE, 10.0), adapter.status.reason
        threading.Event().wait(1.0)
        status = adapter.status
        assert status.override is Fallback.NONE and status.commands_forwarded > 50
        assert vehicle.velocity_ned[0] > 0.2  # facing north: forward is +north
        stop.set()
        thread.join(timeout=2.0)
        assert _until(lambda: adapter.status.override is Fallback.HOVER, 2.0)
        adapter.request_fallback(Fallback.LAND)
        assert _until(lambda: adapter.status.state is LinkState.LANDED, 15.0), adapter.status.reason
        assert driver.errors == [] and server.errors == [] and link.codec.bad_packets == 0
        assert driver.datagrams_in > 100 and driver.datagrams_out > 100
    finally:
        stop.set()
        driver.stop()
        server.stop()
    assert not driver.running


# ===========================================================================
# Runner slow thread, launcher, configs
# ===========================================================================
def test_threaded_runner_runs_governor_and_background_on_a_slow_thread(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    cfg = StackConfig(model=tiny_cfg, ladder=LadderConfig(t_det_us=600_000_000))
    stack = build_stack(
        cfg, MockQuadrotor(cfg.spec(), np.zeros((0, 2))), clock=SystemMonotonicClock()
    )
    attach_governor(stack)
    calls: list[int] = []
    runner = stack.threaded(background=calls.append)
    runner.run(1.2)
    assert (
        runner.governor_steps >= 2 and runner.slow_ticks >= 20 and len(calls) == runner.slow_ticks
    )
    assert stack.ports.settings.read().t_us > 0  # published by the governor on the slow thread
    assert runner.reflex_ticks > 50 and runner.decisions > 20
    with pytest.raises(TypeError, match="SystemMonotonicClock"):
        build_stack(cfg, MockQuadrotor(cfg.spec(), np.zeros((0, 2)))).threaded()


def test_sitl_launcher_shadow_run_never_arms(tmp_path: Path) -> None:
    from brain_vpa.app.run_px4_sitl import main

    out = tmp_path / "shadow.json"
    code = main(["--fake", "--tiny", "--duration", "1.0", "--json", str(out)])
    result = json.loads(out.read_text("utf-8"))
    assert code == 0 and result["link"]["state"] == "connected"
    assert result["link"]["setpoints_sent"] == 0 and not result["fake_vehicle"]["armed"]
    assert result["runtime"]["reflex_ticks"] > 20 and result["runtime"]["governor_steps"] >= 1


def test_sitl_script_flies_and_lands_the_fake_px4(tmp_path: Path) -> None:
    sitl = tmp_path / "sitl.yaml"
    sitl.write_text("link:\n  prestream_us: 200000\n  takeoff_altitude_m: 0.8\n", "utf-8")
    out = tmp_path / "run.json"
    completed = subprocess.run(
        [sys.executable, str(REPO / "scripts/run_px4_sitl.py"), "--fake", "--engage", "--tiny",
         "--duration", "2", "--sitl-config", str(sitl), "--obstacles", "2.0,0.4",
         "--json", str(out)],
        cwd=REPO, capture_output=True, text=True, timeout=180, check=False,
    )  # fmt: skip
    assert completed.returncode == 0, completed.stderr[-2000:]
    result = json.loads(out.read_text("utf-8"))
    assert result["link"]["state"] == "landed"
    assert result["link"]["commands_forwarded"] > 100 and result["link"]["bad_packets"] == 0
    assert result["link"]["odometry_interval"] == "accepted"
    assert result["driver"]["errors"] == [] and not result["fake_vehicle"]["armed"]
    assert result["cortex"]["submitted"] >= 1 and result["runtime"]["governor_steps"] >= 1
    # Milestone 14: the transitions of an ordinary flight end with the operator's landing,
    # with no stale-command hover (the control of the stall test).
    transitions = result["transitions"]
    assert [t["state"] for t in transitions][-2:] == ["landing", "landed"]
    assert any(t["reason"] == "operator requested land" for t in transitions)
    assert all(t["reason"] != "runtime commands stale" for t in transitions)
