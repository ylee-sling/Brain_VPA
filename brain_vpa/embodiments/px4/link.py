# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""MAVLink offboard link to PX4, as a sans-IO state machine.

The link turns PX4's MAVLink stream into telemetry and status for the runtime, and the
runtime's commands into offboard setpoints and commands for PX4. It does no I/O itself: a
driver passes every datagram to :meth:`Px4Link.receive`, calls :meth:`Px4Link.poll` at least
every ``poll_period_us``, and sends the packets ``poll`` returns. The UDP driver
(:mod:`brain_vpa.drivers.mavlink_udp`) does both on one I/O thread; the lockstep loopback
(:mod:`brain_vpa.embodiments.px4.fake`) does both in virtual time. All calls come from one
thread; the runtime is reached only through the mailboxes of
:class:`~brain_vpa.embodiments.px4.ports.LinkPorts`.

Bring-up, each step confirmed by PX4 (acknowledgement or heartbeat) before the next::

    WAITING --heartbeat--> CONNECTED --engage()--> ENGAGING (stream hold setpoints for
    prestream_us, request OFFBOARD, arm) --> TAKEOFF (offboard climb) --> ACTIVE

In ACTIVE every new runtime command becomes one setpoint, so the cross-faded reference of the
brainstem reaches PX4 sample for sample. Fallbacks (the largest request wins):

* runtime commands older than ``command_timeout_us`` or telemetry older than
  ``telemetry_timeout_us``: HOVER, a zero-velocity setpoint faded in over ``fallback_fade_us``
  (also until the runtime's first command in ACTIVE, with its own reason);
* commands stale for ``command_loss_land_us`` or telemetry stale for
  ``telemetry_loss_land_us``: LAND;
* the operator's and the plant supervisor's requests (HOVER or LAND).

LAND asks PX4 for its land mode and stops streaming once PX4 confirms; if PX4 refuses, the
link descends in offboard at ``descent_rate_mps`` and disarms on the ground. When PX4 leaves
offboard mode or disarms on its own (operator, failsafe), the link stops streaming and never
takes the vehicle back (PREEMPTED).

PX4 answers a command it cannot execute yet (arming before its estimator and pre-arm checks
are ready) with ``TEMPORARILY_REJECTED``: the bring-up repeats it every ``command_retry_us``
for up to ``ready_timeout_us``, apart from the retries of unanswered commands, and the status
says what PX4 reported (``STATUSTEXT``). A refusal still ends the bring-up at once.

The link also keeps PX4's clock in view: a clock map from the timestamps of ``ODOMETRY``
(:class:`~brain_vpa.embodiments.px4.clock.ClockMap`), ``TIMESYNC`` round trips (it answers
PX4's requests too), and the inter-arrival times and gaps of ``ODOMETRY``.
"""

from __future__ import annotations

import enum
import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from ...contracts.timing import DurationHistogram, HistogramSnapshot
from .clock import RESTART_US, ClockMap, TimesyncEstimate, TimesyncTracker
from .config import Px4SitlConfig, SafetyEnvelope
from .frames import (
    attitude_enu_flu,
    command_to_local_ned,
    euler_ned,
    quaternion_to_matrix,
    swap_enu_ned,
    yaw_enu_from_ned,
    yaw_rate_ned,
)
from .mavlink import (
    MAV_AUTOPILOT_INVALID,
    MAV_FRAME_BODY_FRD,
    MAV_FRAME_BODY_NED,
    MAV_FRAME_LOCAL_FRD,
    MAV_FRAME_LOCAL_NED,
    MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
    MAV_STATE_ACTIVE,
    MAV_TYPE_GCS,
    MAV_TYPE_ONBOARD_CONTROLLER,
    MSG_ID_ODOMETRY,
    TYPE_MASK_VELOCITY_YAW_RATE,
    AttitudeQuaternion,
    Command,
    CommandAck,
    CommandLong,
    ExtendedSysState,
    Heartbeat,
    Incoming,
    LandedState,
    LocalPositionNed,
    MavlinkCodec,
    MavResult,
    Odometry,
    Px4MainMode,
    Px4SubMode,
    SetPositionTargetLocalNed,
    Severity,
    StatusText,
    SysStatus,
    Timesync,
)
from .ports import HISTORY_SAMPLES, Fallback, LinkPorts, LinkState, LinkStatus, Px4Telemetry

__all__ = ["Px4Link", "Setpoint", "apply_envelope"]

#: Velocity setpoint in PX4's local frame: ``(v_n, v_e, v_d, yaw_rate)`` [m/s, rad/s].
Setpoint = tuple[float, float, float, float]
Params = tuple[float, float, float, float, float, float, float]

_ZERO: Setpoint = (0.0, 0.0, 0.0, 0.0)
_NAN = float("nan")
_REFUSED = frozenset(
    {MavResult.DENIED, MavResult.UNSUPPORTED, MavResult.FAILED, MavResult.CANCELLED}
)
#: Answers that mean "not now": the bring-up waits for PX4 to be ready (``ready_timeout_us``).
_NOT_YET = frozenset({MavResult.TEMPORARILY_REJECTED, MavResult.IN_PROGRESS})
#: Period of the clock map's estimate and of TIMESYNC's check of it [us].
_CLOCK_PERIOD_US = 1_000_000
_FIRST_COMMAND = "waiting for the runtime's first command"  # the hold on entering ACTIVE
_MAX_CHUNKS = 8  #: chunks joined into one STATUSTEXT at most (400 characters)
_QUOTED_TEXTS = 3  #: PX4 warnings quoted in a reason at most
_HEARTBEAT_TYPES = {"gcs": MAV_TYPE_GCS, "onboard_controller": MAV_TYPE_ONBOARD_CONTROLLER}
_LOCAL_FRAMES = frozenset({MAV_FRAME_LOCAL_NED, MAV_FRAME_LOCAL_FRD})
_BODY_FRAMES = frozenset({MAV_FRAME_BODY_FRD, MAV_FRAME_BODY_NED})
#: A heartbeat counts against a confirmed mode or arming state only if it arrived this long
#: after the confirmation (PX4 may emit one heartbeat with the previous state after its ack).
_SETTLE_US = 200_000
#: Proportional gain of the takeoff climb [1/s].
_CLIMB_GAIN = 1.0


class _Outcome(enum.Enum):
    PENDING = "pending"
    ACCEPTED = "accepted"
    REFUSED = "refused"
    EXHAUSTED = "exhausted"
    NOT_READY = "not ready"


@dataclass(slots=True)
class _Request:
    """One command until PX4 accepts or refuses it. ``attempts`` counts transmissions since
    the last answer (the confirmation field and the limit of unanswered retries);
    ``rejected_since_us`` is when PX4 first answered "not now"."""

    params: Params
    attempts: int = 0
    transmissions: int = 0
    first_sent_us: int | None = None
    sent_us: int = 0
    result: int | None = None
    answered_us: int | None = None
    rejected_since_us: int | None = None


def _same(a: Params, b: Params) -> bool:
    return all(x == y or (math.isnan(x) and math.isnan(y)) for x, y in zip(a, b, strict=True))


def _finite(*values: float) -> bool:
    return all(math.isfinite(v) for v in values)


def apply_envelope(
    setpoint: Setpoint,
    position_enu: tuple[float, float, float] | None,
    safety: SafetyEnvelope,
) -> tuple[Setpoint, bool]:
    """Platform limits applied after the shield. Returns the setpoint and whether it changed.

    The limits only reduce motion. A non-finite setpoint becomes zero. Speeds are scaled by
    one common factor, which keeps every half-space constraint ``n . v >= -c`` (``c >= 0``)
    of the barrier shield satisfied; the yaw rate is clipped. A setpoint that would leave the
    altitude band or the horizontal fence is replaced by zero velocity, which the shield's
    constraints always admit.
    """
    if not _finite(*setpoint):
        return _ZERO, True
    v_n, v_e, v_d, rate = setpoint
    scale = 1.0
    horizontal = math.hypot(v_n, v_e)
    if horizontal > safety.max_horizontal_speed_mps:
        scale = safety.max_horizontal_speed_mps / horizontal
    if abs(v_d) > safety.max_vertical_speed_mps:
        scale = min(scale, safety.max_vertical_speed_mps / abs(v_d))
    limited = min(max(rate, -safety.max_yaw_rate_rps), safety.max_yaw_rate_rps)
    out: Setpoint = (v_n * scale, v_e * scale, v_d * scale, limited)
    changed = scale < 1.0 or limited != rate
    if position_enu is not None:
        east, north, altitude = position_enu
        leaving = (
            (altitude <= safety.min_altitude_m and out[2] > 0.0)
            or (altitude >= safety.max_altitude_m and out[2] < 0.0)
            or (
                math.hypot(north, east) >= safety.fence_radius_m
                and north * out[0] + east * out[1] > 0.0
            )
        )
        if leaving:
            return (0.0, 0.0, 0.0, limited), True
    return out, changed


class Px4Link:
    """Offboard link to one PX4 autopilot (see the module docstring).

    Args:
        cfg: link, safety envelope and perception configuration.
        ports: the adapter's mailboxes; this link writes ``telemetry`` and ``status``.
    """

    def __init__(self, cfg: Px4SitlConfig, ports: LinkPorts) -> None:
        self._cfg = cfg.link
        self._safety = cfg.safety
        self._ports = ports
        self._codec = MavlinkCodec(cfg.link.system_id, cfg.link.component_id)
        self._mav_type = _HEARTBEAT_TYPES[cfg.link.heartbeat_type]
        self._state = LinkState.WAITING
        self._reason = "waiting for an autopilot heartbeat"
        self._t0_us: int | None = None
        self._t_state_us = 0
        self._target_system = 0
        self._target_component = 0
        self._heartbeat: Heartbeat | None = None
        self._heartbeat_rx_us: int | None = None
        self._landed_state = LandedState.UNDEFINED
        self._battery = -1
        self._odometry_rx_us: int | None = None
        self._attitude: tuple[AttitudeQuaternion, int] | None = None
        self._telemetry: Px4Telemetry | None = None
        self._history: deque[Px4Telemetry] = deque(maxlen=HISTORY_SAMPLES)
        self._requests: dict[Command, _Request] = {}
        self._interval_done = cfg.link.odometry_interval_us == 0
        self.interval_outcome = "not requested" if self._interval_done else "pending"
        self._interval_accepted_us: int | None = None
        self._next_heartbeat_us = 0
        self._status_key: tuple[LinkState, Fallback, str, str, str] | None = None
        self._status_us: int | None = None
        self._override = Fallback.NONE
        self._override_reason = ""
        # Confirmations (time of confirmation) of the bring-up and landing steps.
        self._offboard_us: int | None = None
        self._armed_us: int | None = None
        self._land_us: int | None = None
        self._land_method = "px4"
        # Setpoint stream.
        self._source = ""
        self._last_sp: Setpoint | None = None
        self._last_sp_us: int | None = None
        self._fade_from: Setpoint = _ZERO
        self._fade_t0: int | None = None
        self._forwarded_seq = 0
        self._climb_rx_us: int | None = None
        # PX4's messages, clock and telemetry timing.
        self._px4_text = ""  # PX4's newest warning, for the status
        self._last_chunk: tuple[int, int] | None = None  # (id, seq) of the newest chunk
        self._last_text = ""  # the newest text as received, before trailing blanks are dropped
        #: Every ``STATUSTEXT`` received: ``(rx_us, severity, text)``, the newest 64.
        self.px4_messages: deque[tuple[int, int, str]] = deque(maxlen=64)
        self.clock = ClockMap(window_us=cfg.link.clock_window_us)
        self.timesync = TimesyncTracker()
        self._timesync_estimate: TimesyncEstimate | None = None
        self._timesync_answers: deque[int] = deque(maxlen=8)
        self._next_timesync_us = 0
        self._next_clock_us = 0
        self.odometry_interarrival = DurationHistogram("odometry.interarrival_us")
        #: Gaps between consecutive ``ODOMETRY`` timestamps, on PX4's clock.
        self.odometry_px4_gap = DurationHistogram("odometry.px4_gap_us")
        self._last_odometry_px4_us: int | None = None
        self._last_odometry_rx_us: int | None = None
        self._odometry_first_px4_us: int | None = None
        self._odometry_counted = 0
        self._odometry_missing_before = 0
        #: Time between two setpoints sent to PX4: what PX4 sees of the command stream.
        self.setpoint_gap = DurationHistogram("link.setpoint_gap_us")
        #: Time between two new runtime commands forwarded in ACTIVE (Milestone 14, phase C): the
        #: gaps a stalled writer, or a hand-over between writers, leaves in what PX4 is sent.
        self.command_gap = DurationHistogram("link.command_gap_us")
        self._last_command_us: int | None = None
        #: The gaps of at least ``long_gap_us`` as ``(previous command, this command)`` poll
        #: times [us] (Milestone 14, phase D: when they happened, to set beside the pauses of
        #: the interpreter); the newest 4096. Written by the I/O thread only.
        self.long_gap_us = 15_000
        self.long_gaps: deque[tuple[int, int]] = deque(maxlen=4096)
        # Counters.
        self.setpoints_sent = 0
        self.commands_forwarded = 0
        self.envelope_interventions = 0
        self.rejected_samples = 0
        self.foreign_messages = 0

    # -- public ----------------------------------------------------------------------------
    @property
    def state(self) -> LinkState:
        return self._state

    @property
    def reason(self) -> str:
        return self._reason

    @property
    def target(self) -> tuple[int, int]:
        """PX4's ``(system, component)``; zeros until its first heartbeat."""
        return self._target_system, self._target_component

    @property
    def last_setpoint(self) -> Setpoint | None:
        return self._last_sp

    @property
    def codec(self) -> MavlinkCodec:
        return self._codec

    @property
    def odometry_missing(self) -> int:
        """``ODOMETRY`` samples short of the requested interval, by PX4's own timestamps:
        lost datagrams, and a stream slower than requested. A gap alone is not a loss: PX4
        schedules streams on its simulation step (4 ms under SIH and Gazebo), so samples
        requested every 10 ms arrive 8 or 16 ms apart in PX4's time, 10 ms on average."""
        missing = self._odometry_missing_before
        first, interval = self._odometry_first_px4_us, self._cfg.odometry_interval_us
        last = self._last_odometry_px4_us
        if first is not None and last is not None and interval:
            expected = (2 * (last - first) + interval) // (2 * interval) + 1
            missing += max(0, expected - self._odometry_counted)
        return missing

    def timing(self) -> dict[str, HistogramSnapshot]:
        """Snapshots of the link's histograms (any thread; :mod:`brain_vpa.contracts.timing`)."""
        histograms = (
            self.odometry_interarrival,
            self.odometry_px4_gap,
            self.clock.excess,
            self.timesync.rtt,
            self.setpoint_gap,
            self.command_gap,
        )
        return {h.name: h.snapshot() for h in histograms}

    def release_writers(self) -> None:
        """Hand the telemetry, history and status mailboxes to the thread that runs the link
        next."""
        self._ports.telemetry.release_writer()
        self._ports.history.release_writer()
        self._ports.status.release_writer()

    def receive(self, data: bytes, now_us: int) -> None:
        """Take one datagram (one or more MAVLink packets) received at ``now_us``."""
        for message in self._codec.decode(data):
            self._handle(message, now_us)

    def poll(self, now_us: int) -> list[bytes]:
        """Advance the state machine to ``now_us``; returns the packets to send to PX4."""
        if self._t0_us is None:
            self._t0_us = self._t_state_us = now_us
        out: list[bytes] = []
        if now_us >= self._next_heartbeat_us:
            own = Heartbeat(self._mav_type, MAV_AUTOPILOT_INVALID, 0, 0, MAV_STATE_ACTIVE)
            out.append(self._codec.encode(own))
            self._next_heartbeat_us = now_us + self._cfg.heartbeat_period_us
        if self._target_system:
            self._timesync_step(now_us, out)
        if now_us >= self._next_clock_us:
            self._timesync_estimate = self.timesync.estimate(self.clock.estimate())
            self._next_clock_us = now_us + _CLOCK_PERIOD_US
        state = self._state
        if state is LinkState.CONNECTED:
            self._connected(now_us, out)
        elif state is LinkState.ENGAGING:
            self._engaging(now_us, out)
        elif state is LinkState.TAKEOFF:
            self._takeoff(now_us, out)
        elif state is LinkState.ACTIVE:
            self._active(now_us, out)
        elif state is LinkState.LANDING:
            self._landing(now_us, out)
        if self._state in (LinkState.LANDED, LinkState.PREEMPTED, LinkState.FAILED):
            self._override, self._override_reason = Fallback.NONE, ""
        self._publish_status(now_us)
        return out

    # -- incoming ----------------------------------------------------------------------------
    def _handle(self, message: Incoming, now_us: int) -> None:
        if isinstance(message, Heartbeat):
            self._on_heartbeat(message, now_us)
            return
        if self._target_system == 0 or message.src_system != self._target_system:
            self.foreign_messages += 1
            return
        if isinstance(message, Odometry):
            self._on_odometry(message, now_us)
        elif isinstance(message, LocalPositionNed):
            self._on_local_position(message, now_us)
        elif isinstance(message, AttitudeQuaternion):
            self._attitude = (message, now_us)
        elif isinstance(message, ExtendedSysState):
            self._landed_state = (
                LandedState(message.landed_state)
                if 0 <= message.landed_state <= 4
                else LandedState.UNDEFINED
            )
        elif isinstance(message, SysStatus):
            self._battery = message.battery_remaining
        elif isinstance(message, CommandAck):
            self._on_ack(message, now_us)
        elif isinstance(message, StatusText):
            self._on_statustext(message, now_us)
        elif isinstance(message, Timesync):
            if message.tc1_ns == 0:
                self._timesync_answers.append(message.ts1_ns)  # PX4 asks for our time
            else:
                self.timesync.reply(message.tc1_ns, message.ts1_ns, now_us)

    def _on_heartbeat(self, heartbeat: Heartbeat, now_us: int) -> None:
        if heartbeat.autopilot == MAV_AUTOPILOT_INVALID:
            return  # ground stations, companion components, other onboard software
        if self._target_system == 0:
            if self._cfg.target_system and heartbeat.src_system != self._cfg.target_system:
                return
            if self._cfg.target_component and heartbeat.src_component != self._cfg.target_component:
                return
            self._target_system = heartbeat.src_system
            self._target_component = heartbeat.src_component
        elif (heartbeat.src_system, heartbeat.src_component) != self.target:
            return
        self._heartbeat, self._heartbeat_rx_us = heartbeat, now_us
        if self._state is LinkState.WAITING:
            self._enter(
                LinkState.CONNECTED,
                f"autopilot heartbeat from system {self._target_system}"
                f" component {self._target_component}",
                now_us,
            )

    def _on_statustext(self, message: StatusText, now_us: int) -> None:
        """Log PX4's message, joining chunks. PX4 sends a text longer than 50 characters as
        consecutive chunks of one id (its first text has id 0) and a text of exactly 50 as one
        chunk with no terminator, so a chunk is logged at once and the next chunk of the same
        id extends it in place. PX4 ends a text that has an event of its own with a tab, which
        is dropped from the log only: a chunk may end in a space that belongs to the text."""
        key = (message.chunk_id, message.chunk_seq)
        last = self._last_chunk
        joins = (
            last is not None
            and key == (last[0], last[1] + 1)
            and message.chunk_seq < _MAX_CHUNKS
            and bool(self.px4_messages)
        )
        self._last_text = self._last_text + message.text if joins else message.text
        text = self._last_text.rstrip()
        if joins:
            rx_us, severity, _ = self.px4_messages[-1]
            self.px4_messages[-1] = (rx_us, severity, text)
        else:
            severity = message.severity
            self.px4_messages.append((now_us, severity, text))
        self._last_chunk = key
        if severity <= Severity.WARNING:
            try:
                level = Severity(severity).name
            except ValueError:
                level = f"severity {severity}"
            self._px4_text = f"{level}: {text}"

    def _px4_says(self, since_us: int | None) -> str:
        """PX4's warnings since ``since_us`` as a suffix of a reason: the newest
        ``_QUOTED_TEXTS`` distinct ones, oldest first. PX4 states the failed check
        ("Preflight Fail: ...") before its refusal ("Arming denied: ..."), and repeats both
        on every attempt."""
        quoted: list[str] = []
        for rx_us, severity, text in reversed(self.px4_messages):
            if since_us is not None and rx_us < since_us:
                break
            if severity <= Severity.WARNING and text not in quoted:
                quoted.append(text)
                if len(quoted) == _QUOTED_TEXTS:
                    break
        return f"; PX4: {' / '.join(reversed(quoted))}" if quoted else ""

    def _timesync_step(self, now_us: int, out: list[bytes]) -> None:
        while self._timesync_answers:
            out.append(
                self._codec.encode(Timesync(now_us * 1000, self._timesync_answers.popleft()))
            )
        period = self._cfg.timesync_period_us
        if period and now_us >= self._next_timesync_us:
            out.append(self._codec.encode(Timesync(0, self.timesync.request(now_us))))
            self._next_timesync_us = now_us + period

    def _on_ack(self, ack: CommandAck, now_us: int) -> None:
        if ack.target_system not in (0, self._cfg.system_id):
            return
        if ack.target_component not in (0, self._cfg.component_id):
            return
        try:
            command = Command(ack.command)
        except ValueError:
            return
        request = self._requests.get(command)
        if request is not None and request.attempts:
            request.result = ack.result
            request.answered_us = now_us

    def _on_odometry(self, odometry: Odometry, now_us: int) -> None:
        if not _finite(*odometry.position, *odometry.q, *odometry.velocity, *odometry.body_rates):
            self.rejected_samples += 1
            return
        if odometry.frame_id not in _LOCAL_FRAMES:
            self.rejected_samples += 1
            return
        velocity = np.asarray(odometry.velocity, dtype=np.float64)
        if odometry.child_frame_id in _BODY_FRAMES:
            velocity = quaternion_to_matrix(np.asarray(odometry.q)) @ velocity
        elif odometry.child_frame_id not in _LOCAL_FRAMES:
            self.rejected_samples += 1
            return
        self._odometry_rx_us = now_us
        self._odometry_timing(odometry.time_usec, now_us)
        self._publish_sample(
            now_us, odometry.position, velocity, odometry.q, odometry.body_rates, odometry.time_usec
        )

    def _odometry_timing(self, px4_us: int, now_us: int) -> None:
        if px4_us <= 0:
            return
        self.clock.add(px4_us, now_us)
        if self._last_odometry_rx_us is not None:
            self.odometry_interarrival.record(now_us - self._last_odometry_rx_us)
        self._last_odometry_rx_us = now_us
        last = self._last_odometry_px4_us
        if last is not None and px4_us <= last:
            if px4_us < last - RESTART_US:  # PX4 restarted: count from its new clock
                self._odometry_missing_before = self.odometry_missing
                self._odometry_first_px4_us = None
                self._last_odometry_px4_us = px4_us
            return  # a repeated or reordered sample is not a new one
        if last is not None:
            self.odometry_px4_gap.record(px4_us - last)
        self._last_odometry_px4_us = px4_us
        accepted = self._interval_accepted_us
        if accepted is None or now_us <= accepted + _CLOCK_PERIOD_US:
            return  # PX4 is still switching to the requested interval
        if self._odometry_first_px4_us is None:
            self._odometry_first_px4_us, self._odometry_counted = px4_us, 0
        self._odometry_counted += 1

    def _on_local_position(self, local: LocalPositionNed, now_us: int) -> None:
        timeout = self._cfg.telemetry_timeout_us
        if self._odometry_rx_us is not None and now_us - self._odometry_rx_us <= timeout:
            return  # ODOMETRY is the source while it flows
        if self._attitude is None or now_us - self._attitude[1] > timeout:
            return
        attitude = self._attitude[0]
        if not _finite(*local.position, *local.velocity, *attitude.q, *attitude.body_rates):
            self.rejected_samples += 1
            return
        self._publish_sample(
            now_us,
            local.position,
            np.asarray(local.velocity, dtype=np.float64),
            attitude.q,
            attitude.body_rates,
            local.time_boot_ms * 1000,
        )

    def _publish_sample(
        self,
        now_us: int,
        position_ned: tuple[float, float, float],
        velocity_ned: np.ndarray,
        q_ned_frd: tuple[float, float, float, float],
        body_rates_frd: tuple[float, float, float],
        px4_time_us: int,
    ) -> None:
        q = np.asarray(q_ned_frd, dtype=np.float64)
        if float(np.linalg.norm(q)) < 1e-6:
            self.rejected_samples += 1
            return
        roll, pitch, yaw_ned = euler_ned(q)
        position = swap_enu_ned(np.asarray(position_ned, dtype=np.float64))
        velocity = swap_enu_ned(velocity_ned)
        attitude = attitude_enu_flu(q)
        sample = Px4Telemetry(
            rx_us=now_us,
            position_enu=(float(position[0]), float(position[1]), float(position[2])),
            velocity_enu=(float(velocity[0]), float(velocity[1]), float(velocity[2])),
            attitude=(
                float(attitude[0]),
                float(attitude[1]),
                float(attitude[2]),
                float(attitude[3]),
            ),
            yaw_enu=yaw_enu_from_ned(yaw_ned),
            yaw_rate_enu=-yaw_rate_ned(roll, pitch, np.asarray(body_rates_frd)),
            px4_time_us=int(px4_time_us),
        )
        self._telemetry = sample
        self._history.append(sample)
        self._ports.history.publish(tuple(self._history))
        self._ports.telemetry.publish(sample)

    # -- states --------------------------------------------------------------------------------
    def _connected(self, now_us: int, out: list[bytes]) -> None:
        if self._heartbeat_rx_us is not None and (
            now_us - self._heartbeat_rx_us > self._cfg.heartbeat_timeout_us
        ):
            self._enter(LinkState.WAITING, "autopilot heartbeat lost", now_us)
            return
        if not self._interval_done:
            self._request_interval(now_us, out)
        if self._ports.engage.read():
            self._enter(LinkState.ENGAGING, "engage requested: streaming hold setpoints", now_us)
            self._engaging(now_us, out)

    def _engaging(self, now_us: int, out: list[bytes]) -> None:
        # Telemetry is checked below: without it the bring-up fails rather than "lands".
        override, reason = self._fallback(now_us, commands=False, telemetry=False)
        if override is Fallback.LAND and self._armed_us is None:
            self._enter(LinkState.LANDED, f"landing requested before takeoff ({reason})", now_us)
            return
        if self._offboard_us is not None and self._left_offboard(now_us):
            return
        self._stream(now_us, out, "hold", _ZERO, fresh=False)
        if not self._interval_done:
            self._request_interval(now_us, out)
        if now_us - self._t_state_us < self._cfg.prestream_us:
            return
        if not self._telemetry_fresh(now_us):
            since = self._t_state_us if self._telemetry is None else self._telemetry.rx_us
            if now_us - since > self._safety.telemetry_loss_land_us:
                self._enter(LinkState.FAILED, "no telemetry from PX4: not taking off", now_us)
            return
        if override is not Fallback.NONE:
            return  # a hold request pauses the bring-up
        heartbeat = self._heartbeat
        if self._offboard_us is None:
            if heartbeat is not None and heartbeat.main_mode == Px4MainMode.OFFBOARD:
                self._offboard_us = now_us
            else:
                params: Params = (
                    float(MAV_MODE_FLAG_CUSTOM_MODE_ENABLED),
                    float(Px4MainMode.OFFBOARD),
                    0.0, 0.0, 0.0, 0.0, 0.0,
                )  # fmt: skip
                outcome = self._ensure(Command.DO_SET_MODE, params, now_us, out)
                if outcome is _Outcome.ACCEPTED:
                    self._offboard_us = now_us
                elif outcome is not _Outcome.PENDING:
                    self._fail(Command.DO_SET_MODE, "PX4 refused offboard mode", outcome, now_us)
                else:
                    self._waiting_for(Command.DO_SET_MODE, "accept offboard mode")
                return
        if self._armed_us is None:
            if heartbeat is not None and heartbeat.armed:
                self._armed_us = now_us
            else:
                outcome = self._ensure(
                    Command.COMPONENT_ARM_DISARM, (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), now_us, out
                )
                if outcome is _Outcome.ACCEPTED:
                    self._armed_us = now_us
                elif outcome is not _Outcome.PENDING:
                    self._fail(Command.COMPONENT_ARM_DISARM, "PX4 refused to arm", outcome, now_us)
                else:
                    self._waiting_for(Command.COMPONENT_ARM_DISARM, "be ready to arm")
                return
        self._enter(
            LinkState.TAKEOFF,
            f"armed in offboard: climbing to {self._cfg.takeoff_altitude_m} m",
            now_us,
        )

    def _takeoff(self, now_us: int, out: list[bytes]) -> None:
        if self._left_offboard(now_us):
            return
        override, reason = self._fallback(now_us, commands=False)
        if override is Fallback.LAND:
            self._begin_landing(reason, now_us)
            self._landing(now_us, out)
            return
        telemetry = self._telemetry
        if override is Fallback.HOVER or telemetry is None:
            self._stream(now_us, out, "hold", _ZERO, fresh=False)
            return
        error = self._cfg.takeoff_altitude_m - telemetry.position_enu[2]
        if error <= self._cfg.altitude_tolerance_m:
            self._enter(LinkState.ACTIVE, "forwarding runtime commands", now_us)
            self._active(now_us, out)
            return
        rate = self._cfg.climb_rate_mps
        climb = min(max(_CLIMB_GAIN * error, -rate), rate)
        fresh = telemetry.rx_us != self._climb_rx_us
        self._climb_rx_us = telemetry.rx_us
        self._stream(now_us, out, "takeoff", (0.0, 0.0, -climb, 0.0), fresh=fresh)

    def _active(self, now_us: int, out: list[bytes]) -> None:
        if self._left_offboard(now_us):
            return
        override, reason = self._fallback(now_us, commands=True)
        if override is Fallback.LAND:
            self._begin_landing(reason, now_us)
            self._landing(now_us, out)
            return
        command = self._ports.commands.read()
        if override is Fallback.HOVER or command is None:
            self._stream(now_us, out, "hold", _ZERO, fresh=False)
            return
        telemetry = self._telemetry
        target, changed = apply_envelope(
            self._to_setpoint(command.values, command.yaw_enu),
            None if telemetry is None else telemetry.position_enu,
            self._safety,
        )
        fresh = command.seq != self._forwarded_seq
        if fresh:
            self._forwarded_seq = command.seq
            self.commands_forwarded += 1
            self.envelope_interventions += int(changed)
            if self._last_command_us is not None:
                gap = now_us - self._last_command_us
                self.command_gap.record(gap)
                if gap >= self.long_gap_us:
                    self.long_gaps.append((self._last_command_us, now_us))
            self._last_command_us = now_us
        self._stream(now_us, out, "runtime", target, fresh=fresh)

    def _landing(self, now_us: int, out: list[bytes]) -> None:
        heartbeat = self._heartbeat
        if (
            heartbeat is not None
            and not heartbeat.armed
            and self._heartbeat_rx_us is not None
            and self._heartbeat_rx_us >= self._t_state_us
        ):
            if self._landed_state in (LandedState.IN_AIR, LandedState.LANDING):
                self._enter(LinkState.PREEMPTED, "PX4 disarmed in the air", now_us)
            else:
                self._enter(LinkState.LANDED, f"landed and disarmed ({self._reason})", now_us)
            return
        if self._land_method == "px4":
            if self._land_us is None:
                if (
                    heartbeat is not None
                    and self._land_mode(heartbeat)
                    and self._heard_since(self._t_state_us)
                ):
                    self._land_us = now_us
                else:
                    params: Params = (0.0, 0.0, 0.0, _NAN, _NAN, _NAN, _NAN)
                    outcome = self._ensure(Command.NAV_LAND, params, now_us, out)
                    if outcome is _Outcome.ACCEPTED:
                        self._land_us = now_us
                    elif outcome is not _Outcome.PENDING:
                        self._land_method = "descent"
                        self._reason += f"; PX4 land mode {outcome.value}: descending in offboard"
                    self._stream(now_us, out, "hold", _ZERO, fresh=False)
                    return
            if (
                heartbeat is not None
                and self._settled(self._land_us)
                and not self._land_mode(heartbeat)
            ):
                self._enter(LinkState.PREEMPTED, "PX4 left land mode", now_us)
            return  # PX4 flies the landing; no setpoints
        if self._landed_state == LandedState.ON_GROUND:
            self._ensure(
                Command.COMPONENT_ARM_DISARM, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), now_us, out
            )
            self._stream(now_us, out, "hold", _ZERO, fresh=False)
            return
        descent: Setpoint = (0.0, 0.0, self._cfg.descent_rate_mps, 0.0)
        self._stream(now_us, out, "descent", descent, fresh=False)

    # -- helpers ---------------------------------------------------------------------------------
    def _to_setpoint(self, values: tuple[float, float, float, float], yaw_enu: float) -> Setpoint:
        local = command_to_local_ned(np.asarray(values, dtype=np.float64), yaw_enu)
        return (float(local[0]), float(local[1]), float(local[2]), float(local[3]))

    def _enter(self, state: LinkState, reason: str, now_us: int) -> None:
        self._state, self._reason, self._t_state_us = state, reason, now_us
        self._publish_status(now_us)

    def _fail(self, command: Command, what: str, outcome: _Outcome, now_us: int) -> None:
        request = self._requests.get(command)
        attempts = 0 if request is None else request.attempts
        detail = f"{outcome.value} after {attempts} attempts"
        if request is not None and request.result is not None:
            try:
                detail = f"result {MavResult(request.result).name}"
            except ValueError:
                detail = f"result {request.result}"
        if outcome is _Outcome.NOT_READY and request is not None:
            waited = 0 if request.rejected_since_us is None else now_us - request.rejected_since_us
            detail = f"{detail} for {waited / 1e6:.1f} s, {request.transmissions} commands"
        since = None if request is None else request.first_sent_us
        self._enter(LinkState.FAILED, f"{what} ({detail}){self._px4_says(since)}", now_us)

    def _begin_landing(self, reason: str, now_us: int) -> None:
        self._enter(LinkState.LANDING, reason, now_us)
        self._land_method, self._land_us = "px4", None
        self._requests.pop(Command.NAV_LAND, None)

    def _heard_since(self, t_us: int) -> bool:
        return self._heartbeat_rx_us is not None and self._heartbeat_rx_us >= t_us

    def _settled(self, confirmed_us: int | None) -> bool:
        """A heartbeat arrived long enough after ``confirmed_us`` to describe the new state."""
        return (
            confirmed_us is not None
            and self._heartbeat_rx_us is not None
            and self._heartbeat_rx_us - confirmed_us >= _SETTLE_US
        )

    @staticmethod
    def _land_mode(heartbeat: Heartbeat) -> bool:
        return heartbeat.main_mode == Px4MainMode.AUTO and heartbeat.sub_mode == Px4SubMode.LAND

    def _left_offboard(self, now_us: int) -> bool:
        """PX4 left offboard mode or disarmed on its own: stop for good (PREEMPTED)."""
        heartbeat = self._heartbeat
        if heartbeat is None:
            return False
        if self._settled(self._offboard_us) and heartbeat.main_mode != Px4MainMode.OFFBOARD:
            try:
                mode = Px4MainMode(heartbeat.main_mode).name
            except ValueError:
                mode = str(heartbeat.main_mode)
            self._enter(LinkState.PREEMPTED, f"PX4 left offboard mode (now {mode})", now_us)
            return True
        if self._settled(self._armed_us) and not heartbeat.armed:
            self._enter(LinkState.PREEMPTED, "PX4 disarmed", now_us)
            return True
        return False

    def _telemetry_fresh(self, now_us: int) -> bool:
        telemetry = self._telemetry
        return telemetry is not None and now_us - telemetry.rx_us <= self._cfg.telemetry_timeout_us

    def _fallback(
        self, now_us: int, *, commands: bool, telemetry: bool = True
    ) -> tuple[Fallback, str]:
        """Largest of the operator's, the supervisor's and the link's own fallback request
        (stale telemetry if ``telemetry``, stale runtime commands if ``commands``)."""
        level, reason = Fallback.NONE, ""
        for source, requested in (
            ("operator", self._ports.operator_fallback.read()),
            ("plant supervisor", self._ports.supervisor_fallback.read()),
        ):
            if requested > level:
                level, reason = Fallback(requested), f"{source} requested {requested.name.lower()}"
        sample = self._telemetry
        if telemetry and not self._telemetry_fresh(now_us):
            since = self._t_state_us if sample is None else sample.rx_us
            age = now_us - since
            if age > self._safety.telemetry_loss_land_us and level < Fallback.LAND:
                level, reason = Fallback.LAND, f"telemetry lost for {age / 1e6:.2f} s"
            elif level < Fallback.HOVER:
                level, reason = Fallback.HOVER, f"telemetry stale ({age / 1e3:.0f} ms)"
        if commands:
            command = self._ports.commands.read()
            if command is None or now_us - command.t_us > self._cfg.command_timeout_us:
                # None since this state began: the runtime has not taken over yet (it starts
                # once the link is ACTIVE), which the transition log keeps apart from a stall.
                first = command is None or command.t_us < self._t_state_us
                since = self._t_state_us if command is None else max(command.t_us, self._t_state_us)
                age = now_us - since
                if age > self._safety.command_loss_land_us and level < Fallback.LAND:
                    lost = "no runtime command" if first else "runtime commands lost"
                    level, reason = Fallback.LAND, f"{lost} for {age / 1e6:.2f} s"
                elif level < Fallback.HOVER:
                    level = Fallback.HOVER
                    reason = _FIRST_COMMAND if first else "runtime commands stale"
        self._override, self._override_reason = level, reason
        return level, reason

    def _stream(
        self, now_us: int, out: list[bytes], source: str, target: Setpoint, *, fresh: bool
    ) -> None:
        """Send setpoints from ``source``; a change of source fades linearly from the last
        setpoint sent to the new target over ``fallback_fade_us``."""
        cfg = self._cfg
        if source != self._source:
            self._source = source
            self._fade_from = self._last_sp if self._last_sp is not None else target
            self._fade_t0 = now_us if cfg.fallback_fade_us > 0 else None
        if self._fade_t0 is not None:
            elapsed = now_us - self._fade_t0
            if elapsed < cfg.fallback_fade_us:
                if self._last_sp_us is None or now_us - self._last_sp_us >= cfg.poll_period_us:
                    a = elapsed / cfg.fallback_fade_us
                    start = self._fade_from
                    blended: Setpoint = (
                        start[0] + a * (target[0] - start[0]),
                        start[1] + a * (target[1] - start[1]),
                        start[2] + a * (target[2] - start[2]),
                        start[3] + a * (target[3] - start[3]),
                    )
                    self._send_setpoint(blended, now_us, out)
                return
            self._fade_t0 = None
            self._send_setpoint(target, now_us, out)
            return
        if (
            fresh
            or self._last_sp_us is None
            or now_us - self._last_sp_us >= cfg.keepalive_period_us
        ):
            self._send_setpoint(target, now_us, out)

    def _send_setpoint(self, setpoint: Setpoint, now_us: int, out: list[bytes]) -> None:
        message = SetPositionTargetLocalNed(
            time_boot_ms=self._boot_ms(now_us),
            target_system=self._target_system,
            target_component=self._target_component,
            coordinate_frame=MAV_FRAME_LOCAL_NED,
            type_mask=TYPE_MASK_VELOCITY_YAW_RATE,
            position=(0.0, 0.0, 0.0),
            velocity=(setpoint[0], setpoint[1], setpoint[2]),
            acceleration=(0.0, 0.0, 0.0),
            yaw=0.0,
            yaw_rate=setpoint[3],
        )
        out.append(self._codec.encode(message))
        if self._last_sp_us is not None:
            self.setpoint_gap.record(now_us - self._last_sp_us)
        self._last_sp, self._last_sp_us = setpoint, now_us
        self.setpoints_sent += 1

    def _ensure(self, command: Command, params: Params, now_us: int, out: list[bytes]) -> _Outcome:
        """Send ``COMMAND_LONG`` until PX4 accepts or refuses it, or the retries run out."""
        request = self._requests.get(command)
        if request is None or not _same(request.params, params):
            request = self._requests[command] = _Request(params)
        if request.result is not None:
            if request.result == MavResult.ACCEPTED:
                return _Outcome.ACCEPTED
            if request.result in _REFUSED:
                return _Outcome.REFUSED
            if request.result in _NOT_YET:
                if request.rejected_since_us is None:
                    request.rejected_since_us = request.answered_us
                since = (
                    request.rejected_since_us if request.rejected_since_us is not None else now_us
                )
                if now_us - since >= self._cfg.ready_timeout_us:
                    return _Outcome.NOT_READY
                if request.result == MavResult.IN_PROGRESS or (
                    now_us - request.sent_us < self._cfg.command_retry_us
                ):
                    return _Outcome.PENDING
                request.attempts = 0  # answered: the next send is a new command
        if request.attempts and now_us - request.sent_us < self._cfg.command_retry_us:
            return _Outcome.PENDING
        if request.attempts > self._cfg.max_command_retries:
            return _Outcome.EXHAUSTED
        message = CommandLong(
            target_system=self._target_system,
            target_component=self._target_component,
            command=int(command),
            confirmation=min(request.attempts, 255),
            params=params,
        )
        out.append(self._codec.encode(message))
        request.attempts += 1
        request.transmissions += 1
        if request.first_sent_us is None:
            request.first_sent_us = now_us
        request.sent_us = now_us
        request.result = None
        return _Outcome.PENDING

    def _waiting_for(self, command: Command, what: str) -> None:
        """While PX4 answers "not now", say so in the status (state unchanged)."""
        request = self._requests.get(command)
        if request is None or request.rejected_since_us is None:
            return
        self._reason = f"waiting for PX4 to {what}{self._px4_says(request.first_sent_us)}"

    def _request_interval(self, now_us: int, out: list[bytes]) -> None:
        params: Params = (
            float(MSG_ID_ODOMETRY), float(self._cfg.odometry_interval_us), 0.0, 0.0, 0.0, 0.0, 0.0
        )  # fmt: skip
        outcome = self._ensure(Command.SET_MESSAGE_INTERVAL, params, now_us, out)
        if outcome is not _Outcome.PENDING:
            self._interval_done = True
            self.interval_outcome = outcome.value
            if outcome is _Outcome.ACCEPTED:
                self._interval_accepted_us = now_us

    def _boot_ms(self, now_us: int) -> int:
        start = self._t0_us if self._t0_us is not None else now_us
        return ((now_us - start) // 1000) & 0xFFFF_FFFF

    def _publish_status(self, now_us: int) -> None:
        key = (self._state, self._override, self._reason, self._override_reason, self._px4_text)
        if (
            key == self._status_key
            and self._status_us is not None
            and now_us - self._status_us < self._cfg.status_period_us
        ):
            return
        heartbeat = self._heartbeat
        telemetry = self._telemetry
        self._ports.status.publish(
            LinkStatus(
                state=self._state,
                reason=self._reason,
                t_us=now_us,
                heartbeat_rx_us=self._heartbeat_rx_us,
                telemetry_rx_us=None if telemetry is None else telemetry.rx_us,
                armed=heartbeat is not None and heartbeat.armed,
                main_mode=0 if heartbeat is None else heartbeat.main_mode,
                sub_mode=0 if heartbeat is None else heartbeat.sub_mode,
                landed_state=int(self._landed_state),
                battery_remaining=self._battery,
                override=self._override,
                override_reason=self._override_reason,
                target_system=self._target_system,
                target_component=self._target_component,
                setpoints_sent=self.setpoints_sent,
                commands_forwarded=self.commands_forwarded,
                envelope_interventions=self.envelope_interventions,
                px4_text=self._px4_text,
                clock=self.clock.last,
                timesync=self._timesync_estimate,
            )
        )
        self._status_key, self._status_us = key, now_us
