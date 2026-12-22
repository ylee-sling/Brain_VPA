# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""``PX4SITLPlantAdapter``: the runtime's plant interface over a PX4 vehicle.

This is the only part of the adapter that the reflex and fast threads call. It reads and
publishes mailboxes and runs the procedural renderer; it never touches a socket, never takes
a lock and never waits. The MAVLink side (:class:`~brain_vpa.embodiments.px4.link.Px4Link`)
runs in its own I/O thread (``brain_vpa.drivers.mavlink_udp``) or, in lockstep tests, in
:class:`~brain_vpa.embodiments.px4.fake.LoopbackPx4Plant`.

Call order inside one reflex tick (Algorithm 1, lines 1-5): ``shield_observation()`` gives the
executor the pose and obstacles, the shield checks the command against that pose, and
``write()`` publishes it together with the yaw it was checked at. The link rotates the command
into PX4's local frame with that same yaw, so PX4 receives the world-frame velocity that the
shield approved.

**Capture time** (Milestone 14). A camera frame is captured before it arrives (Gazebo: rendering
and transport, 10-15 ms at 50 Hz, plus up to a frame period of waiting), so the newest pose
sample is younger than the frame. With a timed perception source, ``observe()`` returns the pose
and state *at the frame's capture time* (:func:`telemetry_at`): it interpolates the link's
telemetry history, whose samples it places on the stack's clock by their PX4 timestamps and
arrival times. The shield keeps the newest pose: it acts now.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import numpy.typing as npt

from ...contracts.packets import InterfaceSpec
from ...contracts.world import Observation, Pose, ShieldObservation
from ...numerics import rot_z, wrap_angle
from .perception import Perception
from .ports import ActuatorCommand, Fallback, LinkPorts, LinkStatus, Px4Telemetry

__all__ = ["PAIRINGS", "PX4SITLPlantAdapter", "state_from_telemetry", "telemetry_at"]

F32 = npt.NDArray[np.float32]

#: How :func:`telemetry_at` found a sample: between two samples, clamped to the oldest (the
#: time is older than the history), clamped to the newest (no sample after it yet), or none.
PAIRINGS = ("interpolated", "before_history", "after_newest", "no_telemetry")


def _lerp(a: tuple[float, ...], b: tuple[float, ...], w: float) -> tuple[float, ...]:
    return tuple(x + (y - x) * w for x, y in zip(a, b, strict=True))


def _interpolate(a: Px4Telemetry, b: Px4Telemetry, w: float) -> Px4Telemetry:
    """The sample a fraction ``w`` of the way from ``a`` to ``b``: positions, velocities and
    rates linearly, the yaw along the shorter arc, the attitude by normalised linear
    interpolation of the nearer quaternions."""
    qa, qb = a.attitude, b.attitude
    if sum(x * y for x, y in zip(qa, qb, strict=True)) < 0.0:
        qb = (-qb[0], -qb[1], -qb[2], -qb[3])
    q = _lerp(qa, qb, w)
    norm = math.sqrt(sum(x * x for x in q)) or 1.0
    position = _lerp(a.position_enu, b.position_enu, w)
    velocity = _lerp(a.velocity_enu, b.velocity_enu, w)
    return Px4Telemetry(
        rx_us=a.rx_us + round((b.rx_us - a.rx_us) * w),
        position_enu=(position[0], position[1], position[2]),
        velocity_enu=(velocity[0], velocity[1], velocity[2]),
        attitude=(q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm),
        yaw_enu=wrap_angle(a.yaw_enu + wrap_angle(b.yaw_enu - a.yaw_enu) * w),
        yaw_rate_enu=a.yaw_rate_enu + (b.yaw_rate_enu - a.yaw_rate_enu) * w,
        px4_time_us=a.px4_time_us + round((b.px4_time_us - a.px4_time_us) * w),
    )


def _lower_envelope(points: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Lower convex hull of points sorted by strictly increasing first coordinate."""
    hull: list[tuple[int, int]] = []
    for p in points:
        while (
            len(hull) >= 2
            and (
                (hull[-1][0] - hull[-2][0]) * (p[1] - hull[-2][1])
                - (hull[-1][1] - hull[-2][1]) * (p[0] - hull[-2][0])
            )
            <= 0
        ):
            hull.pop()
        hull.append(p)
    return hull


def telemetry_at(history: tuple[Px4Telemetry, ...], t_us: int) -> tuple[Px4Telemetry | None, str]:
    """The telemetry at ``t_us`` on the stack's clock, and how it was found (:data:`PAIRINGS`).

    A sample's time is its PX4 timestamp placed on the stack's clock by the lower envelope of
    the history's (PX4 time, arrival) pairs: the earliest arrival that every sample allows, so a
    sample that came late is not taken for a later state. The envelope is local (the history
    spans about a second): a lockstep simulator's real-time factor changes with its load, which
    one line over many seconds would not follow. Samples before a PX4 restart (a timestamp that
    goes back) are not used; outside the history the nearest end is returned.
    """
    if not history:
        return None, PAIRINGS[3]
    first = len(history) - 1
    while first > 0 and history[first - 1].px4_time_us < history[first].px4_time_us:
        first -= 1
    run = history[first:]
    hull = _lower_envelope([(s.px4_time_us, s.rx_us) for s in run])

    def when(sample: Px4Telemetry) -> int:
        x = sample.px4_time_us
        for (x1, y1), (x2, y2) in itertools.pairwise(hull):
            if x1 <= x <= x2:
                return y1 + round((x - x1) * (y2 - y1) / (x2 - x1))
        return hull[0][1] if x <= hull[0][0] else hull[-1][1]

    newest = run[-1]
    later, t_later = newest, when(newest)
    if t_us >= t_later:
        return newest, PAIRINGS[0] if t_us == t_later else PAIRINGS[2]
    for sample in reversed(run[:-1]):
        t_a = when(sample)
        if t_a <= t_us:
            w = (t_us - t_a) / (t_later - t_a) if t_later > t_a else 0.0
            return _interpolate(sample, later, w), PAIRINGS[0]
        later, t_later = sample, t_a
    return later, PAIRINGS[1]


def state_from_telemetry(spec: InterfaceSpec, telemetry: Px4Telemetry | None) -> F32:
    """Raw state ``S_t`` in the quadrotor layout: slots 0-2 body (FLU heading-frame) velocity
    [m/s], 3 yaw rate [rad/s], 4-7 attitude quaternion ``(w, x, y, z)`` of FLU in ENU, 8
    altitude [m]. Goal and efference slots stay zero; the embodiment adapter fills them."""
    state = np.zeros(spec.d_state, dtype=np.float32)
    state[4] = 1.0
    if telemetry is None:
        return state
    velocity = np.asarray(telemetry.velocity_enu, dtype=np.float64)
    state[0:3] = rot_z(telemetry.yaw_enu).T @ velocity
    state[3] = telemetry.yaw_rate_enu
    state[4:8] = telemetry.attitude
    state[8] = telemetry.position_enu[2]
    return state


class PX4SITLPlantAdapter:
    """Plant facade over the link mailboxes (``Plant`` and ``ActuatorPort`` protocols).

    Args:
        spec: interface specification; must be the quadrotor layout (``d_s = 17``, ``d_a = 4``).
        perception: source of views and obstacle points.
        enforce_ownership: keep the single-writer guards of the mailboxes on.
    """

    def __init__(
        self, spec: InterfaceSpec, perception: Perception, *, enforce_ownership: bool = True
    ) -> None:
        if spec.d_state != 17 or spec.d_action != 4:
            raise ValueError("the PX4 adapter expects the quadrotor interface (d_s = 17, d_a = 4)")
        self.spec = spec
        self.perception = perception
        self.ports = LinkPorts.create(enforce_ownership=enforce_ownership)
        self._seq = 0
        self._yaw_checked = 0.0
        self._origin = Pose(np.zeros(3), 0.0)
        #: How each observation's pose was paired with its frame (fast thread; timed sources).
        self.pairings: dict[str, int] = dict.fromkeys(PAIRINGS, 0)

    # -- Plant protocol (hot path) ------------------------------------------------
    def _pose(self, telemetry: Px4Telemetry | None) -> Pose:
        if telemetry is None:
            return self._origin
        return Pose(np.asarray(telemetry.position_enu, dtype=np.float64), telemetry.yaw_enu)

    def observe(self, now_us: int) -> Observation:
        """Views, pose and ``S_t`` of one capture time.

        A timed perception source gives the newest frame and its capture time, and the pose and
        state are the telemetry at that time (module docstring). Otherwise the views are taken
        at the newest pose sample, whose arrival time is the capture time (``now_us`` before the
        first sample)."""
        telemetry = self.ports.telemetry.read()
        if self.perception.timed:
            t_cap, views = self.perception.views(self._pose(telemetry), now_us)
            sample = telemetry
            if t_cap > 0:
                found, how = telemetry_at(self.ports.history.read(), t_cap)
                self.pairings[how] += 1
                sample = telemetry if found is None else found
            state = state_from_telemetry(self.spec, sample)
            return Observation(t_cap_us=t_cap, views=views, state=state, pose=self._pose(sample))
        pose = self._pose(telemetry)
        t_pose = now_us if telemetry is None else telemetry.rx_us
        t_cap, views = self.perception.views(pose, t_pose)
        state = state_from_telemetry(self.spec, telemetry)
        return Observation(t_cap_us=t_cap, views=views, state=state, pose=pose)

    def sample_at(self, t_us: int) -> Px4Telemetry | None:
        """The telemetry at ``t_us`` on the stack's clock (:func:`telemetry_at`); any thread may
        call it (it only reads mailboxes)."""
        found, _ = telemetry_at(self.ports.history.read(), t_us)
        return found

    def shield_observation(self) -> ShieldObservation:
        """Pose and obstacle points for the shield; remembers the yaw for the next ``write``."""
        pose = self._pose(self.ports.telemetry.read())
        self._yaw_checked = pose.yaw_rad
        return ShieldObservation(pose, self.perception.obstacles(pose))

    def write(self, command: npt.NDArray[Any], t_us: int) -> None:
        """Publish the executor's command ``(v_x, v_y, v_z, yaw_rate)`` [m/s, rad/s]."""
        values = np.asarray(command, dtype=np.float64).reshape(-1)
        if values.shape != (4,):
            values = np.zeros(4, dtype=np.float64)
        self._seq += 1
        self.ports.commands.publish(
            ActuatorCommand(
                self._seq,
                int(t_us),
                (float(values[0]), float(values[1]), float(values[2]), float(values[3])),
                self._yaw_checked,
            )
        )

    def step(self, dt_us: int) -> None:
        """No-op: PX4 advances on its own clock. (Lockstep runs against the fake vehicle use
        :class:`~brain_vpa.embodiments.px4.fake.LoopbackPx4Plant`, whose ``step`` pumps the
        link and the vehicle.)"""
        return

    # -- operator interface ------------------------------------------------------------
    def engage(self) -> None:
        """Allow the link to take offboard control, arm and climb to the takeoff altitude."""
        self.ports.engage.publish(True)

    def request_fallback(self, kind: Fallback) -> None:
        """Operator override: ``HOVER``, ``LAND`` or back to ``NONE``."""
        self.ports.operator_fallback.publish(Fallback(kind))

    @property
    def status(self) -> LinkStatus:
        return self.ports.status.read()

    def telemetry_age_us(self, now_us: int) -> int | None:
        telemetry = self.ports.telemetry.read()
        return None if telemetry is None else now_us - telemetry.rx_us
