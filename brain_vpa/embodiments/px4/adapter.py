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
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from ...contracts.packets import InterfaceSpec
from ...contracts.world import Observation, Pose, ShieldObservation
from ...numerics import rot_z
from .perception import Perception
from .ports import ActuatorCommand, Fallback, LinkPorts, LinkStatus, Px4Telemetry

__all__ = ["PX4SITLPlantAdapter", "state_from_telemetry"]

F32 = npt.NDArray[np.float32]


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

    # -- Plant protocol (hot path) ------------------------------------------------
    def _pose(self, telemetry: Px4Telemetry | None) -> Pose:
        if telemetry is None:
            return self._origin
        return Pose(np.asarray(telemetry.position_enu, dtype=np.float64), telemetry.yaw_enu)

    def observe(self, now_us: int) -> Observation:
        """Latest pose sample, views rendered or taken at that pose, and ``S_t``. The capture
        time is the arrival time of the pose sample (``now_us`` before the first sample)."""
        telemetry = self.ports.telemetry.read()
        pose = self._pose(telemetry)
        t_pose = now_us if telemetry is None else telemetry.rx_us
        t_cap, views = self.perception.views(pose, t_pose)
        state = state_from_telemetry(self.spec, telemetry)
        return Observation(t_cap_us=t_cap, views=views, state=state, pose=pose)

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
