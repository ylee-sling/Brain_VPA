# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Privileged expert for DAgger, and the heuristic primitive labels.

The expert sees what the learner does not: the true pose and every obstacle of the world.
It is a stateless feedback law, so the command it would give at a recorded state can be
recomputed exactly when the episode is labelled. It may also drive the vehicle (DAgger's
``beta`` mixture). In that case it runs inside the brainstem tick through the collection
probe, so this module is on the scanned fast path: it contains no locks, no waits and no I/O.

The law works in the odometry frame:

1. Attraction: ``v = k_p (w - p)``. The horizontal part is clipped to ``v_max`` and the
   vertical part to ``v_z_max``.
2. Clearance: for every cylinder whose surface is closer than ``influence_m``, the speed
   of approach ``a = -n . v`` is limited to ``k_c (d - d_safe)``, the margin it keeps beyond
   the shield's. The removed approach speed is turned into a tangential slide, so that a
   goal directly behind an obstacle does not stall the expert. The slide goes to the side
   that the goal direction favours; near-symmetric cases go to a fixed side.
3. Heading: far from the waypoint it faces the direction of travel, so that the camera
   sees what lies ahead. Near the waypoint it turns to the waypoint's yaw.

The command is the body-frame setpoint ``(v_x, v_y, v_z, yaw_rate)`` of
:func:`brain_vpa.contracts.quadrotor_px4_sitl_spec`.

The primitive vocabulary (N_u = 6) that :func:`label_primitive` uses is a planning choice,
not taken from the paper. VPA trained on heuristic primitive labels, and this is one such
heuristic: hold, forward, left, right, back, reorient (yaw or climb in place).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from ..contracts.world import F64, Pose
from ..numerics import rot_z, wrap_angle

__all__ = [
    "PRIMITIVE_NAMES",
    "ExpertConfig",
    "PrimitiveLabelConfig",
    "PrivilegedExpert",
    "label_primitive",
]

#: Heuristic primitive vocabulary of the quadrotor (N_u = 6). A planning choice.
PRIMITIVE_NAMES: tuple[str, ...] = ("hold", "forward", "left", "right", "back", "reorient")


@dataclass(frozen=True, slots=True, kw_only=True)
class ExpertConfig:
    """Gains and limits of the expert (planning values for the mock and SITL vehicles).

    Attributes:
        k_p: position gain [1/s]. With 0.24 s dead time and 0.5 s lag, 0.8 leaves a phase
            margin of about 57 degrees.
        v_max_mps, v_z_max_mps: horizontal and vertical speed limits [m/s].
        k_yaw: heading gain [1/s]; yaw_rate_max: yaw-rate limit [rad/s] (below the PX4
            adapter's 1.5 rad/s envelope, with room for K3's perturbation).
        influence_m: obstacles closer than this (surface distance) shape the command [m].
        d_safe_m: clearance the expert keeps from a surface [m]; larger than the shield's
            0.55 m margin, so that the expert rarely needs the shield.
        k_c: gain of the allowed approach speed ``k_c (d - d_safe)`` [1/s].
        slide: fraction of the removed approach speed turned into a tangential slide.
        side_deadband: below this ratio ``|n x e| / |e|`` the slide goes to the default side.
        face_travel_m: beyond this distance from the waypoint, face the direction of travel [m];
            within it, turn to the waypoint's yaw, so that the vehicle arrives facing it
            (milestones are poses, Milestone 14).
        min_travel_mps: slower than this, keep the waypoint's yaw [m/s].
    """

    k_p: float = 0.8
    v_max_mps: float = 1.0
    v_z_max_mps: float = 0.5
    k_yaw: float = 2.0
    yaw_rate_max: float = 1.0
    influence_m: float = 2.0
    d_safe_m: float = 1.1
    k_c: float = 0.5
    slide: float = 1.0
    side_deadband: float = 0.05
    face_travel_m: float = 2.0
    min_travel_mps: float = 0.2

    def __post_init__(self) -> None:
        if min(self.k_p, self.v_max_mps, self.v_z_max_mps, self.k_yaw, self.yaw_rate_max) <= 0:
            raise ValueError("gains and limits must be positive")
        if not 0.0 <= self.d_safe_m < self.influence_m:
            raise ValueError("need 0 <= d_safe_m < influence_m")


class PrivilegedExpert:
    """Stateless expert over a world of vertical cylinders.

    Args:
        obstacles_xy: cylinder centres in the odometry frame, shape ``(n, 2)`` [m].
        obstacle_radius_m: cylinder radius [m].
        cfg: gains and limits.
    """

    def __init__(
        self,
        obstacles_xy: npt.NDArray[Any],
        obstacle_radius_m: float,
        cfg: ExpertConfig | None = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else ExpertConfig()
        self._centres = np.asarray(obstacles_xy, dtype=np.float64).reshape(-1, 2).copy()
        self._radius = float(obstacle_radius_m)

    @property
    def obstacles_xy(self) -> F64:
        return self._centres.copy()

    def world_velocity(self, position_m: npt.NDArray[Any], waypoint: npt.NDArray[Any]) -> F64:
        """Commanded velocity in the odometry frame, shape ``(3,)`` [m/s]."""
        cfg = self.cfg
        p = np.asarray(position_m, dtype=np.float64)
        w = np.asarray(waypoint, dtype=np.float64)
        error = w[:3] - p
        v = cfg.k_p * error
        speed = math.hypot(float(v[0]), float(v[1]))
        if speed > cfg.v_max_mps:
            v[:2] *= cfg.v_max_mps / speed
        v[2] = min(max(float(v[2]), -cfg.v_z_max_mps), cfg.v_z_max_mps)
        if self._centres.shape[0]:
            offsets = p[None, :2] - self._centres
            axis = np.linalg.norm(offsets, axis=1)
            surface = axis - self._radius
            goal_xy = error[:2]
            goal_norm = max(math.hypot(float(goal_xy[0]), float(goal_xy[1])), 1e-9)
            for j in np.argsort(-surface):  # farthest first, nearest last
                d = float(surface[j])
                if d >= cfg.influence_m or float(axis[j]) < 1e-9:
                    continue
                n = offsets[j] / float(axis[j])
                approach = -float(n @ v[:2])
                allowed = cfg.k_c * max(d - cfg.d_safe_m, 0.0)
                excess = approach - allowed
                if excess <= 0.0:
                    continue
                cross = float(n[0] * goal_xy[1] - n[1] * goal_xy[0]) / goal_norm
                side = -1.0 if cross < -cfg.side_deadband else 1.0
                tangent = side * np.array([-n[1], n[0]])
                v[:2] = v[:2] + excess * n + cfg.slide * excess * tangent
            speed = math.hypot(float(v[0]), float(v[1]))
            if speed > cfg.v_max_mps:
                v[:2] *= cfg.v_max_mps / speed
        return np.asarray(v, dtype=np.float64)

    def command(self, pose: Pose, waypoint: npt.NDArray[Any] | None) -> F64:
        """Body-frame setpoint ``(v_x, v_y, v_z, yaw_rate)``; zero without a waypoint."""
        if waypoint is None:
            return np.zeros(4, dtype=np.float64)
        cfg = self.cfg
        w = np.asarray(waypoint, dtype=np.float64)
        p = np.asarray(pose.position_m, dtype=np.float64)
        v = self.world_velocity(p, w)
        distance = math.hypot(float(w[0] - p[0]), float(w[1] - p[1]))
        travel = math.hypot(float(v[0]), float(v[1]))
        if distance > cfg.face_travel_m and travel > cfg.min_travel_mps:
            heading = math.atan2(float(v[1]), float(v[0]))
        else:
            heading = float(w[3]) if w.shape[0] > 3 else pose.yaw_rad
        yaw_rate = cfg.k_yaw * wrap_angle(heading - pose.yaw_rad)
        yaw_rate = min(max(yaw_rate, -cfg.yaw_rate_max), cfg.yaw_rate_max)
        body = rot_z(pose.yaw_rad).T @ v
        return np.array([body[0], body[1], body[2], yaw_rate], dtype=np.float64)


@dataclass(frozen=True, slots=True, kw_only=True)
class PrimitiveLabelConfig:
    """Thresholds of the heuristic labels.

    Attributes:
        still_mps: a horizontal speed below this counts as standing still [m/s].
        turn_rate: a yaw rate above this counts as reorienting [rad/s].
        climb_mps: a vertical speed above this counts as reorienting [m/s].
        forward_rad: half-angle of the forward sector around the body x axis [rad].
        back_rad: half-angle of the backward sector [rad].
    """

    still_mps: float = 0.15
    turn_rate: float = 0.3
    climb_mps: float = 0.15
    forward_rad: float = math.pi / 6.0
    back_rad: float = math.pi / 6.0


def label_primitive(command: npt.NDArray[Any], cfg: PrimitiveLabelConfig | None = None) -> int:
    """Index into :data:`PRIMITIVE_NAMES` for a body-frame command ``(v_x, v_y, v_z, r)``."""
    c = cfg if cfg is not None else PrimitiveLabelConfig()
    v_x, v_y, v_z, rate = (float(x) for x in np.asarray(command, dtype=np.float64)[:4])
    if math.hypot(v_x, v_y) < c.still_mps:
        return 5 if abs(rate) >= c.turn_rate or abs(v_z) >= c.climb_mps else 0
    azimuth = math.atan2(v_y, v_x)
    if abs(azimuth) <= c.forward_rad:
        return 1
    if abs(azimuth) >= math.pi - c.back_rad:
        return 4
    return 2 if azimuth > 0.0 else 3
