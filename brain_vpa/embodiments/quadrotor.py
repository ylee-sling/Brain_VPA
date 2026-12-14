# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Embodiment adapters and the mock quadrotor plant for Stage S0 dry runs.

``Embodiment`` turns a raw observation into the state vector ``S_t`` that the models expect and
maps the optional goal features of a goal packet into the vehicle frame. ``MockQuadrotor`` is a
kinematic stand-in for PX4 SITL with the delay model of Proposition 4: commanded velocity
passes through a dead time and a first-order lag (0.24 s and 0.5 s are the values Aero-VPA
identified for its simulated vehicle). It renders a procedural RGB-D frame by casting one
horizontal ray per image column against cylindrical obstacles. It exists to exercise the
closed loop; it is not a flight simulator.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from ..contracts.packets import InterfaceSpec
from ..contracts.world import F64, Observation, Pose, ShieldObservation
from ..numerics import rot_z, wrap_angle

__all__ = [
    "Embodiment",
    "MockQuadConfig",
    "MockQuadrotor",
    "PassthroughEmbodiment",
    "Plant",
    "QuadrotorEmbodiment",
]

F32 = npt.NDArray[np.float32]


class Embodiment(Protocol):
    """Embodiment-specific glue between observations, goal features and ``S_t``."""

    def assemble_state(
        self, obs: Observation, waypoint: npt.NDArray[Any] | None, a_bar: F64
    ) -> F32:
        """Return ``S_t``, shape ``(d_s,)`` float32, with goal and efference slots filled."""
        ...

    def goal_feature(self, pose: Pose, waypoint: npt.NDArray[Any] | None) -> F32:
        """Goal feature in the vehicle frame, shape ``(d_goal_feature,)`` float32."""
        ...

    def bearing(self, pose: Pose, waypoint: npt.NDArray[Any]) -> float | None:
        """Body-frame azimuth of the waypoint [rad], or ``None`` if it has no bearing."""
        ...


class Plant(Protocol):
    """What the lockstep runner needs from a vehicle or a simulator."""

    def observe(self, now_us: int) -> Observation: ...

    def shield_observation(self) -> ShieldObservation: ...

    def write(self, command: F64, t_us: int) -> None: ...

    def step(self, dt_us: int) -> None: ...


class PassthroughEmbodiment:
    """Embodiment without goal features: ``S_t`` is the raw state (fixed-base arm)."""

    def __init__(self, spec: InterfaceSpec) -> None:
        self._d_goal = spec.d_goal_feature

    def assemble_state(
        self, obs: Observation, waypoint: npt.NDArray[Any] | None, a_bar: F64
    ) -> F32:
        return np.asarray(obs.state, dtype=np.float32)

    def goal_feature(self, pose: Pose, waypoint: npt.NDArray[Any] | None) -> F32:
        return np.zeros(self._d_goal, dtype=np.float32)

    def bearing(self, pose: Pose, waypoint: npt.NDArray[Any]) -> float | None:
        return None


class QuadrotorEmbodiment:
    """State layout ``QUADROTOR_STATE_LABELS``: goal feature in slots 9-12, efference copy in
    slots 13-16. A waypoint is ``(x, y, z, yaw)`` in the odometry frame [m, m, m, rad]; the goal
    feature is its offset in the body frame, ``(dx, dy, dz, dyaw)``."""

    GOAL = slice(9, 13)
    EFFERENCE = slice(13, 17)

    def __init__(self, spec: InterfaceSpec) -> None:
        if spec.d_state != 17 or spec.d_goal_feature != 4 or spec.d_action != 4:
            raise ValueError("QuadrotorEmbodiment needs d_s = 17, d_goal_feature = 4, d_a = 4")

    def goal_feature(self, pose: Pose, waypoint: npt.NDArray[Any] | None) -> F32:
        if waypoint is None:
            return np.zeros(4, dtype=np.float32)
        target = np.asarray(waypoint, dtype=np.float64)
        offset = rot_z(pose.yaw_rad).T @ (target[:3] - pose.position_m)
        return np.array([*offset, wrap_angle(float(target[3]) - pose.yaw_rad)], dtype=np.float32)

    def assemble_state(
        self, obs: Observation, waypoint: npt.NDArray[Any] | None, a_bar: F64
    ) -> F32:
        state = np.array(obs.state, dtype=np.float32, copy=True)
        state[self.GOAL] = self.goal_feature(obs.pose, waypoint)
        state[self.EFFERENCE] = np.asarray(a_bar, dtype=np.float32)
        return state

    def bearing(self, pose: Pose, waypoint: npt.NDArray[Any]) -> float | None:
        feature = self.goal_feature(pose, waypoint)
        if math.hypot(float(feature[0]), float(feature[1])) < 1e-6:
            return None
        return math.atan2(float(feature[1]), float(feature[0]))


@dataclass(frozen=True, slots=True, kw_only=True)
class MockQuadConfig:
    """Parameters of the mock vehicle.

    Attributes:
        t_dead_us, t_lag_us: dead time and first-order lag of the velocity response [us].
        obstacle_radius_m: radius of the cylindrical obstacles [m].
        fov_rad: horizontal field of view of the depth camera [rad].
        depth_range_m: depth range [m].
        altitude_m: flight altitude [m].
    """

    t_dead_us: int = 240_000
    t_lag_us: int = 500_000
    obstacle_radius_m: float = 0.3
    fov_rad: float = 1.5
    depth_range_m: float = 8.0
    altitude_m: float = 1.5


class MockQuadrotor:
    """Kinematic quadrotor with dead time and lag, cylinders as obstacles, and a ray-cast camera."""

    def __init__(
        self,
        spec: InterfaceSpec,
        obstacles_xy: npt.NDArray[Any],
        cfg: MockQuadConfig | None = None,
        *,
        start_xy: tuple[float, float] = (0.0, 0.0),
        yaw_rad: float = 0.0,
    ) -> None:
        self._spec = spec
        self.cfg = cfg if cfg is not None else MockQuadConfig()
        self._obstacles = np.asarray(obstacles_xy, dtype=np.float64).reshape(-1, 2)
        self.position = np.array([start_xy[0], start_xy[1], self.cfg.altitude_m], dtype=np.float64)
        self.yaw = float(yaw_rad)
        self.velocity = np.zeros(3, dtype=np.float64)
        self.yaw_rate = 0.0
        self.now_us = 0
        self.crashed = False
        self.min_clearance_m = math.inf
        self._queue: deque[tuple[int, F64]] = deque()
        self._applied = np.zeros(spec.d_action, dtype=np.float64)
        self.min_clearance_m = self.clearance_m

    # -- actuator port and dynamics -------------------------------------------
    def write(self, command: F64, t_us: int) -> None:
        """Accept a body-frame velocity setpoint ``(v_x, v_y, v_z, yaw_rate)``."""
        self._queue.append((t_us, np.array(command, dtype=np.float64)))

    def step(self, dt_us: int) -> None:
        """Advance the vehicle by ``dt_us``: dead time, first-order lag, integration."""
        self.now_us += dt_us
        while self._queue and self._queue[0][0] + self.cfg.t_dead_us <= self.now_us:
            self._applied = self._queue.popleft()[1]
        dt = dt_us / 1e6
        gain = 1.0 if self.cfg.t_lag_us <= 0 else 1.0 - math.exp(-dt_us / self.cfg.t_lag_us)
        target = rot_z(self.yaw) @ self._applied[:3]
        self.velocity = self.velocity + gain * (target - self.velocity)
        self.yaw_rate += gain * (float(self._applied[3]) - self.yaw_rate)
        self.position = self.position + dt * self.velocity
        self.yaw = wrap_angle(self.yaw + dt * self.yaw_rate)
        self.min_clearance_m = min(self.min_clearance_m, self.clearance_m)
        if self.clearance_m < 0.0:
            self.crashed = True

    @property
    def clearance_m(self) -> float:
        """Distance from the vehicle to the nearest obstacle surface [m]."""
        if self._obstacles.shape[0] == 0:
            return math.inf
        distance = np.linalg.norm(self._obstacles - self.position[None, :2], axis=1)
        return float(distance.min()) - self.cfg.obstacle_radius_m

    @property
    def pose(self) -> Pose:
        return Pose(self.position, self.yaw)

    # -- sensors ---------------------------------------------------------------
    def shield_observation(self) -> ShieldObservation:
        """Nearest surface point of every obstacle within depth range, at flight altitude."""
        offsets = self.position[None, :2] - self._obstacles
        distance = np.linalg.norm(offsets, axis=1)
        near = distance - self.cfg.obstacle_radius_m <= self.cfg.depth_range_m
        unit = offsets[near] / np.maximum(distance[near], 1e-9)[:, None]
        surface = self._obstacles[near] + self.cfg.obstacle_radius_m * unit
        points = np.column_stack([surface, np.full(surface.shape[0], self.position[2])])
        return ShieldObservation(self.pose, points)

    def _depth_columns(self, width: int) -> F64:
        azimuth = self.yaw + np.linspace(self.cfg.fov_rad / 2, -self.cfg.fov_rad / 2, width)
        directions = np.column_stack([np.cos(azimuth), np.sin(azimuth)])
        depth = np.full(width, self.cfg.depth_range_m, dtype=np.float64)
        if self._obstacles.shape[0]:
            to_center = self._obstacles - self.position[None, :2]
            along = directions @ to_center.T
            perp_sq = np.sum(to_center**2, axis=1)[None, :] - along**2
            radius_sq = self.cfg.obstacle_radius_m**2
            hit = (along > 0.0) & (perp_sq <= radius_sq)
            reach = np.where(hit, along - np.sqrt(np.maximum(radius_sq - perp_sq, 0.0)), np.inf)
            depth = np.minimum(depth, np.clip(reach.min(axis=1), 0.0, None))
        return depth

    def observe(self, now_us: int) -> Observation:
        """RGB-D frame ``(B_v, C, H, W)`` in ``[0, 1]`` and the raw state (goal and efference
        slots left at zero for the embodiment adapter)."""
        spec = self._spec
        channels, height, width = spec.obs_shape
        depth = self._depth_columns(width) / self.cfg.depth_range_m
        rows = np.linspace(0.0, 1.0, height)[:, None]
        frame = np.empty((channels, height, width), dtype=np.float32)
        frame[0] = 1.0 - depth[None, :]
        if channels > 1:
            frame[1] = rows * depth[None, :]
        if channels > 2:
            frame[2] = 0.5
        if channels > 3:
            frame[3] = depth[None, :]
        state = np.zeros(spec.d_state, dtype=np.float32)
        if spec.d_state == 17:
            state[0:3] = rot_z(self.yaw).T @ self.velocity
            state[3] = self.yaw_rate
            state[4:8] = (math.cos(self.yaw / 2), 0.0, 0.0, math.sin(self.yaw / 2))
            state[8] = self.position[2]
        views = np.repeat(frame[None], spec.n_views, axis=0)
        return Observation(t_cap_us=now_us, views=views, state=state, pose=self.pose)
