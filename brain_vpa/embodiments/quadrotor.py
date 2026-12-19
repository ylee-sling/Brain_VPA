# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Embodiment adapters and the mock quadrotor plant for Stage S0 dry runs.

``Embodiment`` turns a raw observation into the state vector ``S_t`` that the models expect and
maps the optional goal features of a goal packet into the vehicle frame. ``MockQuadrotor`` is a
kinematic stand-in for PX4 SITL with the delay model of Proposition 4: commanded velocity
passes through a dead time and a first-order lag (0.24 s and 0.5 s are the values Aero-VPA
identified for its simulated vehicle). It renders a procedural RGB-D frame of a world of
cylinders on a textured ground (:class:`~brain_vpa.embodiments.rendering.SceneRenderer`,
renderer 2 since Milestone 13). It exists to exercise the closed loop; it is not a flight
simulator.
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
from .rendering import RENDERER_VERSION, RENDERERS, SceneRenderer, surface_points

__all__ = [
    "Embodiment",
    "MockQuadConfig",
    "MockQuadrotor",
    "PassthroughEmbodiment",
    "Plant",
    "QuadrotorEmbodiment",
    "planar_goal_features",
]

F32 = npt.NDArray[np.float32]


def planar_goal_features(pose: npt.ArrayLike, waypoint: npt.ArrayLike) -> F32:
    """:meth:`QuadrotorEmbodiment.goal_feature` of many rows at once (training, Milestone 13).

    Args:
        pose: vehicle poses ``(x, y, z, yaw)`` [m, m, m, rad] in the odometry frame, ``(N, 4)``.
        waypoint: waypoints ``(x, y, z, yaw)``, ``(N, 4)``; a row that is not finite has no
            waypoint and gives zeros, as ``goal_feature(pose, None)`` does.

    Returns:
        ``(N, 4)`` float32: the waypoint's offset in the vehicle's yaw frame and its yaw
        relative to the vehicle's, wrapped to ``[-pi, pi)`` (equal to ``goal_feature`` row by
        row up to rounding).
    """
    p = np.asarray(pose, dtype=np.float64)
    w = np.asarray(waypoint, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 4 or w.shape != p.shape:
        raise ValueError(f"need (N, 4) poses and waypoints, got {p.shape} and {w.shape}")
    out = np.zeros(p.shape, dtype=np.float64)
    valid = np.isfinite(w).all(axis=1)
    yaw = p[valid, 3]
    cos, sin = np.cos(yaw), np.sin(yaw)
    dx, dy, dz = (w[valid, :3] - p[valid, :3]).T
    out[valid, 0] = cos * dx + sin * dy
    out[valid, 1] = -sin * dx + cos * dy
    out[valid, 2] = dz
    out[valid, 3] = (w[valid, 3] - yaw + np.pi) % (2.0 * np.pi) - np.pi
    return out.astype(np.float32)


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

    def motion(self, obs: Observation) -> tuple[float, float] | None:
        """Speed [m/s] and magnitude of the yaw rate [rad/s] at capture time, or ``None`` if
        the raw state does not carry them (the stop-then-snapshot of L3 then waits for none)."""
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

    def motion(self, obs: Observation) -> tuple[float, float] | None:
        return None


class QuadrotorEmbodiment:
    """State layout ``QUADROTOR_STATE_LABELS``: measured body-frame velocity in slots 0-2 and yaw
    rate in slot 3, goal feature in slots 9-12, efference copy in slots 13-16. A waypoint is
    ``(x, y, z, yaw)`` in the odometry frame [m, m, m, rad]; the goal feature is its offset in
    the body frame, ``(dx, dy, dz, dyaw)``."""

    VELOCITY = slice(0, 3)
    YAW_RATE = 3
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

    def motion(self, obs: Observation) -> tuple[float, float] | None:
        velocity = np.asarray(obs.state[self.VELOCITY], dtype=np.float64)
        return float(np.linalg.norm(velocity)), abs(float(obs.state[self.YAW_RATE]))


@dataclass(frozen=True, slots=True, kw_only=True)
class MockQuadConfig:
    """Parameters of the mock vehicle.

    Attributes:
        t_dead_us, t_lag_us: dead time and first-order lag of the velocity response [us].
        obstacle_radius_m: radius of the cylindrical obstacles [m].
        fov_rad: horizontal field of view of the depth camera [rad].
        depth_range_m: depth range [m].
        altitude_m: flight altitude [m].
        renderer: renderer version (2, or 1 for the column renderer of Milestones 1-12).
        texture_seed: colours and textures of the world (renderer 2; one seed per world).
    """

    t_dead_us: int = 240_000
    t_lag_us: int = 500_000
    obstacle_radius_m: float = 0.3
    fov_rad: float = 1.5
    depth_range_m: float = 8.0
    altitude_m: float = 1.5
    renderer: int = RENDERER_VERSION
    texture_seed: int = 0

    def __post_init__(self) -> None:
        if self.renderer not in RENDERERS:
            raise ValueError(f"renderer must be one of {RENDERERS}, got {self.renderer}")


class MockQuadrotor:
    """Kinematic quadrotor with dead time and lag, cylinders as obstacles, and a procedural
    RGB-D camera."""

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
        self._camera = SceneRenderer(
            spec,
            self._obstacles,
            radius_m=self.cfg.obstacle_radius_m,
            fov_rad=self.cfg.fov_rad,
            depth_range_m=self.cfg.depth_range_m,
            renderer=self.cfg.renderer,
            texture_seed=self.cfg.texture_seed,
        )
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
        points = surface_points(
            self.position,
            self._obstacles,
            radius_m=self.cfg.obstacle_radius_m,
            depth_range_m=self.cfg.depth_range_m,
        )
        return ShieldObservation(self.pose, points)

    def observe(self, now_us: int) -> Observation:
        """RGB-D frame ``(B_v, C, H, W)`` in ``[0, 1]`` and the raw state (goal and efference
        slots left at zero for the embodiment adapter)."""
        spec = self._spec
        views = self._camera.render(self.position, self.yaw)
        state = np.zeros(spec.d_state, dtype=np.float32)
        if spec.d_state == 17:
            state[0:3] = rot_z(self.yaw).T @ self.velocity
            state[3] = self.yaw_rate
            state[4:8] = (math.cos(self.yaw / 2), 0.0, 0.0, math.sin(self.yaw / 2))
            state[8] = self.position[2]
        return Observation(t_cap_us=now_us, views=views, state=state, pose=self.pose)
