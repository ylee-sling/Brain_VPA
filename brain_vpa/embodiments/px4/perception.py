# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Views and obstacle points for a PX4 vehicle.

MAVLink carries the vehicle's state, not its camera. Three sources are provided:

* :class:`KnownMapPerception` renders the RGB-D views and senses obstacle points from a list
  of cylinders and the pose PX4 reports, with the renderer of the mock plant (the same
  renderer version and texture seed give the same frames). It is meant for Stage S0 runs in
  a simulator world whose obstacles are known; the cylinders must match the world.
* :class:`GazeboPerception` (Milestone 14): Gazebo's camera frames (renderer 3), which the
  camera receiver (``brain_vpa.drivers.gz_camera``) publishes with their capture times, and
  for the shield the depth memory's points that the receiver hands it (``shield_points:
  depth``, the default on Gazebo from Milestone 15, J22), or the known map's obstacle points
  (``known``, run 5's; the points from depth then run in shadow only).
* :class:`ExternalPerception` takes frames and points that another bridge thread publishes.

A source is *timed* when its frames carry their own capture time: the adapter then pairs each
frame with the pose and state at that time (``PX4SITLPlantAdapter.observe``). Before its first
frame a timed source returns a blank frame captured at time 0, which the threaded runner never
decides on (Algorithm 1, line 6: a decision needs a new frame).

All are read on the hot path: they never wait.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from ...contracts.buses import LatestValue
from ...contracts.packets import InterfaceSpec
from ...contracts.world import Pose
from ..gazebo.camera import CameraFrame
from ..rendering import SceneRenderer, surface_points
from .config import PerceptionConfig

__all__ = [
    "ExternalPerception",
    "GazeboPerception",
    "KnownMap",
    "KnownMapPerception",
    "Perception",
    "depth_scan_points",
    "make_perception",
]

F64 = npt.NDArray[np.float64]
F32 = npt.NDArray[np.float32]


class Perception(Protocol):
    #: Frames carry their own capture time (module docstring).
    timed: bool

    def views(self, pose: Pose, t_us: int) -> tuple[int, F32]:
        """``(capture time [us], views (B_v, C, H, W) float32 in [0, 1])``."""
        ...

    def obstacles(self, pose: Pose) -> F64:
        """Obstacle points in the world frame, shape ``(N, 3)`` [m]."""
        ...


class KnownMap:
    """The known cylinders of a world: the shield's obstacle points and the clearance.

    Args:
        cfg: cylinders, their radius and the depth range.
    """

    def __init__(self, cfg: PerceptionConfig) -> None:
        self._cfg = cfg
        self._obstacles: F64 = np.asarray(cfg.obstacles_xy, dtype=np.float64).reshape(-1, 2)

    @property
    def obstacles_xy(self) -> F64:
        return self._obstacles.copy()

    def obstacles(self, pose: Pose) -> F64:
        """The nearest surface point of every cylinder within the depth range ``(N, 3)`` [m]."""
        return surface_points(
            pose.position_m,
            self._obstacles,
            radius_m=self._cfg.obstacle_radius_m,
            depth_range_m=self._cfg.depth_range_m,
        )

    def clearance_m(self, position_m: npt.NDArray[Any]) -> float:
        """Horizontal distance to the nearest cylinder surface [m] (``inf`` without any)."""
        if self._obstacles.shape[0] == 0:
            return float("inf")
        offsets = self._obstacles - np.asarray(position_m, dtype=np.float64)[None, :2]
        return float(np.linalg.norm(offsets, axis=1).min()) - self._cfg.obstacle_radius_m


class KnownMapPerception(KnownMap):
    """Procedural camera and obstacle sensing from known cylinders (see the module docstring).

    Args:
        spec: interface specification (view shape).
        cfg: cylinders and camera parameters.
    """

    timed = False

    def __init__(self, spec: InterfaceSpec, cfg: PerceptionConfig) -> None:
        super().__init__(cfg)
        self._spec = spec
        self._camera = SceneRenderer(
            spec,
            self._obstacles,
            radius_m=cfg.obstacle_radius_m,
            fov_rad=cfg.fov_rad,
            depth_range_m=cfg.depth_range_m,
            renderer=cfg.renderer,
            texture_seed=cfg.texture_seed,
        )

    def views(self, pose: Pose, t_us: int) -> tuple[int, F32]:
        return t_us, self._camera.render(pose.position_m, pose.yaw_rad)


class GazeboPerception(KnownMap):
    """Gazebo's frames and the known map's obstacles (see the module docstring).

    The camera receiver writes ``frames`` (each a
    :class:`~brain_vpa.embodiments.gazebo.camera.CameraFrame`) and, in shadow, ``depth_points``
    (the voxel memory's points from depth). The shield reads, with ``cfg.shield_reads ==
    "depth"`` (the default, J22), the points the receiver publishes in ``shield_points``:
    nothing until the first frame after a reset, and never a point the camera has not seen;
    with ``"known"`` the known map's points.

    Args:
        spec: interface specification (view shape).
        cfg: the known cylinders, the depth range and the renderer (3).
        enforce_ownership: keep the single-writer guards of the mailboxes on.
    """

    timed = True

    def __init__(
        self, spec: InterfaceSpec, cfg: PerceptionConfig, *, enforce_ownership: bool = True
    ) -> None:
        super().__init__(cfg)
        self._blank: F32 = np.zeros((spec.n_views, *spec.obs_shape), dtype=np.float32)
        self.frames: LatestValue[CameraFrame | None] = LatestValue(
            None, name="gazebo frames", enforce_ownership=enforce_ownership
        )
        self.depth_points: LatestValue[F64] = LatestValue(
            np.zeros((0, 3)), name="gazebo depth points", enforce_ownership=enforce_ownership
        )
        self.shield_points: LatestValue[F64] = LatestValue(
            np.zeros((0, 3)), name="gazebo shield points", enforce_ownership=enforce_ownership
        )

    @property
    def depth_shield(self) -> bool:
        """The shield reads the depth memory's points (J22), not the known map's."""
        return self._cfg.shield_reads == "depth"

    def obstacles(self, pose: Pose) -> F64:
        """The shield's obstacle points ``(N, 3)`` [m]: the known map's nearest surface points
        (:meth:`KnownMap.obstacles`), or the depth points the camera receiver published last."""
        if self._cfg.shield_reads == "depth":
            return self.shield_points.read()
        return super().obstacles(pose)

    def views(self, pose: Pose, t_us: int) -> tuple[int, F32]:
        frame = self.frames.read()
        if frame is None:
            return 0, self._blank
        return frame.t_cap_us, frame.views

    def set_map(self, obstacles_xy: npt.ArrayLike, radius_m: float) -> None:
        """Replace the known cylinders: the next mission's world (Milestone 14, phase C). Called
        between missions, while no runtime thread reads the map; the map is swapped in one
        assignment, so a reader sees the old map or the new one."""
        if not radius_m > 0.0:
            raise ValueError("radius_m must be positive")
        centres = np.asarray(obstacles_xy, dtype=np.float64).reshape(-1, 2)
        self._cfg = dataclasses.replace(
            self._cfg,
            obstacles_xy=tuple((float(x), float(y)) for x, y in centres),
            obstacle_radius_m=float(radius_m),
        )
        self._obstacles = centres.copy()


class ExternalPerception:
    """Frames and obstacle points published by a bridge thread (one writer per mailbox).

    Until the first frame arrives, views are blank and captured at time 0.
    """

    timed = True

    def __init__(self, spec: InterfaceSpec, *, enforce_ownership: bool = True) -> None:
        self._spec = spec
        self.frames: LatestValue[tuple[int, F32] | None] = LatestValue(
            None, name="external frames", enforce_ownership=enforce_ownership
        )
        self.points: LatestValue[F64] = LatestValue(
            np.zeros((0, 3)), name="external obstacle points", enforce_ownership=enforce_ownership
        )

    def views(self, pose: Pose, t_us: int) -> tuple[int, F32]:
        frame = self.frames.read()
        if frame is None:
            blank = np.zeros((self._spec.n_views, *self._spec.obs_shape), dtype=np.float32)
            return 0, blank
        return frame

    def obstacles(self, pose: Pose) -> F64:
        return self.points.read()


def depth_scan_points(
    depth_m: npt.NDArray[Any], pose: Pose, *, fov_rad: float, depth_range_m: float
) -> F64:
    """World points of a horizontal depth scan with one ray per column (the camera model of
    :mod:`brain_vpa.embodiments.rendering`): column 0 looks to the left edge of the field of
    view; returns at or beyond the depth range are dropped. Shape ``(N, 3)`` [m]."""
    depth = np.asarray(depth_m, dtype=np.float64).reshape(-1)
    azimuth = pose.yaw_rad + np.linspace(fov_rad / 2, -fov_rad / 2, depth.shape[0])
    hit = depth < depth_range_m - 1e-9
    xy = pose.position_m[None, :2] + depth[hit, None] * np.column_stack(
        [np.cos(azimuth[hit]), np.sin(azimuth[hit])]
    )
    points: F64 = np.column_stack([xy, np.full(xy.shape[0], pose.position_m[2])])
    return points


def make_perception(spec: InterfaceSpec, cfg: PerceptionConfig) -> Perception:
    if cfg.source == "known_map":
        return KnownMapPerception(spec, cfg)
    if cfg.source == "gazebo":
        return GazeboPerception(spec, cfg)
    return ExternalPerception(spec)
