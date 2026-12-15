# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Procedural perception shared by the mock plant and the PX4 known-map perception.

The world is a set of vertical cylinders. The camera casts one horizontal ray per image
column from the vehicle's position; the shield senses the nearest surface point of every
cylinder within range. Positions are in the world frame (ENU, z up) [m], yaw is about +z
[rad], and every function is pure.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from ..contracts.packets import InterfaceSpec

__all__ = ["depth_columns", "render_views", "surface_points"]

F64 = npt.NDArray[np.float64]
F32 = npt.NDArray[np.float32]


def depth_columns(
    position_m: npt.NDArray[Any],
    yaw_rad: float,
    obstacles_xy: F64,
    *,
    radius_m: float,
    fov_rad: float,
    depth_range_m: float,
    width: int,
) -> F64:
    """Range along each column's horizontal ray to the first cylinder, capped at the depth
    range; shape ``(width,)`` [m]. Column 0 looks to the left edge of the field of view."""
    azimuth = yaw_rad + np.linspace(fov_rad / 2, -fov_rad / 2, width)
    directions = np.column_stack([np.cos(azimuth), np.sin(azimuth)])
    depth = np.full(width, depth_range_m, dtype=np.float64)
    if obstacles_xy.shape[0]:
        to_center = obstacles_xy - np.asarray(position_m, dtype=np.float64)[None, :2]
        along = directions @ to_center.T
        perp_sq = np.sum(to_center**2, axis=1)[None, :] - along**2
        radius_sq = radius_m**2
        hit = (along > 0.0) & (perp_sq <= radius_sq)
        reach = np.where(hit, along - np.sqrt(np.maximum(radius_sq - perp_sq, 0.0)), np.inf)
        depth = np.minimum(depth, np.clip(reach.min(axis=1), 0.0, None))
    return depth


def render_views(spec: InterfaceSpec, depth_normalised: F64) -> F32:
    """RGB-D views ``(B_v, C, H, W)`` in ``[0, 1]`` from per-column depth in units of the
    depth range: channel 0 is nearness, 1 a vertical gradient scaled by depth, 2 constant
    grey, 3 depth."""
    channels, height, _ = spec.obs_shape
    rows = np.linspace(0.0, 1.0, height)[:, None]
    frame = np.empty((channels, height, depth_normalised.shape[0]), dtype=np.float32)
    frame[0] = 1.0 - depth_normalised[None, :]
    if channels > 1:
        frame[1] = rows * depth_normalised[None, :]
    if channels > 2:
        frame[2] = 0.5
    if channels > 3:
        frame[3] = depth_normalised[None, :]
    views: F32 = np.repeat(frame[None], spec.n_views, axis=0)
    return views


def surface_points(
    position_m: npt.NDArray[Any], obstacles_xy: F64, *, radius_m: float, depth_range_m: float
) -> F64:
    """Nearest surface point of every cylinder within the depth range, at the vehicle's
    height; shape ``(N, 3)`` [m]."""
    position = np.asarray(position_m, dtype=np.float64)
    offsets = position[None, :2] - obstacles_xy
    distance = np.linalg.norm(offsets, axis=1)
    near = distance - radius_m <= depth_range_m
    unit = offsets[near] / np.maximum(distance[near], 1e-9)[:, None]
    surface = obstacles_xy[near] + radius_m * unit
    points: F64 = np.column_stack([surface, np.full(surface.shape[0], position[2])])
    return points
