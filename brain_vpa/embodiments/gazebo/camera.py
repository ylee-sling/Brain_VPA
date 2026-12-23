# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Gazebo's RGB-D frames in the stack (renderer 3, Milestone 14, phase B).

**Views.** A frame becomes the encoder's ``(B_v, 4, H, W)`` float32 views in ``[0, 1]`` with the
channels of renderer 2: R, G, B, and the range along each pixel's ray in units of the depth
range, 1 at and beyond it. Gazebo's depth image holds *planar* depth (along the optical axis,
measured 2026-12-22: a wall 4 m ahead reads 4 m in every column), so the range is the depth
times the length of the pixel's ray, ``sqrt(1 + x^2 + y^2)`` with ``x, y`` the pixel centre on
the image plane at unit depth. Returns beyond the far plane are ``+inf`` (range 1); closer than
the near plane ``-inf`` (range 0).

**Points** (D3, in shadow). :func:`depth_points` unprojects a depth image through the pinhole
model into world points, from the camera's pose at the frame's capture time; the camera is
body-fixed at ``base_link`` and looks along the body's x axis (FLU: image right is ``-y``,
image down is ``-z``). :func:`remove_ground` drops returns of the ground, and
:class:`VoxelMemory` keeps what was seen in voxels with a time to live, bounded in size, which is
what a depth shield would read.

:func:`synthetic_depth` ray-casts the planar depth of vertical cylinders and a ground plane for
a pinhole camera: the tests' ground truth, and a fake camera without Gazebo.

Everything is NumPy, a pure function of its arguments except :class:`VoxelMemory`'s state; no
call waits.
"""

from __future__ import annotations

import bisect
import functools
import itertools
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = [
    "BASE_LINK_Z_M",
    "GROUND_Z_M",
    "X500_REACH_M",
    "CameraFrame",
    "PinholeCamera",
    "SimClockTrack",
    "VoxelMemory",
    "depth_points",
    "frame_views",
    "horizontal_clearance",
    "nearest_columns",
    "quaternion_matrix",
    "remove_ground",
    "stack_to_truth",
    "synthetic_depth",
    "truth_in_stack",
]

F32 = npt.NDArray[np.float32]
F64 = npt.NDArray[np.float64]
U8 = npt.NDArray[np.uint8]

#: Height of the ground in the stack's frame [m] for the x500: PX4's local altitude is 0 at
#: ``base_link`` on the ground at boot, and ``base_link`` rests 0.23 m above the ground
#: (Gazebo's true pose against PX4's estimate before take-off, 2026-12-22).
GROUND_Z_M = -0.23
#: ``base_link`` above the x500 model's origin, along the body's z axis [m] (PX4's ``x500_base``).
BASE_LINK_Z_M = 0.24
#: How far the x500 reaches horizontally from ``base_link`` [m]: a rotor's centre (0.246 m) plus
#: half a propeller (0.140 m), rounded up. Gazebo's cylinders stop the vehicle physically, so its
#: true pose closer than this to a cylinder's surface is a contact (Milestone 14, phase C).
X500_REACH_M = 0.39


class SimClockTrack:
    """Gazebo's simulation time on the stack's clock, near a given simulation time (one writer).

    The bridge forwards each of Gazebo's clock messages with its arrival time; a pair
    ``(sim_us, local_us)`` says that the simulation reached ``sim_us`` at the latest at
    ``local_us``. A delayed message lies above the others, so the moment the simulation was at a
    time ``s`` is read from the *lower envelope* of the pairs within ``window_us`` of ``s``
    (their lower convex hull, evaluated at ``s``), a local version of the minimum-delay line of
    :class:`~brain_vpa.embodiments.px4.clock.ClockMap`. It is local because the real-time factor
    of a simulation that renders cameras changes with its load, which one line over seconds
    cannot follow.

    Args:
        window_us: simulation time on each side of ``s`` whose pairs are used [us].
        capacity: pairs kept at least (4 096 are 16 s of Gazebo's 250 Hz clock).
    """

    def __init__(self, *, window_us: int = 100_000, capacity: int = 4096) -> None:
        if window_us <= 0 or capacity < 2:
            raise ValueError("window_us must be positive and capacity at least 2")
        self._window = int(window_us)
        self._capacity = int(capacity)
        self._sim: list[int] = []
        self._local: list[int] = []
        self._latest: tuple[int, int] | None = None
        self.restarts = 0
        self.out_of_order = 0

    def __len__(self) -> int:
        return len(self._sim)

    def add(self, sim_us: int, local_us: int) -> None:
        """One clock message: its simulation time and its arrival on the stack's clock [us]."""
        sims = self._sim
        if sims and sim_us <= sims[-1]:
            if sim_us < sims[-1] - 1_000_000:  # Gazebo restarted
                self.restarts += 1
                sims.clear()
                self._local.clear()
            else:
                self.out_of_order += 1
                return
        sims.append(int(sim_us))
        self._local.append(int(local_us))
        self._latest = (int(sim_us), int(local_us))
        if len(sims) > 2 * self._capacity:
            del sims[: self._capacity]
            del self._local[: self._capacity]

    def latest(self) -> tuple[int, int] | None:
        """The newest pair ``(simulation time, arrival on the stack's clock)`` [us]; any thread
        may read it (one reference)."""
        return self._latest

    def to_local_us(self, sim_us: int) -> int | None:
        """When the simulation was at ``sim_us``, on the stack's clock; ``None`` outside the
        pairs held."""
        sims, local = self._sim, self._local
        if not sims or sim_us < sims[0] or sim_us > sims[-1]:
            return None
        i = bisect.bisect_left(sims, sim_us)
        if sims[i] == sim_us and len(sims) == 1:
            return local[i]
        # The window, and always the pairs on each side of sim_us.
        lo = min(bisect.bisect_left(sims, sim_us - self._window), max(i - 1, 0))
        hi = max(bisect.bisect_right(sims, sim_us + self._window), i + 1)
        hull: list[tuple[int, int]] = []
        for p in zip(sims[lo:hi], local[lo:hi], strict=True):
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
        for (x1, y1), (x2, y2) in itertools.pairwise(hull):
            if x1 <= sim_us <= x2:
                return y1 + round((sim_us - x1) * (y2 - y1) / (x2 - x1))
        return hull[0][1]

    def rate(self, span_us: int = 1_000_000) -> float | None:
        """Simulation time per stack time over the last ``span_us`` of simulation time (the
        real-time factor), from the end points of that stretch."""
        sims, local = self._sim, self._local
        if len(sims) < 2:
            return None
        k = bisect.bisect_left(sims, sims[-1] - span_us)
        if local[-1] <= local[k] or sims[-1] <= sims[k]:
            return None
        return (sims[-1] - sims[k]) / (local[-1] - local[k])


@dataclass(frozen=True, slots=True, eq=False)
class CameraFrame:
    """One Gazebo RGB-D frame in the stack (what the receiver publishes).

    Attributes:
        t_cap_us: capture time on the stack's clock [us]: Gazebo's simulation time of the frame,
            mapped through the simulation clock.
        sim_us: Gazebo's simulation time of the frame [us].
        seq: the bridge's frame count.
        views: ``(B_v, 4, H, W)`` float32 in ``[0, 1]`` (:func:`frame_views`).
        depth_m: ``(H, W)`` float32 planar depth [m], as Gazebo reports it.
    """

    t_cap_us: int
    sim_us: int
    seq: int
    views: F32
    depth_m: F32


@dataclass(frozen=True, slots=True)
class PinholeCamera:
    """A pinhole camera with square pixels and the principal point at the image centre.

    Attributes:
        width, height: image size [px].
        hfov_rad: horizontal field of view [rad].
        near_m: near plane [m].
        depth_range_m: the range that maps to 1 in the views, and the farthest return [m].
    """

    width: int
    height: int
    hfov_rad: float
    near_m: float
    depth_range_m: float

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0 or not 0.0 < self.hfov_rad < math.pi:
            raise ValueError("need a positive image size and 0 < hfov_rad < pi")
        if not 0.0 < self.near_m < self.depth_range_m:
            raise ValueError("need 0 < near_m < depth_range_m")

    @property
    def focal_px(self) -> float:
        return (self.width / 2.0) / math.tan(self.hfov_rad / 2.0)

    def image_plane(self) -> tuple[F64, F64]:
        """Pixel centres on the image plane at unit depth: ``x`` to the right ``(W,)`` and
        ``y`` down ``(H,)``."""
        f = self.focal_px
        x = (np.arange(self.width, dtype=np.float64) + 0.5 - self.width / 2.0) / f
        y = (np.arange(self.height, dtype=np.float64) + 0.5 - self.height / 2.0) / f
        return x, y

    def ray_length(self) -> F32:
        """``(H, W)`` length of each pixel's ray at unit planar depth (range over depth)."""
        return _ray_length(self.width, self.height, self.hfov_rad)


@functools.lru_cache(maxsize=8)
def _ray_length(width: int, height: int, hfov_rad: float) -> F32:
    x, y = PinholeCamera(width, height, hfov_rad, 0.1, 1.0).image_plane()
    out = np.sqrt(1.0 + x[None, :] ** 2 + y[:, None] ** 2).astype(np.float32)
    out.setflags(write=False)
    return out


def frame_views(
    camera: PinholeCamera, rgb: npt.NDArray[np.uint8], depth_m: npt.NDArray[Any], n_views: int = 1
) -> F32:
    """Views ``(n_views, 4, H, W)`` float32 in ``[0, 1]`` from an 8-bit ``(H, W, 3)`` colour
    image and an ``(H, W)`` planar depth image [m] (module docstring)."""
    h, w = camera.height, camera.width
    colour = np.asarray(rgb, dtype=np.uint8).reshape(h, w, 3)
    depth = np.asarray(depth_m, dtype=np.float32).reshape(h, w)
    views = np.empty((n_views, 4, h, w), dtype=np.float32)
    np.multiply(np.moveaxis(colour, 2, 0), np.float32(1.0 / 255.0), out=views[0, :3])
    with np.errstate(invalid="ignore", over="ignore"):
        scaled = depth * (camera.ray_length() * np.float32(1.0 / camera.depth_range_m))
    scaled = np.where(np.isnan(scaled), np.float32(1.0), scaled)
    np.clip(scaled, 0.0, 1.0, out=views[0, 3])
    if n_views > 1:
        views[1:] = views[0]
    return views


def quaternion_matrix(quaternion: npt.ArrayLike) -> F64:
    """Rotation matrix of a unit quaternion ``(w, x, y, z)`` (normalised first)."""
    w, x, y, z = (float(v) for v in np.asarray(quaternion, dtype=np.float64).reshape(4))
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        raise ValueError("a zero quaternion has no rotation")
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def truth_in_stack(position: npt.ArrayLike, orientation: npt.ArrayLike) -> tuple[F64, float]:
    """Gazebo's true pose of the x500 model (world frame, ENU) as the stack sees the vehicle:
    ``base_link``'s position in the stack's frame (PX4's local frame: the origin at ``base_link``
    resting on the ground at the world's origin, so a height of ``-GROUND_Z_M`` above the
    ground) [m], and the heading [rad]."""
    rotation = quaternion_matrix(orientation)
    base = np.asarray(position, dtype=np.float64).reshape(3) + rotation[:, 2] * BASE_LINK_Z_M
    base[2] += GROUND_Z_M
    return base, math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))


def stack_to_truth(position_m: npt.ArrayLike, orientation: npt.ArrayLike) -> F64:
    """The inverse of :func:`truth_in_stack`'s position: the model origin in the world frame of a
    vehicle whose ``base_link`` is at ``position_m`` in the stack's frame, with attitude
    ``orientation`` ``(w, x, y, z)`` (FLU in ENU)."""
    rotation = quaternion_matrix(orientation)
    base = np.asarray(position_m, dtype=np.float64).reshape(3).copy()
    base[2] -= GROUND_Z_M
    out: F64 = base - rotation[:, 2] * BASE_LINK_Z_M
    return out


def depth_points(
    camera: PinholeCamera,
    depth_m: npt.NDArray[Any],
    position_m: npt.ArrayLike,
    rotation: npt.ArrayLike,
    *,
    stride: int = 1,
) -> F64:
    """World points ``(N, 3)`` [m] of the returns of a planar depth image, for a camera at
    ``position_m`` whose FLU axes are the columns of ``rotation`` (body to world). Returns at
    or beyond the depth range, nearer than the near plane, or not finite are dropped; ``stride``
    keeps every ``stride``-th row and column."""
    depth = np.asarray(depth_m, dtype=np.float64).reshape(camera.height, camera.width)
    x, y = camera.image_plane()
    depth, x, y = depth[::stride, ::stride], x[::stride], y[::stride]
    ray = camera.ray_length()[::stride, ::stride]
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(depth) & (depth >= camera.near_m) & (depth * ray < camera.depth_range_m)
    rows, cols = np.nonzero(valid)
    d = depth[rows, cols]
    body = np.column_stack([d, -x[cols] * d, -y[rows] * d])  # FLU: forward, left, up
    points: F64 = (
        np.asarray(position_m, dtype=np.float64).reshape(1, 3)
        + body @ np.asarray(rotation, dtype=np.float64).reshape(3, 3).T
    )
    return points


def remove_ground(points: F64, *, ground_z_m: float = GROUND_Z_M, margin_m: float = 0.15) -> F64:
    """The points more than ``margin_m`` above the ground plane ``z = ground_z_m``."""
    kept: F64 = points[points[:, 2] > ground_z_m + margin_m]
    return kept


def horizontal_clearance(points: F64, position_m: npt.ArrayLike) -> float:
    """Horizontal distance from ``position_m`` to the nearest point [m]; ``inf`` without any."""
    if points.shape[0] == 0:
        return float("inf")
    offsets = points[:, :2] - np.asarray(position_m, dtype=np.float64).reshape(-1)[None, :2]
    return float(np.sqrt(np.min(np.einsum("ij,ij->i", offsets, offsets))))


#: Voxel indices are packed into one int64 key, 21 bits per axis (indices in [-2**20, 2**20):
#: about +-105 km at 0.1 m voxels). The packed keys sort as the index triples do.
_PACK_BITS = 21
_PACK_OFFSET = 1 << (_PACK_BITS - 1)
_PACK_MASK = (1 << _PACK_BITS) - 1


def _pack(keys: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    shifted = keys + _PACK_OFFSET
    packed: npt.NDArray[np.int64] = (
        (shifted[:, 0] << (2 * _PACK_BITS)) | (shifted[:, 1] << _PACK_BITS) | shifted[:, 2]
    )
    return packed


def _unpack(packed: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    keys: npt.NDArray[np.int64] = np.stack(
        [packed >> (2 * _PACK_BITS), (packed >> _PACK_BITS) & _PACK_MASK, packed & _PACK_MASK],
        axis=1,
    )
    return keys - _PACK_OFFSET


class VoxelMemory:
    """Points seen recently, one per voxel (one writer).

    A voxel keeps the time it was last seen; it is forgotten ``ttl_us`` later, and the oldest
    voxels go first when more than ``capacity`` are held. "Oldest" is the order in which voxels
    were (re)inserted: the voxels of one update go in after every older one, in the order of
    their indices (Milestone 14, phase B's dictionary kept the same order).

    The memory lives in arrays (Milestone 14, phase D): packed voxel keys and their times, in
    insertion order, updated with a few vectorised steps per frame instead of a dictionary
    entry per voxel. Points whose voxel index falls outside the packed range, or that are not
    finite, are dropped and counted in ``out_of_range``.

    Args:
        voxel_m: voxel edge [m].
        ttl_us: how long a voxel is kept after it was last seen [us].
        capacity: voxels kept at most.
    """

    def __init__(
        self, *, voxel_m: float = 0.1, ttl_us: int = 2_000_000, capacity: int = 4096
    ) -> None:
        if voxel_m <= 0.0 or ttl_us <= 0 or capacity <= 0:
            raise ValueError("voxel_m, ttl_us and capacity must be positive")
        self.voxel_m = float(voxel_m)
        self.ttl_us = int(ttl_us)
        self.capacity = int(capacity)
        self._keys: npt.NDArray[np.int64] = np.zeros(0, dtype=np.int64)
        self._seen: npt.NDArray[np.int64] = np.zeros(0, dtype=np.int64)
        self._points: F64 = np.zeros((0, 3))
        self.evicted = 0
        self.out_of_range = 0

    def __len__(self) -> int:
        return int(self._keys.shape[0])

    def update(self, points: F64, t_us: int) -> None:
        """Add the voxels of ``points`` seen at ``t_us``, forget expired and excess ones."""
        if points.shape[0]:
            with np.errstate(invalid="ignore"):
                scaled = np.floor(np.asarray(points, dtype=np.float64) / self.voxel_m)
            inside = np.all(
                np.isfinite(scaled) & (scaled >= -_PACK_OFFSET) & (scaled < _PACK_OFFSET), axis=1
            )
            if not inside.all():
                self.out_of_range += int(np.count_nonzero(~inside))
                scaled = scaled[inside]
            if scaled.shape[0]:
                new = np.unique(_pack(scaled.astype(np.int64)))  # sorted: index order
                kept = ~np.isin(self._keys, new, assume_unique=True)
                self._keys = np.concatenate([self._keys[kept], new])
                self._seen = np.concatenate(
                    [self._seen[kept], np.full(new.shape[0], int(t_us), dtype=np.int64)]
                )
        fresh = self._seen >= int(t_us) - self.ttl_us
        if not fresh.all():
            self._keys, self._seen = self._keys[fresh], self._seen[fresh]
        excess = int(self._keys.shape[0]) - self.capacity
        if excess > 0:
            self._keys, self._seen = self._keys[excess:], self._seen[excess:]
            self.evicted += excess
        self._points = (_unpack(self._keys).astype(np.float64) + 0.5) * self.voxel_m

    def points(self) -> F64:
        """Voxel centres held ``(M, 3)`` [m], oldest first (a copy)."""
        return self._points.copy()


def nearest_columns(
    points: npt.ArrayLike, position_m: npt.ArrayLike, *, column_m: float, limit: int
) -> F64:
    """The shield's obstacle points from a depth memory (Milestone 14, D3): of each vertical
    column of ``column_m`` by ``column_m`` the point nearest ``position_m`` (in 3-D), then the
    ``limit`` nearest of those, nearest first, shape ``(min(columns, limit), 3)`` [m].

    A column gives one point however tall what it holds is, so an obstacle near the vehicle,
    seen over many rows, cannot crowd a farther one out of the ``limit`` points. Points that are
    not finite, or whose column falls outside the packed range, are dropped. Ties keep the
    points' order."""
    if limit < 1 or not column_m > 0.0:
        raise ValueError("limit must be positive and column_m positive")
    held = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if held.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)
    origin = np.asarray(position_m, dtype=np.float64).reshape(3)
    distance = np.linalg.norm(held - origin[None, :], axis=1)
    with np.errstate(invalid="ignore"):
        cells = np.floor(held[:, :2] / float(column_m))
    usable = (
        np.isfinite(distance)
        & np.all(np.isfinite(cells), axis=1)
        & np.all((cells >= -_PACK_OFFSET) & (cells < _PACK_OFFSET), axis=1)
    )
    if not usable.all():
        held, distance, cells = held[usable], distance[usable], cells[usable]
        if held.shape[0] == 0:
            return np.zeros((0, 3), dtype=np.float64)
    shifted = cells.astype(np.int64) + _PACK_OFFSET
    column = (shifted[:, 0] << _PACK_BITS) | shifted[:, 1]
    order = np.lexsort((distance, column))  # by column, nearest first within it (stable)
    by_column = column[order]
    first = np.ones(order.shape[0], dtype=np.bool_)
    first[1:] = by_column[1:] != by_column[:-1]
    chosen = order[first]
    if chosen.shape[0] > limit:
        chosen = chosen[np.argpartition(distance[chosen], limit - 1)[:limit]]
    chosen = chosen[np.argsort(distance[chosen], kind="stable")]
    selected: F64 = held[chosen].copy()
    return selected


def synthetic_depth(
    camera: PinholeCamera,
    position_m: npt.ArrayLike,
    rotation: npt.ArrayLike,
    obstacles_xy: npt.ArrayLike,
    *,
    radius_m: float,
    ground_z_m: float = GROUND_Z_M,
) -> F32:
    """Planar depth ``(H, W)`` float32 [m] of vertical cylinders (infinitely tall, standing on
    the ground) and the ground plane, as Gazebo's depth camera reports it: ``+inf`` where no
    surface lies within the depth range, ``-inf`` nearer than the near plane."""
    x, y = camera.image_plane()
    rot = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    origin = np.asarray(position_m, dtype=np.float64).reshape(3)
    # Ray directions at unit planar depth, in the world frame: (H, W, 3).
    body = np.stack(
        np.broadcast_arrays(np.ones((camera.height, camera.width)), -x[None, :], -y[:, None]), -1
    )
    rays = body @ rot.T
    t = np.full((camera.height, camera.width), np.inf)  # planar depth of the nearest hit
    with np.errstate(divide="ignore", invalid="ignore"):
        ground = (ground_z_m - origin[2]) / rays[..., 2]
    t = np.where((ground > 0.0) & np.isfinite(ground), np.minimum(t, ground), t)
    centres = np.asarray(obstacles_xy, dtype=np.float64).reshape(-1, 2)
    dx, dy = rays[..., 0], rays[..., 1]
    a = dx * dx + dy * dy
    for cx, cy in centres:
        ox, oy = origin[0] - cx, origin[1] - cy
        b = 2.0 * (dx * ox + dy * oy)
        c = ox * ox + oy * oy - radius_m * radius_m
        disc = b * b - 4.0 * a * c
        with np.errstate(divide="ignore", invalid="ignore"):
            hit = (-b - np.sqrt(np.maximum(disc, 0.0))) / (2.0 * a)
            above = origin[2] + hit * rays[..., 2] >= ground_z_m
        ok = (disc >= 0.0) & (a > 0.0) & (hit > 0.0) & above
        t = np.where(ok, np.minimum(t, hit), t)
    # Gazebo clips at planes: farther than the far plane (the depth range) is +inf.
    out = np.where(t > camera.depth_range_m, np.inf, t)
    out = np.where(out < camera.near_m, -np.inf, out)
    depth: F32 = out.astype(np.float32)
    return depth
