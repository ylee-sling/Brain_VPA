# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Procedural perception shared by the mock plant and the PX4 known-map perception.

The world is a set of vertical cylinders standing on a ground plane. Two renderers draw it,
and :class:`SceneRenderer` selects one by version:

* **Version 2** (default since Milestone 13). A level camera with equal angles per pixel in
  azimuth and elevation (horizontal field of view ``fov``, vertical ``fov * H / W``) sees:

  - a ground plane with a texture anchored in the world (periodic value noise, 32 m period),
    prefiltered by a mip level chosen per image row and faded into haze with distance;
  - cylinders, infinitely tall, textured by the angle around their axis and by height, and
    shaded by a fixed sun;
  - a sky with a sun glow and a skyline at infinity, both functions of the world azimuth.

  Colours and textures come from ``texture_seed`` (one seed per world). Each output pixel
  averages 2 x 2 sub-pixels, and cylinder silhouettes, cylinder bases and the skyline carry
  their exact fractional coverage of a sub-pixel, so the frame is a continuous function of
  the pose: a millimetre or a twentieth of a degree moves every pixel by a bounded amount
  and flips no column. Channels are R, G, B and the range along the ray in units of the
  depth range (1 beyond it).
* **Version 1** (Milestones 1-12): one horizontal ray per image column. Channel 0 is
  nearness, 1 a vertical gradient scaled by depth, 2 constant grey, 3 depth. It draws one
  identical frame wherever no cylinder is in view, and the altitude is invisible. It is kept
  so that checkpoints trained on its frames can still be evaluated.

The shield senses the nearest surface point of every cylinder within range, with either
renderer. Positions are in the world frame (ENU, z up) [m], yaw is about +z [rad], and every
function is a pure function of the pose, the world and the texture seed: the same inputs
give bitwise the same frame in any process.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from ..contracts.packets import InterfaceSpec

__all__ = [
    "GAZEBO_RENDERER",
    "LEGACY_RENDERER",
    "RECORDED_RENDERERS",
    "RENDERERS",
    "RENDERER_VERSION",
    "SceneRenderer",
    "WorldLook",
    "cylinder_looks",
    "depth_columns",
    "render_views",
    "require_renderer",
    "surface_points",
    "world_look",
]

F64 = npt.NDArray[np.float64]
F32 = npt.NDArray[np.float32]
I64 = npt.NDArray[np.int64]

#: The renderer of new worlds, data and checkpoints.
RENDERER_VERSION = 2
#: The column renderer of Milestones 1-12; checkpoints and calibrations without a record used it.
LEGACY_RENDERER = 1
#: The renderers this module draws (the mock plant and the PX4 known-map perception).
RENDERERS: tuple[int, ...] = (LEGACY_RENDERER, RENDERER_VERSION)
#: Gazebo's camera in a generated world (Milestone 14, :mod:`brain_vpa.embodiments.gazebo`):
#: a body-fixed pinhole RGB-D sensor. This module does not draw it; frames, checkpoints,
#: calibrations and training data record it like the others.
GAZEBO_RENDERER = 3
#: Every renderer a checkpoint, a calibration or a shard may record.
RECORDED_RENDERERS: tuple[int, ...] = (*RENDERERS, GAZEBO_RENDERER)

#: Sub-pixels per pixel along each image axis.
SUPERSAMPLE = 2
#: Ground texture: texel size [m] and tile size [texels] (period 32 m).
GROUND_TEXEL_M = 1.0 / 16.0
GROUND_TILE = 512
#: Cylinder texture: texels around the axis, texels along it, and their height [m] (8 m period).
CYLINDER_TILE = (64, 128)
CYLINDER_TEXEL_M = 1.0 / 16.0
#: Altitude [m] at which the ground's mip level per row is chosen. A constant, so that a frame
#: depends on the pose and the world only (the mock plant and the PX4 perception agree).
MIP_REFERENCE_ALTITUDE_M = 1.5
#: Lowest camera height [m] the ground geometry uses.
MIN_CAMERA_HEIGHT_M = 0.05
#: Distance scale of the haze [m]: a surface ``r`` away keeps ``exp(-r / HAZE_M)`` of its colour.
HAZE_M = 15.0


def require_renderer(
    recorded: int | None, used: int, *, source: str, remedy: str | None = None
) -> None:
    """Refuse to combine ``source`` (a checkpoint, a calibration, training data), made from
    frames of renderer ``recorded``, with frames of renderer ``used``. The two renderers give
    the same tensor shapes, so a mismatch would run without error on images the models never
    saw. ``None`` (no recorded renderer: synthetic data, untrained weights) passes.

    The default ``remedy`` is for flying worlds: select the recorded renderer, or retrain.
    """
    if recorded is None or int(recorded) == int(used):
        return
    if remedy is None:
        remedy = (
            f"fly the worlds with renderer {recorded} (--renderer {recorded}, or "
            f"scenario.renderer: {recorded} in the configuration), or collect, train and "
            f"calibrate on frames of renderer {used}"
        )
    raise ValueError(
        f"{source} comes from frames of renderer {recorded}, but the frames here come from "
        f"renderer {used}: {remedy}"
    )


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
    """Renderer 1: range along each column's horizontal ray to the first cylinder, capped at
    the depth range; shape ``(width,)`` [m]. Column 0 looks to the left edge of the field of
    view."""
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
    """Renderer 1: RGB-D views ``(B_v, C, H, W)`` in ``[0, 1]`` from per-column depth in units
    of the depth range: channel 0 is nearness, 1 a vertical gradient scaled by depth, 2
    constant grey, 3 depth."""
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


# -- renderer 2: world appearance ----------------------------------------------------------


def _value_noise(rng: np.random.Generator, shape: tuple[int, int], cells: tuple[int, int]) -> F64:
    """Periodic value noise on a ``shape`` grid over a ``cells`` lattice of uniform values,
    interpolated with a smoothstep (continuous gradient); values in ``[0, 1]``."""
    lattice = rng.random(cells)

    def axis(n: int, c: int) -> tuple[I64, I64, F64]:
        coords = (np.arange(n, dtype=np.float64) + 0.5) * c / n
        i0 = np.floor(coords).astype(np.int64)
        f = coords - i0
        return i0 % c, (i0 + 1) % c, f * f * (3.0 - 2.0 * f)

    r0, r1, fr = axis(shape[0], cells[0])
    c0, c1, fc = axis(shape[1], cells[1])
    rows = lattice[r0] * (1.0 - fr)[:, None] + lattice[r1] * fr[:, None]
    noise: F64 = rows[:, c0] * (1.0 - fc)[None, :] + rows[:, c1] * fc[None, :]
    return noise


def _octaves(
    rng: np.random.Generator, shape: tuple[int, int], cells: tuple[tuple[int, int], ...]
) -> F64:
    """Sum of value-noise octaves with amplitudes falling by ``1/sqrt(2)``, zero mean, unit
    standard deviation."""
    total = np.zeros(shape, dtype=np.float64)
    for octave, c in enumerate(cells):
        total += _value_noise(rng, shape, c) * 0.5**octave * math.sqrt(2.0) ** octave
    total -= total.mean()
    out: F64 = total / max(float(total.std()), 1e-12)
    return out


def _mip_pyramid(tile: F64) -> tuple[F32, ...]:
    """Box-filtered levels of a periodic ``(N, N, 3)`` texture down to ``(1, 1, 3)``, each
    stored planar and flat, ``(3, n * n)`` with texel ``(i, j)`` at ``i * n + j``."""
    levels = [tile]
    while levels[-1].shape[0] > 1:
        t = levels[-1]
        n = t.shape[0] // 2
        levels.append(t.reshape(n, 2, n, 2, 3).mean(axis=(1, 3)))
    flat = []
    for level in levels:
        planar = np.ascontiguousarray(np.moveaxis(level, 2, 0).reshape(3, -1), dtype=np.float32)
        planar.setflags(write=False)
        flat.append(planar)
    return tuple(flat)


@dataclass(frozen=True, slots=True, eq=False)
class WorldLook:
    """Textures and colours of one texture seed (read-only, shared between renderers, and
    the source of the Gazebo world's textures, :mod:`brain_vpa.embodiments.gazebo.textures`)."""

    ground: tuple[F32, ...]  # mip levels, planar and flat (3, n * n), n = GROUND_TILE >> level
    cylinder: F32  # flat (CYLINDER_TILE[0] * CYLINDER_TILE[1],) luminance pattern in [0, 1]
    horizon: F64  # (3,) haze and horizon colour
    zenith: F64  # (3,) sky colour overhead
    glow: F64  # (3,) colour added toward the sun
    sun_azimuth: float  # [rad]
    sun: F64  # (2,) unit vector toward the sun in the ground plane
    skyline: F64  # (n,) skyline elevation over one turn of azimuth [rad]
    mountain: F64  # (n, 3) skyline colour over one turn of azimuth
    hue_seed: int


_SKYLINE_SAMPLES = 2048
_GROUND_BASES = np.array(
    [
        [0.30, 0.42, 0.20],  # grass
        [0.42, 0.36, 0.24],  # dry soil
        [0.55, 0.50, 0.38],  # sand
        [0.40, 0.40, 0.38],  # gravel
        [0.26, 0.34, 0.22],  # moss
    ]
)
_CYLINDER_BASES = np.array(
    [
        [0.40, 0.28, 0.18],  # bark
        [0.55, 0.55, 0.52],  # concrete
        [0.62, 0.24, 0.18],  # painted red
        [0.20, 0.32, 0.55],  # painted blue
        [0.70, 0.60, 0.25],  # painted yellow
        [0.28, 0.45, 0.30],  # painted green
    ]
)


@functools.lru_cache(maxsize=16)
def world_look(texture_seed: int) -> WorldLook:
    """The look of a world: a pure function of its texture seed (cached)."""
    rng = np.random.default_rng([int(texture_seed), 20261219])
    n = GROUND_TILE
    lum = _octaves(rng, (n, n), tuple((c, c) for c in (4, 8, 16, 32, 64, 128, 256)))
    warm = _octaves(rng, (n, n), tuple((c, c) for c in (2, 4, 8, 16)))
    cool = _octaves(rng, (n, n), tuple((c, c) for c in (4, 8, 16, 32)))
    base = _GROUND_BASES[rng.integers(len(_GROUND_BASES))] * rng.uniform(0.85, 1.15, size=3)
    ground = (
        base[None, None, :] * (1.0 + 0.28 * lum[:, :, None])
        + 0.05 * warm[:, :, None] * np.array([1.0, 0.6, -0.4])
        + 0.04 * cool[:, :, None] * np.array([-0.3, 0.4, 0.5])
    )
    tile = np.clip(ground, 0.02, 0.98)
    nu, nz = CYLINDER_TILE
    streaks = _octaves(rng, (nu, nz), ((16, 2), (32, 4), (64, 8)))
    blotches = _octaves(rng, (nu, nz), ((4, 4), (8, 8), (16, 16)))
    pattern = np.clip(0.5 + 0.17 * streaks + 0.13 * blotches, 0.0, 1.0)
    cylinder = np.ascontiguousarray(pattern.ravel(), dtype=np.float32)
    cylinder.setflags(write=False)
    horizon = np.clip(np.array([0.78, 0.82, 0.86]) * rng.uniform(0.9, 1.1, size=3), 0.0, 1.0)
    zenith = np.clip(np.array([0.30, 0.48, 0.78]) * rng.uniform(0.8, 1.2, size=3), 0.0, 1.0)
    glow = np.array([0.20, 0.16, 0.08]) * rng.uniform(0.6, 1.2)
    sun_azimuth = float(rng.uniform(-math.pi, math.pi))
    ridge = _octaves(rng, (1, _SKYLINE_SAMPLES), ((1, 6), (1, 12), (1, 24), (1, 48)))[0]
    skyline = 0.07 + 0.025 * ridge
    shade = _octaves(rng, (1, _SKYLINE_SAMPLES), ((1, 8), (1, 32)))[0]
    tone = np.array([0.42, 0.47, 0.55]) * rng.uniform(0.85, 1.15, size=3)
    mountain = np.clip(tone[None, :] * (1.0 + 0.12 * shade[:, None]), 0.0, 1.0)
    for array in (horizon, zenith, glow, skyline, mountain):
        array.setflags(write=False)
    sun = np.array([math.cos(sun_azimuth), math.sin(sun_azimuth)])
    sun.setflags(write=False)
    return WorldLook(
        ground=_mip_pyramid(tile),
        cylinder=cylinder,
        horizon=horizon,
        zenith=zenith,
        glow=glow,
        sun_azimuth=sun_azimuth,
        sun=sun,
        skyline=skyline,
        mountain=mountain,
        hue_seed=int(rng.integers(2**31)),
    )


def cylinder_looks(look: WorldLook, n: int) -> tuple[F64, F64]:
    """Base colour ``(n, 3)`` and texture offset ``(n, 2)`` [texels around the axis, along it]
    of the ``n`` cylinders of a world, in the order of its obstacle list."""
    hues = np.random.default_rng([look.hue_seed, n])
    pick = hues.integers(len(_CYLINDER_BASES), size=n)
    colour: F64 = np.clip(_CYLINDER_BASES[pick] * hues.uniform(0.85, 1.15, size=(n, 3)), 0.0, 1.0)
    offset: F64 = hues.uniform(0.0, 1.0, size=(n, 2)) * np.array(CYLINDER_TILE)
    return colour, offset


@dataclass(frozen=True, slots=True, eq=False)
class _Camera:
    """Per-camera tables of renderer 2 (sub-pixel grid; shared between renderers)."""

    width: int  # sub-columns
    height: int  # sub-rows
    d_azimuth: float  # sub-pixel width [rad]
    d_elevation: float  # sub-pixel height [rad]
    azimuth: F64  # (width,) relative azimuth of each sub-column, left to right [rad]
    elevation: F64  # (height,) elevation of each sub-row, top to bottom [rad]
    sky_rows: int  # sub-rows above the horizon (elevation > 0)
    ground_slope: F64  # (height - sky_rows,) tan(-elevation) of the ground sub-rows
    ground_secant: F64  # (height - sky_rows,) 1 / cos(elevation)
    ground_groups: tuple[tuple[int, int, int], ...]  # (first row, end row, mip level)
    sky_gradient: F32  # (sky_rows,) blend from horizon (0) to zenith (1)
    glow_rows: F32  # (sky_rows,) weight of the sun glow per sub-row
    secant: F64  # (height,) 1 / cos(elevation)
    tan_elevation: F64  # (height,)


@functools.lru_cache(maxsize=8)
def _camera(height_px: int, width_px: int, fov_rad: float) -> _Camera:
    width, height = width_px * SUPERSAMPLE, height_px * SUPERSAMPLE
    fov_v = fov_rad * height_px / width_px
    d_az, d_el = fov_rad / width, fov_v / height
    azimuth = fov_rad / 2 - (np.arange(width, dtype=np.float64) + 0.5) * d_az
    elevation = fov_v / 2 - (np.arange(height, dtype=np.float64) + 0.5) * d_el
    sky_rows = int(np.count_nonzero(elevation > 0.0))
    below = -elevation[sky_rows:]
    slope = np.tan(below)
    # Footprint of a ground sub-pixel at the reference altitude: radially h d/sin^2, across
    # h d/tan; the mip level is the geometric mean in texels, rounded (fixed per row).
    h = MIP_REFERENCE_ALTITUDE_M
    radial = h * d_el / np.sin(below) ** 2
    across = h * d_az / slope
    footprint = np.sqrt(radial * across) / GROUND_TEXEL_M
    top = GROUND_TILE.bit_length() - 1  # levels 0 .. log2(tile)
    level = np.clip(np.round(np.log2(np.maximum(footprint, 1e-12))), 0, top).astype(np.int64)
    groups: list[tuple[int, int, int]] = []
    start = 0
    for row in range(1, level.shape[0] + 1):
        if row == level.shape[0] or level[row] != level[start]:
            groups.append((start, row, int(level[start])))
            start = row
    sky_elev = elevation[:sky_rows]
    gradient = np.clip(sky_elev / max(fov_v / 2, 1e-9), 0.0, 1.0) ** 0.6
    glow_rows = np.exp(-sky_elev / 0.25)
    secant = 1.0 / np.cos(elevation)
    camera = _Camera(
        width=width,
        height=height,
        d_azimuth=d_az,
        d_elevation=d_el,
        azimuth=azimuth,
        elevation=elevation,
        sky_rows=sky_rows,
        ground_slope=slope,
        ground_secant=secant[sky_rows:],
        ground_groups=tuple(groups),
        sky_gradient=gradient.astype(np.float32),
        glow_rows=glow_rows.astype(np.float32),
        secant=secant,
        tan_elevation=np.tan(elevation),
    )
    for array in (
        camera.azimuth,
        camera.elevation,
        camera.ground_slope,
        camera.ground_secant,
        camera.sky_gradient,
        camera.glow_rows,
        camera.secant,
        camera.tan_elevation,
    ):
        array.setflags(write=False)
    return camera


def _wrap(angle: F64) -> F64:
    wrapped: F64 = (angle + math.pi) % (2.0 * math.pi) - math.pi
    return wrapped


def _periodic_lerp(table: npt.NDArray[Any], coord: F64) -> npt.NDArray[Any]:
    """Linear interpolation of a periodic table (first axis) at fractional ``coord``."""
    n = table.shape[0]
    i0 = np.floor(coord)
    f = coord - i0
    a = i0.astype(np.int64) % n
    b = (a + 1) % n
    shape = f.shape + (1,) * (table.ndim - 1)
    out: npt.NDArray[Any] = table[a] * (1.0 - f).reshape(shape) + table[b] * f.reshape(shape)
    return out


def _bilinear(planes: F32, shape: tuple[int, int], u: F32, v: F32) -> list[F32]:
    """Bilinear lookup in a periodic texture of ``shape = (Nu, Nv)`` texels (powers of two),
    stored planar and flat as ``(P, Nu * Nv)``, at texel coordinates ``u, v`` (texel centres
    at half-integers); one array of ``u``'s shape per plane."""
    nu, nv = shape
    u = u - np.float32(0.5)
    v = v - np.float32(0.5)
    u0 = np.floor(u)
    v0 = np.floor(v)
    fu = u - u0
    fv = v - v0
    # Wrap with a mask: exact modulo for powers of two, negative coordinates included.
    i0 = u0.astype(np.int32) & np.int32(nu - 1)
    j0 = v0.astype(np.int32) & np.int32(nv - 1)
    i1 = (i0 + np.int32(1)) & np.int32(nu - 1)
    j1 = (j0 + np.int32(1)) & np.int32(nv - 1)
    i0 *= np.int32(nv)
    i1 *= np.int32(nv)
    corners = (i0 + j0, i0 + j1, i1 + j0, i1 + j1)
    gu = np.float32(1.0) - fu
    gv = np.float32(1.0) - fv
    weights = (gu * gv, gu * fv, fu * gv, fu * fv)
    out = []
    for plane in planes:
        value = np.take(plane, corners[0]) * weights[0]
        for corner, weight in zip(corners[1:], weights[1:], strict=True):
            value += np.take(plane, corner) * weight
        out.append(value)
    return out


class SceneRenderer:
    """The views of one world (see the module docstring).

    Args:
        spec: interface specification (``obs_shape`` and ``n_views``; every view is the same
            camera).
        obstacles_xy: cylinder centres in the world frame, shape ``(N, 2)`` [m].
        radius_m: cylinder radius [m].
        fov_rad: horizontal field of view [rad].
        depth_range_m: depth range [m]; the depth channel is the range over it, capped at 1.
        renderer: :data:`RENDERER_VERSION` or :data:`LEGACY_RENDERER`.
        texture_seed: colours and textures of renderer 2 (one per world; renderer 1 has none).
    """

    def __init__(
        self,
        spec: InterfaceSpec,
        obstacles_xy: npt.NDArray[Any],
        *,
        radius_m: float,
        fov_rad: float,
        depth_range_m: float,
        renderer: int = RENDERER_VERSION,
        texture_seed: int = 0,
    ) -> None:
        if renderer == GAZEBO_RENDERER:
            raise ValueError(
                f"renderer {GAZEBO_RENDERER} is Gazebo's camera: its frames come from a Gazebo "
                f"world (perception source 'gazebo'); this renderer draws {RENDERERS}"
            )
        if renderer not in RENDERERS:
            raise ValueError(f"renderer must be one of {RENDERERS}, got {renderer}")
        if radius_m <= 0.0 or fov_rad <= 0.0 or fov_rad >= math.pi or depth_range_m <= 0.0:
            raise ValueError("need radius_m > 0, 0 < fov_rad < pi and depth_range_m > 0")
        self.spec = spec
        self.version = int(renderer)
        self.texture_seed = int(texture_seed)
        self._obstacles: F64 = np.asarray(obstacles_xy, dtype=np.float64).reshape(-1, 2)
        self._radius = float(radius_m)
        self._fov = float(fov_rad)
        self._range = float(depth_range_m)
        if self.version == LEGACY_RENDERER:
            return
        _, height_px, width_px = spec.obs_shape
        self._camera = _camera(height_px, width_px, self._fov)
        self._look = world_look(self.texture_seed)
        self._cyl_colour, self._cyl_offset = cylinder_looks(self._look, self._obstacles.shape[0])
        cam, look = self._camera, self._look
        g = cam.sky_gradient.astype(np.float64)
        self._sky_base: F32 = np.ascontiguousarray(
            (look.horizon[:, None] * (1.0 - g)[None, :] + look.zenith[:, None] * g[None, :]),
            dtype=np.float32,
        )
        # First sky sub-row the skyline can reach (its highest point plus one sub-row).
        reach_top = float(look.skyline.max()) + cam.d_elevation
        self._skyline_first = int(np.count_nonzero(cam.elevation[: cam.sky_rows] > reach_top))

    def render(self, position_m: npt.NDArray[Any], yaw_rad: float) -> F32:
        """Views ``(B_v, C, H, W)`` float32 in ``[0, 1]`` at ``position_m`` (world frame [m])
        and heading ``yaw_rad`` [rad]."""
        if self.version == LEGACY_RENDERER:
            columns = depth_columns(
                position_m,
                yaw_rad,
                self._obstacles,
                radius_m=self._radius,
                fov_rad=self._fov,
                depth_range_m=self._range,
                width=self.spec.obs_shape[2],
            )
            return render_views(self.spec, columns / self._range)
        rgb, depth = self._render_subpixels(np.asarray(position_m, dtype=np.float64), yaw_rad)
        return self._assemble(rgb, depth)

    # -- renderer 2 ---------------------------------------------------------------------

    def _render_subpixels(self, position: F64, yaw_rad: float) -> tuple[F32, F32]:
        """RGB ``(3, h, w)`` and range in depth-range units ``(h, w)`` of the sub-pixels."""
        cam = self._camera
        yaw = float(yaw_rad)
        world_az = yaw + cam.azimuth
        rgb = np.empty((3, cam.height, cam.width), dtype=np.float32)
        depth = np.ones((cam.height, cam.width), dtype=np.float32)
        height = max(float(position[2]), MIN_CAMERA_HEIGHT_M)
        self._sky(rgb, world_az)
        self._ground(rgb, depth, position, height, world_az)
        if self._obstacles.shape[0]:
            self._cylinders(rgb, depth, position, height, yaw)
        return rgb, depth

    def _sky(self, rgb: F32, world_az: F64) -> None:
        """Sky gradient, sun glow and the skyline at infinity (functions of azimuth only)."""
        cam, look = self._camera, self._look
        rows = cam.sky_rows
        if rows == 0:
            return
        toward_sun = np.exp(-(_wrap(world_az - look.sun_azimuth) ** 2) / (2.0 * 0.45**2))
        glow = cam.glow_rows[:, None] * toward_sun.astype(np.float32)[None, :]
        for c in range(3):
            rgb[c, :rows] = self._sky_base[c][:, None] + np.float32(look.glow[c]) * glow
        # The skyline covers only the sub-rows below its highest point: exact fractional cover.
        coord = (world_az % (2.0 * math.pi)) * (_SKYLINE_SAMPLES / (2.0 * math.pi))
        ridge = _periodic_lerp(look.skyline, coord)
        first = self._skyline_first
        elev = cam.elevation[first:rows]
        cover = np.clip(
            (ridge[None, :] - (elev[:, None] - cam.d_elevation / 2)) / cam.d_elevation, 0.0, 1.0
        ).astype(np.float32)
        tone = _periodic_lerp(look.mountain, coord)  # (w, 3)
        for c in range(3):
            mountain = (tone[:, c] * 0.65 + look.horizon[c] * 0.35).astype(np.float32)
            band = rgb[c, first:rows]
            band += cover * (mountain[None, :] - band)

    def _ground(self, rgb: F32, depth: F32, position: F64, height: float, world_az: F64) -> None:
        """World-anchored ground texture, one mip level per sub-row, faded into the haze."""
        cam, look = self._camera, self._look
        top = cam.sky_rows
        reach = height / cam.ground_slope  # (g,) horizontal distance per ground sub-row [m]
        fog = np.exp(-reach / HAZE_M).astype(np.float32)
        span = (reach * cam.ground_secant / self._range).astype(np.float32)
        depth[top:] = np.minimum(span, np.float32(1.0))[:, None]
        cx = np.cos(world_az).astype(np.float32)[None, :]
        cy = np.sin(world_az).astype(np.float32)[None, :]
        for first, end, level in cam.ground_groups:
            n = GROUND_TILE >> level
            scale = 1.0 / (GROUND_TEXEL_M * 2**level)
            r = (reach[first:end] * scale).astype(np.float32)[:, None]
            # Texel coordinates; the position is wrapped into one period first, in float64.
            u = np.float32((position[0] * scale) % n) + r * cx
            v = np.float32((position[1] * scale) % n) + r * cy
            colour = _bilinear(look.ground[level], (n, n), u, v)
            f = fog[first:end][:, None]
            for c in range(3):
                haze = np.float32(look.horizon[c])
                rgb[c, top + first : top + end] = haze + f * (colour[c] - haze)

    def _cylinders(self, rgb: F32, depth: F32, position: F64, height: float, yaw: float) -> None:
        """Cylinders front to back, with their exact cover of each sub-pixel: across the
        silhouette, and above the base line where they meet the ground."""
        cam, look = self._camera, self._look
        offsets = self._obstacles - position[None, :2]
        distance = np.hypot(offsets[:, 0], offsets[:, 1])
        bearing = np.arctan2(offsets[:, 1], offsets[:, 0]) - yaw
        half = np.arcsin(np.minimum(self._radius / np.maximum(distance, 1e-9), 1.0))
        transmit: F32 | None = None
        background: F32 | None = None
        bg_depth: F32 | None = None
        nu = CYLINDER_TILE[0]
        elev = cam.elevation
        for k in np.argsort(distance, kind="stable"):
            delta = _wrap(cam.azimuth - bearing[k])
            lo = np.maximum(delta - cam.d_azimuth / 2, -half[k])
            hi = np.minimum(delta + cam.d_azimuth / 2, half[k])
            cover = np.clip((hi - lo) / cam.d_azimuth, 0.0, 1.0)
            cols = np.flatnonzero(cover > 0.0)
            if cols.size == 0:
                continue
            if transmit is None or background is None or bg_depth is None:
                transmit = np.ones((cam.height, cam.width), dtype=np.float32)
                background, bg_depth = rgb.copy(), depth.copy()
            # Horizontal hit along each sub-column's centre ray; past the silhouette, the
            # point of closest approach (continuous with the hit at the tangent).
            heading = cam.azimuth[cols] + yaw
            dx, dy = np.cos(heading), np.sin(heading)
            along = dx * offsets[k, 0] + dy * offsets[k, 1]
            perp_sq = np.maximum(distance[k] ** 2 - along**2, 0.0)
            reach = np.maximum(
                along - np.sqrt(np.maximum(self._radius**2 - perp_sq, 0.0)), MIN_CAMERA_HEIGHT_M
            )
            nx = position[0] + reach * dx - self._obstacles[k, 0]
            ny = position[1] + reach * dy - self._obstacles[k, 1]
            theta = np.arctan2(ny, nx)
            norm = np.maximum(np.hypot(nx, ny), 1e-12)
            sunlit = np.maximum((nx * look.sun[0] + ny * look.sun[1]) / norm, 0.0)
            base = -np.arctan(height / reach)
            above = np.clip(
                (elev[:, None] + cam.d_elevation / 2 - base[None, :]) / cam.d_elevation, 0.0, 1.0
            )
            weight = (above * cover[cols][None, :]).astype(np.float32)  # (h, n)
            z = height + reach[None, :] * cam.tan_elevation[:, None]  # (h, n) [m]
            u = ((theta / (2.0 * math.pi)) * nu + self._cyl_offset[k, 0]).astype(np.float32)
            v = (z / CYLINDER_TEXEL_M + self._cyl_offset[k, 1]).astype(np.float32)
            (pattern,) = _bilinear(
                look.cylinder[None, :], CYLINDER_TILE, np.broadcast_to(u[None, :], v.shape), v
            )
            light = (0.55 + 0.45 * sunlit).astype(np.float32)[None, :]
            fog = np.exp(-reach / HAZE_M).astype(np.float32)[None, :]
            shade = (np.float32(0.1) + np.float32(0.9) * pattern) * light * fog  # (h, n)
            span = np.minimum(
                (reach[None, :] * cam.secant[:, None] / self._range).astype(np.float32),
                np.float32(1.0),
            )
            t = transmit[:, cols]
            w = weight * t
            for c in range(3):
                haze = np.float32(look.horizon[c])
                colour = haze + shade * np.float32(self._cyl_colour[k, c]) - fog * haze
                rgb[c][:, cols] += w * (colour - background[c][:, cols])
            depth[:, cols] += w * (span - bg_depth[:, cols])
            transmit[:, cols] = t * (np.float32(1.0) - weight)

    def _assemble(self, rgb: F32, depth: F32) -> F32:
        """Average 2 x 2 sub-pixels into the frame ``(B_v, C, H, W)``."""
        channels, height_px, width_px = self.spec.obs_shape

        def down(image: F32) -> F32:
            q = image.reshape(height_px, SUPERSAMPLE, width_px, SUPERSAMPLE)
            pooled: F32 = (q[:, 0, :, 0] + q[:, 0, :, 1] + q[:, 1, :, 0] + q[:, 1, :, 1]) * (
                np.float32(0.25)
            )
            return pooled

        frame = np.zeros((channels, height_px, width_px), dtype=np.float32)
        if channels >= 3:
            for c in range(3):
                frame[c] = down(rgb[c])
            if channels >= 4:
                frame[3] = down(depth)
        else:
            luminance = (
                np.float32(0.299) * rgb[0] + np.float32(0.587) * rgb[1] + np.float32(0.114) * rgb[2]
            )
            frame[0] = down(luminance)
            if channels == 2:
                frame[1] = down(depth)
        np.clip(frame, 0.0, 1.0, out=frame)
        views: F32 = np.repeat(frame[None], self.spec.n_views, axis=0)
        return views
