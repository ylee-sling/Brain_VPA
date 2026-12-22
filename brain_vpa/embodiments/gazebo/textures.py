# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Textures of a generated Gazebo world (renderer 3, Milestone 14).

A world's look comes from its texture seed through
:func:`~brain_vpa.embodiments.rendering.world_look`, the function that colours renderer 2's
worlds, so a seed gives the same ground tile, cylinder pattern and colours, skyline and sky in
both renderers. Gazebo draws them as:

* **ground**: renderer 2's 512 x 512 tile (1/16 m texels, a 32 m period) on a mesh whose
  texture coordinates repeat it; image column ``c`` is ``x = c / 16`` m and image row ``r``
  is ``y = (511 - r) / 16`` m within a period (Gazebo puts texture row 0 at ``v = 1``);
* **cylinders**: one 64 x 128 texture each (around the axis by along it, 8 m tall),
  renderer 2's pattern shifted by the cylinder's offset and tinted by its colour; Gazebo
  lights them;
* **skyline**: a panorama on the inside of a ring :data:`SKYLINE_RADIUS_M` away, drawn unlit:
  renderer 2's mountains below its skyline and its sky above. Column ``c`` looks toward the
  world azimuth ``2 pi (c + 1/2) / W`` (counter-clockwise from east); row ``r`` is at height
  ``SKYLINE_HEIGHT_M (1 - (r + 1/2) / H)``.

Images are 8-bit RGB PNG files written with NumPy, zlib and struct only. Every function here is
a pure function of its arguments: the same seed gives the same bytes in any process.
"""

from __future__ import annotations

import math
import struct
import zlib
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ..rendering import CYLINDER_TILE, GROUND_TEXEL_M, GROUND_TILE, cylinder_looks, world_look

__all__ = [
    "EYE_HEIGHT_M",
    "GROUND_PERIOD_M",
    "PANORAMA_SHAPE",
    "SKYLINE_HEIGHT_M",
    "SKYLINE_RADIUS_M",
    "SceneryTextures",
    "decode_png",
    "encode_png",
    "scenery_textures",
    "to_uint8",
]

F64 = npt.NDArray[np.float64]
U8 = npt.NDArray[np.uint8]

#: Ground texture period [m] (renderer 2's tile).
GROUND_PERIOD_M = GROUND_TILE * GROUND_TEXEL_M
#: Radius and height of the skyline ring [m]; from the flight altitude its top is 44 degrees up.
SKYLINE_RADIUS_M = 60.0
SKYLINE_HEIGHT_M = 60.0
#: Height [m] from which the panorama's elevations are drawn: the scenarios' flight altitude.
EYE_HEIGHT_M = 1.5
#: Rows and columns of the skyline panorama.
PANORAMA_SHAPE = (512, 2048)
#: Elevation [rad] at which the sky reaches the zenith colour (renderer 2: half its vertical
#: field of view).
_SKY_TOP_RAD = 0.75 * 128 / 160
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def to_uint8(image: npt.NDArray[np.floating]) -> U8:
    """Colours in ``[0, 1]`` to 8-bit values (rounded to nearest)."""
    out: U8 = np.round(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
    return out


def _chunk(kind: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(kind + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)


def encode_png(image: U8) -> bytes:
    """An 8-bit RGB ``(H, W, 3)`` or RGBA ``(H, W, 4)`` image as PNG bytes (no row filter,
    zlib level 6: deterministic)."""
    array = np.ascontiguousarray(image)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError(
            f"need a uint8 (H, W, 3) or (H, W, 4) image, got {array.dtype} {array.shape}"
        )
    height, width, channels = array.shape
    if height == 0 or width == 0:
        raise ValueError("an image needs at least one pixel")
    rows = np.empty((height, 1 + width * channels), dtype=np.uint8)
    rows[:, 0] = 0  # filter type 0 (none) on every row
    rows[:, 1:] = array.reshape(height, width * channels)
    header = struct.pack(">IIBBBBB", width, height, 8, 2 if channels == 3 else 6, 0, 0, 0)
    return (
        _PNG_SIGNATURE
        + _chunk(b"IHDR", header)
        + _chunk(b"IDAT", zlib.compress(rows.tobytes(), 6))
        + _chunk(b"IEND", b"")
    )


def decode_png(data: bytes) -> U8:
    """Read back an image written by :func:`encode_png` (8-bit RGB or RGBA, no row filter);
    other PNG files are refused."""
    if not data.startswith(_PNG_SIGNATURE):
        raise ValueError("not a PNG file")
    offset, idat, header = len(_PNG_SIGNATURE), b"", None
    while offset + 12 <= len(data):
        (length,) = struct.unpack(">I", data[offset : offset + 4])
        kind = data[offset + 4 : offset + 8]
        body = data[offset + 8 : offset + 8 + length]
        (crc,) = struct.unpack(">I", data[offset + 8 + length : offset + 12 + length])
        if len(body) != length or zlib.crc32(kind + body) & 0xFFFFFFFF != crc:
            raise ValueError(f"PNG chunk {kind!r} is truncated or corrupt")
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            idat += body
        elif kind == b"IEND":
            break
        offset += 12 + length
    if header is None:
        raise ValueError("PNG without a header")
    width, height, depth, colour, _, _, interlace = header
    if depth != 8 or colour not in (2, 6) or interlace != 0:
        raise ValueError("only 8-bit RGB or RGBA PNG files without interlacing are read")
    channels = 3 if colour == 2 else 4
    raw = np.frombuffer(zlib.decompress(idat), dtype=np.uint8)
    if raw.size != height * (1 + width * channels):
        raise ValueError("PNG image data has the wrong size")
    rows = raw.reshape(height, 1 + width * channels)
    if np.any(rows[:, 0] != 0):
        raise ValueError("only PNG rows without a filter are read")
    image: U8 = rows[:, 1:].reshape(height, width, channels).copy()
    return image


@dataclass(frozen=True, slots=True, eq=False)
class SceneryTextures:
    """The images and colours of one world.

    Attributes:
        ground: ``(512, 512, 3)`` uint8, one ground period (see the module docstring).
        cylinders: one ``(128, 64, 3)`` uint8 image per cylinder, in the obstacle order; rows
            run from the top of the cylinder down, columns around its axis.
        panorama: ``(512, 2048, 3)`` uint8 skyline and sky (see the module docstring).
        zenith: sky colour overhead, ``(3,)`` in ``[0, 1]`` (Gazebo's background colour).
        sun_azimuth_rad: azimuth of the sun, counter-clockwise from east [rad].
    """

    ground: U8
    cylinders: tuple[U8, ...]
    panorama: U8
    zenith: F64
    sun_azimuth_rad: float


def _ground_image(texture_seed: int) -> U8:
    look = world_look(texture_seed)
    n = GROUND_TILE
    tile = np.asarray(look.ground[0], dtype=np.float64).reshape(3, n, n).transpose(1, 2, 0)
    # tile[i, j] is the texel at x = i, y = j; image rows run from y = n - 1 down to 0.
    return to_uint8(tile.transpose(1, 0, 2)[::-1])


def _cylinder_images(texture_seed: int, n_cylinders: int) -> tuple[U8, ...]:
    look = world_look(texture_seed)
    nu, nz = CYLINDER_TILE
    pattern = np.asarray(look.cylinder, dtype=np.float64).reshape(nu, nz)
    colours, offsets = cylinder_looks(look, n_cylinders)
    images = []
    for k in range(n_cylinders):
        shift = np.round(offsets[k]).astype(np.int64)
        shifted = np.roll(pattern, (-int(shift[0]), -int(shift[1])), axis=(0, 1))
        shade = 0.1 + 0.9 * shifted  # (around, along), as renderer 2 shades its cylinders
        image = shade.T[::-1, :, None] * colours[k][None, None, :]  # rows from the top down
        images.append(to_uint8(image))
    return tuple(images)


def _panorama(texture_seed: int) -> tuple[U8, F64]:
    look = world_look(texture_seed)
    rows, cols = PANORAMA_SHAPE
    azimuth = 2.0 * math.pi * (np.arange(cols, dtype=np.float64) + 0.5) / cols
    height = SKYLINE_HEIGHT_M * (1.0 - (np.arange(rows, dtype=np.float64) + 0.5) / rows)
    elevation = np.arctan2(height - EYE_HEIGHT_M, SKYLINE_RADIUS_M)  # (rows,)
    # Sky: renderer 2's gradient from the horizon to the zenith, and its glow toward the sun.
    g = np.clip(elevation / _SKY_TOP_RAD, 0.0, 1.0) ** 0.6
    sky = (
        look.horizon[None, None, :] * (1.0 - g)[:, None, None]
        + look.zenith[None, None, :] * g[:, None, None]
    )
    toward = (azimuth - look.sun_azimuth + math.pi) % (2.0 * math.pi) - math.pi
    glow = (
        np.exp(-(toward**2) / (2.0 * 0.45**2))[None, :]
        * np.exp(-np.maximum(elevation, 0.0) / 0.25)[:, None]
    )
    sky = sky + glow[:, :, None] * look.glow[None, None, :]
    # Mountains below the skyline (renderer 2's ridge and tone, mixed into the horizon colour).
    samples = look.skyline.shape[0]
    coord = azimuth * samples / (2.0 * math.pi) - 0.5
    i0 = np.floor(coord).astype(np.int64)
    f = coord - i0
    a, b = i0 % samples, (i0 + 1) % samples
    ridge = look.skyline[a] * (1.0 - f) + look.skyline[b] * f
    tone = look.mountain[a] * (1.0 - f)[:, None] + look.mountain[b] * f[:, None]
    mountain = tone * 0.65 + look.horizon[None, :] * 0.35  # (cols, 3)
    below = elevation[:, None] < ridge[None, :]
    image = np.where(below[:, :, None], np.broadcast_to(mountain[None], sky.shape), sky)
    return to_uint8(image), np.asarray(look.zenith, dtype=np.float64).copy()


def scenery_textures(texture_seed: int, n_cylinders: int) -> SceneryTextures:
    """The textures of a world with ``n_cylinders`` cylinders and this texture seed."""
    if n_cylinders < 0:
        raise ValueError("n_cylinders must be non-negative")
    panorama, zenith = _panorama(texture_seed)
    return SceneryTextures(
        ground=_ground_image(texture_seed),
        cylinders=_cylinder_images(texture_seed, n_cylinders),
        panorama=panorama,
        zenith=zenith,
        sun_azimuth_rad=float(world_look(texture_seed).sun_azimuth),
    )
