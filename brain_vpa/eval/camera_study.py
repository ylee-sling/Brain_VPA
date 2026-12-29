# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 15, phase A: the probe camera against the vehicle's camera, with run 5's encoders.

On Gazebo's frames the latent milestone gate has no arrival power (J24): with oracle goals, run
5's wake calibrations certified a ``tau`` that only 0.000 and 0.093 of the arrival segments pass.
The oracle renders the probe camera level at the waypoint's pose, while the vehicle's camera is
fixed to a body that pitches to brake (D4), and G11 left depth point-sampled at silhouettes. This
module measures, with run 5's two encoders and no flight, which of these moves the latent:

* **A1, fidelity.** The vehicle on the ground at its spawn, never armed: its own frames against
  the probe at Gazebo's true pose of ``base_link``, in worlds whose sun is ahead of the camera
  (the vehicle's shadow falls behind it, out of view). Worlds whose sun is behind are reported
  apart: there the x500's own shadow can fall into the lower rows.
* **A2, replay.** For each of run 5's held-out episodes (``data/cal``): its world shown, and the
  probe rendered at recorded poses, (a) with the recorded attitude (``S_t``'s quaternion, I1) and
  (b) level, for the goal frame, arrival decisions and frames beyond 1 m. Then the oracle's own
  question, per goal definition, with ``tau`` certified for each as the wake calibration
  certifies it: arrival power with the goal view (i) level at the waypoint's pose (the oracle
  now), (ii) at the waypoint's pose with the goal frame's recorded pitch and roll, (iii) at the
  waypoint's pose with one nominal arrival attitude (the median over run 5's training episodes'
  goal frames), (iv) at the goal frame's own recorded pose and attitude, and (v) the vehicle's
  own goal frame (the ceiling; no render). Before the episodes, a sign check: at tilted arrival
  frames the render with the recorded attitude must be closer to the recorded frame than the
  render with pitch and roll negated, in colour and in depth, or the stage stops.
* **A3, sensitivity.** At arrival poses: pitch (nose up and down), roll and yaw of 0.1-10
  degrees, moves of 1 mm to 50 cm along the body's three axes, and the same pose twice; what one
  ``tau`` is worth in degrees and centimetres.
* **A4, channels.** At 1 mm, 0.05 degrees and 1 degree: the colour of one render with the range
  of the other, both ways. G11's silhouette flips are in depth.
* **A5, supersampled depth** (the step A4's rule names when flips matter; its own stage, not run
  by default). At A4's poses and perturbations, each view also with its range channel
  supersampled: the mean of ``SUPERSAMPLE`` x ``SUPERSAMPLE`` renders whose orientations move the
  image by sub-pixel offsets (:func:`subpixel_offsets`, :func:`jittered`), taken before 8-bit
  quantisation and quantised once, as a camera pipeline that supersampled depth would record it;
  the colour stays as rendered. The point-sampled half repeats A4's numbers on the same poses. The
  encoders were trained on point-sampled depth, so A5 measures their response, not that of
  encoders trained on supersampled depth.
* **E1, retrieval from an earlier flight** (phase E's rung (vii), for M15's D10; its own stage,
  not run by default). What a goal retrieved from frames seen on an earlier flight could reach
  before any such route is built: for each kept segment, the probe at the waypoint displaced by
  another flight's goal frame as that frame stood to its own waypoint (forward, left and up in
  the waypoint's heading frame, its heading offset) and turned to that frame's pitch and roll
  (:func:`retrieval_pose`). The donors are the goal frames of run 5's training episodes that pass
  the pose test (view (iii)'s pool, :func:`donor_pool`), ``RETRIEVAL_DONORS`` per segment drawn
  with a generator seeded by the segment's world and goal frame (:func:`draw_donors`). Views (i)
  and (iv) are rendered again in the same session, because renders repeat within a session but
  not always across sessions (J35). Each donor slot is a goal view of its own, with ``tau``
  certified for it as in A2. Two controls run every time. The segment's own goal frame is placed
  as a donor and rendered (it must give view (iv) back), and each segment is scored against
  another segment's retrieved goals (:func:`swap_order`; no render): views at arrival poses that
  show another place must not pass its arrivals.

**Units.** Latent distances are in units of ``tau``: per encoder, the threshold certified on
run 5's held-out episodes with each segment's own arrival frame as the goal (frames within
``AWAY_S`` of it left out), as the wake calibration certifies (``gate_threshold``). Frames enter
the encoder as they do in training and at run time: recorded ``uint8`` frames divided by 255,
renders quantised to the same 8-bit levels (:func:`encode_views`).

**Reading rules** (registered before the block runs; M15's D3 with its three amendments):

* A1: the probe stands for the vehicle's camera if, in every sun-ahead world, the 99th
  percentile of the per-pixel difference (colour and range each, median over the world's frame
  pairs) is within ``FIDELITY_FACTOR`` times the floor, and the latent distance stays below
  ``FIDELITY_TAU`` ``tau`` for both encoders. The floor is the larger of the probe rendered twice
  at one pose, consecutive frames of the resting vehicle and one 8-bit level. Otherwise the probe
  is fixed first.
* A2: attitude is confirmed as the oracle's gap if view (ii) reaches a per-segment arrival power
  of ``ATTITUDE_POWER`` for both encoders and ``ATTITUDE_RATIO`` times view (i)'s; where (i)'s is
  0, the bar alone applies. Refuted if (ii) stays below ``ATTITUDE_REFUTE`` for both. Partial
  otherwise.
* A4: silhouette flips matter if, at a 1 mm move or a 0.05 degree turn, the 95th percentile over
  poses of the latent change is ``FLIP_TAU`` ``tau`` or more and the range-swapped frame's change
  is more than ``FLIP_SHARE`` of it (95th percentiles), for either encoder.
* A5 (M15's D7, approved 2026-12-25): supersampled depth is a candidate for run 6 if, with it,
  the full change at every 1 mm move and 0.05 degree turn stays below ``SUPERSAMPLE_TAU`` ``tau``
  at the 95th percentile over poses for both encoders; otherwise G11 stands.
* E1 (M15's D10, approved 2026-12-28): a retrieval arm goes into run 6 if view (vii)'s
  per-segment arrival power, the mean over its donor slots, reaches ``RETRIEVAL_POWER`` for both
  encoders (A2's bar); none if it stays below ``RETRIEVAL_REFUTE`` for both; otherwise it is read
  with (iv) and (v) beside it. No verdict unless both controls hold for both encoders: the
  own-donor view lies within ``RETRIEVAL_OWN_TAU`` ``tau`` of view (iv) in at least
  ``RETRIEVAL_OWN_SHARE`` of the segments, and the swapped goals' per-segment power stays below
  ``RETRIEVAL_REFUTE``.

``python -m brain_vpa.eval.camera_study --out DIR --run5 RUN5 [--stages ...]`` runs the stages
``encode fidelity replay sensitivity channels summary`` in order by default, ``supersample``
(A5) and ``retrieval`` (E1) when asked (each resumes: finished units are kept), with its own
simulator (``--simulator script|fake``), and prints the summary.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import struct
import sys
import time
import traceback
import zlib
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from ..config import StackConfig
from ..contracts.clock import SystemMonotonicClock
from ..contracts.packets import InterfaceSpec
from ..drivers.gz_camera import GazeboCameraReceiver
from ..embodiments.gazebo.camera import GROUND_Z_M, PinholeCamera, truth_in_stack
from ..embodiments.gazebo.world import SUN_ELEVATION_RAD, GazeboCamera
from ..embodiments.px4.config import PerceptionConfig
from ..embodiments.px4.perception import GazeboPerception
from ..embodiments.rendering import GAZEBO_RENDERER, world_look
from ..models import TINY_MODEL, ModelConfig, SubcorticalModels, checkpoint_routing
from ..runtime.placement import InferencePlacement, place_models, to_models
from .missions import pose_test
from .realtime import GazeboPlantConfig, WorldCache, gazebo_scene, make_simulator
from .registry import pose_yaw_rad
from .scenarios import Scenario
from .stats import auroc
from .wake import debounced_minima, gate_threshold

__all__ = [
    "AWAY_S",
    "PERTURBATIONS",
    "STAGES",
    "Donor",
    "ProbeSession",
    "SegmentSet",
    "attitude_verdict",
    "body_axes",
    "certify",
    "crossing",
    "donor_of",
    "donor_pool",
    "draw_donors",
    "encode_views",
    "episode_segments",
    "euler_from_quat",
    "fidelity_verdict",
    "flips_verdict",
    "hybrid",
    "jittered",
    "level_quat",
    "main",
    "mirror_quat",
    "perturbed",
    "pixel_difference",
    "png_bytes",
    "probe_fields",
    "quantize",
    "quat_from_euler",
    "retrieval_pose",
    "retrieval_verdict",
    "sign_verdict",
    "subpixel_offsets",
    "sun_relative_deg",
    "supersample_range",
    "supersample_verdict",
    "swap_order",
]

F32 = npt.NDArray[np.float32]
F64 = npt.NDArray[np.float64]
I64 = npt.NDArray[np.int64]
U8 = npt.NDArray[np.uint8]

#: Every stage, in the order they run; phase A's are the default (A5 runs when asked for).
STAGES = (
    "encode",
    "fidelity",
    "replay",
    "sensitivity",
    "channels",
    "supersample",
    "retrieval",
    "summary",
)
DEFAULT_STAGES = ("encode", "fidelity", "replay", "sensitivity", "channels", "summary")
#: Frames this close in time before their goal frame (and every frame after it) are left out of
#: the arrival statistics: near copies of the goal frame [s] (phase 0's rule).
AWAY_S = 0.2
#: A1.
FIDELITY_FACTOR = 2.0
FIDELITY_TAU = 0.25
PIXEL_LEVEL = 1.0 / 255.0
SUN_AHEAD_DEG = 60.0
SUN_BEHIND_DEG = 120.0
#: A2 (with the amendment: where the level view's power is 0, the bar alone applies).
ATTITUDE_POWER = 0.30
ATTITUDE_RATIO = 3.0
ATTITUDE_REFUTE = 0.15
#: A4.
FLIP_TAU = 0.25
FLIP_QUANTILE = 0.95
FLIP_SHARE = 0.5
#: A5 (D7): the grid of sub-pixel orientations per view, and the bar of the full change.
SUPERSAMPLE = 4
#: A5's as-rendered half against A4's numbers: relative tolerance (GPU rounding between runs).
REPEAT_TOLERANCE = 1e-4
SUPERSAMPLE_TAU = 0.25
#: E1: donor goal frames per segment; its reading's bars (A2's); the own-donor control's
#: tolerance [tau] and the share of segments that must meet it; the seed words of its draws.
RETRIEVAL_DONORS = 4
RETRIEVAL_POWER = ATTITUDE_POWER
RETRIEVAL_REFUTE = ATTITUDE_REFUTE
RETRIEVAL_OWN_TAU = 0.05
RETRIEVAL_OWN_SHARE = 0.9
DONOR_STREAM = 28
SWAP_STREAM = 29
#: The sign check: share of tilted frames where the recorded attitude must be closer.
SIGN_SHARE = 0.8
SIGN_MIN_FRAMES = 4
SIGN_TILT_DEG = 2.0

#: A3's perturbations: (family, magnitudes). Angles in degrees, moves in metres along the body's
#: axes (FLU); every family is applied to the recorded attitude at a goal frame's position.
PERTURBATIONS: tuple[tuple[str, tuple[float, ...]], ...] = (
    ("nose_up", (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 6.0)),
    ("nose_down", (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 6.0)),
    ("roll", (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 6.0)),
    ("yaw", (0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0)),
    ("forward", (0.001, 0.01, 0.05, 0.1, 0.2, 0.5)),
    ("left", (0.001, 0.01, 0.05, 0.1, 0.2, 0.5)),
    ("up", (0.001, 0.01, 0.05, 0.1, 0.2, 0.5)),
)
#: A4's perturbations: (label, family, magnitude).
CHANNEL_PERTURBATIONS: tuple[tuple[str, str, float], ...] = (
    ("forward 1 mm", "forward", 0.001),
    ("left 1 mm", "left", 0.001),
    ("up 1 mm", "up", 0.001),
    ("nose up 0.05 deg", "nose_up", 0.05),
    ("yaw 0.05 deg", "yaw", 0.05),
    ("nose up 1 deg", "nose_up", 1.0),
)
#: A4's small perturbations, on which the flips rule is read.
SMALL_CHANNEL = tuple(label for label, _, magnitude in CHANNEL_PERTURBATIONS if magnitude < 0.5)
#: A2's goal views, in the order of the module docstring.
RUNGS = ("level", "attitude", "nominal", "recorded", "own")
RUNG_TEXT = {
    "level": "(i) level at the waypoint's pose (the oracle now)",
    "attitude": "(ii) waypoint's pose, the goal frame's pitch and roll",
    "nominal": "(iii) waypoint's pose, the nominal arrival attitude",
    "recorded": "(iv) the goal frame's recorded pose and attitude",
    "own": "(v) the vehicle's own goal frame (ceiling)",
}


# -- attitude -----------------------------------------------------------------------------------
def _unit(q: npt.ArrayLike) -> F64:
    a = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(a))
    if not n > 1e-12:
        raise ValueError("a zero quaternion has no attitude")
    return a / n


def euler_from_quat(q: npt.ArrayLike) -> tuple[float, float, float]:
    """``(yaw [rad], nose-up pitch [deg], roll [deg])`` of an attitude quaternion ``(w, x, y, z)``
    of the FLU body in ENU (ZYX angles; nose-up is the elevation of the body's x axis, roll is
    positive with the left side up): phase 0's reading of ``S_t``'s slots 4-7."""
    w, x, y, z = (float(v) for v in _unit(q))
    nose_up = math.degrees(math.asin(max(-1.0, min(1.0, 2.0 * (x * z - w * y)))))
    roll = math.degrees(math.atan2(2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)))
    yaw = math.atan2(2.0 * (x * y + w * z), 1.0 - 2.0 * (y * y + z * z))
    return yaw, nose_up, roll


def quat_from_euler(yaw_rad: float, nose_up_deg: float, roll_deg: float) -> F64:
    """The quaternion ``(w, x, y, z)`` of :func:`euler_from_quat`'s angles:
    ``q = q_z(yaw) q_y(-nose_up) q_x(roll)``."""
    hy, hp, hr = yaw_rad / 2.0, -math.radians(nose_up_deg) / 2.0, math.radians(roll_deg) / 2.0
    cy, sy, cp, sp, cr, sr = (
        math.cos(hy),
        math.sin(hy),
        math.cos(hp),
        math.sin(hp),
        math.cos(hr),
        math.sin(hr),
    )
    return np.array(
        [
            cy * cp * cr + sy * sp * sr,
            cy * cp * sr - sy * sp * cr,
            cy * sp * cr + sy * cp * sr,
            sy * cp * cr - cy * sp * sr,
        ],
        dtype=np.float64,
    )


def level_quat(yaw_rad: float) -> F64:
    """A level attitude with heading ``yaw_rad`` (the oracle's)."""
    return np.array([math.cos(yaw_rad / 2.0), 0.0, 0.0, math.sin(yaw_rad / 2.0)])


def mirror_quat(q: npt.ArrayLike) -> F64:
    """The same heading with pitch and roll negated (the sign check's wrong convention)."""
    yaw, nose_up, roll = euler_from_quat(q)
    return quat_from_euler(yaw, -nose_up, -roll)


def perturbed(
    position_m: npt.ArrayLike, q: npt.ArrayLike, family: str, magnitude: float
) -> tuple[F64, F64]:
    """A pose moved by one of A3's perturbations: an angle added to the recorded attitude's
    nose-up pitch, roll or yaw [deg], or a move along the body's forward, left or up axis [m]."""
    position = np.asarray(position_m, dtype=np.float64).reshape(3).copy()
    yaw, nose_up, roll = euler_from_quat(q)
    if family == "nose_up":
        return position, quat_from_euler(yaw, nose_up + magnitude, roll)
    if family == "nose_down":
        return position, quat_from_euler(yaw, nose_up - magnitude, roll)
    if family == "roll":
        return position, quat_from_euler(yaw, nose_up, roll + magnitude)
    if family == "yaw":
        return position, quat_from_euler(yaw + math.radians(magnitude), nose_up, roll)
    axis = {"forward": 0, "left": 1, "up": 2}.get(family)
    if axis is None:
        raise ValueError(f"unknown perturbation {family!r}")
    return position + body_axes(q)[:, axis] * magnitude, _unit(q)


def subpixel_offsets(n: int) -> F64:
    """A5's stratified grid: the ``n x n`` sample centres of one pixel, as image offsets
    ``(columns, rows)`` from its centre [px], rows outer; e.g. ``n = 4``: -3/8, -1/8, 1/8, 3/8."""
    if n < 1:
        raise ValueError("the grid needs at least one sample per axis")
    centres = (np.arange(n, dtype=np.float64) + 0.5) / n - 0.5
    out: F64 = np.array([(du, dv) for dv in centres for du in centres], dtype=np.float64)
    return out


def jittered(
    position_m: npt.ArrayLike, q: npt.ArrayLike, du_px: float, dv_px: float, focal_px: float
) -> tuple[F64, F64]:
    """The pose turned so that the image moves by ``du_px`` columns to the right and ``dv_px``
    rows down: a turn to the left (yaw) by ``atan(du / f)`` and nose up by ``atan(dv / f)``. A
    sub-pixel turn moves the whole image by the same offset to first order, so the mean over a
    pixel's sample grid is a box filter over that pixel."""
    position, turned = perturbed(position_m, q, "yaw", math.degrees(math.atan(du_px / focal_px)))
    return perturbed(position, turned, "nose_up", math.degrees(math.atan(dv_px / focal_px)))


def body_axes(q: npt.ArrayLike) -> F64:
    """The body's FLU axes in the world (columns) of an attitude quaternion ``(w, x, y, z)``."""
    w, x, y, z = (float(v) for v in _unit(q))
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def probe_fields(position_m: npt.ArrayLike, q: npt.ArrayLike) -> dict[str, list[float]]:
    """The ``render_probe`` request's pose for a camera at ``position_m`` in the stack's frame
    with attitude ``q``: Gazebo's world is the stack's frame raised by ``-GROUND_Z_M`` (the
    oracle's placement, :func:`~brain_vpa.eval.realtime.gazebo_goal_oracle`)."""
    p = np.asarray(position_m, dtype=np.float64).reshape(3)
    return {
        "position": [float(p[0]), float(p[1]), float(p[2]) - GROUND_Z_M],
        "orientation": [float(v) for v in _unit(q)],
    }


# -- E1: donors ---------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Donor:
    """A goal frame of another flight as it stood to its own waypoint (E1).

    ``forward_m``, ``left_m`` and ``up_m`` are its offset from the waypoint in the waypoint's
    heading frame [m]; ``yaw_rad`` its heading minus the waypoint's, wrapped to ``(-pi, pi]``;
    ``nose_up_deg`` and ``roll_deg`` its pitch and roll (:func:`euler_from_quat`). ``source`` and
    ``frame`` name the shard and the frame it came from."""

    forward_m: float
    left_m: float
    up_m: float
    yaw_rad: float
    nose_up_deg: float
    roll_deg: float
    source: str = ""
    frame: int = -1

    def offsets(self) -> tuple[float, float, float, float, float, float]:
        """``(forward [m], left [m], up [m], yaw [rad], nose-up [deg], roll [deg])``."""
        return (
            self.forward_m,
            self.left_m,
            self.up_m,
            self.yaw_rad,
            self.nose_up_deg,
            self.roll_deg,
        )


def donor_of(
    pose: npt.ArrayLike,
    waypoint: npt.ArrayLike,
    q: npt.ArrayLike,
    *,
    source: str = "",
    frame: int = -1,
) -> Donor:
    """The donor a goal frame makes: its recorded position (``pose[:3]`` [m]) and attitude ``q``
    against its waypoint ``(x, y, z, yaw)``."""
    p = np.asarray(pose, dtype=np.float64).reshape(-1)[:3]
    w = np.asarray(waypoint, dtype=np.float64).reshape(4)
    d = p - w[:3]
    c, s = math.cos(float(w[3])), math.sin(float(w[3]))
    yaw, nose_up, roll = euler_from_quat(q)
    turn = yaw - float(w[3])
    return Donor(
        forward_m=float(c * d[0] + s * d[1]),
        left_m=float(-s * d[0] + c * d[1]),
        up_m=float(d[2]),
        yaw_rad=math.atan2(math.sin(turn), math.cos(turn)),
        nose_up_deg=nose_up,
        roll_deg=roll,
        source=source,
        frame=int(frame),
    )


def retrieval_pose(
    waypoint: npt.ArrayLike, donor: Donor, *, shift_m: float = 0.0
) -> tuple[F64, F64]:
    """View (vii)'s probe pose at ``waypoint``: where ``donor`` stood to its own waypoint, moved
    ``shift_m`` further forward along the waypoint's heading (a control), with its heading
    offset, pitch and roll. A donor made from a goal frame at its own waypoint gives back that
    frame's position and attitude (up to rounding and the quaternion's sign)."""
    w = np.asarray(waypoint, dtype=np.float64).reshape(4)
    c, s = math.cos(float(w[3])), math.sin(float(w[3]))
    forward = donor.forward_m + float(shift_m)
    position = w[:3] + np.array(
        [c * forward - s * donor.left_m, s * forward + c * donor.left_m, donor.up_m],
        dtype=np.float64,
    )
    return position, quat_from_euler(float(w[3]) + donor.yaw_rad, donor.nose_up_deg, donor.roll_deg)


def draw_donors(n_pool: int, k: int, seed: int, world_seed: int, goal_frame: int) -> I64:
    """``min(k, n_pool)`` distinct donors of one segment, drawn by a generator seeded with
    ``--seed``, the segment's world and its goal frame, so that a resume, another order of the
    episodes or a cut of them draws the same donors for it."""
    if n_pool <= 0 or k <= 0:
        return np.zeros(0, dtype=np.int64)
    rng = np.random.default_rng([int(seed), DONOR_STREAM, int(world_seed), int(goal_frame)])
    picked = rng.choice(int(n_pool), size=min(int(k), int(n_pool)), replace=False)
    out: I64 = np.sort(np.asarray(picked, dtype=np.int64))
    return out


def swap_order(n: int, seed: int, *, stream: int = SWAP_STREAM) -> I64 | None:
    """E1's swapped control: for each of ``n`` segments, another segment whose retrieved goals
    it is scored against (a cyclic shift of a seeded order, so none keeps its own); None for
    fewer than two. ``stream`` is the seed word (E2 draws its own)."""
    if n < 2:
        return None
    order = np.random.default_rng([int(seed), int(stream), int(n)]).permutation(int(n))
    out: I64 = np.empty(int(n), dtype=np.int64)
    out[order] = np.roll(order, -1)
    return out


def sun_relative_deg(texture_seed: int, heading_rad: float) -> float:
    """The sun's azimuth relative to a camera heading [deg, (-180, 180]]: the world's sun
    (renderer 2's, and the generated Gazebo world's light)."""
    azimuth = float(world_look(int(texture_seed)).sun_azimuth)
    rel = math.degrees((azimuth - heading_rad + math.pi) % (2.0 * math.pi) - math.pi)
    return rel if rel > -180.0 else 180.0


# -- frames ---------------------------------------------------------------------------------
def quantize(views: npt.ArrayLike) -> F32:
    """Float views in ``[0, 1]`` on the 8-bit levels of recorded frames (the recorder's
    ``rint(v * 255)``), as float32."""
    v = np.clip(np.asarray(views, dtype=np.float32), 0.0, 1.0)
    out: F32 = (np.rint(v * 255.0) / 255.0).astype(np.float32)
    return out


def hybrid(colour_from: npt.ArrayLike, range_from: npt.ArrayLike) -> F32:
    """Views with the colour channels (0-2) of one frame and the range channel (3) of another."""
    out = np.array(colour_from, dtype=np.float32, copy=True)
    out[..., 3, :, :] = np.asarray(range_from, dtype=np.float32)[..., 3, :, :]
    return out


def supersample_range(
    render: Callable[..., npt.NDArray[Any]],
    position_m: npt.ArrayLike,
    q: npt.ArrayLike,
    offsets: npt.ArrayLike,
    focal_px: float,
) -> tuple[F32, F32]:
    """A5: a view as rendered (8-bit levels) and the same view with its range channel
    supersampled. ``render(position, q, quantized=...)`` renders views ``(..., 4, H, W)`` in
    ``[0, 1]``; the range channel (3) is the mean of the unquantised renders at ``offsets``
    (:func:`subpixel_offsets`, :func:`jittered`), quantised once; the colour channels are the
    view's as rendered."""
    point = quantize(render(position_m, q, quantized=True))
    grid = np.asarray(offsets, dtype=np.float64).reshape(-1, 2)
    total: npt.NDArray[np.float64] | None = None
    for du, dv in grid:
        p, qq = jittered(position_m, q, float(du), float(dv), focal_px)
        sample = np.asarray(render(p, qq, quantized=False), dtype=np.float64)[..., 3, :, :]
        total = sample if total is None else total + sample
    assert total is not None
    smooth = point.copy()
    smooth[..., 3, :, :] = quantize(total / grid.shape[0])
    return point, smooth


def pixel_difference(a: npt.ArrayLike, b: npt.ArrayLike) -> dict[str, float]:
    """Per-pixel absolute differences of two frames ``(..., 4, H, W)`` in ``[0, 1]``: colour (the
    largest of the three channels per pixel) and range, their means and 99th percentiles, and the
    99th percentiles over the bottom quarter of the rows (where the x500's shadow would be)."""
    x = np.asarray(a, dtype=np.float32).reshape(-1, 4, *np.shape(a)[-2:])[0]
    y = np.asarray(b, dtype=np.float32).reshape(-1, 4, *np.shape(b)[-2:])[0]
    colour = np.abs(x[:3] - y[:3]).max(axis=0)
    depth = np.abs(x[3] - y[3])
    bottom = slice(3 * x.shape[1] // 4, x.shape[1])
    return {
        "colour_mean": float(colour.mean()),
        "colour_p99": float(np.quantile(colour, 0.99)),
        "range_mean": float(depth.mean()),
        "range_p99": float(np.quantile(depth, 0.99)),
        "colour_p99_bottom": float(np.quantile(colour[bottom], 0.99)),
        "range_p99_bottom": float(np.quantile(depth[bottom], 0.99)),
    }


def png_bytes(rgb: npt.ArrayLike) -> bytes:
    """An 8-bit RGB image ``(H, W, 3)`` as PNG (standard library only)."""
    image = np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8))
    h, w = int(image.shape[0]), int(image.shape[1])
    raw = b"".join(b"\x00" + image[row].tobytes() for row in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    header = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )


def _sheet(rows: Sequence[Sequence[npt.NDArray[Any]]], gap: int = 2) -> U8:
    """A contact sheet of frames ``(4, H, W)`` in ``[0, 1]``: per frame its colour and its range
    (grey), side by side; ``rows`` of frames, one row of tiles each."""
    tiles = []
    for row in rows:
        parts = []
        for frame in row:
            f = np.clip(
                np.asarray(frame, dtype=np.float32).reshape(-1, *np.shape(frame)[-3:])[0], 0, 1
            )
            colour = np.moveaxis(f[:3], 0, 2)
            grey = np.repeat(f[3][:, :, None], 3, axis=2)
            parts += [colour, grey]
        h = parts[0].shape[0]
        spacer = np.ones((h, gap, 3), dtype=np.float32)
        tiles.append(np.concatenate([p for part in parts for p in (part, spacer)][:-1], axis=1))
    width = max(t.shape[1] for t in tiles)
    padded = [
        np.pad(t, ((0, gap), (0, width - t.shape[1]), (0, 0)), constant_values=1.0) for t in tiles
    ]
    out: U8 = np.rint(np.concatenate(padded, axis=0) * 255.0).astype(np.uint8)
    return out


# -- statistics -----------------------------------------------------------------------------
def crossing(
    magnitudes: Sequence[float], values: Sequence[float], level: float = 1.0
) -> float | None:
    """The magnitude where ``values`` (non-decreasing in principle) first reach ``level``, by
    interpolation in log magnitude between the grid points around it; None if they never do, the
    smallest magnitude if the first value already does."""
    m = np.asarray(magnitudes, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    reached = np.flatnonzero(np.isfinite(v) & (v >= level))
    if not reached.size:
        return None
    i = int(reached[0])
    if i == 0:
        return float(m[0])
    lo, hi = float(v[i - 1]), float(v[i])
    if not math.isfinite(lo) or hi <= lo:
        return float(m[i])
    frac = (level - lo) / (hi - lo)
    return float(math.exp(math.log(m[i - 1]) + frac * (math.log(m[i]) - math.log(m[i - 1]))))


@dataclass(frozen=True, slots=True)
class SegmentSet:
    """Kept milestone segments of a set of episodes, flattened over their decisions.

    ``episode`` and ``segment`` number each decision's episode and kept segment (0..k-1);
    ``index`` is the decision's frame within its episode; ``offset`` the horizontal distance to
    its waypoint [m]; ``arrived`` the pose test; ``excluded`` the frames ``AWAY_S`` or less
    before their goal frame and every frame from it on; ``goal`` the goal frame of each
    segment (episode, frame)."""

    episode: I64
    segment: I64
    index: I64
    offset: F64
    arrived: npt.NDArray[np.bool_]
    excluded: npt.NDArray[np.bool_]
    goal: tuple[tuple[int, int], ...]
    blocked: tuple[bool, ...]
    final: tuple[bool, ...]

    @property
    def n_segments(self) -> int:
        return len(self.goal)


def episode_segments(
    milestone: npt.ArrayLike, waypoint: npt.ArrayLike
) -> list[tuple[int, int, int]]:
    """Phase 0's segments of one episode: runs of one hindsight milestone frame ``g`` that lie
    inside their run, with a finite waypoint at ``g`` and at least 5 decisions, as ``(start,
    stop, g)``."""
    ms = np.asarray(milestone, dtype=np.int64).reshape(-1)
    wp = np.asarray(waypoint, dtype=np.float64).reshape(-1, 4)
    n = ms.shape[0]
    if n == 0:
        return []
    finite = np.all(np.isfinite(wp), axis=1)
    starts = np.flatnonzero(np.concatenate([[True], ms[1:] != ms[:-1]]))
    stops = np.append(starts[1:], n)
    out = []
    for a, b in zip(starts, stops, strict=True):
        g = int(ms[a])
        if a <= g < b and finite[g] and b - a >= 5:
            out.append((int(a), int(b), g))
    return out


def certify(
    scores: F64, sets: SegmentSet, *, n_dw: int, yaw_rad: float | None, eps: float = 0.05
) -> dict[str, Any]:
    """``tau`` certified on ``scores`` (one latent distance per decision of ``sets``) as the wake
    calibration certifies it (``gate_threshold``), with the excluded frames left out, and the
    arrival power at that ``tau`` per decision and per segment (phase 0's statistics)."""
    score = np.where(sets.excluded, np.inf, np.asarray(scores, dtype=np.float64))
    arrived = sets.arrived & ~sets.excluded
    cal = gate_threshold(
        score,
        sets.offset,
        segments=sets.segment,
        n_dw=n_dw,
        eps=eps,
        arrived=arrived,
        arrival_yaw_rad=yaw_rad,
    )
    tau = cal.tau
    minima = debounced_minima(score, arrived, sets.segment, n_dw)
    reached = minima[np.isfinite(minima)]
    pool = (arrived | (sets.offset > 1.0)) & ~sets.excluded
    auc = (
        auroc(-score[pool], arrived[pool])
        if arrived.any() and (pool & ~arrived).any()
        else math.nan
    )
    out: dict[str, Any] = {
        "tau": tau,
        "tau_decision": cal.tau_decision,
        "tau_segment": cal.tau_segment,
        "arrivals": int(arrived.sum()),
        "arrival_segments": int(reached.size),
        "auroc": None if not math.isfinite(auc) else float(auc),
        "warnings": list(cal.warnings),
        "power_decision": None,
        "power_segment": None,
        "arrival_median": float(np.median(score[arrived])) if arrived.any() else None,
        "beyond_1m_median": float(np.median(score[(sets.offset > 1.0) & ~sets.excluded]))
        if ((sets.offset > 1.0) & ~sets.excluded).any()
        else None,
    }
    if tau is not None and math.isfinite(tau):
        out["power_decision"] = float(np.mean(score[arrived] < tau)) if arrived.any() else None
        out["power_segment"] = float(np.mean(reached < tau)) if reached.size else None
    return out


def fidelity_verdict(worlds: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """A1's rule over the sun-ahead worlds' records (module docstring); each record holds the
    median p99s of its frame pairs, its floors and its largest latent distances in ``tau``."""
    ahead = [w for w in worlds if w.get("sun") == "ahead"]
    failed = []
    for w in ahead:
        reasons = []
        for channel in ("colour", "range"):
            limit = FIDELITY_FACTOR * float(w["floor"][channel])
            if float(w["pairs"][f"{channel}_p99"]) > limit + 1e-9:
                reasons.append(
                    f"{channel} p99 {w['pairs'][f'{channel}_p99']:.4f} > {FIDELITY_FACTOR:g} x "
                    f"floor {w['floor'][channel]:.4f}"
                )
        for name, value in w["latent_max_tau"].items():
            if not float(value) < FIDELITY_TAU:
                reasons.append(f"{name}: latent {value:.3f} tau >= {FIDELITY_TAU:g}")
        if reasons:
            failed.append({"seed": w["seed"], "reasons": reasons})
    if not ahead:
        verdict = "no sun-ahead world: no verdict"
    elif failed:
        verdict = "the probe does not stand for the vehicle's camera: fix the probe first"
    else:
        verdict = "the probe stands for the vehicle's camera"
    return {"verdict": verdict, "sun_ahead_worlds": len(ahead), "failed": failed}


def attitude_verdict(power: dict[str, dict[str, float | None]]) -> str:
    """A2's rule on the per-segment arrival power of views (i) and (ii), per encoder."""
    encoders = sorted(power)
    if not encoders:
        return "no encoder: no verdict"

    def value(name: str, rung: str) -> float:
        v = power[name].get(rung)
        return float(v) if v is not None else math.nan

    confirmed, refuted = True, True
    for name in encoders:
        level, attitude = value(name, "level"), value(name, "attitude")
        if not math.isfinite(attitude):
            return "undecided: view (ii) has no arrival power to read"
        bar = attitude >= ATTITUDE_POWER
        ratio = level <= 0.0 or (
            math.isfinite(level) and attitude >= ATTITUDE_RATIO * level - 1e-12
        )
        confirmed &= bar and ratio
        refuted &= attitude < ATTITUDE_REFUTE
    if confirmed:
        return "confirmed: attitude is the oracle's gap"
    if refuted:
        return "refuted: attitude is not the oracle's gap"
    return "partial: attitude accounts for part of the oracle's gap"


def flips_verdict(channels: dict[str, dict[str, dict[str, float | None]]]) -> str:
    """A4's rule: per encoder and small perturbation, the 95th percentiles over poses of the
    full change and of the range-swapped frame's change, in ``tau``."""
    hits = []
    for name, by_label in sorted(channels.items()):
        for label in SMALL_CHANNEL:
            row = by_label.get(label) or {}
            full, depth = row.get("full_p95"), row.get("range_p95")
            if full is None or depth is None:
                continue
            if full >= FLIP_TAU and depth > FLIP_SHARE * full:
                hits.append(f"{name} at {label} ({full:.2f} tau, range alone {depth:.2f})")
    if hits:
        return "silhouette flips matter: " + "; ".join(hits) + " -> measure supersampled depth next"
    return "silhouette flips do not matter at these perturbations: G11 stands"


def supersample_verdict(supersampled: dict[str, dict[str, dict[str, float | None]]]) -> str:
    """A5's rule (D7): per encoder and small perturbation, the 95th percentile over poses of the
    full change with supersampled depth, in ``tau``; every one must stay below the bar."""
    above, missing = [], []
    for name, by_label in sorted(supersampled.items()):
        for label in SMALL_CHANNEL:
            full = (by_label.get(label) or {}).get("full_p95")
            if full is None or not math.isfinite(float(full)):
                missing.append(f"{name} at {label}")
            elif not float(full) < SUPERSAMPLE_TAU:
                above.append(f"{name} at {label} ({float(full):.3f} tau)")
    if not supersampled or missing:
        return "undecided: no supersampled change for " + (", ".join(missing) or "any encoder")
    if above:
        return (
            f"G11 stands: with supersampled depth the change stays at {SUPERSAMPLE_TAU:g} tau or "
            "more for " + "; ".join(above)
        )
    return (
        f"supersampled depth keeps every 1 mm and 0.05 deg change below {SUPERSAMPLE_TAU:g} tau "
        "for both encoders: a candidate for run 6 (phase E)"
    )


def retrieval_verdict(
    power: dict[str, float | None],
    swapped: dict[str, float | None],
    own_share: dict[str, float | None],
) -> str:
    """E1's rule (D10), per encoder: view (vii)'s per-segment arrival power (the mean over its
    donor slots), the swapped control's, and the share of segments whose own-donor view lies
    within ``RETRIEVAL_OWN_TAU`` of view (iv). No verdict unless both controls hold; then a
    retrieval arm for run 6 if every encoder reaches the bar, none if every one stays below the
    refutation, otherwise (vii) is read with (iv) and (v) beside it."""
    names = sorted(power)
    missing = sorted(
        name
        for name in names
        if power[name] is None or swapped.get(name) is None or own_share.get(name) is None
    )
    if not names or missing:
        return "undecided: no view (vii), swapped control or own-donor control for " + (
            ", ".join(missing) or "any encoder"
        )
    share = {name: float(own_share[name] or 0.0) for name in names}
    if any(v < RETRIEVAL_OWN_SHARE for v in share.values()):
        text = ", ".join(f"{name} {v:.2f}" for name, v in share.items())
        return (
            f"no verdict: the own-donor control does not give view (iv) back (share of segments "
            f"within {RETRIEVAL_OWN_TAU:g} tau: {text}; needs {RETRIEVAL_OWN_SHARE:g})"
        )
    swap = {name: float(swapped[name] or 0.0) for name in names}
    if any(v >= RETRIEVAL_REFUTE for v in swap.values()):
        text = ", ".join(f"{name} {v:.3f}" for name, v in swap.items())
        return (
            f"no verdict: another segment's retrieved goals pass this segment's arrivals too "
            f"(swapped control per segment {text}, at or above {RETRIEVAL_REFUTE:g}), so view "
            "(vii)'s power would not show the place"
        )
    values = {name: float(power[name] or 0.0) for name in names}
    text = ", ".join(f"{name} {v:.3f}" for name, v in values.items())
    if all(v >= RETRIEVAL_POWER for v in values.values()):
        return (
            f"a retrieval arm goes into run 6 (D10 (b)): view (vii) reaches "
            f"{RETRIEVAL_POWER:g} per segment for both encoders ({text})"
        )
    if all(v < RETRIEVAL_REFUTE for v in values.values()):
        return (
            f"no retrieval arm in run 6: view (vii) stays below {RETRIEVAL_REFUTE:g} per segment "
            f"for both encoders ({text})"
        )
    return (
        f"partial: view (vii) per segment {text}, between {RETRIEVAL_REFUTE:g} and "
        f"{RETRIEVAL_POWER:g} for both or across them; read with (iv) and (v) beside it (phase E)"
    )


def sign_verdict(recorded: Sequence[float], mirrored: Sequence[float]) -> str:
    """The sign check of one channel: ``recorded[i]`` and ``mirrored[i]`` are the differences of
    tilted frame ``i`` from the render with its recorded attitude and with pitch and roll
    negated. ``level`` if the two renders never differ (the renderer ignores pitch and roll),
    ``pass`` if the recorded attitude is closer in at least ``SIGN_SHARE`` of the frames where
    they differ (at least ``SIGN_MIN_FRAMES``), else ``fail``."""
    r = np.asarray(recorded, dtype=np.float64)
    m = np.asarray(mirrored, dtype=np.float64)
    differ = np.abs(r - m) > 1e-7
    if not differ.any():
        return "level"
    if differ.sum() < SIGN_MIN_FRAMES:
        return "fail"
    closer = (r < m) & differ
    return "pass" if closer.sum() >= SIGN_SHARE * differ.sum() else "fail"


# -- encoders -------------------------------------------------------------------------------
def encode_views(models: SubcorticalModels, views: npt.NDArray[Any], *, batch: int = 64) -> F32:
    """Latents ``(N, d)`` float32 of frames ``(N, B_v, 4, H, W)``: recorded ``uint8`` frames are
    divided by 255 on the models' device (training's ``Batch.to``), float frames must already lie
    in ``[0, 1]`` (the fast loop's and the oracle's)."""
    array = np.asarray(views)
    if array.dtype != np.uint8:
        lo, hi = float(np.min(array, initial=0.0)), float(np.max(array, initial=0.0))
        if lo < -1e-6 or hi > 1.0 + 1e-6:
            raise ValueError(f"float frames must lie in [0, 1], not [{lo:.3f}, {hi:.3f}]")
    parts = []
    with torch.no_grad():
        for start in range(0, array.shape[0], batch):
            chunk = np.ascontiguousarray(array[start : start + batch])
            tensor = to_models(models, chunk)
            if chunk.dtype == np.uint8:
                tensor = tensor.div_(255.0)
            z, _ = models.encode(tensor)
            parts.append(z.float().cpu().numpy())
    if not parts:
        return np.zeros((0, models.spec.d_latent), dtype=np.float32)
    out: F32 = np.concatenate(parts).astype(np.float32)
    return out


def load_encoder(checkpoint: Path, placement: InferencePlacement) -> tuple[SubcorticalModels, str]:
    """A stage-2 checkpoint as full-size models, or tiny ones (dry runs), placed as asked."""
    payload: dict[str, Any] = torch.load(checkpoint, map_location="cpu", weights_only=True)
    stack = StackConfig()
    spec = stack.spec()
    errors = []
    for size, model_cfg in (("full size", stack.model), ("tiny", ModelConfig(**TINY_MODEL))):
        try:
            models = SubcorticalModels(spec, model_cfg.with_routing(checkpoint_routing(payload)))
            models.load_checkpoint(payload)
        except (RuntimeError, ValueError) as exc:
            errors.append(f"{size}: {str(exc).splitlines()[0][:120]}")
            continue
        return place_models(models.eval(), placement), size
    raise RuntimeError(f"{checkpoint}: loads neither as full size nor tiny ({'; '.join(errors)})")


def _distance(a: npt.NDArray[Any], b: npt.NDArray[Any]) -> F64:
    """Row-wise Euclidean distances in float64."""
    out: F64 = np.linalg.norm(
        np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64), axis=-1
    )
    return out


# -- the probe camera -------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class VehicleFrame:
    """One frame of the vehicle's own camera with Gazebo's true pose at its simulation time."""

    views: F32
    sim_us: int
    position_m: F64  #: ``base_link`` in the stack's frame
    attitude: F64  #: ``(w, x, y, z)``, FLU in ENU


class ProbeSession:
    """One simulator with the vehicle on the ground, never armed, and a camera client: its own
    frames with Gazebo's true pose, the probe camera on request, and worlds swapped in.

    No MAVLink link is opened, so PX4 (where the simulator starts one) is never engaged.

    Args:
        spec: the stack's interface (view shape).
        plant: the simulator (``simulator``, ``instance``, PX4 and Gazebo's paths).
        worlds: where scenarios' Gazebo worlds come from.
        camera: the vehicle's camera (the generated worlds').
    """

    def __init__(
        self,
        spec: InterfaceSpec,
        plant: GazeboPlantConfig,
        worlds: WorldCache,
        *,
        camera: GazeboCamera | None = None,
    ) -> None:
        self.spec = spec
        self.plant = plant
        self.worlds = worlds
        self.camera = camera if camera is not None else GazeboCamera()
        self.simulator = make_simulator(plant, 0)
        self.clock = SystemMonotonicClock()
        self.renders = 0
        self.swaps = 0
        self._receiver: GazeboCameraReceiver | None = None
        self._perception: GazeboPerception | None = None
        self._shown: int | None = None

    @property
    def receiver(self) -> GazeboCameraReceiver:
        if self._receiver is None:
            raise RuntimeError("the probe session is not open")
        return self._receiver

    def open(self, first: Scenario) -> None:
        """Start the simulator in ``first``'s open world and connect the camera client."""
        cam = self.camera
        self.simulator.start(self.worlds.base(first))
        try:
            cfg = PerceptionConfig(
                source="gazebo",
                renderer=GAZEBO_RENDERER,
                obstacles_xy=(),
                fov_rad=cam.hfov_rad,
                depth_range_m=cam.depth_far_m,
                shield_points="known",  # nothing flies: no shadow, no shield
            )
            self._perception = GazeboPerception(self.spec, cfg)
            _, height, width = self.spec.obs_shape
            pinhole = PinholeCamera(width, height, cam.hfov_rad, cam.near_m, cam.depth_far_m)
            self._receiver = GazeboCameraReceiver(
                self.simulator.camera_socket,
                self._perception,
                clock=self.clock,
                camera=pinhole,
                n_views=self.spec.n_views,
                name="study-camera",
            )
            self._receiver.start()
            if not self._receiver.wait_for_frames(1, 120.0):
                raise RuntimeError(f"no camera frames on {self.simulator.camera_socket}")
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self._receiver is not None:
            self._receiver.stop()
            self._receiver = None
        self.simulator.stop()
        self._shown = None

    def show(self, scenario: Scenario) -> None:
        """Swap ``scenario``'s scenery in (its cylinders, textures and sun) and wait for the
        frames a mission waits for after a swap."""
        if self._shown == scenario.seed:
            return
        receiver = self.receiver
        world = self.worlds.world(scenario)
        receiver.request("swap_scenery", timeout_s=30.0, remove="scenery", sdf_filename=None)
        reply = receiver.request(
            "swap_scenery",
            timeout_s=30.0,
            remove=None,
            name="scenery",
            sdf_filename=str((world / "models" / "brain_vpa_scenery" / "model.sdf").resolve()),
            scene=gazebo_scene(scenario).to_json(),
        )
        if not reply.get("ok"):
            raise RuntimeError(f"swap_scenery for world {scenario.seed}: {reply}")
        frames = receiver.counts["frames_published"]
        receiver.wait_for_frames(frames + self.plant.frames_after_swap, 20.0)
        self._shown = scenario.seed
        self.swaps += 1

    def render(
        self,
        position_m: npt.ArrayLike,
        q: npt.ArrayLike,
        *,
        attempts: int = 2,
        quantized: bool = True,
    ) -> F32:
        """The probe's views at a pose of the stack's frame, quantised to 8-bit levels (with
        ``quantized=False`` as the camera client delivers them, for A5's averages)."""
        fields = probe_fields(position_m, q)
        error: dict[str, Any] = {}
        for _ in range(attempts):
            reply = self.receiver.request("render_probe", timeout_s=20.0, **fields)
            frame = reply.get("frame")
            if reply.get("ok") and frame is not None:
                self.renders += 1
                if not quantized:
                    raw: F32 = np.asarray(frame.views, dtype=np.float32)
                    return raw
                return quantize(frame.views)
            error = reply
        raise RuntimeError(f"render_probe failed: {error.get('error', error)}")

    def vehicle_frames(self, count: int, *, spacing_s: float = 0.2) -> list[VehicleFrame]:
        """``count`` of the vehicle's own frames, ``spacing_s`` apart, each with the true pose
        nearest its simulation time."""
        assert self._perception is not None
        receiver = self.receiver
        out: list[VehicleFrame] = []
        last_seq: int | None = None
        deadline = time.monotonic() + 30.0 + count * spacing_s * 4
        while len(out) < count and time.monotonic() < deadline:
            time.sleep(spacing_s if out else 0.05)
            frame = self._perception.frames.read()
            if frame is None or frame.seq == last_seq:
                continue
            truth = [t for t in list(receiver.truth) if t is not None]
            if not truth:
                continue
            nearest = min(truth, key=lambda t: abs(int(t[0]) - int(frame.sim_us)))
            base, _ = truth_in_stack(nearest[1], nearest[2])
            out.append(
                VehicleFrame(
                    views=quantize(frame.views),
                    sim_us=int(frame.sim_us),
                    position_m=np.asarray(base, dtype=np.float64),
                    attitude=_unit(nearest[2]),
                )
            )
            last_seq = frame.seq
        if len(out) < count:
            raise RuntimeError(f"{len(out)} of {count} vehicle frames in time")
        return out


# -- the study ---------------------------------------------------------------------------------
def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(data, indent=1, default=_json_default) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _write_npz(path: Path, **arrays: npt.NDArray[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp.npz")
    with temporary.open("wb") as handle:
        np.savez(handle, **arrays)  # type: ignore[arg-type]
    os.replace(temporary, path)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON: {type(value).__name__}")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass
class Episode:
    """One held-out episode's recorded arrays (``views`` loaded on demand)."""

    index: int
    path: Path
    scenario: Scenario
    pose: F64
    waypoint: F64
    milestone: I64
    state: F32
    t_s: F64
    plant: str
    _views: U8 | None = field(default=None, repr=False)

    @property
    def n(self) -> int:
        return int(self.pose.shape[0])

    def views(self) -> U8:
        if self._views is None:
            with np.load(self.path) as z:
                self._views = np.asarray(z["views"], dtype=np.uint8)
        return self._views

    def release(self) -> None:
        self._views = None

    def attitude(self, i: int) -> F64:
        return _unit(self.state[i, 4:8])


def load_episode(index: int, path: Path) -> Episode:
    """A shard of ``brain-vpa-collect`` with its sidecar (the world: ``scenario``)."""
    side = _read_json(path.with_suffix(".json"))
    with np.load(path) as z:
        names = set(z.files)

        def field_of(name: str, legacy: str) -> npt.NDArray[Any]:
            return np.asarray(z[name if name in names else legacy])

        pose = field_of("pose", "x_pose").astype(np.float64)
        waypoint = field_of("waypoint", "x_waypoint").astype(np.float64)
        milestone = np.asarray(z["milestone"], dtype=np.int64)
        state = np.asarray(z["state"], dtype=np.float32)
        if "x_t_cap_us" in names:
            t_us = np.asarray(z["x_t_cap_us"], dtype=np.int64)
            t_s = (t_us - int(t_us[0])) / 1e6
        else:
            t_s = np.arange(pose.shape[0], dtype=np.float64) * 0.02
    return Episode(
        index=index,
        path=path,
        scenario=Scenario.from_json(side["scenario"]),
        pose=pose,
        waypoint=waypoint,
        milestone=milestone,
        state=state,
        t_s=np.asarray(t_s, dtype=np.float64),
        plant=str(side.get("plant", "px4_gazebo")),
    )


def build_segments(
    episodes: Sequence[Episode], yaw_rad: float | None
) -> tuple[SegmentSet, list[dict[str, Any]]]:
    """The kept segments of ``episodes`` (phase 0's: the goal frame passes the pose test), and a
    per-episode list of them ``{"episode", "segments": [(start, stop, goal), ...]}``."""
    ep, seg, idx, off, arr, exc = [], [], [], [], [], []
    goals: list[tuple[int, int]] = []
    blocked: list[bool] = []
    final: list[bool] = []
    layout = []
    for e in episodes:
        kept = []
        segments = episode_segments(e.milestone, e.waypoint)
        for k, (a, b, g) in enumerate(segments):
            if not bool(pose_test(e.pose[g][None], e.waypoint[g][None], yaw_rad=yaw_rad)[0]):
                continue
            rows = np.arange(a, b)
            before = e.t_s[g] - e.t_s[rows]
            ep.append(np.full(rows.shape[0], e.index))
            seg.append(np.full(rows.shape[0], len(goals)))
            idx.append(rows)
            off.append(np.hypot(*(e.pose[rows, :2] - e.waypoint[rows, :2]).T))
            arr.append(pose_test(e.pose[rows], e.waypoint[rows], yaw_rad=yaw_rad))
            exc.append(before < AWAY_S)
            goals.append((e.index, g))
            blocked.append(bool(e.scenario.blocked))
            final.append(k == len(segments) - 1)
            kept.append((int(a), int(b), int(g)))
        layout.append({"episode": e.index, "segments": kept})
    if not goals:
        empty_i = np.zeros(0, dtype=np.int64)
        empty_b = np.zeros(0, dtype=np.bool_)
        return SegmentSet(
            empty_i, empty_i, empty_i, np.zeros(0), empty_b, empty_b, (), (), ()
        ), layout
    return (
        SegmentSet(
            episode=np.concatenate(ep).astype(np.int64),
            segment=np.concatenate(seg).astype(np.int64),
            index=np.concatenate(idx).astype(np.int64),
            offset=np.concatenate(off).astype(np.float64),
            arrived=np.concatenate(arr).astype(np.bool_),
            excluded=np.concatenate(exc).astype(np.bool_),
            goal=tuple(goals),
            blocked=tuple(blocked),
            final=tuple(final),
        ),
        layout,
    )


class Study:
    """The stages' shared state: the settings, the data, the encoders and the simulator."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.out: Path = args.out
        self.out.mkdir(parents=True, exist_ok=True)
        self.spec = StackConfig().spec()
        self.n_dw = int(StackConfig().fast.n_dw)
        self.placement = InferencePlacement(device=args.device, precision="fp32")
        self.rng = np.random.default_rng([int(args.seed), 20261225])
        self._episodes: list[Episode] | None = None
        self._models: dict[str, SubcorticalModels] | None = None
        self._session: ProbeSession | None = None
        self.yaw_rad: float | None = None

    # -- what the stages read ---------------------------------------------------------------
    def say(self, text: str) -> None:
        """Print a line and append it to ``study.log`` at once, so that a start stopped mid-way
        (the operator's block kills it) keeps its lines and a resume adds to them."""
        print(text, flush=True)
        with (self.out / "study.log").open("a", encoding="utf-8") as log:
            log.write(text + "\n")

    def episodes(self) -> list[Episode]:
        if self._episodes is None:
            paths = sorted((self.args.run5 / "data" / "cal").glob("*.npz"))
            if self.args.max_episodes:
                paths = paths[: self.args.max_episodes]
            if not paths:
                raise SystemExit(f"no held-out episodes under {self.args.run5 / 'data' / 'cal'}")
            self._episodes = [load_episode(i, p) for i, p in enumerate(paths)]
            plant = self._episodes[0].plant
            carries_yaw = any(
                float(np.nanmax(np.abs(e.waypoint[:, 3]), initial=0.0)) > 1e-6
                for e in self._episodes
            )
            self.yaw_rad = pose_yaw_rad(plant) if carries_yaw else None
        return self._episodes

    def models(self) -> dict[str, SubcorticalModels]:
        if self._models is None:
            self._models = {}
            for name in ("it0", "it1"):
                directory = self.args.run5 / "runs" / name / "stage2"
                checkpoint = directory / "best.pt"
                if not checkpoint.is_file() or not checkpoint.stat().st_size:
                    checkpoint = directory / "models.pt"
                if not checkpoint.is_file():
                    self.say(f"encoder {name}: no checkpoint under {directory}; skipped")
                    continue
                models, size = load_encoder(checkpoint, self.placement)
                if models.renderer not in (None, GAZEBO_RENDERER):
                    raise SystemExit(
                        f"{checkpoint} was trained on renderer {models.renderer}, not Gazebo's"
                    )
                self._models[name] = models
                self.say(f"encoder {name}: {checkpoint} ({size}, {self.placement.device})")
            if not self._models:
                raise SystemExit("no encoder of run 5 found")
        return self._models

    def session(self) -> ProbeSession:
        if self._session is None:
            plant = GazeboPlantConfig(
                simulator=self.args.simulator,
                instance=self.args.sim_instance,
                px4=self.args.px4,
                sim_dir=self.args.sim_dir,
                gz_python=self.args.gz_python,
                worlds=str(self.args.worlds),
            )
            px4 = None if plant.simulator == "fake" else plant.px4_dir()
            session = ProbeSession(self.spec, plant, WorldCache(plant.worlds_dir(), px4))
            started = time.monotonic()
            session.open(self.episodes()[0].scenario)
            self.say(
                f"simulator {plant.simulator} instance {plant.instance} up in "
                f"{time.monotonic() - started:.0f} s (vehicle on the ground, never armed)"
            )
            self._session = session
        return self._session

    def close(self) -> None:
        if self._session is not None:
            session, self._session = self._session, None
            self.say(
                f"simulator stopped ({session.renders} probe renders, {session.swaps} worlds shown)"
            )
            session.close()

    def tau(self) -> dict[str, float]:
        """Each encoder's unit: the own-frame ``tau`` of the encode stage."""
        data = _read_json(self.out / "encode" / "tau.json")
        return {name: float(rec["unit"]) for name, rec in data["encoders"].items()}

    def encode(self, views: npt.NDArray[Any]) -> dict[str, F32]:
        batch = 128 if self.placement.device.startswith("cuda") else 32
        return {name: encode_views(m, views, batch=batch) for name, m in self.models().items()}


# -- stage: encode ----------------------------------------------------------------------------
def _training_goal_frames(
    paths: Iterable[Path], yaw_rad: float | None
) -> tuple[int, list[tuple[str, int, F64, F64, F64]]]:
    """The goal frames of training episodes that pass the pose test (``data/dagger``'s hindsight
    milestones): the number of episodes read and, per frame, ``(shard stem, frame, pose,
    waypoint, attitude quaternion)``. View (iii)'s and E1's pool."""
    frames: list[tuple[str, int, F64, F64, F64]] = []
    episodes = 0
    for path in paths:
        try:
            with np.load(path) as z:
                names = set(z.files)
                pose = np.asarray(z["pose" if "pose" in names else "x_pose"], dtype=np.float64)
                waypoint = np.asarray(
                    z["waypoint" if "waypoint" in names else "x_waypoint"], dtype=np.float64
                )
                milestone = np.asarray(z["milestone"], dtype=np.int64)
                state = np.asarray(z["state"], dtype=np.float64)
        except (OSError, KeyError, ValueError):
            continue
        episodes += 1
        for _, _, g in episode_segments(milestone, waypoint):
            if bool(pose_test(pose[g][None], waypoint[g][None], yaw_rad=yaw_rad)[0]):
                frames.append((path.stem, int(g), pose[g], waypoint[g], state[g, 4:8]))
    return episodes, frames


def nominal_attitude(paths: Iterable[Path], yaw_rad: float | None) -> dict[str, Any]:
    """View (iii)'s attitude: the median nose-up pitch and roll [deg] over the goal frames of the
    training episodes that pass the pose test (``data/dagger``'s hindsight milestones)."""
    episodes, frames = _training_goal_frames(paths, yaw_rad)
    pitches, rolls = [], []
    for *_, q in frames:
        _, nose_up, roll = euler_from_quat(q)
        pitches.append(nose_up)
        rolls.append(roll)
    if not pitches:
        return {"nose_up_deg": 0.0, "roll_deg": 0.0, "goal_frames": 0, "episodes": episodes}
    return {
        "nose_up_deg": float(np.median(pitches)),
        "roll_deg": float(np.median(rolls)),
        "goal_frames": len(pitches),
        "episodes": episodes,
        "nose_up_p10_p90_deg": [float(np.quantile(pitches, 0.1)), float(np.quantile(pitches, 0.9))],
    }


def donor_pool(paths: Iterable[Path], yaw_rad: float | None) -> list[Donor]:
    """E1's donors: view (iii)'s goal frames (:func:`nominal_attitude`), each as it stood to its
    own waypoint."""
    _, frames = _training_goal_frames(paths, yaw_rad)
    return [
        donor_of(pose, waypoint, q, source=stem, frame=g) for stem, g, pose, waypoint, q in frames
    ]


def stage_encode(study: Study) -> None:
    """Every held-out decision's latent per encoder, the kept segments, each encoder's own-frame
    ``tau`` (the unit) and view (iii)'s nominal attitude."""
    target = study.out / "encode"
    if (target / "tau.json").is_file():
        study.say("encode: done")
        return
    episodes = study.episodes()
    sets, layout = build_segments(episodes, study.yaw_rad)
    study.say(
        f"encode: {len(episodes)} held-out episodes, {sets.n_segments} kept segments "
        f"(the goal frame passes the pose test"
        + (f", yaw within {math.degrees(study.yaw_rad):.0f} deg" if study.yaw_rad else "")
        + ")"
    )
    latents: dict[str, npt.NDArray[Any]] = {}
    started = time.monotonic()
    for e in episodes:
        for name, z in study.encode(e.views()).items():
            latents[f"{name}/ep{e.index}"] = z
        e.release()
    _write_npz(target / "latents.npz", **latents)
    study.say(
        f"encode: {sum(e.n for e in episodes)} frames encoded in {time.monotonic() - started:.0f} s"
    )
    tau: dict[str, Any] = {}
    for name in study.models():
        by_episode = {e.index: latents[f"{name}/ep{e.index}"] for e in episodes}
        scores = np.empty(sets.index.shape[0], dtype=np.float64)
        for k, (ei, g) in enumerate(sets.goal):
            rows = np.flatnonzero(sets.segment == k)
            frames = sets.index[rows]
            query = by_episode[ei][frames].astype(study.spec.latent_dtype).astype(np.float64)
            scores[rows] = _distance(query, by_episode[ei][g][None, :])
        rec = certify(scores, sets, n_dw=study.n_dw, yaw_rad=study.yaw_rad)
        oracle = study.args.run5 / "runs" / name / "calibration-oracle" / "summary.json"
        oracle_tau = None
        if oracle.is_file():
            oracle_tau = (_read_json(oracle).get("gate") or {}).get("tau")
        unit = rec["tau"] if rec["tau"] is not None and math.isfinite(rec["tau"]) else oracle_tau
        if unit is None:
            raise SystemExit(f"{name}: no tau to measure in (own-frame certification failed)")
        rec.update(
            unit=float(unit),
            unit_source="own frame" if unit == rec["tau"] else "oracle calibration",
            oracle_tau=oracle_tau,
        )
        tau[name] = rec
        study.say(
            f"encode: {name}: own-frame tau {rec['tau']} (the unit), arrival power "
            f"{_f(rec['power_decision'], '.3f')} per decision, {_f(rec['power_segment'], '.3f')} "
            f"per segment ({rec['arrival_segments']} segments), AUROC {_f(rec['auroc'], '.3f')}; "
            f"oracle calibration's tau {oracle_tau}"
        )
    training = sorted((study.args.run5 / "data" / "dagger").glob("*.npz"))
    nominal = nominal_attitude(training, study.yaw_rad)
    study.say(
        f"encode: view (iii)'s nominal attitude from {nominal['goal_frames']} goal frames of "
        f"{nominal['episodes']} training episodes: nose up {nominal['nose_up_deg']:+.2f} deg, "
        f"roll {nominal['roll_deg']:+.2f} deg"
    )
    _write_json(
        target / "tau.json",
        {
            "encoders": tau,
            "layout": layout,
            "episodes": [
                {"index": e.index, "path": str(e.path), "seed": e.scenario.seed, "frames": e.n}
                for e in episodes
            ],
            "yaw_tolerance_deg": None if study.yaw_rad is None else math.degrees(study.yaw_rad),
            "n_dw": study.n_dw,
            "nominal": nominal,
        },
    )


def _f(value: Any, spec: str = ".3g") -> str:
    if value is None:
        return "-"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    return format(v, spec) if math.isfinite(v) else "-"


# -- stage: fidelity (A1) ---------------------------------------------------------------------
def choose_fidelity_worlds(
    episodes: Sequence[Episode], per_side: int
) -> list[tuple[Scenario, str, float]]:
    """``per_side`` worlds with the sun ahead of the vehicle at its spawn and ``per_side`` with it
    behind, by seed, from the held-out episodes' worlds."""
    seen: dict[int, Scenario] = {}
    for e in episodes:
        seen.setdefault(e.scenario.seed, e.scenario)
    ahead: list[tuple[Scenario, str, float]] = []
    behind: list[tuple[Scenario, str, float]] = []
    for seed in sorted(seen):
        scenario = seen[seed]
        rel = sun_relative_deg(seed, scenario.start_yaw_rad)
        if abs(rel) <= SUN_AHEAD_DEG and len(ahead) < per_side:
            ahead.append((scenario, "ahead", rel))
        elif abs(rel) >= SUN_BEHIND_DEG and len(behind) < per_side:
            behind.append((scenario, "behind", rel))
    return ahead + behind


def stage_fidelity(study: Study) -> None:
    """A1: the resting vehicle's own frames against the probe at Gazebo's true pose."""
    target = study.out / "fidelity"
    worlds = choose_fidelity_worlds(study.episodes(), study.args.fidelity_worlds)
    tau = study.tau()
    for scenario, sun, rel in worlds:
        path = target / f"world-{scenario.seed}.json"
        if path.is_file():
            continue
        session = study.session()
        session.show(scenario)
        frames = session.vehicle_frames(study.args.fidelity_frames)
        probes = [session.render(f.position_m, f.attitude) for f in frames]
        repeats = [
            session.render(frames[0].position_m, frames[0].attitude)
            for _ in range(study.args.fidelity_repeats)
        ]
        pairs = [pixel_difference(f.views, p) for f, p in zip(frames, probes, strict=True)]
        twice = [pixel_difference(probes[0], r) for r in repeats]
        still = [pixel_difference(a.views, b.views) for a, b in itertools.pairwise(frames)]
        vehicle = np.stack([f.views for f in frames])
        probe = np.stack(probes)
        latent_max: dict[str, float] = {}
        for name, models in study.models().items():
            zv, zp = encode_views(models, vehicle), encode_views(models, probe)
            latent_max[name] = float(_distance(zv, zp).max() / tau[name])
        floor = {
            channel: max(
                max((t[f"{channel}_p99"] for t in twice), default=0.0),
                float(np.median([s[f"{channel}_p99"] for s in still])) if still else 0.0,
                PIXEL_LEVEL,
            )
            for channel in ("colour", "range")
        }
        record = {
            "seed": scenario.seed,
            "sun": sun,
            "sun_relative_deg": rel,
            "sun_elevation_deg": math.degrees(SUN_ELEVATION_RAD),
            "frames": len(frames),
            "pairs": {k: float(np.median([p[k] for p in pairs])) for k in pairs[0]},
            "pairs_max": {k: float(np.max([p[k] for p in pairs])) for k in pairs[0]},
            "probe_twice_max": {k: float(np.max([t[k] for t in twice])) for k in twice[0]}
            if twice
            else {},
            "vehicle_still_median": {k: float(np.median([s[k] for s in still])) for k in still[0]}
            if still
            else {},
            "floor": floor,
            "latent_max_tau": latent_max,
            "truth": {
                "position_m": frames[0].position_m.tolist(),
                "attitude_deg": list(euler_from_quat(frames[0].attitude)[1:]),
            },
        }
        diff = np.abs(frames[0].views - probes[0]) * 4.0
        (target / f"world-{scenario.seed}.png").parent.mkdir(parents=True, exist_ok=True)
        (target / f"world-{scenario.seed}.png").write_bytes(
            png_bytes(_sheet([[frames[0].views, probes[0], np.clip(diff, 0.0, 1.0)]]))
        )
        _write_json(path, record)
        medians = record["pairs"]
        assert isinstance(medians, dict)
        study.say(
            f"fidelity: world {scenario.seed} (sun {sun}, {rel:+.0f} deg): pixel p99 colour "
            f"{medians['colour_p99']:.4f}, range {medians['range_p99']:.4f} "
            f"(bottom quarter {medians['colour_p99_bottom']:.4f}, "
            f"{medians['range_p99_bottom']:.4f}); floor {floor['colour']:.4f}, "
            f"{floor['range']:.4f}; latent at most "
            + ", ".join(f"{k} {v:.3f} tau" for k, v in latent_max.items())
        )
    if not worlds:
        study.say("fidelity: no world with the sun ahead or behind among the held-out worlds")


# -- stage: replay (A2) -----------------------------------------------------------------------
def _ab_frames(
    e: Episode, a: int, b: int, g: int, yaw_rad: float | None, per_class: int
) -> list[tuple[int, str]]:
    """The frames of a segment that (a) and (b) render: the goal frame, up to ``per_class``
    arrival decisions ``AWAY_S`` or more before it and up to ``per_class`` frames beyond 1 m,
    evenly spaced."""
    rows = np.arange(a, b)
    before = e.t_s[g] - e.t_s[rows]
    arrived = pose_test(e.pose[rows], e.waypoint[rows], yaw_rad=yaw_rad) & (before >= AWAY_S)
    offset = np.hypot(*(e.pose[rows, :2] - e.waypoint[rows, :2]).T)
    out = [(g, "goal")]
    for flags, label in ((arrived, "arrival"), ((offset > 1.0) & (before >= AWAY_S), "beyond 1 m")):
        candidates = rows[flags]
        if candidates.size:
            pick = np.unique(
                np.linspace(0, candidates.size - 1, min(per_class, candidates.size))
                .round()
                .astype(int)
            )
            out += [(int(candidates[i]), label) for i in pick]
    return out


def _tilt_deg(q: npt.ArrayLike) -> float:
    _, nose_up, roll = euler_from_quat(q)
    return math.hypot(nose_up, roll)


def sign_check(study: Study) -> dict[str, Any]:
    """The recorded attitude against its mirror at tilted arrival frames (module docstring)."""
    path = study.out / "replay" / "sign_check.json"
    if path.is_file():
        result: dict[str, Any] = _read_json(path)
        return result
    session = study.session()
    recorded: dict[str, list[float]] = {"colour": [], "range": []}
    mirrored: dict[str, list[float]] = {"colour": [], "range": []}
    frames: list[dict[str, float]] = []
    for e in study.episodes():
        if len(frames) >= study.args.sign_frames:
            break
        arrived = pose_test(e.pose, e.waypoint, yaw_rad=study.yaw_rad)
        tilted = [
            i for i in np.flatnonzero(arrived) if _tilt_deg(e.attitude(int(i))) >= SIGN_TILT_DEG
        ]
        if not tilted:
            continue
        session.show(e.scenario)
        views = e.views()
        pick = np.unique(np.linspace(0, len(tilted) - 1, min(4, len(tilted))).round().astype(int))
        for j in pick:
            i = int(tilted[j])
            truth = views[i].astype(np.float32) / 255.0
            q = e.attitude(i)
            good = session.render(e.pose[i, :3], q)
            bad = session.render(e.pose[i, :3], mirror_quat(q))
            for channel, sl in (("colour", slice(0, 3)), ("range", slice(3, 4))):
                recorded[channel].append(float(np.abs(truth[:, sl] - good[:, sl]).mean()))
                mirrored[channel].append(float(np.abs(truth[:, sl] - bad[:, sl]).mean()))
            _, nose_up, roll = euler_from_quat(q)
            frames.append(
                {"episode": e.index, "frame": i, "nose_up_deg": nose_up, "roll_deg": roll}
            )
        e.release()
    verdicts = {c: sign_verdict(recorded[c], mirrored[c]) for c in recorded}
    result = {
        "frames": frames,
        "recorded": recorded,
        "mirrored": mirrored,
        "verdict": verdicts,
    }
    _write_json(path, result)
    return result


def stage_replay(study: Study) -> None:
    """A2: the sign check, then per episode the goal views (i)-(iv) of its kept segments and the
    renders (a) and (b) at its selected frames."""
    target = study.out / "replay"
    check = sign_check(study)
    study.say(
        "replay: sign check on "
        f"{len(check['frames'])} tilted arrival frames: colour {check['verdict']['colour']}, "
        f"range {check['verdict']['range']} (recorded attitude closer than pitch and roll negated)"
    )
    verdicts = check["verdict"]
    if "fail" in verdicts.values() or not check["frames"]:
        raise SystemExit(
            "replay: the sign check failed: the probe's attitude convention is not the recorded "
            "one (or no tilted frame was found); nothing else is rendered"
        )
    if verdicts["colour"] == "level" and not study.args.allow_level_colour:
        raise SystemExit(
            "replay: the probe's colour ignores pitch and roll (a level renderer): not Gazebo's "
            "camera; --allow-level-colour only for the fake simulator's dry runs"
        )
    data = _read_json(study.out / "encode" / "tau.json")
    nominal = data["nominal"]
    layout = {item["episode"]: item["segments"] for item in data["layout"]}
    latents = np.load(study.out / "encode" / "latents.npz")
    examples = 0
    for e in study.episodes():
        path = target / f"ep{e.index}.npz"
        segments = layout.get(e.index) or []
        if path.is_file() or not segments:
            continue
        session = study.session()
        session.show(e.scenario)
        views = e.views()
        goal_views: list[F32] = []
        ab_meta: list[tuple[int, int, str]] = []
        ab_views: list[F32] = []
        recorded_goal: list[int] = []
        for k, (a, b, g) in enumerate(segments):
            w = e.waypoint[g]
            q = e.attitude(g)
            _, nose_up, roll = euler_from_quat(q)
            goal_views += [
                session.render(w[:3], level_quat(float(w[3]))),
                session.render(w[:3], quat_from_euler(float(w[3]), nose_up, roll)),
                session.render(
                    w[:3], quat_from_euler(float(w[3]), nominal["nose_up_deg"], nominal["roll_deg"])
                ),
            ]
            goal_a = len(ab_views)  # the goal frame comes first: its (a) render is view (iv)
            recorded_goal.append(goal_a)
            for i, label in _ab_frames(e, a, b, g, study.yaw_rad, study.args.per_class):
                ab_meta.append((k, i, label))
                ab_views.append(session.render(e.pose[i, :3], e.attitude(i)))
                ab_views.append(session.render(e.pose[i, :3], level_quat(float(e.pose[i, 3]))))
            if examples < study.args.examples:
                own = views[g].astype(np.float32) / 255.0
                sheet = _sheet([[own, ab_views[goal_a], ab_views[goal_a + 1]], goal_views[-3:]])
                (target / f"example-ep{e.index}-seg{k}.png").parent.mkdir(
                    parents=True, exist_ok=True
                )
                (target / f"example-ep{e.index}-seg{k}.png").write_bytes(png_bytes(sheet))
                examples += 1
        goal_arr = np.stack(goal_views)
        ab_arr = np.stack(ab_views)
        arrays: dict[str, npt.NDArray[Any]] = {
            "segments": np.asarray(segments, dtype=np.int64).reshape(-1, 3),
            "ab_meta_segment": np.asarray([m[0] for m in ab_meta], dtype=np.int64),
            "ab_meta_frame": np.asarray([m[1] for m in ab_meta], dtype=np.int64),
            "ab_meta_class": np.asarray([m[2] for m in ab_meta]),
        }
        recorded_frames = (
            views[np.asarray([m[1] for m in ab_meta], dtype=np.int64)].astype(np.float32) / 255.0
        )
        pix = [
            pixel_difference(recorded_frames[j], ab_arr[2 * j + v])
            for j in range(len(ab_meta))
            for v in (0, 1)
        ]
        for key in pix[0]:
            arrays[f"ab_pixel_{key}"] = np.asarray([p[key] for p in pix], dtype=np.float64).reshape(
                -1, 2
            )
        for name, z_goal in study.encode(goal_arr).items():
            arrays[f"{name}/goals"] = z_goal.reshape(len(segments), 3, -1)
        for name, z_ab in study.encode(ab_arr).items():
            z_rec = latents[f"{name}/ep{e.index}"][arrays["ab_meta_frame"]]
            arrays[f"{name}/ab_distance"] = _distance(
                z_ab.reshape(len(ab_meta), 2, -1), z_rec[:, None, :]
            )
            arrays[f"{name}/recorded_goal"] = z_ab[np.asarray(recorded_goal, dtype=np.int64)]
        _write_npz(path, **arrays)
        e.release()
        study.say(
            f"replay: episode {e.index} (world {e.scenario.seed}): {len(segments)} segments, "
            f"{len(goal_views)} goal views, {len(ab_views)} renders (a)/(b); "
            f"{session.renders} renders so far"
        )


# -- stage: sensitivity (A3) and channels (A4) ----------------------------------------------------
def choose_poses(study: Study) -> list[tuple[int, int]]:
    """Up to ``--poses`` goal frames, one per episode, drawn with the study's seed, in episode
    order (``(episode, frame)``)."""
    data = _read_json(study.out / "encode" / "tau.json")
    per_episode = {
        item["episode"]: [s[2] for s in item["segments"]]
        for item in data["layout"]
        if item["segments"]
    }
    keys = sorted(per_episode)
    rng = np.random.default_rng([int(study.args.seed), 15])
    chosen = sorted(int(k) for k in rng.permutation(keys)[: study.args.poses])
    return [(k, int(per_episode[k][int(rng.integers(len(per_episode[k])))])) for k in chosen]


def stage_sensitivity(study: Study) -> None:
    """A3: per pose, the base render, the same pose again, and every perturbation."""
    target = study.out / "sensitivity"
    episodes = {e.index: e for e in study.episodes()}
    for k, (ei, g) in enumerate(choose_poses(study)):
        path = target / f"pose-{k}.npz"
        if path.is_file():
            continue
        e = episodes[ei]
        session = study.session()
        session.show(e.scenario)
        position, q = e.pose[g, :3], e.attitude(g)
        renders = [session.render(position, q), session.render(position, q)]
        labels = ["base", "same pose"]
        magnitudes = [0.0, 0.0]
        for family, values in PERTURBATIONS:
            for value in values:
                p, qq = perturbed(position, q, family, value)
                renders.append(session.render(p, qq))
                labels.append(family)
                magnitudes.append(value)
        stack = np.stack(renders)
        arrays: dict[str, npt.NDArray[Any]] = {
            "pose": np.asarray([ei, g], dtype=np.int64),
            "labels": np.asarray(labels),
            "magnitudes": np.asarray(magnitudes, dtype=np.float64),
        }
        pix = [pixel_difference(stack[0], stack[j]) for j in range(stack.shape[0])]
        for key in pix[0]:
            arrays[f"pixel_{key}"] = np.asarray([p[key] for p in pix], dtype=np.float64)
        for name, z in study.encode(stack).items():
            arrays[f"{name}/distance"] = _distance(z, z[0][None, :])
        _write_npz(path, **arrays)
        study.say(f"sensitivity: pose {k} (episode {ei}, frame {g}): {stack.shape[0]} renders")


def stage_channels(study: Study) -> None:
    """A4: per pose, the base and the small perturbations, and the two hybrids of each."""
    target = study.out / "channels"
    episodes = {e.index: e for e in study.episodes()}
    for k, (ei, g) in enumerate(choose_poses(study)):
        path = target / f"pose-{k}.npz"
        if path.is_file():
            continue
        e = episodes[ei]
        session = study.session()
        session.show(e.scenario)
        position, q = e.pose[g, :3], e.attitude(g)
        base = session.render(position, q)
        frames = [base]
        for _, family, value in CHANNEL_PERTURBATIONS:
            p, qq = perturbed(position, q, family, value)
            moved = session.render(p, qq)
            frames += [moved, hybrid(moved, base), hybrid(base, moved)]
        stack = np.stack(frames)
        arrays: dict[str, npt.NDArray[Any]] = {
            "pose": np.asarray([ei, g], dtype=np.int64),
            "labels": np.asarray([label for label, _, _ in CHANNEL_PERTURBATIONS]),
        }
        for name, z in study.encode(stack).items():
            d = _distance(z[1:], z[0][None, :]).reshape(len(CHANNEL_PERTURBATIONS), 3)
            arrays[f"{name}/full"], arrays[f"{name}/colour"], arrays[f"{name}/range"] = (
                d[:, 0],
                d[:, 1],
                d[:, 2],
            )
        _write_npz(path, **arrays)
        study.say(f"channels: pose {k} (episode {ei}, frame {g}): {stack.shape[0]} frames")


def _channel_stack(base: F32, moved: Sequence[F32]) -> npt.NDArray[np.float32]:
    """A4's frames of one pose: the base, then per perturbation the moved view and its two
    hybrids (the moved colour on the base's range, the base's colour on the moved range)."""
    frames = [base]
    for m in moved:
        frames += [m, hybrid(m, base), hybrid(base, m)]
    return np.stack(frames)


def stage_supersample(study: Study) -> None:
    """A5: A4's poses and perturbations, each view as rendered and with its range channel
    supersampled (:func:`supersample_range`), with A4's swaps for both."""
    target = study.out / "supersample"
    episodes = {e.index: e for e in study.episodes()}
    offsets = subpixel_offsets(int(study.args.supersample))
    for k, (ei, g) in enumerate(choose_poses(study)):
        path = target / f"pose-{k}.npz"
        if path.is_file():
            continue
        e = episodes[ei]
        session = study.session()
        session.show(e.scenario)
        focal = session.camera.focal_px
        position, q = e.pose[g, :3], e.attitude(g)
        point, smooth = supersample_range(session.render, position, q, offsets, focal)
        moved_point, moved_smooth = [], []
        for _, family, value in CHANNEL_PERTURBATIONS:
            p, qq = perturbed(position, q, family, value)
            mp, ms = supersample_range(session.render, p, qq, offsets, focal)
            moved_point.append(mp)
            moved_smooth.append(ms)
        arrays: dict[str, npt.NDArray[Any]] = {
            "pose": np.asarray([ei, g], dtype=np.int64),
            "labels": np.asarray([label for label, _, _ in CHANNEL_PERTURBATIONS]),
            "grid": np.asarray([offsets.shape[0]], dtype=np.int64),
        }
        for kind, base, moved in (("point", point, moved_point), ("smooth", smooth, moved_smooth)):
            pix = [pixel_difference(base, m) for m in moved]
            for key in ("range_mean", "range_p99", "colour_p99"):
                arrays[f"pixel_{kind}_{key}"] = np.asarray([p[key] for p in pix], dtype=np.float64)
            stack = _channel_stack(base, moved)
            for name, z in study.encode(stack).items():
                d = _distance(z[1:], z[0][None, :]).reshape(len(CHANNEL_PERTURBATIONS), 3)
                arrays[f"{name}/{kind}_full"] = d[:, 0]
                arrays[f"{name}/{kind}_colour"] = d[:, 1]
                arrays[f"{name}/{kind}_range"] = d[:, 2]
        _write_npz(path, **arrays)
        study.say(
            f"supersample: pose {k} (episode {ei}, frame {g}): "
            f"{(1 + len(CHANNEL_PERTURBATIONS)) * (1 + offsets.shape[0])} renders"
        )


# -- stage: summary ------------------------------------------------------------------------------
def _retrieval_settings(study: Study, pool: Sequence[Donor]) -> dict[str, Any]:
    offsets = np.asarray([d.offsets() for d in pool], dtype=np.float64)
    columns = (*offsets[:, :3].T, np.degrees(offsets[:, 3]), *offsets[:, 4:].T)
    return {
        "per_segment": min(int(study.args.retrieval_k), len(pool)),
        "seed": int(study.args.seed),
        "pool": len(pool),
        "pool_quantiles": {
            key: [float(np.quantile(column, q)) for q in (0.1, 0.5, 0.9)]
            for key, column in zip(
                ("forward_m", "left_m", "up_m", "yaw_deg", "nose_up_deg", "roll_deg"),
                columns,
                strict=True,
            )
        },
    }


def stage_retrieval(study: Study) -> None:
    """E1: per held-out episode, its kept segments' views (i) and (iv) again, the own-donor
    control and the donors' views (vii), with each view's latent per encoder (module
    docstring)."""
    target = study.out / "retrieval"
    if int(study.args.retrieval_k) < 1:
        raise SystemExit("retrieval: --retrieval-k must be at least 1")
    study.episodes()  # sets the pose test's yaw tolerance
    pool = donor_pool(sorted((study.args.run5 / "data" / "dagger").glob("*.npz")), study.yaw_rad)
    if not pool:
        raise SystemExit(
            "retrieval: no goal frame of a training episode passes the pose test: no donors"
        )
    settings = _retrieval_settings(study, pool)
    record = target / "donors.json"
    if record.is_file():
        first = _read_json(record)
        changed = [k for k in ("per_segment", "seed", "pool") if first.get(k) != settings[k]]
        if changed:
            raise SystemExit(
                f"retrieval: {', '.join(changed)} differ from this directory's first start ("
                + "; ".join(f"{k} {first.get(k)} against {settings[k]}" for k in changed)
                + ")"
            )
    else:
        _write_json(record, settings)
    k = int(settings["per_segment"])
    median = {key: v[1] for key, v in settings["pool_quantiles"].items()}
    study.say(
        f"retrieval: {k} donors per segment from {len(pool)} goal frames of training episodes; "
        f"median offset forward {median['forward_m']:+.2f} m, left {median['left_m']:+.2f} m, "
        f"up {median['up_m']:+.2f} m, heading {median['yaw_deg']:+.1f} deg, nose up "
        f"{median['nose_up_deg']:+.2f} deg"
    )
    data = _read_json(study.out / "encode" / "tau.json")
    layout = {item["episode"]: item["segments"] for item in data["layout"]}
    for e in study.episodes():
        path = target / f"ep{e.index}.npz"
        segments = layout.get(e.index) or []
        if path.is_file() or not segments:
            continue
        session = study.session()
        session.show(e.scenario)
        views: list[F32] = []
        chosen: list[I64] = []
        offsets: list[list[tuple[float, ...]]] = []
        poses: list[list[F64]] = []
        own: list[tuple[float, ...]] = []
        for _, _, g in segments:
            w = e.waypoint[g]
            q = e.attitude(g)
            views.append(session.render(w[:3], level_quat(float(w[3]))))  # (i)
            views.append(session.render(e.pose[g, :3], q))  # (iv)
            mine = donor_of(e.pose[g], w, q, source="own", frame=g)
            own.append(mine.offsets())
            index = draw_donors(len(pool), k, study.args.seed, e.scenario.seed, g)
            donors = [mine, *(pool[int(i)] for i in index)]
            row = []
            for d in donors:  # the own-donor control, then (vii)
                position, turned = retrieval_pose(w, d)
                views.append(session.render(position, turned))
                row.append(np.concatenate([position, _unit(turned)]))
            chosen.append(index)
            offsets.append([d.offsets() for d in donors[1:]])
            poses.append(row[1:])
        arrays: dict[str, npt.NDArray[Any]] = {
            "segments": np.asarray(segments, dtype=np.int64).reshape(-1, 3),
            "donor_index": np.stack(chosen).astype(np.int64),
            "donor_offset": np.asarray(offsets, dtype=np.float64),
            "donor_pose": np.asarray(poses, dtype=np.float64),
            "own_offset": np.asarray(own, dtype=np.float64),
        }
        for name, z in study.encode(np.stack(views)).items():
            arrays[f"{name}/goals"] = z.reshape(len(segments), 3 + k, -1)
        _write_npz(path, **arrays)
        e.release()
        study.say(
            f"retrieval: episode {e.index} (world {e.scenario.seed}): {len(segments)} segments, "
            f"{len(views)} views; {session.renders} renders so far"
        )


def _quantiles(values: npt.ArrayLike, q: float) -> float | None:
    a = np.asarray(values, dtype=np.float64)
    a = a[np.isfinite(a)]
    return None if not a.size else float(np.quantile(a, q))


def _subset(sets: SegmentSet, episodes: Iterable[int]) -> tuple[SegmentSet, list[int]]:
    """The kept segments of ``episodes`` only, and each one's position among its episode's kept
    segments (the order of a stage's per-episode files)."""
    present = set(episodes)
    segment_ids = [k for k, (ei, _) in enumerate(sets.goal) if ei in present]
    keep = np.isin(sets.segment, segment_ids)
    sub = SegmentSet(
        episode=sets.episode[keep],
        segment=np.searchsorted(segment_ids, sets.segment[keep]).astype(np.int64),
        index=sets.index[keep],
        offset=sets.offset[keep],
        arrived=sets.arrived[keep],
        excluded=sets.excluded[keep],
        goal=tuple(sets.goal[k] for k in segment_ids),
        blocked=tuple(sets.blocked[k] for k in segment_ids),
        final=tuple(sets.final[k] for k in segment_ids),
    )
    within: list[int] = []
    counts: dict[int, int] = {}
    for ei, _ in sub.goal:
        within.append(counts.get(ei, 0))
        counts[ei] = within[-1] + 1
    return sub, within


def _certify_goals(
    study: Study,
    sub: SegmentSet,
    z: dict[int, npt.NDArray[Any]],
    goals: Sequence[npt.NDArray[Any]],
) -> dict[str, Any]:
    """``certify`` with each decision's distance to its segment's goal (``goals[k]`` for segment
    ``k`` of ``sub``), as the fast loop compares them (the latent rounded as the bus carries
    it)."""
    scores = np.empty(sub.index.shape[0], dtype=np.float64)
    for k, (ei, _) in enumerate(sub.goal):
        rows = np.flatnonzero(sub.segment == k)
        query = z[ei][sub.index[rows]].astype(study.spec.latent_dtype).astype(np.float64)
        scores[rows] = _distance(query, np.asarray(goals[k])[None, :])
    return certify(scores, sub, n_dw=study.n_dw, yaw_rad=study.yaw_rad)


def _slot_summary(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """E1's donor slots as one goal view: the means over the slots (None unless every slot has
    the value) and the slots' ranges of ``tau`` and per-segment power."""

    def mean(key: str) -> float | None:
        values = [float(r[key]) for r in records if r[key] is not None]
        return float(np.mean(values)) if values and len(values) == len(records) else None

    def span(key: str) -> list[float] | None:
        values = [r[key] for r in records]
        if not values or any(v is None or not math.isfinite(float(v)) for v in values):
            return None
        return [float(min(values)), float(max(values))]

    return {
        "power_segment": mean("power_segment"),
        "power_decision": mean("power_decision"),
        "auroc": mean("auroc"),
        "power_segment_range": span("power_segment"),
        "tau_range": span("tau"),
        "slots": len(records),
    }


def summarize_retrieval(
    study: Study, sets: SegmentSet, latents: Any, names: Sequence[str]
) -> dict[str, Any]:
    """E1: views (i), (iv), (v), the own-donor control and each donor slot of (vii) on the
    segments the stage rendered, ``tau`` certified per view; the slots' means; the swapped
    control; D10's reading."""
    files = {
        e.index: np.load(study.out / "retrieval" / f"ep{e.index}.npz")
        for e in study.episodes()
        if (study.out / "retrieval" / f"ep{e.index}.npz").is_file()
    }
    if not files:
        return {}
    settings = _read_json(study.out / "retrieval" / "donors.json")
    k = int(settings["per_segment"])
    unit = study.tau()
    sub, within = _subset(sets, files)
    swap = swap_order(sub.n_segments, int(settings["seed"]))
    per_encoder: dict[str, Any] = {}
    for name in names:
        z = {ei: latents[f"{name}/ep{ei}"] for ei in files}
        # Per kept segment, its views' latents: (i), (iv), the own donor, then (vii)'s slots.
        rendered = [files[ei][f"{name}/goals"][within[s]] for s, (ei, _) in enumerate(sub.goal)]
        views: dict[str, Any] = {
            "level": _certify_goals(study, sub, z, [r[0] for r in rendered]),
            "recorded": _certify_goals(study, sub, z, [r[1] for r in rendered]),
            "own": _certify_goals(study, sub, z, [z[ei][g] for ei, g in sub.goal]),
            "own donor": _certify_goals(study, sub, z, [r[2] for r in rendered]),
        }
        views["retrieved"] = _slot_summary(
            [_certify_goals(study, sub, z, [r[3 + j] for r in rendered]) for j in range(k)]
        )
        views["swapped"] = (
            None
            if swap is None
            else _slot_summary(
                [
                    _certify_goals(study, sub, z, [rendered[int(t)][3 + j] for t in swap])
                    for j in range(k)
                ]
            )
        )
        gap = np.array([_distance(r[2], r[1]) for r in rendered], dtype=np.float64) / unit[name]
        views["own_donor_gap"] = {
            "median_tau": float(np.median(gap)),
            "max_tau": float(np.max(gap)),
            "share_within": float(np.mean(gap <= RETRIEVAL_OWN_TAU)),
        }
        per_encoder[name] = views
    offsets = np.concatenate([f["donor_offset"].reshape(-1, 6) for f in files.values()])
    return {
        "settings": settings,
        "segments": sub.n_segments,
        "encoders": per_encoder,
        "drawn": {
            "forward_m_median": float(np.median(offsets[:, 0])),
            "left_m_abs_median": float(np.median(np.abs(offsets[:, 1]))),
            "yaw_deg_abs_median": float(np.degrees(np.median(np.abs(offsets[:, 3])))),
            "nose_up_deg_median": float(np.median(offsets[:, 4])),
            "views": int(offsets.shape[0]),
        },
        "verdict": retrieval_verdict(
            {name: v["retrieved"]["power_segment"] for name, v in per_encoder.items()},
            {
                name: None if v["swapped"] is None else v["swapped"]["power_segment"]
                for name, v in per_encoder.items()
            },
            {name: v["own_donor_gap"]["share_within"] for name, v in per_encoder.items()},
        ),
    }


def summarize(study: Study) -> dict[str, Any]:
    """Every stage's results with the reading rules applied (module docstring)."""
    out: dict[str, Any] = {}
    encode = _read_json(study.out / "encode" / "tau.json")
    tau = {name: float(rec["unit"]) for name, rec in encode["encoders"].items()}
    out["tau"] = encode["encoders"]
    out["nominal"] = encode["nominal"]
    names = sorted(tau)
    # A1.
    worlds = [_read_json(p) for p in sorted((study.out / "fidelity").glob("world-*.json"))]
    out["fidelity"] = {"worlds": worlds, **fidelity_verdict(worlds)}
    # A2.
    check = study.out / "replay" / "sign_check.json"
    out["sign_check"] = _read_json(check)["verdict"] if check.is_file() else None
    episodes = study.episodes()
    sets, _ = build_segments(episodes, study.yaw_rad)
    latents = np.load(study.out / "encode" / "latents.npz")
    replayed = {
        e.index: np.load(study.out / "replay" / f"ep{e.index}.npz")
        for e in episodes
        if (study.out / "replay" / f"ep{e.index}.npz").is_file()
    }
    rungs: dict[str, dict[str, Any]] = {}
    ab: dict[str, dict[str, Any]] = {}
    if replayed:
        sub, within = _subset(sets, replayed)
        for name in names:
            per_rung: dict[str, Any] = {}
            z = {ei: latents[f"{name}/ep{ei}"] for ei in replayed}
            for r, rung in enumerate(RUNGS):
                scores = np.empty(sub.index.shape[0], dtype=np.float64)
                for k, (ei, g) in enumerate(sub.goal):
                    rows = np.flatnonzero(sub.segment == k)
                    query = (
                        z[ei][sub.index[rows]].astype(study.spec.latent_dtype).astype(np.float64)
                    )
                    if rung == "own":
                        goal = z[ei][g]
                    elif rung == "recorded":  # render (a) at the goal frame
                        goal = replayed[ei][f"{name}/recorded_goal"][within[k]]
                    else:
                        goal = replayed[ei][f"{name}/goals"][within[k], r]
                    scores[rows] = _distance(query, np.asarray(goal)[None, :])
                rec = certify(scores, sub, n_dw=study.n_dw, yaw_rad=study.yaw_rad)
                rec["arrival_median_tau_unit"] = (
                    None if rec["arrival_median"] is None else rec["arrival_median"] / tau[name]
                )
                per_rung[rung] = rec
            rungs[name] = per_rung
            # (a) and (b): the recorded frame against the render with its attitude and level.
            rows_a, rows_b, classes = [], [], []
            for data in replayed.values():
                d = data[f"{name}/ab_distance"] / tau[name]
                rows_a.append(d[:, 0])
                rows_b.append(d[:, 1])
                classes.append(data["ab_meta_class"])
            da, db, cls = np.concatenate(rows_a), np.concatenate(rows_b), np.concatenate(classes)
            ab[name] = {
                label: {
                    "frames": int((cls == label).sum()),
                    "attitude_median": _quantiles(da[cls == label], 0.5),
                    "level_median": _quantiles(db[cls == label], 0.5),
                    "level_minus_attitude_median": _quantiles(
                        db[cls == label] - da[cls == label], 0.5
                    ),
                }
                for label in ("goal", "arrival", "beyond 1 m")
            }
    out["replay"] = {
        "rungs": rungs,
        "ab": ab,
        "segments": int(sum(len(v["segments"]) for v in replayed.values())),
    }
    power = {
        name: {r: (rungs[name][r]["power_segment"] if name in rungs else None) for r in RUNGS}
        for name in names
    }
    out["replay"]["verdict"] = attitude_verdict(power) if rungs else "no replay: no verdict"
    # A3.
    sens_files = sorted((study.out / "sensitivity").glob("pose-*.npz"))
    sensitivity: dict[str, dict[str, Any]] = {}
    if sens_files:
        loaded = [np.load(p) for p in sens_files]
        labels = loaded[0]["labels"]
        magnitudes = loaded[0]["magnitudes"]
        for name in names:
            d = np.stack([f[f"{name}/distance"] for f in loaded]) / tau[name]
            fam: dict[str, Any] = {"same pose_median": _quantiles(d[:, labels == "same pose"], 0.5)}
            for family, _ in PERTURBATIONS:
                cols = np.flatnonzero(labels == family)
                medians = [float(np.median(d[:, c])) for c in cols]
                fam[family] = {
                    "magnitudes": [float(magnitudes[c]) for c in cols],
                    "median_tau": medians,
                    "p90_tau": [float(np.quantile(d[:, c], 0.9)) for c in cols],
                    "worth_one_tau": crossing([float(magnitudes[c]) for c in cols], medians),
                }
            sensitivity[name] = fam
        out["sensitivity_poses"] = len(loaded)
    out["sensitivity"] = sensitivity
    # A4.
    chan_files = sorted((study.out / "channels").glob("pose-*.npz"))
    channels: dict[str, dict[str, Any]] = {}
    if chan_files:
        loaded = [np.load(p) for p in chan_files]
        labels = list(loaded[0]["labels"])
        for name in names:
            per: dict[str, Any] = {}
            for j, label in enumerate(labels):
                full = np.asarray([f[f"{name}/full"][j] for f in loaded]) / tau[name]
                colour = np.asarray([f[f"{name}/colour"][j] for f in loaded]) / tau[name]
                depth = np.asarray([f[f"{name}/range"][j] for f in loaded]) / tau[name]
                per[str(label)] = {
                    "full_p95": _quantiles(full, FLIP_QUANTILE),
                    "colour_p95": _quantiles(colour, FLIP_QUANTILE),
                    "range_p95": _quantiles(depth, FLIP_QUANTILE),
                    "full_median": _quantiles(full, 0.5),
                }
            channels[name] = per
        out["channels_poses"] = len(loaded)
    out["channels"] = channels
    out["channels_verdict"] = flips_verdict(channels) if channels else "no channels: no verdict"
    # A5.
    super_files = sorted((study.out / "supersample").glob("pose-*.npz"))
    supersample: dict[str, dict[str, Any]] = {}
    if super_files:
        loaded = [np.load(p) for p in super_files]
        labels = list(loaded[0]["labels"])
        pixels: dict[str, Any] = {}
        for j, label in enumerate(labels):
            pixels[str(label)] = {
                f"{kind}_{key}": _quantiles(
                    [f[f"pixel_{kind}_{key}"][j] for f in loaded],
                    0.5 if key == "range_mean" else 0.95,
                )
                for kind in ("point", "smooth")
                for key in ("range_mean", "range_p99")
            }
        for name in names:
            per = {}
            for kind in ("point", "smooth"):
                by_label: dict[str, Any] = {}
                for j, label in enumerate(labels):
                    values = {
                        part: np.asarray([f[f"{name}/{kind}_{part}"][j] for f in loaded])
                        / tau[name]
                        for part in ("full", "colour", "range")
                    }
                    by_label[str(label)] = {
                        "full_p95": _quantiles(values["full"], FLIP_QUANTILE),
                        "colour_p95": _quantiles(values["colour"], FLIP_QUANTILE),
                        "range_p95": _quantiles(values["range"], FLIP_QUANTILE),
                        "full_median": _quantiles(values["full"], 0.5),
                    }
                per[kind] = by_label
            supersample[name] = per
        out["supersample_poses"] = len(loaded)
        out["supersample_grid"] = int(loaded[0]["grid"][0])
        out["supersample_pixels"] = pixels
        # The point-sampled half repeats A4 on the same poses (when A4's pose files are here: run
        # in this directory, or copied from phase A's). The tolerance allows the GPU's run-to-run
        # rounding, not another pose or render.
        if channels:
            out["supersample_repeats_a4"] = all(
                supersample[name]["point"].keys() == channels[name].keys() for name in names
            ) and all(
                math.isclose(
                    float(supersample[name]["point"][label][part] or 0.0),
                    float(channels[name][label][part] or 0.0),
                    rel_tol=REPEAT_TOLERANCE,
                    abs_tol=1e-6,
                )
                for name in names
                for label in channels[name]
                for part in ("full_p95", "colour_p95", "range_p95")
            )
    out["supersample"] = supersample
    out["supersample_verdict"] = (
        supersample_verdict({name: per["smooth"] for name, per in supersample.items()})
        if supersample
        else "no supersampled views: no verdict"
    )
    # E1.
    out["retrieval"] = summarize_retrieval(study, sets, latents, names)
    return out


def render_summary(summary: dict[str, Any]) -> str:
    """The summary as text (pasted back from the box)."""
    lines = ["M15 phase A: the probe camera against the vehicle's camera (units: own-frame tau)"]
    for name, rec in sorted(summary["tau"].items()):
        lines.append(
            f"  {name}: tau {_f(rec['unit'], '.4g')} ({rec['unit_source']}); own-frame arrival power "
            f"{_f(rec['power_decision'], '.3f')} per decision, {_f(rec['power_segment'], '.3f')} per "
            f"segment; AUROC {_f(rec['auroc'], '.3f')}; oracle calibration's tau {_f(rec.get('oracle_tau'), '.4g')}"
        )
    nominal = summary["nominal"]
    lines.append(
        f"  view (iii)'s nominal attitude: nose up {nominal['nose_up_deg']:+.2f} deg, roll "
        f"{nominal['roll_deg']:+.2f} deg ({nominal['goal_frames']} goal frames of {nominal['episodes']} training episodes)"
    )
    if summary["fidelity"]["worlds"]:
        _render_fidelity(summary, lines)
    if summary["replay"]["rungs"] or summary["sign_check"] is not None:
        _render_replay(summary, lines)
    if summary["sensitivity"]:
        _render_sensitivity(summary, lines)
    if summary["channels"]:
        _render_channels(summary, lines)
    if summary.get("supersample"):
        _render_supersample(summary, lines)
    if summary.get("retrieval"):
        _render_retrieval(summary, lines)
    return "\n".join(lines)


def _render_fidelity(summary: dict[str, Any], lines: list[str]) -> None:
    lines.append("")
    lines.append("A1, fidelity (vehicle on the ground, never armed; probe at Gazebo's true pose)")
    for w in summary["fidelity"]["worlds"]:
        p = w["pairs"]
        lines.append(
            f"  world {w['seed']} sun {w['sun']} ({w['sun_relative_deg']:+.0f} deg): pixel p99 colour "
            f"{p['colour_p99']:.4f} range {p['range_p99']:.4f}; bottom quarter {p['colour_p99_bottom']:.4f} "
            f"{p['range_p99_bottom']:.4f}; floor {w['floor']['colour']:.4f} {w['floor']['range']:.4f}; latent max "
            + ", ".join(f"{k} {v:.3f}" for k, v in w["latent_max_tau"].items())
            + " tau"
        )
    lines.append(
        f"  READING A1: {summary['fidelity']['verdict']}"
        + (f"; failed: {summary['fidelity']['failed']}" if summary["fidelity"]["failed"] else "")
    )


def _render_replay(summary: dict[str, Any], lines: list[str]) -> None:
    lines.append("")
    lines.append(
        f"A2, replay ({summary['replay']['segments']} segments); sign check {summary['sign_check']}"
    )
    for name, per_rung in sorted(summary["replay"]["rungs"].items()):
        lines.append(
            f"  encoder {name}: goal view: tau certified for it; arrival power per decision, per segment; median D at arrival in its tau, in the unit"
        )
        for rung in RUNGS:
            rec = per_rung[rung]
            lines.append(
                f"    {RUNG_TEXT[rung]:58s} tau {_f(rec['tau'], '.4g'):>8s}; {_f(rec['power_decision'], '.3f')}, "
                f"{_f(rec['power_segment'], '.3f')}; arrival {_f(None if rec['arrival_median'] is None or rec['tau'] is None else rec['arrival_median'] / rec['tau'], '.2f')}, "
                f"{_f(rec['arrival_median_tau_unit'], '.2f')}; AUROC {_f(rec['auroc'], '.3f')}"
            )
    for name, per in sorted(summary["replay"]["ab"].items()):
        lines.append(
            f"  encoder {name}: recorded frame against the probe at its recorded pose, median in tau: "
            + "; ".join(
                f"{label} ({v['frames']}): with its attitude {_f(v['attitude_median'], '.2f')}, level "
                f"{_f(v['level_median'], '.2f')}"
                for label, v in per.items()
            )
        )
    lines.append(f"  READING A2: {summary['replay']['verdict']}")


def _render_sensitivity(summary: dict[str, Any], lines: list[str]) -> None:
    lines.append("")
    lines.append(
        f"A3, sensitivity ({summary.get('sensitivity_poses', 0)} poses): median latent change in tau; what one tau is worth"
    )
    for name, fam in sorted(summary["sensitivity"].items()):
        lines.append(f"  encoder {name}: the same pose twice {_f(fam['same pose_median'], '.3f')}")
        for family, _ in PERTURBATIONS:
            rec = fam[family]
            unit = "deg" if family in ("nose_up", "nose_down", "roll", "yaw") else "m"
            worth = rec["worth_one_tau"]
            lines.append(
                f"    {family:9s} "
                + " ".join(
                    f"{m:g}:{v:.2f}"
                    for m, v in zip(rec["magnitudes"], rec["median_tau"], strict=True)
                )
                + f"  -> one tau at {_f(worth * (100.0 if unit == 'm' else 1.0) if worth is not None else None, '.3g')} {'cm' if unit == 'm' else 'deg'}"
            )


def _render_channels(summary: dict[str, Any], lines: list[str]) -> None:
    lines.append("")
    lines.append(
        f"A4, channels ({summary.get('channels_poses', 0)} poses): 95th percentile over poses, in tau: full change, colour alone, range alone"
    )
    for name, per in sorted(summary["channels"].items()):
        lines.append(
            f"  encoder {name}: "
            + "; ".join(
                f"{label} {_f(v['full_p95'], '.3f')}, {_f(v['colour_p95'], '.3f')}, {_f(v['range_p95'], '.3f')}"
                for label, v in per.items()
            )
        )
    lines.append(f"  READING A4: {summary['channels_verdict']}")


def _render_supersample(summary: dict[str, Any], lines: list[str]) -> None:
    grid = int(summary.get("supersample_grid") or 0)
    side = round(math.sqrt(grid)) if grid else 0
    lines.append("")
    lines.append(
        f"A5, supersampled depth ({summary.get('supersample_poses', 0)} poses, {side}x{side} "
        "sub-pixel orientations per view; rule D7): 95th percentile over poses, in tau: full change, "
        "range alone; as rendered -> range supersampled"
    )
    for name, per in sorted(summary["supersample"].items()):
        lines.append(
            f"  encoder {name}: "
            + "; ".join(
                f"{label} {_f(v['full_p95'], '.3f')}, {_f(v['range_p95'], '.3f')} -> "
                f"{_f(per['smooth'][label]['full_p95'], '.3f')}, {_f(per['smooth'][label]['range_p95'], '.3f')}"
                for label, v in per["point"].items()
            )
        )
    lines.append(
        "  range channel per pixel (median over poses of the mean change; 95th percentile of the 99th"
        " percentile): as rendered -> supersampled: "
        + "; ".join(
            f"{label} {_f(v['point_range_mean'], '.5f')}, {_f(v['point_range_p99'], '.4f')} -> "
            f"{_f(v['smooth_range_mean'], '.5f')}, {_f(v['smooth_range_p99'], '.4f')}"
            for label, v in summary["supersample_pixels"].items()
        )
    )
    repeats = summary.get("supersample_repeats_a4")
    lines.append(
        "  the as-rendered half repeats A4 on these poses: "
        + ("(A4 not run in this directory)" if repeats is None else ("yes" if repeats else "NO"))
    )
    lines.append(f"  READING A5 (D7): {summary['supersample_verdict']}")


_RETRIEVAL_TEXT = {
    "level": "(i) level at the waypoint's pose, rendered again",
    "recorded": "(iv) the goal frame's recorded pose and attitude, again",
    "own": "(v) the vehicle's own goal frame",
}


_OWN_DONOR_TEXT = "control: the segment's own goal frame placed as a donor"
_SWAPPED_TEXT = "control: another segment's (vii)"


def _retrieval_row(text: str, r: dict[str, Any]) -> str:
    tau = r["tau_range"]
    power = r["power_segment_range"]
    return (
        f"    {text:58s} tau "
        + ("-" if tau is None else f"{tau[0]:.4g}-{tau[1]:.4g}")
        + f"; {_f(r['power_decision'], '.3f')}, {_f(r['power_segment'], '.3f')}"
        + ("" if power is None else f" (slots {power[0]:.3f}-{power[1]:.3f})")
        + f"; AUROC {_f(r['auroc'], '.3f')}"
    )


def _render_retrieval(summary: dict[str, Any], lines: list[str]) -> None:
    rec = summary["retrieval"]
    settings = rec["settings"]
    lines.append("")
    lines.append(
        f"E1, retrieval from an earlier flight (rung (vii), {rec['segments']} segments; "
        f"{settings['per_segment']} donors per segment from {settings['pool']} goal frames of "
        "training episodes): tau certified per view; arrival power per decision, per segment; "
        "AUROC"
    )
    for name, views in sorted(rec["encoders"].items()):
        lines.append(f"  encoder {name}:")
        for key, text in _RETRIEVAL_TEXT.items():
            v = views[key]
            lines.append(
                f"    {text:58s} tau {_f(v['tau'], '.4g')}; {_f(v['power_decision'], '.3f')}, "
                f"{_f(v['power_segment'], '.3f')}; AUROC {_f(v['auroc'], '.3f')}"
            )
        r = views["retrieved"]
        lines.append(
            _retrieval_row(f"(vii) another flight's goal frame, mean of {r['slots']} donors", r)
        )
        own, gap = views["own donor"], views["own_donor_gap"]
        lines.append(
            f"    {_OWN_DONOR_TEXT:58s} tau "
            f"{_f(own['tau'], '.4g')}; {_f(own['power_decision'], '.3f')}, "
            f"{_f(own['power_segment'], '.3f')}; to (iv): median {gap['median_tau']:.3g} tau, "
            f"largest {gap['max_tau']:.3g} tau, {gap['share_within']:.2f} of segments within "
            f"{RETRIEVAL_OWN_TAU:g}"
        )
        swapped = views["swapped"]
        if swapped is None:
            lines.append(f"    {_SWAPPED_TEXT:58s} none: fewer than 2 segments")
        else:
            lines.append(_retrieval_row(f"{_SWAPPED_TEXT}, mean of {swapped['slots']}", swapped))
    d = rec["drawn"]
    lines.append(
        f"  donors drawn ({d['views']} views): forward offset median {d['forward_m_median']:+.2f} m,"
        f" |left| median {d['left_m_abs_median']:.2f} m, |heading offset| median "
        f"{d['yaw_deg_abs_median']:.1f} deg, nose up median {d['nose_up_deg_median']:+.2f} deg"
    )
    lines.append(f"  READING E1 (D10): {rec['verdict']}")


def stage_summary(study: Study) -> None:
    summary = summarize(study)
    _write_json(study.out / "summary.json", summary)
    text = render_summary(summary)
    (study.out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)


STAGE_FUNCTIONS: dict[str, Callable[[Study], None]] = {
    "encode": stage_encode,
    "fidelity": stage_fidelity,
    "replay": stage_replay,
    "sensitivity": stage_sensitivity,
    "channels": stage_channels,
    "supersample": stage_supersample,
    "retrieval": stage_retrieval,
    "summary": stage_summary,
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m brain_vpa.eval.camera_study",
        description="Milestone 15, phase A: the probe camera against the vehicle's camera",
    )
    parser.add_argument("--out", type=Path, required=True, help="the study's directory")
    parser.add_argument("--run5", type=Path, required=True, help="run 5's directory (data, runs)")
    parser.add_argument(
        "--stages",
        default=",".join(DEFAULT_STAGES),
        help=f"comma-separated, of {STAGES} (default: phase A's, without supersample and "
        "retrieval)",
    )
    parser.add_argument("--simulator", choices=("script", "fake"), default="script")
    parser.add_argument("--sim-instance", type=int, default=0)
    parser.add_argument("--px4", help="PX4-Autopilot checkout (default $PX4, else ~/PX4-Autopilot)")
    parser.add_argument("--sim-dir", help="sitl_sim.sh's SIM_DIR")
    parser.add_argument("--gz-python", help="the Python of Gazebo's bindings")
    parser.add_argument(
        "--worlds",
        type=Path,
        help="where the study's Gazebo worlds are kept (default OUT/../worlds)",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=4, help="torch threads")
    parser.add_argument("--max-episodes", type=int, default=0, help="held-out episodes (0: all)")
    parser.add_argument("--fidelity-worlds", type=int, default=3, help="A1: worlds per sun side")
    parser.add_argument(
        "--fidelity-frames", type=int, default=8, help="A1: vehicle frames per world"
    )
    parser.add_argument(
        "--fidelity-repeats", type=int, default=4, help="A1: probe renders again at one pose"
    )
    parser.add_argument(
        "--sign-frames", type=int, default=12, help="tilted frames of the sign check"
    )
    parser.add_argument(
        "--per-class", type=int, default=3, help="A2: arrival and far frames per segment"
    )
    parser.add_argument("--poses", type=int, default=40, help="A3, A4: goal frames")
    parser.add_argument("--examples", type=int, default=6, help="A2: contact sheets of segments")
    parser.add_argument(
        "--supersample",
        type=int,
        default=SUPERSAMPLE,
        help="A5: sub-pixel orientations per axis of a view's range channel",
    )
    parser.add_argument(
        "--retrieval-k", type=int, default=RETRIEVAL_DONORS, help="E1: donors per segment"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--allow-level-colour",
        action="store_true",
        help="accept a probe whose colour ignores pitch and roll (the fake simulator only)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        raise SystemExit(f"unknown stages {unknown} (of {STAGES})")
    args.out = args.out.expanduser()
    args.run5 = args.run5.expanduser()
    if args.worlds is None:
        args.worlds = args.out.parent / "worlds"
    torch.set_num_threads(args.threads)
    study = Study(args)
    status = 0
    try:
        for stage in STAGES:
            if stage not in stages:
                continue
            started = time.monotonic()
            study.say(f"== stage {stage}")
            STAGE_FUNCTIONS[stage](study)
            study.say(f"== stage {stage}: {time.monotonic() - started:.0f} s")
    except SystemExit as exc:
        study.say(str(exc))
        status = 2
    except Exception:
        traceback.print_exc()
        status = 1
    finally:
        study.close()
    return status


if __name__ == "__main__":
    sys.exit(main())
