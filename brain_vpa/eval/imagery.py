# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Imagery checks of F3 (Milestone 13) for any renderer: aliasing and sensitivity.

A latent goal test can only tell places apart that the camera tells apart. Renderer 1 drew one
identical frame wherever no cylinder was in view (finding of 2026-12-16), which made the
conformal ``tau`` 0. These checks measure it for a renderer, procedural or Gazebo's
(Milestone 14, phase B):

* **aliasing** (:func:`frame_aliasing`), over the frames of flown episodes and their poses: the
  share of the most common frame, and the share of frames identical to a frame whose pose is
  more than 5 cm or 1 degree away;
* **sensitivity** (:func:`sensitivity`), at random poses: the largest change of a pixel (in
  ``[0, 1]``; over all channels, the colour channels and the depth channel) after a 1 mm move
  and after a 0.05 degree turn, and how many poses have a pixel that jumps by more than 0.25;
  with a renderer that is not deterministic (Gazebo's shadows), also the change between two
  renders of the same pose (``noise``).

A pose is ``(x, y, z, yaw)`` [m, rad] in the world frame; ``render(pose)`` returns the views
``(B_v, C, H, W)``.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = ["frame_aliasing", "random_poses", "sensitivity"]

F32 = npt.NDArray[np.float32]
F64 = npt.NDArray[np.float64]


def _digest(views: npt.NDArray[Any]) -> bytes:
    return hashlib.sha1(np.ascontiguousarray(views).tobytes()).digest()


def frame_aliasing(
    views: npt.NDArray[Any],
    poses: npt.ArrayLike,
    *,
    distance_m: float = 0.05,
    angle_rad: float = math.radians(1.0),
) -> dict[str, Any]:
    """Aliasing of ``views`` ``(N, ...)`` taken at ``poses`` ``(N, 4)``: the share of the most
    common frame, and of frames identical to one more than ``distance_m`` or ``angle_rad``
    away."""
    pose = np.asarray(poses, dtype=np.float64).reshape(-1, 4)
    if pose.shape[0] != len(views):
        raise ValueError("one pose per frame")
    n = pose.shape[0]
    if n == 0:
        return {"frames": 0, "most_common_share": 0.0, "aliased_share": 0.0, "aliased": 0}
    digests = [_digest(v) for v in views]
    groups: dict[bytes, list[int]] = defaultdict(list)
    for i, d in enumerate(digests):
        groups[d].append(i)
    aliased = 0
    for members in groups.values():
        if len(members) < 2:
            continue
        p = pose[members]
        far = np.linalg.norm(p[:, None, :3] - p[None, :, :3], axis=2) > distance_m
        turn = np.abs(np.remainder(p[:, None, 3] - p[None, :, 3] + math.pi, 2 * math.pi) - math.pi)
        aliased += int(np.count_nonzero((far | (turn > angle_rad)).any(axis=1)))
    most = Counter(digests).most_common(1)[0][1]
    return {
        "frames": n,
        "distinct": len(groups),
        "most_common_share": round(most / n, 6),
        "aliased": aliased,
        "aliased_share": round(aliased / n, 6),
    }


def random_poses(
    n: int,
    *,
    seed: int = 0,
    x: tuple[float, float] = (0.0, 5.0),
    y: tuple[float, float] = (-2.0, 2.0),
    z: tuple[float, float] = (1.2, 1.8),
) -> F64:
    """``n`` seeded poses ``(n, 4)`` in the flight area of the scenarios, any heading."""
    rng = np.random.default_rng([int(seed), 20261222])
    out: F64 = np.column_stack(
        [
            rng.uniform(*x, n),
            rng.uniform(*y, n),
            rng.uniform(*z, n),
            rng.uniform(-math.pi, math.pi, n),
        ]
    )
    return out


def sensitivity(
    render: Callable[[F64], npt.NDArray[Any]],
    poses: npt.ArrayLike,
    *,
    move_m: float = 1e-3,
    turn_rad: float = math.radians(0.05),
    jump: float = 0.25,
    seed: int = 0,
    repeat: bool = False,
) -> dict[str, Any]:
    """Largest pixel change after a ``move_m`` move (a random horizontal direction) and a
    ``turn_rad`` turn at each pose, and the poses with a change above ``jump``; with
    ``repeat``, also between two renders of the same pose."""
    pose = np.asarray(poses, dtype=np.float64).reshape(-1, 4)
    rng = np.random.default_rng([int(seed), 20261223])
    # Per pose: the largest change over the colour channels and over the depth channel.
    changes: dict[str, list[tuple[float, float]]] = {"move": [], "turn": [], "noise": []}

    def change(a: npt.NDArray[Any], b: npt.NDArray[Any]) -> tuple[float, float]:
        diff = np.abs(np.asarray(a, dtype=np.float32) - b)
        colour = float(diff[:, :3].max())
        depth = float(diff[:, 3:].max()) if diff.shape[1] > 3 else 0.0
        return colour, depth

    for p in pose:
        base = np.asarray(render(p), dtype=np.float32)
        heading = rng.uniform(-math.pi, math.pi)
        moved = p + np.array([move_m * math.cos(heading), move_m * math.sin(heading), 0.0, 0.0])
        turned = p + np.array([0.0, 0.0, 0.0, turn_rad])
        changes["move"].append(change(render(moved), base))
        changes["turn"].append(change(render(turned), base))
        if repeat:
            changes["noise"].append(change(render(p), base))
    out: dict[str, Any] = {"poses": int(pose.shape[0]), "jump": jump}
    for name, values in changes.items():
        if not values:
            continue
        pairs = np.asarray(values)
        a = pairs.max(axis=1)
        out[name] = {
            "max_change": round(float(a.max()), 4),
            "max_change_colour": round(float(pairs[:, 0].max()), 4),
            "max_change_depth": round(float(pairs[:, 1].max()), 4),
            "median_change": round(float(np.median(a)), 4),
            "poses_with_jump": int(np.count_nonzero(a > jump)),
            "poses_with_colour_jump": int(np.count_nonzero(pairs[:, 0] > jump)),
            "unchanged": int(np.count_nonzero(a == 0.0)),
        }
    return out
