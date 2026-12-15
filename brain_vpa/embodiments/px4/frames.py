# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Coordinate frames between the stack and PX4.

The stack (shield, embodiment adapter, mock plant) uses a z-up world frame and a body frame
that turns with the heading only:

* world: ENU (x east, y north, z up), as in ROS REP-103;
* body:  FLU heading frame (x forward, y left, z up), ``v_world = R_z(yaw) v_body``;
* yaw:   counter-clockwise about +z, zero when facing east.

PX4 uses NED for its local frame (x north, y east, z down), FRD for body-fixed vectors, and
measures yaw clockwise from north. Positions are metres, angles radians, rates rad/s.
Quaternions are ``(w, x, y, z)`` and rotate body vectors into the world frame.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import numpy.typing as npt

from ...numerics import rot_z, wrap_angle

__all__ = [
    "ENU_FROM_NED",
    "FRD_FROM_FLU",
    "attitude_enu_flu",
    "command_to_local_ned",
    "euler_ned",
    "matrix_to_quaternion",
    "quaternion_to_matrix",
    "swap_enu_ned",
    "swap_flu_frd",
    "yaw_enu_from_ned",
    "yaw_ned_from_enu",
    "yaw_rate_ned",
]

F64 = npt.NDArray[np.float64]

#: ``v_enu = ENU_FROM_NED @ v_ned``. The matrix is its own inverse.
ENU_FROM_NED: F64 = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
ENU_FROM_NED.setflags(write=False)
#: ``v_frd = FRD_FROM_FLU @ v_flu``. The matrix is its own inverse.
FRD_FROM_FLU: F64 = np.diag([1.0, -1.0, -1.0])
FRD_FROM_FLU.setflags(write=False)


def swap_enu_ned(vector: npt.NDArray[Any]) -> F64:
    """Map a vector between ENU and NED (the same map in both directions)."""
    out: F64 = ENU_FROM_NED @ np.asarray(vector, dtype=np.float64)
    return out


def swap_flu_frd(vector: npt.NDArray[Any]) -> F64:
    """Map a body vector between FLU and FRD (the same map in both directions)."""
    out: F64 = FRD_FROM_FLU @ np.asarray(vector, dtype=np.float64)
    return out


def yaw_enu_from_ned(yaw_ned: float) -> float:
    """Yaw counter-clockwise from east, from yaw clockwise from north [rad]."""
    return wrap_angle(math.pi / 2 - yaw_ned)


def yaw_ned_from_enu(yaw_enu: float) -> float:
    """Inverse of :func:`yaw_enu_from_ned` [rad]."""
    return wrap_angle(math.pi / 2 - yaw_enu)


def quaternion_to_matrix(q: npt.NDArray[Any]) -> F64:
    """Rotation matrix of a quaternion ``(w, x, y, z)``; the quaternion is normalised first."""
    w, x, y, z = (float(v) for v in np.asarray(q, dtype=np.float64) / np.linalg.norm(q))
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_to_quaternion(matrix: npt.NDArray[Any]) -> F64:
    """Quaternion ``(w, x, y, z)`` with ``w >= 0`` of a rotation matrix (Shepperd's method)."""
    m = np.asarray(matrix, dtype=np.float64)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    out = np.array(q, dtype=np.float64)
    out /= np.linalg.norm(out)
    return out if out[0] >= 0.0 else -out


def attitude_enu_flu(q_ned_frd: npt.NDArray[Any]) -> F64:
    """Attitude of the FLU body in ENU from PX4's attitude of the FRD body in NED:
    ``R_enu_flu = ENU_FROM_NED @ R_ned_frd @ FRD_FROM_FLU``."""
    return matrix_to_quaternion(ENU_FROM_NED @ quaternion_to_matrix(q_ned_frd) @ FRD_FROM_FLU)


def euler_ned(q_ned_frd: npt.NDArray[Any]) -> tuple[float, float, float]:
    """Roll, pitch and yaw (ZYX) of PX4's attitude quaternion [rad]."""
    m = quaternion_to_matrix(q_ned_frd)
    pitch = -math.asin(max(-1.0, min(1.0, float(m[2, 0]))))
    roll = math.atan2(float(m[2, 1]), float(m[2, 2]))
    yaw = math.atan2(float(m[1, 0]), float(m[0, 0]))
    return roll, pitch, yaw


def yaw_rate_ned(roll: float, pitch: float, body_rates_frd: npt.NDArray[Any]) -> float:
    """Rate of the ZYX yaw angle from FRD body rates ``(p, q, r)``:
    ``psi_dot = (q sin(roll) + r cos(roll)) / cos(pitch)`` [rad/s]."""
    _, q_rate, r_rate = (float(v) for v in body_rates_frd)
    cos_pitch = max(math.cos(pitch), 1e-6)
    return (q_rate * math.sin(roll) + r_rate * math.cos(roll)) / cos_pitch


def command_to_local_ned(command: npt.NDArray[Any], yaw_enu: float) -> F64:
    """Body-frame command ``(v_x, v_y, v_z, yaw_rate)`` (FLU heading frame, m/s and rad/s) to
    PX4's local-frame velocity setpoint ``(v_n, v_e, v_d, yaw_rate)``.

    The horizontal velocity is rotated by ``yaw_enu``, the yaw at which the shield checked the
    command, so the setpoint is the world-frame velocity the shield approved. PX4's yaw rate
    is clockwise about the down axis, hence the sign change.
    """
    values = np.asarray(command, dtype=np.float64)
    v_ned = swap_enu_ned(rot_z(yaw_enu) @ values[:3])
    return np.array([v_ned[0], v_ned[1], v_ned[2], -float(values[3])], dtype=np.float64)
