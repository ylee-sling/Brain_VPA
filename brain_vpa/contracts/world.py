# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Plant-side records shared across regions: pose, observation, and the shield's view of the world."""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from .packets import FloatArray, ShieldConstraintSummary

F64 = npt.NDArray[np.float64]

__all__ = [
    "F64",
    "SALIENT_FLAGS",
    "ComputeConfig",
    "GovernorSettings",
    "Observation",
    "Pose",
    "Shield",
    "ShieldObservation",
    "StepFlags",
    "StepRecord",
    "leg_bearing",
]


@dataclass(frozen=True, slots=True, eq=False)
class Pose:
    """Vehicle pose in the odometry frame.

    Attributes:
        position_m: position, shape ``(3,)``, float64 [m].
        yaw_rad: heading [rad].
    """

    position_m: F64
    yaw_rad: float

    def __post_init__(self) -> None:
        position = np.array(self.position_m, dtype=np.float64, copy=True)
        if position.shape != (3,) or not bool(np.isfinite(position).all()):
            raise ValueError(f"position_m must be a finite (3,) vector, got shape {position.shape}")
        position.setflags(write=False)
        object.__setattr__(self, "position_m", position)
        object.__setattr__(self, "yaw_rad", float(self.yaw_rad))


def leg_bearing(
    start: npt.ArrayLike, end: npt.ArrayLike, *, min_length_m: float = 0.0
) -> float | None:
    """Bearing ``atan2(dy, dx)`` of the horizontal leg from ``start`` to ``end`` (their first two
    coordinates in the odometry frame) [rad], wrapped to ``[-pi, pi)``: the heading a vehicle
    flies the leg with, and the yaw of a milestone pose that it arrives at (Milestone 14).

    ``None`` when the leg is shorter than ``min_length_m`` (or has no length at all): that
    close, a bearing follows the start's position rather than the route.
    """
    a = np.asarray(start, dtype=np.float64).reshape(-1)
    b = np.asarray(end, dtype=np.float64).reshape(-1)
    if a.shape[0] < 2 or b.shape[0] < 2:
        raise ValueError("a leg needs two horizontal coordinates at each end")
    dx, dy = float(b[0] - a[0]), float(b[1] - a[1])
    if not (np.isfinite(dx) and np.isfinite(dy)):
        raise ValueError("a leg needs finite coordinates")
    if float(np.hypot(dx, dy)) < max(float(min_length_m), 1e-9):
        return None
    return float((np.arctan2(dy, dx) + np.pi) % (2.0 * np.pi) - np.pi)


@dataclass(frozen=True, slots=True, eq=False)
class ShieldObservation:
    """State ``x`` available to the shield (Eq. 8): odometry and currently sensed obstacles.

    Attributes:
        pose: vehicle pose.
        obstacles_m: sensed obstacle points in the odometry frame, shape ``(N, 3)``, float64 [m].
    """

    pose: Pose
    obstacles_m: F64

    def __post_init__(self) -> None:
        points = np.array(self.obstacles_m, dtype=np.float64, copy=True).reshape(-1, 3)
        points.setflags(write=False)
        object.__setattr__(self, "obstacles_m", points)


class Shield(Protocol):
    """Deterministic shield map ``Pi`` of Eq. (8) and its constraint summary ``b_t``."""

    def project(
        self, obs: ShieldObservation, command: npt.NDArray[Any], xi: int
    ) -> tuple[F64, bool]:
        """Return the safe command, shape ``(d_a,)``, and whether the candidate was altered."""
        ...

    def summary(self, obs: ShieldObservation, xi: int) -> ShieldConstraintSummary:
        """Constraint summary ``b_t`` for the parameter set ``xi``."""
        ...

    def backoff_command(self, obs: ShieldObservation, xi: int) -> F64:
        """Shield-local recovery command (ladder level L1), shape ``(d_a,)``."""
        ...


@dataclass(frozen=True, slots=True, eq=False)
class Observation:
    """One sensor sample for the fast loop.

    Attributes:
        t_cap_us: capture time of the frame [us].
        views: time-aligned views ``I_t``, shape ``(B_v, C, H, W)``, float32 in ``[0, 1]``.
        state: raw proprioceptive state ``S_t``, shape ``(d_s,)``, float32; goal and
            efference slots are filled by the embodiment adapter.
        pose: vehicle pose at capture time.
    """

    t_cap_us: int
    views: npt.NDArray[np.float32]
    state: npt.NDArray[np.float32]
    pose: Pose


class StepFlags(enum.IntFlag):
    """Per-decision flags written to the episodic log (Section 2.3)."""

    NONE = 0
    INTERRUPT = 1
    SHIELD_ACTIVE = 2
    MILESTONE = 4
    CORTICAL = 8
    CONTACT = 16
    RECOVERY = 32
    HOLD = 64
    RESERVOIR = 128
    SUBGOAL_SWITCH = 256
    EPISODE = 512


#: Flags that make a step salient for the thalamic routing gate.
SALIENT_FLAGS: StepFlags = (
    StepFlags.INTERRUPT
    | StepFlags.SHIELD_ACTIVE
    | StepFlags.MILESTONE
    | StepFlags.CORTICAL
    | StepFlags.CONTACT
    | StepFlags.RECOVERY
    | StepFlags.SUBGOAL_SWITCH
    | StepFlags.EPISODE
)


@dataclass(frozen=True, slots=True, eq=False)
class StepRecord:
    """Record ``(z_t, S_t, u_t, a_exe_t, sigma_bar_t, flags_t)`` appended to ``M`` (Section 2.3).

    Attributes:
        t_us: decision time [us].
        z: latent, shape ``(d,)``, FP16.
        state: proprioceptive state, shape ``(d_s,)``, float32.
        u: primitive token.
        a_exe: executed command at the decision, shape ``(d_a,)``, FP16.
        sigma_bar: filtered dispersion, dimensionless.
        flags: step flags.
        m: milestone pointer.
        epoch: interrupt epoch ``j`` at the decision.
        k: sequence number of the active goal packet (0 when there is none).
        free_range_m: free range per azimuth sector from ``b_t``, shape ``(n_sectors,)``, or
            ``None``; rule guards range over it (Eq. 18), so replay needs it.
        retrace: the shield reported a retrace path.
    """

    t_us: int
    z: FloatArray
    state: FloatArray
    u: int
    a_exe: FloatArray
    sigma_bar: float
    flags: StepFlags
    m: int
    epoch: int
    k: int = 0
    free_range_m: FloatArray | None = None
    retrace: bool = False


@dataclass(frozen=True, slots=True)
class ComputeConfig:
    """Configuration ``chi = (p, K, n_e, f_d)`` of Section 3.2.

    Attributes:
        power_mode: name of the power mode ``p``.
        euler_steps: solver steps ``K``.
        ensemble_heads: active forward heads ``n_e``.
        decision_divider: decisions run every ``decision_divider``-th decision tick, so the
            decision rate is ``f_d / decision_divider`` and stays nested in the tick clock.
    """

    power_mode: str
    euler_steps: int
    ensemble_heads: int
    decision_divider: int = 1

    def __post_init__(self) -> None:
        if self.euler_steps < 1 or self.ensemble_heads < 1 or self.decision_divider < 1:
            raise ValueError(f"invalid compute configuration: {self}")


@dataclass(frozen=True, slots=True)
class GovernorSettings:
    """What the hypothalamus publishes every ``T_g`` (the gray arrows of Fig. 1).

    Attributes:
        t_us: time of the governor step [us].
        chi: selected compute configuration.
        speed_cap_mps: speed cap ``v_bar_t`` [m/s]; the brainstem turns it into ``alpha_allo``.
        theta_w: wake threshold of the LC-NE gate (Eq. 27).
        mu_e: energy price ``mu_E`` [1/J].
        cortical_passes_per_s: cortical weight passes per second allowed by Proposition 1.
        budget_infeasible: no admissible configuration exists (cause ``BUDGET``).
        consolidation_due: sleep pressure is above threshold and the platform is idle.
    """

    t_us: int
    chi: ComputeConfig
    speed_cap_mps: float
    theta_w: float
    mu_e: float = 0.0
    cortical_passes_per_s: float = 0.0
    budget_infeasible: bool = False
    consolidation_due: bool = False

    def __post_init__(self) -> None:
        if self.speed_cap_mps < 0.0 or self.cortical_passes_per_s < 0.0:
            raise ValueError("speed cap and cortical budget must be non-negative")
