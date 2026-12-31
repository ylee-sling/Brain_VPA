# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""The cortical contract (Milestone 17): what the subcortex shows the cortex beside ``I_j``.

Paper anchors
-------------
* Eq. (9): the cortex plans from the instruction and the snapshot ``I_snap``. Eq. (12) carries
  the snapshot's latent; :class:`CortexSnapshot` carries what belongs to the same frame: its
  capture time, the pose it was captured at, ``S_t``, ``b_t``, the subcortex's status
  (:class:`SubcorticalStatus`) and the frame itself.
* Section 2.4 and J3: every message carries its capture time. A planner that answers seconds
  later anchors what it proposes to the pose of a frame it was shown (:func:`anchor_waypoint`),
  never to the pose the vehicle has when the answer arrives.
* Eq. (12), ``keyframes``: a time-stamped latent and a handle to a frame the subcortex still
  holds (:class:`~brain_vpa.contracts.packets.Keyframe`). The handle is the ``frame_id`` of a
  :class:`CortexSnapshot`.

The snapshot window
-------------------
The fast loop writes one :class:`SnapshotWindow` per decision into a single-writer mailbox: the
newest decision's snapshot and, for each of the last interrupts, the snapshot of the decision
that raised it with the snapshots of its keyframes (:class:`InterruptContext`). One reference
store replaces the whole window, so a reader never pairs a latent with the pose of another
decision; and the window is published before the interrupt is raised, so whoever holds ``I_j``
finds its context.

Rules
-----
Those of :mod:`brain_vpa.contracts.packets`: validation at construction, no implicit casts,
immutable payloads, integer microseconds. One exception: a frame (``views``) is kept by
reference as a read-only view, neither copied nor scanned, because it is the one large array of
a decision (``B_v x C x H x W`` float32). An embodiment must not write to an observation it has
handed over, which the decision trace already assumes.

Eqs. (11) and (12) are unchanged: nothing in this module travels on a bus.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from .clock import as_count, as_duration_us, as_timestamp_us
from .packets import (
    FloatArray,
    InterfaceSpec,
    InterruptCause,
    InterruptPacket,
    PacketValidationError,
    ShieldConstraintSummary,
)
from .world import F64, Pose

__all__ = [
    "CORTICAL_CONTRACT_VERSION",
    "MAX_INTERRUPT_CONTEXTS",
    "MAX_LADDER_LEVEL",
    "CortexSnapshot",
    "InterruptContext",
    "PlanVerdict",
    "SnapshotWindow",
    "SubcorticalStatus",
    "TaskSpec",
    "anchor_waypoint",
    "heading_offset",
]

#: Version of the contract in this module. A planner written against these types names the
#: version it reads, and a tape of requests carries it, so that a later change of a field is a
#: visible change of the contract.
CORTICAL_CONTRACT_VERSION: Final[int] = 1
#: Interrupts whose context a window keeps. One interrupt is outstanding at a time and the
#: cortex side reads the window within one of its polls, so the newest one is what is read; the
#: margin covers a reader that was held up.
MAX_INTERRUPT_CONTEXTS: Final[int] = 4
#: The escalation ladder's levels are L0 to L4 (Section 3.4.2, A5).
MAX_LADDER_LEVEL: Final[int] = 4

_F16: Final[np.dtype[Any]] = np.dtype(np.float16)
_F32: Final[np.dtype[Any]] = np.dtype(np.float32)
_F64: Final[np.dtype[Any]] = np.dtype(np.float64)


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------
def _count(value: object, name: str, *, minimum: int = 0) -> int:
    try:
        return as_count(value, name, minimum=minimum)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PacketValidationError(str(exc)) from None


def _timestamp(value: object, name: str) -> int:
    try:
        return as_timestamp_us(value, name)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PacketValidationError(str(exc)) from None


def _span(value: object, name: str, *, allow_zero: bool = True) -> int:
    try:
        return as_duration_us(value, name, allow_zero=allow_zero)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PacketValidationError(str(exc)) from None


def _flag(value: object, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise PacketValidationError(f"{name}: expected bool, got {type(value).__name__}")
    return bool(value)


def _real(value: object, name: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise PacketValidationError(f"{name}: expected a real number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise PacketValidationError(f"{name}: must be finite, got {result}")
    if minimum is not None and result < minimum:
        raise PacketValidationError(f"{name}: must be >= {minimum}, got {result}")
    return result


def _vector(value: object, name: str, *, dtypes: tuple[np.dtype[Any], ...]) -> npt.NDArray[Any]:
    """A private read-only copy of a finite rank-1 array of one of ``dtypes`` (no casts)."""
    if not isinstance(value, np.ndarray):
        raise PacketValidationError(f"{name}: expected numpy.ndarray, got {type(value).__name__}")
    if value.dtype not in dtypes:
        allowed = " or ".join(str(d) for d in dtypes)
        raise PacketValidationError(
            f"{name}: dtype {value.dtype} is not allowed (expected {allowed}; no implicit casts)"
        )
    if value.ndim != 1 or value.shape[0] < 1:
        raise PacketValidationError(f"{name}: expected a non-empty vector, got shape {value.shape}")
    if not bool(np.isfinite(value).all()):
        raise PacketValidationError(f"{name}: contains NaN or infinity")
    frozen = np.array(value, dtype=value.dtype, order="C", copy=True)
    frozen.setflags(write=False)
    return frozen


def _frame(value: object, name: str) -> npt.NDArray[np.float32]:
    """A read-only view of a frame ``(B_v, C, H, W)`` float32: the pixels are shared with the
    caller's array, neither copied nor scanned."""
    if not isinstance(value, np.ndarray):
        raise PacketValidationError(f"{name}: expected numpy.ndarray, got {type(value).__name__}")
    if value.dtype != _F32:
        raise PacketValidationError(f"{name}: dtype {value.dtype} is not float32 (no casts)")
    if value.ndim != 4 or 0 in value.shape:
        raise PacketValidationError(
            f"{name}: expected (views, channels, height_px, width_px), got shape {value.shape}"
        )
    frame: npt.NDArray[np.float32] = value.view()
    frame.setflags(write=False)
    return frame


# ---------------------------------------------------------------------------
# Capture-time anchoring
# ---------------------------------------------------------------------------
def _rotation(yaw_rad: float) -> F64:
    """Rotation about +z by ``yaw_rad``: heading-frame vectors to the odometry frame (the
    operations of ``numerics.rot_z``, which this layer cannot import)."""
    c, s = float(np.cos(yaw_rad)), float(np.sin(yaw_rad))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _wrap(angle_rad: float) -> float:
    """``angle_rad`` wrapped to ``[-pi, pi)``."""
    return float((angle_rad + np.pi) % (2.0 * np.pi) - np.pi)


def _finite(value: npt.ArrayLike, name: str, shape: tuple[int, ...]) -> F64:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not bool(np.isfinite(array).all()):
        raise PacketValidationError(f"{name}: expected a finite array of shape {shape}")
    return array


def heading_offset(pose: Pose, waypoint: npt.ArrayLike) -> F64:
    """An odometry-frame waypoint as seen from ``pose``.

    The heading frame of a pose is the odometry frame (z up) turned about +z by the pose's yaw
    and moved to its position: x forward, y to the left, z up. Roll and pitch do not enter.

    Args:
        pose: the pose the waypoint is seen from (a frame's capture pose).
        waypoint: ``(x, y, z, yaw)`` in the odometry frame [m, m, m, rad].

    Returns:
        ``(forward, left, up, dyaw)`` [m, m, m, rad], float64, ``dyaw`` in ``[-pi, pi)``: the
        quadrotor embodiment's goal feature before its cast to float32, by the same operations.
    """
    target = _finite(waypoint, "waypoint", (4,))
    offset = _rotation(pose.yaw_rad).T @ (target[:3] - pose.position_m)
    return np.array([*offset, _wrap(float(target[3]) - pose.yaw_rad)], dtype=np.float64)


def anchor_waypoint(pose: Pose, offset_m: npt.ArrayLike, *, relative_yaw_rad: float = 0.0) -> F64:
    """The odometry-frame waypoint of an offset given in the heading frame of ``pose``: the
    inverse of :func:`heading_offset`.

    A planner that was shown a frame states where to go relative to that frame. Anchoring at
    the frame's capture pose gives a waypoint that stays where it is while the vehicle moves
    (it is in the odometry frame, as every goal feature of a packet), so it is applied once and
    nothing is transformed again when the plan arrives. Anchoring at any later pose displaces
    the waypoint by what the vehicle has travelled and turned since the frame.

    Args:
        pose: the capture pose of the frame the offset refers to.
        offset_m: ``(forward, left, up)`` [m].
        relative_yaw_rad: the waypoint's yaw relative to the pose's heading [rad].

    Returns:
        ``(x, y, z, yaw)`` in the odometry frame [m, m, m, rad], float64, yaw in ``[-pi, pi)``.
    """
    offset = _finite(offset_m, "offset_m", (3,))
    turn = _real(relative_yaw_rad, "relative_yaw_rad")
    position = pose.position_m + _rotation(pose.yaw_rad) @ offset
    return np.array([*position, _wrap(pose.yaw_rad + turn)], dtype=np.float64)


# ---------------------------------------------------------------------------
# One decision as the cortex may see it
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True, kw_only=True)
class SubcorticalStatus:
    """Where the subcortex stands at one decision: the plan, the ladder and the wake gate.

    Attributes:
        k: sequence number of the active goal packet (0 without one).
        m: milestone pointer ``m_t`` (1-based; 0 without a plan). While a recovery rule runs
            (``in_rule``) it points into the rule's body.
        n_milestones: ``M`` of the plan the pointer belongs to (0 without a plan).
        level: level of the escalation ladder after this decision, 0 (L0) to 4 (L4).
        attempt: attempt within the level (1-based; 0 at L0 and L4).
        waiting: the subcortex holds for a cortical replan (L3) and has not been answered.
        hold: this decision published a hold (a chunk of zeros).
        complete: the plan's last gate has fired.
        terminal: the ladder reached L4: terminal safe behavior, operator requested.
        in_rule: the body of a consolidated recovery rule is running (L2).
        backoffs: shield back-off cycles since the last progress event, ``n_bo`` of Eq. (27).
        since_progress_us: time since the last progress event of the ladder (A5) [us].
        dwell_us: time on the current milestone [us] (0 without a plan).
        dwell_timeout_us: its dwell timeout ``T_dw^(m)`` [us] (0 without a plan).
        u: primitive token of this decision (0 on a hold).
        sigma_bar: filtered ensemble dispersion (Eq. 5), dimensionless, ``>= 0``.
        ood: thalamic out-of-distribution score ``o_t`` (1 is the edge of the support).
        surprise: LC-NE score ``s_LC`` of Eq. (27).
        theta_w: wake threshold in force (Eq. 27).
        shield_active: the shield altered a command since the previous decision.
    """

    k: int
    m: int
    n_milestones: int
    level: int
    attempt: int
    waiting: bool
    hold: bool
    complete: bool
    terminal: bool
    in_rule: bool
    backoffs: int
    since_progress_us: int
    dwell_us: int
    dwell_timeout_us: int
    u: int
    sigma_bar: float
    ood: float
    surprise: float
    theta_w: float
    shield_active: bool

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        for name in ("k", "m", "n_milestones", "level", "attempt", "backoffs", "u"):
            set_(self, name, _count(getattr(self, name), name))
        if self.level > MAX_LADDER_LEVEL:
            raise PacketValidationError(f"level: the ladder ends at L{MAX_LADDER_LEVEL}")
        if self.m > self.n_milestones:
            raise PacketValidationError(f"m={self.m} exceeds n_milestones={self.n_milestones}")
        for name in ("since_progress_us", "dwell_us", "dwell_timeout_us"):
            set_(self, name, _span(getattr(self, name), name))
        for name in ("waiting", "hold", "complete", "terminal", "in_rule", "shield_active"):
            set_(self, name, _flag(getattr(self, name), name))
        set_(self, "sigma_bar", _real(self.sigma_bar, "sigma_bar", minimum=0.0))
        for name in ("ood", "surprise", "theta_w"):
            set_(self, name, _real(getattr(self, name), name))


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class CortexSnapshot:
    """One decision's frame with everything that was true at its capture and its decision.

    Attributes:
        frame_id: handle of the frame: the decision tick it was captured at. It is the
            ``frame_id`` of the keyframe this decision leaves in ``I_j``, if it leaves one.
        t_cap_us: capture time of the frame [us].
        t_decide_us: time of the decision that used it [us]; the ``t`` of an interrupt it
            raised.
        z: latent ``z_t`` of the frame, shape ``(d,)``, latent dtype.
        pose: vehicle pose at capture, in the odometry frame.
        state: ``S_t`` as the models received it, shape ``(d_s,)`` float32 (for the quadrotor
            its goal slots hold the active waypoint's offset in the frame's heading frame).
        waypoint: goal feature of the active milestone as the packet carries it, shape
            ``(d_goal_feature,)`` float32 (quadrotor: ``(x, y, z, yaw)`` in the odometry frame
            [m, m, m, rad]), or ``None`` without one.
        b: shield constraint summary ``b_t`` at the decision.
        status: the subcortex's status after the decision.
        views: the frame ``I_t``, shape ``(B_v, C, H, W)`` float32 in ``[0, 1]``, shared with
            the observation and read-only; ``None`` when it is not passed on.
    """

    frame_id: int
    t_cap_us: int
    t_decide_us: int
    z: FloatArray
    pose: Pose
    state: FloatArray
    waypoint: FloatArray | None
    b: ShieldConstraintSummary
    status: SubcorticalStatus
    views: npt.NDArray[np.float32] | None = None

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        set_(self, "frame_id", _count(self.frame_id, "frame_id"))
        set_(self, "t_cap_us", _timestamp(self.t_cap_us, "t_cap_us"))
        set_(self, "t_decide_us", _timestamp(self.t_decide_us, "t_decide_us"))
        set_(self, "z", _vector(self.z, "z", dtypes=(_F16, _F32)))
        set_(self, "state", _vector(self.state, "state", dtypes=(_F32,)))
        if self.waypoint is not None:
            set_(self, "waypoint", _vector(self.waypoint, "waypoint", dtypes=(_F32,)))
        if not isinstance(self.pose, Pose):
            raise PacketValidationError(f"pose: expected Pose, got {type(self.pose).__name__}")
        if not isinstance(self.b, ShieldConstraintSummary):
            raise PacketValidationError(
                f"b: expected ShieldConstraintSummary, got {type(self.b).__name__}"
            )
        if not isinstance(self.status, SubcorticalStatus):
            raise PacketValidationError(
                f"status: expected SubcorticalStatus, got {type(self.status).__name__}"
            )
        if self.views is not None:
            set_(self, "views", _frame(self.views, "views"))

    def without_views(self) -> CortexSnapshot:
        """This snapshot without its frame (for a planner that reads no images)."""
        if self.views is None:
            return self
        return CortexSnapshot(
            frame_id=self.frame_id,
            t_cap_us=self.t_cap_us,
            t_decide_us=self.t_decide_us,
            z=self.z,
            pose=self.pose,
            state=self.state,
            waypoint=self.waypoint,
            b=self.b,
            status=self.status,
        )

    def spec_violation(self, spec: InterfaceSpec) -> str | None:
        """First mismatch against ``spec``, or ``None`` if the snapshot conforms."""
        if self.z.dtype != spec.latent_dtype:
            return f"latent dtype {self.z.dtype} != {spec.latent_dtype}"
        if self.z.shape != (spec.d_latent,):
            return f"z shape {self.z.shape} != ({spec.d_latent},)"
        if self.state.shape != (spec.d_state,):
            return f"state shape {self.state.shape} != ({spec.d_state},)"
        if self.waypoint is not None and self.waypoint.shape != (spec.d_goal_feature,):
            return f"waypoint shape {self.waypoint.shape} != ({spec.d_goal_feature},)"
        if self.status.m > spec.max_milestones:
            return f"m={self.status.m} exceeds max_milestones={spec.max_milestones}"
        if self.views is not None and self.views.shape != (spec.n_views, *spec.obs_shape):
            return f"views shape {self.views.shape} != {(spec.n_views, *spec.obs_shape)}"
        return self.b.spec_violation(spec)

    def check_spec(self, spec: InterfaceSpec) -> None:
        violation = self.spec_violation(spec)
        if violation is not None:
            raise PacketValidationError(f"CortexSnapshot frame {self.frame_id}: {violation}")


def _snapshots(value: object, name: str) -> tuple[CortexSnapshot, ...]:
    if not isinstance(value, (tuple, list)):
        raise PacketValidationError(f"{name}: expected a tuple or list of CortexSnapshot")
    snapshots = tuple(value)
    if not all(isinstance(snapshot, CortexSnapshot) for snapshot in snapshots):
        raise PacketValidationError(f"{name}: every entry must be a CortexSnapshot")
    return snapshots


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class InterruptContext:
    """What the fast loop knew when it raised an interrupt: the context of one ``I_j``.

    The I-bus assigns the epoch, so a context is found by the time of its raising decision,
    which is ``I_j``'s ``t`` (one decision raises at most one interrupt).

    Attributes:
        t_us: time of the raising decision [us]; equals ``snapshot.t_decide_us``.
        cause: the cause the interrupt carries.
        origin: why it was requested, as ``"kind:detail"`` (``"gate:NOVEL"``,
            ``"timeout:STALL"``, ``"refusal:LATENT_STALE"``): the I-bus carries the cause only,
            and a fresh interrupt after a refused plan repeats the cause of the one before it.
        snapshot: the raising decision; its latent is ``I_j``'s ``z_t``.
        keyframes: the snapshots of ``I_j``'s keyframes, in their order (oldest first): one for
            each keyframe that carries a frame handle (``frame_id >= 0``). A keyframe without
            one (``-1``) has no snapshot.
    """

    t_us: int
    cause: InterruptCause
    origin: str
    snapshot: CortexSnapshot
    keyframes: tuple[CortexSnapshot, ...] = ()

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        set_(self, "t_us", _timestamp(self.t_us, "t_us"))
        if not isinstance(self.cause, InterruptCause):
            raise PacketValidationError(
                f"cause: expected InterruptCause (the set C), got {type(self.cause).__name__}"
            )
        if not isinstance(self.origin, str) or not self.origin:
            raise PacketValidationError("origin: expected a non-empty string")
        if not isinstance(self.snapshot, CortexSnapshot):
            raise PacketValidationError(
                f"snapshot: expected CortexSnapshot, got {type(self.snapshot).__name__}"
            )
        if self.snapshot.t_decide_us != self.t_us:
            raise PacketValidationError(
                f"snapshot: decided at {self.snapshot.t_decide_us} us, the interrupt at "
                f"{self.t_us} us"
            )
        keyframes = _snapshots(self.keyframes, "keyframes")
        for frame in keyframes:
            if frame.t_cap_us > self.t_us:
                raise PacketValidationError(
                    f"keyframes: capture time {frame.t_cap_us} us is newer than t={self.t_us} us"
                )
        set_(self, "keyframes", keyframes)

    def matches(self, interrupt: InterruptPacket) -> bool:
        """Whether this is the context of ``interrupt``: the same decision, cause and latent,
        and one snapshot for each of its keyframes that carries a frame handle (by capture time
        and handle, in order)."""
        if interrupt.t_us != self.t_us or interrupt.cause is not self.cause:
            return False
        z = self.snapshot.z
        if interrupt.z.dtype != z.dtype or not np.array_equal(interrupt.z, z):
            return False
        handled = [frame for frame in interrupt.keyframes if frame.frame_id >= 0]
        if len(handled) != len(self.keyframes):
            return False
        return all(
            packet.t_cap_us == mine.t_cap_us and packet.frame_id == mine.frame_id
            for packet, mine in zip(handled, self.keyframes, strict=True)
        )


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class SnapshotWindow:
    """What the fast loop publishes for the cortex side once per decision (module docstring).

    Attributes:
        newest: the snapshot of the last decision; ``None`` before the first.
        interrupts: contexts of the last interrupts, oldest first, at most
            ``MAX_INTERRUPT_CONTEXTS``.
    """

    newest: CortexSnapshot | None = None
    interrupts: tuple[InterruptContext, ...] = ()

    def __post_init__(self) -> None:
        if self.newest is not None and not isinstance(self.newest, CortexSnapshot):
            raise PacketValidationError(
                f"newest: expected CortexSnapshot, got {type(self.newest).__name__}"
            )
        raw: object = self.interrupts
        if not isinstance(raw, (tuple, list)):
            raise PacketValidationError("interrupts: expected a tuple or list of InterruptContext")
        contexts = tuple(raw)
        if len(contexts) > MAX_INTERRUPT_CONTEXTS:
            raise PacketValidationError(
                f"interrupts: {len(contexts)} contexts, the window keeps {MAX_INTERRUPT_CONTEXTS}"
            )
        if not all(isinstance(context, InterruptContext) for context in contexts):
            raise PacketValidationError("interrupts: every entry must be an InterruptContext")
        object.__setattr__(self, "interrupts", contexts)

    def context_at(self, t_us: int) -> InterruptContext | None:
        """The context of the interrupt raised at ``t_us`` (the newest one, should two share a
        time), or ``None`` when the window no longer holds it."""
        for context in reversed(self.interrupts):
            if context.t_us == t_us:
                return context
        return None

    def context_for(self, interrupt: InterruptPacket) -> InterruptContext | None:
        """The context of ``interrupt``, or ``None`` when the window does not hold one that
        matches it (:meth:`InterruptContext.matches`)."""
        context = self.context_at(interrupt.t_us)
        return context if context is not None and context.matches(interrupt) else None


# ---------------------------------------------------------------------------
# The task beside its instruction
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class TaskSpec:
    """What the operator asked for, as far as it is stated outside language: ``x_lang`` of
    Eq. (9) with the metric frame of the mission.

    Attributes:
        instruction: the instruction in natural language.
        goals: the mission's goal poses in order, shape ``(G, 4)`` float64, ``(x, y, z, yaw)``
            in the odometry frame [m, m, m, rad]; ``None`` for a task without metric goals.
        fence_radius_m: horizontal fence around the odometry origin [m]; ``None`` if unknown.
        altitude_band_m: lowest and highest altitude relative to the odometry origin [m];
            ``None`` if unknown.
        time_budget_us: time the task may take [us]; ``None`` if unbounded.
    """

    instruction: str
    goals: F64 | None = None
    fence_radius_m: float | None = None
    altitude_band_m: tuple[float, float] | None = None
    time_budget_us: int | None = None

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        if not isinstance(self.instruction, str) or not self.instruction.strip():
            raise PacketValidationError("instruction: expected a non-empty string")
        if self.goals is not None:
            raw: object = self.goals
            if not isinstance(raw, np.ndarray) or raw.dtype != _F64:
                raise PacketValidationError("goals: expected a float64 numpy.ndarray (no casts)")
            if raw.ndim != 2 or raw.shape[0] < 1 or raw.shape[1] != 4:
                raise PacketValidationError(f"goals: expected shape (G, 4), got {raw.shape}")
            if not bool(np.isfinite(raw).all()):
                raise PacketValidationError("goals: contains NaN or infinity")
            goals = np.array(raw, dtype=np.float64, order="C", copy=True)
            goals.setflags(write=False)
            set_(self, "goals", goals)
        if self.fence_radius_m is not None:
            radius = _real(self.fence_radius_m, "fence_radius_m")
            if radius <= 0.0:
                raise PacketValidationError(f"fence_radius_m: must be > 0, got {radius}")
            set_(self, "fence_radius_m", radius)
        if self.altitude_band_m is not None:
            band: object = self.altitude_band_m
            if not isinstance(band, (tuple, list)) or len(band) != 2:
                raise PacketValidationError("altitude_band_m: expected (lowest, highest)")
            low = _real(band[0], "altitude_band_m[0]")
            high = _real(band[1], "altitude_band_m[1]")
            if not low < high:
                raise PacketValidationError(f"altitude_band_m: {low} is not below {high}")
            set_(self, "altitude_band_m", (low, high))
        if self.time_budget_us is not None:
            budget = _span(self.time_budget_us, "time_budget_us", allow_zero=False)
            set_(self, "time_budget_us", budget)


@dataclass(frozen=True, slots=True, kw_only=True)
class PlanVerdict:
    """The D-bus's verdict on one of the cortex's plans, as the next request carries it back
    (the contract's ``feedback``, Milestone 17 phase C): without it a planner cannot tell a
    refused plan from one that is flying, nor learn why a plan was refused.

    Attributes:
        k: the goal packet's sequence number.
        ack: the epoch the plan answered.
        t_us: time of the verdict [us].
        verdict: ``"ack"``, or the refusal's reason (a ``NackReason`` value, e.g.
            ``"latent_stale"``).
        d_stale: ``D_stale`` of Eq. (37) if the D-bus evaluated it, else ``None``.
        retrieved: the milestones (0-based) whose projected goal the composer replaced by
            retrieval because it fell outside the latent support (G1).
        detail: the D-bus's explanation of a refusal.
    """

    k: int
    ack: int
    t_us: int
    verdict: str
    d_stale: float | None = None
    retrieved: tuple[int, ...] = ()
    detail: str = ""

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        set_(self, "k", _count(self.k, "k"))
        set_(self, "ack", _count(self.ack, "ack"))
        set_(self, "t_us", _timestamp(self.t_us, "t_us"))
        if not isinstance(self.verdict, str) or not self.verdict:
            raise PacketValidationError("verdict: expected 'ack' or a refusal's reason")
        if self.d_stale is not None:
            set_(self, "d_stale", _real(self.d_stale, "d_stale", minimum=0.0))
        retrieved: object = self.retrieved
        if not isinstance(retrieved, tuple):
            raise PacketValidationError("retrieved: expected a tuple of milestone indices")
        set_(self, "retrieved", tuple(_count(i, "retrieved[i]") for i in retrieved))
        if not isinstance(self.detail, str):
            raise PacketValidationError("detail: expected a string")

    @property
    def accepted(self) -> bool:
        return self.verdict == "ack"
