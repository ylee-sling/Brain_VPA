# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Typed payloads of the three Brain-VPA buses (contracts, M1).

Paper anchors
-------------
* Table 3: tensor interface of the fast loop -> :class:`InterfaceSpec`.
* Eq. (11): goal packet ``G_k`` -> :class:`GoalPacket` (D-bus).
* Table 4: X-bus payload ``<t_cap, u_t, A_t, sigma_bar_{t+nu}, H_t>`` -> :class:`ExecutionChunk`.
* Eq. (12): interrupt packet ``I_j`` -> :class:`InterruptPacket` (I-bus), with the cause set
  ``C`` of Section 2.5 -> :class:`InterruptCause`, the shield summary ``b_t`` of
  Section 3.4.2 (A3) -> :class:`ShieldConstraintSummary`, and ``(E_t, Theta_t)`` ->
  :class:`EnergyThermalState`.

Rules that every payload obeys
------------------------------
* Validation happens at construction. A malformed packet cannot exist, so a bus never has
  to defend against one ("sender ensures: well-typed packet", Table 4).
* No implicit casts. An array must already have the declared dtype; a ``float64`` latent
  is an error, not a silent conversion.
* Payloads are immutable. Arrays are copied on construction and marked read-only, which
  is what makes it safe to pass a packet between threads by reference without a lock.
* Times are integer microseconds from the one monotonic clock (``*_us``). Other units are
  spelled in the field name: ``_m``, ``_rad``, ``_j`` (joule), ``_c`` (degree Celsius),
  ``_mps``.
* Internal consistency is checked here; conformance to a concrete embodiment is checked
  against an :class:`InterfaceSpec` by ``spec_violation`` / ``check_spec``.

Fields the paper names but does not enumerate (the allostatic envelope ``B``, the
``keyframes`` entry of ``I_j``, the conjunctive form of ``Gamma``) are fixed here as the
smallest schema consistent with the text; each class says so in its docstring.
"""

from __future__ import annotations

import enum
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from .clock import as_count, as_duration_us, as_timestamp_us

__all__ = [
    "QUADROTOR_STATE_LABELS",
    "AllostaticEnvelope",
    "BoolArray",
    "EnergyThermalState",
    "ExecutionChunk",
    "FloatArray",
    "GoalPacket",
    "Int64Array",
    "InterfaceSpec",
    "InterruptCause",
    "InterruptPacket",
    "Keyframe",
    "PacketValidationError",
    "ShieldConstraintSummary",
    "SymbolicPrecondition",
    "manipulator_spec",
    "quadrotor_px4_sitl_spec",
]

FloatArray = npt.NDArray[np.floating[Any]]
BoolArray = npt.NDArray[np.bool_]
Int64Array = npt.NDArray[np.int64]

_F16: Final[np.dtype[Any]] = np.dtype(np.float16)
_F32: Final[np.dtype[Any]] = np.dtype(np.float32)
_I64: Final[np.dtype[Any]] = np.dtype(np.int64)
_BOOL: Final[np.dtype[Any]] = np.dtype(np.bool_)
#: dtypes a latent or an action tensor may have; the spec selects one of them.
_NET_DTYPES: Final[tuple[np.dtype[Any], ...]] = (_F16, _F32)
_ABSOLUTE_ZERO_C: Final[float] = -273.15


class PacketValidationError(ValueError):
    """A payload is malformed or does not conform to the interface specification."""


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------
def _array(
    value: object,
    name: str,
    *,
    dtypes: tuple[np.dtype[Any], ...],
    ndim: int,
    finite: bool = True,
) -> npt.NDArray[Any]:
    """Check type, dtype, rank and finiteness; return a private read-only C-order copy."""
    if not isinstance(value, np.ndarray):
        raise PacketValidationError(f"{name}: expected numpy.ndarray, got {type(value).__name__}")
    if value.dtype not in dtypes:
        allowed = " or ".join(str(d) for d in dtypes)
        raise PacketValidationError(
            f"{name}: dtype {value.dtype} is not allowed (expected {allowed}; no implicit casts)"
        )
    if value.ndim != ndim:
        raise PacketValidationError(f"{name}: expected rank {ndim}, got shape {value.shape}")
    if finite and value.dtype.kind == "f" and not bool(np.isfinite(value).all()):
        raise PacketValidationError(f"{name}: contains NaN or infinity")
    frozen = np.array(value, dtype=value.dtype, order="C", copy=True)
    frozen.setflags(write=False)
    return frozen


def _real(
    value: object,
    name: str,
    *,
    minimum: float | None = None,
    strict: bool = False,
    maximum: float | None = None,
) -> float:
    """A finite real scalar as a Python float, optionally bounded."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise PacketValidationError(f"{name}: expected a real number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise PacketValidationError(f"{name}: must be finite, got {result}")
    if minimum is not None and (result <= minimum if strict else result < minimum):
        bound = ">" if strict else ">="
        raise PacketValidationError(f"{name}: must be {bound} {minimum}, got {result}")
    if maximum is not None and result > maximum:
        raise PacketValidationError(f"{name}: must be <= {maximum}, got {result}")
    return result


def _flag(value: object, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise PacketValidationError(f"{name}: expected bool, got {type(value).__name__}")
    return bool(value)


def _timestamp(value: object, name: str) -> int:
    try:
        return as_timestamp_us(value, name)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PacketValidationError(str(exc)) from None


def _duration(value: object, name: str) -> int:
    try:
        return as_duration_us(value, name)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PacketValidationError(str(exc)) from None


def _count(value: object, name: str, *, minimum: int = 0) -> int:
    try:
        return as_count(value, name, minimum=minimum)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PacketValidationError(str(exc)) from None


# ---------------------------------------------------------------------------
# Interface specification (Table 3)
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True, kw_only=True)
class InterfaceSpec:
    """Tensor interface of one embodiment (Table 3) plus the bounds of the bus payloads.

    Attributes:
        name: embodiment identifier.
        obs_shape: one view of ``I_t`` as ``(channels, height_px, width_px)``.
        n_views: time-aligned views ``B_v`` fused by ``W_cc`` (Eq. 2).
        d_latent: latent dimension ``d``.
        d_text: text-code dimension ``d_c``.
        d_state: proprioceptive state dimension ``d_s``.
        d_action: action dimension ``d_a``.
        n_primitives: primitive vocabulary size ``N_u``. Grows by one per consolidated
            skill (Section 3.1), so a spec belongs to one registry version.
        d_primitive_embed: width ``d_u`` of ``Embed(u_t)``.
        horizon_knots: chunk length ``H`` [knots].
        knot_spacing_us: knot spacing ``Delta`` [us].
        n_ensemble: forward-model heads ``N_e``.
        max_milestones: upper bound on ``M`` in a goal packet.
        sigma_window: samples ``L + 1`` of ``sigma_bar_{t-L:t}`` carried by ``I_j``.
        n_sectors: azimuth sectors of the free-range histogram in ``b_t`` (0 if the
            embodiment has none).
        max_barrier_points: upper bound on barrier points in ``b_t``.
        max_keyframes: upper bound on keyframes in ``I_j``.
        n_shield_param_sets: size ``|Xi|`` of the pre-verified shield parameter set.
        action_labels: name of each action channel, length ``d_a``.
        action_units: unit of each action channel, length ``d_a``.
        latent_dtype: dtype of latents and text codes (FP16 by the precision policy).
        action_dtype: dtype of action chunks (FP16 by the precision policy).
        state_dtype: dtype of the proprioceptive state. FP32: FP16 resolves only 6 cm at
            100 m and must not carry odometry.
    """

    name: str
    obs_shape: tuple[int, int, int]
    n_views: int
    d_latent: int
    d_text: int
    d_state: int
    d_action: int
    n_primitives: int
    d_primitive_embed: int
    horizon_knots: int
    knot_spacing_us: int
    n_ensemble: int
    max_milestones: int
    sigma_window: int
    n_sectors: int
    max_barrier_points: int
    max_keyframes: int
    n_shield_param_sets: int
    action_labels: tuple[str, ...]
    action_units: tuple[str, ...]
    latent_dtype: np.dtype[Any] = _F16
    action_dtype: np.dtype[Any] = _F16
    state_dtype: np.dtype[Any] = _F32
    d_goal_feature: int = 0
    action_frame: str = "body"
    state_labels: tuple[str, ...] = ()
    k1_excluded_state_idx: tuple[int, ...] = ()
    speed_channels: tuple[int, ...] = ()
    goal_state_idx: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("name must be a non-empty string")
        if len(self.obs_shape) != 3:
            raise ValueError(
                f"obs_shape must be (channels, height_px, width_px), got {self.obs_shape}"
            )
        object.__setattr__(
            self,
            "obs_shape",
            tuple(as_count(v, "obs_shape entry", minimum=1) for v in self.obs_shape),
        )
        for attr, minimum in (
            ("n_views", 1),
            ("d_latent", 1),
            ("d_text", 1),
            ("d_state", 1),
            ("d_action", 1),
            ("n_primitives", 1),
            ("d_primitive_embed", 1),
            ("horizon_knots", 1),
            ("n_ensemble", 1),
            ("max_milestones", 1),
            ("sigma_window", 1),
            ("n_sectors", 0),
            ("max_barrier_points", 0),
            ("max_keyframes", 0),
            ("n_shield_param_sets", 1),
        ):
            object.__setattr__(self, attr, as_count(getattr(self, attr), attr, minimum=minimum))
        object.__setattr__(
            self, "knot_spacing_us", as_duration_us(self.knot_spacing_us, "knot_spacing_us")
        )
        for attr in ("action_labels", "action_units"):
            entries = tuple(getattr(self, attr))
            if len(entries) != self.d_action or not all(isinstance(e, str) and e for e in entries):
                raise ValueError(f"{attr} must hold d_action={self.d_action} non-empty strings")
            object.__setattr__(self, attr, entries)
        for attr, allowed in (
            ("latent_dtype", _NET_DTYPES),
            ("action_dtype", _NET_DTYPES),
            ("state_dtype", (_F32,)),
        ):
            dtype = np.dtype(getattr(self, attr))
            if dtype not in allowed:
                raise ValueError(f"{attr}={dtype} is not one of {[str(d) for d in allowed]}")
            object.__setattr__(self, attr, dtype)
        object.__setattr__(self, "d_goal_feature", as_count(self.d_goal_feature, "d_goal_feature"))
        if not isinstance(self.action_frame, str) or not self.action_frame:
            raise ValueError("action_frame must be a non-empty string")
        labels = tuple(self.state_labels)
        if labels and len(labels) != self.d_state:
            raise ValueError(f"state_labels must hold d_state={self.d_state} entries")
        object.__setattr__(self, "state_labels", labels)
        for attr, bound in (
            ("k1_excluded_state_idx", self.d_state),
            ("speed_channels", self.d_action),
            ("goal_state_idx", self.d_state),
        ):
            indices = tuple(as_count(i, attr) for i in getattr(self, attr))
            if len(set(indices)) != len(indices) or any(i >= bound for i in indices):
                raise ValueError(f"{attr} must hold distinct indices below {bound}")
            object.__setattr__(self, attr, indices)
        if self.goal_state_idx and len(self.goal_state_idx) != self.d_goal_feature:
            raise ValueError("goal_state_idx must name d_goal_feature state slots, or be empty")

    @property
    def horizon_us(self) -> int:
        """Chunk horizon ``H * Delta`` [us]."""
        return self.horizon_knots * self.knot_spacing_us

    @property
    def solver_conditioning_dim(self) -> int:
        """Width of ``e_t = Concat(Embed(u_t), z_t, z_hat_{t+nu}, S_t, c_text)`` (Eq. 6):
        ``d_u + 2 d + d_s + d_c``. Routing K1 (Section 3.3.3) changes what ``S_t``
        contains, not this formula."""
        return self.d_primitive_embed + 2 * self.d_latent + self.d_state + self.d_text

    @property
    def k1_state_keep_idx(self) -> tuple[int, ...]:
        """Channels of ``S_t`` that may enter ``e_t`` under routing K1 (Section 3.3.3):
        everything except the efference copy and the measured velocity."""
        excluded = set(self.k1_excluded_state_idx)
        return tuple(i for i in range(self.d_state) if i not in excluded)

    @property
    def solver_conditioning_dim_k1(self) -> int:
        """Width of ``e_t`` under K1: ``d_u + 2 d + |kept S_t channels| + d_c``."""
        kept = self.d_state - len(self.k1_excluded_state_idx)
        return self.d_primitive_embed + 2 * self.d_latent + kept + self.d_text

    @property
    def speed_idx(self) -> tuple[int, ...]:
        """Action channels that carry translational speed (all channels if unset)."""
        return self.speed_channels or tuple(range(self.d_action))


#: Layout of the quadrotor state ``S_t in R^17``. The paper fixes only ``d_s = 17``; this
#: layout is a project decision (see DECISIONS.md). Channels 0-3 are measured velocity and
#: 13-16 the efference copy, the two groups that routing K1 keeps out of ``e_t``.
QUADROTOR_STATE_LABELS: Final[tuple[str, ...]] = (
    "v_x",
    "v_y",
    "v_z",
    "yaw_rate",
    "q_w",
    "q_x",
    "q_y",
    "q_z",
    "altitude",
    "goal_dx",
    "goal_dy",
    "goal_dz",
    "goal_dyaw",
    "abar_v_x",
    "abar_v_y",
    "abar_v_z",
    "abar_yaw_rate",
)


def quadrotor_px4_sitl_spec(
    *,
    name: str = "quadrotor_px4_sitl",
    n_primitives: int = 6,
    max_milestones: int = 8,
    sigma_window: int = 16,
    n_sectors: int = 12,
    max_barrier_points: int = 8,
    max_keyframes: int = 4,
    n_shield_param_sets: int = 4,
    latent_dtype: np.dtype[Any] = _F16,
    action_dtype: np.dtype[Any] = _F16,
) -> InterfaceSpec:
    """Primary embodiment: quadrotor UAV in PX4 SITL with the Aero-VPA column of Table 3.

    From the paper: RGB-D ``4 x 128 x 160``, ``d = 256``, ``N_u = 6``, ``Embed(u) in R^32``,
    ``A_t in R^{16 x 4}`` with ``Delta = 20 ms``, five forward heads, ``e_t in R^1073``.
    ``d_s = 17`` is the value that makes ``d_u + 2 d + d_s + d_c = 1073``.

    Not from the paper (deployment bounds, override as needed): ``max_milestones``,
    ``sigma_window``, ``n_sectors``, ``max_barrier_points``, ``max_keyframes``,
    ``n_shield_param_sets``, and the state layout ``QUADROTOR_STATE_LABELS``. Actions are
    ``(v_x, v_y, v_z, yaw_rate)`` in the body frame (m/s, rad/s). Optional goal features are
    waypoints ``(x, y, z, yaw)`` in the odometry frame, ``d_goal_feature = 4``.
    """
    return InterfaceSpec(
        name=name,
        obs_shape=(4, 128, 160),
        n_views=1,
        d_latent=256,
        d_text=512,
        d_state=17,
        d_action=4,
        n_primitives=n_primitives,
        d_primitive_embed=32,
        horizon_knots=16,
        knot_spacing_us=20_000,
        n_ensemble=5,
        max_milestones=max_milestones,
        sigma_window=sigma_window,
        n_sectors=n_sectors,
        max_barrier_points=max_barrier_points,
        max_keyframes=max_keyframes,
        n_shield_param_sets=n_shield_param_sets,
        action_labels=("v_x", "v_y", "v_z", "yaw_rate"),
        action_units=("m/s", "m/s", "m/s", "rad/s"),
        latent_dtype=latent_dtype,
        action_dtype=action_dtype,
        d_goal_feature=4,
        action_frame="body",
        state_labels=QUADROTOR_STATE_LABELS,
        k1_excluded_state_idx=(0, 1, 2, 3, 13, 14, 15, 16),
        speed_channels=(0, 1, 2),
        goal_state_idx=(9, 10, 11, 12),
    )


def manipulator_spec(
    *,
    d_action: int,
    d_state: int,
    d_primitive_embed: int,
    action_labels: Sequence[str],
    action_units: Sequence[str],
    name: str = "manipulator",
    obs_shape: tuple[int, int, int] = (3, 224, 224),
    n_views: int = 1,
    n_primitives: int = 8,
    knot_spacing_us: int = 20_000,
    n_ensemble: int = 5,
    max_milestones: int = 8,
    sigma_window: int = 16,
    max_barrier_points: int = 8,
    max_keyframes: int = 4,
    n_shield_param_sets: int = 4,
    latent_dtype: np.dtype[Any] = _F16,
    action_dtype: np.dtype[Any] = _F16,
) -> InterfaceSpec:
    """Fixed-base arm with the VPA column of Table 3 (``d_a = 8`` reference, 7 on LIBERO).

    ``d_state``, ``d_primitive_embed`` and the action layout are required arguments
    because Table 3 does not state them for VPA. There is no azimuth histogram
    (``n_sectors = 0``), so the sector-feasibility check of (A3) is not applicable.
    """
    return InterfaceSpec(
        name=name,
        obs_shape=obs_shape,
        n_views=n_views,
        d_latent=256,
        d_text=512,
        d_state=d_state,
        d_action=d_action,
        n_primitives=n_primitives,
        d_primitive_embed=d_primitive_embed,
        horizon_knots=16,
        knot_spacing_us=knot_spacing_us,
        n_ensemble=n_ensemble,
        max_milestones=max_milestones,
        sigma_window=sigma_window,
        n_sectors=0,
        max_barrier_points=max_barrier_points,
        max_keyframes=max_keyframes,
        n_shield_param_sets=n_shield_param_sets,
        action_labels=tuple(action_labels),
        action_units=tuple(action_units),
        latent_dtype=latent_dtype,
        action_dtype=action_dtype,
    )


# ---------------------------------------------------------------------------
# D-bus payload: goal packet G_k (Eq. 11)
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True, eq=False)
class SymbolicPrecondition:
    """Symbolic proprioceptive precondition ``Gamma^(m)(S)`` of Eq. (28).

    Represented as a conjunction of linear inequalities ``a @ S <= b`` over the
    proprioceptive feature vector ``S in R^{d_s}`` (gripper closed, contact force in range,
    altitude band, waypoint radius as a precomputed distance feature). The linear form is
    the fragment that Section 3.1 requires of rule guards, so the same object can be handed
    to the SMT checks of M5 unchanged. Zero rows mean "always true".

    Attributes:
        a: coefficients, shape ``(n_c, d_s)``, float32.
        b: bounds, shape ``(n_c,)``, float32, in the units of ``a @ S``.
        labels: optional name per row, for logs and rule traces.
    """

    a: FloatArray
    b: FloatArray
    labels: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        a = _array(self.a, "Gamma.a", dtypes=(_F32,), ndim=2)
        b = _array(self.b, "Gamma.b", dtypes=(_F32,), ndim=1)
        if a.shape[1] < 1:
            raise PacketValidationError("Gamma.a: d_state must be >= 1")
        if a.shape[0] != b.shape[0]:
            raise PacketValidationError(
                f"Gamma: {a.shape[0]} coefficient rows but {b.shape[0]} bounds"
            )
        labels = tuple(self.labels)
        if labels and (len(labels) != a.shape[0] or not all(isinstance(s, str) for s in labels)):
            raise PacketValidationError(
                f"Gamma.labels: expected {a.shape[0]} strings, got {len(labels)} entries"
            )
        object.__setattr__(self, "a", a)
        object.__setattr__(self, "b", b)
        object.__setattr__(self, "labels", labels)

    @classmethod
    def always(cls, d_state: int) -> SymbolicPrecondition:
        """The precondition that holds in every state."""
        width = _count(d_state, "d_state", minimum=1)
        return cls(a=np.zeros((0, width), dtype=np.float32), b=np.zeros((0,), dtype=np.float32))

    @classmethod
    def band(
        cls, d_state: int, index: int, low: float, high: float, label: str = ""
    ) -> SymbolicPrecondition:
        """``low <= S[index] <= high`` (an altitude band, a force range)."""
        width = _count(d_state, "d_state", minimum=1)
        column = _count(index, "index")
        if column >= width:
            raise PacketValidationError(f"index {column} is outside d_state={width}")
        lo = _real(low, "low")
        hi = _real(high, "high", minimum=lo)
        a = np.zeros((2, width), dtype=np.float32)
        a[0, column] = -1.0
        a[1, column] = 1.0
        b = np.array([-lo, hi], dtype=np.float32)
        labels = (f"{label}>=low", f"{label}<=high") if label else ()
        return cls(a=a, b=b, labels=labels)

    @property
    def n_constraints(self) -> int:
        return int(self.a.shape[0])

    @property
    def d_state(self) -> int:
        return int(self.a.shape[1])

    def margins(self, state: FloatArray) -> npt.NDArray[np.float64]:
        """``b - a @ S`` per row, evaluated in float64; a row holds iff its margin ``>= 0``."""
        if not isinstance(state, np.ndarray) or state.shape != (self.d_state,):
            shape = getattr(state, "shape", None)
            raise PacketValidationError(f"state: expected shape ({self.d_state},), got {shape}")
        if state.dtype != _F32:
            raise PacketValidationError(f"state: dtype {state.dtype} is not float32")
        lhs = self.a.astype(np.float64) @ state.astype(np.float64)
        return np.asarray(self.b.astype(np.float64) - lhs, dtype=np.float64)

    def holds(self, state: FloatArray) -> bool:
        """True iff every inequality ``a @ S <= b`` holds (bounds are inclusive)."""
        return bool(np.all(self.margins(state) >= 0.0))


@dataclass(frozen=True, slots=True)
class AllostaticEnvelope:
    """Allostatic envelope ``B`` of Eq. (11): the resources a plan may assume.

    The paper names ``B`` and uses it in the governor (Eq. 25) and in the ``BUDGET``
    interrupt ("an infeasible resource envelope") without listing its fields. This is the
    smallest set that those two uses need.

    Attributes:
        energy_budget_j: energy the plan may draw, actuation plus compute [J], ``> 0``.
        theta_max_c: junction-temperature ceiling the plan assumes [deg C].
        v_ref_mps: reference speed ``v_ref`` of Eq. (25) [m/s], ``> 0``.
        time_budget_us: time allowance of the plan [us], ``> 0``.
    """

    energy_budget_j: float
    theta_max_c: float
    v_ref_mps: float
    time_budget_us: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "energy_budget_j",
            _real(self.energy_budget_j, "energy_budget_j", minimum=0.0, strict=True),
        )
        object.__setattr__(
            self, "theta_max_c", _real(self.theta_max_c, "theta_max_c", minimum=_ABSOLUTE_ZERO_C)
        )
        object.__setattr__(
            self, "v_ref_mps", _real(self.v_ref_mps, "v_ref_mps", minimum=0.0, strict=True)
        )
        object.__setattr__(self, "time_budget_us", _duration(self.time_budget_us, "time_budget_us"))


@dataclass(frozen=True, slots=True, eq=False)
class GoalPacket:
    """Goal packet ``G_k`` of Eq. (11), sent by the cortex on the D-bus.

    ``G_k = <k, ack, t_snap, z_snap, c_text, z_g^(1:M), Gamma^(1:M), mask_k, T_dw^(1:M),
    xi_Pi, B, TTL>``

    Attributes:
        k: sequence number, strictly increasing over the packets of one cortex.
        ack: epoch ``j`` of the interrupt this packet answers; 0 answers the initial
            instruction, before any interrupt.
        t_snap_us: capture time of the snapshot the plan was computed from [us].
        z_snap: latent of that snapshot, shape ``(d,)``, latent dtype.
        c_text: text code, shape ``(d_c,)``, latent dtype.
        z_goals: milestone latents ``z_g^(1:M)``, shape ``(M, d)``, latent dtype.
        preconditions: ``Gamma^(1:M)``, one per milestone.
        mask: enabled primitives ``mask_k in {0,1}^{N_u}``, shape ``(N_u,)``, bool; at
            least one entry is set.
        dwell_timeouts_us: ``T_dw^(1:M)``, shape ``(M,)``, int64 [us], all ``> 0``.
        shield_param_index: index ``xi_Pi`` into the pre-verified shield parameter set
            ``Xi`` (the set has no "off" entry).
        envelope: allostatic envelope ``B``.
        ttl_us: time to live, counted from ``t_snap_us`` [us], ``> 0``.
        goal_features: optional embodiment goal features per milestone, shape
            ``(M, d_goal_feature)`` float32 (a single ``(d_goal_feature,)`` vector is
            repeated for every milestone). For the quadrotor these are waypoints
            ``(x, y, z, yaw)`` in the odometry frame [m, m, m, rad], which keeps the
            packet compatible with Aero-VPA's ``g_t in R^4``.
    """

    k: int
    ack: int
    t_snap_us: int
    z_snap: FloatArray
    c_text: FloatArray
    z_goals: FloatArray
    preconditions: tuple[SymbolicPrecondition, ...]
    mask: BoolArray
    dwell_timeouts_us: Int64Array
    shield_param_index: int
    envelope: AllostaticEnvelope
    ttl_us: int
    goal_features: FloatArray | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "k", _count(self.k, "k"))
        object.__setattr__(self, "ack", _count(self.ack, "ack"))
        object.__setattr__(self, "t_snap_us", _timestamp(self.t_snap_us, "t_snap_us"))
        object.__setattr__(self, "ttl_us", _duration(self.ttl_us, "ttl_us"))
        object.__setattr__(
            self, "shield_param_index", _count(self.shield_param_index, "shield_param_index")
        )
        z_snap = _array(self.z_snap, "z_snap", dtypes=_NET_DTYPES, ndim=1)
        c_text = _array(self.c_text, "c_text", dtypes=_NET_DTYPES, ndim=1)
        z_goals = _array(self.z_goals, "z_goals", dtypes=_NET_DTYPES, ndim=2)
        mask = _array(self.mask, "mask", dtypes=(_BOOL,), ndim=1, finite=False)
        dwell = _array(
            self.dwell_timeouts_us, "dwell_timeouts_us", dtypes=(_I64,), ndim=1, finite=False
        )
        n_milestones = z_goals.shape[0]
        if n_milestones < 1:
            raise PacketValidationError("z_goals: a goal packet needs at least one milestone")
        if z_goals.shape[1] != z_snap.shape[0]:
            raise PacketValidationError(
                f"z_goals: width {z_goals.shape[1]} differs from z_snap width {z_snap.shape[0]}"
            )
        if z_goals.dtype != z_snap.dtype or c_text.dtype != z_snap.dtype:
            raise PacketValidationError(
                "z_snap, c_text and z_goals must share one latent dtype, got "
                f"{z_snap.dtype}, {c_text.dtype}, {z_goals.dtype}"
            )
        if z_snap.shape[0] < 1 or c_text.shape[0] < 1:
            raise PacketValidationError("z_snap and c_text must not be empty")
        if mask.shape[0] < 1 or not bool(mask.any()):
            raise PacketValidationError("mask: at least one primitive must be enabled")
        if dwell.shape[0] != n_milestones:
            raise PacketValidationError(
                f"dwell_timeouts_us: {dwell.shape[0]} entries for {n_milestones} milestones"
            )
        if not bool((dwell > 0).all()):
            raise PacketValidationError("dwell_timeouts_us: every timeout must be > 0 us")
        raw_preconditions: object = self.preconditions
        if not isinstance(raw_preconditions, (tuple, list)):
            raise PacketValidationError(
                "preconditions: expected a tuple or list of SymbolicPrecondition"
            )
        preconditions = tuple(raw_preconditions)
        if len(preconditions) != n_milestones:
            raise PacketValidationError(
                f"preconditions: {len(preconditions)} entries for {n_milestones} milestones"
            )
        if not all(isinstance(p, SymbolicPrecondition) for p in preconditions):
            raise PacketValidationError("preconditions: every entry must be a SymbolicPrecondition")
        if len({p.d_state for p in preconditions}) != 1:
            raise PacketValidationError("preconditions: all entries must share one d_state")
        if not isinstance(self.envelope, AllostaticEnvelope):
            raise PacketValidationError(
                f"envelope: expected AllostaticEnvelope, got {type(self.envelope).__name__}"
            )
        object.__setattr__(self, "z_snap", z_snap)
        object.__setattr__(self, "c_text", c_text)
        object.__setattr__(self, "z_goals", z_goals)
        object.__setattr__(self, "mask", mask)
        object.__setattr__(self, "dwell_timeouts_us", dwell)
        object.__setattr__(self, "preconditions", preconditions)
        if self.goal_features is not None:
            raw = self.goal_features
            if isinstance(raw, np.ndarray) and raw.ndim == 1:
                raw = np.tile(raw, (n_milestones, 1))
            features = _array(raw, "goal_features", dtypes=(_F32,), ndim=2)
            if features.shape[0] != n_milestones or features.shape[1] < 1:
                raise PacketValidationError(
                    f"goal_features: shape {features.shape} for {n_milestones} milestones"
                )
            object.__setattr__(self, "goal_features", features)

    @property
    def n_milestones(self) -> int:
        """Number of milestones ``M``."""
        return int(self.z_goals.shape[0])

    def age_us(self, now_us: int) -> int:
        """``now - t_snap`` [us]; negative if the snapshot claims to come from the future."""
        return as_timestamp_us(now_us, "now_us") - self.t_snap_us

    def is_expired(self, now_us: int) -> bool:
        """True iff the age exceeds TTL. An age equal to TTL is still within TTL."""
        return self.age_us(now_us) > self.ttl_us

    def spec_violation(self, spec: InterfaceSpec) -> str | None:
        """First mismatch against ``spec``, or ``None`` if the packet conforms."""
        if self.z_snap.dtype != spec.latent_dtype:
            return f"latent dtype {self.z_snap.dtype} != {spec.latent_dtype}"
        if self.z_snap.shape != (spec.d_latent,):
            return f"z_snap shape {self.z_snap.shape} != ({spec.d_latent},)"
        if self.c_text.shape != (spec.d_text,):
            return f"c_text shape {self.c_text.shape} != ({spec.d_text},)"
        if self.n_milestones > spec.max_milestones:
            return f"M={self.n_milestones} exceeds max_milestones={spec.max_milestones}"
        if self.mask.shape != (spec.n_primitives,):
            return f"mask shape {self.mask.shape} != ({spec.n_primitives},)"
        if self.preconditions[0].d_state != spec.d_state:
            return f"Gamma d_state {self.preconditions[0].d_state} != {spec.d_state}"
        if self.goal_features is not None and self.goal_features.shape[1] != spec.d_goal_feature:
            return (
                f"goal_features width {self.goal_features.shape[1]}"
                f" != d_goal_feature {spec.d_goal_feature}"
            )
        return None

    def check_spec(self, spec: InterfaceSpec) -> None:
        violation = self.spec_violation(spec)
        if violation is not None:
            raise PacketValidationError(f"GoalPacket k={self.k}: {violation}")


# ---------------------------------------------------------------------------
# X-bus payload: execution chunk (Table 4)
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True, eq=False)
class ExecutionChunk:
    """X-bus payload ``<t_cap, u_t, A_t, sigma_bar_{t+nu}, H_t>`` of Table 4.

    The chunk is stamped with the capture time of the image it was computed from and
    defines a reference on ``[t_cap, t_cap + H_t * Delta]`` (Section 3.4.1, J1). Latency
    shifts the read index; it does not delay the action.

    Attributes:
        t_cap_us: capture time of ``I_t`` [us].
        u: selected primitive token, zero-based index into the vocabulary.
        actions: action chunk ``A_t``, shape ``(H_t, d_a)``, action dtype; channel units
            are those of ``InterfaceSpec.action_units``.
        sigma_bar: filtered ensemble dispersion ``sigma_bar_{t+nu}`` of Eq. (5),
            dimensionless, ``>= 0``.
        horizon_knots: ``H_t``, the number of knots; equals ``actions.shape[0]``.
    """

    t_cap_us: int
    u: int
    actions: FloatArray
    sigma_bar: float
    horizon_knots: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "t_cap_us", _timestamp(self.t_cap_us, "t_cap_us"))
        object.__setattr__(self, "u", _count(self.u, "u"))
        object.__setattr__(self, "sigma_bar", _real(self.sigma_bar, "sigma_bar", minimum=0.0))
        object.__setattr__(
            self, "horizon_knots", _count(self.horizon_knots, "horizon_knots", minimum=1)
        )
        actions = _array(self.actions, "actions", dtypes=_NET_DTYPES, ndim=2)
        if actions.shape[1] < 1:
            raise PacketValidationError("actions: d_action must be >= 1")
        if actions.shape[0] != self.horizon_knots:
            raise PacketValidationError(
                f"actions: {actions.shape[0]} knots but horizon_knots (H_t) = {self.horizon_knots}"
            )
        object.__setattr__(self, "actions", actions)

    @property
    def d_action(self) -> int:
        return int(self.actions.shape[1])

    def horizon_us(self, knot_spacing_us: int) -> int:
        """``H_t * Delta`` [us]."""
        return self.horizon_knots * as_duration_us(knot_spacing_us, "knot_spacing_us")

    def expires_at_us(self, knot_spacing_us: int) -> int:
        """Last instant at which the chunk is defined, ``t_cap + H_t * Delta`` [us]."""
        return self.t_cap_us + self.horizon_us(knot_spacing_us)

    def age_us(self, now_us: int) -> int:
        """``now - t_cap`` [us]."""
        return as_timestamp_us(now_us, "now_us") - self.t_cap_us

    def covers(self, now_us: int, knot_spacing_us: int) -> bool:
        """True iff ``t_cap <= now <= t_cap + H_t * Delta`` (closed interval, as in J1)."""
        now = as_timestamp_us(now_us, "now_us")
        return self.t_cap_us <= now <= self.expires_at_us(knot_spacing_us)

    def spec_violation(self, spec: InterfaceSpec) -> str | None:
        """First mismatch against ``spec``, or ``None`` if the chunk conforms."""
        if self.actions.dtype != spec.action_dtype:
            return f"action dtype {self.actions.dtype} != {spec.action_dtype}"
        if self.horizon_knots != spec.horizon_knots:
            return f"H_t={self.horizon_knots} != H={spec.horizon_knots}"
        if self.d_action != spec.d_action:
            return f"d_action {self.d_action} != {spec.d_action}"
        if self.u >= spec.n_primitives:
            return f"primitive token u={self.u} is outside N_u={spec.n_primitives}"
        return None

    def check_spec(self, spec: InterfaceSpec) -> None:
        violation = self.spec_violation(spec)
        if violation is not None:
            raise PacketValidationError(f"ExecutionChunk t_cap={self.t_cap_us}: {violation}")


# ---------------------------------------------------------------------------
# I-bus payload: interrupt packet I_j (Eq. 12)
# ---------------------------------------------------------------------------
@enum.unique
class InterruptCause(enum.IntEnum):
    """The cause set ``C`` of Section 2.5. Values are stable wire codes."""

    UNCERTAINTY = 1  #: sustained ``sigma_bar >= sigma_crit``
    DWELL = 2  #: milestone dwell timeout
    BLOCKED = 3  #: shield-local recovery exhausted
    NOVEL = 4  #: observation or request outside the support of ``E_psi`` or of ``U``
    BUDGET = 5  #: infeasible resource envelope
    LINK = 6  #: lost or expired cortical link


@dataclass(frozen=True, slots=True, eq=False)
class ShieldConstraintSummary:
    """Summary ``b_t`` of the shield's active constraints (Section 3.4.2, A3).

    "The nearest barrier points in the body frame, a free-range histogram over azimuth
    sectors, and whether a retrace path exists."

    Attributes:
        barrier_points_body_m: nearest barrier points, shape ``(N_b, 3)``, float32 [m],
            in the body frame of the embodiment.
        free_range_m: free range per azimuth sector, shape ``(N_sec,)``, float32 [m],
            ``>= 0``. Sector ``i`` covers the ``i``-th of ``N_sec`` equal slices of
            ``[azimuth_min_rad, azimuth_max_rad)``.
        azimuth_min_rad: lower edge of the histogram, in ``[-pi, pi)`` [rad].
        azimuth_max_rad: upper edge of the histogram, in ``(azimuth_min_rad, pi]`` [rad].
        retrace_available: whether a retrace (back-off) path exists.
    """

    barrier_points_body_m: FloatArray
    free_range_m: FloatArray
    azimuth_min_rad: float
    azimuth_max_rad: float
    retrace_available: bool

    def __post_init__(self) -> None:
        points = _array(self.barrier_points_body_m, "barrier_points_body_m", dtypes=(_F32,), ndim=2)
        if points.shape[1] != 3:
            raise PacketValidationError(
                f"barrier_points_body_m: expected shape (N_b, 3), got {points.shape}"
            )
        free = _array(self.free_range_m, "free_range_m", dtypes=(_F32,), ndim=1)
        if free.size and float(free.min()) < 0.0:
            raise PacketValidationError("free_range_m: ranges must be >= 0 m")
        az_min = _real(self.azimuth_min_rad, "azimuth_min_rad", minimum=-math.pi, maximum=math.pi)
        az_max = _real(self.azimuth_max_rad, "azimuth_max_rad", minimum=-math.pi, maximum=math.pi)
        if free.size and not az_min < az_max:
            raise PacketValidationError(
                f"azimuth range [{az_min}, {az_max}) is empty but {free.size} sectors were given"
            )
        object.__setattr__(self, "barrier_points_body_m", points)
        object.__setattr__(self, "free_range_m", free)
        object.__setattr__(self, "azimuth_min_rad", az_min)
        object.__setattr__(self, "azimuth_max_rad", az_max)
        object.__setattr__(
            self, "retrace_available", _flag(self.retrace_available, "retrace_available")
        )

    @property
    def n_sectors(self) -> int:
        return int(self.free_range_m.shape[0])

    @property
    def n_barrier_points(self) -> int:
        return int(self.barrier_points_body_m.shape[0])

    def sector_of(self, azimuth_rad: float) -> int | None:
        """Sector that contains ``azimuth_rad`` (wrapped to ``[-pi, pi)``), or ``None`` if
        the direction lies outside the histogram."""
        n = self.n_sectors
        if n == 0:
            return None
        azimuth = _real(azimuth_rad, "azimuth_rad")
        azimuth = (azimuth + math.pi) % (2.0 * math.pi) - math.pi
        if not self.azimuth_min_rad <= azimuth < self.azimuth_max_rad:
            return None
        width = (self.azimuth_max_rad - self.azimuth_min_rad) / n
        return min(int((azimuth - self.azimuth_min_rad) / width), n - 1)

    def free_range_at(self, azimuth_rad: float) -> float | None:
        """Free range [m] in the sector of ``azimuth_rad``, or ``None`` if unobserved."""
        sector = self.sector_of(azimuth_rad)
        return None if sector is None else float(self.free_range_m[sector])

    def spec_violation(self, spec: InterfaceSpec) -> str | None:
        if self.n_sectors != spec.n_sectors:
            return f"b_t has {self.n_sectors} sectors, spec has {spec.n_sectors}"
        if self.n_barrier_points > spec.max_barrier_points:
            return (
                f"b_t has {self.n_barrier_points} barrier points, max is {spec.max_barrier_points}"
            )
        return None


@dataclass(frozen=True, slots=True)
class EnergyThermalState:
    """Energy and thermal state ``(E_t, Theta_t)`` of Eqs. (19)-(20).

    Attributes:
        energy_j: remaining energy ``E_t`` [J], ``>= 0``.
        theta_c: junction temperature ``Theta_t`` [deg C].
    """

    energy_j: float
    theta_c: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "energy_j", _real(self.energy_j, "energy_j", minimum=0.0))
        object.__setattr__(
            self, "theta_c", _real(self.theta_c, "theta_c", minimum=_ABSOLUTE_ZERO_C)
        )


@dataclass(frozen=True, slots=True, eq=False)
class Keyframe:
    """One entry of the ``keyframes`` field of ``I_j``.

    The paper lists ``keyframes`` without a schema. Because the episodic store keeps
    latents and not frames (Section 2.3), a keyframe is a time-stamped latent plus an
    optional handle to a raw frame that the thalamus may still hold for the cortex.

    Attributes:
        t_cap_us: capture time [us].
        z: latent, shape ``(d,)``, latent dtype.
        frame_id: handle of the retained raw frame, or ``-1`` if none is retained.
    """

    t_cap_us: int
    z: FloatArray
    frame_id: int = -1

    def __post_init__(self) -> None:
        object.__setattr__(self, "t_cap_us", _timestamp(self.t_cap_us, "keyframe.t_cap_us"))
        object.__setattr__(self, "z", _array(self.z, "keyframe.z", dtypes=_NET_DTYPES, ndim=1))
        object.__setattr__(self, "frame_id", _count(self.frame_id, "keyframe.frame_id", minimum=-1))


@dataclass(frozen=True, slots=True, eq=False)
class InterruptPacket:
    """Interrupt packet ``I_j`` of Eq. (12), raised by the subcortex on the I-bus.

    ``I_j = <j, cause, t, z_t, m_t, sigma_bar_{t-L:t}, b_t, keyframes, (E_t, Theta_t)>``

    Attributes:
        j: epoch, assigned by the I-bus; every interrupt increments it (``>= 1``).
        cause: element of the cause set ``C``.
        t_us: time of the decision that raised the interrupt [us].
        z: current latent ``z_t``, shape ``(d,)``, latent dtype.
        m: milestone pointer ``m_t`` (1-based as in Algorithm 1; 0 if no plan is installed).
        sigma_bar_window: ``sigma_bar_{t-L:t}``, oldest first, shape ``(L + 1,)``, float32,
            dimensionless, ``>= 0``.
        b: shield constraint summary ``b_t``.
        keyframes: recent keyframes, oldest first; none is newer than ``t_us``.
        energy_thermal: ``(E_t, Theta_t)``.
    """

    j: int
    cause: InterruptCause
    t_us: int
    z: FloatArray
    m: int
    sigma_bar_window: FloatArray
    b: ShieldConstraintSummary
    keyframes: tuple[Keyframe, ...]
    energy_thermal: EnergyThermalState

    def __post_init__(self) -> None:
        object.__setattr__(self, "j", _count(self.j, "j", minimum=1))
        if not isinstance(self.cause, InterruptCause):
            raise PacketValidationError(
                f"cause: expected InterruptCause (the set C), got {type(self.cause).__name__}"
            )
        object.__setattr__(self, "t_us", _timestamp(self.t_us, "t_us"))
        object.__setattr__(self, "m", _count(self.m, "m"))
        z = _array(self.z, "z", dtypes=_NET_DTYPES, ndim=1)
        if z.shape[0] < 1:
            raise PacketValidationError("z: must not be empty")
        window = _array(self.sigma_bar_window, "sigma_bar_window", dtypes=(_F32,), ndim=1)
        if window.shape[0] < 1:
            raise PacketValidationError("sigma_bar_window: needs at least one sample")
        if float(window.min()) < 0.0:
            raise PacketValidationError("sigma_bar_window: dispersion must be >= 0")
        if not isinstance(self.b, ShieldConstraintSummary):
            raise PacketValidationError(
                f"b: expected ShieldConstraintSummary, got {type(self.b).__name__}"
            )
        raw_keyframes: object = self.keyframes
        if not isinstance(raw_keyframes, (tuple, list)):
            raise PacketValidationError("keyframes: expected a tuple or list of Keyframe")
        keyframes = tuple(raw_keyframes)
        for frame in keyframes:
            if not isinstance(frame, Keyframe):
                raise PacketValidationError("keyframes: every entry must be a Keyframe")
            if frame.z.shape != z.shape or frame.z.dtype != z.dtype:
                raise PacketValidationError("keyframes: latent shape or dtype differs from z")
            if frame.t_cap_us > self.t_us:
                raise PacketValidationError(
                    f"keyframes: capture time {frame.t_cap_us} us is newer than t={self.t_us} us"
                )
        if not isinstance(self.energy_thermal, EnergyThermalState):
            raise PacketValidationError(
                "energy_thermal: expected EnergyThermalState, got "
                f"{type(self.energy_thermal).__name__}"
            )
        object.__setattr__(self, "z", z)
        object.__setattr__(self, "sigma_bar_window", window)
        object.__setattr__(self, "keyframes", keyframes)

    def spec_violation(self, spec: InterfaceSpec) -> str | None:
        """First mismatch against ``spec``, or ``None`` if the packet conforms."""
        if self.z.dtype != spec.latent_dtype:
            return f"latent dtype {self.z.dtype} != {spec.latent_dtype}"
        if self.z.shape != (spec.d_latent,):
            return f"z shape {self.z.shape} != ({spec.d_latent},)"
        if self.m > spec.max_milestones:
            return f"m={self.m} exceeds max_milestones={spec.max_milestones}"
        if self.sigma_bar_window.shape != (spec.sigma_window,):
            return f"sigma_bar_window shape {self.sigma_bar_window.shape} != ({spec.sigma_window},)"
        if len(self.keyframes) > spec.max_keyframes:
            return f"{len(self.keyframes)} keyframes, max is {spec.max_keyframes}"
        return self.b.spec_violation(spec)

    def check_spec(self, spec: InterfaceSpec) -> None:
        violation = self.spec_violation(spec)
        if violation is not None:
            raise PacketValidationError(f"InterruptPacket j={self.j}: {violation}")
