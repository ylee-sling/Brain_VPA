# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Recovery rules of Eq. (18) and the cortex-side plan schema.

``WHEN cause = c AND phi_pre(S, m, b) DO <(u_1, z_g^1, Gamma^1, T^1), ...> THEN RESUME, ELSE ESCALATE``

Guards are Boolean combinations of linear inequalities over proprioceptive features, the
milestone pointer and the shield summary (Section 3.1). They are stored in disjunctive normal
form: a guard holds iff at least one of its clauses holds, and a clause is a conjunction of
linear inequalities ``a @ f <= b`` over the feature vector of :func:`rule_features`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from .clock import as_count, as_duration_us
from .cortical import CortexSnapshot, PlanVerdict, TaskSpec
from .packets import (
    AllostaticEnvelope,
    FloatArray,
    InterfaceSpec,
    InterruptCause,
    InterruptPacket,
    PacketValidationError,
    ShieldConstraintSummary,
    SymbolicPrecondition,
)
from .world import Pose

__all__ = [
    "CorticalTrace",
    "EncodedPlan",
    "Guard",
    "MilestoneSpec",
    "PlanRequest",
    "PlanResponse",
    "RecoveryRule",
    "RuleDraft",
    "RuleStep",
    "rule_feature_dim",
    "rule_feature_labels",
    "rule_features",
    "rule_from_json",
    "rule_to_json",
]


def rule_feature_dim(spec: InterfaceSpec) -> int:
    """Width of the guard feature vector: ``d_s + 3 + n_sectors``."""
    return spec.d_state + 3 + spec.n_sectors


def rule_feature_labels(spec: InterfaceSpec) -> tuple[str, ...]:
    """Names of the guard features, in the order of :func:`rule_features`."""
    state = spec.state_labels or tuple(f"s{i}" for i in range(spec.d_state))
    head = ("m", "min_free_range_m", "retrace_available")
    return (*state, *head, *(f"free_range_m[{i}]" for i in range(spec.n_sectors)))


def rule_features(
    state: FloatArray, m: int, summary: ShieldConstraintSummary
) -> npt.NDArray[np.float32]:
    """Feature vector ``f = [S, m, min free range, retrace flag, free range per sector]``.

    Units: those of ``S``; pointer (dimensionless); metres; 0 or 1; metres.
    """
    free = summary.free_range_m.astype(np.float32)
    minimum = float(free.min()) if free.size else 0.0
    head = np.array([float(m), minimum, 1.0 if summary.retrace_available else 0.0], np.float32)
    return np.concatenate([state.astype(np.float32), head, free])


@dataclass(frozen=True, slots=True, eq=False)
class Guard:
    """Guard ``phi_pre`` in disjunctive normal form over :func:`rule_features`."""

    clauses: tuple[SymbolicPrecondition, ...]

    def __post_init__(self) -> None:
        clauses = tuple(self.clauses)
        if not clauses or not all(isinstance(c, SymbolicPrecondition) for c in clauses):
            raise PacketValidationError("a guard needs at least one SymbolicPrecondition clause")
        if len({c.d_state for c in clauses}) != 1:
            raise PacketValidationError("all guard clauses must share one feature width")
        object.__setattr__(self, "clauses", clauses)

    @property
    def n_features(self) -> int:
        return self.clauses[0].d_state

    def holds(self, features: FloatArray) -> bool:
        return any(clause.holds(features) for clause in self.clauses)


@dataclass(frozen=True, slots=True, eq=False)
class RuleStep:
    """One step ``(u_i, z_g^i, Gamma^i, T^i)`` of a rule body.

    Attributes:
        u: primitive token to run.
        z_goal: milestone latent, shape ``(d,)``, latent dtype.
        precondition: symbolic precondition ``Gamma^i`` over ``S``.
        dwell_timeout_us: finite dwell timeout ``T^i`` [us].
    """

    u: int
    z_goal: FloatArray
    precondition: SymbolicPrecondition
    dwell_timeout_us: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "u", as_count(self.u, "u"))
        object.__setattr__(
            self, "dwell_timeout_us", as_duration_us(self.dwell_timeout_us, "dwell_timeout_us")
        )
        z_goal = np.array(self.z_goal, copy=True)
        if z_goal.ndim != 1 or z_goal.dtype.kind != "f" or not bool(np.isfinite(z_goal).all()):
            raise PacketValidationError("z_goal must be a finite rank-1 float array")
        z_goal.setflags(write=False)
        object.__setattr__(self, "z_goal", z_goal)


@dataclass(frozen=True, slots=True, eq=False)
class RecoveryRule:
    """A consolidated recovery rule (Eq. 18).

    Attributes:
        rule_id: unique identifier.
        cause: interrupt cause the rule answers.
        guard: guard ``phi_pre``.
        steps: finite rule body.
        shield_param_index: shield parameter set used while the rule runs (inside ``Xi``).
        priority: larger runs first; strict order makes overlapping guards deterministic (V2).
        max_reentry: how often the rule may be re-entered before it must escalate (V3).
    """

    rule_id: str
    cause: InterruptCause
    guard: Guard
    steps: tuple[RuleStep, ...]
    shield_param_index: int = 0
    priority: int = 0
    max_reentry: int = 0

    def __post_init__(self) -> None:
        if not self.rule_id:
            raise PacketValidationError("rule_id must be non-empty")
        if not isinstance(self.cause, InterruptCause):
            raise PacketValidationError("cause must be an InterruptCause")
        object.__setattr__(self, "steps", tuple(self.steps))
        object.__setattr__(
            self, "shield_param_index", as_count(self.shield_param_index, "shield_param_index")
        )
        object.__setattr__(self, "max_reentry", as_count(self.max_reentry, "max_reentry"))

    @property
    def total_timeout_us(self) -> int:
        """Longest time one pass through the body can take [us]."""
        return sum(step.dwell_timeout_us for step in self.steps)


# ---------------------------------------------------------------------------
# Cortex-side plan schema (what the black-box planner returns)
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True, eq=False)
class MilestoneSpec:
    """One milestone proposed by the cortex, before it is mapped into latent space.

    Attributes:
        description: milestone in natural language; embedded by the frozen text encoder.
        waypoint: optional goal feature (quadrotor: ``(x, y, z, yaw)`` in the odometry frame).
        precondition: symbolic precondition ``Gamma^(m)``, or ``None`` for "always".
        dwell_timeout_us: dwell timeout ``T_dw^(m)`` [us].
    """

    description: str
    waypoint: tuple[float, ...] | None = None
    precondition: SymbolicPrecondition | None = None
    dwell_timeout_us: int = 10_000_000


@dataclass(frozen=True, slots=True, eq=False)
class PlanRequest:
    """Input of ``C_Theta`` (Eq. 9): instruction, snapshot and the interrupt being answered.

    Attributes:
        instruction: the task instruction ``x_lang``.
        epoch: the epoch the plan acknowledges (``ack``; 0 before any interrupt).
        t_us: the plan's ``t_snap`` [us]: the time of the decision that raised ``interrupt``,
            or the capture time of the snapshot for a request that answers none.
        z_snap: latent of the snapshot, shape ``(d,)``, latent dtype.
        interrupt: the interrupt being answered, or ``None``.
        pose: the vehicle's pose when the request was built (the newest one published).
        retrieved: related past episodes as text.

    Attributes of the cortical contract (Milestone 17; a planner that ignores them plans as
    before):
        snapshot: the snapshot the plan is made from: the decision that raised ``interrupt``,
            or the newest decision for a request that answers none. Its pose is the pose at
            its capture, where ``pose`` above may belong to a later decision; ``None`` when the
            subcortex published none or no longer holds it.
        keyframes: the snapshots of ``interrupt.keyframes``, in their order: one for each
            keyframe that carries a frame handle (``frame_id >= 0``), found by that handle.
        task: the task beside its instruction, or ``None``.
        origin: why the interrupt was requested, as ``"kind:detail"`` (see
            :class:`~brain_vpa.contracts.cortical.InterruptContext`); empty when unknown.
        feedback: the D-bus's last verdicts on this cortex's plans, oldest first (phase C).
        reply_budget_us: the time the plan may take from its request [us]: the deadline of
            the reply (``T_C^max`` by default), or ``None`` for the planner's own budget.
    """

    instruction: str
    epoch: int
    t_us: int
    z_snap: FloatArray
    interrupt: InterruptPacket | None = None
    pose: Pose | None = None
    retrieved: tuple[str, ...] = ()
    snapshot: CortexSnapshot | None = None
    keyframes: tuple[CortexSnapshot, ...] = ()
    task: TaskSpec | None = None
    origin: str = ""
    feedback: tuple[PlanVerdict, ...] = ()
    reply_budget_us: int | None = None

    def __post_init__(self) -> None:
        feedback = tuple(self.feedback)
        if not all(isinstance(item, PlanVerdict) for item in feedback):
            raise PacketValidationError("feedback: every entry must be a PlanVerdict")
        object.__setattr__(self, "feedback", feedback)
        if self.reply_budget_us is not None:
            budget = self.reply_budget_us
            if isinstance(budget, bool) or not isinstance(budget, (int, np.integer)) or budget <= 0:
                raise PacketValidationError("reply_budget_us: expected a positive int [us]")
            object.__setattr__(self, "reply_budget_us", int(budget))
        if self.snapshot is not None and not isinstance(self.snapshot, CortexSnapshot):
            raise PacketValidationError("snapshot: expected a CortexSnapshot")
        keyframes = tuple(self.keyframes)
        if not all(isinstance(frame, CortexSnapshot) for frame in keyframes):
            raise PacketValidationError("keyframes: every entry must be a CortexSnapshot")
        object.__setattr__(self, "keyframes", keyframes)
        if self.task is not None and not isinstance(self.task, TaskSpec):
            raise PacketValidationError("task: expected a TaskSpec")
        if not isinstance(self.origin, str):
            raise PacketValidationError("origin: expected a string")


@dataclass(frozen=True, slots=True, eq=False)
class RuleDraft:
    """A candidate rule as the planner states it (Section 3.1).

    A black-box planner cannot write goal latents, so the steps of a draft point at milestones
    of the same plan; the goal composer replaces them by the composed latents and returns a
    :class:`RecoveryRule`.

    Attributes:
        rule_id: identifier proposed by the planner.
        cause: interrupt cause the rule answers.
        guard: guard over :func:`rule_features`.
        steps: ``(primitive token, index into the plan's milestones)`` per step.
        shield_param_index, priority, max_reentry: as in :class:`RecoveryRule`.
    """

    rule_id: str
    cause: InterruptCause
    guard: Guard
    steps: tuple[tuple[int, int], ...]
    shield_param_index: int = 0
    priority: int = 0
    max_reentry: int = 0

    def __post_init__(self) -> None:
        steps = tuple((int(u), int(i)) for u, i in self.steps)
        if not self.rule_id or not steps or any(u < 0 or i < 0 for u, i in steps):
            raise PacketValidationError("a rule draft needs an id and non-negative step indices")
        object.__setattr__(self, "steps", steps)


@dataclass(frozen=True, slots=True, eq=False)
class PlanResponse:
    """Output of ``C_Theta`` before goal composition.

    Attributes:
        milestones: proposed milestones, in order.
        enabled_primitives: primitive tokens enabled by ``mask_k``; ``None`` enables all.
        shield_param_index: index ``xi_Pi`` into ``Xi``.
        ttl_us: time to live of the resulting packet [us].
        envelope: allostatic envelope ``B``.
        rule: optional candidate recovery rule in the restricted language (Section 3.1).
        tokens: decoded tokens spent on this plan (for the wake-cost metrics).
    """

    milestones: tuple[MilestoneSpec, ...]
    envelope: AllostaticEnvelope
    enabled_primitives: tuple[int, ...] | None = None
    shield_param_index: int = 0
    ttl_us: int = 5_000_000
    rule: RuleDraft | None = None
    tokens: int = 0

    def __post_init__(self) -> None:
        if not self.milestones:
            raise PacketValidationError("a plan needs at least one milestone")
        object.__setattr__(self, "milestones", tuple(self.milestones))


@dataclass(frozen=True, slots=True, eq=False)
class CorticalTrace:
    """Cortical trace ``kappa_i`` of an episode record (Section 3.1): what the cortex issued
    in answer to one interrupt, kept for consolidation.

    Attributes:
        epoch: interrupt epoch answered (0 for the initial plan).
        t_us: time the plan was submitted [us].
        cause: cause of the interrupt, or ``None`` for the initial plan.
        k: sequence number of the goal packet.
        z_goals: milestone latents issued, shape ``(M, d)``.
        descriptions: milestone descriptions (text stored in ``M``).
        rule: candidate rule in the restricted language, with composed latents.
        tokens: decoded tokens spent.
    """

    epoch: int
    t_us: int
    cause: InterruptCause | None
    k: int
    z_goals: FloatArray
    descriptions: tuple[str, ...]
    rule: RecoveryRule | None = None
    tokens: int = 0


@dataclass(frozen=True, slots=True, eq=False)
class EncodedPlan:
    """A plan together with the frozen text codes of its parts: everything the cortex side
    hands over for goal composition.

    Attributes:
        response: the planner's output with ``M`` milestones.
        h_milestones: cortical milestone codes ``h^(1:M)``, shape ``(M, d_c)`` float32.
        c_text: code of the instruction, shape ``(d_c,)`` float32.
    """

    response: PlanResponse
    h_milestones: npt.NDArray[np.float32]
    c_text: npt.NDArray[np.float32]


# ---------------------------------------------------------------------------
# Rule serialisation (registry files and episode records)
# ---------------------------------------------------------------------------
def _precondition_to_json(gamma: SymbolicPrecondition) -> dict[str, Any]:
    return {
        "d": gamma.d_state,
        "a": gamma.a.astype(np.float64).tolist(),
        "b": gamma.b.astype(np.float64).tolist(),
        "labels": list(gamma.labels),
    }


def _precondition_from_json(data: dict[str, Any]) -> SymbolicPrecondition:
    width = int(data["d"])
    a = np.array(data["a"], dtype=np.float32).reshape(-1, width)
    return SymbolicPrecondition(
        a=a, b=np.array(data["b"], dtype=np.float32), labels=tuple(data.get("labels", ()))
    )


def rule_to_json(rule: RecoveryRule) -> dict[str, Any]:
    """JSON-compatible form of a rule. Goal latents are stored at FP16 precision."""
    return {
        "rule_id": rule.rule_id,
        "cause": rule.cause.name,
        "guard": [_precondition_to_json(clause) for clause in rule.guard.clauses],
        "steps": [
            {
                "u": step.u,
                "z_goal": step.z_goal.astype(np.float16).astype(np.float64).tolist(),
                "precondition": _precondition_to_json(step.precondition),
                "dwell_timeout_us": step.dwell_timeout_us,
            }
            for step in rule.steps
        ],
        "shield_param_index": rule.shield_param_index,
        "priority": rule.priority,
        "max_reentry": rule.max_reentry,
    }


def rule_from_json(data: dict[str, Any]) -> RecoveryRule:
    """Inverse of :func:`rule_to_json`."""
    return RecoveryRule(
        rule_id=str(data["rule_id"]),
        cause=InterruptCause[str(data["cause"])],
        guard=Guard(tuple(_precondition_from_json(c) for c in data["guard"])),
        steps=tuple(
            RuleStep(
                u=int(step["u"]),
                z_goal=np.array(step["z_goal"], dtype=np.float16),
                precondition=_precondition_from_json(step["precondition"]),
                dwell_timeout_us=int(step["dwell_timeout_us"]),
            )
            for step in data["steps"]
        ),
        shield_param_index=int(data.get("shield_param_index", 0)),
        priority=int(data.get("priority", 0)),
        max_reentry=int(data.get("max_reentry", 0)),
    )
