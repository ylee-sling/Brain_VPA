# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Admission of synthesized recovery rules: checks V1-V5 (Section 3.1) with an SMT solver.

Guards are disjunctions of conjunctions of linear inequalities over the feature vector
``f = [S, m, min free range, retrace flag, free range per sector]``, so overlap and
satisfiability are decidable in linear real arithmetic. Z3 decides them; the other checks are
structural or empirical.

V1  well-typed, satisfiable guard, refers only to installed primitives
V2  guard disjoint from, or strictly ordered by priority against, every existing guard of the
    same cause (the machine stays deterministic)
V3  finite body, finite dwell timeouts, bounded re-entry (termination)
V4  shield parameters inside the pre-verified set ``Xi``
V5  on replay the guard fires on the tagged episodes and stays silent on rehearsal episodes,
    at stated recall and precision
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np
import numpy.typing as npt
import z3

from ...contracts.packets import InterfaceSpec
from ...contracts.rules import Guard, RecoveryRule, rule_feature_dim

__all__ = [
    "RuleCheck",
    "RuleVerdict",
    "RuleVerifierConfig",
    "guard_satisfiable",
    "guards_overlap",
    "verify_rule",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class RuleVerifierConfig:
    """Limits used by the checks.

    Attributes:
        max_steps: longest admissible rule body (V3).
        max_dwell_us: longest admissible dwell timeout of a step [us] (V3).
        max_reentry: deepest admissible self re-entry (V3).
        min_recall, min_precision: thresholds of V5.
        min_positives: tagged episodes needed before V5 can pass.
        solver_timeout_ms: Z3 timeout per query; a timeout counts as "may overlap".
    """

    max_steps: int = 8
    max_dwell_us: int = 60_000_000
    max_reentry: int = 2
    min_recall: float = 0.8
    min_precision: float = 0.9
    min_positives: int = 1
    solver_timeout_ms: int = 5_000


@dataclass(frozen=True, slots=True)
class RuleCheck:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True, slots=True)
class RuleVerdict:
    rule_id: str
    checks: tuple[RuleCheck, ...]

    @property
    def admitted(self) -> bool:
        return all(check.passed for check in self.checks)

    def failed(self) -> tuple[str, ...]:
        return tuple(check.name for check in self.checks if not check.passed)


def _real(value: float) -> Any:
    fraction = Fraction(float(value))
    return z3.RealVal(f"{fraction.numerator}/{fraction.denominator}")


def _domain(spec: InterfaceSpec, f: Sequence[Any]) -> list[Any]:
    """Facts that hold for every feature vector the runtime can produce."""
    d_s, n = spec.d_state, spec.n_sectors
    m, least, retrace = f[d_s], f[d_s + 1], f[d_s + 2]
    free = list(f[d_s + 3 : d_s + 3 + n])
    facts = [m >= 0, m <= spec.max_milestones, z3.Or(retrace == 0, retrace == 1), least >= 0]
    facts += [x >= least for x in free]
    if free:
        facts.append(z3.Or(*[x == least for x in free]))
    return facts


def _encode(guard: Guard, f: Sequence[Any]) -> Any:
    clauses = []
    for clause in guard.clauses:
        atoms = []
        for row, bound in zip(clause.a, clause.b, strict=True):
            terms = [_real(float(c)) * f[i] for i, c in enumerate(row) if c != 0.0]
            lhs = z3.Sum(terms) if terms else z3.RealVal(0)
            atoms.append(lhs <= _real(float(bound)))
        clauses.append(z3.And(*atoms) if atoms else z3.BoolVal(True))
    return z3.Or(*clauses)


def _solve(spec: InterfaceSpec, guards: Sequence[Guard], timeout_ms: int) -> tuple[str, Any]:
    width = rule_feature_dim(spec)
    f = [z3.Real(f"f{i}") for i in range(width)]
    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    solver.add(*_domain(spec, f))
    for guard in guards:
        if guard.n_features != width:
            raise ValueError(f"guard has {guard.n_features} features, the interface has {width}")
        solver.add(_encode(guard, f))
    result = solver.check()
    if result == z3.sat:
        model = solver.model()
        witness = np.array(
            [float(model.eval(x, model_completion=True).as_fraction()) for x in f], dtype=np.float64
        )
        return "sat", witness
    return ("unsat" if result == z3.unsat else "unknown"), None


def guard_satisfiable(spec: InterfaceSpec, guard: Guard, *, timeout_ms: int = 5_000) -> bool:
    """Whether some reachable feature vector satisfies the guard."""
    return _solve(spec, [guard], timeout_ms)[0] == "sat"


def guards_overlap(
    spec: InterfaceSpec, first: Guard, second: Guard, *, timeout_ms: int = 5_000
) -> tuple[bool, npt.NDArray[np.float64] | None]:
    """Whether both guards can hold at once, with a witness feature vector if they can.
    An inconclusive solver run counts as an overlap."""
    status, witness = _solve(spec, [first, second], timeout_ms)
    return status != "unsat", witness


def _fires(guard: Guard, features: npt.NDArray[Any]) -> npt.NDArray[np.bool_]:
    rows = np.asarray(features, dtype=np.float32).reshape(-1, guard.n_features)
    return np.array([guard.holds(row) for row in rows], dtype=np.bool_)


def verify_rule(
    rule: RecoveryRule,
    existing: Sequence[RecoveryRule],
    *,
    spec: InterfaceSpec,
    n_primitives: int,
    positives: npt.NDArray[Any],
    negatives: npt.NDArray[Any],
    cfg: RuleVerifierConfig | None = None,
) -> RuleVerdict:
    """Run V1-V5 on a candidate rule.

    Args:
        rule: the candidate.
        existing: the rules already admitted (the set ``F``).
        spec: interface specification.
        n_primitives: size of the installed vocabulary, including consolidated skills.
        positives: guard features at the interrupts of the tagged episodes, ``(P, n_f)``.
        negatives: guard features of rehearsal steps and failed recoveries, ``(Q, n_f)``.
    """
    cfg = cfg if cfg is not None else RuleVerifierConfig()
    width = rule_feature_dim(spec)
    checks: list[RuleCheck] = []

    # V1: types, vocabulary, satisfiable guard.
    problems = []
    if rule.guard.n_features != width:
        problems.append(f"guard is over {rule.guard.n_features} features, expected {width}")
    for i, step in enumerate(rule.steps):
        if step.u >= n_primitives:
            problems.append(f"step {i} uses primitive {step.u}, only {n_primitives} are installed")
        if step.z_goal.shape != (spec.d_latent,):
            problems.append(f"step {i} has a goal latent of shape {step.z_goal.shape}")
        if step.precondition.d_state != spec.d_state:
            problems.append(f"step {i} has a precondition over {step.precondition.d_state} states")
    if any(e.rule_id == rule.rule_id for e in existing):
        problems.append(f"rule id {rule.rule_id!r} is already in use")
    if not problems and not guard_satisfiable(spec, rule.guard, timeout_ms=cfg.solver_timeout_ms):
        problems.append("the guard cannot be satisfied by any reachable feature vector")
    checks.append(RuleCheck("V1", not problems, "; ".join(problems) or "well-typed"))
    typed = not problems

    # V2: determinism.
    clashes = []
    if typed:
        for other in existing:
            if other.cause is not rule.cause or other.priority != rule.priority:
                continue  # another cause, or strictly ordered by priority
            overlap, _ = guards_overlap(
                spec, rule.guard, other.guard, timeout_ms=cfg.solver_timeout_ms
            )
            if overlap:
                clashes.append(other.rule_id)
    detail = f"overlaps {clashes} at equal priority" if clashes else "disjoint or strictly ordered"
    checks.append(RuleCheck("V2", typed and not clashes, detail if typed else "not checked"))

    # V3: termination.
    problems = []
    if not 1 <= len(rule.steps) <= cfg.max_steps:
        problems.append(f"body has {len(rule.steps)} steps, allowed 1 to {cfg.max_steps}")
    for i, step in enumerate(rule.steps):
        if not 0 < step.dwell_timeout_us <= cfg.max_dwell_us:
            problems.append(f"step {i} has dwell timeout {step.dwell_timeout_us} us")
    if rule.max_reentry > cfg.max_reentry:
        problems.append(f"re-entry depth {rule.max_reentry} exceeds {cfg.max_reentry}")
    bound_us = (1 + rule.max_reentry) * rule.total_timeout_us
    checks.append(
        RuleCheck("V3", not problems, "; ".join(problems) or f"terminates within {bound_us} us")
    )

    # V4: shield parameters inside Xi.
    inside = 0 <= rule.shield_param_index < spec.n_shield_param_sets
    checks.append(
        RuleCheck(
            "V4",
            inside,
            f"xi = {rule.shield_param_index}, |Xi| = {spec.n_shield_param_sets}",
        )
    )

    # V5: replay recall and precision.
    if typed:
        hits = _fires(rule.guard, positives)
        alarms = _fires(rule.guard, negatives)
        tp, fn, fp = int(hits.sum()), int((~hits).sum()), int(alarms.sum())
        recall = tp / (tp + fn) if tp + fn else 0.0
        precision = tp / (tp + fp) if tp + fp else 0.0
        enough = tp + fn >= cfg.min_positives
        passed = enough and recall >= cfg.min_recall and precision >= cfg.min_precision
        checks.append(
            RuleCheck(
                "V5",
                passed,
                f"recall {recall:.2f} on {tp + fn} tagged, precision {precision:.2f} "
                f"with {fp} false firings on {alarms.shape[0]} rehearsal samples",
            )
        )
    else:
        checks.append(RuleCheck("V5", False, "not checked"))
    return RuleVerdict(rule.rule_id, tuple(checks))
