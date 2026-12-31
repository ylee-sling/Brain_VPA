# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Text interface of a language-model cortex: request rendering and plan parsing.

The planner is asked for one JSON object. Parsing is strict: anything that is not a valid plan
for this interface raises :class:`PlanError` with a message that can be fed back to the model.
Nothing the model writes reaches the subcortex without passing through here and then through
the D-bus validation.

JSON schema of a plan (times in seconds, angles in radians)::

    {"milestones": [{"description": str, "waypoint": [x, y, z, yaw]?, "dwell_timeout_s": num?,
                     "state_bands": {"<state label>": [low, high]}?}, ...],
     "enabled_primitives": [int, ...]?, "shield_param_index": int?, "ttl_s": num?,
     "envelope": {"energy_budget_j": num, "theta_max_c": num, "v_ref_mps": num,
                  "time_budget_s": num}?,
     "rule": {"id": str, "guard": [[{"feature": str, "min": num?, "max": num?}, ...], ...],
              "steps": [{"primitive": int, "milestone": int}, ...],
              "priority": int?, "shield_param_index": int?, "max_reentry": int?}?}
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..contracts.packets import (
    AllostaticEnvelope,
    InterfaceSpec,
    PacketValidationError,
    SymbolicPrecondition,
)
from ..contracts.rules import (
    Guard,
    MilestoneSpec,
    PlanRequest,
    PlanResponse,
    RuleDraft,
    rule_feature_labels,
)
from .planner import PlanError

__all__ = [
    "PlanDefaults",
    "PlanFields",
    "extract_json",
    "parse_number",
    "parse_plan",
    "parse_plan_fields",
    "parse_shield_index",
    "render_request",
]

SCHEMA_HINT = (
    '{"milestones":[{"description":"...","waypoint":[x,y,z,yaw],"dwell_timeout_s":20}],'
    '"enabled_primitives":[0,1],"shield_param_index":0,"ttl_s":5,'
    '"rule":{"id":"...","guard":[[{"feature":"min_free_range_m","max":1.0}]],'
    '"steps":[{"primitive":1,"milestone":0}]}}'
)


@dataclass(frozen=True, slots=True, kw_only=True)
class PlanDefaults:
    """Values used for fields the planner leaves out."""

    envelope: AllostaticEnvelope
    ttl_us: int = 5_000_000
    dwell_timeout_us: int = 20_000_000
    max_milestones: int = 16


def render_request(
    request: PlanRequest, spec: InterfaceSpec, primitive_names: tuple[str, ...] = ()
) -> str:
    """Plain-text rendering of ``PlanRequest`` (the text counterpart of ``P_up``)."""
    lines = [
        "You are the planning cortex of an autonomous vehicle. A fast controller executes your "
        "milestones; a safety shield overrides any unsafe motion. Reply with one JSON object "
        "and nothing else.",
        f"Instruction: {request.instruction}",
    ]
    if request.pose is not None:
        x, y, z = (float(v) for v in request.pose.position_m)
        lines.append(
            f"Pose (odometry frame): x={x:.2f} m, y={y:.2f} m, z={z:.2f} m, "
            f"yaw={request.pose.yaw_rad:.2f} rad"
        )
    interrupt = request.interrupt
    if interrupt is None:
        lines.append("Situation: mission start, no plan is active.")
    else:
        free = ", ".join(f"{v:.1f}" for v in interrupt.b.free_range_m)
        sigma = interrupt.sigma_bar_window
        lines += [
            f"Interrupt: cause={interrupt.cause.name}, epoch={interrupt.j}, the controller was "
            f"on milestone {interrupt.m} of the previous plan.",
            f"Free range per azimuth sector [m], sector 0 starts at "
            f"{interrupt.b.azimuth_min_rad:.2f} rad, counter-clockwise: [{free}]",
            f"Retrace path available: {'yes' if interrupt.b.retrace_available else 'no'}",
            f"Predictor uncertainty (recent): mean {float(sigma.mean()):.2f}, "
            f"max {float(sigma.max()):.2f}",
            f"Energy left: {interrupt.energy_thermal.energy_j / 1000.0:.1f} kJ; junction "
            f"temperature: {interrupt.energy_thermal.theta_c:.0f} C",
        ]
    names = primitive_names or tuple(f"primitive {i}" for i in range(spec.n_primitives))
    lines.append("Primitives: " + "; ".join(f"{i}={name}" for i, name in enumerate(names)))
    lines.append(f"Shield parameter sets: 0 (nominal) to {spec.n_shield_param_sets - 1}.")
    if request.retrieved:
        lines.append("Related past episodes: " + " | ".join(request.retrieved))
    lines.append(f"Guard features for rules: {', '.join(rule_feature_labels(spec)[-(3 + 2) :])}.")
    lines.append(f"JSON schema by example: {SCHEMA_HINT}")
    return "\n".join(lines)


def extract_json(text: str) -> dict[str, Any]:
    """Return the first balanced JSON object in ``text``."""
    start = text.find("{")
    while start != -1:
        depth, in_string, escaped = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
            elif ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        loaded = json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        break
                    if isinstance(loaded, dict):
                        return loaded
                    break
        start = text.find("{", start + 1)
    raise PlanError("the reply contains no JSON object")


def _number(value: Any, name: str, *, low: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise PlanError(f"{name} must be a finite number")
    if low is not None and value < low:
        raise PlanError(f"{name} must be >= {low}")
    return float(value)


def _integer(value: Any, name: str, *, low: int = 0, high: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PlanError(f"{name} must be an integer")
    if value < low or (high is not None and value > high):
        raise PlanError(f"{name}={value} is out of range")
    return value


def parse_number(value: Any, name: str, *, low: float | None = None) -> float:
    """A finite JSON number as a float (``PlanError`` otherwise), at least ``low``."""
    return _number(value, name, low=low)


def _band_rows(
    bands: dict[str, tuple[float | None, float | None]], labels: tuple[str, ...], what: str
) -> SymbolicPrecondition:
    rows, bounds, names = [], [], []
    for label, (low, high) in bands.items():
        if label not in labels:
            raise PlanError(f"unknown {what} {label!r}")
        index = labels.index(label)
        if low is not None:
            row = np.zeros(len(labels), dtype=np.float32)
            row[index] = -1.0
            rows.append(row)
            bounds.append(-low)
            names.append(f"{label}>={low:g}")
        if high is not None:
            row = np.zeros(len(labels), dtype=np.float32)
            row[index] = 1.0
            rows.append(row)
            bounds.append(high)
            names.append(f"{label}<={high:g}")
    if not rows:
        return SymbolicPrecondition.always(len(labels))
    return SymbolicPrecondition(
        a=np.stack(rows), b=np.array(bounds, dtype=np.float32), labels=tuple(names)
    )


def _milestone(item: Any, index: int, spec: InterfaceSpec, defaults: PlanDefaults) -> MilestoneSpec:
    name = f"milestones[{index}]"
    if not isinstance(item, dict):
        raise PlanError(f"{name} must be an object")
    description = item.get("description")
    if not isinstance(description, str) or not description.strip():
        raise PlanError(f"{name}.description must be a non-empty string")
    waypoint = None
    if item.get("waypoint") is not None:
        raw = item["waypoint"]
        if not isinstance(raw, list) or len(raw) != spec.d_goal_feature:
            raise PlanError(f"{name}.waypoint must have {spec.d_goal_feature} numbers")
        waypoint = tuple(_number(v, f"{name}.waypoint") for v in raw)
    elif spec.d_goal_feature:
        raise PlanError(f"{name}.waypoint is required on this vehicle")
    timeout_us = defaults.dwell_timeout_us
    if item.get("dwell_timeout_s") is not None:
        timeout_us = round(
            _number(item["dwell_timeout_s"], f"{name}.dwell_timeout_s", low=0.1) * 1e6
        )
    precondition = None
    if item.get("state_bands") is not None:
        raw_bands = item["state_bands"]
        if not isinstance(raw_bands, dict):
            raise PlanError(f"{name}.state_bands must be an object")
        bands: dict[str, tuple[float | None, float | None]] = {}
        for label, pair in raw_bands.items():
            if not isinstance(pair, list) or len(pair) != 2:
                raise PlanError(f"{name}.state_bands[{label!r}] must be [low, high]")
            low, high = (_number(v, f"{name}.state_bands[{label!r}]") for v in pair)
            if low > high:
                raise PlanError(f"{name}.state_bands[{label!r}]: low exceeds high")
            bands[str(label)] = (low, high)
        labels = spec.state_labels or tuple(f"s{i}" for i in range(spec.d_state))
        precondition = _band_rows(bands, labels, "state label")
    return MilestoneSpec(
        description=description.strip(),
        waypoint=waypoint,
        precondition=precondition,
        dwell_timeout_us=timeout_us,
    )


def _rule(item: Any, spec: InterfaceSpec, request: PlanRequest, n_milestones: int) -> RuleDraft:
    if not isinstance(item, dict):
        raise PlanError("rule must be an object")
    if request.interrupt is None:
        raise PlanError("a rule can only be proposed in answer to an interrupt")
    labels = rule_feature_labels(spec)
    raw_guard = item.get("guard")
    if not isinstance(raw_guard, list) or not raw_guard:
        raise PlanError("rule.guard must be a non-empty list of clauses")
    clauses = []
    for clause in raw_guard:
        if not isinstance(clause, list) or not clause:
            raise PlanError("each guard clause must be a non-empty list of inequalities")
        bands: dict[str, tuple[float | None, float | None]] = {}
        for atom in clause:
            if not isinstance(atom, dict) or not isinstance(atom.get("feature"), str):
                raise PlanError("each inequality needs a feature name")
            low = None if atom.get("min") is None else _number(atom["min"], "guard min")
            high = None if atom.get("max") is None else _number(atom["max"], "guard max")
            if low is None and high is None:
                raise PlanError("each inequality needs min or max")
            bands[atom["feature"]] = (low, high)
        clauses.append(_band_rows(bands, labels, "guard feature"))
    raw_steps = item.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        raise PlanError("rule.steps must be a non-empty list")
    steps = []
    for step in raw_steps:
        if not isinstance(step, dict):
            raise PlanError("each rule step must be an object")
        steps.append(
            (
                _integer(step.get("primitive"), "rule step primitive", high=spec.n_primitives - 1),
                _integer(step.get("milestone"), "rule step milestone", high=n_milestones - 1),
            )
        )
    rule_id = item.get("id")
    if not isinstance(rule_id, str) or not rule_id.strip():
        raise PlanError("rule.id must be a non-empty string")
    return RuleDraft(
        rule_id=rule_id.strip(),
        cause=request.interrupt.cause,
        guard=Guard(tuple(clauses)),
        steps=tuple(steps),
        shield_param_index=_integer(
            item.get("shield_param_index", 0),
            "rule.shield_param_index",
            high=spec.n_shield_param_sets - 1,
        ),
        priority=_integer(item.get("priority", 0), "rule.priority"),
        max_reentry=_integer(item.get("max_reentry", 0), "rule.max_reentry", high=8),
    )


@dataclass(frozen=True, slots=True)
class PlanFields:
    """The plan-level fields of a reply that every planner's schema shares (Milestone 17).

    Attributes:
        enabled_primitives: primitive tokens of ``mask_k``, or None for all.
        envelope: the allostatic envelope ``B``.
        ttl_us: time to live [us].
    """

    enabled_primitives: tuple[int, ...] | None
    envelope: AllostaticEnvelope
    ttl_us: int


def parse_plan_fields(
    data: dict[str, Any], spec: InterfaceSpec, defaults: PlanDefaults
) -> PlanFields:
    """``enabled_primitives``, ``envelope`` and ``ttl_s`` of a reply, in that order, with the
    defaults for the ones left out. Raises :class:`PlanError` on any defect."""
    enabled = None
    if data.get("enabled_primitives") is not None:
        raw_enabled = data["enabled_primitives"]
        if not isinstance(raw_enabled, list) or not raw_enabled:
            raise PlanError("enabled_primitives must be a non-empty list")
        enabled = tuple(
            sorted(
                {_integer(v, "enabled_primitives", high=spec.n_primitives - 1) for v in raw_enabled}
            )
        )
    envelope = defaults.envelope
    if data.get("envelope") is not None:
        env = data["envelope"]
        if not isinstance(env, dict):
            raise PlanError("envelope must be an object")
        try:
            envelope = AllostaticEnvelope(
                energy_budget_j=_number(env.get("energy_budget_j"), "envelope.energy_budget_j"),
                theta_max_c=_number(env.get("theta_max_c"), "envelope.theta_max_c"),
                v_ref_mps=_number(env.get("v_ref_mps"), "envelope.v_ref_mps"),
                time_budget_us=round(
                    _number(env.get("time_budget_s"), "envelope.time_budget_s", low=0.0) * 1e6
                ),
            )
        except (PacketValidationError, ValueError) as exc:
            raise PlanError(f"invalid envelope: {exc}") from exc
    ttl_us = defaults.ttl_us
    if data.get("ttl_s") is not None:
        ttl_us = round(_number(data["ttl_s"], "ttl_s", low=0.1) * 1e6)
    return PlanFields(enabled, envelope, ttl_us)


def parse_shield_index(data: dict[str, Any], spec: InterfaceSpec) -> int:
    """``shield_param_index`` of a reply (0 when left out), an index into ``Xi``."""
    return _integer(
        data.get("shield_param_index", 0), "shield_param_index", high=spec.n_shield_param_sets - 1
    )


def parse_plan(
    text: str,
    spec: InterfaceSpec,
    request: PlanRequest,
    defaults: PlanDefaults,
    *,
    tokens: int = 0,
) -> PlanResponse:
    """Parse and validate a planner reply. Raises :class:`PlanError` on any defect."""
    data = extract_json(text)
    raw = data.get("milestones")
    if not isinstance(raw, list) or not raw:
        raise PlanError("milestones must be a non-empty list")
    if len(raw) > defaults.max_milestones:
        raise PlanError(f"at most {defaults.max_milestones} milestones are allowed")
    milestones = tuple(_milestone(item, i, spec, defaults) for i, item in enumerate(raw))
    fields = parse_plan_fields(data, spec, defaults)
    try:
        rule = None
        if data.get("rule") is not None:
            rule = _rule(data["rule"], spec, request, len(milestones))
        return PlanResponse(
            milestones=milestones,
            envelope=fields.envelope,
            enabled_primitives=fields.enabled_primitives,
            shield_param_index=parse_shield_index(data, spec),
            ttl_us=fields.ttl_us,
            rule=rule,
            tokens=tokens,
        )
    except PacketValidationError as exc:
        raise PlanError(f"invalid plan: {exc}") from exc
