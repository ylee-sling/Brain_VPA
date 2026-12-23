# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Ablation registry: every variant of Table 6 (A1-A10) as declarative overrides.

An arm never brings its own loop. It is a set of overrides applied to the base stack
configuration (dotted paths into :class:`~brain_vpa.config.StackConfig`), plus a few
stack-level :class:`RuntimeOptions` that are not configuration keys: the cortex invocation
mode, the governor policy, restrictions of the governor's set ``X``, and the two safety
ablations (shield and attenuation). The paired runner builds every arm with the same
assembly code and flies it with the same lockstep loop.

Every arm has a ``kind``. It says what the arm needs before the paired mission runner
can evaluate it:

* ``runtime``: run-time switches only; it runs with any checkpoint.
* ``training``: the models must be trained with the arm's ``training`` (and possibly
  ``collection``) overrides. The runner evaluates such an arm with a checkpoint per arm;
  with ``allow_untrained`` it runs on random weights, which checks the plumbing only.
* ``calibration``: needs a calibration file (``brain-vpa-calibrate``) for the thresholds.
* ``consolidation``: needs the sleep-cycle protocol: mission blocks with consolidation in
  between, measuring wake-rate decay and forgetting. It is declared, not run here.
* ``hardware``: needs the partitioned, threaded runtime on the target (Stage S1).
* ``missing``: the switch does not exist in this codebase yet; ``requires`` says what is
  missing.

Each family names its reference arm (the complete system). Comparisons are paired
against it.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields, replace
from typing import Any, TypeVar

from ..config import from_mapping, to_mapping

__all__ = [
    "ARMS",
    "ARRIVAL_M",
    "FAMILIES",
    "GAZEBO_POSE_YAW_RAD",
    "GOVERNOR_T_AGES",
    "KINDS",
    "POSE_YAW_RAD",
    "Arm",
    "Family",
    "RuntimeOptions",
    "apply_overrides",
    "arm",
    "arms_of",
    "flatten",
    "plant_runtime",
    "pose_yaw_rad",
]

T = TypeVar("T")

#: The pose test of a milestone (Milestone 14): the waypoint within ``ARRIVAL_M`` of the vehicle
#: along both horizontal body axes and its yaw within ``POSE_YAW_RAD`` of the vehicle's. It is
#: the geometric gate's precondition (``Gamma`` of Eq. 28,
#: :func:`~brain_vpa.eval.missions.goal_precondition`), the arrival set of ``tau``'s flight
#: calibration and the arrivals of the reports. ``POSE_YAW_RAD`` is a planning value: the 95th
#: percentile of the expert's yaw error on entering the arrival box over 100 development worlds
#: (seeds 700,000 to 700,099, mock plant), rounded up to a whole degree and never below 10
#: degrees: 13 degrees, with the expert turning to the waypoint's yaw from 2 m at 2/s
#: (``docs/DECISIONS.md``, Y3 and Y6).
ARRIVAL_M = 0.5
POSE_YAW_RAD = math.radians(13.0)
#: The same rule on PX4 SITL in Gazebo (Milestone 14, phase C, block C on the NCP L4): the x500
#: entered the arrival box within 5.3 degrees at the 95th percentile over 50 development worlds
#: (seeds 700,000 to 700,049), so the rule gives its floor, 10 degrees. The mock plant keeps 13,
#: so that run 4's comparisons stay as they were (``docs/DECISIONS.md``, J1).
GAZEBO_POSE_YAW_RAD = math.radians(10.0)


def pose_yaw_rad(plant: str) -> float:
    """The pose test's yaw tolerance on ``plant`` [rad]: ``GAZEBO_POSE_YAW_RAD`` on
    ``px4_gazebo``, ``POSE_YAW_RAD`` on the others."""
    return GAZEBO_POSE_YAW_RAD if plant == "px4_gazebo" else POSE_YAW_RAD


#: Where the governor's profiles take their decision age ``T_age`` (:class:`RuntimeOptions`).
GOVERNOR_T_AGES = ("planning", "ell_max")


def plant_runtime(plant: str) -> dict[str, Any]:
    """The runtime options a configuration defaults per plant (its own ``runtime`` wins): the
    pose test's yaw tolerance (:func:`pose_yaw_rad`) and, on ``px4_gazebo``, the governor's
    ``T_age`` at least ``ell_max`` (Milestone 14, E0); the mock keeps the planning profiles."""
    return {
        "precondition_yaw_rad": pose_yaw_rad(plant),
        "governor_t_age": "ell_max" if plant == "px4_gazebo" else "planning",
    }


KINDS = ("runtime", "training", "calibration", "consolidation", "hardware", "missing")
_RUNNABLE = ("runtime", "training", "calibration")


@dataclass(frozen=True, slots=True, kw_only=True)
class RuntimeOptions:
    """Stack-level switches of an arm that are not configuration keys.

    Attributes:
        cortex: cortical invocation, ``"surprise"`` (LC-NE), ``"clocked"`` or ``"fixed"``.
        cortex_period_us: period of the clocked cortex [us].
        governor: ``"allostatic"``, ``"reactive"``, ``"fixed"`` or ``"none"`` (no
            hypothalamic tier at all: no speed cap, no energy or thermal model).
        euler_steps, ensemble_heads: restrict the governor's set ``X`` (or, without a
            governor, the fixed settings) to these solver steps ``K`` and forward heads.
        shield: ``"enforce"`` or ``"monitor"`` (ablation A2, "no shield").
        attenuation: apply Eq. (7) (``False`` only in ablation A2).
        preconditions: the planner attaches a symbolic precondition to every milestone:
            the waypoint lies within ``precondition_radius_m`` in the body frame (A5) and, with
            ``precondition_yaw_rad``, its yaw within that of the vehicle's.
        precondition_yaw_rad: yaw tolerance of the precondition and of the reports' arrivals
            [rad] (Milestone 14, the pose test); ``None`` tests position only, as before. The
            evaluation and collection configurations default it per plant
            (:func:`pose_yaw_rad`).
        goal_support: ``"none"`` or ``"retrieval"``: goals outside the latent support are
            replaced by the nearest admissible stored latent (A10).
        admissibility: the D-bus refuses goals outside the latent support (G1, A10).
        goal: where goal latents come from: ``"projected"`` (``P_down``, the system) or
            ``"oracle"``, the encoded view at each milestone's waypoint pose, rendered by the
            simulator (a diagnostic of the latent gate without the projection's error;
            Milestone 13, mock plant only).
        governor_t_age: the decision age ``T_age`` the governor's profiles assume in
            Proposition 4's safe speed: ``"planning"``, the roofline model's (the Orin Nano
            Super's, 17-42 ms), or ``"ell_max"``, every profile's raised to at least the stack's
            ``chunk.ell_max_us``, the age the chunks are held to (Milestone 14, E0: real-time
            flights, where the measured age sets ``ell_max``). The evaluation and collection
            configurations default it per plant (:func:`plant_runtime`).
    """

    cortex: str = "surprise"
    cortex_period_us: int = 2_000_000
    governor: str = "allostatic"
    euler_steps: tuple[int, ...] | None = None
    ensemble_heads: tuple[int, ...] | None = None
    shield: str = "enforce"
    attenuation: bool = True
    preconditions: bool = False
    precondition_radius_m: float = 1.0
    precondition_yaw_rad: float | None = POSE_YAW_RAD
    goal_support: str = "none"
    admissibility: bool = False
    goal: str = "projected"
    governor_t_age: str = "planning"

    def __post_init__(self) -> None:
        if self.goal not in ("projected", "oracle"):
            raise ValueError(f"unknown goal source {self.goal!r}")
        if self.governor_t_age not in GOVERNOR_T_AGES:
            raise ValueError(f"unknown governor T_age {self.governor_t_age!r}")
        if self.cortex not in ("surprise", "clocked", "fixed"):
            raise ValueError(f"unknown cortex mode {self.cortex!r}")
        if self.governor not in ("allostatic", "reactive", "fixed", "none"):
            raise ValueError(f"unknown governor policy {self.governor!r}")
        if self.shield not in ("enforce", "monitor"):
            raise ValueError(f"unknown shield mode {self.shield!r}")
        if self.goal_support not in ("none", "retrieval"):
            raise ValueError(f"unknown goal support {self.goal_support!r}")
        if not self.precondition_radius_m > 0.0:
            raise ValueError("precondition_radius_m must be positive")
        yaw = self.precondition_yaw_rad
        if yaw is not None and not 0.0 < yaw <= math.pi:
            raise ValueError(f"precondition_yaw_rad must lie in (0, pi] or be None, got {yaw}")
        for name in ("euler_steps", "ensemble_heads"):
            value = getattr(self, name)
            if value is not None and (not value or min(value) < 1):
                raise ValueError(f"{name} must name positive counts")

    @property
    def needs_support(self) -> bool:
        return self.admissibility or self.goal_support != "none"


Overrides = tuple[tuple[str, Any], ...]


def _o(values: Mapping[str, Any] | None = None) -> Overrides:
    return tuple(sorted((values or {}).items()))


@dataclass(frozen=True, slots=True, kw_only=True)
class Arm:
    """One variant of Table 6.

    Attributes:
        arm_id: ``"<family>.<name>"``.
        family: ``"A1"`` .. ``"A10"``.
        label: the variant in the words of Table 6.
        kind: one of :data:`KINDS`.
        stack: dotted overrides of :class:`~brain_vpa.config.StackConfig`.
        runtime: overrides of the base :class:`RuntimeOptions` of a run (field name, value).
        training: dotted overrides of the training configurations, keyed ``"stage1.*"`` and
            ``"stage2.*"`` (:class:`~brain_vpa.training.common.Stage1Config`,
            :class:`~brain_vpa.training.common.Stage2Config`).
        collection: dotted overrides of :class:`~brain_vpa.eval.dagger.DaggerConfig`.
        consolidation: dotted overrides of
            :class:`~brain_vpa.hippocampus.swr.daemon.ConsolidationConfig`.
        requires: what the arm needs that a plain run does not have.
    """

    arm_id: str
    family: str
    label: str
    kind: str = "runtime"
    stack: Overrides = ()
    runtime: Overrides = ()
    training: Overrides = ()
    collection: Overrides = ()
    consolidation: Overrides = ()
    requires: str = ""

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"{self.arm_id}: unknown kind {self.kind!r}")
        if not self.arm_id.startswith(self.family + "."):
            raise ValueError(f"{self.arm_id}: the id must start with its family")
        if self.kind not in ("runtime", "training") and not self.requires:
            raise ValueError(f"{self.arm_id}: a {self.kind} arm must say what it requires")
        self.runtime_options(RuntimeOptions())  # validates the runtime overrides

    @property
    def runnable(self) -> bool:
        """The paired mission runner can fly it (possibly with a checkpoint or calibration)."""
        return self.kind in _RUNNABLE

    def stack_config(self, base: T) -> T:
        """``base`` with this arm's overrides (``base`` itself is never modified)."""
        return apply_overrides(base, dict(self.stack))

    def runtime_options(self, base: RuntimeOptions) -> RuntimeOptions:
        """``base`` with this arm's runtime overrides."""
        values = dict(self.runtime)
        unknown = set(values) - {f.name for f in fields(RuntimeOptions)}
        if unknown:
            raise KeyError(f"{self.arm_id}: unknown runtime options {sorted(unknown)}")
        return replace(base, **values) if values else base


@dataclass(frozen=True, slots=True)
class Family:
    """One row of Table 6."""

    family: str
    module: str
    variants: str
    primary: tuple[str, ...]
    reference: str


def flatten(config: Any) -> dict[str, Any]:
    """Dotted-path view of a configuration dataclass (tuples of scalars are leaves)."""
    out: dict[str, Any] = {}

    def walk(prefix: str, value: Any) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                walk(f"{prefix}.{key}" if prefix else key, item)
        else:
            out[prefix] = value

    walk("", to_mapping(config))
    return out


def apply_overrides(base: T, overrides: Mapping[str, Any]) -> T:
    """A new configuration with dotted-path overrides applied (validated by the loader:
    an unknown path is a ``KeyError``, an invalid value fails the dataclass checks)."""
    if not overrides:
        return base
    data = to_mapping(base)
    for path, value in overrides.items():
        keys = path.split(".")
        node = data
        for key in keys[:-1]:
            child = node.get(key)
            if not isinstance(child, dict):
                raise KeyError(f"{path}: {key!r} is not a configuration section")
            node = child
        if keys[-1] not in node:
            raise KeyError(f"{path}: unknown configuration key {keys[-1]!r}")
        node[keys[-1]] = value
    return from_mapping(type(base), data)


# ---------------------------------------------------------------------------------------
# Table 6
# ---------------------------------------------------------------------------------------
FAMILIES: dict[str, Family] = {
    f.family: f
    for f in (
        Family(
            "A1",
            "Cortex",
            "fixed goal packet; clocked invocation every T seconds; surprise-gated (LC-NE)",
            ("success", "cortical_tokens"),
            "A1.surprise",
        ),
        Family(
            "A2",
            "Amygdala",
            "no shield; shield without attenuation; attenuation without shield; both",
            ("collision", "timeout"),
            "A2.both",
        ),
        Family(
            "A3",
            "Hippocampus",
            "no consolidation; unprioritized replay; full fine-tuning; skill-gated adapters",
            ("wake_rate_decay", "forgetting"),
            "A3.gated",
        ),
        Family(
            "A4",
            "Hypothalamus",
            "fixed power mode; reactive throttling; allostatic governor",
            ("energy_j", "thermal_violations"),
            "A4.allostatic",
        ),
        Family(
            "A5",
            "Basal ganglia",
            "latent gate; + symbolic precondition; + dwell; variance-scaled vs conformal",
            ("false_passes", "stalls"),
            "A5.conformal",
        ),
        Family(
            "A6",
            "Cerebellum (forward)",
            "solver without z_hat_{t+nu} in e_t; single head; five heads",
            ("success", "auroc_sigma"),
            "A6.five_heads",
        ),
        Family(
            "A7",
            "Cerebellum (inverse)",
            "K1-K5 singly and combined; K in {1, 2, 3}",
            ("swap_sensitivity", "success"),
            "A7.all",
        ),
        Family(
            "A8",
            "Thalamus",
            "from-scratch encoder; frozen distilled backbone; plain, split, queue, grouped",
            ("success", "effective_rank"),
            "A8.split",
        ),
        Family(
            "A9",
            "Brainstem",
            "single-threaded vs partitioned; capture-time indexing; cross-fade width",
            ("setpoint_gap_ms", "setpoint_step"),
            "A9.fade_10ms",
        ),
        Family(
            "A10",
            "Association tracts",
            "retrieved, generated and projected goals; with and without admissibility test",
            ("refusal_rate", "success"),
            "A10.projected",
        ),
    )
}

#: Model switches of the remedies that are switches (K1, K2). Every A7 arm sets both
#: explicitly, so that an arm means the same whatever the defaults are.
_REMEDY_SWITCHES: tuple[str, ...] = ("k1", "k2")
_TRAIN_OFF: dict[str, Any] = {
    "stage1.lambda_aux": 0.0,
    "stage2.lambda_swap": 0.0,
    "stage2.lambda_fel": 0.0,
}
_K3_COLLECTION_OFF: dict[str, Any] = {"perturbation.bound": []}
#: Weight of ``L_FEL`` (Eq. 34) in the arms that keep K5 (docs/DECISIONS.md T5). The Stage 2
#: default is 0 (K5 off), so the arms set it explicitly either way.
_K5_LAMBDA_FEL = 0.05


def _a7(name: str, label: str, keep: Iterable[str]) -> Arm:
    """A7 arm that keeps the remedies in ``keep`` and switches the others off."""
    kept = set(keep)
    stack: dict[str, Any] = {f"model.{k}": k.upper() in kept for k in _REMEDY_SWITCHES}
    training = {}
    if "K3" not in kept:
        training["stage2.lambda_swap"] = 0.0
    if "K4" not in kept:
        training["stage1.lambda_aux"] = 0.0
    training["stage2.lambda_fel"] = _K5_LAMBDA_FEL if "K5" in kept else 0.0
    collection = {} if "K3" in kept else dict(_K3_COLLECTION_OFF)
    for key, value in stack.items():
        training[f"stage1.{key}"] = value
        training[f"stage2.{key}"] = value
    return Arm(
        arm_id=f"A7.{name}",
        family="A7",
        label=label,
        kind="training",
        stack=_o(stack),
        training=_o(training),
        collection=_o(collection),
        requires="checkpoints trained (and data collected) with the arm's overrides",
    )


def _build() -> dict[str, Arm]:
    arms: list[Arm] = [
        # A1 cortex
        Arm(
            arm_id="A1.fixed",
            family="A1",
            label="fixed goal packet",
            runtime=_o({"cortex": "fixed"}),
        ),
        Arm(
            arm_id="A1.clocked",
            family="A1",
            label="clocked invocation every 2 s",
            runtime=_o({"cortex": "clocked", "cortex_period_us": 2_000_000}),
        ),
        Arm(arm_id="A1.surprise", family="A1", label="surprise-gated invocation (LC-NE)"),
        # A2 amygdala
        Arm(
            arm_id="A2.none",
            family="A2",
            label="no shield (and no attenuation)",
            runtime=_o({"shield": "monitor", "attenuation": False}),
        ),
        Arm(
            arm_id="A2.shield",
            family="A2",
            label="shield without uncertainty attenuation",
            runtime=_o({"attenuation": False}),
        ),
        Arm(
            arm_id="A2.attenuation",
            family="A2",
            label="attenuation without shield",
            runtime=_o({"shield": "monitor"}),
        ),
        Arm(arm_id="A2.both", family="A2", label="shield and attenuation"),
        # A3 hippocampus
        Arm(
            arm_id="A3.none",
            family="A3",
            label="no consolidation",
            kind="consolidation",
            requires="sleep-cycle protocol (mission blocks without consolidation)",
        ),
        Arm(
            arm_id="A3.uniform",
            family="A3",
            label="unprioritized replay",
            kind="consolidation",
            consolidation=_o({"eta": 0.0, "lambda_a": 0.0}),
            requires="sleep-cycle protocol; replay with q uniform (eta = lambda_a = 0, Eq. 14)",
        ),
        Arm(
            arm_id="A3.full_finetune",
            family="A3",
            label="full fine-tuning without gating",
            kind="missing",
            requires=(
                "an installer that fine-tunes the base weights; the skill-gated installer "
                "refuses any change to old primitives by design (W4, Proposition 2)"
            ),
        ),
        Arm(
            arm_id="A3.gated",
            family="A3",
            label="skill-gated adapters",
            kind="consolidation",
            requires="sleep-cycle protocol (mission blocks with brain-vpa-consolidate between)",
        ),
        # A4 hypothalamus
        Arm(
            arm_id="A4.fixed",
            family="A4",
            label="fixed power mode",
            runtime=_o({"governor": "fixed"}),
        ),
        Arm(
            arm_id="A4.reactive",
            family="A4",
            label="reactive throttling",
            runtime=_o({"governor": "reactive"}),
        ),
        Arm(arm_id="A4.allostatic", family="A4", label="allostatic governor"),
        # A5 basal ganglia
        Arm(
            arm_id="A5.latent",
            family="A5",
            label="latent gate",
            stack=_o({"fast.n_dw": 1, "fast.gate_threshold": None}),
            runtime=_o({"preconditions": False}),
        ),
        Arm(
            arm_id="A5.precondition",
            family="A5",
            label="latent gate with symbolic precondition",
            stack=_o({"fast.n_dw": 1, "fast.gate_threshold": None}),
            runtime=_o({"preconditions": True}),
        ),
        Arm(
            arm_id="A5.dwell",
            family="A5",
            label="with precondition and dwell (variance-scaled tau*)",
            stack=_o({"fast.gate_threshold": None}),
            runtime=_o({"preconditions": True}),
        ),
        Arm(
            arm_id="A5.conformal",
            family="A5",
            label="with precondition and dwell, conformal threshold",
            kind="calibration",
            runtime=_o({"preconditions": True}),
            requires="fast.gate_threshold from brain-vpa-calibrate (Lemma 1) on held-out data",
        ),
        # A6 cerebellum, forward model
        Arm(
            arm_id="A6.no_zhat",
            family="A6",
            label="solver without z_hat_{t+nu} in e_t",
            kind="missing",
            requires="a ModelConfig switch that drops z_hat_{t+nu} from the solver conditioning",
        ),
        Arm(
            arm_id="A6.single_head",
            family="A6",
            label="single forward head",
            runtime=_o({"ensemble_heads": (1,)}),
        ),
        Arm(
            arm_id="A6.five_heads",
            family="A6",
            label="five forward heads",
            runtime=_o({"ensemble_heads": (5,)}),
        ),
        # A7 cerebellum, inverse model
        _a7("none", "no remedy", ()),
        _a7("k1", "K1 only (efference copy to P_omega only)", ("K1",)),
        _a7("k2", "K2 only (innovation-normalised targets)", ("K2",)),
        _a7("k3", "K3 only (interventional aggregation)", ("K3",)),
        _a7("k4", "K4 only (control-relevant latent supervision)", ("K4",)),
        _a7("k5", "K5 only (feedback-error learning from the shield)", ("K5",)),
        _a7("all", "K1-K5 combined", ("K1", "K2", "K3", "K4", "K5")),
        *(
            Arm(
                arm_id=f"A7.euler{k}",
                family="A7",
                label=f"K = {k} Euler steps",
                runtime=_o({"euler_steps": (k,)}),
                training=_o({"stage2.euler_steps": k}),
            )
            for k in (1, 2, 3)
        ),
        # A8 thalamus
        Arm(
            arm_id="A8.scratch",
            family="A8",
            label="from-scratch encoder",
            kind="training",
            requires="a checkpoint trained from scratch",
        ),
        Arm(
            arm_id="A8.frozen_distilled",
            family="A8",
            label="frozen distilled backbone",
            kind="training",
            stack=_o({"model.encoder": "vit_s", "model.freeze_backbone": True}),
            training=_o(
                {
                    "stage1.model.encoder": "vit_s",
                    "stage1.model.freeze_backbone": True,
                    "stage2.model.encoder": "vit_s",
                    "stage2.model.freeze_backbone": True,
                }
            ),
            requires="pretrained backbone weights (model.backbone_weights) and a checkpoint",
        ),
        *(
            Arm(
                arm_id=f"A8.{mode}",
                family="A8",
                label=f"{label} covariance penalty",
                kind="training",
                training=_o({"stage1.vicreg.mode": mode}),
                requires="a checkpoint trained with this covariance estimator",
            )
            for mode, label in (
                ("plain", "baseline (VPA's biased estimator)"),
                ("split", "split-batch"),
                ("queue", "queue"),
                ("grouped", "grouped"),
            )
        ),
        # A9 brainstem
        Arm(
            arm_id="A9.single_threaded",
            family="A9",
            label="single-threaded scheduling",
            kind="hardware",
            requires="wall-clock runs on the target; lockstep runs are single-threaded",
        ),
        Arm(
            arm_id="A9.partitioned",
            family="A9",
            label="partitioned scheduling",
            kind="hardware",
            requires="the threaded runtime on the target (Stage S1)",
        ),
        Arm(
            arm_id="A9.arrival_index",
            family="A9",
            label="without capture-time indexing",
            stack=_o({"chunk.capture_time_indexing": False}),
        ),
        *(
            Arm(
                arm_id=f"A9.fade_{name}",
                family="A9",
                label=f"cross-fade width {fade // 1000} ms",
                stack=_o({"chunk.fade_us": fade}),
            )
            for name, fade in (("0ms", 0), ("5ms", 5_000), ("10ms", 10_000), ("20ms", 20_000))
        ),
        # A10 association tracts
        Arm(arm_id="A10.projected", family="A10", label="projected goals"),
        Arm(
            arm_id="A10.projected_admissible",
            family="A10",
            label="projected goals with the admissibility test",
            runtime=_o({"admissibility": True}),
        ),
        Arm(
            arm_id="A10.retrieved",
            family="A10",
            label="retrieved goals (projection with retrieval fallback)",
            runtime=_o({"goal_support": "retrieval"}),
        ),
        Arm(
            arm_id="A10.retrieved_admissible",
            family="A10",
            label="retrieved goals with the admissibility test",
            runtime=_o({"goal_support": "retrieval", "admissibility": True}),
        ),
        Arm(
            arm_id="A10.generated",
            family="A10",
            label="generated goals",
            kind="missing",
            requires="a generative goal model in the association tracts",
        ),
    ]
    registry: dict[str, Arm] = {}
    for item in arms:
        if item.arm_id in registry:
            raise ValueError(f"duplicate arm {item.arm_id}")
        registry[item.arm_id] = item
    return registry


#: All arms of Table 6, keyed by id.
ARMS: dict[str, Arm] = _build()


def arm(arm_id: str) -> Arm:
    try:
        return ARMS[arm_id]
    except KeyError:
        raise KeyError(f"unknown arm {arm_id!r}; known: {', '.join(ARMS)}") from None


def arms_of(family: str) -> list[Arm]:
    return [a for a in ARMS.values() if a.family == family]
