# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""``brain-vpa-eval``: paired ablation runs (Table 6) with Wilson, McNemar and Holm.

List the registry (every arm of Table 6, with what it needs)::

    brain-vpa-eval --list

Fly arms on the same test worlds and write ``report.json`` and ``report.md``::

    brain-vpa-eval --out runs/eval --arms A2.none,A2.shield,A2.attenuation,A2.both \\
        --episodes 180 --checkpoint runs/stage2/models.pt

Stage S0 dry run on random weights, with the privileged expert standing in for a trained
cerebellum and the geometric milestone gate::

    brain-vpa-eval --out runs/eval-s0 --tiny --policy expert --bootstrap --episodes 10

Milestone gates and goal routes (Milestone 13): ``--gate geometric`` (the waypoint within
0.5 m, the old ``--bootstrap``), ``--gate latent`` (the calibrated ``tau`` alone, the old
``--no-bootstrap``) or ``--gate combined`` (the calibrated ``tau`` and the waypoint within
``--combined-radius-m``, the conjunctive gate of Eq. 28); ``--goal projected`` (``P_down``) or
``--goal oracle`` (the simulator's view at the waypoint, a diagnostic); ``--goal-support
retrieval`` replaces goals outside the calibrated latent support by retrieval (G1) and
reports the fallback rate.

Under the geometric gate an evaluation flies D13 (c) (Milestone 16, J41 and J42): the escalation
ladder's progress is a new best horizontal distance in metres to the milestone's waypoint and
a stall is declared after the stack's 2 s, for every policy (``GEOMETRIC_EVAL_STACK``).
``--progress latent --t-det-us 60000000`` flies the collection's settings instead (runs 1-5 and
run 6's control arm), which the wake calibration and the collection keep.

Missions fly in parallel with ``--workers N`` (spawned processes; ``N x threads`` never exceeds
the CPUs, ``--threads`` sets the torch threads per worker) and come back in seed order, with
the episodes one process flies at the same thread count. ``--settle-us T`` turns on the
stop-then-snapshot at L3 (``ladder.t_settle_us``) for an A/B comparison.

``--plant px4_gazebo`` (Milestone 14) flies the missions in real time against PX4 SITL in
Gazebo on its camera's frames, one simulator per worker (``brain_vpa.app.gazebo_plant``); the
report adds each arm's timing-invalid flights and real-time numbers::

    brain-vpa-eval --out runs/eval-gz --tiny --policy expert --gate geometric \\
        --episodes 50 --plant px4_gazebo --workers 3
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..config import StackConfig, from_mapping, load_yaml
from ..embodiments.rendering import LEGACY_RENDERER, RENDERER_VERSION, RENDERERS
from ..eval.dagger import BOOTSTRAP_RUNTIME, BOOTSTRAP_STACK
from ..eval.registry import ARMS, FAMILIES, GAZEBO_POSE_YAW_RAD, POSE_YAW_RAD
from ..eval.report import write_report
from ..eval.runner import EvalConfig, run_paired
from ..models import TINY_MODEL, ModelConfig
from ..runtime.fast_loop import PROGRESS_SPACES
from .calibration import calibrated_uncertainty_sustain
from .gazebo_plant import add_plant_arguments, apply_plant_options
from .realtime_options import add_inference_arguments, inference_placement

__all__ = [
    "GATES",
    "GEOMETRIC_EVAL_STACK",
    "add_goal_arguments",
    "add_parallel_arguments",
    "add_renderer_argument",
    "add_uncertainty_sustain_argument",
    "apply_shared_options",
    "load_eval_config",
    "main",
    "registry_table",
    "stack_config_from_args",
    "uncertainty_sustain",
]


def load_eval_config(path: str | Path | None) -> EvalConfig:
    """``configs/eval_ablations.yaml`` (or the defaults when ``path`` is ``None``)."""
    if path is None:
        return EvalConfig()
    return from_mapping(EvalConfig, load_yaml(path))


def registry_table() -> str:
    """The registry as a Markdown table."""
    lines = ["| arm | kind | variant | reference | requires |", "|---|---|---|---|---|"]
    for item in ARMS.values():
        reference = "yes" if FAMILIES[item.family].reference == item.arm_id else ""
        lines.append(
            f"| {item.arm_id} | {item.kind} | {item.label} | {reference} | {item.requires} |"
        )
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="brain-vpa-eval", description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, help="evaluation YAML (eval_ablations.yaml)")
    parser.add_argument("--stack-config", type=Path, help="stack YAML (quadrotor_px4_sitl.yaml)")
    parser.add_argument("--out", type=Path, help="output directory")
    parser.add_argument("--list", action="store_true", help="print the ablation registry")
    parser.add_argument("--arms", help="comma-separated arm ids (override)")
    parser.add_argument("--episodes", type=int, help="override episodes (paired missions)")
    parser.add_argument(
        "--split",
        choices=("dev", "test"),
        help="override the seed split: test worlds (the default) or development worlds (checks "
        "outside the evaluation, such as phase C's expert on PX4 in Gazebo)",
    )
    parser.add_argument("--seed-base", type=int, help="override the first seed within the split")
    parser.add_argument("--policy", choices=("learner", "expert"), help="override policy")
    parser.add_argument("--checkpoint", type=Path, help="models.pt for every arm without one")
    parser.add_argument(
        "--calibration",
        type=Path,
        help="directory written by brain-vpa-calibrate (or its calibration.yaml), as for "
        "brain-vpa-run: thresholds and OOD bank for every arm, support bank for A10",
    )
    parser.add_argument("--allow-untrained", action="store_true", help="plumbing runs only")
    parser.add_argument("--tiny", action="store_true", help="tiny random models (smoke runs)")
    parser.add_argument(
        "--bootstrap",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="geometric milestone gate for random weights",
    )
    add_parallel_arguments(parser)
    parser.add_argument(
        "--settle-us",
        type=int,
        metavar="US",
        help="stop-then-snapshot at L3: wait up to US microseconds for the held vehicle to "
        "come to rest before raising (ladder.t_settle_us; 2 s by default, 0 turns it off)",
    )
    add_uncertainty_sustain_argument(parser)
    add_ladder_arguments(parser)
    # An evaluation under the geometric gate flies D13 (c) (J42); the wake calibration's parser
    # does not set this, so its flights keep the collection's settings.
    parser.set_defaults(evaluation_ladder=True)
    add_renderer_argument(parser)
    add_goal_arguments(parser)
    add_plant_arguments(parser, plants=("mock", "px4_gazebo"))
    return parser


#: Gate modes of ``--gate``: the stack overrides they set and the runtime options.
GATES = ("geometric", "latent", "combined")

#: What an evaluation adds to the collection's stack (``BOOTSTRAP_STACK``) under the geometric
#: gate: D13 (c), the ladder's progress in metres with the stack's own stall budget of 2 s
#: (int64 us). Run 6's better arm (R1, J41), the default since J42; ``--progress`` and
#: ``--t-det-us`` come after it. The wake calibration and the collection do not take it.
GEOMETRIC_EVAL_STACK: dict[str, Any] = {"fast.progress": "metres", "ladder.t_det_us": 2_000_000}


def add_goal_arguments(parser: argparse.ArgumentParser) -> None:
    """``--gate``, ``--combined-radius-m``, ``--goal`` and ``--goal-support`` (shared with
    ``brain-vpa-calibrate-wake``)."""
    parser.add_argument(
        "--gate",
        choices=GATES,
        help="milestone gate: geometric (the pose test: the waypoint within 0.5 m and its yaw "
        "within --gate-yaw-deg; = --bootstrap; an evaluation then counts the ladder's progress "
        "in metres with a 2 s stall budget, see --progress), latent (calibrated tau; = "
        "--no-bootstrap) or combined (tau and the waypoint within --combined-radius-m and "
        "--gate-yaw-deg)",
    )
    parser.add_argument(
        "--combined-radius-m",
        type=float,
        default=1.0,
        metavar="M",
        help="radius of the geometric term of the combined gate (default 1.0 m, the tolerance "
        "ball of tau's calibration)",
    )
    parser.add_argument(
        "--gate-yaw-deg",
        metavar="DEG|off",
        help="yaw tolerance of the pose test (Milestone 14): the waypoint's yaw within DEG of "
        "the vehicle's in the geometric and combined gates' precondition, in tau's arrival set "
        "and in the reports' arrivals (default "
        f"{math.degrees(POSE_YAW_RAD):g} on the mock, {math.degrees(GAZEBO_POSE_YAW_RAD):g} "
        "on px4_gazebo); 'off' tests position only, as before",
    )
    parser.add_argument(
        "--goal",
        choices=("projected", "oracle"),
        help="goal latents: projected by P_down (default) or the oracle's rendered view at "
        "each waypoint (simulation only)",
    )
    parser.add_argument(
        "--goal-support",
        choices=("none", "retrieval"),
        help="retrieval: projected goals outside the calibrated latent support are replaced "
        "by the nearest stored latent (G1); reports the fallback rate",
    )


def add_ladder_arguments(parser: argparse.ArgumentParser) -> None:
    """``--progress`` and ``--t-det-us`` (shared with ``brain-vpa-calibrate-wake``): the
    escalation ladder's progress distance and stall budget, applied after the gate's settings,
    so that they hold under ``--gate geometric`` too. There an evaluation flies metres and 2 s
    (D13 (c), ``GEOMETRIC_EVAL_STACK``) and the wake calibration the collection's latent
    progress and 60 s (``BOOTSTRAP_STACK``, E18) unless these options say otherwise."""
    parser.add_argument(
        "--progress",
        choices=PROGRESS_SPACES,
        help="the distance of the ladder's progress events (fast.progress): latent (the "
        "latent distance to the milestone) or metres (the horizontal distance to the "
        "milestone's waypoint, delta_p = fast.progress_m, D13 (c)); the default is the "
        "stack's, and metres in an evaluation under the geometric gate",
    )
    parser.add_argument(
        "--t-det-us",
        type=int,
        metavar="US",
        help="microseconds without progress before the ladder declares a stall "
        "(ladder.t_det_us), after the gate's settings: 2000000 is the stack's own and an "
        "evaluation's under the geometric gate, 60000000 the collection's and the wake "
        "calibration's there (E18; with --progress latent: runs 1-5)",
    )


def add_renderer_argument(parser: argparse.ArgumentParser) -> None:
    """``--renderer`` (shared by the commands that fly missions)."""
    parser.add_argument(
        "--renderer",
        type=int,
        choices=RENDERERS,
        help=f"how the worlds look to the camera (scenario.renderer): {RENDERER_VERSION}, the "
        f"textured renderer (default since Milestone 13), or {LEGACY_RENDERER} for checkpoints "
        "and calibrations made before it; a mismatch with them is refused",
    )


def add_uncertainty_sustain_argument(parser: argparse.ArgumentParser) -> None:
    """``--uncertainty-sustain`` (shared with ``brain-vpa-calibrate-wake``)."""
    parser.add_argument(
        "--uncertainty-sustain",
        metavar="N|calibrated",
        help="decisions sigma_bar must stay at or above sigma_crit to raise UNCERTAINTY "
        "(fast.sustain), overriding the calibration: a number (5, the stack's own, is the "
        "control arm of Milestone 14), or 'calibrated' for the per-flight sustain that "
        "brain-vpa-calibrate reported for --calibration, clamped to [5, 25] (since Milestone "
        "14 calibration.yaml carries it already unless it was calibrated with "
        "--no-apply-uncertainty-sustain)",
    )


def gate_yaw(value: str) -> float | None:
    """Resolve ``--gate-yaw-deg``: a tolerance in ``(0, 180]`` degrees, in radians, or ``off``."""
    if value == "off":
        return None
    try:
        degrees = float(value)
    except ValueError:
        raise SystemExit(f"--gate-yaw-deg: expected degrees or 'off', got {value!r}") from None
    if not 0.0 < degrees <= 180.0:
        raise SystemExit("--gate-yaw-deg must lie in (0, 180] degrees, or be 'off'")
    return math.radians(degrees)


def uncertainty_sustain(value: str, calibration: Path | None) -> int:
    """Resolve ``--uncertainty-sustain``: a positive number of decisions, or ``calibrated``."""
    if value == "calibrated":
        if calibration is None:
            raise SystemExit("--uncertainty-sustain calibrated needs --calibration")
        return calibrated_uncertainty_sustain(calibration)
    try:
        sustain = int(value)
    except ValueError:
        raise SystemExit(
            f"--uncertainty-sustain: expected a number or 'calibrated', got {value!r}"
        ) from None
    if sustain < 1:
        raise SystemExit("--uncertainty-sustain must be at least 1")
    return sustain


def add_parallel_arguments(parser: argparse.ArgumentParser) -> None:
    """``--workers``, ``--threads``, ``--device`` and ``--precision`` (shared by the commands
    that fly missions)."""
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="processes that fly missions in parallel (default 1; at most the CPUs)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        help="torch threads per worker (default: the CPUs divided between the workers); "
        "workers x threads never exceeds the CPUs",
    )
    add_inference_arguments(parser)


def apply_shared_options(cfg: EvalConfig, args: argparse.Namespace) -> EvalConfig:
    """The options that ``brain-vpa-eval`` and ``brain-vpa-calibrate-wake`` share: policy,
    checkpoint, calibration, the bootstrap gate, the stop-then-snapshot, the ladder's progress
    and stall budget, the UNCERTAINTY sustain, the renderer, the plant and where the models
    run. ``args.evaluation_ladder`` (set by ``brain-vpa-eval``'s parser) adds D13 (c) to the
    geometric gate's settings; without it they are the collection's."""
    changes: dict[str, Any] = {}
    placement = inference_placement(args, cfg.inference)
    if placement is not None:
        changes["inference"] = placement
    if args.policy is not None:
        changes["policy"] = args.policy
    if args.checkpoint is not None:
        changes["checkpoints"] = {**cfg.checkpoints, "*": str(args.checkpoint)}
    if args.calibration is not None:
        changes["calibration"] = str(args.calibration)
    if args.allow_untrained or args.tiny:
        changes["allow_untrained"] = True
    overrides, runtime = dict(cfg.stack_overrides), dict(cfg.runtime)
    gate = getattr(args, "gate", None)
    if gate is None and args.bootstrap is None:
        gate = getattr(args, "default_gate", None)  # brain-vpa-calibrate-wake: geometric
    if args.bootstrap is not None:
        implied = "geometric" if args.bootstrap else "latent"
        if gate is not None and gate != implied:
            raise SystemExit(
                f"--gate {gate} contradicts --{'' if args.bootstrap else 'no-'}bootstrap"
            )
        gate = implied
    if gate == "geometric":
        overrides.update(BOOTSTRAP_STACK)
        if getattr(args, "evaluation_ladder", False):  # an evaluation flies D13 (c) (J42)
            overrides.update(GEOMETRIC_EVAL_STACK)
        runtime.update(BOOTSTRAP_RUNTIME)
    elif gate in ("latent", "combined"):
        overrides = {k: v for k, v in overrides.items() if k not in BOOTSTRAP_STACK}
        runtime = {k: v for k, v in runtime.items() if k not in BOOTSTRAP_RUNTIME}
        if gate == "combined":
            if not args.combined_radius_m > 0.0:
                raise SystemExit("--combined-radius-m must be positive")
            runtime.update(preconditions=True, precondition_radius_m=args.combined_radius_m)
    if getattr(args, "gate_yaw_deg", None) is not None:
        runtime["precondition_yaw_rad"] = gate_yaw(args.gate_yaw_deg)
    if getattr(args, "goal", None) is not None:
        runtime["goal"] = args.goal
    if getattr(args, "goal_support", None) is not None:
        runtime["goal_support"] = args.goal_support
    if args.settle_us is not None:
        overrides["ladder.t_settle_us"] = args.settle_us
    # The ladder's progress and stall budget come after the gate's settings (D13 (c)).
    progress = getattr(args, "progress", None)
    if progress is not None:
        overrides["fast.progress"] = progress
    t_det_us = getattr(args, "t_det_us", None)
    if t_det_us is not None:
        if t_det_us < 1:
            raise SystemExit("--t-det-us must be a positive number of microseconds")
        overrides["ladder.t_det_us"] = int(t_det_us)
    if args.uncertainty_sustain is not None:
        calibration = changes.get("calibration", cfg.calibration)
        overrides["fast.sustain"] = uncertainty_sustain(
            args.uncertainty_sustain, None if calibration is None else Path(calibration)
        )
    plant = apply_plant_options(args, cfg.plant, cfg.gazebo, cfg.scenario.renderer)
    renderer = plant.pop("renderer", args.renderer)
    changes.update(plant)
    if renderer is not None:
        changes["scenario"] = dataclasses.replace(cfg.scenario, renderer=renderer)
    return dataclasses.replace(cfg, stack_overrides=overrides, runtime=runtime, **changes)


def stack_config_from_args(args: argparse.Namespace) -> StackConfig:
    """``--stack-config`` (or the defaults), with the tiny model for ``--tiny``."""
    stack_cfg = StackConfig.from_yaml(args.stack_config) if args.stack_config else StackConfig()
    if args.tiny:
        stack_cfg = dataclasses.replace(stack_cfg, model=ModelConfig(**TINY_MODEL))
    return stack_cfg


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.list:
        print(registry_table())
        return 0
    if args.out is None:
        raise SystemExit("pass --out DIR (or --list)")
    cfg = load_eval_config(args.config)
    changes: dict[str, Any] = {}
    if args.arms:
        changes["arms"] = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    if args.episodes is not None:
        changes["episodes"] = args.episodes
    if args.split is not None:
        changes["split"] = args.split
    if args.seed_base is not None:
        changes["seed_base"] = args.seed_base
    cfg = apply_shared_options(dataclasses.replace(cfg, **changes), args)
    stack_cfg = stack_config_from_args(args)
    result = run_paired(cfg, stack_cfg, progress=print, workers=args.workers, threads=args.threads)
    json_path, md_path = write_report(result, args.out)
    print(md_path.read_text())
    for note in result.execution.get("notes", []):
        print(f"note: {note}")
    print(f"wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
