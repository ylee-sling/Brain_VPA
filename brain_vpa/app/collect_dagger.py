# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""``brain-vpa-collect``: one DAgger collection iteration with the privileged expert.

Iteration 0, random weights, the expert drives (``beta = 1``)::

    brain-vpa-collect --out data/dagger --episodes 64 --tag it0

Later iterations with a trained checkpoint, the learner drives (``beta = 0``), the expert labels::

    brain-vpa-collect --out data/dagger --episodes 64 --tag it1 --beta 0 \\
        --checkpoint runs/stage2/best.pt --calibration runs/calibration --no-bootstrap

The shards land next to the earlier ones, so the training set aggregates across iterations.
Pass the directory to ``brain-vpa-train-stage1`` and ``brain-vpa-train-stage2`` as ``--data``.
``--plant px4_loopback`` flies the PX4 adapter and link against the built-in fake PX4
(lockstep), with the scenario's cylinders as the known map. ``--plant px4_gazebo`` (Milestone
14) flies PX4 SITL in Gazebo in real time on its camera's frames (renderer 3), on simulator
instance ``--sim-instance`` (``scripts/sitl_sim.sh``, started and stopped here); each shard's
sidecar adds the flight's timing record (``real_time``). Parallel collections use one instance
each::

    brain-vpa-collect --out data/dagger --episodes 50 --tag it0-0 --plant px4_gazebo \\
        --sim-instance 0 --tiny
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..config import StackConfig, from_mapping, load_yaml
from ..eval.dagger import BOOTSTRAP_RUNTIME, BOOTSTRAP_STACK, DaggerConfig, collect
from ..eval.realtime import PLANTS
from ..models import TINY_MODEL, ModelConfig
from ..threads import configure_process
from .gazebo_plant import add_plant_arguments, apply_plant_options
from .realtime_options import add_inference_arguments, inference_placement
from .run_eval import add_renderer_argument

__all__ = ["load_dagger_config", "main"]


def load_dagger_config(path: str | Path | None) -> DaggerConfig:
    """``configs/dagger.yaml`` (or the defaults when ``path`` is ``None``)."""
    if path is None:
        return DaggerConfig()
    return from_mapping(DaggerConfig, load_yaml(path))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="brain-vpa-collect", description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, help="collection YAML (configs/dagger.yaml)")
    parser.add_argument("--stack-config", type=Path, help="stack YAML (quadrotor_px4_sitl.yaml)")
    parser.add_argument("--out", type=Path, required=True, help="dataset directory")
    parser.add_argument("--episodes", type=int, help="override episodes")
    parser.add_argument("--beta", type=float, help="override mixing.beta (expert share)")
    parser.add_argument("--tag", help="override tag (name of the iteration)")
    parser.add_argument("--split", choices=("dev", "test"), help="override the seed split")
    parser.add_argument("--seed-base", type=int, help="override the first scenario seed")
    parser.add_argument("--checkpoint", type=Path, help="fast-loop models.pt")
    parser.add_argument(
        "--calibration",
        type=Path,
        help="directory written by brain-vpa-calibrate (or its calibration.yaml), as for "
        "brain-vpa-run",
    )
    parser.add_argument("--tiny", action="store_true", help="tiny random models (smoke runs)")
    parser.add_argument(
        "--threads",
        type=int,
        help="torch threads of this process, with one BLAS thread (default: torch's own, which "
        "follows OMP_NUM_THREADS)",
    )
    add_inference_arguments(parser)
    add_renderer_argument(parser)
    add_plant_arguments(parser, plants=PLANTS)
    parser.add_argument(
        "--bootstrap",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="geometric milestone gate for random weights (default: as the config says)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.threads is not None:
        if args.threads < 1:
            raise SystemExit("--threads must be at least 1")
        configure_process(args.threads)
    cfg = load_dagger_config(args.config)
    changes: dict[str, Any] = {}
    for name in ("episodes", "tag", "split"):
        if getattr(args, name) is not None:
            changes[name] = getattr(args, name)
    if args.seed_base is not None:
        changes["seed_base"] = args.seed_base
    if args.beta is not None:
        changes["mixing"] = dataclasses.replace(cfg.mixing, beta=args.beta)
    if args.calibration is not None:
        changes["calibration"] = str(args.calibration)
    placement = inference_placement(args, cfg.inference)
    if placement is not None:
        changes["inference"] = placement
    plant = apply_plant_options(args, cfg.plant, cfg.gazebo, cfg.scenario.renderer)
    renderer = plant.pop("renderer", args.renderer)
    changes.update(plant)
    if renderer is not None:
        changes["scenario"] = dataclasses.replace(cfg.scenario, renderer=renderer)
    if args.bootstrap is True:
        changes["stack_overrides"] = {**cfg.stack_overrides, **BOOTSTRAP_STACK}
        changes["runtime"] = {**cfg.runtime, **BOOTSTRAP_RUNTIME}
    elif args.bootstrap is False:
        changes["stack_overrides"] = {
            k: v for k, v in cfg.stack_overrides.items() if k not in BOOTSTRAP_STACK
        }
        changes["runtime"] = {k: v for k, v in cfg.runtime.items() if k not in BOOTSTRAP_RUNTIME}
    cfg = dataclasses.replace(cfg, **changes)
    stack_cfg = StackConfig.from_yaml(args.stack_config) if args.stack_config else StackConfig()
    if args.tiny:
        stack_cfg = dataclasses.replace(stack_cfg, model=ModelConfig(**TINY_MODEL))
    if args.checkpoint is not None:
        stack_cfg = dataclasses.replace(stack_cfg, checkpoint=str(args.checkpoint))
    summary = collect(cfg, stack_cfg, args.out, progress=print)
    print(
        f"wrote {len(summary.written)} episodes to {args.out} "
        f"(outcomes {summary.outcomes}; skipped seeds {list(summary.skipped)}); "
        f"manifest {summary.manifest.name}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
