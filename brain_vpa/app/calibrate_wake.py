# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""``brain-vpa-calibrate-wake``: split-conformal ``theta_0`` of the LC-NE gate (Eq. 27).

Run it after ``brain-vpa-calibrate``, on that command's output directory, which it updates in
place: ``lcne.theta0`` in ``calibration.yaml``, the per-flight statistics in
``calibration.npz`` and a ``wake`` block in ``summary.json``. It flies ``--flights`` held-out
missions (development split, worlds ``--seed-base`` onward) under the evaluation protocol with
the gate recording only, and bounds the share of such flights that wake the cortex on
Eq. (27) by ``--alpha`` (see :mod:`brain_vpa.eval.wake`)::

    brain-vpa-calibrate-wake --checkpoint runs/it0/stage2/best.pt \\
        --calibration runs/it0/calibration --flights 50 --workers 8

The expert drives and the geometric milestone gate is used unless ``--policy learner`` or
``--no-bootstrap`` is given. Pass the same ``--settle-us``, ``--uncertainty-sustain`` and
``--renderer`` as the evaluations that will use the calibration.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from ..eval.wake import DEFAULT_FLIGHTS, DEFAULT_SEED_BASE, calibrate_wake, write_wake_calibration
from .run_eval import (
    add_parallel_arguments,
    add_renderer_argument,
    add_uncertainty_sustain_argument,
    apply_shared_options,
    load_eval_config,
    stack_config_from_args,
)

__all__ = ["main"]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="brain-vpa-calibrate-wake", description=__doc__.split("\n")[0]
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        required=True,
        help="directory written by brain-vpa-calibrate (updated in place)",
    )
    parser.add_argument("--checkpoint", type=Path, help="models.pt the evaluations will use")
    parser.add_argument("--flights", type=int, default=DEFAULT_FLIGHTS, help="held-out flights")
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="bound on the share of held-out flights that wake the cortex on Eq. (27)",
    )
    parser.add_argument(
        "--seed-base",
        type=int,
        default=DEFAULT_SEED_BASE,
        help="first development-split world (disjoint from collection and calibration seeds)",
    )
    parser.add_argument(
        "--policy", choices=("learner", "expert"), default="expert", help="who drives"
    )
    parser.add_argument(
        "--bootstrap",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="geometric milestone gate (default), as in the expert and geometric evaluations",
    )
    parser.add_argument(
        "--settle-us",
        type=int,
        metavar="US",
        help="stop-then-snapshot at L3, as in the evaluations (ladder.t_settle_us; 2 s by "
        "default, 0 turns it off)",
    )
    add_uncertainty_sustain_argument(parser)
    add_renderer_argument(parser)
    parser.add_argument("--config", type=Path, help="evaluation YAML (mission and worlds)")
    parser.add_argument("--stack-config", type=Path, help="stack YAML")
    parser.add_argument("--tiny", action="store_true", help="tiny random models (smoke runs)")
    parser.add_argument("--allow-untrained", action="store_true", help="plumbing runs only")
    add_parallel_arguments(parser)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.flights < 1:
        raise SystemExit("--flights must be >= 1")
    if not (args.calibration / "calibration.yaml").is_file():
        raise SystemExit(f"no calibration.yaml in {args.calibration}: run brain-vpa-calibrate")
    base = load_eval_config(args.config)
    cfg = dataclasses.replace(
        apply_shared_options(base, args),
        episodes=args.flights,
        split="dev",
        seed_base=args.seed_base,
    )
    wake = calibrate_wake(
        cfg,
        stack_config_from_args(args),
        alpha=args.alpha,
        workers=args.workers,
        threads=args.threads,
        progress=print,
    )
    block = write_wake_calibration(args.calibration, wake)
    for warning in wake.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    print(json.dumps(block, indent=2))
    print(
        f"theta_0 = {wake.theta0:.4f} (was {wake.theta0_before:g}: woke "
        f"{wake.flights_waking_before} of {len(wake.seeds)} held-out flights; now "
        f"{wake.flights_waking}, level {wake.level:.3f}) written to {args.calibration}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
