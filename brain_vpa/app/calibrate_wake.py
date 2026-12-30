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
``--gate`` / ``--no-bootstrap`` is given. Pass the same ``--settle-us``,
``--uncertainty-sustain``, ``--renderer``, ``--goal`` and ``--goal-support`` as the
evaluations that will use the calibration. Under the geometric gate its flights keep the
collection's ladder settings (latent progress and a ``T_det`` of 60 s), as the calibrations of
runs 1-6 flew, while an evaluation there flies D13 (c) (J42); ``--progress`` and ``--t-det-us``
change them.

The same flights calibrate ``tau`` of the milestone gate (``fast.gate_threshold``, Lemma 1:
latent distances of the decisions farther than ``--tolerance-m`` from their milestone's
waypoint, false-pass level ``--tau-eps`` per decision and per milestone segment with the
gate's debounce; the arrival power within ``--arrival-m`` is reported)
on the goal route of ``--goal``, and ``kappa_stale`` (``bus.kappa_stale``, Eq. 37: ``D_stale`` of
the judged goal packets, level ``--stale-alpha``). ``--no-tau`` and ``--no-kappa-stale`` keep
the calibration's values. A ``kappa_stale`` at or above the 5 % quantile of ``D_stale``
between held-out worlds (``brain-vpa-calibrate``) is reported but not written, unless
``--force-kappa-stale``. Calibrate the oracle route (``--goal oracle``) into its own
calibration directory: ``tau`` belongs to the goal route it was calibrated on.

``--plant px4_gazebo`` flies the held-out flights in real time against PX4 SITL in Gazebo
(Milestone 14), as the evaluations that will use the calibration fly.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from ..eval.wake import (
    ARRIVAL_M,
    DEFAULT_FLIGHTS,
    DEFAULT_SEED_BASE,
    TOLERANCE_M,
    calibrate_wake,
    write_wake_calibration,
)
from .gazebo_plant import add_plant_arguments
from .run_eval import (
    add_goal_arguments,
    add_ladder_arguments,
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
        default=None,
        help="geometric milestone gate (the default without --gate), as in the expert and "
        "geometric evaluations",
    )
    parser.add_argument(
        "--tau-eps",
        type=float,
        default=0.05,
        help="false-pass level of tau outside the tolerance ball (Lemma 1)",
    )
    parser.add_argument(
        "--tolerance-m",
        type=float,
        default=TOLERANCE_M,
        help="radius of the physical tolerance ball [m] (horizontal distance to the waypoint)",
    )
    parser.add_argument(
        "--arrival-m",
        type=float,
        default=ARRIVAL_M,
        help="radius within which a milestone counts as reached, for the arrival power [m]",
    )
    parser.add_argument(
        "--stale-alpha",
        type=float,
        default=0.05,
        help="bound on the share of in-distribution goal packets refused as stale (Eq. 37)",
    )
    parser.add_argument("--no-tau", action="store_true", help="keep the calibration's tau")
    parser.add_argument(
        "--no-kappa-stale", action="store_true", help="keep the calibration's kappa_stale"
    )
    parser.add_argument(
        "--force-kappa-stale",
        action="store_true",
        help="write kappa_stale even where it reaches the 5 %% quantile of D_stale between "
        "held-out worlds (Eq. 37 would no longer tell a stale snapshot from another world's)",
    )
    parser.add_argument(
        "--settle-us",
        type=int,
        metavar="US",
        help="stop-then-snapshot at L3, as in the evaluations (ladder.t_settle_us; 2 s by "
        "default, 0 turns it off)",
    )
    add_uncertainty_sustain_argument(parser)
    add_ladder_arguments(parser)
    add_renderer_argument(parser)
    add_goal_arguments(parser)
    add_plant_arguments(parser, plants=("mock", "px4_gazebo"))
    parser.add_argument("--config", type=Path, help="evaluation YAML (mission and worlds)")
    parser.add_argument("--stack-config", type=Path, help="stack YAML")
    parser.add_argument("--tiny", action="store_true", help="tiny random models (smoke runs)")
    parser.add_argument("--allow-untrained", action="store_true", help="plumbing runs only")
    add_parallel_arguments(parser)
    # Without --gate or --bootstrap: the geometric gate, as the expert and geometric evaluations;
    # its ladder settings stay the collection's (no ``evaluation_ladder``: J42).
    parser.set_defaults(default_gate="geometric")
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
        tau_eps=None if args.no_tau else args.tau_eps,
        tolerance_m=args.tolerance_m,
        arrival_m=args.arrival_m,
        stale_alpha=None if args.no_kappa_stale else args.stale_alpha,
    )
    block = write_wake_calibration(args.calibration, wake, force_kappa_stale=args.force_kappa_stale)
    for warning in wake.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    print(json.dumps(block, indent=2))
    print(
        f"theta_0 = {wake.theta0:.4f} (was {wake.theta0_before:g}: woke "
        f"{wake.flights_waking_before} of {len(wake.seeds)} held-out flights; now "
        f"{wake.flights_waking}, level {wake.level:.3f}) written to {args.calibration}"
    )
    summary = json.loads((args.calibration / "summary.json").read_text(encoding="utf-8"))
    gate, stale = summary.get("gate"), summary.get("stale")
    if gate is not None:
        for warning in gate["warnings"]:
            print(f"warning: {warning}", file=sys.stderr)
        if gate["tau"] is not None:
            per_segment = (
                f"{gate['segment_level']:.4f} per milestone segment (k = {gate['segment_k']} of "
                f"{gate['segments']}, debounced over {gate['n_dw']} decisions) and "
                if gate["segment_level"] is not None
                else ""
            )
            print(
                f"tau = {gate['tau']:.4f} on the {gate['route']} goal route: false-pass level "
                f"{per_segment}{gate['level']:.4f} per decision (k = {gate['k']} of "
                f"{gate['decisions_outside']} outside {gate['tolerance_m']:g} m; "
                f"{gate['decision_pass_rate']:.4f} pass at tau); arrival power "
                f"{gate['arrival_power']:.3f} per decision ({gate['decisions_at_arrival']} within "
                f"{gate['arrival_m']:g} m)"
                + (
                    f", {gate['segment_arrival_power']:.3f} per segment "
                    f"({gate['arrival_segments']} segments)"
                    if gate["segment_arrival_power"] is not None
                    else ""
                )
            )
    if stale is not None:
        for warning in stale["warnings"]:
            print(f"warning: {warning}", file=sys.stderr)
        if stale["kappa_stale"] is not None:
            unrelated = stale["unrelated"].get("0.05")
            print(
                f"kappa_stale = {stale['kappa_stale']:.4f} "
                + ("written" if stale["written"] else "not written")
                + f" (was {stale['kappa_stale_before']:g}: refused {stale['refused_before']} of "
                f"{stale['packets']} judged packets; at the calibrated value "
                f"{stale['refused_after']})"
                + (
                    ""
                    if unrelated is None
                    else f"; D_stale between held-out worlds, 5 %: {unrelated:.4f}"
                )
            )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
