# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 16's close-out: the defaults run 6 decided (J42).

Seeded tests with controls:

* D13 (c): an evaluation under the geometric gate flies the ladder's progress in metres with a
  2 s stall budget for every policy, the stack run 6's better arm recorded, and it reaches the
  fast loop. Controls: ``--progress latent --t-det-us 60000000`` gives the collection's stack
  (runs 1-5), the latent and combined gates take neither setting, and a YAML's own ladder
  settings do not outlast the gate's.
* The wake calibration and the collection keep the collection's settings (60 s, latent
  progress), which run 6 calibrated and trained on.
* D15: Stage 2 trains the selector on the decisions with an active milestone by default, in
  the code and in its YAML (control: ``all`` still loads and is a setting of its own).
* ``scripts/run6_sitl.sh`` names both arms' settings, and they are the readings' (control: its
  expert and control evaluations do not fly the default).
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from brain_vpa.app import calibrate_wake, collect_dagger, run_eval
from brain_vpa.app.assembly import build_stack
from brain_vpa.config import StackConfig, from_mapping, load_yaml
from brain_vpa.embodiments.quadrotor import MockQuadrotor
from brain_vpa.eval import run6
from brain_vpa.eval.dagger import BOOTSTRAP_STACK, DaggerConfig
from brain_vpa.eval.registry import ARMS, apply_overrides
from brain_vpa.models import ModelConfig
from brain_vpa.training.common import Stage2Config

REPO = Path(__file__).resolve().parents[1]
#: What run 6's D13 (c) flights recorded as their stack overrides (run6/runs/*/eval-d13c).
RUN6_D13C = {"fast.gate_threshold": 1.0e9, "ladder.t_det_us": 2_000_000, "fast.progress": "metres"}
RUN5 = ("--progress", "latent", "--t-det-us", "60000000")


def _eval(*argv: str, config: Path | None = None) -> Any:
    args = run_eval._parser().parse_args(["--out", "x", *argv])
    return run_eval.apply_shared_options(run_eval.load_eval_config(config), args)


def _flown(overrides: dict[str, Any], tiny_cfg: ModelConfig) -> StackConfig:
    return ARMS["A1.surprise"].stack_config(apply_overrides(StackConfig(model=tiny_cfg), overrides))


# -- D13 (c) ------------------------------------------------------------------------------------
def test_an_evaluation_under_the_geometric_gate_flies_d13c(
    tiny_cfg: ModelConfig, tmp_path: Path
) -> None:
    """Without a ladder option the geometric gate's evaluation flies run 6's D13 (c) stack, for
    the learner and the expert, under ``--gate geometric`` and its old name ``--bootstrap``, and
    the same as the arm's own options gave. Controls: run 5's options give the collection's
    stack; the latent and combined gates carry neither setting; a YAML's ladder settings come
    before the gate's."""
    assert run_eval.GEOMETRIC_EVAL_STACK == {
        "fast.progress": "metres",
        "ladder.t_det_us": 2_000_000,
    }
    for argv in (
        ("--gate", "geometric"),
        ("--gate", "geometric", "--policy", "learner"),
        ("--gate", "geometric", "--policy", "expert"),
        ("--bootstrap",),
        ("--gate", "geometric", "--progress", "metres", "--t-det-us", "2000000"),
    ):
        assert _eval(*argv).stack_overrides == RUN6_D13C, argv
    stack = _flown(_eval("--gate", "geometric").stack_overrides, tiny_cfg)
    assert (stack.ladder.t_det_us, stack.fast.progress, stack.fast.gate_threshold) == (
        2_000_000,
        "metres",
        1.0e9,
    )
    flown = build_stack(stack, MockQuadrotor(stack.spec(), np.zeros((0, 2))))
    assert flown.fast.progress_delta == 0.05  # metres: delta_p = fast.progress_m
    # Control: run 5's options give the collection's stack, field for field.
    run5 = _eval("--gate", "geometric", *RUN5).stack_overrides
    assert run5 == {**BOOTSTRAP_STACK, "fast.progress": "latent"}
    assert _flown(run5, tiny_cfg) == _flown(dict(BOOTSTRAP_STACK), tiny_cfg)
    assert _flown(run5, tiny_cfg) != stack
    # Control: the other gates take neither setting (the stack's own: latent, its T_det).
    for gate in ("latent", "combined"):
        overrides = _eval("--gate", gate).stack_overrides
        assert "fast.progress" not in overrides and "ladder.t_det_us" not in overrides
        other = _flown(overrides, tiny_cfg)
        assert (other.fast.progress, other.ladder.t_det_us) == ("latent", 2_000_000)
    # A YAML's own ladder settings come before the gate's, as its T_det always did.
    config = tmp_path / "eval.yaml"
    config.write_text(
        yaml.safe_dump(
            {"stack_overrides": {"ladder.t_det_us": 9_000_000, "fast.progress": "latent"}}
        )
    )
    assert _eval("--gate", "geometric", config=config).stack_overrides == RUN6_D13C
    kept = _eval("--gate", "latent", config=config).stack_overrides
    assert kept == {"fast.progress": "latent"}  # the gate's T_det is stripped, as before


def test_the_wake_calibration_and_the_collection_keep_their_settings() -> None:
    """Run 6 calibrated and trained on the collection's ladder settings, and they stay: the
    wake calibration's flights and the collection's fly 60 s and latent progress under the
    geometric gate (control: the evaluation's stack differs from both)."""
    assert BOOTSTRAP_STACK == {"fast.gate_threshold": 1.0e9, "ladder.t_det_us": 60_000_000}
    plain = calibrate_wake._parser().parse_args(["--calibration", "c", "--checkpoint", "m.pt"])
    wake = run_eval.apply_shared_options(run_eval.load_eval_config(None), plain)
    assert wake.stack_overrides == BOOTSTRAP_STACK
    learner = calibrate_wake._parser().parse_args(
        ["--calibration", "c", "--checkpoint", "m.pt", "--policy", "learner", "--gate", "geometric"]
    )
    driven = run_eval.apply_shared_options(run_eval.load_eval_config(None), learner)
    assert driven.stack_overrides == BOOTSTRAP_STACK
    assert DaggerConfig().stack_overrides == BOOTSTRAP_STACK
    assert collect_dagger.load_dagger_config(REPO / "configs" / "dagger.yaml").stack_overrides == (
        BOOTSTRAP_STACK
    )
    assert _eval("--gate", "geometric").stack_overrides != BOOTSTRAP_STACK  # control


# -- D15 ----------------------------------------------------------------------------------------
def test_stage2_trains_the_selector_on_active_decisions_by_default() -> None:
    """``selector_decisions`` is ``active`` in the code and in Stage 2's YAML (control: ``all``
    is still a setting, and a YAML that names it loads as it)."""
    assert Stage2Config().selector_decisions == "active"
    shipped = from_mapping(Stage2Config, load_yaml(REPO / "configs" / "train_stage2.yaml"))
    assert shipped.selector_decisions == "active"
    assert from_mapping(Stage2Config, {"selector_decisions": "all"}).selector_decisions == "all"
    assert Stage2Config(selector_decisions="all") != Stage2Config()


# -- run 6's script -----------------------------------------------------------------------------
def test_run6s_script_names_both_arms_settings() -> None:
    """``scripts/run6_sitl.sh`` passes run 5's settings to its control arm and its expert and
    D13 (c)'s to the other arm, and each is its arm's in the readings (``ARM_SETTINGS``), so
    the run does not follow the default. Control: an evaluation without them is not the
    control's."""
    script = (REPO / "scripts" / "run6_sitl.sh").read_text()
    for arm, name in (("control", "CONTROL_ARGS"), ("d13c", "D13C_ARGS")):
        match = re.search(rf'^: "\$\{{{name}:=([^}}]*)\}}"', script, flags=re.MULTILINE)
        assert match is not None, name
        overrides = _eval("--gate", "geometric", *shlex.split(match.group(1))).stack_overrides
        flown = (overrides["ladder.t_det_us"], overrides.get("fast.progress", "latent"))
        assert flown == run6.ARM_SETTINGS[arm], arm
    assert 'evaluate eval-expert expert "${SEED_LIST[0]}" "${CONTROL[@]}"' in script
    assert script.count('evaluate "seed$s/eval-control" learner "$s" "${CONTROL[@]}"') == 2
    assert script.count('evaluate "seed$s/eval-d13c" learner "$s" "${D13C[@]}"') == 2
    default = _eval("--gate", "geometric").stack_overrides
    assert (default["ladder.t_det_us"], default["fast.progress"]) == run6.ARM_SETTINGS["d13c"]
    assert (default["ladder.t_det_us"], default["fast.progress"]) != run6.ARM_SETTINGS["control"]
