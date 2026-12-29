# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 16, phase C1: the ladder's progress and stall budget as evaluation options.

Seeded tests with controls. ``--progress`` and ``--t-det-us`` come after ``--gate
geometric``'s settings (control: without them the gate's 60 s and latent progress), reach the
fast loop, and are shared with the wake calibration (control: run 5's settings without them);
a zero budget and a misspelt progress space are refused."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from brain_vpa.app import calibrate_wake, run_eval
from brain_vpa.app.assembly import build_stack
from brain_vpa.config import StackConfig
from brain_vpa.embodiments.quadrotor import MockQuadrotor
from brain_vpa.eval.registry import ARMS, apply_overrides
from brain_vpa.models import ModelConfig


def _eval_cfg(*extra: str) -> Any:
    args = run_eval._parser().parse_args(["--gate", "geometric", "--out", "x", *extra])
    return run_eval.apply_shared_options(run_eval.load_eval_config(None), args)


def test_the_ladder_options_hold_under_the_geometric_gate(tiny_cfg: ModelConfig) -> None:
    """With ``--progress metres --t-det-us 2000000`` the geometric gate's evaluation flies 2 s
    and metres; the gate's own threshold stays. Control: without them, the gate's 60 s and
    latent progress. The arm's stack reaches the fast loop (``delta_p`` 5 cm)."""
    cfg = _eval_cfg("--progress", "metres", "--t-det-us", "2000000")
    assert cfg.stack_overrides["ladder.t_det_us"] == 2_000_000
    assert cfg.stack_overrides["fast.progress"] == "metres"
    assert cfg.stack_overrides["fast.gate_threshold"] == 1.0e9
    control = _eval_cfg()
    assert control.stack_overrides["ladder.t_det_us"] == 60_000_000
    assert "fast.progress" not in control.stack_overrides
    arm = ARMS["A1.surprise"]
    stacks = {}
    for name, c in (("d13c", cfg), ("control", control)):
        stacks[name] = arm.stack_config(
            apply_overrides(StackConfig(model=tiny_cfg), c.stack_overrides)
        )
    assert (stacks["d13c"].ladder.t_det_us, stacks["d13c"].fast.progress) == (2_000_000, "metres")
    assert (stacks["control"].ladder.t_det_us, stacks["control"].fast.progress) == (
        60_000_000,
        "latent",
    )
    spec = stacks["d13c"].spec()
    flown = build_stack(stacks["d13c"], MockQuadrotor(spec, np.zeros((0, 2))))
    assert flown.fast.progress_delta == 0.05
    with pytest.raises(SystemExit, match="t-det-us"):
        _eval_cfg("--t-det-us", "0")
    with pytest.raises(SystemExit):
        _eval_cfg("--progress", "meters")


def test_the_wake_calibration_takes_the_same_options() -> None:
    args = calibrate_wake._parser().parse_args(
        [
            "--calibration",
            "c",
            "--checkpoint",
            "m.pt",
            "--progress",
            "metres",
            "--t-det-us",
            "2000000",
        ]
    )
    cfg = run_eval.apply_shared_options(run_eval.load_eval_config(None), args)
    assert cfg.stack_overrides["ladder.t_det_us"] == 2_000_000  # after the default geometric gate
    assert cfg.stack_overrides["fast.progress"] == "metres"
    plain = calibrate_wake._parser().parse_args(["--calibration", "c", "--checkpoint", "m.pt"])
    base = run_eval.apply_shared_options(run_eval.load_eval_config(None), plain)
    assert base.stack_overrides["ladder.t_det_us"] == 60_000_000  # control: run 5's settings
