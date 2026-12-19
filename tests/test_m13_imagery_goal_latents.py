# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Imagery and goal latents (Milestone 13), phase 1.

* F1 Stop-then-snapshot is on by default in the quadrotor stack (2 s), and every settled
  interrupt reports how long it waited and whether the bound cut the wait.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

from brain_vpa.app import run_eval
from brain_vpa.basal_ganglia.escalation import LadderConfig
from brain_vpa.config import StackConfig
from brain_vpa.cortex.text import HashTextEncoder
from brain_vpa.eval.dagger import BOOTSTRAP_RUNTIME, BOOTSTRAP_STACK
from brain_vpa.eval.expert import ExpertConfig, PrivilegedExpert
from brain_vpa.eval.missions import (
    MissionConfig,
    fly,
    mission_stack,
    mock_plant,
    seeded_models,
)
from brain_vpa.eval.probe import MixingConfig, PerturbationConfig
from brain_vpa.eval.recorder import RunRecorder
from brain_vpa.eval.registry import ARMS, RuntimeOptions, apply_overrides
from brain_vpa.eval.report import build_report, to_markdown
from brain_vpa.eval.runner import EvalConfig, EvalResult, episode_metrics
from brain_vpa.eval.scenarios import ScenarioConfig, make_scenario
from brain_vpa.models import ModelConfig

REPO = Path(__file__).resolve().parents[1]
ARM = "A1.surprise"
#: No dispersion brake or UNCERTAINTY: the LC-NE score is then the dwell term alone, which
#: grows on a milestone and crosses a low theta_0 in mid-flight (as in the M12 tests).
NO_DISPERSION = {"attenuation.sigma_lo": 1.0e8, "attenuation.sigma_crit": 1.0e9}
CLEAR = 1_000_003


# ===========================================================================
# F1. Stop-then-snapshot by default, with its waits reported
# ===========================================================================
def _flight(tiny_cfg: ModelConfig, overrides: dict[str, Any]) -> Any:
    """One expert-driven test mission on tiny random weights, geometric gate, the stack's
    defaults (stop-then-snapshot on) unless ``overrides`` say otherwise."""
    cfg = apply_overrides(StackConfig(model=tiny_cfg), {**BOOTSTRAP_STACK, **overrides})
    spec = cfg.spec()
    scenario = make_scenario(CLEAR, ScenarioConfig())
    plant = mock_plant(spec, scenario, ScenarioConfig().altitude_m)
    stack = mission_stack(
        cfg,
        plant,
        scenario,
        models=seeded_models(spec, cfg),
        options=dataclasses.replace(RuntimeOptions(), **BOOTSTRAP_RUNTIME),
        text=HashTextEncoder(spec.d_text),
    )
    recorder = RunRecorder(spec, keep_views=False)
    recorder.attach(
        stack,
        expert=PrivilegedExpert(scenario.obstacles_xy, scenario.obstacle_radius_m, ExpertConfig()),
        mixing=MixingConfig(beta=1.0),
        perturbation=PerturbationConfig(),
    )
    result = fly(stack, plant, scenario, MissionConfig(duration_s=12.0))
    log = recorder.finish()
    metrics = episode_metrics(
        ARM, scenario, log, result, stack, min_clearance_m=plant.min_clearance_m, cfg=EvalConfig()
    )
    return log, metrics


def test_stop_then_snapshot_is_the_default_and_reports_every_wait(tiny_cfg: ModelConfig) -> None:
    assert StackConfig().ladder.t_settle_us == 2_000_000
    low = {**NO_DISPERSION, "lcne.theta0": 0.15}  # a dwell wake in mid-flight
    log, metrics = _flight(tiny_cfg, low)
    d = log.decisions
    dwell = next(i for i, o in enumerate(d.origin) if o == "gate:DWELL")
    assert 0 < d.settle_wait_us[dwell] <= 2_000_000 and not d.settle_capped[dwell]
    raised = [i for i, o in enumerate(d.origin) if o is not None]
    quiet = [i for i, o in enumerate(d.origin) if o is None]
    waits = d.settle_wait_us[raised]
    assert (waits >= 0).all() and (waits <= 2_000_000).all()  # every raise waited, within the bound
    assert (d.settle_wait_us[quiet] == -1).all()
    assert metrics.settle_waits_ms == tuple(float(w) / 1e3 for w in waits)
    assert metrics.settle_capped == int(d.settle_capped.sum())
    # A short bound cuts the wait while the vehicle still moves: the wait is the bound.
    log, short = _flight(tiny_cfg, {**low, "ladder.t_settle_us": 200_000})
    first = next(i for i, o in enumerate(log.decisions.origin) if o == "gate:DWELL")
    assert log.decisions.settle_wait_us[first] == 200_000 and log.decisions.settle_capped[first]
    assert short.settle_capped >= 1 and 200.0 in short.settle_waits_ms
    # Negative control: --settle-us 0 raises at once and reports no wait.
    log, off = _flight(tiny_cfg, {**low, "ladder.t_settle_us": 0})
    assert off.settle_waits_ms == () and off.settle_capped == 0
    assert (log.decisions.settle_wait_us == -1).all()
    # The report pools the waits per arm.
    result = EvalResult(
        config=EvalConfig(arms=(ARM,)),
        arms=(ARMS[ARM],),
        seeds=(1, 2),
        episodes={ARM: [metrics, short]},
        stack={ARM: {}},
    )
    report = build_report(result)
    settle = report["arms"][ARM]["settle"]
    assert settle["n"] == len(metrics.settle_waits_ms) + len(short.settle_waits_ms)
    assert settle["capped"] == short.settle_capped and settle["max_ms"] <= 2000.0
    assert "settle ms" in to_markdown(report)


def test_settle_us_zero_turns_it_off_from_the_command_line() -> None:
    args = run_eval._parser().parse_args(["--settle-us", "0", "--out", "x"])
    cfg = run_eval.apply_shared_options(EvalConfig(), args)
    assert cfg.stack_overrides["ladder.t_settle_us"] == 0
    stack = apply_overrides(StackConfig(), cfg.stack_overrides)
    assert stack.ladder.t_settle_us == 0 and LadderConfig().t_settle_us == 2_000_000
