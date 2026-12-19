# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Imagery and goal latents (Milestone 13), phase 1.

* F1 Stop-then-snapshot is on by default in the quadrotor stack (2 s), and every settled
  interrupt reports how long it waited and whether the bound cut the wait.
* F2 The per-flight sustain of UNCERTAINTY: a split-conformal order statistic of the longest
  run of ``sigma_bar >= sigma_crit`` per held-out episode, reported by ``brain-vpa-calibrate``
  and applied only on request (``--apply-uncertainty-sustain``, or
  ``brain-vpa-eval --uncertainty-sustain calibrated``). ``sigma_crit`` stays per decision.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from brain_vpa.app import run_eval
from brain_vpa.app.calibration import (
    calibrated_uncertainty_sustain,
)
from brain_vpa.basal_ganglia.escalation import LadderConfig
from brain_vpa.config import StackConfig
from brain_vpa.contracts import InterfaceSpec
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
from brain_vpa.models import ModelConfig, SubcorticalModels
from brain_vpa.training.calibrate import (
    calibrate_from_episodes,
    calibrate_uncertainty_sustain,
    conformal_minimum,
    longest_run,
)
from brain_vpa.training.data import (
    EpisodeSet,
    synthetic_episodes,
)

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


# ===========================================================================
# F2. Per-flight UNCERTAINTY sustain
# ===========================================================================
def test_longest_run_counts_consecutive_alarms() -> None:
    assert longest_run(np.array([], dtype=bool)) == 0
    assert longest_run(np.array([False, False])) == 0
    assert longest_run(np.array([True, False, True, True, True, False, True, True])) == 3
    assert longest_run(np.ones(7, dtype=bool)) == 7


def _runs_episode(rng: np.random.Generator, length: int = 200) -> np.ndarray:
    """A filtered dispersion trace whose excursions above 1.0 last a geometric number of
    decisions (mean 4)."""
    trace = np.zeros(length)
    t = 0
    while t < length:
        t += int(rng.integers(5, 40))
        run = int(rng.geometric(0.25))
        trace[t : t + run] = 1.5
        t += run
    return trace


def test_uncertainty_sustain_is_a_split_conformal_order_statistic() -> None:
    rng = np.random.default_rng(0)
    held_out = [_runs_episode(rng) for _ in range(39)]
    result = calibrate_uncertainty_sustain(held_out, 1.0, sustain=5, alpha=0.05)
    runs = np.array([longest_run(f >= 1.0) for f in held_out])
    rank = math.ceil(40 * 0.95)
    assert result.rank == rank == 38 and result.level == pytest.approx(1 - 38 / 40)
    assert result.conformal_sustain == int(np.sort(runs)[rank - 1]) + 1
    assert result.alarmed == int((runs >= 5).sum())
    # On fresh flights from the same distribution the share that raises UNCERTAINTY stays
    # near alpha; the stack's default sustain (5) alarms most of them (negative control).
    fresh = np.array([longest_run(_runs_episode(rng) >= 1.0) for _ in range(2000)])
    assert np.mean(fresh >= result.conformal_sustain) <= 0.05 + 0.03
    assert np.mean(fresh >= 5) > 0.5
    # Too few episodes: the largest run plus one, no level, a warning.
    few = calibrate_uncertainty_sustain(held_out[:10], 1.0, sustain=5, alpha=0.05)
    assert few.conformal_sustain == int(runs[:10].max()) + 1 and math.isnan(few.level)
    assert few.warnings and conformal_minimum(0.05) > 10
    with pytest.raises(ValueError):
        calibrate_uncertainty_sustain(held_out, 1.0, sustain=0)


def test_calibration_reports_the_sustain_and_applies_it_only_on_request(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    torch.manual_seed(0)
    models = SubcorticalModels(spec, tiny_cfg).eval()
    data = EpisodeSet(synthetic_episodes(spec, n_episodes=6, length=40, seed=3), spec, nu=5)
    reported = calibrate_from_episodes(models, data, ood_bank_frames=64)
    assert reported.uncertainty is not None and not reported.uncertainty_applied
    assert "sustain" not in reported.overrides.get("fast", {})
    block = reported.uncertainty.summary(applied=False)
    assert block["episodes"] == 6 and block["conformal_sustain"] >= 1 and not block["applied"]
    assert block["sigma_crit"] == reported.overrides["attenuation"]["sigma_crit"]
    applied = calibrate_from_episodes(
        models, data, ood_bank_frames=64, apply_uncertainty_sustain=True
    )
    assert applied.uncertainty_applied
    assert applied.overrides["fast"]["sustain"] == applied.uncertainty.conformal_sustain  # type: ignore[union-attr]


def test_eval_option_resolves_the_calibrated_sustain(tmp_path: Path) -> None:
    folder = tmp_path / "calibration"
    folder.mkdir()
    (folder / "calibration.yaml").write_text("attenuation: {sigma_crit: 0.2}\n")
    (folder / "summary.json").write_text(json.dumps({"uncertainty": {"conformal_sustain": 9}}))
    assert calibrated_uncertainty_sustain(folder) == 9
    assert calibrated_uncertainty_sustain(folder / "calibration.yaml") == 9

    def overrides(*argv: str) -> dict[str, Any]:
        args = run_eval._parser().parse_args([*argv, "--out", "x"])
        return dict(run_eval.apply_shared_options(EvalConfig(), args).stack_overrides)

    assert (
        overrides("--uncertainty-sustain", "calibrated", "--calibration", str(folder))[
            "fast.sustain"
        ]
        == 9
    )
    assert overrides("--uncertainty-sustain", "7")["fast.sustain"] == 7
    assert "fast.sustain" not in overrides("--calibration", str(folder))  # off by default
    for bad in (["--uncertainty-sustain", "0"], ["--uncertainty-sustain", "calibrated"]):
        with pytest.raises(SystemExit):
            overrides(*bad)
    (folder / "summary.json").write_text("{}")
    with pytest.raises(ValueError, match="UNCERTAINTY sustain"):
        calibrated_uncertainty_sustain(folder)
