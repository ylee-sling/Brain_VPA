# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Fixes from the NCP pilot.

* Checkpoints record their routing switches (K1, K2) and a mismatched load is refused.
* ``sigma_lo`` / ``sigma_crit`` are quantiles of the filtered runtime statistic (Eq. 5).
* A non-positive conformal ``tau`` is left out of the calibration, with a warning.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import rng_for

from brain_vpa.amygdala.attenuation import AttenuationConfig
from brain_vpa.app.assembly import load_models
from brain_vpa.app.calibration import load_calibration
from brain_vpa.cerebellum.forward import DispersionFilter, filter_dispersion, filter_step
from brain_vpa.config import StackConfig
from brain_vpa.contracts import InterfaceSpec
from brain_vpa.eval.registry import ARMS
from brain_vpa.models import LEGACY_ROUTING, ModelConfig, SubcorticalModels, checkpoint_routing
from brain_vpa.training import calibrate
from brain_vpa.training.common import Stage1Config, Stage2Config, save_models
from brain_vpa.training.data import Episode, EpisodeSet, synthetic_episodes
from brain_vpa.training.train_stage1_jepa import Stage1Trainer
from brain_vpa.training.train_stage2_flow import Stage2Trainer


# ===========================================================================
# Checkpoints carry their routing switches
# ===========================================================================
def test_checkpoints_record_their_routing_and_a_mismatched_load_is_refused(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    payload = SubcorticalModels(spec, tiny_cfg).checkpoint()
    assert payload["routing"] == {"k1": True, "k2": False} == checkpoint_routing(payload)
    SubcorticalModels(spec, tiny_cfg).load_checkpoint(payload)  # same switches: loads
    with pytest.raises(ValueError, match=r"model\.k2: false"):
        SubcorticalModels(spec, dataclasses.replace(tiny_cfg, k2=True)).load_checkpoint(payload)
    # A checkpoint written before the record was trained with the defaults of that time.
    legacy = {key: value for key, value in payload.items() if key != "routing"}
    assert checkpoint_routing(legacy) == LEGACY_ROUTING == {"k1": True, "k2": True}
    with pytest.raises(ValueError, match=r"model\.k2: true"):
        SubcorticalModels(spec, tiny_cfg).load_checkpoint(legacy)
    SubcorticalModels(spec, tiny_cfg.with_routing(LEGACY_ROUTING)).load_checkpoint(legacy)
    # K1 changes the conditioning width: refused before the shapes are compared.
    with pytest.raises(ValueError, match=r"model\.k1: true"):
        SubcorticalModels(spec, dataclasses.replace(tiny_cfg, k1=False)).load_checkpoint(payload)
    # Only a caller that retrains the solver skips the check.
    SubcorticalModels(spec, dataclasses.replace(tiny_cfg, k2=True)).load_checkpoint(
        payload, check_routing=False
    )


def test_trainers_runtime_and_calibration_respect_the_checkpoint_routing(
    spec: InterfaceSpec, tiny_cfg: ModelConfig, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    device = torch.device("cpu")
    k2 = dataclasses.replace(tiny_cfg, k2=True)
    # Stage 2 starts from a stage-1 checkpoint whatever its K2 switch (no solver trained yet).
    stage1 = Stage1Trainer(spec, Stage1Config(model=tiny_cfg), device)
    save_models(stage1.deployable(), tmp_path / "stage1.pt")
    stage2 = Stage2Trainer(spec, Stage2Config(model=k2), device, tmp_path / "stage1.pt")
    assert stage2.models.routing == {"k1": True, "k2": True}
    # A stage-2 continuation must keep the switches; a stage-1 one need not.
    state = stage2.training_state()
    with pytest.raises(ValueError, match=r"model\.k2: true"):
        Stage2Trainer(spec, Stage2Config(model=tiny_cfg), device).load_training_state(state)
    Stage1Trainer(spec, Stage1Config(model=k2), device).load_training_state(stage1.training_state())
    # The runtime refuses a checkpoint trained with other switches (the eval path).
    save_models(stage2.deployable(), tmp_path / "k2.pt")
    with pytest.raises(ValueError, match=r"model\.k2: true"):
        load_models(spec, StackConfig(model=tiny_cfg, checkpoint=str(tmp_path / "k2.pt")))
    assert load_models(spec, StackConfig(model=k2, checkpoint=str(tmp_path / "k2.pt"))).cfg.k2
    # brain-vpa-calibrate builds its models with the checkpoint's own switches.
    out = tmp_path / "calibration"
    assert (
        calibrate.main(
            ["--checkpoint", str(tmp_path / "k2.pt"), "--synthetic", "--tiny", "--out", str(out)]
        )
        == 0
    )
    capsys.readouterr()
    assert "attenuation" in load_calibration(out).overrides


def test_a7_arms_set_both_routing_switches_explicitly() -> None:
    base = StackConfig()
    expected = {
        "A7.none": (False, False),
        "A7.k1": (True, False),
        "A7.k2": (False, True),
        "A7.k3": (False, False),
        "A7.all": (True, True),
    }
    for arm_id, (k1, k2) in expected.items():
        model = ARMS[arm_id].stack_config(base).model
        assert (model.k1, model.k2) == (k1, k2), arm_id
        training = dict(ARMS[arm_id].training)
        assert (training["stage2.model.k1"], training["stage2.model.k2"]) == (k1, k2), arm_id
    # Negative control: the explicit switches do not depend on the defaults.
    flipped = StackConfig(model=ModelConfig(k1=False, k2=True))
    assert not ARMS["A7.k1"].stack_config(flipped).model.k2
    assert ARMS["A7.k1"].stack_config(flipped).model.k1


# ===========================================================================
# sigma_lo and sigma_crit on the filtered runtime statistic (Eq. 5)
# ===========================================================================
def test_dispersion_filter_is_one_function_for_runtime_and_calibration() -> None:
    sigmas = np.abs(rng_for(101).standard_normal(400)) * 0.1
    sigmas[100:104] = 0.9  # a burst
    replayed = filter_dispersion(sigmas, 0.05)
    reference = DispersionFilter(alpha_sigma=0.05)
    assert np.array_equal(replayed, [reference.update(float(s)) for s in sigmas])
    level, by_step = 0.0, []
    for sigma in sigmas:  # the fast loop's update
        level = filter_step(level, float(sigma), 0.05)
        by_step.append(level)
    assert np.array_equal(replayed, by_step)
    assert bool((replayed >= sigmas).all())  # attack fast
    assert replayed[110] >= 0.9 * 0.95**7 > sigmas[110]  # release slowly (7 steps after)
    with pytest.raises(ValueError):
        filter_dispersion(sigmas, 0.0)
    # Why the thresholds must be set on the filtered statistic: in flight the dispersion comes
    # in bursts, and the filter holds each burst for a while. A 99 % quantile of the raw values
    # is exceeded by the filtered statistic far more often than 1 % of the time; a 99 %
    # quantile of the filtered statistic is exceeded at the rate it was chosen for.
    rng = rng_for(103)
    bursty = np.full(2_000, 0.05) + np.abs(rng.standard_normal(2_000)) * 0.01
    bursty[100::200] = rng.uniform(0.15, 0.4, size=10)  # rare disagreements of the heads
    held = filter_dispersion(bursty, 0.05)
    raw_q, held_q = float(np.quantile(bursty, 0.99)), float(np.quantile(held, 0.99))
    assert float(np.mean(held >= raw_q)) > 0.05  # the raw calibration: brakes > 5x too often
    assert float(np.mean(held >= held_q)) <= 0.01 + 1.0 / held.size


def _episodes(spec: InterfaceSpec, *, constant_views: bool = False) -> list[Episode]:
    episodes = synthetic_episodes(spec, n_episodes=4, length=48, seed=3)
    if constant_views:
        episodes = [dataclasses.replace(e, views=np.full_like(e.views, 128)) for e in episodes]
    return episodes


def test_dispersion_thresholds_are_quantiles_of_the_filtered_runtime_statistic(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    models = SubcorticalModels(spec, tiny_cfg).eval()
    data = EpisodeSet(_episodes(spec), spec, nu=tiny_cfg.nu)
    result = calibrate.calibrate_from_episodes(models, data, alpha_sigma=0.05)
    attenuation = result.overrides["attenuation"]
    raw, filtered = result.arrays["sigma_raw"], result.arrays["sigma_bar"]
    assert raw.shape == filtered.shape == (4 * 48,)  # every decision of every episode
    # The filter restarts at zero for each episode, as at the start of a mission.
    replayed = np.concatenate([filter_dispersion(part, 0.05) for part in np.split(raw, 4)])
    assert np.array_equal(filtered, replayed)
    assert attenuation["sigma_lo"] == pytest.approx(float(np.quantile(filtered, 0.90)))
    assert attenuation["sigma_crit"] == pytest.approx(float(np.quantile(filtered, 0.99)))
    assert attenuation["alpha_sigma"] == 0.05  # the constant the thresholds were set for
    braked = float(np.mean(filtered >= attenuation["sigma_crit"]))
    assert braked <= 0.01 + 1.0 / filtered.size  # the runtime brakes at the rate chosen
    # The raw quantile (the old calibration) never lies above it: the filter holds peaks.
    old = float(np.quantile(raw, 0.99))
    assert old <= attenuation["sigma_crit"] and float(np.mean(filtered >= old)) >= braked
    # The stack applies the release rate with the thresholds.
    stack = StackConfig(attenuation=AttenuationConfig(**attenuation))
    assert stack.attenuation.alpha_sigma == 0.05


def test_non_positive_tau_is_left_out_with_a_warning(
    spec: InterfaceSpec, tiny_cfg: ModelConfig, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    models = SubcorticalModels(spec, tiny_cfg).eval()
    flat = EpisodeSet(_episodes(spec, constant_views=True), spec, nu=tiny_cfg.nu)
    result = calibrate.calibrate_from_episodes(models, flat)
    assert "fast" not in result.overrides and "attenuation" in result.overrides
    assert len(result.warnings) == 1 and "tau = 0" in result.warnings[0]
    # Negative control: distinguishable frames give a positive threshold and no warning.
    varied = EpisodeSet(_episodes(spec), spec, nu=tiny_cfg.nu)
    good = calibrate.calibrate_from_episodes(models, varied)
    assert good.overrides["fast"]["gate_threshold"] > 0.0 and good.warnings == ()
    # The command line warns, records the warning, and writes a calibration the stack loads.
    data_dir = tmp_path / "flat"
    data_dir.mkdir()
    for i, episode in enumerate(_episodes(spec, constant_views=True)):
        episode.save(data_dir / f"episode-{i}.npz")
    out = tmp_path / "calibration"
    assert calibrate.main(["--data", str(data_dir), "--tiny", "--out", str(out)]) == 0
    assert "warning: conformal gate threshold tau = 0" in capsys.readouterr().err
    summary = json.loads((out / "summary.json").read_text())
    assert summary["warnings"] and "fast" not in summary["thresholds"]
    applied = load_calibration(out)
    assert "gate_threshold" not in applied.overrides.get("fast", {})
