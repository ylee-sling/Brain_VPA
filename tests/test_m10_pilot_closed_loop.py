# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Fixes from the NCP pilot.

* Checkpoints record their routing switches (K1, K2) and a mismatched load is refused.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import torch

from brain_vpa.app.assembly import load_models
from brain_vpa.app.calibration import load_calibration
from brain_vpa.config import StackConfig
from brain_vpa.contracts import InterfaceSpec
from brain_vpa.eval.registry import ARMS
from brain_vpa.models import LEGACY_ROUTING, ModelConfig, SubcorticalModels, checkpoint_routing
from brain_vpa.training import calibrate
from brain_vpa.training.common import Stage1Config, Stage2Config, save_models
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
