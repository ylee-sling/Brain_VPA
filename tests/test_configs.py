# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""The YAML files under ``configs/`` load into their dataclasses and state the defaults."""

from __future__ import annotations

from pathlib import Path

from brain_vpa.app.collect_dagger import load_dagger_config
from brain_vpa.app.run_eval import load_eval_config
from brain_vpa.app.run_px4_sitl import load_sitl_config
from brain_vpa.config import StackConfig, from_mapping, load_yaml
from brain_vpa.embodiments.px4.config import Px4SitlConfig
from brain_vpa.eval.dagger import DaggerConfig
from brain_vpa.eval.runner import EvalConfig
from brain_vpa.hippocampus.swr.daemon import ConsolidationConfig
from brain_vpa.training.common import PdownConfig, Stage1Config, Stage2Config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_stack_config_file_states_the_defaults() -> None:
    assert StackConfig.from_yaml(CONFIGS / "quadrotor_px4_sitl.yaml") == StackConfig()


def test_training_and_consolidation_config_files_state_the_defaults() -> None:
    assert from_mapping(Stage1Config, load_yaml(CONFIGS / "train_stage1.yaml")) == Stage1Config()
    assert from_mapping(Stage2Config, load_yaml(CONFIGS / "train_stage2.yaml")) == Stage2Config()
    assert from_mapping(PdownConfig, load_yaml(CONFIGS / "train_pdown.yaml")) == PdownConfig()
    loaded = from_mapping(ConsolidationConfig, load_yaml(CONFIGS / "consolidation.yaml"))
    assert loaded == ConsolidationConfig()
    assert isinstance(loaded.promotion.canary_seeds, tuple)


def test_px4_sitl_config_file_states_the_defaults() -> None:
    assert load_sitl_config(CONFIGS / "sitl_px4.yaml") == Px4SitlConfig()
    assert load_sitl_config(None) == Px4SitlConfig()


def test_collection_and_evaluation_config_files_state_the_defaults() -> None:
    assert load_dagger_config(CONFIGS / "dagger.yaml") == DaggerConfig()
    assert load_dagger_config(None) == DaggerConfig()
    assert load_eval_config(CONFIGS / "eval_ablations.yaml") == EvalConfig()
    assert load_eval_config(None) == EvalConfig()
