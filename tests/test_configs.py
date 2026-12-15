# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""The YAML files under ``configs/`` load into their dataclasses and state the defaults."""

from __future__ import annotations

from pathlib import Path

from brain_vpa.app.run_px4_sitl import load_sitl_config
from brain_vpa.config import StackConfig, from_mapping, load_yaml
from brain_vpa.embodiments.px4.config import Px4SitlConfig
from brain_vpa.hippocampus.swr.daemon import ConsolidationConfig
from brain_vpa.training.common import Stage1Config, Stage2Config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_stack_config_file_states_the_defaults() -> None:
    assert StackConfig.from_yaml(CONFIGS / "quadrotor_px4_sitl.yaml") == StackConfig()


def test_training_and_consolidation_config_files_state_the_defaults() -> None:
    assert from_mapping(Stage1Config, load_yaml(CONFIGS / "train_stage1.yaml")) == Stage1Config()
    assert from_mapping(Stage2Config, load_yaml(CONFIGS / "train_stage2.yaml")) == Stage2Config()
    loaded = from_mapping(ConsolidationConfig, load_yaml(CONFIGS / "consolidation.yaml"))
    assert loaded == ConsolidationConfig()
    assert isinstance(loaded.promotion.canary_seeds, tuple)


def test_px4_sitl_config_file_states_the_defaults() -> None:
    assert load_sitl_config(CONFIGS / "sitl_px4.yaml") == Px4SitlConfig()
    assert load_sitl_config(None) == Px4SitlConfig()
