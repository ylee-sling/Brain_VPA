# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Shared test configuration: deterministic seeds and a small model for fast CPU tests."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from brain_vpa.contracts import InterfaceSpec, quadrotor_px4_sitl_spec
from brain_vpa.models import ModelConfig

SEED = 20261210
torch.set_num_threads(2)


def rng_for(group: int, stream: int = 0) -> np.random.Generator:
    """Generator ``default_rng([20261210, group, stream])``, as in ``verify_brain_vpa.py``."""
    return np.random.default_rng([SEED, group, stream])


@pytest.fixture(autouse=True)
def _seed_torch() -> None:
    torch.manual_seed(SEED)


@pytest.fixture(scope="session")
def spec() -> InterfaceSpec:
    return quadrotor_px4_sitl_spec()


@pytest.fixture(scope="session")
def tiny_cfg() -> ModelConfig:
    """A few thousand parameters per module: same code paths, milliseconds per call."""
    return ModelConfig(
        encoder_width=48,
        encoder_heads=4,
        encoder_depth=1,
        predictor_hidden=32,
        solver_width=32,
        solver_depth=1,
        solver_heads=4,
        selector_hidden=32,
    )
