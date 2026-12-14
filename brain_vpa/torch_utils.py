# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Typed wrappers around a few PyTorch calls that lack annotations."""

from __future__ import annotations

from torch import Tensor

__all__ = ["backward"]


def backward(loss: Tensor) -> None:
    """``loss.backward()`` with a type."""
    loss.backward()  # type: ignore[no-untyped-call]
