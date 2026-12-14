# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Corpus-callosum role: fusion of like-typed streams (camera views) by one linear map.

``z_t = W_cc [cls(I^(1)); ...; cls(I^(B_v))]`` (Eq. 2). The module is owned here and injected
into the thalamic encoder, where Fig. 1 places it.
"""

from __future__ import annotations

from torch import Tensor, nn

__all__ = ["ViewFusion"]


class ViewFusion(nn.Module):
    """``(B, B_v, width) -> (B, d)``."""

    def __init__(self, n_views: int, width: int, d_latent: int) -> None:
        super().__init__()
        self.n_views = n_views
        self.width = width
        self.w_cc = nn.Linear(n_views * width, d_latent)

    def forward(self, cls_tokens: Tensor) -> Tensor:
        if cls_tokens.shape[1:] != (self.n_views, self.width):
            raise ValueError(
                f"expected (B, {self.n_views}, {self.width}), got {tuple(cls_tokens.shape)}"
            )
        z: Tensor = self.w_cc(cls_tokens.flatten(1))
        return z
