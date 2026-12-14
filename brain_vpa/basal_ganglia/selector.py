# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Basal ganglia: primitive selector ``pi_phi^h`` and masked selection (Eq. 3).

``u_t = argmax_{u : [mask_k]_u = 1} pi(u | z_t, z_g^(m_t), c_text)``.

The network is ``(2 d + d_c [+ d_goal]) -> 512 -> 512 -> N_u``; with ``d = 256, d_c = 512`` it
holds 0.79M parameters, the VPA figure of Table 3. A consolidated primitive adds one output
logit; the existing logits stay frozen, so the choice among old primitives can change only
where the new logit is the largest (the recruitment set of Proposition 2).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = ["PrimitiveSelector", "masked_argmax"]


class PrimitiveSelector(nn.Module):
    """Non-autoregressive selector over the primitive vocabulary."""

    def __init__(
        self,
        *,
        d_latent: int,
        d_text: int,
        n_primitives: int,
        d_goal_feature: int = 0,
        hidden: int = 512,
    ) -> None:
        super().__init__()
        self.d_goal_feature = d_goal_feature
        self.fc1 = nn.Linear(2 * d_latent + d_text + d_goal_feature, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, n_primitives)
        self.extra_w = nn.ParameterList()
        self.extra_b = nn.ParameterList()

    @property
    def n_primitives(self) -> int:
        return int(self.head.out_features) + len(self.extra_w)

    def add_logit(self) -> int:
        """Append the output logit of a new primitive and return its token."""
        ref = self.head.weight
        weight = torch.zeros(ref.shape[1], dtype=ref.dtype, device=ref.device)
        nn.init.normal_(weight, std=0.02)
        self.extra_w.append(nn.Parameter(weight))
        self.extra_b.append(nn.Parameter(torch.zeros((), dtype=ref.dtype, device=ref.device)))
        return self.n_primitives - 1

    def forward(
        self, z: Tensor, z_goal: Tensor, c_text: Tensor, goal_feature: Tensor | None = None
    ) -> Tensor:
        """Logits over primitives.

        Args:
            z: ``(B, d)`` current latent.
            z_goal: ``(B, d)`` current milestone latent ``z_g^(m_t)``.
            c_text: ``(B, d_c)`` text code.
            goal_feature: ``(B, d_goal)`` embodiment goal feature, required iff ``d_goal > 0``.

        Returns:
            ``(B, N_u)`` logits; columns of consolidated primitives come last.
        """
        parts = [z, z_goal, c_text]
        if self.d_goal_feature:
            if goal_feature is None:
                raise ValueError("this selector was built with goal features; pass goal_feature")
            parts.append(goal_feature)
        hidden: Tensor = F.gelu(self.fc1(torch.cat(parts, dim=-1)))
        hidden = F.gelu(self.fc2(hidden))
        logits: Tensor = self.head(hidden)
        if len(self.extra_w) == 0:
            return logits
        extra = [hidden @ w + b for w, b in zip(self.extra_w, self.extra_b, strict=True)]
        return torch.cat([logits, torch.stack(extra, dim=-1)], dim=-1)


def masked_argmax(logits: npt.NDArray[Any], mask: npt.NDArray[np.bool_]) -> int:
    """Eq. (3): the enabled primitive with the largest logit (lowest index on ties).

    A mask shorter than the logits disables the remaining (newer) primitives.
    """
    values = np.asarray(logits, dtype=np.float64).reshape(-1)
    enabled = np.zeros(values.shape[0], dtype=bool)
    count = min(mask.shape[0], values.shape[0])
    enabled[:count] = mask[:count]
    if not bool(enabled.any()):
        raise ValueError("mask enables no primitive")
    return int(np.argmax(np.where(enabled, values, -np.inf)))
