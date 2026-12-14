# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Skill-gated low-rank adapters (Eq. 16) and the growing primitive embedding.

``W_l(u) = W_l + sum_{k in U_new} 1[u = k] B_l^(k) D_l^(k)``, with ``B in R^{p x r}`` and
``D in R^{r x q}``. For a primitive that has no adapter the layer evaluates the frozen base
weight and nothing else, so its output is bit-identical before and after any installation
(Proposition 2). An adapter starts as the zero update (``B = 0``).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

__all__ = [
    "PrimitiveEmbedding",
    "SkillGatedLinear",
    "adapter_parameter_count",
    "adapter_parameters",
    "add_skill",
    "gated_layers",
]


class SkillGatedLinear(nn.Module):
    """Linear layer ``y = x W^T + b`` plus one rank-``r`` update per installed skill.

    Shapes: ``x`` is ``(..., q)`` and ``y`` is ``(..., p)``. ``skill`` selects the adapter for
    the whole call; ``None`` or a skill without an adapter evaluates the base layer only.
    """

    def __init__(self, in_features: int, out_features: int, *, rank: int = 8) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError("rank must be >= 1")
        self.base = nn.Linear(in_features, out_features)
        self.rank = rank
        self.lora_b = nn.ParameterDict()
        self.lora_d = nn.ParameterDict()

    @property
    def skills(self) -> tuple[int, ...]:
        return tuple(sorted(int(key) for key in self.lora_b))

    def add_skill(self, skill: int) -> int:
        """Create the adapter of ``skill`` (zero update) and return its parameter count."""
        key = str(int(skill))
        if key in self.lora_b:
            raise ValueError(f"skill {skill} already has an adapter in this layer")
        ref = self.base.weight
        down = torch.empty(self.rank, self.base.in_features, dtype=ref.dtype, device=ref.device)
        nn.init.normal_(down, std=1.0 / math.sqrt(self.rank))
        self.lora_d[key] = nn.Parameter(down)
        self.lora_b[key] = nn.Parameter(
            torch.zeros(self.base.out_features, self.rank, dtype=ref.dtype, device=ref.device)
        )
        return self.rank * (self.base.in_features + self.base.out_features)

    def forward(self, x: Tensor, skill: int | None = None) -> Tensor:
        out: Tensor = self.base(x)
        if skill is None:
            return out
        key = str(int(skill))
        if key not in self.lora_b:
            return out
        down: Tensor = self.lora_d[key]
        up: Tensor = self.lora_b[key]
        return out + (x @ down.t()) @ up.t()


def gated_layers(module: nn.Module) -> list[SkillGatedLinear]:
    """All skill-gated layers inside ``module``, in registration order."""
    return [m for m in module.modules() if isinstance(m, SkillGatedLinear)]


def add_skill(module: nn.Module, skill: int) -> int:
    """Add the adapter of ``skill`` to every gated layer; return the parameters added."""
    return sum(layer.add_skill(skill) for layer in gated_layers(module))


def adapter_parameters(module: nn.Module, skill: int) -> list[nn.Parameter]:
    """Adapter parameters ``B^(k), D^(k)`` of one skill."""
    key = str(int(skill))
    params: list[nn.Parameter] = []
    for layer in gated_layers(module):
        if key in layer.lora_b:
            params.append(layer.lora_b[key])
            params.append(layer.lora_d[key])
    return params


def adapter_parameter_count(module: nn.Module, skill: int) -> int:
    return sum(p.numel() for p in adapter_parameters(module, skill))


class PrimitiveEmbedding(nn.Module):
    """``Embed(u) in R^{d_u}``: a base table plus one extra row per consolidated primitive.

    Old rows are never touched when a row is added (Section 3.1: "the embedding table gains one
    row ... old embedding rows ... stay frozen").
    """

    def __init__(self, n_base: int, dim: int) -> None:
        super().__init__()
        self.base = nn.Embedding(n_base, dim)
        self.extra = nn.ParameterList()

    @property
    def n_primitives(self) -> int:
        return int(self.base.num_embeddings) + len(self.extra)

    def add_row(self) -> int:
        """Append a row for a new primitive and return its token."""
        ref = self.base.weight
        row = torch.empty(ref.shape[1], dtype=ref.dtype, device=ref.device)
        nn.init.normal_(row, std=float(ref.detach().std().item()) or 1.0)
        self.extra.append(nn.Parameter(row))
        return self.n_primitives - 1

    def forward(self, u: Tensor) -> Tensor:
        """``u`` is ``(B,)`` int64; returns ``(B, d_u)``."""
        base: Tensor = self.base.weight
        if len(self.extra) == 0:
            return base[u]
        table = torch.cat([base, torch.stack(list(self.extra))], dim=0)
        return table[u]
