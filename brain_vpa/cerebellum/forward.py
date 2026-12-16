# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Cerebellar forward model: ensemble JEPA latent predictor ``P_omega`` (Eqs. 4-5).

``z_hat^(i)_{t+nu} = z_t + P^(i)_omega(z_t, Embed(u_t), a_bar_t)`` for ``N_e`` heads. Each head
is a three-layer MLP ``(d + d_u + d_a) -> 512 -> 512 -> d``; five such heads on the quadrotor
interface hold 2.72M parameters, the figure of Table 3. The efference copy ``a_bar_t`` enters
here and nowhere else (routing K1, Section 3.3.3).
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .lora import SkillGatedLinear

__all__ = [
    "DispersionFilter",
    "ForwardPredictor",
    "dispersion",
    "ensemble_mean",
    "filter_dispersion",
    "filter_step",
]


class _ForwardHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int, d_latent: int, rank: int) -> None:
        super().__init__()
        self.fc1 = SkillGatedLinear(in_dim, hidden, rank=rank)
        self.fc2 = SkillGatedLinear(hidden, hidden, rank=rank)
        self.fc3 = SkillGatedLinear(hidden, d_latent, rank=rank)

    def forward(self, x: Tensor, skill: int | None) -> Tensor:
        h: Tensor = F.gelu(self.fc1(x, skill))
        h = F.gelu(self.fc2(h, skill))
        out: Tensor = self.fc3(h, skill)
        return out


class ForwardPredictor(nn.Module):
    """Ensemble forward model.

    Args:
        d_latent: latent dimension ``d``.
        d_embed: primitive embedding width ``d_u``.
        d_action: action dimension ``d_a`` (width of the efference copy).
        n_heads: ensemble size ``N_e``.
        hidden: hidden width of each head.
        rank: rank of the skill-gated adapters.
    """

    def __init__(
        self,
        *,
        d_latent: int,
        d_embed: int,
        d_action: int,
        n_heads: int = 5,
        hidden: int = 512,
        rank: int = 8,
    ) -> None:
        super().__init__()
        self.d_latent = d_latent
        self.heads = nn.ModuleList(
            _ForwardHead(d_latent + d_embed + d_action, hidden, d_latent, rank)
            for _ in range(n_heads)
        )

    @property
    def n_heads(self) -> int:
        return len(self.heads)

    def forward(
        self,
        z: Tensor,
        embed_u: Tensor,
        a_bar: Tensor,
        *,
        skill: int | None = None,
        n_active: int | None = None,
    ) -> Tensor:
        """Per-head predictions ``z_hat^(i)``.

        Args:
            z: ``(B, d)`` current latent.
            embed_u: ``(B, d_u)`` primitive embedding.
            a_bar: ``(B, d_a)`` efference copy of the last command.
            skill: primitive whose adapter is active, if it has one.
            n_active: number of heads to evaluate (governor setting ``n_e``); default all.

        Returns:
            ``(B, n_active, d)``.
        """
        count = self.n_heads if n_active is None else n_active
        if not 1 <= count <= self.n_heads:
            raise ValueError(f"n_active must lie in [1, {self.n_heads}], got {count}")
        x = torch.cat([z, embed_u, a_bar], dim=-1)
        outputs: list[Tensor] = []
        for index in range(count):
            residual: Tensor = self.heads[index](x, skill)
            outputs.append(z + residual)
        return torch.stack(outputs, dim=1)


def ensemble_mean(z_heads: Tensor) -> Tensor:
    """``z_hat_{t+nu}``: mean over heads, ``(B, N_e, d) -> (B, d)`` (Eq. 4)."""
    return z_heads.mean(dim=1)


def dispersion(z_heads: Tensor, latent_scale: float) -> Tensor:
    """Normalised ensemble dispersion ``sigma_{t+nu}`` of Eq. (5), ``(B, N_e, d) -> (B,)``.

    ``sigma = (1 / (sqrt(d) * gamma_bar*)) * sqrt(mean_i ||z_hat^(i) - z_hat||^2)``.
    """
    if latent_scale <= 0.0:
        raise ValueError("latent_scale (gamma_bar*) must be positive")
    centered = z_heads - z_heads.mean(dim=1, keepdim=True)
    mean_sq = centered.pow(2).sum(dim=-1).mean(dim=1)
    return mean_sq.sqrt() / (math.sqrt(z_heads.shape[-1]) * latent_scale)


def filter_step(sigma_bar: float, sigma: float, alpha_sigma: float) -> float:
    """One update of the filter of Eq. (5):
    ``sigma_bar <- max(sigma, (1 - alpha_sigma) * sigma_bar + alpha_sigma * sigma)``.

    The fast loop and the calibration of ``sigma_lo`` and ``sigma_crit`` both call this, so
    the thresholds are set on the statistic the amygdala compares. No validation: the fast
    loop must not raise on a non-finite dispersion (:class:`DispersionFilter` validates).
    """
    return max(sigma, (1.0 - alpha_sigma) * sigma_bar + alpha_sigma * sigma)


def filter_dispersion(
    sigmas: npt.ArrayLike, alpha_sigma: float, initial: float = 0.0
) -> npt.NDArray[np.float64]:
    """The filter of Eq. (5) over the dispersions of one run of consecutive decisions, from
    ``sigma_bar = initial`` (zero at the start of a mission, as in the fast loop).

    Args:
        sigmas: ``(T,)`` dispersions ``sigma_{t+nu}`` in decision order.
        alpha_sigma: release rate ``alpha_sigma`` in ``(0, 1]``.
    """
    if not 0.0 < alpha_sigma <= 1.0:
        raise ValueError("alpha_sigma must lie in (0, 1]")
    values = np.asarray(sigmas, dtype=np.float64).reshape(-1)
    out = np.empty_like(values)
    level = float(initial)
    for index, sigma in enumerate(values.tolist()):
        level = filter_step(level, sigma, alpha_sigma)
        out[index] = level
    return out


class DispersionFilter:
    """Attack-fast, release-slow filter of Eq. (5) (:func:`filter_step` with validation).

    ``sigma_bar <- max(sigma, (1 - alpha_sigma) * sigma_bar + alpha_sigma * sigma)``.
    """

    def __init__(self, alpha_sigma: float, initial: float = 0.0) -> None:
        if not 0.0 < alpha_sigma <= 1.0:
            raise ValueError("alpha_sigma must lie in (0, 1]")
        self._alpha = alpha_sigma
        self._value = float(initial)

    @property
    def value(self) -> float:
        return self._value

    def update(self, sigma: float) -> float:
        if not math.isfinite(sigma) or sigma < 0.0:
            raise ValueError(f"sigma must be finite and >= 0, got {sigma}")
        self._value = filter_step(self._value, sigma, self._alpha)
        return self._value
