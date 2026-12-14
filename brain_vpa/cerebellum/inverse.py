# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Cerebellar inverse model: conditional flow-matching solver ``v_theta`` (Eq. 6).

``e_t = Concat(Embed(u_t), z_t, z_hat_{t+nu}, S_t, c_text)`` and, for ``k = 0 .. K-1``,
``A^(s_{k+1}) = A^(s_k) + (1/K) v_theta(A^(s_k), s_k | e_t)``, ``s_k = k/K``, ``A^(0) = g_t xi_t``.

The network is a four-block, width-256 transformer over the ``H`` action tokens with a 4x MLP.
Attention uses four separate projections (query, key, value, output), so that rank-8 adapters
on "the attention and MLP matrices" add ``4 * (16,384 + 20,480) = 147,456`` parameters, and
together with the forward heads 251,296 per primitive (Table 9, row A2). With the quadrotor
conditioning width of 1073 the solver holds 3.57M parameters (Table 3).

Routing K1: :func:`build_conditioning` receives the state already restricted to the channels
that K1 allows, and no function in this module takes the efference copy as a conditioning
input. With K2 the solver predicts normalised innovations and :class:`ActionCodec` adds the
persistence baseline back outside the network.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .lora import SkillGatedLinear

__all__ = ["ActionCodec", "FlowSolver", "build_conditioning", "sinusoidal_embedding"]


def sinusoidal_embedding(s: Tensor, dim: int) -> Tensor:
    """Sinusoidal features of the flow time ``s in [0, 1]``, ``(B,) -> (B, dim)``."""
    half = dim // 2
    exponent = torch.arange(half, dtype=s.dtype, device=s.device) / max(half - 1, 1)
    freqs = torch.exp(-math.log(10_000.0) * exponent)
    angles = s[:, None] * 1_000.0 * freqs[None, :]
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


def build_conditioning(
    embed_u: Tensor,
    z: Tensor,
    z_hat: Tensor,
    state: Tensor,
    c_text: Tensor,
    *,
    keep_idx: Sequence[int] | None = None,
) -> Tensor:
    """Assemble ``e_t`` (Eq. 6).

    Args:
        embed_u: ``(B, d_u)``.
        z: ``(B, d)`` current latent.
        z_hat: ``(B, d)`` delay-compensated latent ``z_hat_{t+nu}``.
        state: ``(B, d_s)`` proprioceptive state.
        c_text: ``(B, d_c)`` text code.
        keep_idx: channels of ``state`` admitted under K1; ``None`` keeps all (K1 off).

    Returns:
        ``(B, d_u + 2 d + |kept| + d_c)``.
    """
    if keep_idx is not None:
        index = torch.as_tensor(list(keep_idx), dtype=torch.long, device=state.device)
        state = state.index_select(-1, index)
    return torch.cat([embed_u, z, z_hat, state, c_text], dim=-1)


class _GatedAttention(nn.Module):
    def __init__(self, width: int, heads: int, rank: int) -> None:
        super().__init__()
        if width % heads != 0:
            raise ValueError("width must be divisible by heads")
        self.heads = heads
        self.q = SkillGatedLinear(width, width, rank=rank)
        self.k = SkillGatedLinear(width, width, rank=rank)
        self.v = SkillGatedLinear(width, width, rank=rank)
        self.o = SkillGatedLinear(width, width, rank=rank)

    def forward(self, x: Tensor, skill: int | None) -> Tensor:
        batch, tokens, width = x.shape
        shape = (batch, tokens, self.heads, width // self.heads)
        q: Tensor = self.q(x, skill)
        k: Tensor = self.k(x, skill)
        v: Tensor = self.v(x, skill)
        attended = F.scaled_dot_product_attention(
            q.view(shape).transpose(1, 2),
            k.view(shape).transpose(1, 2),
            v.view(shape).transpose(1, 2),
        )
        merged = attended.transpose(1, 2).reshape(batch, tokens, width)
        out: Tensor = self.o(merged, skill)
        return out


class _SolverBlock(nn.Module):
    def __init__(self, width: int, heads: int, rank: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = _GatedAttention(width, heads, rank)
        self.norm2 = nn.LayerNorm(width)
        self.fc1 = SkillGatedLinear(width, 4 * width, rank=rank)
        self.fc2 = SkillGatedLinear(4 * width, width, rank=rank)

    def forward(self, x: Tensor, skill: int | None) -> Tensor:
        attended: Tensor = self.attn(self.norm1(x), skill)
        x = x + attended
        hidden: Tensor = F.gelu(self.fc1(self.norm2(x), skill))
        update: Tensor = self.fc2(hidden, skill)
        return x + update


class FlowSolver(nn.Module):
    """Velocity field ``v_theta(A, s | e)`` and its ``K``-step Euler map.

    Args:
        d_action: action dimension ``d_a``.
        horizon: chunk length ``H`` [knots].
        cond_dim: width of ``e_t``.
        width, depth, heads: transformer size (256, 4, 4 in the reference configuration).
        rank: rank of the skill-gated adapters.
    """

    def __init__(
        self,
        *,
        d_action: int,
        horizon: int,
        cond_dim: int,
        width: int = 256,
        depth: int = 4,
        heads: int = 4,
        rank: int = 8,
    ) -> None:
        super().__init__()
        self.d_action = d_action
        self.horizon = horizon
        self.cond_dim = cond_dim
        self.width = width
        self.in_proj = nn.Linear(d_action, width)
        self.pos = nn.Parameter(torch.zeros(1, horizon, width))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.time_in = nn.Linear(width, width)
        self.time_out = nn.Linear(width, width)
        self.cond_proj = nn.Linear(cond_dim, width)
        self.blocks = nn.ModuleList(_SolverBlock(width, heads, rank) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, d_action)

    def velocity(self, a: Tensor, s: Tensor, cond: Tensor, *, skill: int | None = None) -> Tensor:
        """``v_theta(A^(s), s | e)``.

        Args:
            a: ``(B, H, d_a)`` chunk at flow time ``s``.
            s: ``(B,)`` flow time in ``[0, 1]``.
            cond: ``(B, cond_dim)`` conditioning ``e_t``.
            skill: primitive whose adapter is active, if it has one.

        Returns:
            ``(B, H, d_a)`` velocity.
        """
        tokens: Tensor = self.in_proj(a)
        time_hidden: Tensor = F.silu(self.time_in(sinusoidal_embedding(s, self.width)))
        time_code: Tensor = self.time_out(time_hidden)
        cond_code: Tensor = self.cond_proj(cond)
        h = tokens + self.pos + (time_code + cond_code)[:, None, :]
        for block in self.blocks:
            h = block(h, skill)
        out: Tensor = self.out(self.norm(h))
        return out

    def forward(self, a: Tensor, s: Tensor, cond: Tensor, *, skill: int | None = None) -> Tensor:
        return self.velocity(a, s, cond, skill=skill)

    def euler(self, noise: Tensor, cond: Tensor, *, steps: int, skill: int | None = None) -> Tensor:
        """``K``-step Euler map ``Phi_K(xi; e)`` of Eq. (6), ``(B, H, d_a) -> (B, H, d_a)``."""
        if steps < 1:
            raise ValueError("steps (K) must be >= 1")
        a = noise
        for k in range(steps):
            s = torch.full((a.shape[0],), k / steps, dtype=a.dtype, device=a.device)
            a = a + self.velocity(a, s, cond, skill=skill) / steps
        return a


class ActionCodec(nn.Module):
    """Maps between action chunks and solver targets.

    With ``innovation = True`` (remedy K2) the solver works on normalised innovations
    ``Delta~ = (A - 1 a_bar^T) / s_Delta``, so that persistence is the prediction ``0`` with a
    normalised mean-square error of one. With ``innovation = False`` the solver works on raw
    chunks, as in VPA.

    Buffers:
        scale: ``(d_a,)`` per-dimension innovation scale ``s_Delta`` (action units).
    """

    scale: Tensor

    def __init__(self, d_action: int, *, innovation: bool = True) -> None:
        super().__init__()
        self.innovation = innovation
        self.register_buffer("scale", torch.ones(d_action))

    def set_scale(self, scale: Tensor) -> None:
        if scale.shape != self.scale.shape or not bool((scale > 0).all()):
            raise ValueError("innovation scale must be positive with shape (d_a,)")
        self.scale.copy_(scale.to(self.scale))

    def encode(self, chunk: Tensor, a_bar: Tensor) -> Tensor:
        """``(B, H, d_a), (B, d_a) -> (B, H, d_a)`` solver target."""
        if not self.innovation:
            return chunk
        return (chunk - a_bar[:, None, :]) / self.scale

    def decode(self, output: Tensor, a_bar: Tensor) -> Tensor:
        """``(B, H, d_a), (B, d_a) -> (B, H, d_a)`` action chunk ``A_t``."""
        if not self.innovation:
            return output
        return a_bar[:, None, :] + output * self.scale
