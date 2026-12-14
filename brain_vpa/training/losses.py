# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Losses of the two training stages beyond VICReg: Eq. (30) and remedies K2, K3 and K5.

K1 is structural (the conditioning of the solver never contains the efference copy or the
measured velocity; see ``models.SubcorticalModels.conditioning``), and K4 is a pair of
auxiliary heads in the first stage (``train_stage1_jepa``).
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from ..cerebellum.forward import ensemble_mean
from ..models import SubcorticalModels

__all__ = [
    "bilipschitz_loss",
    "copycat_swap_test",
    "euler_chunk",
    "fel_loss",
    "flow_matching_loss",
    "innovation_scale",
    "perturb_command",
    "swap_loss",
    "tail_start_knot",
]


def bilipschitz_loss(
    z: Tensor,
    y: Tensor,
    *,
    mu0: float,
    l0: float,
    nuisance_scale: float,
    generator: torch.Generator,
) -> Tensor:
    """Eq. (30) on random pairs of the batch.

    ``E[(mu0 ||y - y'|| - ||z - z'||)_+^2 + (||z - z'|| - L0 ||y - y'||)_+^2]`` with the first
    term applied only to pairs whose task states differ by more than ``nuisance_scale``.

    Args:
        z: latents ``(B, d)``.
        y: privileged task states from the simulator ``(B, d_y)``.
        mu0, l0: lower and upper Lipschitz targets, ``mu0 <= l0``.
    """
    if mu0 > l0:
        raise ValueError("need mu0 <= l0")
    partner = torch.randperm(z.shape[0], generator=generator, device="cpu").to(z.device)
    dz = torch.linalg.vector_norm(z - z[partner], dim=-1)
    dy = torch.linalg.vector_norm(y - y[partner], dim=-1)
    lower = torch.relu(mu0 * dy - dz) ** 2 * (dy > nuisance_scale)
    upper = torch.relu(dz - l0 * dy) ** 2
    loss: Tensor = (lower + upper).mean()
    return loss


def innovation_scale(chunk: Tensor, a_bar: Tensor, *, floor: float = 1e-3) -> Tensor:
    """K2: per-dimension standard deviation ``s_Delta`` of the innovations
    ``A - 1 a_bar^T`` over a set of samples, shape ``(d_a,)``. Persistence then has a
    normalised mean-square error of one."""
    innovations = chunk - a_bar[:, None, :]
    scale = innovations.pow(2).mean(dim=(0, 1)).sqrt()
    return scale.clamp_min(floor)


def perturb_command(
    command: Tensor, *, bound: float, generator: torch.Generator, channels: tuple[int, ...] = ()
) -> Tensor:
    """K3: ``do(a_bar <- a_bar + omega)`` with ``omega`` uniform in ``[-bound, bound]`` on the
    selected channels (all by default). Applied by the on-policy collector before the
    privileged expert is queried on the resulting states."""
    noise = (torch.rand(command.shape, generator=generator) * 2.0 - 1.0) * bound
    if channels:
        mask = torch.zeros(command.shape[-1])
        mask[list(channels)] = 1.0
        noise = noise * mask
    return command + noise.to(command)


def tail_start_knot(fade_us: int, knot_spacing_us: int, ell_max_us: int = 0) -> int:
    """First knot of ``T_tail``, the part of a chunk beyond the cross-fade window.

    Knot ``j`` lies ``(j + 1) Delta`` after capture and the fade of a chunk of age ``ell`` ends
    ``ell + w`` after capture, so the tail starts at knot ``floor((ell_max + w) / Delta)``.
    """
    if fade_us < 0 or ell_max_us < 0 or knot_spacing_us <= 0:
        raise ValueError("times must be non-negative and the knot spacing positive")
    return (ell_max_us + fade_us) // knot_spacing_us


def _conditioning(
    models: SubcorticalModels, z: Tensor, u: Tensor, a_bar: Tensor, state: Tensor, c_text: Tensor
) -> Tensor:
    embed: Tensor = models.embedding(u)
    heads: Tensor = models.predictor(z, embed, a_bar)
    cond: Tensor = models.conditioning(embed, z, ensemble_mean(heads), state, c_text)
    return cond


def flow_matching_loss(
    models: SubcorticalModels,
    *,
    z: Tensor,
    u: Tensor,
    a_bar: Tensor,
    state: Tensor,
    c_text: Tensor,
    chunk: Tensor,
    generator: torch.Generator,
) -> Tensor:
    """Conditional flow matching on the solver target (innovation-normalised under K2):
    ``E ||v_theta(s A + (1 - s) xi, s | e_t) - (A - xi)||^2`` per element."""
    cond = _conditioning(models, z, u, a_bar, state, c_text)
    target = models.codec.encode(chunk, a_bar)
    xi = torch.randn(target.shape, generator=generator).to(target)
    s = torch.rand(target.shape[0], generator=generator).to(target)
    mixed = s[:, None, None] * target + (1.0 - s[:, None, None]) * xi
    velocity = models.solver.velocity(mixed, s, cond)
    return ((velocity - (target - xi)) ** 2).mean()


def euler_chunk(
    models: SubcorticalModels,
    *,
    z: Tensor,
    u: Tensor,
    a_bar: Tensor,
    state: Tensor,
    c_text: Tensor,
    noise: Tensor,
    steps: int,
    predictor_a_bar: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """``Phi_K(xi; e_t)``: the solver output and the decoded chunk, differentiable.

    ``predictor_a_bar`` substitutes the efference copy seen by ``P_omega`` (the swap of
    Eq. 33); under K1 that is the only place where it enters.
    """
    seen = a_bar if predictor_a_bar is None else predictor_a_bar
    cond = _conditioning(models, z, u, seen, state, c_text)
    raw = models.solver.euler(noise, cond, steps=steps)
    return raw, models.codec.decode(raw, a_bar)


def swap_loss(
    models: SubcorticalModels,
    *,
    z: Tensor,
    u: Tensor,
    a_bar: Tensor,
    state: Tensor,
    c_text: Tensor,
    generator: torch.Generator,
    tail_start: int,
    steps: int = 2,
) -> Tensor:
    """Eq. (33): ``E ||[Phi_K(xi; e_t) - Phi_K(xi; e_t[a_bar <- a_bar'])]_tail||_F^2`` with
    ``a_bar'`` drawn from another sample of the batch; the same noise is used on both sides."""
    partner = torch.randperm(z.shape[0], generator=generator, device="cpu").to(z.device)
    horizon, d_action = models.spec.horizon_knots, models.spec.d_action
    noise = torch.randn((z.shape[0], horizon, d_action), generator=generator).to(z)
    kept, _ = euler_chunk(
        models, z=z, u=u, a_bar=a_bar, state=state, c_text=c_text, noise=noise, steps=steps
    )
    swapped, _ = euler_chunk(
        models,
        z=z,
        u=u,
        a_bar=a_bar,
        state=state,
        c_text=c_text,
        noise=noise,
        steps=steps,
        predictor_a_bar=a_bar[partner],
    )
    difference = (kept - swapped)[:, tail_start:, :]
    return difference.pow(2).sum(dim=(1, 2)).mean()


def fel_loss(
    models: SubcorticalModels,
    *,
    z: Tensor,
    u: Tensor,
    a_bar: Tensor,
    state: Tensor,
    c_text: Tensor,
    executed: Tensor,
    shield_mask: Tensor,
    generator: torch.Generator,
    head_knots: int,
    steps: int = 2,
) -> Tensor:
    """Eq. (34): on samples where the shield altered the command, the executed command
    supervises the first ``h`` knots of the chunk: ``E ||[A_t]_{1:h} - sg(a_exe_{t:t+h})||_F^2``.

    Args:
        executed: executed commands at the first knots, ``(B, >= h, d_a)``.
        shield_mask: ``(B,)`` bool, true for ``t`` in ``T_Pi``.
    """
    if not bool(shield_mask.any()):
        return z.new_zeros(())
    rows = torch.nonzero(shield_mask, as_tuple=False).flatten()
    horizon, d_action = models.spec.horizon_knots, models.spec.d_action
    noise = torch.randn((int(rows.shape[0]), horizon, d_action), generator=generator).to(z)
    _, chunk = euler_chunk(
        models,
        z=z[rows],
        u=u[rows],
        a_bar=a_bar[rows],
        state=state[rows],
        c_text=c_text[rows],
        noise=noise,
        steps=steps,
    )
    target = executed[rows, :head_knots, :].detach()
    return (chunk[:, :head_knots, :] - target).pow(2).sum(dim=(1, 2)).mean()


@torch.no_grad()
def copycat_swap_test(
    models: SubcorticalModels,
    *,
    z: Tensor,
    u: Tensor,
    a_bar: Tensor,
    state: Tensor,
    c_text: Tensor,
    generator: torch.Generator,
    steps: int = 2,
) -> dict[str, float]:
    """The swap test of Section 3.3.3 as a diagnostic: mean absolute change of the decoded
    chunk when the previous command, or the latent, is swapped with another sample's."""
    partner = torch.randperm(z.shape[0], generator=generator, device="cpu").to(z.device)
    horizon, d_action = models.spec.horizon_knots, models.spec.d_action
    noise = torch.randn((z.shape[0], horizon, d_action), generator=generator).to(z)
    common: dict[str, Any] = {"u": u, "state": state, "c_text": c_text, "noise": noise}
    common["steps"] = steps
    _, base = euler_chunk(models, z=z, a_bar=a_bar, **common)
    _, command = euler_chunk(models, z=z, a_bar=a_bar[partner], **common)
    _, latent = euler_chunk(models, z=z[partner], a_bar=a_bar, **common)
    return {
        "swap_command": float((command - base).abs().mean().item()),
        "swap_latent": float((latent - base).abs().mean().item()),
    }
