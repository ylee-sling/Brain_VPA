# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Losses of the two training stages beyond VICReg: Eq. (30) and remedies K2, K3 and K5.

K1 is structural (the conditioning of the solver never contains the efference copy or the
measured velocity; see ``models.SubcorticalModels.conditioning``), and K4 is a pair of
auxiliary heads in the first stage (``train_stage1_jepa``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor

from ..cerebellum.forward import ensemble_mean
from ..contracts.clock import tail_start_knot as contract_tail_start
from ..models import SubcorticalModels

__all__ = [
    "HOVER_SCALE",
    "bilipschitz_loss",
    "bilipschitz_pair_loss",
    "copycat_swap_test",
    "euler_chunk",
    "fel_loss",
    "flow_matching_loss",
    "innovation_scale",
    "perturb_command",
    "stretch_metrics",
    "swap_loss",
    "tail_start_knot",
    "task_distance_scale",
]


def bilipschitz_loss(
    z: Tensor,
    y: Tensor,
    *,
    mu0: float,
    l0: float,
    nuisance_scale: float,
    generator: torch.Generator,
    z_scale: float | Tensor = 1.0,
    y_scale: float | Tensor = 1.0,
) -> Tensor:
    """Eq. (30) on random pairs of the batch (Milestones 1-12; ``bilipschitz_pairs: batch``).

    ``E[(mu0 ||y - y'|| - ||z - z'||)_+^2 + (||z - z'|| - L0 ||y - y'||)_+^2]`` with the first
    term applied only to pairs whose task states differ by more than ``nuisance_scale``.

    Distances are measured in units of ``z_scale`` and ``y_scale``. That is Eq. (30) with the
    targets ``mu0 z_scale / y_scale`` and ``l0 z_scale / y_scale``, divided by ``z_scale^2``;
    with both scales at one it is Eq. (30) in the units of ``z`` and ``y``. The first stage
    passes the M3 units (``sqrt(2 d) gamma_bar`` and the task-state spread ``r_y``), so that
    the targets follow the spread VICReg gives the latents.

    Args:
        z: latents ``(B, d)``.
        y: privileged task states from the simulator ``(B, d_y)``.
        mu0, l0: lower and upper Lipschitz targets, ``mu0 <= l0``.
        nuisance_scale: task-state distance below which a pair is nuisance, in the units of
            ``y`` (not of ``y_scale``).
        z_scale, y_scale: units of the latent and task-state distances (positive; a tensor
            unit is used as is, without a host check).
    """
    partner = torch.randperm(z.shape[0], generator=generator, device="cpu").to(z.device)
    return bilipschitz_pair_loss(
        z,
        z[partner],
        y,
        y[partner],
        mu0=mu0,
        l0=l0,
        nuisance_scale=nuisance_scale,
        z_scale=z_scale,
        y_scale=y_scale,
    )


def bilipschitz_pair_loss(
    z: Tensor,
    z_pair: Tensor,
    y: Tensor,
    y_pair: Tensor,
    *,
    mu0: float,
    l0: float,
    nuisance_scale: float,
    z_scale: float | Tensor = 1.0,
    y_scale: float | Tensor = 1.0,
) -> Tensor:
    """Eq. (30) on given pairs ``(z, z_pair)`` with task states ``(y, y_pair)``, in the units
    of :func:`bilipschitz_loss`. Since Milestone 13 the partners come from each sample's own
    episode (:class:`~brain_vpa.training.data.PairSampling`), so every pair shares a world."""
    if mu0 > l0:
        raise ValueError("need mu0 <= l0")
    for unit in (z_scale, y_scale):  # a tensor unit stays on its device, unchecked
        if not isinstance(unit, Tensor) and not unit > 0.0:
            raise ValueError("the distance units must be positive")
    dz = torch.linalg.vector_norm(z - z_pair, dim=-1) / z_scale
    dy_raw = torch.linalg.vector_norm(y - y_pair, dim=-1)
    dy = dy_raw / y_scale
    lower = torch.relu(mu0 * dy - dz) ** 2 * (dy_raw > nuisance_scale)
    upper = torch.relu(dz - l0 * dy) ** 2
    loss: Tensor = (lower + upper).mean()
    return loss


#: Task-state distance below which a pair counts as hovering (M3 hover sensitivity) [m].
HOVER_SCALE = 0.005


def stretch_metrics(
    dz: npt.ArrayLike,
    dy_raw: npt.ArrayLike,
    dy: npt.ArrayLike,
    near: npt.ArrayLike,
    *,
    nuisance_scale: float,
    hover_scale: float = HOVER_SCALE,
) -> dict[str, float]:
    """M3 estimates from same-world pairs, distances in M3 units (``dz`` over
    ``sqrt(2 d) gamma_bar``, ``dy`` over ``r_y``; ``dy_raw`` in the units of ``y``):

    * ``stretch_local``: 99th percentile of ``dz / dy`` over near pairs beyond the nuisance
      scale, the local Lipschitz constant ``L_E`` (Eq. 30 asks at most ``L0``);
    * ``stretch_min``: 1st percentile of ``dz / dy`` over far pairs beyond the nuisance scale,
      the minimum stretch ``mu_E`` (Eq. 30 asks at least ``mu0``);
    * ``stretch_ratio``: their ratio, the distortion of the latent map;
    * ``hover_dstale``: 99th percentile of ``dz`` over pairs closer than ``hover_scale``, which
      is ``D_stale`` of Eq. (37) between two frames of a hovering vehicle (compare with
      ``kappa_stale``).

    ``nan`` where no pair qualifies; ``pairs_near``, ``pairs_far`` and ``pairs_hover`` count
    the pairs behind each estimate.
    """
    dz_a = np.asarray(dz, dtype=np.float64)
    raw = np.asarray(dy_raw, dtype=np.float64)
    dy_a = np.asarray(dy, dtype=np.float64)
    is_near = np.asarray(near, dtype=bool)
    moving = raw > nuisance_scale
    ratio = np.divide(dz_a, dy_a, out=np.full_like(dz_a, np.nan), where=dy_a > 0.0)
    local = ratio[is_near & moving]
    spread = ratio[~is_near & moving]
    hover = dz_a[raw < hover_scale]

    def quantile(values: npt.NDArray[np.float64], q: float) -> float:
        return float(np.quantile(values, q)) if values.size else math.nan

    lip, mu = quantile(local, 0.99), quantile(spread, 0.01)
    return {
        "stretch_local": lip,
        "stretch_min": mu,
        "stretch_ratio": lip / mu if mu > 0.0 else math.nan,
        "hover_dstale": quantile(hover, 0.99),
        "pairs_near": float(local.size),
        "pairs_far": float(spread.size),
        "pairs_hover": float(hover.size),
    }


def task_distance_scale(task_states: Sequence[npt.ArrayLike]) -> float:
    """M3 unit of the task-state distance: the root-mean-square distance between two
    independent draws of the task state, ``r_y = sqrt(2 tr Cov(y))``, over the rows of all
    ``task_states`` arrays (one per episode). Exact; reads no frames.
    """
    count = 0
    total: npt.NDArray[np.float64] | None = None
    squares: npt.NDArray[np.float64] | None = None
    for rows in task_states:
        values = np.asarray(rows, dtype=np.float64)
        values = values.reshape(values.shape[0], -1)
        if values.shape[0] == 0:
            continue
        sums, sq = values.sum(axis=0), np.square(values).sum(axis=0)
        total = sums if total is None else total + sums
        squares = sq if squares is None else squares + sq
        count += int(values.shape[0])
    if count < 2 or total is None or squares is None:
        raise ValueError("need at least two task states")
    mean = total / count
    variance = np.maximum(squares / count - np.square(mean), 0.0)
    scale = math.sqrt(2.0 * float(variance.sum()))
    if not scale > 0.0:
        raise ValueError("the task states do not vary: Eq. (30) has no unit")
    return scale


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
    ``ell + w`` after capture, so the tail starts at knot ``floor((ell_max + w) / Delta)``
    (:func:`brain_vpa.contracts.clock.tail_start_knot`, which the stack compares a checkpoint's
    record with).
    """
    if fade_us < 0 or ell_max_us < 0 or knot_spacing_us <= 0:
        raise ValueError("times must be non-negative and the knot spacing positive")
    return contract_tail_start(
        ell_max_us=ell_max_us, fade_us=fade_us, knot_spacing_us=knot_spacing_us
    )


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
