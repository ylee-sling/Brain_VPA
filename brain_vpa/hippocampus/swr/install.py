# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Cerebellar installation by skill-gated adapters (Eqs. 16-17, Proposition 2).

A new primitive ``k`` gets rank-``r`` adapters on ``P_omega`` and ``v_theta``, one embedding
row and one selector logit. Only those parameters receive gradients; every base weight, old
embedding row and old logit is frozen, so for every old primitive the models compute exactly
what they computed before. :func:`non_interference_gap` measures that and the installer
refuses to return a model for which the gap is not exactly zero.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ...cerebellum.forward import ensemble_mean
from ...cerebellum.lora import adapter_parameters
from ...models import SubcorticalModels
from ...torch_utils import backward
from .novelty import flow_matching_loss
from .replay import Window

__all__ = [
    "InstallConfig",
    "InstallReport",
    "false_recruitment_rate",
    "install_primitive",
    "new_skill_parameters",
    "non_interference_gap",
    "selector_logits",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class InstallConfig:
    """Optimisation of ``L_cons`` (Eq. 17).

    Attributes:
        steps: gradient steps.
        batch: mini-batch size for skill and rehearsal samples.
        lr: Adam learning rate.
        lambda_p: weight of the forward-model term.
        lambda_h: weight of the selector term ``CE_k + CE_reh``.
        n_mc: noise draws per sample in the flow-matching term.
        seed: seed of the sampling streams.
    """

    steps: int = 200
    batch: int = 64
    lr: float = 1.0e-3
    lambda_p: float = 1.0
    lambda_h: float = 1.0
    n_mc: int = 1
    seed: int = 0


@dataclass(frozen=True, slots=True)
class InstallReport:
    """Outcome of one installation.

    Attributes:
        token: token of the new primitive.
        loss_first, loss_last: ``L_cons`` at the first and the last step.
        false_recruitment: share of rehearsal samples on which the new logit wins.
        recruitment: share of the skill's own samples on which it wins.
        interference: largest absolute change of any old-primitive output (must be 0.0).
        parameters: trainable parameters added.
    """

    token: int
    loss_first: float
    loss_last: float
    false_recruitment: float
    recruitment: float
    interference: float
    parameters: int


def _goal_feature(models: SubcorticalModels, state: Tensor) -> Tensor | None:
    index = models.spec.goal_state_idx
    if not models.spec.d_goal_feature:
        return None
    if not index:
        raise ValueError("this interface has goal features but no goal_state_idx")
    return state[:, list(index)]


def selector_logits(models: SubcorticalModels, window: Window) -> Tensor:
    """Selector logits on the samples of a window, ``(N, N_u)``."""
    z = torch.from_numpy(window.z)
    z_goal = torch.from_numpy(window.z_goal)
    c_text = torch.from_numpy(window.c_text)
    state = torch.from_numpy(window.state)
    out: Tensor = models.selector(z, z_goal, c_text, _goal_feature(models, state))
    return out


@torch.no_grad()
def false_recruitment_rate(models: SubcorticalModels, token: int, window: Window) -> float:
    """Empirical probability of the recruitment set ``R_k`` on a window: the share of samples
    where the logit of ``token`` exceeds every older logit."""
    logits = selector_logits(models, window)
    wins = logits[:, token] > logits[:, :token].max(dim=1).values
    return float(wins.float().mean().item())


def new_skill_parameters(models: SubcorticalModels, token: int) -> list[nn.Parameter]:
    """The parameters Eq. (16) adds for ``token``: adapters, embedding row, selector logit."""
    extra = token - models.n_base
    if extra < 0 or token not in models.skills:
        raise ValueError(f"primitive {token} is not a consolidated skill")
    return [
        *adapter_parameters(models.predictor, token),
        *adapter_parameters(models.solver, token),
        models.embedding.extra[extra],
        models.selector.extra_w[extra],
        models.selector.extra_b[extra],
    ]


@torch.no_grad()
def non_interference_gap(
    before: SubcorticalModels, after: SubcorticalModels, probe: Window, *, euler_steps: int = 2
) -> float:
    """Largest absolute difference, over every primitive of ``before``, between the two models'
    forward predictions, solver velocities, ``K``-step chunks and old selector logits on the
    probe samples. Proposition 2 says it is exactly zero."""
    z = torch.from_numpy(probe.z)
    a_bar = torch.from_numpy(probe.a_bar)
    state = torch.from_numpy(probe.state)
    c_text = torch.from_numpy(probe.c_text)
    generator = torch.Generator().manual_seed(0)
    noise = torch.randn(probe.chunk.shape, generator=generator)
    s = torch.rand(z.shape[0], generator=generator)
    gap = 0.0
    old = before.n_primitives
    logits_before = selector_logits(before, probe)
    logits_after = selector_logits(after, probe)[:, :old]
    gap = max(gap, float((logits_before - logits_after).abs().max().item()))
    for u in range(old):
        token = torch.full((z.shape[0],), u, dtype=torch.long)
        outputs = []
        for models in (before, after):
            skill = u if u in models.skills else None
            embed: Tensor = models.embedding(token)
            heads: Tensor = models.predictor(z, embed, a_bar, skill=skill)
            cond = models.conditioning(embed, z, ensemble_mean(heads), state, c_text)
            velocity = models.solver.velocity(noise, s, cond, skill=skill)
            chunk = models.solver.euler(noise, cond, steps=euler_steps, skill=skill)
            outputs.append((heads, velocity, chunk))
        for a, b in zip(outputs[0], outputs[1], strict=True):
            gap = max(gap, float((a - b).abs().max().item()))
    return gap


def _batches(n: int, size: int, rng: np.random.Generator) -> np.ndarray:
    return rng.choice(n, size=min(size, n), replace=n < size)


def install_primitive(
    models: SubcorticalModels,
    skill: Window,
    rehearsal: Window,
    cfg: InstallConfig | None = None,
) -> tuple[SubcorticalModels, InstallReport]:
    """Install one new primitive on a copy of ``models`` and train it on replay.

    Args:
        models: the current models (left untouched).
        skill: replay samples of the candidate primitive (a cluster of novel segments).
        rehearsal: routine samples for the learning-without-forgetting term ``CE_reh``.

    Returns:
        The grown copy and the report.

    Raises:
        RuntimeError: an old primitive's output changed (Proposition 2 would be violated).
    """
    cfg = cfg if cfg is not None else InstallConfig()
    if len(skill) == 0 or len(rehearsal) == 0:
        raise ValueError("installation needs skill samples and rehearsal samples")
    grown = copy.deepcopy(models)
    token = grown.add_primitive()
    grown.train(False)
    for parameter in grown.parameters():
        parameter.requires_grad_(False)
    trainable = new_skill_parameters(grown, token)
    for parameter in trainable:
        parameter.requires_grad_(True)
    optimiser = torch.optim.Adam(trainable, lr=cfg.lr)
    rng = np.random.default_rng(cfg.seed)
    generator = torch.Generator().manual_seed(cfg.seed)
    with torch.no_grad():
        old_choice = selector_logits(models, rehearsal).argmax(dim=1)
    first = last = 0.0
    for step in range(cfg.steps):
        batch = skill.take(_batches(len(skill), cfg.batch, rng))
        picks = _batches(len(rehearsal), cfg.batch, rng)
        routine = rehearsal.take(picks)
        inverse = flow_matching_loss(
            grown, batch, token, n_mc=cfg.n_mc, generator=generator, grad=True
        )
        tokens = torch.full((len(batch),), token, dtype=torch.long)
        heads = grown.predict(
            torch.from_numpy(batch.z), tokens, torch.from_numpy(batch.a_bar), skill=token
        )
        target = torch.from_numpy(batch.z_next)[:, None, :]
        forward = ((heads - target) ** 2).sum(dim=-1).mean()
        ce_new = F.cross_entropy(selector_logits(grown, batch), tokens)
        ce_reh = F.cross_entropy(selector_logits(grown, routine), old_choice[picks])
        loss = inverse.mean() + cfg.lambda_p * forward + cfg.lambda_h * (ce_new + ce_reh)
        optimiser.zero_grad(set_to_none=True)
        backward(loss)
        optimiser.step()
        value = float(loss.item())
        first = value if step == 0 else first
        last = value
    for parameter in grown.parameters():
        parameter.requires_grad_(True)
    probe = Window.concatenate([skill.take(slice(0, 32)), rehearsal.take(slice(0, 32))])
    interference = non_interference_gap(models, grown, probe)
    if interference != 0.0:
        raise RuntimeError(
            f"installing primitive {token} changed an old primitive by {interference:.3e}"
        )
    report = InstallReport(
        token=token,
        loss_first=first,
        loss_last=last,
        false_recruitment=false_recruitment_rate(grown, token, rehearsal),
        recruitment=false_recruitment_rate(grown, token, skill),
        interference=interference,
        parameters=sum(p.numel() for p in trainable),
    )
    return grown, report
