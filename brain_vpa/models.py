# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""The trainable fast loop as one module: ``E_psi``, ``pi_phi^h``, ``P_omega``, ``v_theta``.

This is a composition module (it imports several regions); the regions themselves stay
independent. Reference sizes on the quadrotor interface, checked in the tests against Table 3:
encoder 11.17M, forward model 2.72M, solver 3.57M (3.57M with the Table 3 conditioning width
of 1073; K1 narrows it slightly), selector 0.79M.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from .association.callosum import ViewFusion
from .basal_ganglia.selector import PrimitiveSelector
from .cerebellum.forward import ForwardPredictor, dispersion, ensemble_mean
from .cerebellum.inverse import ActionCodec, FlowSolver, build_conditioning
from .cerebellum.lora import PrimitiveEmbedding, add_skill
from .contracts.packets import InterfaceSpec
from .diencephalon.thalamus.encoder import (
    BackboneConfig,
    ThalamicEncoder,
    ViTBackbone,
    load_backbone_weights,
)

__all__ = ["TINY_MODEL", "ActOutput", "ModelConfig", "SubcorticalModels", "count_parameters"]


def count_parameters(module: nn.Module, *, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelConfig:
    """Sizes and routing switches of the fast loop.

    Attributes:
        encoder: ``"reference"`` (depth 6, 11.1M) or ``"vit_s"`` (depth 12, about 22M).
        encoder_width, encoder_heads, encoder_depth: body size; depth ``None`` follows ``encoder``.
        freeze_backbone: freeze the body (sim-to-real remedy S1).
        backbone_weights: local path of pretrained body weights, or ``None``.
        predictor_hidden: hidden width of each forward head.
        solver_width, solver_depth, solver_heads: transformer size of ``v_theta``.
        selector_hidden: hidden width of the selector.
        lora_rank: rank of skill-gated adapters.
        k1: route the efference copy and measured velocity to ``P_omega`` only (Section 3.3.3).
        k2: train and run the solver on innovation-normalised targets.
        nu: prediction stride of ``P_omega`` in decisions (5 decisions are 0.1 s at 50 Hz).
    """

    encoder: str = "reference"
    encoder_width: int = 384
    encoder_heads: int = 6
    encoder_depth: int | None = None
    freeze_backbone: bool = False
    backbone_weights: str | None = None
    predictor_hidden: int = 512
    solver_width: int = 256
    solver_depth: int = 4
    solver_heads: int = 4
    selector_hidden: int = 512
    lora_rank: int = 8
    k1: bool = True
    k2: bool = True
    nu: int = 5

    def __post_init__(self) -> None:
        if self.encoder not in ("reference", "vit_s"):
            raise ValueError("encoder must be 'reference' or 'vit_s'")

    @property
    def depth(self) -> int:
        if self.encoder_depth is not None:
            return self.encoder_depth
        return 6 if self.encoder == "reference" else 12


#: Overrides that shrink the model to a few tens of thousands of parameters, for smoke tests
#: and dry runs on machines without a GPU. Never use them for a result.
TINY_MODEL: dict[str, Any] = {
    "encoder_width": 48,
    "encoder_heads": 4,
    "encoder_depth": 1,
    "predictor_hidden": 32,
    "solver_width": 32,
    "solver_depth": 1,
    "selector_hidden": 32,
}


@dataclass(frozen=True, slots=True, eq=False)
class ActOutput:
    """One decision of the fast loop after encoding.

    Attributes:
        u: selected primitive token.
        logits: selector logits, ``(N_u,)``.
        z_hat: delay-compensated latent ``z_hat_{t+nu}``, ``(d,)``.
        sigma: ensemble dispersion ``sigma_{t+nu}`` (Eq. 5), dimensionless.
        chunk: action chunk ``A_t``, ``(H, d_a)``, action units.
    """

    u: int
    logits: Tensor
    z_hat: Tensor
    sigma: float
    chunk: Tensor


class SubcorticalModels(nn.Module):
    """All learned parts of the fast loop for one interface specification."""

    def __init__(self, spec: InterfaceSpec, cfg: ModelConfig | None = None) -> None:
        super().__init__()
        self.spec = spec
        self.cfg = cfg if cfg is not None else ModelConfig()
        cfg = self.cfg
        channels, height, width_px = spec.obs_shape
        backbone = ViTBackbone(
            BackboneConfig(
                in_channels=channels,
                image_hw=(height, width_px),
                width=cfg.encoder_width,
                depth=cfg.depth,
                heads=cfg.encoder_heads,
            )
        )
        if cfg.backbone_weights is not None:
            load_backbone_weights(backbone, Path(cfg.backbone_weights))
        self.encoder = ThalamicEncoder(
            backbone,
            ViewFusion(spec.n_views, cfg.encoder_width, spec.d_latent),
            freeze_backbone=cfg.freeze_backbone,
        )
        self.embedding = PrimitiveEmbedding(spec.n_primitives, spec.d_primitive_embed)
        self.selector = PrimitiveSelector(
            d_latent=spec.d_latent,
            d_text=spec.d_text,
            n_primitives=spec.n_primitives,
            d_goal_feature=spec.d_goal_feature,
            hidden=cfg.selector_hidden,
        )
        self.predictor = ForwardPredictor(
            d_latent=spec.d_latent,
            d_embed=spec.d_primitive_embed,
            d_action=spec.d_action,
            n_heads=spec.n_ensemble,
            hidden=cfg.predictor_hidden,
            rank=cfg.lora_rank,
        )
        self.keep_idx: tuple[int, ...] | None = spec.k1_state_keep_idx if cfg.k1 else None
        cond_dim = spec.solver_conditioning_dim_k1 if cfg.k1 else spec.solver_conditioning_dim
        self.solver = FlowSolver(
            d_action=spec.d_action,
            horizon=spec.horizon_knots,
            cond_dim=cond_dim,
            width=cfg.solver_width,
            depth=cfg.solver_depth,
            heads=cfg.solver_heads,
            rank=cfg.lora_rank,
        )
        self.codec = ActionCodec(spec.d_action, innovation=cfg.k2)
        self.n_base = spec.n_primitives
        self.skills: list[int] = []
        self.register_buffer("latent_scale", torch.ones(()))

    latent_scale: Tensor

    # -- vocabulary growth (Section 3.1) ------------------------------------
    @property
    def n_primitives(self) -> int:
        return self.embedding.n_primitives

    def add_primitive(self) -> int:
        """Install the capacity of one new primitive: embedding row, selector logit and
        rank-``r`` adapters on ``P_omega`` and ``v_theta``. Base weights are not touched."""
        token = self.embedding.add_row()
        if self.selector.add_logit() != token:
            raise RuntimeError("embedding table and selector disagree on the vocabulary size")
        add_skill(self.predictor, token)
        add_skill(self.solver, token)
        self.skills.append(token)
        return token

    def parameter_report(self) -> dict[str, int]:
        return {
            "encoder": count_parameters(self.encoder),
            "selector": count_parameters(self.selector),
            "predictor": count_parameters(self.predictor),
            "solver": count_parameters(self.solver),
            "embedding": count_parameters(self.embedding),
        }

    # -- inference ------------------------------------------------------------
    def encode(self, views: Tensor) -> tuple[Tensor, Tensor]:
        """``(B, B_v, C, H, W) -> z (B, d), class tokens (B, B_v * width)``."""
        out: tuple[Tensor, Tensor] = self.encoder(views)
        return out

    def conditioning(
        self, embed_u: Tensor, z: Tensor, z_hat: Tensor, state: Tensor, c_text: Tensor
    ) -> Tensor:
        """``e_t`` of Eq. (6) with the K1 state routing of this configuration."""
        return build_conditioning(embed_u, z, z_hat, state, c_text, keep_idx=self.keep_idx)

    def predict(
        self,
        z: Tensor,
        u: Tensor,
        a_bar: Tensor,
        *,
        skill: int | None = None,
        n_active: int | None = None,
    ) -> Tensor:
        """Per-head forward predictions ``(B, n_active, d)`` (Eq. 4)."""
        embed_u: Tensor = self.embedding(u)
        heads: Tensor = self.predictor(z, embed_u, a_bar, skill=skill, n_active=n_active)
        return heads

    @torch.no_grad()
    def act(
        self,
        z: Tensor,
        z_goal: Tensor,
        c_text: Tensor,
        state: Tensor,
        a_bar: Tensor,
        noise: Tensor,
        *,
        enabled: Tensor,
        goal_feature: Tensor | None = None,
        euler_steps: int = 2,
        n_active: int | None = None,
        forced_u: int | None = None,
    ) -> ActOutput:
        """Select a primitive, predict the latent and solve for a chunk (batch of one).

        Args:
            z: ``(1, d)``; z_goal: ``(1, d)``; c_text: ``(1, d_c)``; state: ``(1, d_s)``;
            a_bar: ``(1, d_a)`` efference copy; noise: ``(1, H, d_a)`` already scaled by ``g_t``.
            enabled: ``(N_u,)`` bool mask of selectable primitives.
            forced_u: bypass the selector (recovery rules run a fixed primitive).
        """
        logits: Tensor = self.selector(z, z_goal, c_text, goal_feature)
        if forced_u is None:
            masked = logits[0].masked_fill(~enabled, float("-inf"))
            u = int(torch.argmax(masked).item())
        else:
            u = forced_u
        skill = u if u in self.skills else None
        token = torch.tensor([u], dtype=torch.long, device=z.device)
        embed_u: Tensor = self.embedding(token)
        heads: Tensor = self.predictor(z, embed_u, a_bar, skill=skill, n_active=n_active)
        z_hat = ensemble_mean(heads)
        sigma = float(dispersion(heads, float(self.latent_scale.item()))[0].item())
        cond = self.conditioning(embed_u, z, z_hat, state, c_text)
        raw = self.solver.euler(noise, cond, steps=euler_steps, skill=skill)
        chunk = self.codec.decode(raw, a_bar)
        return ActOutput(u, logits[0], z_hat[0], sigma, chunk[0])

    # -- checkpoints -----------------------------------------------------------
    def checkpoint(self) -> dict[str, Any]:
        return {
            "state": self.state_dict(),
            "n_primitives": self.n_primitives,
            "n_base": self.n_base,
            "spec_name": self.spec.name,
        }

    def load_checkpoint(self, payload: dict[str, Any]) -> None:
        """Restore weights, growing the vocabulary first if the checkpoint has more primitives."""
        while self.n_primitives < int(payload["n_primitives"]):
            self.add_primitive()
        self.load_state_dict(payload["state"])
