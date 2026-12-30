# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""The trainable fast loop as one module: ``E_psi``, ``pi_phi^h``, ``P_omega``, ``v_theta``.

This is a composition module (it imports several regions); the regions themselves stay
independent. Reference sizes on the quadrotor interface, checked in the tests against Table 3:
encoder 11.17M, forward model 2.72M, solver 3.57M (3.57M with the Table 3 conditioning width
of 1073; K1 narrows it slightly), selector 0.79M.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from .association.callosum import ViewFusion
from .association.projectors import (
    GoalProjector,
    goal_projector_from_payload,
    goal_projector_payload,
)
from .basal_ganglia.selector import PrimitiveSelector
from .cerebellum.forward import ForwardPredictor, dispersion, ensemble_mean
from .cerebellum.inverse import ActionCodec, FlowSolver, build_conditioning
from .cerebellum.lora import PrimitiveEmbedding, add_skill
from .contracts.clock import ChunkTiming, tail_start_knot
from .contracts.packets import InterfaceSpec
from .diencephalon.thalamus.encoder import (
    BackboneConfig,
    ThalamicEncoder,
    ViTBackbone,
    load_backbone_weights,
)
from .embodiments.rendering import LEGACY_RENDERER, RECORDED_RENDERERS

__all__ = [
    "LEGACY_CHUNK_TAIL_US",
    "LEGACY_ROUTING",
    "ROUTING_KEYS",
    "SELECTOR_DECISIONS",
    "TINY_MODEL",
    "ActOutput",
    "ChunkTail",
    "ModelConfig",
    "SubcorticalModels",
    "checkpoint_chunk_tail",
    "checkpoint_renderer",
    "checkpoint_routing",
    "checkpoint_selector_decisions",
    "count_parameters",
    "require_chunk_tail",
]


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
        k2: train and run the solver on innovation-normalised targets (remedy K2). Off by
            default, kept as the A7 ablation arm: the decode ``A = 1 a_bar^T + s_Delta Delta``
            passes the previous command to the output with unit gain, and under K1 the solver
            sees ``a_bar`` only through ``z_hat``. Where ``z_hat`` does not reveal ``a_bar``,
            the closed loop integrates the predicted innovations and the swap sensitivity of
            Hypothesis 4 stays at one by construction (``docs/DECISIONS.md``, N1).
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
    k2: bool = False
    nu: int = 5

    def __post_init__(self) -> None:
        if self.encoder not in ("reference", "vit_s"):
            raise ValueError("encoder must be 'reference' or 'vit_s'")

    @property
    def depth(self) -> int:
        if self.encoder_depth is not None:
            return self.encoder_depth
        return 6 if self.encoder == "reference" else 12

    def with_routing(self, routing: Mapping[str, bool]) -> ModelConfig:
        """This configuration with the routing switches of a checkpoint
        (:func:`checkpoint_routing`)."""
        return dataclasses.replace(self, k1=bool(routing["k1"]), k2=bool(routing["k2"]))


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

#: Solver routing switches that change what a checkpoint's weights mean without changing
#: their shapes (K2), or that change the conditioning width (K1).
ROUTING_KEYS: tuple[str, ...] = ("k1", "k2")
#: Routing of checkpoints written before they carried a record: the defaults of that time.
LEGACY_ROUTING: dict[str, bool] = {"k1": True, "k2": True}


def checkpoint_renderer(payload: Mapping[str, Any]) -> int | None:
    """The renderer version of the frames a checkpoint was trained on (Milestone 13).

    ``None`` means frames of no recorded renderer: synthetic or external data, or untrained
    weights. A checkpoint without a record predates it and was trained on frames of
    :data:`~brain_vpa.embodiments.rendering.LEGACY_RENDERER`.
    """
    if "renderer" not in payload:
        return LEGACY_RENDERER
    value = payload["renderer"]
    if value is None:
        return None
    if int(value) not in RECORDED_RENDERERS:
        raise ValueError(f"unknown renderer {value!r} in the checkpoint")
    return int(value)


#: The decisions a selector can be trained on (``Stage2Config.selector_decisions``, D15).
SELECTOR_DECISIONS: tuple[str, ...] = ("all", "active")


def checkpoint_selector_decisions(payload: Mapping[str, Any]) -> str | None:
    """The decisions a checkpoint's selector was trained on (Milestone 16, D15).

    ``"all"``: every sampled decision; ``"active"``: those with an active milestone. ``None``
    means the selector was not trained by Stage 2 (Stage 1, ``P_down``, untrained weights). A
    checkpoint without a record predates it and was trained on ``"all"`` (runs 1-5).
    """
    if "selector_decisions" not in payload:
        return "all"
    value = payload["selector_decisions"]
    if value is None:
        return None
    if value not in SELECTOR_DECISIONS:
        raise ValueError(f"unknown selector_decisions {value!r} in the checkpoint")
    return str(value)


def checkpoint_routing(payload: Mapping[str, Any]) -> dict[str, bool]:
    """The routing switches (``k1``, ``k2``) a checkpoint was trained with.

    A checkpoint without a record predates it and was trained with :data:`LEGACY_ROUTING`.
    """
    record = payload.get("routing")
    if record is None:
        return dict(LEGACY_ROUTING)
    return {key: bool(record[key]) for key in ROUTING_KEYS}


@dataclass(frozen=True, slots=True, kw_only=True)
class ChunkTail:
    """The chunk tail ``T_tail`` that Stage 2's ``L_swap`` (Eq. 33, remedy K3) penalised: the
    knots from :attr:`start_knot` on were trained not to depend on the previous command
    (Milestone 15, D9).

    Attributes:
        ell_max_us, fade_us: the largest chunk age and the cross-fade window Stage 2 placed
            the tail with [us].
        knot_spacing_us: the interface's knot spacing ``Delta`` [us].
        lambda_swap: the weight of ``L_swap``; ``0`` penalised no tail.
    """

    ell_max_us: int
    fade_us: int
    knot_spacing_us: int
    lambda_swap: float

    def __post_init__(self) -> None:
        if min(self.ell_max_us, self.fade_us) < 0 or self.knot_spacing_us <= 0:
            raise ValueError("the tail's times must be non-negative and its knot spacing positive")
        if self.lambda_swap < 0.0:
            raise ValueError("lambda_swap must be non-negative")

    @property
    def start_knot(self) -> int:
        """First penalised knot, ``floor((ell_max + w) / Delta)``."""
        return tail_start_knot(
            ell_max_us=self.ell_max_us, fade_us=self.fade_us, knot_spacing_us=self.knot_spacing_us
        )

    @property
    def penalised(self) -> bool:
        return self.lambda_swap > 0.0

    def record(self) -> dict[str, Any]:
        """The checkpoint's record (plain data; ``start_knot`` for readers)."""
        return {
            "ell_max_us": int(self.ell_max_us),
            "fade_us": int(self.fade_us),
            "knot_spacing_us": int(self.knot_spacing_us),
            "lambda_swap": float(self.lambda_swap),
            "start_knot": self.start_knot,
        }

    def describe(self) -> str:
        if not self.penalised:
            return "no tail (lambda_swap 0)"
        return (
            f"knot {self.start_knot} (ell_max {self.ell_max_us} us, w {self.fade_us} us, "
            f"Delta {self.knot_spacing_us} us)"
        )


#: ``ell_max`` and ``w`` [us] of Stage 2 for every checkpoint written before checkpoints carried
#: a tail record: ``Stage2Config``'s defaults from Milestones 2-6 until Milestone 15 (runs 1-5).
LEGACY_CHUNK_TAIL_US: tuple[int, int] = (45_000, 10_000)
#: ``L_swap``'s weight of those checkpoints (``Stage2Config.lambda_swap``'s default then).
_LEGACY_LAMBDA_SWAP = 0.1


def checkpoint_chunk_tail(payload: Mapping[str, Any], knot_spacing_us: int) -> ChunkTail | None:
    """The tail a checkpoint's solver was trained with (Milestone 15, D9).

    ``None`` means no tail was trained: the checkpoint has not been through Stage 2 (Stage 1,
    ``P_down``, untrained weights). A checkpoint without a record predates it and was trained
    with :data:`LEGACY_CHUNK_TAIL_US` on the interface's knot spacing ``knot_spacing_us``.
    """
    if "chunk_tail" not in payload:
        ell_max_us, fade_us = LEGACY_CHUNK_TAIL_US
        return ChunkTail(
            ell_max_us=ell_max_us,
            fade_us=fade_us,
            knot_spacing_us=int(knot_spacing_us),
            lambda_swap=_LEGACY_LAMBDA_SWAP,
        )
    record = payload["chunk_tail"]
    if record is None:
        return None
    return ChunkTail(
        ell_max_us=int(record["ell_max_us"]),
        fade_us=int(record["fade_us"]),
        knot_spacing_us=int(record["knot_spacing_us"]),
        lambda_swap=float(record["lambda_swap"]),
    )


def require_chunk_tail(
    trained: ChunkTail | None, timing: ChunkTiming, *, source: str
) -> str | None:
    """Refuse to fly models whose ``L_swap`` tail starts after the stack's (D9); return a note
    when it starts before, or when no tail was penalised; ``None`` when the two agree or no
    tail was trained.

    The stack's tail (:attr:`ChunkTiming.tail_start_knot`) is the knots beyond the cross-fade
    for every chunk age up to its ``ell_max``. Executed after the fade, each of them must have
    been held to K3, so a checkpoint whose tail starts later would copy the previous command
    on the knots in between. One whose tail starts earlier was held to K3 on a knot or more
    that this stack may still blend in its fade: stricter than it needs, and flown.
    """
    if trained is None:
        return None
    if trained.knot_spacing_us != timing.knot_spacing_us:
        raise ValueError(
            f"{source} was trained on knots {trained.knot_spacing_us} us apart, but this stack's "
            f"chunks have knots {timing.knot_spacing_us} us apart"
        )
    stack = timing.tail_start_knot
    if not trained.penalised:
        return f"{source} was trained without L_swap (lambda_swap 0): no knot is held to K3"
    if trained.start_knot > stack:
        least = trained.start_knot * timing.knot_spacing_us - timing.fade_us
        raise ValueError(
            f"{source}'s L_swap tail starts at {trained.describe()}, after this stack's tail at "
            f"knot {stack} (ell_max {timing.ell_max_us} us, w {timing.fade_us} us): knots "
            f"{stack}-{trained.start_knot - 1} would run after the cross-fade without K3. Fly it "
            f"with chunk.ell_max_us of at least {least} us, or train Stage 2 with this stack's "
            "ell_max_us"
        )
    if trained.start_knot < stack:
        return (
            f"{source}'s L_swap tail starts at {trained.describe()}, before this stack's tail at "
            f"knot {stack} (ell_max {timing.ell_max_us} us): stricter than this stack needs"
        )
    return None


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
        #: Renderer of the frames these weights were trained on (``None``: untrained, or
        #: frames of no recorded renderer); set by the trainers and by :meth:`load_checkpoint`.
        self.renderer: int | None = None
        #: The ``L_swap`` tail the solver was trained with (``None``: not trained by Stage 2);
        #: set by Stage 2 and by :meth:`load_checkpoint` (Milestone 15, D9).
        self.chunk_tail: ChunkTail | None = None
        #: The decisions the selector was trained on (``None``: not trained by Stage 2); set
        #: by Stage 2 and by :meth:`load_checkpoint` (Milestone 16, D15).
        self.selector_decisions: str | None = None
        # P_down (Milestone 13) travels with the models but is no submodule: the stages'
        # optimisers, the state dict and the parameter budget of the fast loop leave it out.
        self._goal: dict[str, GoalProjector] = {}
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
            enabled: ``(N_u,)`` bool mask of selectable primitives (on any device).
            forced_u: bypass the selector (recovery rules run a fixed primitive).

        The inputs are on the models' device in their floating-point type. The ensemble's
        dispersion is computed in FP32 whatever that type (FP16 heads would lose the small
        differences that Eq. (5) measures); in FP32 that changes nothing.
        """
        logits: Tensor = self.selector(z, z_goal, c_text, goal_feature)
        if forced_u is None:
            masked = logits[0].masked_fill(~enabled.to(logits.device), float("-inf"))
            u = int(torch.argmax(masked).item())
        else:
            u = forced_u
        skill = u if u in self.skills else None
        token = torch.tensor([u], dtype=torch.long, device=z.device)
        embed_u: Tensor = self.embedding(token)
        heads: Tensor = self.predictor(z, embed_u, a_bar, skill=skill, n_active=n_active)
        z_hat = ensemble_mean(heads)
        sigma = float(dispersion(heads.float(), float(self.latent_scale.item()))[0].item())
        cond = self.conditioning(embed_u, z, z_hat, state, c_text)
        raw = self.solver.euler(noise, cond, steps=euler_steps, skill=skill)
        chunk = self.codec.decode(raw, a_bar)
        return ActOutput(u, logits[0], z_hat[0], sigma, chunk[0])

    # -- checkpoints -----------------------------------------------------------
    @property
    def routing(self) -> dict[str, bool]:
        """The routing switches these models are built with (see :data:`ROUTING_KEYS`)."""
        return {key: bool(getattr(self.cfg, key)) for key in ROUTING_KEYS}

    def __setattr__(self, name: str, value: Any) -> None:
        # nn.Module would register an assigned module as a submodule and bypass the property.
        if name == "goal_projector":
            type(self).goal_projector.__set__(self, value)  # type: ignore[attr-defined]
            return
        super().__setattr__(name, value)

    @property
    def goal_projector(self) -> GoalProjector | None:
        """``P_down`` trained for these weights (``brain-vpa-train-pdown``), or ``None``."""
        return self._goal.get("p_down")

    @goal_projector.setter
    def goal_projector(self, projector: GoalProjector | None) -> None:
        if projector is None:
            self._goal.pop("p_down", None)
            return
        if projector.d_latent != self.spec.d_latent or projector.d_cortex != self.spec.d_text:
            raise ValueError("P_down does not match the latent and text widths of these models")
        self._goal["p_down"] = projector

    def checkpoint(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "state": self.state_dict(),
            "n_primitives": self.n_primitives,
            "n_base": self.n_base,
            "spec_name": self.spec.name,
            "routing": self.routing,
            "renderer": self.renderer,
            "chunk_tail": None if self.chunk_tail is None else self.chunk_tail.record(),
            "selector_decisions": self.selector_decisions,
        }
        if self.goal_projector is not None:
            payload["p_down"] = goal_projector_payload(self.goal_projector)
        return payload

    def load_checkpoint(self, payload: dict[str, Any], *, check_routing: bool = True) -> None:
        """Restore weights, growing the vocabulary first if the checkpoint has more primitives.

        Args:
            payload: a dictionary written by :meth:`checkpoint`.
            check_routing: refuse a checkpoint trained with other routing switches. Under K2
                the solver's output is an innovation and under no K2 a chunk, with the same
                shapes, so a mismatch would load and run without error and act wrongly. Only a
                caller that retrains the solver (Stage 2 from a Stage 1 checkpoint) skips it.

        The renderer record is restored too (:func:`checkpoint_renderer`); a caller that
        flies the models compares it with its plant's renderer
        (:func:`~brain_vpa.embodiments.rendering.require_renderer`). So is the chunk tail
        (:func:`checkpoint_chunk_tail`), which the stack compares with its own
        (:func:`require_chunk_tail`), and the selector's decisions
        (:func:`checkpoint_selector_decisions`).
        """
        if check_routing:
            trained, built = checkpoint_routing(payload), self.routing
            if trained != built:
                wanted = ", ".join(f"model.{k}: {str(v).lower()}" for k, v in trained.items())
                have = ", ".join(f"model.{k}: {str(v).lower()}" for k, v in built.items())
                raise ValueError(
                    f"the checkpoint was trained with {wanted}, but these models are built with "
                    f"{have}; build them with the checkpoint's switches"
                )
        while self.n_primitives < int(payload["n_primitives"]):
            self.add_primitive()
        self.load_state_dict(payload["state"])
        self.renderer = checkpoint_renderer(payload)
        self.chunk_tail = checkpoint_chunk_tail(payload, self.spec.knot_spacing_us)
        self.selector_decisions = checkpoint_selector_decisions(payload)
        p_down = payload.get("p_down")
        self.goal_projector = None if p_down is None else goal_projector_from_payload(p_down)
