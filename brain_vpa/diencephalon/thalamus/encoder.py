# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Thalamic sensory encoder ``E_psi`` (Eq. 2).

``z_t = W_cc [cls(I^(1)); ...; cls(I^(B_v))]``: a shared ViT body produces one class token per
view, and a single linear map (the callosal coupling, owned by ``association.callosum``) fuses
them into ``z_t in R^d``.

Two bodies are provided. The reference body (width 384, depth 6, six heads, 16-pixel patches)
reproduces the parameter counts of Table 3 together with the fusion map: 11.12M for
``3 x 224 x 224`` RGB and 11.17M for ``4 x 128 x 160`` RGB-D. The ViT-S body (depth 12, about
22M) is the frozen distilled backbone of Section 3.3.4 (S1); any module that maps
``(N, C, H, W)`` to ``(N, width)`` can be plugged in instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

__all__ = ["BackboneConfig", "ThalamicEncoder", "ViTBackbone", "load_backbone_weights"]


@dataclass(frozen=True, slots=True, kw_only=True)
class BackboneConfig:
    """Size of a ViT body.

    Attributes:
        in_channels: image channels ``C``.
        image_hw: image size ``(H, W)`` [px], both multiples of ``patch``.
        patch: patch size [px].
        width, depth, heads, mlp_ratio: transformer size.
    """

    in_channels: int
    image_hw: tuple[int, int]
    patch: int = 16
    width: int = 384
    depth: int = 6
    heads: int = 6
    mlp_ratio: int = 4

    def __post_init__(self) -> None:
        height, width_px = self.image_hw
        if height % self.patch or width_px % self.patch:
            raise ValueError(f"image size {self.image_hw} is not a multiple of patch {self.patch}")
        if self.width % self.heads:
            raise ValueError("width must be divisible by heads")

    @property
    def n_patches(self) -> int:
        return (self.image_hw[0] // self.patch) * (self.image_hw[1] // self.patch)


class ViTBackbone(nn.Module):
    """Vision transformer body that returns the class token, ``(N, C, H, W) -> (N, width)``."""

    def __init__(self, cfg: BackboneConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.width = cfg.width
        self.patch_embed = nn.Conv2d(cfg.in_channels, cfg.width, cfg.patch, cfg.patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.width))
        self.pos_embed = nn.Parameter(torch.zeros(1, cfg.n_patches + 1, cfg.width))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        layer = nn.TransformerEncoderLayer(
            cfg.width,
            cfg.heads,
            cfg.width * cfg.mlp_ratio,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, cfg.depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(cfg.width)

    def forward(self, images: Tensor) -> Tensor:
        patches: Tensor = self.patch_embed(images)
        tokens = patches.flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        hidden: Tensor = self.blocks(torch.cat([cls, tokens], dim=1) + self.pos_embed)
        out: Tensor = self.norm(hidden[:, 0])
        return out


class ThalamicEncoder(nn.Module):
    """Shared body plus view fusion.

    Args:
        backbone: module mapping ``(N, C, H, W)`` to ``(N, width)``.
        fusion: module mapping ``(B, B_v, width)`` to ``(B, d)``, the callosal ``ViewFusion``.
        freeze_backbone: keep the body frozen and in eval mode (sim-to-real remedy S1).
    """

    def __init__(
        self, backbone: nn.Module, fusion: nn.Module, *, freeze_backbone: bool = False
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.fusion = fusion
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad_(False)
            self.backbone.eval()

    def train(self, mode: bool = True) -> ThalamicEncoder:
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, views: Tensor) -> tuple[Tensor, Tensor]:
        """Encode time-aligned views.

        Args:
            views: ``(B, B_v, C, H, W)`` float images in ``[0, 1]``.

        Returns:
            ``z`` of shape ``(B, d)`` and the pre-projection class tokens ``(B, B_v * width)``
            used by the out-of-distribution score (Section 3.4.3, G2).
        """
        batch, n_views = views.shape[0], views.shape[1]
        cls: Tensor = self.backbone(views.flatten(0, 1))
        cls = cls.reshape(batch, n_views, -1)
        z: Tensor = self.fusion(cls)
        return z, cls.flatten(1)


def load_backbone_weights(backbone: nn.Module, path: str | Path, *, strict: bool = True) -> None:
    """Load body weights from a local file (no network access is ever attempted)."""
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    backbone.load_state_dict(state, strict=strict)
