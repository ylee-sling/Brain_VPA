# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Stage 1: train the encoder ``E_psi`` and the ensemble forward model ``P_omega`` (JEPA).

Objective per batch:

    L = lambda_pred * L_pred + lambda_v * v(Z) + lambda_c * c_x(Z)
        + lambda_reg * L_reg (Eq. 30, if task states are present)
        + lambda_aux * L_K4  (shield-geometry heads, if geometry is present)

``L_pred`` regresses every forward head on the stop-gradient latent of the momentum target
encoder at ``t + nu``. The covariance term is the unbiased split-batch estimator by default
(Propositions 6-7); ``vicreg.mode`` selects the queue or the grouped variant.

Launch (after mounting episodes in the format of ``brain_vpa.training.data``)::

    brain-vpa-train-stage1 --config configs/train_stage1.yaml --data /data/brain_vpa/stage1 \\
        --out runs/stage1 --device cuda

It writes ``stage1.pt`` (training state) and ``models.pt`` (the checkpoint Stage 2 and the
runtime load).
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..config import to_mapping
from ..contracts.packets import InterfaceSpec
from ..models import SubcorticalModels
from ..torch_utils import backward
from .common import (
    Stage1Config,
    base_parser,
    cosine_lr,
    dump_config,
    grad_norm_clip,
    load_config,
    make_dataset,
    resolve_spec,
    save_models,
    seed_everything,
    to_device,
    write_log,
)
from .data import Batch
from .losses import bilipschitz_loss
from .vicreg import LatentQueue, regulariser

__all__ = ["GeometryHead", "Stage1Trainer", "main"]


class GeometryHead(nn.Module):
    """K4 auxiliary head: latent ``(B, d)`` -> ``(B, 3 + n_sectors)``: nearest clearance [m],
    cosine and sine of its bearing, and the free range per sector [m]. The labels come from
    the deterministic shield, so they are also available on the real vehicle."""

    def __init__(self, d_latent: int, n_sectors: int, hidden: int = 256) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_latent, hidden)
        self.fc2 = nn.Linear(hidden, 3 + n_sectors)

    def forward(self, z: Tensor) -> Tensor:
        hidden: Tensor = F.gelu(self.fc1(z))
        out: Tensor = self.fc2(hidden)
        return out


class Stage1Trainer:
    """One optimisation state of the first stage."""

    def __init__(self, spec: InterfaceSpec, cfg: Stage1Config, device: torch.device) -> None:
        self.spec, self.cfg, self.device = spec, cfg, device
        self.rng, self.generator = seed_everything(cfg.optim.seed)
        self.models = SubcorticalModels(spec, cfg.model).to(device).train()
        self.target = copy.deepcopy(self.models.encoder).eval()
        for parameter in self.target.parameters():
            parameter.requires_grad_(False)
        self.geometry = GeometryHead(spec.d_latent, spec.n_sectors).to(device)
        self.queue = (
            LatentQueue(cfg.vicreg.queue_batches, cfg.optim.batch_size, spec.d_latent)
            if cfg.vicreg.mode == "queue"
            else None
        )
        self.parameters: list[nn.Parameter] = [
            *self.models.encoder.parameters(),
            *self.models.embedding.parameters(),
            *self.models.predictor.parameters(),
            *self.geometry.parameters(),
        ]
        self.parameters = [p for p in self.parameters if p.requires_grad]
        self.optimiser = torch.optim.AdamW(
            self.parameters, lr=cfg.optim.lr, weight_decay=cfg.optim.weight_decay
        )
        self.step_index = 0
        self.scale_ema: float | None = None

    def losses(self, batch: Batch) -> dict[str, Tensor]:
        cfg = self.cfg
        z, _ = self.models.encode(batch.views)
        with torch.no_grad():
            z_now_target, _ = self.target(batch.views)
            z_next_target, _ = self.target(batch.views_next)
        heads = self.models.predict(z, batch.u, batch.a_bar)
        keep = torch.rand(heads.shape[:2], generator=self.generator) < cfg.head_keep
        keep[:, 0] |= ~keep.any(dim=1)  # every sample trains at least one head
        mask = keep.to(heads)
        error = (heads - z_next_target[:, None, :]).pow(2).mean(dim=-1)
        out = {"pred": (error * mask).sum() / mask.sum()}
        out["variance"], out["covariance"] = regulariser(
            z, cfg.vicreg, queue=self.queue, generator=self.generator
        )
        if self.queue is not None:
            self.queue.push(z_now_target)
        total = (
            cfg.lambda_pred * out["pred"]
            + cfg.vicreg.lambda_v * out["variance"]
            + cfg.vicreg.lambda_c * out["covariance"]
        )
        if batch.task_state is not None and cfg.lambda_reg > 0.0:
            out["bilipschitz"] = bilipschitz_loss(
                z,
                batch.task_state,
                mu0=cfg.mu0,
                l0=cfg.l0,
                nuisance_scale=cfg.nuisance_scale,
                generator=self.generator,
            )
            total = total + cfg.lambda_reg * out["bilipschitz"]
        if batch.geometry is not None and cfg.lambda_aux > 0.0:
            out["geometry"] = F.smooth_l1_loss(self.geometry(z), batch.geometry)
            total = total + cfg.lambda_aux * out["geometry"]
        out["total"] = total
        scale = float(z.detach().std(dim=0).mean().item())
        self.scale_ema = scale if self.scale_ema is None else 0.99 * self.scale_ema + 0.01 * scale
        return out

    @torch.no_grad()
    def _update_target(self) -> None:
        momentum = self.cfg.ema
        online = dict(self.models.encoder.named_parameters())
        for name, parameter in self.target.named_parameters():
            parameter.mul_(momentum).add_(online[name].detach(), alpha=1.0 - momentum)

    def step(self, batch: Batch) -> dict[str, float]:
        """One gradient step; returns the scalar losses and the gradient norm."""
        for group in self.optimiser.param_groups:
            group["lr"] = cosine_lr(self.step_index, self.cfg.optim)
        losses = self.losses(to_device(batch, self.device))
        self.optimiser.zero_grad(set_to_none=True)
        backward(losses["total"])
        norm = grad_norm_clip(self.parameters, self.cfg.optim.grad_clip)
        self.optimiser.step()
        self._update_target()
        self.step_index += 1
        return {**{k: float(v.item()) for k, v in losses.items()}, "grad_norm": norm}

    def save(self, out: Path) -> None:
        """Write the training state and the deployable checkpoint."""
        out.mkdir(parents=True, exist_ok=True)
        if self.scale_ema is not None:  # the running latent scale gamma_bar sets tau*
            self.models.latent_scale.fill_(self.scale_ema)
        save_models(self.models, out / "models.pt")
        state: dict[str, Any] = {
            "step": self.step_index,
            "target_encoder": self.target.state_dict(),
            "geometry_head": self.geometry.state_dict(),
            "optimiser": self.optimiser.state_dict(),
            "config": to_mapping(self.cfg),
        }
        torch.save(state, out / "stage1.pt")


def main(argv: Sequence[str] | None = None) -> int:
    args = base_parser("Brain-VPA stage 1: encoder and forward JEPA").parse_args(argv)
    cfg: Stage1Config = load_config(Stage1Config, args)
    spec = resolve_spec(cfg.embodiment)
    device = torch.device(args.device)
    trainer = Stage1Trainer(spec, cfg, device)
    data = make_dataset(spec, args, cfg.synthetic, nu=cfg.model.nu, seed=cfg.optim.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    dump_config(cfg, args.out / "config.json")
    floor_note = "split-batch estimator" if cfg.vicreg.mode == "split" else cfg.vicreg.mode
    print(
        f"stage 1: {len(data)} usable steps, batch {cfg.optim.batch_size}, "
        f"d = {spec.d_latent}, covariance term: {floor_note}, device {device}"
    )
    stream = data.batches(cfg.optim.batch_size, trainer.rng)
    for step in range(cfg.optim.max_steps):
        metrics = trainer.step(next(stream))
        if step % cfg.optim.log_every == 0 or step == cfg.optim.max_steps - 1:
            write_log(args.out / "train.jsonl", {"step": step, **metrics})
            print(f"step {step}: " + ", ".join(f"{k} {v:.4f}" for k, v in metrics.items()))
        if (step + 1) % cfg.optim.save_every == 0:
            trainer.save(args.out)
    trainer.save(args.out)
    print(f"wrote {args.out / 'models.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
