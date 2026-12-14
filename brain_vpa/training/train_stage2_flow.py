# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Stage 2: train the selector ``pi_phi^h`` and the flow-matching solver ``v_theta``.

``E_psi`` and ``P_omega`` are frozen, so the solver sees a stationary conditioning manifold.
The anti-copycat suite of Section 3.3.3 is applied as follows:

K1  the conditioning ``e_t`` never contains the efference copy or the measured velocity
    (``ModelConfig.k1``); the previous command reaches the solver only through ``z_hat``.
K2  the solver is trained on innovations normalised by ``s_Delta``, estimated from the data
    at the start of the run and stored in the checkpoint.
K3  chunk targets are the privileged expert's commands whenever the data carries them (states
    collected under perturbed commands), and ``L_swap`` (Eq. 33) penalises dependence of the
    chunk tail on the previous command.
K4  is part of Stage 1 (auxiliary geometry heads).
K5  ``L_FEL`` (Eq. 34): on steps where the shield altered the command, the executed command
    supervises the first knots of the chunk, with a small weight.

Launch::

    brain-vpa-train-stage2 --config configs/train_stage2.yaml --stage1 runs/stage1/models.pt \\
        --data /data/brain_vpa/stage2 --out runs/stage2 --device cuda
"""

from __future__ import annotations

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
    Stage2Config,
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
from .data import Batch, EpisodeSet
from .losses import fel_loss, flow_matching_loss, innovation_scale, swap_loss, tail_start_knot

__all__ = ["Stage2Trainer", "main"]


class Stage2Trainer:
    """One optimisation state of the second stage.

    Args:
        spec: interface specification.
        cfg: stage configuration.
        device: torch device.
        stage1: path of the Stage-1 ``models.pt``; ``None`` starts from random weights, which
            is only meaningful for smoke tests.
    """

    def __init__(
        self,
        spec: InterfaceSpec,
        cfg: Stage2Config,
        device: torch.device,
        stage1: Path | None = None,
    ) -> None:
        self.spec, self.cfg, self.device = spec, cfg, device
        self.rng, self.generator = seed_everything(cfg.optim.seed)
        self.models = SubcorticalModels(spec, cfg.model)
        if stage1 is not None:
            payload: dict[str, Any] = torch.load(stage1, map_location="cpu", weights_only=True)
            self.models.load_checkpoint(payload)
        self.models.to(device)
        # Frozen first-stage parts stay in evaluation mode for the whole run.
        self.models.train()
        self.models.encoder.eval()
        self.models.predictor.eval()
        for module in (self.models.encoder, self.models.predictor):
            for parameter in module.parameters():
                parameter.requires_grad_(False)
        self.parameters: list[nn.Parameter] = [
            *self.models.selector.parameters(),
            *self.models.embedding.parameters(),
            *self.models.solver.parameters(),
        ]
        self.optimiser = torch.optim.AdamW(
            self.parameters, lr=cfg.optim.lr, weight_decay=cfg.optim.weight_decay
        )
        self.tail_start = tail_start_knot(cfg.fade_us, spec.knot_spacing_us, cfg.ell_max_us)
        if not 0 <= self.tail_start < spec.horizon_knots:
            raise ValueError("the cross-fade window covers the whole chunk: no tail to penalise")
        self.step_index = 0

    def calibrate_innovation_scale(self, data: EpisodeSet) -> Tensor:
        """K2: estimate ``s_Delta`` on ``scale_batches`` batches and store it in the codec."""
        chunks, commands = [], []
        stream = data.batches(self.cfg.optim.batch_size, self.rng)
        for _ in range(self.cfg.scale_batches):
            batch = next(stream)
            chunks.append(batch.chunk)
            commands.append(batch.a_bar)
        scale = innovation_scale(torch.cat(chunks), torch.cat(commands))
        self.models.codec.set_scale(scale.to(self.device))
        return scale

    def _goal_feature(self, state: Tensor) -> Tensor | None:
        if not self.spec.d_goal_feature:
            return None
        return state[:, list(self.spec.goal_state_idx)]

    def losses(self, batch: Batch) -> dict[str, Tensor]:
        cfg, models = self.cfg, self.models
        with torch.no_grad():
            z, _ = models.encode(batch.views)
            z_goal, _ = models.encode(batch.views_goal)
        logits: Tensor = models.selector(z, z_goal, batch.c_text, self._goal_feature(batch.state))
        common: dict[str, Any] = {
            "z": z,
            "u": batch.u,
            "a_bar": batch.a_bar,
            "state": batch.state,
            "c_text": batch.c_text,
            "generator": self.generator,
        }
        out = {
            "selector": F.cross_entropy(logits, batch.u),
            "flow": flow_matching_loss(models, chunk=batch.chunk, **common),
        }
        total = out["flow"] + cfg.lambda_sel * out["selector"]
        if cfg.lambda_swap > 0.0:
            out["swap"] = swap_loss(
                models, tail_start=self.tail_start, steps=cfg.euler_steps, **common
            )
            total = total + cfg.lambda_swap * out["swap"]
        if cfg.lambda_fel > 0.0:
            out["fel"] = fel_loss(
                models,
                executed=batch.executed,
                shield_mask=batch.shield,
                head_knots=cfg.fel_knots,
                steps=cfg.euler_steps,
                **common,
            )
            total = total + cfg.lambda_fel * out["fel"]
        out["total"] = total
        return out

    def step(self, batch: Batch) -> dict[str, float]:
        """One gradient step; returns the scalar losses and the gradient norm."""
        for group in self.optimiser.param_groups:
            group["lr"] = cosine_lr(self.step_index, self.cfg.optim)
        losses = self.losses(to_device(batch, self.device))
        self.optimiser.zero_grad(set_to_none=True)
        backward(losses["total"])
        norm = grad_norm_clip(self.parameters, self.cfg.optim.grad_clip)
        self.optimiser.step()
        self.step_index += 1
        return {**{k: float(v.item()) for k, v in losses.items()}, "grad_norm": norm}

    def save(self, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        for parameter in self.models.parameters():
            parameter.requires_grad_(True)
        save_models(self.models, out / "models.pt")
        for module in (self.models.encoder, self.models.predictor):
            for parameter in module.parameters():
                parameter.requires_grad_(False)
        state: dict[str, Any] = {
            "step": self.step_index,
            "optimiser": self.optimiser.state_dict(),
            "config": to_mapping(self.cfg),
        }
        torch.save(state, out / "stage2.pt")


def main(argv: Sequence[str] | None = None) -> int:
    parser = base_parser("Brain-VPA stage 2: selector and flow-matching solver")
    parser.add_argument("--stage1", type=Path, help="models.pt written by stage 1")
    args = parser.parse_args(argv)
    cfg: Stage2Config = load_config(Stage2Config, args)
    spec = resolve_spec(cfg.embodiment)
    device = torch.device(args.device)
    if args.stage1 is None and not args.synthetic:
        raise SystemExit("pass --stage1 runs/stage1/models.pt (or --synthetic for a smoke run)")
    trainer = Stage2Trainer(spec, cfg, device, args.stage1)
    data = make_dataset(spec, args, cfg.synthetic, nu=cfg.model.nu, seed=cfg.optim.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    dump_config(cfg, args.out / "config.json")
    scale = trainer.calibrate_innovation_scale(data)
    print(
        f"stage 2: {len(data)} usable steps, K1 {'on' if cfg.model.k1 else 'off'}, "
        f"K2 scale {[round(float(v), 4) for v in scale]}, tail from knot {trainer.tail_start}"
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
