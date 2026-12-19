# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Goal projector ``P_down`` (Eq. 9, G1), trained offline on frozen Stage 1 latents (Milestone 13).

``P_down(c_text, g, z_s)`` proposes the latent of the frame where a milestone will be reached,
from the instruction code ``c_text``, the milestone waypoint's goal feature ``g`` at the pose of
frame ``s`` (its body-frame offset) and the latent ``z_s``: the waypoint-aware milestone code of
:mod:`brain_vpa.association.projectors`. The cortex plans every remaining milestone in one
packet and the composer projects each from the packet's snapshot, so a snapshot meets the
waypoints of later milestones too. The triples are G1's (instruction, current latent, later
milestone latent): for a usable step ``s``, a later decision ``t' >= s`` of the same episode
drawn uniformly, its milestone waypoint's ``g`` at the pose of ``s``, and the latent ``z_m`` of
its hindsight milestone frame ``m`` (``brain_vpa.training.data``, ``later_goal``). Shards
without recorded poses (synthetic data) give ``t' = s`` and the goal slots of ``S_s``. A triple
is trained on when its milestone was reached (the frame ``m``, the closest approach, lies
within ``reach_m`` of the waypoint, horizontally): G1 asks for successful episodes, and a
segment that reached its waypoint is the unit of success here, so detours that were replanned
before arrival teach nothing.

Every weight of the Stage 1 models stays frozen. The loss is the squared error in units of the
latent scale, ``||P_down - z_m||^2 / (d gamma_bar^2)`` (``pdown``). Validation reports it with
``rel_err``, the error relative to proposing the snapshot itself (``||P_down - z_m|| /
||z_s - z_m||``, averaged; an untrained ``P_down`` scores 1), ``m3_err``, the error in the units
of ``D_stale`` and the gate (``||P_down - z_m|| / (sqrt(2 d) gamma_bar)``), and ``reached``, the
share of sampled steps that were trained on.

``models.pt`` and ``best.pt`` are the Stage 1 models with ``P_down``: pass ``best.pt`` to
Stage 2 as ``--stage1``, which trains the selector on the goal ``P_down`` composes at run time
and keeps ``P_down`` in its checkpoints for the runtime.

Launch::

    brain-vpa-train-pdown --config configs/train_pdown.yaml --stage1 runs/stage1/best.pt \\
        --data /data/brain_vpa/it0 --out runs/pdown --device cuda --resume auto
"""

from __future__ import annotations

import math
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from ..association.projectors import GoalProjector, on_the_bus
from ..contracts.packets import InterfaceSpec
from ..models import SubcorticalModels
from .common import (
    PdownConfig,
    TrainerCore,
    adopt_renderer,
    base_parser,
    dump_config,
    fit,
    load_config,
    open_training_data,
    require_metric,
    resolve_goal_features,
    resolve_resume,
    resolve_spec,
    resume,
)
from .data import Batch, EpisodeSet

__all__ = ["PdownTerms", "PdownTrainer", "main"]

#: Validation metrics of this stage.
METRICS = ("pdown", "rel_err", "m3_err", "reached")


@dataclass(frozen=True, slots=True, eq=False)
class PdownTerms:
    """Loss terms (``pdown`` is the objective) and per-sample diagnostics of one batch."""

    losses: dict[str, Tensor]
    reached: Tensor  # (B,) bool: the sample's segment reached its waypoint


class PdownTrainer(TrainerCore):
    """Trains ``P_down`` on frozen Stage 1 models (module docstring)."""

    kind = "pdown"

    def __init__(
        self,
        spec: InterfaceSpec,
        cfg: PdownConfig,
        device: torch.device,
        stage1: Path | None = None,
    ) -> None:
        if not spec.goal_state_idx:
            raise ValueError("P_down needs an embodiment whose state carries a goal feature")
        self.spec, self.cfg = spec, cfg
        self._init_core(cfg.optim, device)
        self.models = SubcorticalModels(spec, cfg.model)
        if stage1 is not None:
            payload: dict[str, Any] = torch.load(stage1, map_location="cpu", weights_only=True)
            self.models.load_checkpoint(payload, check_routing=False)
        self.models.to(device).eval()
        for parameter in self.models.parameters():
            parameter.requires_grad_(False)
        found = self.models.goal_projector  # a P_down already trained on these weights
        if found is not None and found.hidden == cfg.hidden:
            projector = found
        else:
            projector = GoalProjector(
                spec.d_text, spec.d_latent, cfg.hidden, d_goal=spec.d_goal_feature
            )
        self.projector = projector.to(device).train()
        self.models.goal_projector = self.projector
        self.parameters: list[nn.Parameter] = list(self.projector.parameters())
        self.optimiser = torch.optim.AdamW(
            self.parameters, lr=cfg.optim.lr, weight_decay=cfg.optim.weight_decay
        )
        self._goal = list(spec.goal_state_idx)
        self.stage1_source = None if stage1 is None else str(stage1)

    def load_training_state(self, state: dict[str, Any]) -> None:
        """Restore the state, keeping the projector object the optimiser holds."""
        super().load_training_state(state)
        restored = self.models.goal_projector
        if restored is None:
            raise ValueError("the training state holds no P_down")
        self.projector.load_state_dict(restored.state_dict())
        self.models.goal_projector = self.projector

    def losses(self, batch: Batch) -> PdownTerms:
        """The objective on one batch (already on the device), with no side effects."""
        if batch.views_later is None or batch.state_later is None or batch.goal_later is None:
            raise ValueError("P_down needs batches with later-goal triples (later_goal)")
        models = self.models
        with torch.no_grad():
            z, _ = models.encode(batch.views)
            z_goal, _ = models.encode(batch.views_later)
        goal = batch.goal_later
        # The later decision has a milestone, and its segment reached the waypoint.
        active = goal.abs().sum(dim=-1) > 0.0
        offset = torch.linalg.vector_norm(batch.state_later[:, self._goal[:2]], dim=-1)
        reached = active & (offset <= self.cfg.reach_m)
        weight = reached.to(z.dtype)
        count = weight.sum().clamp(min=1.0)
        # The composer receives the snapshot latent as it travels on the buses (FP16).
        predicted = self.projector(batch.c_text, on_the_bus(z, self.spec), goal)
        error = torch.linalg.vector_norm(predicted - z_goal, dim=-1)
        gamma = models.latent_scale.to(z.dtype).clamp(min=1e-6)
        d = self.spec.d_latent
        loss = ((error / gamma) ** 2 / d * weight).sum() / count
        stay = torch.linalg.vector_norm(z - z_goal, dim=-1)
        relative = torch.where(stay > 0.0, error / stay.clamp(min=1e-12), torch.ones_like(error))
        out = {
            "pdown": loss,
            "rel_err": (relative * weight).sum() / count,
            "m3_err": (error / (math.sqrt(2.0 * d) * gamma) * weight).sum() / count,
            "reached": reached.to(z.dtype).mean(),
        }
        out["total"] = loss
        return PdownTerms(out, reached)

    def step(self, batch: Batch) -> dict[str, Tensor]:
        """One gradient step; the loss terms and the gradient norm, detached."""
        self._set_lr()
        terms = self.losses(batch.to(self.device, non_blocking=True))
        norm = self._optimise(terms.losses["total"])
        self.step_index += 1
        return {**{k: v.detach() for k, v in terms.losses.items()}, "grad_norm": norm}

    def validation_metrics(self, data: EpisodeSet) -> set[str]:
        del data
        return {*METRICS, "total"}

    @torch.no_grad()
    def validate(self, batches: Iterable[Batch]) -> dict[str, float]:
        """Loss terms on held-out batches, averaged over the steps trained on (left out when no
        sampled step reached its waypoint), and the share of such steps; no state of the run
        changes."""
        self.projector.eval()
        sums = {"pdown": 0.0, "rel_err": 0.0, "m3_err": 0.0}
        reached = samples = 0
        try:
            for batch in batches:
                terms = self.losses(batch.to(self.device))
                n = int(terms.reached.sum())
                for key in sums:
                    sums[key] += float(terms.losses[key]) * n
                reached += n
                samples += int(terms.reached.shape[0])
        finally:
            self.projector.train()
        out = {k: (v / reached if reached else math.nan) for k, v in sums.items()}
        out["total"] = out["pdown"]
        out["reached"] = reached / samples if samples else math.nan
        return {k: v for k, v in out.items() if math.isfinite(v)}  # estimates only

    def _extra_state(self) -> dict[str, Any]:
        return {"stage1_source": self.stage1_source}

    def _load_extra_state(self, state: dict[str, Any]) -> None:
        self.stage1_source = state.get("stage1_source")


def main(argv: Sequence[str] | None = None) -> int:
    parser = base_parser("Brain-VPA: the goal projector P_down on frozen Stage 1 latents")
    parser.add_argument(
        "--stage1", type=Path, help="models.pt (or best.pt) of Stage 1, whose encoder is frozen"
    )
    args = parser.parse_args(argv)
    cfg: PdownConfig = load_config(PdownConfig, args)
    spec = resolve_spec(cfg.embodiment)
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    state = resolve_resume(args.resume, args.out, PdownTrainer.kind)
    if state is None and args.stage1 is None and not args.synthetic:
        raise SystemExit("pass --stage1 runs/stage1/best.pt (or --synthetic for a smoke run)")
    data = open_training_data(
        spec,
        args,
        nu=cfg.model.nu,
        optim=cfg.optim,
        synthetic=cfg.synthetic,
        loader=cfg.loader,
        validation=cfg.validation,
        later_goal=True,
        goal_features=resolve_goal_features(cfg.embodiment),
    )
    if state is not None and args.stage1 is not None:
        print("resuming: the Stage 1 models and P_down come from the training state")
    trainer = PdownTrainer(spec, cfg, device, None if state is not None else args.stage1)
    if data.val is not None:
        require_metric(cfg.validation.metric, trainer.validation_metrics(data.val.episode_set))
    if state is not None:
        resume(trainer, state, args.out)
    adopt_renderer(
        trainer.models,
        data.renderer,
        source="the training state being resumed"
        if state is not None
        else "the Stage 1 checkpoint",
    )
    dump_config(cfg, args.out / "config.json")
    print(
        f"P_down: hidden {cfg.hidden}, code = c_text ({spec.d_text}) + goal feature "
        f"({spec.d_goal_feature}) + z_snap ({spec.d_latent}); later milestones reached "
        f"within {cfg.reach_m} m; device {device}"
    )
    for line in data.lines:
        print(line)
    fit(
        trainer,
        data,
        out=args.out,
        optim=cfg.optim,
        validation=cfg.validation,
        loader=cfg.loader,
    )
    print(f"wrote {args.out / 'models.pt'} (Stage 1 models with P_down: Stage 2's --stage1)")
    if data.val is not None and not (args.out / "best.pt").exists():
        print(
            "warning: no validation step reached its milestone, so there is no best.pt; pass "
            f"{args.out / 'models.pt'} to Stage 2 (or validate on episodes that reach theirs)",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
