# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Stage 2: train the selector ``pi_phi^h`` and the flow-matching solver ``v_theta``.

``E_psi`` and ``P_omega`` are frozen, so the solver sees a stationary conditioning manifold.
The anti-copycat suite of Section 3.3.3 is applied as follows:

K1  the conditioning ``e_t`` never contains the efference copy or the measured velocity
    (``ModelConfig.k1``); the previous command reaches the solver only through ``z_hat``.
K2  with ``model.k2`` (the A7 ablation arm, off by default) the solver is trained on
    innovations normalised by ``s_Delta``. The scale is estimated from the data at the start
    of every run and stored in the checkpoint, with the routing switches the run used.
K3  chunk targets are the privileged expert's commands whenever the data carries them (states
    collected under perturbed commands), and ``L_swap`` (Eq. 33) penalises dependence of the
    chunk tail on the previous command.
K4  is part of Stage 1 (auxiliary geometry heads).
K5  ``L_FEL`` (Eq. 34): on steps where the shield altered the command, the executed command
    supervises the first knots of the chunk, with a small weight. K5 is an A7 ablation arm,
    off by default (``lambda_fel: 0``). Feedback-error learning needs the feedback command
    computed for the model being trained; on aggregated DAgger data the executed command is
    the projection of an earlier policy's command, so Eq. (34) regresses on that policy
    (docs/DECISIONS.md D5).

Launch::

    brain-vpa-train-stage2 --config configs/train_stage2.yaml --stage1 runs/stage1/best.pt \\
        --data /data/brain_vpa/stage2 --out runs/stage2 --device cuda

``--resume auto`` continues an interrupted run from ``runs/stage2/stage2.pt`` (the frozen
first stage and the K2 scale come from the state; ``--stage1`` is then not needed).

Selector decisions (Milestone 16, D15). ``selector_decisions: active``, the default since J42,
trains and validates the selector's cross-entropy on the decisions with an active milestone
only: DAgger gives a decision without one (no plan, the plan complete, L4) the hold label, and
the runtime holds there itself (``Episode.milestone_active``, J37-J39). ``selector_decisions:
all`` counts every sampled decision, as runs 1-5 did, and is what episodes without the flag
need. The solver's losses are unchanged; the checkpoints record the choice
(:func:`brain_vpa.models.checkpoint_selector_decisions`).

Goal latents (Milestone 13). With a ``--stage1`` checkpoint that carries ``P_down`` (written by
``brain-vpa-train-pdown``), the selector is trained on the goal the runtime composes,
``P_down(c_text, g, z_snap)`` with the snapshot of the goal packet that was active at each step
and ``g`` the goal feature of the step's milestone waypoint at the snapshot pose (rebuilt from
the recorded poses; :meth:`brain_vpa.training.data.Episode.route_goals`), instead of the
encoded milestone frame (``goal_source``). The frozen ``P_down`` stays in every checkpoint of
this stage, so the runtime composes the goals the selector was trained on.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..association.projectors import on_the_bus
from ..contracts.packets import InterfaceSpec
from ..models import ChunkTail, SubcorticalModels
from .common import (
    Stage2Config,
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
from .loader import SCALE_STREAM
from .losses import fel_loss, flow_matching_loss, innovation_scale, swap_loss, tail_start_knot

__all__ = ["Stage2Terms", "Stage2Trainer", "active_cross_entropy", "main"]


def active_cross_entropy(logits: Tensor, u: Tensor, active: Tensor | None) -> Tensor:
    """Mean cross-entropy of ``logits`` ``(B, N_u)`` against ``u`` ``(B,)`` over the samples
    with ``active`` ``(B,)`` bool set (D15). A batch with none gives zero, whose gradient is
    zero: no sample without an active milestone is a target."""
    if active is None:
        raise ValueError(
            "selector_decisions 'active' needs batches with milestone_active (EpisodeSet's "
            "batches carry it; selector_decisions 'all' counts every sample)"
        )
    each = F.cross_entropy(logits, u, reduction="none")
    weight = active.to(each.dtype)
    return (each * weight).sum() / weight.sum().clamp(min=1.0)


def require_milestone_active(episodes: Iterable[EpisodeSet], *, name: str = "--data") -> None:
    """Refuse ``selector_decisions: active`` on episodes without ``milestone_active``: their
    decisions would all be targets, the hold after a completed plan among them (D15)."""
    missing = sum(1 for data in episodes for e in data.episodes if e.milestone_active is None)
    if missing:
        raise SystemExit(
            f"selector_decisions 'active' needs milestone_active on every episode, and {missing} "
            f"episodes of {name} have neither it nor the x_hold flag it is derived from "
            "(shards written by eval.dagger have both). Train these with selector_decisions: "
            "all in the Stage 2 configuration: every sampled decision, as runs 1-5"
        )


@dataclass(frozen=True, slots=True)
class Stage2Terms:
    """Loss terms of one batch and the selector logits ``(B, N_u)``."""

    losses: dict[str, Tensor]
    logits: Tensor


class Stage2Trainer(TrainerCore):
    """One optimisation state of the second stage.

    Args:
        spec: interface specification.
        cfg: stage configuration.
        device: torch device.
        stage1: path of the Stage-1 ``models.pt`` (or ``best.pt``); ``None`` starts from
            random weights, which is meaningful only for smoke tests or before a resume.
    """

    kind = "stage2"
    trains_solver = True

    def __init__(
        self,
        spec: InterfaceSpec,
        cfg: Stage2Config,
        device: torch.device,
        stage1: Path | None = None,
    ) -> None:
        self.spec, self.cfg = spec, cfg
        self._init_core(cfg.optim, device)
        self.models = SubcorticalModels(spec, cfg.model)
        if stage1 is not None:
            payload: dict[str, Any] = torch.load(stage1, map_location="cpu", weights_only=True)
            # The first stage trains no solver: its K2 switch carries no meaning here.
            self.models.load_checkpoint(payload, check_routing=False)
        self.models.to(device)
        self._modes(training=True)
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
        # The checkpoints record the tail L_swap penalises, which a flying stack checks against
        # its own ell_max (Milestone 15, D9).
        self.models.chunk_tail = self.trained_tail()
        self.models.selector_decisions = cfg.selector_decisions
        self.stage1_source = None if stage1 is None else str(stage1)
        self._goal_idx = list(spec.goal_state_idx)
        self.goal_route = False
        self.select_goal_source()

    def select_goal_source(self) -> str:
        """Apply ``goal_source`` to the models as they are now (after a resume, again): the
        frozen ``P_down`` they carry, on the device, or the milestone frame. Returns the
        source in use, ``"pdown"`` or ``"milestone"``."""
        projector = self.models.goal_projector
        if self.cfg.goal_source == "pdown" and projector is None:
            raise ValueError(
                "goal_source 'pdown' needs a Stage 1 checkpoint with P_down: train it with "
                "brain-vpa-train-pdown and pass its best.pt as --stage1"
            )
        self.goal_route = self.cfg.goal_source != "milestone" and projector is not None
        if self.goal_route and projector is not None:
            projector.to(self.device).eval()
            for parameter in projector.parameters():
                parameter.requires_grad_(False)
        return "pdown" if self.goal_route else "milestone"

    def _modes(self, *, training: bool) -> None:
        """Trained parts in ``training`` mode; the frozen first stage always in eval mode."""
        self.models.train(training)
        self.models.encoder.eval()
        self.models.predictor.eval()

    def calibrate_innovation_scale(self, data: EpisodeSet) -> Tensor:
        """K2: estimate ``s_Delta`` on ``scale_batches`` batches and store it in the codec.
        The batches come from their own stream (``SCALE_STREAM``) and do not touch the
        training streams."""
        chunks, commands = [], []
        size = self.cfg.optim.batch_size
        for j in range(self.cfg.scale_batches):
            rng = np.random.default_rng([self.cfg.optim.seed, SCALE_STREAM, j])
            batch = data.batch(rng.integers(0, len(data), size=size), raw_views=True)
            chunks.append(batch.chunk)
            commands.append(batch.a_bar)
        scale = innovation_scale(torch.cat(chunks), torch.cat(commands))
        self.models.codec.set_scale(scale.to(self.device))
        return scale

    def _goal_feature(self, state: Tensor) -> Tensor | None:
        if not self.spec.d_goal_feature:
            return None
        return state[:, list(self.spec.goal_state_idx)]

    def _goal_latent(self, batch: Batch) -> Tensor:
        """The goal the selector sees: ``P_down``'s run-time goal or the milestone frame."""
        models = self.models
        if not self.goal_route:
            z_goal, _ = models.encode(batch.views_goal)
            return z_goal
        projector = models.goal_projector
        if projector is None or batch.views_snap is None or batch.goal_snap is None:
            raise ValueError(
                "Stage 2 on the P_down goal needs batches with snapshots (goal_route=True)"
            )
        z_snap, _ = models.encode(batch.views_snap)
        # As at run time: the snapshot reaches P_down, and the goal the selector, as FP16.
        goal: Tensor = projector(batch.c_text, on_the_bus(z_snap, self.spec), batch.goal_snap)
        return on_the_bus(goal, self.spec)

    def losses(self, batch: Batch, *, generator: torch.Generator | None = None) -> Stage2Terms:
        """The objective on one batch (already on the device), with no side effects."""
        cfg, models = self.cfg, self.models
        stream = self.generator if generator is None else generator
        with torch.no_grad():
            z, _ = models.encode(batch.views)
            z_goal = self._goal_latent(batch)
        logits: Tensor = models.selector(z, z_goal, batch.c_text, self._goal_feature(batch.state))
        common: dict[str, Any] = {
            "z": z,
            "u": batch.u,
            "a_bar": batch.a_bar,
            "state": batch.state,
            "c_text": batch.c_text,
            "generator": stream,
        }
        selector = (
            active_cross_entropy(logits, batch.u, batch.milestone_active)
            if cfg.selector_decisions == "active"
            else F.cross_entropy(logits, batch.u)
        )
        out = {
            "selector": selector,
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
        return Stage2Terms(out, logits)

    def step(self, batch: Batch) -> dict[str, Tensor]:
        """One gradient step. Returns the loss terms and the gradient norm as detached
        scalars on the training device; reading them (``float``) synchronises."""
        self._set_lr()
        terms = self.losses(batch.to(self.device, non_blocking=True))
        norm = self._optimise(terms.losses["total"])
        self.step_index += 1
        return {**{k: v.detach() for k, v in terms.losses.items()}, "grad_norm": norm}

    def validation_metrics(self, data: EpisodeSet) -> set[str]:
        """Names :meth:`validate` reports."""
        del data
        names = {"total", "flow", "selector", "selector_acc"}
        if self.cfg.lambda_swap > 0.0:
            names.add("swap")
        if self.cfg.lambda_fel > 0.0:
            names.add("fel")
        return names

    @torch.no_grad()
    def validate(self, batches: Iterable[Batch]) -> dict[str, float]:
        """Mean loss terms on held-out batches with fixed noise, and the selector's top-1
        accuracy (under ``selector_decisions: active``, on the samples with an active
        milestone); no state of the run changes."""
        generator = self.validation_generator()
        self._modes(training=False)
        sums: dict[str, float] = {}
        hits = samples = count = 0
        try:
            for batch in batches:
                moved = batch.to(self.device)
                terms = self.losses(moved, generator=generator)
                for key, value in terms.losses.items():
                    sums[key] = sums.get(key, 0.0) + float(value)
                correct = terms.logits.argmax(dim=-1) == moved.u
                if self.cfg.selector_decisions == "active":
                    if moved.milestone_active is None:
                        raise ValueError("selector_decisions 'active' needs milestone_active")
                    correct = correct[moved.milestone_active]
                hits += int(correct.sum())
                samples += int(correct.shape[0])
                count += 1
        finally:
            self._modes(training=True)
        out = {k: v / max(count, 1) for k, v in sums.items()}
        out["selector_acc"] = hits / max(samples, 1)
        return out

    def _extra_state(self) -> dict[str, Any]:
        return {"stage1_source": self.stage1_source}

    def _load_extra_state(self, state: dict[str, Any]) -> None:
        self.stage1_source = state.get("stage1_source")
        # A continuation trains this configuration's tail and selector decisions, whatever its
        # models carried.
        self.models.chunk_tail = self.trained_tail()
        self.models.selector_decisions = self.cfg.selector_decisions

    def trained_tail(self) -> ChunkTail:
        """The tail ``L_swap`` penalises under this configuration (the models' record)."""
        return ChunkTail(
            ell_max_us=self.cfg.ell_max_us,
            fade_us=self.cfg.fade_us,
            knot_spacing_us=self.spec.knot_spacing_us,
            lambda_swap=self.cfg.lambda_swap,
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = base_parser("Brain-VPA stage 2: selector and flow-matching solver")
    parser.add_argument("--stage1", type=Path, help="models.pt (or best.pt) written by stage 1")
    args = parser.parse_args(argv)
    cfg: Stage2Config = load_config(Stage2Config, args)
    spec = resolve_spec(cfg.embodiment)
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    state = resolve_resume(args.resume, args.out, Stage2Trainer.kind)
    if state is None and args.stage1 is None and not args.synthetic:
        raise SystemExit("pass --stage1 runs/stage1/models.pt (or --synthetic for a smoke run)")
    if state is not None and args.stage1 is not None:
        print("resuming: E_psi, P_omega and s_Delta come from the training state; --stage1 ignored")
    try:
        trainer = Stage2Trainer(spec, cfg, device, None if state is not None else args.stage1)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    if state is not None:
        resume(trainer, state, args.out)
    source = trainer.select_goal_source()
    data = open_training_data(
        spec,
        args,
        nu=cfg.model.nu,
        optim=cfg.optim,
        synthetic=cfg.synthetic,
        loader=cfg.loader,
        validation=cfg.validation,
        goal_route=trainer.goal_route,
        goal_features=resolve_goal_features(cfg.embodiment),
    )
    if data.val is not None:
        require_metric(cfg.validation.metric, trainer.validation_metrics(data.val.episode_set))
    if cfg.selector_decisions == "active":
        held_out = [] if data.val is None else [data.val.episode_set]
        require_milestone_active([data.train.episode_set, *held_out])
    adopt_renderer(
        trainer.models,
        data.renderer,
        source="the training state being resumed"
        if state is not None
        else "the Stage 1 checkpoint",
    )
    print(
        "selector goal: "
        + (
            "the run-time goal of the frozen P_down (c_text, the latent of each step's "
            "snapshot and its milestone waypoint's goal feature at the snapshot pose)"
            if source == "pdown"
            else "the encoded milestone frame (no P_down in the Stage 1 checkpoint)"
            if cfg.goal_source == "auto"
            else "the encoded milestone frame (goal_source: milestone)"
        )
    )
    if state is not None:
        scale = trainer.models.codec.scale.cpu()
    else:
        scale = trainer.calibrate_innovation_scale(data.train.episode_set)
    dump_config(cfg, args.out / "config.json")
    print(
        f"stage 2: K1 {'on' if cfg.model.k1 else 'off'}, "
        f"K2 scale {[round(float(v), 4) for v in scale]}, tail from knot {trainer.tail_start}, "
        f"device {device}"
    )
    for line in data.lines:
        print(line)
    train_set = data.train.episode_set
    print(
        "selector decisions: "
        + (
            f"active, {train_set.active_steps()} of {len(train_set)} usable steps have an "
            "active milestone (D15)"
            if cfg.selector_decisions == "active"
            else f"all {len(train_set)} usable steps"
        )
    )
    if cfg.lambda_fel > 0.0:
        tagged = sum(
            int(np.count_nonzero(e.shield_active))
            for e in data.train.episode_set.episodes
            if e.shield_active is not None
        )
        print(
            f"K5 on: L_FEL regresses the executed command on {tagged} shield-altered decisions; "
            "on DAgger aggregates that command is the collecting policy's (docs/DECISIONS.md D5)"
        )
    fit(
        trainer,
        data,
        out=args.out,
        optim=cfg.optim,
        validation=cfg.validation,
        loader=cfg.loader,
    )
    print(f"wrote {args.out / 'models.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
