# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Stage 1: train the encoder ``E_psi`` and the ensemble forward model ``P_omega`` (JEPA).

Objective per batch:

    L = lambda_pred * L_pred + lambda_v * v(Z) + lambda_c * c_x(Z)
        + lambda_reg * L_reg (Eq. 30, if task states are present; targets in M3 units;
                              pairs from each sample's own episode, Milestone 13)
        + lambda_aux * L_K4  (shield-geometry heads, if geometry is present)

``L_pred`` regresses every forward head on the stop-gradient latent of the momentum target
encoder at ``t + nu``. The covariance term is the unbiased split-batch estimator by default
(Propositions 6-7); ``vicreg.mode`` selects the queue or the grouped variant. The targets
``mu0 <= L0`` of Eq. (30) are given in the units of M3, ``sqrt(2 d) gamma_bar / r_y`` (running
latent scale over the task-state spread of the data), so that the regulariser shapes the
ratio of latent to task distances without opposing the scale VICReg sets
(``bilipschitz_units: raw`` restores the units of ``z`` and ``y``). Each sample is paired with
a frame of its own episode, near (a few decisions away) or far (anywhere else), encoded by
the online encoder outside the VICReg batch (``bilipschitz_pairs: batch`` restores the
permutation of the batch of Milestones 1-12). Validation reports the M3 stretch of the
encoder on such pairs: ``stretch_local`` (``L_E``), ``stretch_min`` (``mu_E``), their ratio, and
``hover_dstale`` (Eq. 37 between frames of a hovering vehicle).

Launch (after mounting episodes in the format of ``brain_vpa.training.data``)::

    brain-vpa-train-stage1 --config configs/train_stage1.yaml --data /data/brain_vpa/stage1 \\
        --out runs/stage1 --device cuda

It writes ``stage1.pt`` (the complete training state, for ``--resume``), ``models.pt`` (the
checkpoint Stage 2 and the runtime load) and, with held-out episodes, ``best.pt``; see
``brain_vpa.training.common`` for the files of a run directory.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..contracts.packets import InterfaceSpec
from ..models import SubcorticalModels
from .common import (
    Stage1Config,
    TrainerCore,
    adopt_renderer,
    base_parser,
    dump_config,
    fit,
    load_config,
    open_training_data,
    require_metric,
    resolve_resume,
    resolve_spec,
    resume,
)
from .data import Batch, EpisodeSet
from .losses import (
    bilipschitz_loss,
    bilipschitz_pair_loss,
    stretch_metrics,
    task_distance_scale,
)
from .vicreg import LatentQueue, effective_rank, regulariser

__all__ = ["GeometryHead", "Stage1Terms", "Stage1Trainer", "main"]

#: Validation metrics of the M3 stretch on same-episode pairs (Milestone 13).
STRETCH_METRICS = ("stretch_local", "stretch_min", "stretch_ratio", "hover_dstale")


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


@dataclass(frozen=True, slots=True)
class Stage1Terms:
    """Loss terms of one batch, with the latents the step updates its running state from.

    Attributes:
        losses: scalar terms, ``total`` included.
        z: online latents ``(B, d)``; z_target: momentum-target latents at ``t`` ``(B, d)``.
    """

    losses: dict[str, Tensor]
    z: Tensor
    z_target: Tensor
    z_pair: Tensor | None = None


class Stage1Trainer(TrainerCore):
    """One optimisation state of the first stage."""

    kind = "stage1"

    def __init__(self, spec: InterfaceSpec, cfg: Stage1Config, device: torch.device) -> None:
        self.spec, self.cfg = spec, cfg
        self._init_core(cfg.optim, device)
        self.models = SubcorticalModels(spec, cfg.model).to(device).train()
        self.target = copy.deepcopy(self.models.encoder).eval()
        for parameter in self.target.parameters():
            parameter.requires_grad_(False)
        self.geometry = GeometryHead(spec.d_latent, spec.n_sectors).to(device)
        self.queue = (
            LatentQueue(
                cfg.vicreg.queue_batches, cfg.optim.batch_size, spec.d_latent, device=device
            )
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
        # Running latent scale gamma_bar (sets tau*); float64 on the device, so that updating
        # it never waits for the GPU.
        self._scale: Tensor | None = None
        # Task-state spread r_y of the training data (M3 unit of Eq. 30), set by
        # prepare_bilipschitz; a continuation keeps its own.
        self._task_scale: float | None = None

    @property
    def scale_ema(self) -> float | None:
        return None if self._scale is None else float(self._scale)

    @property
    def task_scale(self) -> float | None:
        """``r_y``, the unit of the task-state distance in Eq. (30) (``"scaled"`` units)."""
        return self._task_scale

    def prepare_bilipschitz(self, data: EpisodeSet) -> float | None:
        """M3: measure the task-state spread ``r_y`` on the training episodes, once (a resumed
        run keeps the value it started with). ``None`` if Eq. (30) is not in use or its
        targets are in raw units."""
        cfg = self.cfg
        if cfg.bilipschitz_units != "scaled" or cfg.lambda_reg <= 0.0 or not data.has_task_state:
            return None
        if self._task_scale is None:
            states = [e.task_state for e in data.episodes if e.task_state is not None]
            self._task_scale = task_distance_scale(states)
        return self._task_scale

    def _bilipschitz_units(self, z: Tensor, y: Tensor) -> tuple[Tensor | float, Tensor | float]:
        """``(z_scale, y_scale)`` of :func:`bilipschitz_loss`: the M3 units in scaled units,
        one in raw units."""
        if self.cfg.bilipschitz_units == "raw":
            return 1.0, 1.0
        return self._m3_units(z, y)

    def _m3_units(self, z: Tensor, y: Tensor) -> tuple[Tensor | float, Tensor | float]:
        """``sqrt(2 d) gamma_bar`` and ``r_y``. Before the first step ``gamma_bar`` is the
        batch's own scale; before :meth:`prepare_bilipschitz` has run, ``r_y`` is the batch's
        own spread."""
        latent = z.detach()
        gamma = latent.std(dim=0).mean() if self._scale is None else self._scale.to(latent)
        z_scale = math.sqrt(2.0 * latent.shape[-1]) * gamma.clamp_min(1e-6)
        if self._task_scale is not None:
            return z_scale, self._task_scale
        rows = y.detach()
        spread = rows.var(dim=0, unbiased=False).sum().mul(2.0).sqrt().clamp_min(1e-6)
        return z_scale, spread  # stays on the device: no host sync inside the step

    def losses(
        self,
        batch: Batch,
        *,
        generator: torch.Generator | None = None,
        sample_heads: bool = True,
    ) -> Stage1Terms:
        """The objective on one batch (already on the device), with no side effects.

        Args:
            generator: random stream of the head mask and the regularisers (default: the
                training stream).
            sample_heads: draw the bootstrap mask of the forward heads (training); with
                ``False`` every head is scored (validation).
        """
        cfg = self.cfg
        stream = self.generator if generator is None else generator
        z, _ = self.models.encode(batch.views)
        with torch.no_grad():
            z_now_target, _ = self.target(batch.views)
            z_next_target, _ = self.target(batch.views_next)
        heads = self.models.predict(z, batch.u, batch.a_bar)
        error = (heads - z_next_target[:, None, :]).pow(2).mean(dim=-1)
        if sample_heads:
            keep = torch.rand(heads.shape[:2], generator=stream) < cfg.head_keep
            keep[:, 0] |= ~keep.any(dim=1)  # every sample trains at least one head
            mask = keep.to(heads)
            out = {"pred": (error * mask).sum() / mask.sum()}
        else:
            out = {"pred": error.mean()}
        out["variance"], out["covariance"] = regulariser(
            z, cfg.vicreg, queue=self.queue, generator=stream
        )
        total = (
            cfg.lambda_pred * out["pred"]
            + cfg.vicreg.lambda_v * out["variance"]
            + cfg.vicreg.lambda_c * out["covariance"]
        )
        z_pair: Tensor | None = None
        if batch.task_state is not None and cfg.lambda_reg > 0.0:
            z_scale, y_scale = self._bilipschitz_units(z, batch.task_state)
            if cfg.bilipschitz_pairs == "episode":
                if batch.views_pair is None or batch.task_state_pair is None:
                    raise ValueError(
                        "bilipschitz_pairs 'episode' needs batches with Eq. (30) partners: "
                        "draw them with pairs=cfg.training_pairs()"
                    )
                # Partners from the samples' own episodes, through the online encoder and
                # outside the batch that VICReg sees.
                z_pair, _ = self.models.encode(batch.views_pair)
                out["bilipschitz"] = bilipschitz_pair_loss(
                    z,
                    z_pair,
                    batch.task_state,
                    batch.task_state_pair,
                    mu0=cfg.mu0,
                    l0=cfg.l0,
                    nuisance_scale=cfg.nuisance_scale,
                    z_scale=z_scale,
                    y_scale=y_scale,
                )
            else:
                out["bilipschitz"] = bilipschitz_loss(
                    z,
                    batch.task_state,
                    mu0=cfg.mu0,
                    l0=cfg.l0,
                    nuisance_scale=cfg.nuisance_scale,
                    generator=stream,
                    z_scale=z_scale,
                    y_scale=y_scale,
                )
            total = total + cfg.lambda_reg * out["bilipschitz"]
        if batch.geometry is not None and cfg.lambda_aux > 0.0:
            out["geometry"] = F.smooth_l1_loss(self.geometry(z), batch.geometry)
            total = total + cfg.lambda_aux * out["geometry"]
        out["total"] = total
        return Stage1Terms(out, z, z_now_target, z_pair)

    @torch.no_grad()
    def _update_target(self) -> None:
        momentum = self.cfg.ema
        online = dict(self.models.encoder.named_parameters())
        for name, parameter in self.target.named_parameters():
            parameter.mul_(momentum).add_(online[name].detach(), alpha=1.0 - momentum)

    @torch.no_grad()
    def _update_scale(self, z: Tensor) -> None:
        scale = z.detach().std(dim=0).mean().double()
        self._scale = scale if self._scale is None else 0.99 * self._scale + 0.01 * scale

    def step(self, batch: Batch) -> dict[str, Tensor]:
        """One gradient step. Returns the loss terms and the gradient norm as detached
        scalars on the training device; reading them (``float``) synchronises."""
        self._set_lr()
        terms = self.losses(batch.to(self.device, non_blocking=True))
        norm = self._optimise(terms.losses["total"])
        self._update_target()
        if self.queue is not None:
            self.queue.push(terms.z_target)
        self._update_scale(terms.z)
        self.step_index += 1
        return {**{k: v.detach() for k, v in terms.losses.items()}, "grad_norm": norm}

    def validation_metrics(self, data: EpisodeSet) -> set[str]:
        """Names :meth:`validate` reports on ``data``."""
        names = {"total", "pred", "variance", "covariance", "rank", "scale_mean", "scale_min"}
        if data.has_task_state and self.cfg.lambda_reg > 0.0:
            names |= {"bilipschitz", *STRETCH_METRICS}
        if data.has_geometry and self.cfg.lambda_aux > 0.0:
            names.add("geometry")
        return names

    @torch.no_grad()
    def validate(self, batches: Iterable[Batch]) -> dict[str, float]:
        """Mean loss terms on held-out batches (every head scored, fixed noise, no update of
        the queue, the EMA target or the latent scale), plus the effective rank and the
        per-dimension scale of the held-out latents (ROADMAP step 2), and the M3 stretch on
        the batches' same-episode pairs (:func:`~brain_vpa.training.losses.stretch_metrics`)."""
        generator = self.validation_generator()
        self.models.eval()
        self.geometry.eval()
        sums: dict[str, float] = {}
        latents: list[Tensor] = []
        pairs: list[Tensor] = []
        count = 0
        try:
            for batch in batches:
                moved = batch.to(self.device)
                terms = self.losses(moved, generator=generator, sample_heads=False)
                for key, value in terms.losses.items():
                    sums[key] = sums.get(key, 0.0) + float(value)
                latents.append(terms.z.float())
                if moved.views_pair is not None and self.cfg.lambda_reg > 0.0:
                    pairs.append(self._pair_distances(moved, terms))
                count += 1
        finally:
            self.models.train()
            self.geometry.train()
        out = {k: v / max(count, 1) for k, v in sums.items()}
        z = torch.cat(latents)
        spread = z.std(dim=0)
        out["rank"] = effective_rank(z)
        out["scale_mean"], out["scale_min"] = float(spread.mean()), float(spread.min())
        if pairs:
            rows = torch.cat(pairs).cpu().numpy()
            stretch = stretch_metrics(
                rows[:, 0],
                rows[:, 1],
                rows[:, 2],
                rows[:, 3] > 0.5,
                nuisance_scale=self.cfg.nuisance_scale,
            )
            # Only estimates with pairs behind them (synthetic data has no hovering pairs).
            out.update({n: stretch[n] for n in STRETCH_METRICS if math.isfinite(stretch[n])})
        return out

    def _pair_distances(self, batch: Batch, terms: Stage1Terms) -> Tensor:
        """Per pair ``(dz, dy_raw, dy, near)``, distances in M3 units (``dz`` is ``D_stale`` of
        Eq. 37), for the stretch metrics; partners not encoded by the loss are encoded here."""
        assert batch.views_pair is not None and batch.task_state is not None
        assert batch.task_state_pair is not None and batch.pair_near is not None
        z_pair = terms.z_pair
        if z_pair is None:
            z_pair, _ = self.models.encode(batch.views_pair)
        z_scale, y_scale = self._m3_units(terms.z, batch.task_state)
        dz = torch.linalg.vector_norm(terms.z - z_pair, dim=-1) / z_scale
        dy_raw = torch.linalg.vector_norm(batch.task_state - batch.task_state_pair, dim=-1)
        dy = dy_raw / y_scale
        near = batch.pair_near.to(dz)
        return torch.stack([dz.float(), dy_raw.float(), dy.float(), near.float()], dim=1)

    def deployable(self) -> SubcorticalModels:
        if self._scale is not None:  # the running latent scale gamma_bar sets tau*
            self.models.latent_scale.fill_(float(self._scale))
        return self.models

    def _extra_state(self) -> dict[str, Any]:
        return {
            "target_encoder": self.target.state_dict(),
            "geometry_head": self.geometry.state_dict(),
            "queue": None if self.queue is None else self.queue.state_dict(),
            "scale_ema": self.scale_ema,
            "task_scale": self._task_scale,
        }

    def _load_extra_state(self, state: dict[str, Any]) -> None:
        self.target.load_state_dict(state["target_encoder"])
        self.geometry.load_state_dict(state["geometry_head"])
        if (state["queue"] is None) != (self.queue is None):
            raise ValueError("the state and this configuration disagree on vicreg.mode 'queue'")
        if self.queue is not None:
            self.queue.load_state_dict(state["queue"])
        scale = state["scale_ema"]
        self._scale = (
            None
            if scale is None
            else torch.tensor(float(scale), dtype=torch.float64, device=self.device)
        )
        task_scale = state.get("task_scale")  # absent in states written before M3 units
        self._task_scale = None if task_scale is None else float(task_scale)


def main(argv: Sequence[str] | None = None) -> int:
    args = base_parser("Brain-VPA stage 1: encoder and forward JEPA").parse_args(argv)
    cfg: Stage1Config = load_config(Stage1Config, args)
    spec = resolve_spec(cfg.embodiment)
    device = torch.device(args.device)
    data = open_training_data(
        spec,
        args,
        nu=cfg.model.nu,
        optim=cfg.optim,
        synthetic=cfg.synthetic,
        loader=cfg.loader,
        validation=cfg.validation,
        train_pairs=cfg.training_pairs(),
        val_pairs=cfg.validation_pairs(),
    )
    trainer = Stage1Trainer(spec, cfg, device)
    if data.val is not None:
        require_metric(cfg.validation.metric, trainer.validation_metrics(data.val.episode_set))
    args.out.mkdir(parents=True, exist_ok=True)
    state = resolve_resume(args.resume, args.out, trainer.kind)
    if state is not None:
        resume(trainer, state, args.out)
    adopt_renderer(trainer.models, data.renderer, source="the training state being resumed")
    task_scale = trainer.prepare_bilipschitz(data.train.episode_set)
    dump_config(cfg, args.out / "config.json")
    floor_note = "split-batch estimator" if cfg.vicreg.mode == "split" else cfg.vicreg.mode
    print(
        f"stage 1: batch {cfg.optim.batch_size}, d = {spec.d_latent}, covariance term: "
        f"{floor_note}, device {device}"
    )
    if task_scale is not None:
        print(
            f"bi-Lipschitz targets in M3 units: mu0 {cfg.mu0}, L0 {cfg.l0} times "
            f"sqrt(2 d) gamma_bar / r_y, r_y = {task_scale:.4g}"
        )
    if cfg.training_pairs() is not None:
        print(
            f"Eq. (30) pairs from each sample's own episode: near (within "
            f"{cfg.pairs.near_steps} decisions) with probability {cfg.pairs.near_probability}, "
            "else far"
        )
    elif cfg.lambda_reg > 0.0:
        print("Eq. (30) pairs: a permutation of the batch (bilipschitz_pairs: batch)")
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
    print(f"wrote {args.out / 'models.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
