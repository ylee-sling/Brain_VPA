# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Shared pieces of the two training stages: configuration, data, schedule, checkpoints,
resume and the training loop.

Files of a run directory (``--out``)::

    config.json              the resolved configuration
    train.jsonl              one JSON line per logged step; validation lines carry val_*
    models.pt                deployable weights of the latest save (runtime, next stage)
    stage1.pt | stage2.pt    complete training state of the latest save (``--resume``)
    checkpoints/stageN-*.pt  the same at every save, the last ``keep_checkpoints`` kept
    best.pt, best.json       deployable weights at the best validation metric so far

A resumed run continues the exact sequence of the interrupted one: batch ``k`` depends on
the data and ``k`` only (``loader``), and the state holds the optimiser, the step, every
random stream and the stage's own state (EMA target, VICReg queue, latent-scale EMA). On
the CPU the continuation is bit-identical; on CUDA it is up to the nondeterminism of the
kernels.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from ..config import from_mapping, load_yaml, to_mapping
from ..contracts.packets import InterfaceSpec, quadrotor_px4_sitl_spec
from ..embodiments.quadrotor import planar_goal_features
from ..embodiments.rendering import require_renderer
from ..models import SELECTOR_DECISIONS, TINY_MODEL, ModelConfig, SubcorticalModels
from ..torch_utils import backward
from .data import Batch, GoalFeatures, PairSampling, dataset_renderer, synthetic_episodes
from .loader import (
    TRAIN_STREAM,
    VALIDATION_NOISE,
    VALIDATION_STREAM,
    CachedSource,
    EpisodeSource,
    MemorySource,
    StepBatches,
    batch_loader,
    split_names,
)
from .shards import ShardCache, default_cache_dir
from .vicreg import VicRegConfig

__all__ = [
    "MAXIMISED",
    "RESUME_AUTO",
    "LoaderConfig",
    "OptimConfig",
    "PdownConfig",
    "Stage1Config",
    "Stage2Config",
    "SyntheticConfig",
    "TrainerCore",
    "TrainingData",
    "ValidationConfig",
    "adopt_renderer",
    "base_parser",
    "cosine_lr",
    "data_renderer",
    "fit",
    "load_config",
    "open_training_data",
    "resolve_goal_features",
    "resolve_resume",
    "resolve_spec",
    "resume",
    "save_models",
    "to_device",
    "trim_log",
    "write_log",
]

STATE_VERSION = 1
RESUME_AUTO = "auto"
# Validation metrics where higher is better.
MAXIMISED = frozenset({"rank", "selector_acc", "stretch_min"})


@dataclass(frozen=True, slots=True, kw_only=True)
class OptimConfig:
    """Optimisation settings shared by both stages.

    Attributes:
        lr, weight_decay: AdamW settings.
        batch_size: mini-batch size ``B``.
        max_steps: gradient steps.
        warmup_steps: linear warm-up before the cosine decay to ``0.1 lr``.
        grad_clip: gradient-norm clip (``0`` disables it).
        log_every, save_every: logging and checkpoint periods [steps].
        keep_checkpoints: periodic training states kept under ``checkpoints/`` (``0``: all).
        seed: seed of every random stream of the run (non-negative).
    """

    lr: float = 3.0e-4
    weight_decay: float = 0.05
    batch_size: int = 64
    max_steps: int = 100_000
    warmup_steps: int = 1_000
    grad_clip: float = 1.0
    log_every: int = 50
    save_every: int = 5_000
    keep_checkpoints: int = 3
    seed: int = 0

    def __post_init__(self) -> None:
        if self.seed < 0 or self.keep_checkpoints < 0:
            raise ValueError("seed and keep_checkpoints must be non-negative")
        if min(self.batch_size, self.log_every, self.save_every) < 1:
            raise ValueError("batch_size, log_every and save_every must be positive")


@dataclass(frozen=True, slots=True, kw_only=True)
class SyntheticConfig:
    """Size of the synthetic data set used with ``--synthetic``."""

    n_episodes: int = 4
    length: int = 48


@dataclass(frozen=True, slots=True, kw_only=True)
class LoaderConfig:
    """Data loading.

    Attributes:
        num_workers: processes that assemble batches; ``None`` picks 0 on the CPU and
            ``min(8, cores - 1)`` on CUDA.
        prefetch_factor: batches in flight per worker.
        pin_memory: page-locked batches for asynchronous host-to-device copies; ``None``
            enables them on CUDA (never on the CPU).
        cache_dir: memory-mapped cache of ``--data``; ``None`` is ``<data>/.brain_vpa_cache``.
        start_method: how workers start: ``forkserver`` (default; ``spawn`` where it does not
            exist) or ``spawn``. ``fork`` is accepted but copies the trainer's threads and
            any CUDA context into the workers.
    """

    num_workers: int | None = None
    prefetch_factor: int = 4
    pin_memory: bool | None = None
    cache_dir: str | None = None
    start_method: str = "forkserver"

    def __post_init__(self) -> None:
        if (self.num_workers is not None and self.num_workers < 0) or self.prefetch_factor < 1:
            raise ValueError("need num_workers >= 0 and prefetch_factor >= 1")
        if self.start_method not in ("forkserver", "spawn", "fork"):
            raise ValueError("start_method must be 'forkserver', 'spawn' or 'fork'")

    def workers(self, device: torch.device) -> int:
        if self.num_workers is not None:
            return self.num_workers
        return 0 if device.type != "cuda" else max(1, min(8, (os.cpu_count() or 2) - 1))

    def pinned(self, device: torch.device) -> bool:
        return device.type == "cuda" and self.pin_memory is not False


@dataclass(frozen=True, slots=True, kw_only=True)
class ValidationConfig:
    """Held-out validation during training.

    Attributes:
        fraction: share of the episodes held out, chosen by a hash of the file name, so the
            split is fixed as the data set grows; ``0`` disables validation unless
            ``--val-data`` names a held-out directory.
        every: steps between validation passes (there is always one at the last step).
        batches: fixed validation batches per pass; 40 x 64 = 2560 >= 10 d latents for the
            effective rank.
        metric: validation metric that selects ``best.pt``; ``rank`` and ``selector_acc`` are
            maximised, every other metric minimised.
    """

    fraction: float = 0.05
    every: int = 1_000
    batches: int = 40
    metric: str = "total"

    def __post_init__(self) -> None:
        if not 0.0 <= self.fraction < 1.0 or self.every < 1 or self.batches < 1:
            raise ValueError("need 0 <= fraction < 1, every >= 1 and batches >= 1")


@dataclass(frozen=True, slots=True, kw_only=True)
class Stage1Config:
    """First stage: encoder ``E_psi`` and forward model ``P_omega`` (JEPA).

    Attributes:
        embodiment: interface preset.
        ema: momentum of the target encoder.
        head_keep: probability that a forward head sees a sample (bootstrap diversity).
        lambda_pred: weight of the latent prediction loss.
        lambda_reg, mu0, l0, nuisance_scale: bi-Lipschitz regulariser of Eq. (30); used only
            when the data carries simulator task states.
        bilipschitz_pairs: the pairs of Eq. (30). ``"episode"`` (default since Milestone 13):
            each sample with a partner frame from its own episode (:attr:`pairs`), encoded
            outside the VICReg batch. ``"batch"``: a random permutation of the batch, mostly
            pairs across worlds (Milestones 1-12; the control arm).
        pairs: near and far partners for ``"episode"``. Validation draws them in both modes,
            for the M3 stretch metrics.
        bilipschitz_units: units of ``mu0`` and ``l0``. ``"scaled"`` (default): the M3 ratio
            ``sqrt(2 d) gamma_bar / r_y``, with the running latent scale ``gamma_bar`` and
            the task-state spread ``r_y`` of the training data (``sqrt(2 tr Cov(y))``), so the
            targets follow the spread VICReg gives the latents instead of fighting it; the
            term is reported in units of ``(sqrt(2 d) gamma_bar)^2``. ``"raw"``: the units of
            ``z`` and ``y``, as before (the fixed ``l0 = 4`` then conflicts with ``v(Z) = 0``
            whenever ``4 r_y < sqrt(2 d) gamma``).
        lambda_aux: weight of the K4 auxiliary heads; used only when the data carries shield
            geometry.
    """

    embodiment: str = "quadrotor_px4_sitl"
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    vicreg: VicRegConfig = field(default_factory=VicRegConfig)
    synthetic: SyntheticConfig = field(default_factory=SyntheticConfig)
    loader: LoaderConfig = field(default_factory=LoaderConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    ema: float = 0.996
    head_keep: float = 0.8
    lambda_pred: float = 1.0
    lambda_reg: float = 0.1
    mu0: float = 0.5
    l0: float = 4.0
    nuisance_scale: float = 0.05
    bilipschitz_units: str = "scaled"
    bilipschitz_pairs: str = "episode"
    pairs: PairSampling = field(default_factory=PairSampling)
    lambda_aux: float = 0.5

    def __post_init__(self) -> None:
        if self.bilipschitz_units not in ("scaled", "raw"):
            raise ValueError("bilipschitz_units must be 'scaled' or 'raw'")
        if self.bilipschitz_pairs not in ("episode", "batch"):
            raise ValueError("bilipschitz_pairs must be 'episode' or 'batch'")
        if not 0.0 <= self.mu0 <= self.l0:
            raise ValueError("need 0 <= mu0 <= l0")

    def training_pairs(self) -> PairSampling | None:
        """Partners the training batches carry: in ``"episode"`` mode with Eq. (30) on."""
        on = self.bilipschitz_pairs == "episode" and self.lambda_reg > 0.0
        return self.pairs if on else None

    def validation_pairs(self) -> PairSampling | None:
        """Partners of the validation batches: in both modes, for the M3 stretch metrics."""
        return self.pairs if self.lambda_reg > 0.0 else None


@dataclass(frozen=True, slots=True, kw_only=True)
class Stage2Config:
    """Second stage: selector ``pi_phi^h`` and solver ``v_theta`` on frozen ``E_psi``, ``P_omega``.

    Attributes:
        euler_steps: ``K`` of the Euler map used by ``L_swap`` and ``L_FEL``.
        lambda_sel: weight of the selector cross-entropy.
        lambda_swap: weight of ``L_swap`` (Eq. 33, remedy K3).
        lambda_fel, fel_knots: weight and number of knots ``h`` of ``L_FEL`` (Eq. 34, K5).
            K5 is an A7 ablation arm, off by default (``0``): Eq. (34) regresses the
            executed command, which on aggregated DAgger data is the collecting policy's
            (docs/DECISIONS.md D5). The arms that keep K5 set ``0.05`` (T5).
        fade_us, ell_max_us: cross-fade window and largest chunk age, which place ``T_tail``:
            the stack's (``ChunkConfig``; 60 ms from Milestone 15, J25, so the tail starts at
            knot 3; runs 1-5 trained at 45 ms, knot 2). Checkpoints record the tail, and a
            stack refuses one whose tail starts after its own (D9).
        scale_batches: batches used to estimate the innovation scale ``s_Delta`` (K2).
        goal_source: the goal latent the selector is trained on. ``"pdown"``: the goal the
            runtime composes, ``P_down(c_text, goal feature at the snapshot, z_snap)``, with
            the frozen ``P_down`` the Stage 1 checkpoint carries (``brain-vpa-train-pdown``);
            ``"milestone"``: the encoded milestone frame (hindsight, Milestones 1-12);
            ``"auto"``: ``pdown`` when the checkpoint carries a ``P_down``, else ``milestone``.
        selector_decisions: the decisions the selector cross-entropy is trained and validated
            on. ``"active"`` (the default since J42; run 6): those with an active milestone
            (``Episode.milestone_active``), so the hold that DAgger gives a decision without
            one, which the runtime holds itself, is no target (D15, J38-J39). ``"all"``: every
            sampled decision (runs 1-5), also for episodes that carry neither the flag nor
            ``x_hold``, which ``"active"`` refuses. The solver's losses are the same either way.
    """

    embodiment: str = "quadrotor_px4_sitl"
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    synthetic: SyntheticConfig = field(default_factory=SyntheticConfig)
    loader: LoaderConfig = field(default_factory=LoaderConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    euler_steps: int = 2
    lambda_sel: float = 1.0
    lambda_swap: float = 0.1
    lambda_fel: float = 0.0
    fel_knots: int = 3
    fade_us: int = 10_000
    ell_max_us: int = 60_000
    scale_batches: int = 8
    goal_source: str = "auto"
    selector_decisions: str = "active"

    def __post_init__(self) -> None:
        if self.goal_source not in ("auto", "pdown", "milestone"):
            raise ValueError("goal_source must be 'auto', 'pdown' or 'milestone'")
        if self.selector_decisions not in SELECTOR_DECISIONS:
            raise ValueError("selector_decisions must be 'all' or 'active'")


@dataclass(frozen=True, slots=True, kw_only=True)
class PdownConfig:
    """Goal projector ``P_down`` on frozen Stage 1 latents (Milestone 13).

    Attributes:
        hidden: width of ``P_down``'s hidden layer.
        reach_m: a milestone segment counts as reached when its hindsight milestone frame lies
            within this horizontal distance of the waypoint [m]; only steps of reached
            segments are trained on (G1: successful episodes).
    """

    embodiment: str = "quadrotor_px4_sitl"
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimConfig = field(
        default_factory=lambda: OptimConfig(
            lr=1.0e-3, max_steps=20_000, warmup_steps=500, save_every=2_000
        )
    )
    synthetic: SyntheticConfig = field(default_factory=SyntheticConfig)
    loader: LoaderConfig = field(default_factory=LoaderConfig)
    validation: ValidationConfig = field(
        default_factory=lambda: ValidationConfig(every=500, metric="pdown")
    )
    hidden: int = 512
    reach_m: float = 0.5

    def __post_init__(self) -> None:
        if self.hidden < 1 or self.reach_m <= 0.0:
            raise ValueError("need hidden >= 1 and reach_m > 0")


def resolve_goal_features(embodiment: str) -> GoalFeatures:
    """The vectorised goal feature of an embodiment preset (run-time goal routes)."""
    resolve_spec(embodiment)
    return planar_goal_features


def resolve_spec(embodiment: str) -> InterfaceSpec:
    if embodiment != "quadrotor_px4_sitl":
        raise ValueError(f"unknown embodiment preset {embodiment!r}")
    return quadrotor_px4_sitl_spec()


def base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, help="YAML file with overrides of the defaults")
    parser.add_argument("--data", type=Path, help="directory of .npz episodes (see training.data)")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--synthetic", action="store_true", help="train on random synthetic data")
    parser.add_argument("--max-steps", type=int, help="override optim.max_steps")
    parser.add_argument("--batch-size", type=int, help="override optim.batch_size")
    parser.add_argument("--device", default="cpu", help="torch device, e.g. cuda or cpu")
    parser.add_argument("--tiny", action="store_true", help="tiny model, for smoke tests")
    parser.add_argument(
        "--val-data", type=Path, help="held-out episodes (default: a hash split of --data)"
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        help="memory-mapped cache of --data (default DATA/.brain_vpa_cache)",
    )
    parser.add_argument("--num-workers", type=int, help="override loader.num_workers")
    parser.add_argument(
        "--resume",
        metavar="PATH|auto",
        help="continue from a training state: a stageN.pt file, a run directory, or 'auto' "
        "(OUT/stageN.pt when it exists, else a fresh start)",
    )
    return parser


def load_config(cls: type[Any], args: argparse.Namespace) -> Any:
    """Defaults, then the YAML file, then command-line overrides."""
    data: dict[str, Any] = load_yaml(args.config) if args.config is not None else {}
    optim = dict(data.get("optim", {}))
    if args.max_steps is not None:
        optim["max_steps"] = args.max_steps
    if args.batch_size is not None:
        optim["batch_size"] = args.batch_size
    if optim:
        data["optim"] = optim
    if getattr(args, "num_workers", None) is not None:
        data["loader"] = {**dict(data.get("loader", {})), "num_workers": args.num_workers}
    if args.tiny:
        data["model"] = {**dict(data.get("model", {})), **TINY_MODEL}
    return from_mapping(cls, data)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class TrainingData:
    """Training batches and, if any episodes are held out, the validation batches."""

    train: StepBatches
    val: StepBatches | None
    lines: list[str]  # what was opened, for the console
    renderer: int | None = None  # renderer of the frames (None: not recorded, e.g. synthetic)


def data_renderer(*directories: Path | None) -> int | None:
    """The renderer of the shards under ``directories`` (their JSON sidecars), one for all."""
    paths = [p for d in directories if d is not None for p in sorted(Path(d).glob("*.npz"))]
    try:
        return dataset_renderer(paths)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None


def adopt_renderer(models: SubcorticalModels, renderer: int | None, *, source: str) -> None:
    """Record the renderer of the training frames on ``models``, after refusing weights
    (``source``: a training state or a Stage 1 checkpoint) trained on another renderer's.
    Without a recorded renderer (synthetic data) the models keep theirs."""
    if renderer is None:
        return
    try:
        require_renderer(
            models.renderer,
            renderer,
            source=source,
            remedy="train on frames of one renderer (start a new run directory for new imagery)",
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    models.renderer = renderer


def _cached(
    directory: Path, cache_dir: Path | None, spec: InterfaceSpec, log: Callable[[str], None]
) -> CachedSource:
    cache = ShardCache(cache_dir if cache_dir is not None else default_cache_dir(directory))
    started = time.monotonic()
    cache.sync(directory, spec, progress=log)
    log(
        f"data {directory}: {len(cache.names)} episodes, {cache.frames} decisions, cache "
        f"{cache.root} ({cache.nbytes / 2**30:.2f} GiB, synced in {time.monotonic() - started:.1f} s)"
    )
    return CachedSource(cache)


def open_training_data(
    spec: InterfaceSpec,
    args: argparse.Namespace,
    *,
    nu: int,
    optim: OptimConfig,
    synthetic: SyntheticConfig,
    loader: LoaderConfig,
    validation: ValidationConfig,
    log: Callable[[str], None] = print,
    train_pairs: PairSampling | None = None,
    val_pairs: PairSampling | None = None,
    goal_route: bool = False,
    later_goal: bool = False,
    goal_features: GoalFeatures | None = None,
) -> TrainingData:
    """Open ``--data`` (through its memory-mapped cache) or synthetic episodes, and split
    off the validation episodes (``--val-data``, else a hash split by file name).
    ``train_pairs`` and ``val_pairs`` add Eq. (30) partners to the training and validation
    batches, ``goal_route`` the snapshot frames and goal features of the run-time goal, and
    ``later_goal`` ``P_down``'s triples; ``goal_features`` is the embodiment's vectorised goal
    feature (:func:`resolve_goal_features`), which both need for recorded poses."""
    source: EpisodeSource
    held_out: EpisodeSource | None = None
    renderer: int | None = None
    if args.synthetic:
        episodes = synthetic_episodes(
            spec, n_episodes=synthetic.n_episodes, length=synthetic.length, seed=optim.seed
        )
        source = MemorySource(episodes, [f"synthetic-{i:06d}" for i in range(len(episodes))])
    elif args.data is not None:
        cache_arg = getattr(args, "cache_dir", None)
        cache_dir = cache_arg if cache_arg is not None else loader.cache_dir
        source = _cached(args.data, None if cache_dir is None else Path(cache_dir), spec, log)
        if getattr(args, "val_data", None) is not None:
            held_out = _cached(args.val_data, None, spec, log)
        renderer = data_renderer(Path(args.data), getattr(args, "val_data", None))
    else:
        raise SystemExit("pass --data DIR (mounted episodes) or --synthetic")
    if held_out is None:
        train_names, val_names = split_names(source.names, validation.fraction)
        if val_names:
            held_out = source.subset(val_names)
            source = source.subset(train_names)

    def batches(episodes: EpisodeSource, stream: int, pairs: PairSampling | None) -> StepBatches:
        return StepBatches(
            episodes,
            spec,
            nu=nu,
            batch_size=optim.batch_size,
            seed=optim.seed,
            stream=stream,
            pairs=pairs,
            goal_route=goal_route,
            later_goal=later_goal,
            goal_features=goal_features,
        )

    train = batches(source, TRAIN_STREAM, train_pairs)
    lines = [
        f"train: {source.describe()}, {train.usable_steps} usable steps, frames of "
        + ("no recorded renderer" if renderer is None else f"renderer {renderer}")
    ]
    val = None
    if held_out is not None:
        val = batches(held_out, VALIDATION_STREAM, val_pairs)
        lines.append(f"validation: {held_out.describe()}, {val.usable_steps} usable steps")
    else:
        lines.append("validation: off (no held-out episodes)")
    return TrainingData(train=train, val=val, lines=lines, renderer=renderer)


# ---------------------------------------------------------------------------
# Schedule, logging, files
# ---------------------------------------------------------------------------
def cosine_lr(step: int, cfg: OptimConfig) -> float:
    """Learning rate at ``step``: linear warm-up, then cosine decay to ``0.1 lr``."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    span = max(cfg.max_steps - cfg.warmup_steps, 1)
    progress = min((step - cfg.warmup_steps) / span, 1.0)
    return cfg.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def to_device(batch: Batch, device: torch.device) -> Batch:
    """``batch.to(device)``: moves every tensor and normalises ``uint8`` views there."""
    return batch.to(device)


def atomic_save(payload: Any, path: Path) -> None:
    """``torch.save`` through a temporary file, so a crash never leaves a torn file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def deployable_payload(models: SubcorticalModels) -> dict[str, Any]:
    cpu = {k: (v.cpu() if isinstance(v, Tensor) else v) for k, v in models.state_dict().items()}
    return {**models.checkpoint(), "state": cpu}


def save_models(models: SubcorticalModels, path: Path) -> None:
    """Write the deployable checkpoint read by the runtime (``StackConfig.checkpoint``)."""
    atomic_save(deployable_payload(models), path)


def write_log(path: Path, record: dict[str, Any]) -> None:
    """Append one JSON line to the training log."""
    record = {"wall_time": round(time.time(), 3), **record}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def trim_log(path: Path, step: int) -> int:
    """Drop the lines of steps ``>= step`` (logged after the state a run resumes from, and
    about to be logged again); returns how many were dropped."""
    if not path.exists():
        return 0
    kept, dropped = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if isinstance(record.get("step"), int) and record["step"] >= step:
            dropped += 1
        else:
            kept.append(line)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text("".join(f"{line}\n" for line in kept), encoding="utf-8")
    temporary.replace(path)
    return dropped


def grad_norm_clip(parameters: list[nn.Parameter], limit: float) -> Tensor:
    """Clip the global gradient norm and return its value before clipping, as a tensor on
    the training device (reading it synchronises, so the loop reads it on logging steps)."""
    if limit <= 0.0:
        squares = [p.grad.pow(2).sum().double() for p in parameters if p.grad is not None]
        if not squares:
            return torch.zeros((), dtype=torch.float64)
        total = squares[0]
        for square in squares[1:]:
            total = total + square
        return total.sqrt()
    return torch.nn.utils.clip_grad_norm_(parameters, limit).detach()


def seed_everything(seed: int) -> tuple[np.random.Generator, torch.Generator]:
    torch.manual_seed(seed)
    return np.random.default_rng(seed), torch.Generator().manual_seed(seed)


def dump_config(cfg: Any, path: Path) -> None:
    path.write_text(json.dumps(to_mapping(cfg), indent=2) + "\n", encoding="utf-8")


def _flat(mapping: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in mapping.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            out.update(_flat(value, path))
        else:
            out[path] = value
    return out


# ---------------------------------------------------------------------------
# Trainer core: state, resume, best checkpoint
# ---------------------------------------------------------------------------
class TrainerCore:
    """What both stages share: the step counter, the random streams, the optimiser, the
    complete training state (save, resume) and the best validation record.

    A stage sets ``kind``, ``cfg``, ``models``, ``parameters`` and ``optimiser`` and
    implements ``step`` and ``validate``; ``_extra_state`` / ``_load_extra_state`` carry
    whatever else its continuation needs.
    """

    kind: str = ""
    #: The stage trains the solver, so a continuation must keep its routing (K1, K2).
    trains_solver: bool = False
    cfg: Any
    models: SubcorticalModels
    parameters: list[nn.Parameter]
    optimiser: torch.optim.Optimizer

    def _init_core(self, optim: OptimConfig, device: torch.device) -> None:
        self.device = device
        self.rng, self.generator = seed_everything(optim.seed)
        self.step_index = 0
        self.best: dict[str, Any] | None = None

    # -- stage hooks ------------------------------------------------------------
    def step(self, batch: Batch) -> dict[str, Tensor]:
        raise NotImplementedError

    def validate(self, batches: Iterable[Batch]) -> dict[str, float]:
        raise NotImplementedError

    def deployable(self) -> SubcorticalModels:
        """The models as the runtime and the next stage load them."""
        return self.models

    def _extra_state(self) -> dict[str, Any]:
        return {}

    def _load_extra_state(self, state: dict[str, Any]) -> None:
        del state

    # -- shared step pieces ---------------------------------------------------------
    def _set_lr(self) -> None:
        for group in self.optimiser.param_groups:
            group["lr"] = cosine_lr(self.step_index, self.cfg.optim)

    def _optimise(self, total: Tensor) -> Tensor:
        """Zero, backpropagate, clip and step; returns the gradient norm before clipping."""
        self.optimiser.zero_grad(set_to_none=True)
        backward(total)
        norm = grad_norm_clip(self.parameters, self.cfg.optim.grad_clip)
        self.optimiser.step()
        return norm

    def validation_generator(self) -> torch.Generator:
        """The same noise on every validation pass, independent of the training streams."""
        seed = int(
            np.random.SeedSequence([self.cfg.optim.seed, VALIDATION_NOISE]).generate_state(1)[0]
        )
        return torch.Generator().manual_seed(seed)

    # -- state ------------------------------------------------------------------
    def _rng_state(self) -> dict[str, Any]:
        return {
            "generator": self.generator.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "numpy": json.dumps(self.rng.bit_generator.state),
        }

    def _load_rng_state(self, state: dict[str, Any]) -> None:
        self.generator.set_state(state["generator"])
        torch.set_rng_state(state["torch"])
        if state["cuda"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda"])
        self.rng.bit_generator.state = json.loads(state["numpy"])

    def training_state(self) -> dict[str, Any]:
        """Everything a continuation needs (loadable with ``weights_only=True``)."""
        return {
            "kind": f"brain_vpa.{self.kind}",
            "version": STATE_VERSION,
            "step": self.step_index,
            "config": to_mapping(self.cfg),
            "models": deployable_payload(self.deployable()),
            "optimiser": self.optimiser.state_dict(),
            "rng": self._rng_state(),
            "best": self.best,
            **self._extra_state(),
        }

    def load_training_state(self, state: dict[str, Any]) -> None:
        if state.get("kind") != f"brain_vpa.{self.kind}":
            raise ValueError(f"not a {self.kind} training state: kind {state.get('kind')!r}")
        if state.get("version") != STATE_VERSION:
            raise ValueError(f"unsupported training-state version {state.get('version')!r}")
        self.models.load_checkpoint(state["models"], check_routing=self.trains_solver)
        self.optimiser.load_state_dict(state["optimiser"])
        self.step_index = int(state["step"])
        self._load_rng_state(state["rng"])
        self.best = state["best"]
        self._load_extra_state(state)

    def save(self, out: Path, *, keep: int = 0) -> Path:
        """Write ``models.pt``, the training state ``<kind>.pt`` and its periodic copy under
        ``checkpoints/`` (keeping the last ``keep``, or all with ``0``); returns the state."""
        out.mkdir(parents=True, exist_ok=True)
        state = self.training_state()
        path = out / f"{self.kind}.pt"
        atomic_save(state, path)
        atomic_save(state["models"], out / "models.pt")
        snapshot = out / "checkpoints" / f"{self.kind}-{self.step_index:08d}.pt"
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.unlink(missing_ok=True)
        try:
            os.link(path, snapshot)  # the next save replaces path, the link keeps this one
        except OSError:
            shutil.copy2(path, snapshot)
        if keep > 0:
            for old in sorted(snapshot.parent.glob(f"{self.kind}-*.pt"))[:-keep]:
                old.unlink()
        return path

    def offer_best(self, metric: str, metrics: dict[str, float], step: int) -> bool:
        """Record ``metrics[metric]`` at ``step`` if it beats the best so far (a metric
        without an estimate this time, such as a stretch without pairs, never does)."""
        value = metrics.get(metric, math.nan)
        if not math.isfinite(value):
            return False
        best = self.best
        if best is not None and best.get("metric") == metric:
            previous = float(best["value"])
            if (value <= previous) if metric in MAXIMISED else (value >= previous):
                return False
        self.best = {"metric": metric, "value": value, "step": step, "metrics": dict(metrics)}
        return True


def resolve_resume(value: str | None, out: Path, kind: str) -> Path | None:
    """The state file named by ``--resume``: a file, a run directory, or ``auto`` (``out``'s
    state if it exists, else ``None`` for a fresh start)."""
    if value is None:
        return None
    if value == RESUME_AUTO:
        candidate = out / f"{kind}.pt"
        return candidate if candidate.exists() else None
    path = Path(value)
    if path.is_dir():
        path = path / f"{kind}.pt"
    if not path.exists():
        raise SystemExit(f"--resume: no training state at {path}")
    return path


def resume(
    trainer: TrainerCore, path: Path, out: Path, *, log: Callable[[str], None] = print
) -> None:
    """Load the state at ``path`` into ``trainer``, report configuration changes, and trim
    the log of ``out`` to the steps the state has seen."""
    state: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=True)
    before, now = _flat(dict(state.get("config", {}))), _flat(to_mapping(trainer.cfg))
    changed = sorted(k for k in before.keys() | now.keys() if before.get(k) != now.get(k))
    trainer.load_training_state(state)
    dropped = trim_log(out / "train.jsonl", trainer.step_index)
    log(f"resumed {trainer.kind} from {path} at step {trainer.step_index}")
    if changed:
        log("configuration differs from the state's: " + ", ".join(changed))
    write_log(
        out / "train.jsonl",
        {"event": "resume", "from": str(path), "at_step": trainer.step_index, "dropped": dropped},
    )


def require_metric(metric: str, available: set[str]) -> None:
    if metric not in available:
        raise SystemExit(
            f"validation.metric {metric!r} is not computed here; choose one of {sorted(available)}"
        )


def _finite(values: dict[str, float], step: int) -> None:
    if not math.isfinite(values.get("total", 0.0)):
        raise FloatingPointError(
            f"non-finite loss at step {step}: nothing was saved after the last good state; "
            "resume from it (or an earlier checkpoints/ entry) with a lower learning rate"
        )


def fit(
    trainer: TrainerCore,
    data: TrainingData,
    *,
    out: Path,
    optim: OptimConfig,
    validation: ValidationConfig,
    loader: LoaderConfig,
    log: Callable[[str], None] = print,
) -> None:
    """Train from ``trainer.step_index`` to ``optim.max_steps``: log every ``log_every``,
    validate every ``validation.every`` (``best.pt`` on improvement), save every
    ``save_every`` and at the end. Metrics stay on the device between logging steps, so the
    loop does not wait for the GPU on every step."""
    start, stop = trainer.step_index, optim.max_steps
    if start >= stop:
        log(f"{trainer.kind}: the state is at step {start}, max_steps is {stop}: nothing to do")
        if not (out / "models.pt").exists():
            trainer.save(out, keep=optim.keep_checkpoints)
        return
    workers = loader.workers(trainer.device)
    pinned = loader.pinned(trainer.device)
    started = f" ({loader.start_method})" if workers else ""
    log(f"loader: {workers} workers{started}, pin_memory {pinned}, steps {start} .. {stop - 1}")
    batches = batch_loader(
        data.train,
        start=start,
        stop=stop,
        num_workers=workers,
        pin_memory=pinned,
        prefetch_factor=loader.prefetch_factor,
        multiprocessing_context=loader.start_method,
    )
    log_path = out / "train.jsonl"
    held_out = data.val
    for step, batch in zip(range(start, stop), batches, strict=True):
        metrics = trainer.step(batch)
        last = step == stop - 1
        saving = (step + 1) % optim.save_every == 0 or last
        if step % optim.log_every == 0 or last or saving:
            values = {k: float(v) for k, v in metrics.items()}
            _finite(values, step)
            if step % optim.log_every == 0 or last:
                write_log(log_path, {"step": step, **values})
                log(f"step {step}: " + ", ".join(f"{k} {v:.4f}" for k, v in values.items()))
        if held_out is not None and ((step + 1) % validation.every == 0 or last):
            scores = trainer.validate(held_out[k] for k in range(validation.batches))
            write_log(log_path, {"step": step, **{f"val_{k}": v for k, v in scores.items()}})
            log(f"validation {step}: " + ", ".join(f"{k} {v:.4f}" for k, v in scores.items()))
            if trainer.offer_best(validation.metric, scores, step + 1):
                save_models(trainer.deployable(), out / "best.pt")
                (out / "best.json").write_text(json.dumps(trainer.best, indent=2) + "\n")
        if saving:
            trainer.save(out, keep=optim.keep_checkpoints)
