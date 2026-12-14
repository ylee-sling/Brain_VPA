# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Shared pieces of the two training stages: configuration, schedule, checkpoints."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from ..config import from_mapping, load_yaml, to_mapping
from ..contracts.packets import InterfaceSpec, quadrotor_px4_sitl_spec
from ..models import TINY_MODEL, ModelConfig, SubcorticalModels
from .data import Batch, EpisodeSet, load_episodes, synthetic_episodes
from .vicreg import VicRegConfig

__all__ = [
    "OptimConfig",
    "Stage1Config",
    "Stage2Config",
    "SyntheticConfig",
    "base_parser",
    "cosine_lr",
    "load_config",
    "make_dataset",
    "resolve_spec",
    "save_models",
    "to_device",
    "write_log",
]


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
        seed: seed of every random stream of the run.
    """

    lr: float = 3.0e-4
    weight_decay: float = 0.05
    batch_size: int = 64
    max_steps: int = 100_000
    warmup_steps: int = 1_000
    grad_clip: float = 1.0
    log_every: int = 50
    save_every: int = 5_000
    seed: int = 0


@dataclass(frozen=True, slots=True, kw_only=True)
class SyntheticConfig:
    """Size of the synthetic data set used with ``--synthetic``."""

    n_episodes: int = 4
    length: int = 48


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
        lambda_aux: weight of the K4 auxiliary heads; used only when the data carries shield
            geometry.
    """

    embodiment: str = "quadrotor_px4_sitl"
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    vicreg: VicRegConfig = field(default_factory=VicRegConfig)
    synthetic: SyntheticConfig = field(default_factory=SyntheticConfig)
    ema: float = 0.996
    head_keep: float = 0.8
    lambda_pred: float = 1.0
    lambda_reg: float = 0.1
    mu0: float = 0.5
    l0: float = 4.0
    nuisance_scale: float = 0.05
    lambda_aux: float = 0.5


@dataclass(frozen=True, slots=True, kw_only=True)
class Stage2Config:
    """Second stage: selector ``pi_phi^h`` and solver ``v_theta`` on frozen ``E_psi``, ``P_omega``.

    Attributes:
        euler_steps: ``K`` of the Euler map used by ``L_swap`` and ``L_FEL``.
        lambda_sel: weight of the selector cross-entropy.
        lambda_swap: weight of ``L_swap`` (Eq. 33, remedy K3).
        lambda_fel, fel_knots: weight and number of knots ``h`` of ``L_FEL`` (Eq. 34, K5).
        fade_us, ell_max_us: cross-fade window and largest chunk age, which place ``T_tail``.
        scale_batches: batches used to estimate the innovation scale ``s_Delta`` (K2).
    """

    embodiment: str = "quadrotor_px4_sitl"
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    synthetic: SyntheticConfig = field(default_factory=SyntheticConfig)
    euler_steps: int = 2
    lambda_sel: float = 1.0
    lambda_swap: float = 0.1
    lambda_fel: float = 0.05
    fel_knots: int = 3
    fade_us: int = 10_000
    ell_max_us: int = 45_000
    scale_batches: int = 8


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
    if args.tiny:
        data["model"] = {**dict(data.get("model", {})), **TINY_MODEL}
    return from_mapping(cls, data)


def make_dataset(
    spec: InterfaceSpec, args: argparse.Namespace, synthetic: SyntheticConfig, *, nu: int, seed: int
) -> EpisodeSet:
    if args.synthetic:
        episodes = synthetic_episodes(
            spec, n_episodes=synthetic.n_episodes, length=synthetic.length, seed=seed
        )
    elif args.data is not None:
        episodes = load_episodes(args.data)
    else:
        raise SystemExit("pass --data DIR (mounted episodes) or --synthetic")
    return EpisodeSet(episodes, spec, nu=nu)


def cosine_lr(step: int, cfg: OptimConfig) -> float:
    """Learning rate at ``step``: linear warm-up, then cosine decay to ``0.1 lr``."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    span = max(cfg.max_steps - cfg.warmup_steps, 1)
    progress = min((step - cfg.warmup_steps) / span, 1.0)
    return cfg.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def to_device(batch: Batch, device: torch.device) -> Batch:
    moved = {
        name: (value.to(device) if isinstance(value, Tensor) else value)
        for name, value in ((n, getattr(batch, n)) for n in batch.__dataclass_fields__)
    }
    return Batch(**moved)


def save_models(models: SubcorticalModels, path: Path) -> None:
    """Write the deployable checkpoint read by the runtime (``StackConfig.checkpoint``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cpu = {k: (v.cpu() if isinstance(v, Tensor) else v) for k, v in models.state_dict().items()}
    payload = {**models.checkpoint(), "state": cpu}
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def write_log(path: Path, record: dict[str, Any]) -> None:
    """Append one JSON line to the training log."""
    record = {"wall_time": round(time.time(), 3), **record}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def grad_norm_clip(parameters: list[nn.Parameter], limit: float) -> float:
    """Clip the global gradient norm and return its value before clipping."""
    if limit <= 0.0:
        total = sum(float(p.grad.pow(2).sum()) for p in parameters if p.grad is not None)
        return math.sqrt(total)
    return float(torch.nn.utils.clip_grad_norm_(parameters, limit))


def seed_everything(seed: int) -> tuple[np.random.Generator, torch.Generator]:
    torch.manual_seed(seed)
    return np.random.default_rng(seed), torch.Generator().manual_seed(seed)


def dump_config(cfg: Any, path: Path) -> None:
    path.write_text(json.dumps(to_mapping(cfg), indent=2) + "\n", encoding="utf-8")
