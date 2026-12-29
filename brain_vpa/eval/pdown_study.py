# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 15, phase D: what limits ``P_down`` (J23, J26), offline, on run 5's data.

``P_down`` (Eq. 9, G1) proposes the latent of the frame where a milestone will be reached, from
the instruction code, the milestone's goal feature at a snapshot and the snapshot's latent. In
runs 4 and 5 its validation was best at step 1,000 of 20,000 in every round, at a relative error
near 0.82 (``rel_err``; 1 is proposing the snapshot itself), and its goals carried almost no
place (J23). Phase A found that the latent near arrival moves by about one ``tau`` per 0.7-0.9
degrees of pitch (J31), and the frame of arrival carries the braking attitude, which a snapshot
and an offset do not show. With run 5's frozen Stage 1 of one round (``it1`` by default) and no
flight, this module measures:

* **curve.** ``P_down`` trained from scratch by its own trainer
  (:class:`~brain_vpa.training.train_pdown.PdownTrainer` and
  :func:`~brain_vpa.training.common.fit`, ``configs/train_pdown.yaml``) on nested subsets of run
  5's training episodes (``data/dagger``; 100, 200, 400 and 800 by default, in one seeded order),
  for ``--steps`` steps, validated every ``--every`` on run 5's held-out episodes (``data/cal``):
  the trainer's own validation batches, the same for every size.
* **ceiling.** On fixed triples drawn as the trainer draws them (the snapshot latent as the bus
  carries it, the goal feature and instruction code, the latent of the milestone frame; only
  milestones reached within ``reach_m``): ridge regression and nearest neighbours from those
  inputs to the milestone latent, with their hyperparameters chosen on a tenth of the training
  episodes held apart, and both again with the milestone frame's measured pitch and roll
  (``S_t``'s slots 4-7 there) as a further input. That input is an oracle, since no plan knows the
  attitude of arrival: it measures how much of the error the arrival attitude accounts for.
  Metrics as the trainer's (``rel_err``, ``m3_err``, ``pdown``), on the trainer's validation
  batches.
* **probe.** ``P_down``'s goals through the arrival probe (phase A's rung (vi)). On the held-out
  episodes' kept segments (phase A's), the goal ``P_down`` proposes for the segment's waypoint
  from a snapshot, at the episode's first frame (the first plan's) and at the segment's first
  frame (a plan made at each milestone), with ``tau`` certified for it as the wake calibration
  certifies it; beside it the vehicle's own goal frame (rung (v)). For run 5's own ``P_down``
  (``runs/<round>/pdown/best.pt``) and for the curve's largest size.

**Reading rule** (M15's D8, approved 2026-12-25), on ``rel_err``:

* more data, if the largest size's error is at least ``MORE_DATA`` below the next smaller
  size's;
* another model, if a ceiling without the oracle input is at least ``ANOTHER_MODEL`` below
  ``P_down``'s error at the largest size;
* retrieval of frames seen on earlier flights (C7), if ``P_down``'s error at the largest size
  and every ceiling without the oracle input stay above ``RETRIEVAL``.

More than one can hold; where none does, phase E weighs the numbers. A size's error is its
validation at the trainer's best step (``best.pt``, chosen by the trainer's own metric).

``python -m brain_vpa.eval.pdown_study --out DIR --run5 RUN5 [--round it1] [--stages ...]`` runs
``curve ceiling probe summary`` in order (each resumes: finished units are kept).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from ..association.projectors import on_the_bus
from ..config import StackConfig, from_mapping, load_yaml
from ..contracts.packets import InterfaceSpec
from ..embodiments.rendering import GAZEBO_RENDERER
from ..models import TINY_MODEL, SubcorticalModels
from ..runtime.placement import InferencePlacement
from ..training.common import (
    PdownConfig,
    TrainingData,
    adopt_renderer,
    data_renderer,
    dump_config,
    fit,
    resolve_goal_features,
    resolve_spec,
)
from ..training.data import Batch
from ..training.loader import TRAIN_STREAM, VALIDATION_STREAM, CachedSource, StepBatches
from ..training.shards import ShardCache, default_cache_dir
from ..training.train_pdown import PdownTrainer
from . import camera_study as cs
from .registry import pose_yaw_rad

__all__ = [
    "ANOTHER_MODEL",
    "MORE_DATA",
    "RETRIEVAL",
    "STAGES",
    "Triples",
    "d8_verdict",
    "draw_triples",
    "knn_predict",
    "main",
    "nested_subsets",
    "pdown_metrics",
    "ridge_fit",
]

F32 = npt.NDArray[np.float32]
F64 = npt.NDArray[np.float64]

STAGES = ("curve", "ceiling", "probe", "summary")
#: D8's margins, on ``rel_err``.
MORE_DATA = 0.05
ANOTHER_MODEL = 0.05
RETRIEVAL = 0.75
#: The ceilings' hyperparameters: ridge penalties (relative to the number of samples, on
#: standardised inputs) and neighbour counts, chosen on the episodes held apart.
LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
NEIGHBOURS = (1, 5, 20, 50)
#: Where the episodes held apart hold no reached milestone (tiny dry runs), these are used.
DEFAULT_LAMBDA = 1e-2
DEFAULT_NEIGHBOURS = 5
NOTHING_TO_FIT = "none: no reached triple to fit"
#: The share of the training episodes held apart for choosing them.
SELECTION_SHARE = 0.1
#: Seed words of this study's draws (after ``--seed``).
ORDER_STREAM = 16
SELECTION_STREAM = 17
#: ``S_t``'s attitude quaternion (I1).
ATTITUDE_SLOTS = slice(4, 8)


# -- the study's pure parts -----------------------------------------------------------------------
def nested_subsets(names: Sequence[str], sizes: Sequence[int], seed: int) -> dict[int, list[str]]:
    """Nested subsets of ``names``: one order drawn with ``seed``, each size its prefix, keyed
    by the number of episodes it holds. A size above the number of names takes them all, so
    sizes past it collapse into one."""
    order = [
        names[int(i)]
        for i in np.random.default_rng([int(seed), ORDER_STREAM]).permutation(len(names))
    ]
    held = sorted({min(int(n), len(order)) for n in sizes if int(n) > 0 and order})
    return {n: order[:n] for n in held}


@dataclass(frozen=True, slots=True)
class Triples:
    """``P_down``'s samples as the trainer draws them (:meth:`PdownTrainer.losses`).

    ``z`` is the snapshot latent as the encoder gives it (the trainer's ``stay`` reference),
    ``z_bus`` the same as the bus carries it (``P_down``'s input), ``goal`` the goal feature,
    ``c_text`` the instruction code, ``z_m`` the milestone frame's latent, ``reached`` whether the
    milestone frame lies within ``reach_m`` of its waypoint (only those count), and ``pitch_deg``
    and ``roll_deg`` the milestone frame's measured nose-up pitch and roll (the oracle input)."""

    z: F32
    z_bus: F32
    goal: F32
    c_text: F32
    z_m: F32
    reached: npt.NDArray[np.bool_]
    pitch_deg: F64
    roll_deg: F64
    gamma: float

    def select(self, mask: npt.NDArray[np.bool_]) -> Triples:
        return Triples(
            self.z[mask],
            self.z_bus[mask],
            self.goal[mask],
            self.c_text[mask],
            self.z_m[mask],
            self.reached[mask],
            self.pitch_deg[mask],
            self.roll_deg[mask],
            self.gamma,
        )

    def __len__(self) -> int:
        return int(self.z.shape[0])


def _attitude_deg(quaternions: npt.ArrayLike) -> tuple[F64, F64]:
    """Nose-up pitch and roll [deg] of ``(w, x, y, z)`` rows (phase 0's formulas)."""
    q = np.asarray(quaternions, dtype=np.float64).reshape(-1, 4)
    norm = np.linalg.norm(q, axis=1, keepdims=True)
    q = np.where(norm > 1e-12, q / np.maximum(norm, 1e-12), np.array([1.0, 0.0, 0.0, 0.0]))
    w, x, y, z = q.T
    pitch = np.degrees(np.arcsin(np.clip(2.0 * (x * z - w * y), -1.0, 1.0)))
    roll = np.degrees(np.arctan2(2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)))
    return pitch, roll


@torch.no_grad()
def draw_triples(
    models: SubcorticalModels,
    batches: StepBatches,
    count: int,
    *,
    reach_m: float,
    device: torch.device,
) -> Triples:
    """The first ``count`` batches of ``batches`` (``later_goal``) as triples, encoded with the
    frozen ``models`` exactly as :meth:`PdownTrainer.losses` encodes them."""
    spec = models.spec
    goal_idx = list(spec.goal_state_idx)
    parts: dict[str, list[npt.NDArray[Any]]] = {
        k: [] for k in ("z", "z_bus", "goal", "c_text", "z_m", "reached", "q")
    }
    for k in range(count):
        batch: Batch = batches[k].to(device)
        if batch.views_later is None or batch.state_later is None or batch.goal_later is None:
            raise ValueError("triples need batches with later goals (later_goal=True)")
        z, _ = models.encode(batch.views)
        z_m, _ = models.encode(batch.views_later)
        goal = batch.goal_later
        active = goal.abs().sum(dim=-1) > 0.0
        offset = torch.linalg.vector_norm(batch.state_later[:, goal_idx[:2]], dim=-1)
        reached = active & (offset <= reach_m)
        parts["z"].append(z.float().cpu().numpy())
        parts["z_bus"].append(on_the_bus(z, spec).float().cpu().numpy())
        parts["goal"].append(goal.float().cpu().numpy())
        parts["c_text"].append(batch.c_text.float().cpu().numpy())
        parts["z_m"].append(z_m.float().cpu().numpy())
        parts["reached"].append(reached.cpu().numpy())
        parts["q"].append(batch.state_later[:, ATTITUDE_SLOTS].double().cpu().numpy())
    joined = {k: np.concatenate(v) for k, v in parts.items()}
    pitch, roll = _attitude_deg(joined["q"])
    gamma = float(models.latent_scale.float().clamp(min=1e-6))
    return Triples(
        joined["z"].astype(np.float32),
        joined["z_bus"].astype(np.float32),
        joined["goal"].astype(np.float32),
        joined["c_text"].astype(np.float32),
        joined["z_m"].astype(np.float32),
        joined["reached"].astype(np.bool_),
        pitch,
        roll,
        gamma,
    )


def pdown_metrics(predicted: npt.ArrayLike, t: Triples) -> dict[str, float | None]:
    """The trainer's validation metrics of ``predicted`` milestone latents, over the reached
    triples: ``pdown`` (the loss), ``rel_err`` and ``m3_err``, and the share reached."""
    p = np.asarray(predicted, dtype=np.float64)
    keep = t.reached
    if not keep.any():
        return {"pdown": None, "rel_err": None, "m3_err": None, "samples": 0}
    error = np.linalg.norm(p[keep] - t.z_m[keep], axis=1)
    stay = np.linalg.norm(t.z[keep].astype(np.float64) - t.z_m[keep], axis=1)
    relative = np.where(stay > 0.0, error / np.maximum(stay, 1e-12), 1.0)
    d = t.z.shape[1]
    return {
        "pdown": float(np.mean((error / t.gamma) ** 2 / d)),
        "rel_err": float(np.mean(relative)),
        "m3_err": float(np.mean(error / (math.sqrt(2.0 * d) * t.gamma))),
        "samples": int(keep.sum()),
    }


@dataclass(frozen=True, slots=True)
class Features:
    """Standardised inputs: the columns of a fit set that vary. For distances (``weighted``)
    every block (instruction code, snapshot latent, goal feature, oracle attitude) is scaled to
    weigh alike; ridge regression takes them standardised column by column."""

    mean: F64
    scale: F64
    columns: npt.NDArray[np.int64]

    @staticmethod
    def blocks(t: Triples, attitude: bool) -> list[F64]:
        out = [t.c_text.astype(np.float64), t.z_bus.astype(np.float64), t.goal.astype(np.float64)]
        if attitude:
            out.append(np.stack([t.pitch_deg, t.roll_deg], axis=1))
        return out

    @classmethod
    def fit(cls, t: Triples, attitude: bool, *, weighted: bool) -> Features:
        blocks = cls.blocks(t, attitude)
        x = np.concatenate(blocks, axis=1)
        mean, std = x.mean(axis=0), x.std(axis=0)
        varies = std > 1e-9
        weight = np.zeros(x.shape[1])
        start = 0
        for b in blocks:
            stop = start + b.shape[1]
            n = int(varies[start:stop].sum())
            if n:
                weight[start:stop] = 1.0 / math.sqrt(n) if weighted else 1.0
            start = stop
        columns = np.flatnonzero(varies).astype(np.int64)
        return cls(mean[columns], std[columns] / weight[columns], columns)

    def __call__(self, t: Triples, attitude: bool) -> F64:
        x = np.concatenate(self.blocks(t, attitude), axis=1)[:, self.columns]
        out: F64 = (x - self.mean) / self.scale
        return out


def _value(score: Any) -> float:
    """A score to minimise; a missing one ranks last."""
    return math.inf if score is None else float(score)


def ridge_fit(x: F64, y: F64, lam: float) -> Callable[[F64], F64]:
    """Ridge regression of ``y`` on ``x`` with an intercept; the penalty ``lam`` is relative to
    the number of samples (``x`` standardised)."""
    xm, ym = x.mean(axis=0), y.mean(axis=0)
    xc, yc = x - xm, y - ym
    a = xc.T @ xc + lam * x.shape[0] * np.eye(x.shape[1])
    w = np.linalg.solve(a, xc.T @ yc)

    def predict(q: F64) -> F64:
        out: F64 = (q - xm) @ w + ym
        return out

    return predict


def knn_predict(x: F64, y: F64, q: F64, k: int, *, chunk: int = 1024) -> F64:
    """The mean of ``y`` over the ``k`` nearest rows of ``x`` (Euclidean) to each row of ``q``."""
    k = max(1, min(int(k), x.shape[0]))
    xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float64))
    yt = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float64))
    out = []
    for start in range(0, q.shape[0], chunk):
        qt = torch.from_numpy(np.ascontiguousarray(q[start : start + chunk], dtype=np.float64))
        distances = torch.cdist(qt, xt)
        nearest = torch.topk(distances, k, dim=1, largest=False).indices
        out.append(yt[nearest].mean(dim=1).cpu().numpy())
    result: F64 = np.concatenate(out) if out else np.zeros((0, y.shape[1]))
    return result


def ceilings(fit_t: Triples, select_t: Triples, val_t: Triples) -> dict[str, Any]:
    """The ceilings of the module docstring: the trivial baselines, ridge and nearest neighbours
    (hyperparameters chosen on ``select_t``, refitted on ``fit_t`` and ``select_t``), each with
    and without the oracle attitude, scored on ``val_t``."""
    fit_r = fit_t.select(fit_t.reached)
    sel_r = select_t.select(select_t.reached)
    both = _join(fit_r, sel_r)
    out: dict[str, Any] = {
        "fit_samples": len(fit_r),
        "selection_samples": len(sel_r),
        "snapshot": pdown_metrics(val_t.z_bus, val_t),
    }
    if not len(both):  # nothing reached to fit (a tiny dry run)
        empty = pdown_metrics(val_t.z_bus, val_t.select(np.zeros(len(val_t), dtype=np.bool_)))
        out["mean"] = dict(empty)
        for tag in ("", "_attitude"):
            for name, setting in (("ridge", "lambda"), ("neighbours", "k")):
                out[f"{name}{tag}"] = {setting: None, "chosen_by": NOTHING_TO_FIT, **empty}
        return out
    out["mean"] = pdown_metrics(np.broadcast_to(both.z_m.mean(axis=0), val_t.z_m.shape), val_t)
    chosen = len(fit_r) > 0 and len(sel_r) > 0
    how = "selection" if chosen else "default: no reached triple to choose on"
    for attitude in (False, True):
        tag = "_attitude" if attitude else ""
        scores: dict[float, float | None] = {}
        k_scores: dict[int, float | None] = {}
        if chosen:
            y_fit = fit_r.z_m.astype(np.float64)
            plain = Features.fit(fit_r, attitude, weighted=False)
            x_fit, x_sel = plain(fit_r, attitude), plain(sel_r, attitude)
            scores = {
                lam: pdown_metrics(ridge_fit(x_fit, y_fit, lam)(x_sel), sel_r)["rel_err"]
                for lam in LAMBDAS
            }
            weighted = Features.fit(fit_r, attitude, weighted=True)
            w_fit, w_sel = weighted(fit_r, attitude), weighted(sel_r, attitude)
            k_scores = {
                k: pdown_metrics(knn_predict(w_fit, y_fit, w_sel, k), sel_r)["rel_err"]
                for k in NEIGHBOURS
            }
        lam = min(scores, key=lambda v: _value(scores[v])) if scores else DEFAULT_LAMBDA
        final = Features.fit(both, attitude, weighted=False)
        model = ridge_fit(final(both, attitude), both.z_m.astype(np.float64), lam)
        out[f"ridge{tag}"] = {
            "lambda": lam,
            "chosen_by": how,
            "selection": scores,
            **pdown_metrics(model(final(val_t, attitude)), val_t),
        }
        k = min(k_scores, key=lambda v: _value(k_scores[v])) if k_scores else DEFAULT_NEIGHBOURS
        w_final = Features.fit(both, attitude, weighted=True)
        out[f"neighbours{tag}"] = {
            "k": k,
            "chosen_by": how,
            "selection": k_scores,
            **pdown_metrics(
                knn_predict(
                    w_final(both, attitude),
                    both.z_m.astype(np.float64),
                    w_final(val_t, attitude),
                    k,
                ),
                val_t,
            ),
        }
    return out


def _join(a: Triples, b: Triples) -> Triples:
    arrays = {
        f.name: np.concatenate([getattr(a, f.name), getattr(b, f.name)])
        for f in fields(Triples)
        if f.name != "gamma"
    }
    return Triples(**arrays, gamma=a.gamma)


def d8_verdict(curve: dict[int, float | None], ceiling: dict[str, float | None]) -> str:
    """D8 (module docstring): ``curve`` maps each size to ``P_down``'s ``rel_err``, ``ceiling``
    each ceiling without the oracle input to its ``rel_err``."""
    sizes = sorted(n for n, v in curve.items() if v is not None)
    values = {k: float(v) for k, v in ceiling.items() if v is not None}
    if not sizes or not values:
        return "undecided: no error to read"
    largest = float(curve[sizes[-1]])  # type: ignore[arg-type]
    readings = []
    if len(sizes) > 1:
        previous = float(curve[sizes[-2]])  # type: ignore[arg-type]
        if previous - largest >= MORE_DATA - 1e-12:
            readings.append(
                f"more data ({sizes[-1]} episodes {largest:.3f} against {sizes[-2]}'s {previous:.3f})"
            )
    best_name = min(values, key=lambda k: values[k])
    if largest - values[best_name] >= ANOTHER_MODEL - 1e-12:
        readings.append(
            f"another model ({best_name} {values[best_name]:.3f} against P_down's {largest:.3f})"
        )
    if largest > RETRIEVAL and all(v > RETRIEVAL for v in values.values()):
        readings.append(
            f"retrieval of frames seen on earlier flights, C7 (P_down {largest:.3f} and every "
            f"ceiling above {RETRIEVAL:g})"
        )
    if not readings:
        return "no single limit shown: phase E weighs the numbers"
    return "; ".join(readings)


# -- the study ----------------------------------------------------------------------------------
def _num(value: Any, digits: int = 4) -> float | None:
    if value is None:
        return None
    v = float(value)
    return round(v, digits) if math.isfinite(v) else None


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(data, indent=1, default=_default) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON: {type(value)}")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _best_or_last(directory: Path) -> Path:
    best = directory / "best.pt"
    return best if best.is_file() and best.stat().st_size else directory / "models.pt"


class Study:
    """The stages' shared state (settings, data sources, models)."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.out: Path = args.out
        self.out.mkdir(parents=True, exist_ok=True)
        self.spec: InterfaceSpec = resolve_spec("quadrotor_px4_sitl")
        self.device = torch.device(args.device)
        self.round_dir = args.run5 / "runs" / args.round
        self.stage1 = _best_or_last(self.round_dir / "stage1")
        self._plain: Path | None = None
        self._train: CachedSource | None = None
        self._val: CachedSource | None = None

    def say(self, text: str) -> None:
        """Print a line and append it to ``study.log`` at once (a stopped start keeps it)."""
        print(text, flush=True)
        with (self.out / "study.log").open("a", encoding="utf-8") as log:
            log.write(text + "\n")

    def config(self) -> PdownConfig:
        """``configs/train_pdown.yaml`` with the study's steps, validation period and model."""
        a = self.args
        data: dict[str, Any] = load_yaml(a.config) if a.config is not None else {}
        optim = {**dict(data.get("optim", {})), "max_steps": a.steps, "save_every": a.steps}
        optim["log_every"] = a.every
        if a.batch_size is not None:
            optim["batch_size"] = a.batch_size
        data["optim"] = optim
        data["validation"] = {**dict(data.get("validation", {})), "every": a.every}
        if a.num_workers is not None:
            data["loader"] = {**dict(data.get("loader", {})), "num_workers": a.num_workers}
        if a.tiny:
            data["model"] = {**dict(data.get("model", {})), **TINY_MODEL}
        cfg: PdownConfig = from_mapping(PdownConfig, data)
        return cfg

    def _source(self, directory: Path, cache_dir: Path | None) -> CachedSource:
        cache = ShardCache(cache_dir if cache_dir is not None else default_cache_dir(directory))
        started = time.monotonic()
        cache.sync(directory, self.spec, progress=self.say)
        self.say(
            f"data {directory}: {len(cache.names)} episodes, cache {cache.root} "
            f"({cache.nbytes / 2**30:.2f} GiB, synced in {time.monotonic() - started:.1f} s)"
        )
        return CachedSource(cache)

    def train_source(self) -> CachedSource:
        if self._train is None:
            self._train = self._source(
                self.args.run5 / "data" / "dagger", self.args.cache_dir_train
            )
        return self._train

    def val_source(self) -> CachedSource:
        if self._val is None:
            self._val = self._source(self.args.run5 / "data" / "cal", self.args.cache_dir_val)
        return self._val

    def batches(self, source: CachedSource, cfg: PdownConfig, stream: int) -> StepBatches:
        """Batches as :func:`~brain_vpa.training.common.open_training_data` builds them."""
        return StepBatches(
            source,
            self.spec,
            nu=cfg.model.nu,
            batch_size=cfg.optim.batch_size,
            seed=cfg.optim.seed,
            stream=stream,
            later_goal=True,
            goal_features=resolve_goal_features(cfg.embodiment),
        )

    def subsets(self) -> dict[int, list[str]]:
        names = self.train_source().names
        return nested_subsets(names, self.args.sizes, self.args.seed)

    def plain_stage1(self) -> Path:
        """The frozen Stage 1 without a ``P_down``. The trainer continues a ``P_down`` its Stage 1
        checkpoint carries; the curve trains from scratch, so one found there is left out of a
        copy in the study's directory (the weights are the checkpoint's)."""
        if self._plain is None:
            payload: dict[str, Any] = torch.load(self.stage1, map_location="cpu", weights_only=True)
            if "p_down" in payload:
                plain = self.out / "stage1-without-pdown.pt"
                if not plain.is_file():
                    payload.pop("p_down")
                    temporary = plain.with_name(f".{plain.name}.tmp")
                    torch.save(payload, temporary)
                    os.replace(temporary, plain)
                self.say(f"stage 1 {self.stage1} carries a P_down: the curve uses {plain}")
                self._plain = plain
            else:
                self._plain = self.stage1
        return self._plain

    def frozen_stage1(self, cfg: PdownConfig) -> SubcorticalModels:
        """Run 5's Stage 1 of the round, frozen on the device (as the trainer holds it)."""
        trainer = PdownTrainer(self.spec, cfg, self.device, self.stage1)
        return trainer.models


def stage_curve(study: Study) -> None:
    """The learning curve (module docstring): one trainer per size, each resumable as a unit."""
    cfg = study.config()
    subsets = study.subsets()
    available = len(study.train_source().names)
    beyond = [n for n in study.args.sizes if n > available]
    if beyond:
        study.say(f"curve: sizes {beyond} exceed the {available} episodes: they take all of them")
    stage1 = study.plain_stage1()
    val = study.batches(study.val_source(), cfg, VALIDATION_STREAM)
    renderer = data_renderer(study.args.run5 / "data" / "dagger", study.args.run5 / "data" / "cal")
    for n in sorted(subsets):
        target = study.out / "curve" / f"n{n}"
        if (target / "done.json").is_file():
            continue
        shutil.rmtree(target, ignore_errors=True)
        target.mkdir(parents=True)
        names = subsets[n]
        trainer = PdownTrainer(study.spec, cfg, study.device, stage1)
        adopt_renderer(trainer.models, renderer, source="the Stage 1 checkpoint")
        train = study.batches(study.train_source().subset(names), cfg, TRAIN_STREAM)
        data = TrainingData(
            train=train,
            val=val,
            lines=[
                f"train: {len(names)} episodes",
                f"validation: {study.args.run5 / 'data' / 'cal'}",
            ],
            renderer=renderer,
        )
        dump_config(cfg, target / "config.json")
        (target / "episodes.json").write_text(json.dumps(names, indent=0) + "\n", encoding="utf-8")
        started = time.monotonic()
        study.say(
            f"curve: {len(names)} episodes ({train.usable_steps} usable steps), {cfg.optim.max_steps} "
            f"steps, validated every {cfg.validation.every} on {cfg.validation.batches} batches"
        )
        fit(
            trainer,
            data,
            out=target,
            optim=cfg.optim,
            validation=cfg.validation,
            loader=cfg.loader,
            log=study.say,
        )
        record = curve_record(target)
        record.update(episodes=len(names), seconds=round(time.monotonic() - started, 1))
        _write_json(target / "done.json", record)
        best = record["best"] or {}
        study.say(
            f"curve: {len(names)} episodes: rel_err {_fmt(best.get('rel_err'))} at step "
            f"{record['best_step']} (lowest {_fmt(record['lowest_rel_err'])} at step "
            f"{record['lowest_step']}); {record['seconds']:.0f} s"
        )


def curve_record(target: Path) -> dict[str, Any]:
    """A size's validation curve from its ``train.jsonl``, and its best step (``best.json``)."""
    rows = []
    for line in (target / "train.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if "val_rel_err" in row:
            rows.append(
                {
                    "step": int(row["step"]) + 1,
                    **{
                        k: _num(row.get(f"val_{k}"))
                        for k in ("pdown", "rel_err", "m3_err", "reached")
                    },
                }
            )
    best_file = target / "best.json"
    best_step = None
    best = None
    if best_file.is_file():  # the trainer's choice, by its own metric, with every metric there
        info = _read_json(best_file)
        best_step = int(info["step"]) if info.get("step") is not None else None
        metrics = info.get("metrics") or {}
        best = {
            "step": best_step,
            **{k: _num(metrics.get(k)) for k in ("pdown", "rel_err", "m3_err", "reached")},
        }
    finite = [r for r in rows if r["rel_err"] is not None]
    lowest = min(finite, key=lambda r: _value(r["rel_err"])) if finite else None
    return {
        "curve": rows,
        "best_step": best_step,
        "best": best,
        "lowest_rel_err": None if lowest is None else lowest["rel_err"],
        "lowest_step": None if lowest is None else lowest["step"],
    }


def stage_ceiling(study: Study) -> None:
    """The ceilings on fixed triples (module docstring)."""
    path = study.out / "ceiling" / "ceiling.json"
    if path.is_file():
        return
    cfg = study.config()
    subsets = study.subsets()
    names = subsets[max(subsets)]
    order = np.random.default_rng([int(study.args.seed), SELECTION_STREAM]).permutation(len(names))
    n_select = max(1, round(SELECTION_SHARE * len(names)))
    select_names = [names[i] for i in sorted(order[:n_select])]
    fit_names = [names[i] for i in sorted(order[n_select:])] or select_names
    models = study.frozen_stage1(cfg)
    source = study.train_source()

    def draw(batches: StepBatches, count: int) -> Triples:
        return draw_triples(models, batches, count, reach_m=cfg.reach_m, device=study.device)

    started = time.monotonic()
    fit_t = draw(
        study.batches(source.subset(fit_names), cfg, TRAIN_STREAM), study.args.ceiling_batches
    )
    select_t = draw(
        study.batches(source.subset(select_names), cfg, TRAIN_STREAM), study.args.selection_batches
    )
    val_t = draw(study.batches(study.val_source(), cfg, VALIDATION_STREAM), cfg.validation.batches)
    study.say(
        f"ceiling: triples drawn in {time.monotonic() - started:.0f} s: fit {len(fit_t)} of "
        f"{len(fit_names)} episodes, selection {len(select_t)} of {len(select_names)}, validation "
        f"{len(val_t)} (reached {int(fit_t.reached.sum())}, {int(select_t.reached.sum())}, "
        f"{int(val_t.reached.sum())})"
    )
    record = ceilings(fit_t, select_t, val_t)
    record.update(
        fit_episodes=len(fit_names),
        selection_episodes=len(select_names),
        validation_samples=len(val_t),
        gamma=val_t.gamma,
        pitch_deg_validation={
            "median": _num(
                np.median(val_t.pitch_deg[val_t.reached]) if val_t.reached.any() else None
            ),
            "p90": _num(
                np.quantile(val_t.pitch_deg[val_t.reached], 0.9) if val_t.reached.any() else None
            ),
        },
    )
    _write_json(path, record)
    study.say(
        "ceiling: rel_err "
        + ", ".join(
            f"{k} {_fmt(record[k].get('rel_err'))}"
            for k in (
                "snapshot",
                "mean",
                "ridge",
                "neighbours",
                "ridge_attitude",
                "neighbours_attitude",
            )
        )
    )


def stage_probe(study: Study) -> None:
    """``P_down``'s goals through the arrival probe (module docstring)."""
    path = study.out / "probe" / "probe.json"
    if path.is_file():
        return
    paths = sorted((study.args.run5 / "data" / "cal").glob("*.npz"))
    if study.args.max_episodes:
        paths = paths[: study.args.max_episodes]
    episodes = [cs.load_episode(i, p) for i, p in enumerate(paths)]
    if not episodes:
        raise SystemExit("no held-out episodes to probe")
    carries_yaw = any(
        float(np.nanmax(np.abs(e.waypoint[:, 3]), initial=0.0)) > 1e-6 for e in episodes
    )
    yaw_rad = pose_yaw_rad(episodes[0].plant) if carries_yaw else None
    sets, _ = cs.build_segments(episodes, yaw_rad)
    n_dw = int(StackConfig().fast.n_dw)
    c_text = {}
    for e in episodes:
        with np.load(e.path) as z:
            c_text[e.index] = np.asarray(z["c_text"], dtype=np.float32)
    placement = InferencePlacement(device=study.args.device, precision="fp32")
    sizes = sorted(study.subsets())
    sources = {"run 5's P_down": study.round_dir / "pdown" / "best.pt"}
    largest = study.out / "curve" / f"n{sizes[-1]}"
    if (largest / "done.json").is_file():
        sources[f"phase D's P_down ({len(study.subsets()[sizes[-1]])} episodes)"] = _best_or_last(
            largest
        )
    starts = [int(sets.index[sets.segment == k].min()) for k in range(len(sets.goal))]
    record: dict[str, Any] = {
        "segments": len(sets.goal),
        "episodes": len(episodes),
        # Where a kept segment starts at its episode's first frame, both snapshots are that frame.
        "later_segments": sum(1 for s in starts if s > 0),
        "goals": {},
    }
    for label, checkpoint in sources.items():
        if not checkpoint.is_file():
            study.say(f"probe: no checkpoint {checkpoint}; {label} skipped")
            continue
        models, size = cs.load_encoder(checkpoint, placement)
        if models.renderer not in (None, GAZEBO_RENDERER):
            raise SystemExit(
                f"{checkpoint} was trained on renderer {models.renderer}, not Gazebo's"
            )
        projector = models.goal_projector
        if projector is None:
            raise SystemExit(f"{checkpoint} holds no P_down")
        latents = {}
        for e in episodes:
            latents[e.index] = cs.encode_views(models, e.views())
            e.release()
        rungs: dict[str, Any] = {}
        for snapshot in ("episode", "segment"):
            goals = _goals(models, projector, episodes, sets, latents, c_text, snapshot)
            rungs[snapshot] = _certified(sets, latents, goals, models, n_dw, yaw_rad)
        own = {k: latents[ei][g].astype(np.float64) for k, (ei, g) in enumerate(sets.goal)}
        rungs["own"] = _certified(sets, latents, own, models, n_dw, yaw_rad)
        record["goals"][label] = {"checkpoint": str(checkpoint), "size": size, **rungs}
        study.say(
            f"probe: {label} ({checkpoint}): per segment "
            + ", ".join(f"{k} {_fmt(v.get('power_segment'), '.3f')}" for k, v in rungs.items())
        )
    _write_json(path, record)


@torch.no_grad()
def _goals(
    models: SubcorticalModels,
    projector: torch.nn.Module,
    episodes: Sequence[cs.Episode],
    sets: cs.SegmentSet,
    latents: dict[int, F32],
    c_text: dict[int, F32],
    snapshot: str,
) -> dict[int, F64]:
    """``P_down``'s goal per kept segment, from the episode's first frame or the segment's: the
    goal feature the segment's waypoint has at the snapshot pose (the trainer's,
    :meth:`~brain_vpa.training.data.Episode.later_goals`).

    The inputs follow the projector's own device and dtype, as the runtime's goal composer feeds
    it (:class:`~brain_vpa.association.composer.GoalComposer`): ``P_down`` travels with the models
    but is no submodule, so placing the models on a GPU leaves it where it was loaded."""
    features = resolve_goal_features("quadrotor_px4_sitl")
    by_index = {e.index: e for e in episodes}
    weight = next(projector.parameters())
    device, dtype = weight.device, weight.dtype
    projector.eval()
    out: dict[int, F64] = {}
    for k, (ei, g) in enumerate(sets.goal):
        e = by_index[ei]
        rows = np.flatnonzero(sets.segment == k)
        s = 0 if snapshot == "episode" else int(sets.index[rows].min())
        feature = features(
            np.asarray(e.pose[s][None], dtype=np.float32),
            np.asarray(e.waypoint[g][None], dtype=np.float32),
        )
        z_s = on_the_bus(torch.from_numpy(latents[ei][s][None]), models.spec)
        with torch.no_grad():
            goal = projector(
                torch.from_numpy(c_text[ei][None]).to(device, dtype),
                z_s.to(device, dtype),
                torch.from_numpy(np.asarray(feature, dtype=np.float32)).to(device, dtype),
            )
        out[k] = goal[0].double().cpu().numpy()
    return out


def _certified(
    sets: cs.SegmentSet,
    latents: dict[int, F32],
    goals: dict[int, F64],
    models: SubcorticalModels,
    n_dw: int,
    yaw_rad: float | None,
) -> dict[str, Any]:
    scores = np.empty(sets.index.shape[0], dtype=np.float64)
    for k, (ei, _) in enumerate(sets.goal):
        rows = np.flatnonzero(sets.segment == k)
        query = latents[ei][sets.index[rows]].astype(models.spec.latent_dtype).astype(np.float64)
        scores[rows] = np.linalg.norm(query - goals[k][None, :], axis=1)
    rec = cs.certify(scores, sets, n_dw=n_dw, yaw_rad=yaw_rad)
    return {k: (_num(v) if isinstance(v, float) else v) for k, v in rec.items()}


def summarize(study: Study) -> dict[str, Any]:
    curve = {}
    for done in sorted((study.out / "curve").glob("n*/done.json")):
        rec = _read_json(done)
        curve[int(rec["episodes"])] = rec
    ceiling_file = study.out / "ceiling" / "ceiling.json"
    ceiling = _read_json(ceiling_file) if ceiling_file.is_file() else {}
    probe_file = study.out / "probe" / "probe.json"
    probe = _read_json(probe_file) if probe_file.is_file() else {}
    errors = {n: (rec.get("best") or {}).get("rel_err") for n, rec in curve.items()}
    legit = {k: (ceiling.get(k) or {}).get("rel_err") for k in ("ridge", "neighbours")}
    verdict = (
        d8_verdict(errors, legit) if curve and ceiling else "undecided: curve or ceiling missing"
    )
    return {
        "round": study.args.round,
        "stage1": str(study.stage1),
        "curve": curve,
        "ceiling": ceiling,
        "probe": probe,
        "verdict": verdict,
    }


def _fmt(value: Any, spec: str = ".3f") -> str:
    if value is None:
        return "-"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    return format(v, spec) if math.isfinite(v) else "-"


def render_summary(summary: dict[str, Any]) -> str:
    lines = [
        f"M15 phase D: what limits P_down (round {summary['round']}, frozen Stage 1 "
        f"{summary['stage1']}; validation: run 5's held-out episodes, the trainer's batches)"
    ]
    curve = summary["curve"]
    if curve:
        first = next(iter(curve.values()))
        steps = first["curve"][-1]["step"] if first["curve"] else "-"
        lines.append(
            f"curve ({steps} steps): episodes: rel_err, m3_err, pdown at the trainer's best step; "
            "the lowest rel_err"
        )
        for n, rec in sorted(curve.items()):
            best = rec.get("best") or {}
            lines.append(
                f"  {n:4d}: {_fmt(best.get('rel_err'))}, {_fmt(best.get('m3_err'))}, "
                f"{_fmt(best.get('pdown'), '.4g')} at step {rec.get('best_step')}; lowest "
                f"{_fmt(rec.get('lowest_rel_err'))} at step {rec.get('lowest_step')}"
            )
    ceiling = summary["ceiling"]
    if ceiling:
        lines.append(
            f"ceilings (fit on {ceiling['fit_samples']} reached triples of {ceiling['fit_episodes']} "
            f"episodes, chosen on {ceiling['selection_samples']} of {ceiling['selection_episodes']} "
            f"held apart; scored on the validation triples): rel_err, m3_err, pdown"
        )
        names = {
            "snapshot": "the snapshot itself",
            "mean": "the mean milestone latent",
            "ridge": "ridge",
            "neighbours": "nearest neighbours",
            "ridge_attitude": "ridge, with the oracle attitude",
            "neighbours_attitude": "nearest neighbours, with the oracle attitude",
        }
        for key, text in names.items():
            rec = ceiling.get(key) or {}
            extra = ""
            if rec.get("lambda") is not None:
                extra = f" (lambda {rec['lambda']:g})"
            elif rec.get("k") is not None:
                extra = f" (k {rec['k']})"
            if str(rec.get("chosen_by", "selection")) != "selection":
                extra += f" [{rec['chosen_by']}]"
            lines.append(
                f"  {text}{extra}: {_fmt(rec.get('rel_err'))}, {_fmt(rec.get('m3_err'))}, "
                f"{_fmt(rec.get('pdown'), '.4g')}"
            )
        pitch = ceiling.get("pitch_deg_validation") or {}
        lines.append(
            f"  the milestone frames' nose-up pitch (validation): median {_fmt(pitch.get('median'), '.2f')} "
            f"deg, 90 % {_fmt(pitch.get('p90'), '.2f')}"
        )
    probe = summary["probe"]
    if probe:
        lines.append(
            f"probe, rung (vi) ({probe['segments']} segments of {probe['episodes']} held-out "
            "episodes): tau certified per goal source; arrival power per decision, per segment; AUROC"
        )
        later = probe.get("later_segments")
        if later is not None:
            lines.append(
                f"  {later} of the {probe['segments']} segments start after their episode's first "
                "frame; for the others both snapshots are that frame"
            )
        texts = {
            "episode": "snapshot at the episode's first frame",
            "segment": "snapshot at the segment's first frame",
            "own": "the vehicle's own goal frame, rung (v)",
        }
        for label, rec in probe["goals"].items():
            for key, text in texts.items():
                r = rec.get(key) or {}
                source = text if key == "own" else f"{label}, {text}"
                lines.append(
                    f"  {source}: tau {_fmt(r.get('tau'), '.4g')}; {_fmt(r.get('power_decision'))}, "
                    f"{_fmt(r.get('power_segment'))}; AUROC {_fmt(r.get('auroc'))}"
                )
    lines.append(f"READING D8: {summary['verdict']}")
    return "\n".join(lines)


def stage_summary(study: Study) -> None:
    summary = summarize(study)
    _write_json(study.out / "summary.json", summary)
    text = render_summary(summary)
    (study.out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)


STAGE_FUNCTIONS: dict[str, Callable[[Study], None]] = {
    "curve": stage_curve,
    "ceiling": stage_ceiling,
    "probe": stage_probe,
    "summary": stage_summary,
}


def _sizes(text: str) -> tuple[int, ...]:
    sizes = tuple(sorted({int(v) for v in text.split(",") if v.strip()}))
    if not sizes or sizes[0] < 1:
        raise argparse.ArgumentTypeError("sizes are positive episode counts, e.g. 100,200,400,800")
    return sizes


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m brain_vpa.eval.pdown_study",
        description="Milestone 15, phase D: what limits P_down, offline",
    )
    parser.add_argument("--out", type=Path, required=True, help="the study's directory")
    parser.add_argument("--run5", type=Path, required=True, help="run 5's directory (data, runs)")
    parser.add_argument("--round", default="it1", help="the round whose Stage 1 is frozen")
    parser.add_argument("--stages", default=",".join(STAGES), help=f"comma-separated, of {STAGES}")
    parser.add_argument(
        "--config", type=Path, help="P_down's training YAML (configs/train_pdown.yaml)"
    )
    parser.add_argument("--sizes", type=_sizes, default=(100, 200, 400, 800), help="episode counts")
    parser.add_argument("--steps", type=int, default=2000, help="training steps per size")
    parser.add_argument("--every", type=int, default=100, help="validation period [steps]")
    parser.add_argument("--batch-size", type=int, help="override optim.batch_size")
    parser.add_argument("--num-workers", type=int, help="override loader.num_workers")
    parser.add_argument("--ceiling-batches", type=int, default=400, help="batches of fit triples")
    parser.add_argument(
        "--selection-batches", type=int, default=40, help="batches of selection triples"
    )
    parser.add_argument("--cache-dir-train", type=Path, help="run 5's cache of data/dagger")
    parser.add_argument("--cache-dir-val", type=Path, help="run 5's cache of data/cal")
    parser.add_argument(
        "--max-episodes", type=int, default=0, help="held-out episodes probed (0: all)"
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=4, help="torch threads")
    parser.add_argument("--tiny", action="store_true", help="tiny models (dry runs)")
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        raise SystemExit(f"unknown stages {unknown} (of {STAGES})")
    args.out = args.out.expanduser()
    args.run5 = args.run5.expanduser()
    torch.set_num_threads(args.threads)
    study = Study(args)
    status = 0
    try:
        if not study.stage1.is_file():
            raise SystemExit(f"no Stage 1 checkpoint under {study.round_dir / 'stage1'}")
        study.say(f"stage 1 {study.stage1}; device {args.device}; sizes {list(args.sizes)}")
        for stage in STAGES:
            if stage not in stages:
                continue
            started = time.monotonic()
            study.say(f"== stage {stage}")
            STAGE_FUNCTIONS[stage](study)
            study.say(f"== stage {stage}: {time.monotonic() - started:.0f} s")
    except SystemExit as exc:
        study.say(str(exc))
        status = 2
    except Exception:
        traceback.print_exc()
        status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
