# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""The fast loop's inference on each device and precision, set beside the CPU in FP32
(Milestone 14, E0).

For frames a vehicle saw (DAgger shards: block C's Gazebo recordings on the NCP) or synthetic
frames, each decision's model calls run on every *path* (``cpu-fp32``, the reference;
``cuda-fp32``; ``cuda-fp16``; ``cpu-fp16`` for dry runs) as the fast loop makes them, one
sample at a time: :meth:`~brain_vpa.models.SubcorticalModels.encode` of the frame and of the
decision's goal frame (the shard's milestone frame), then
:meth:`~brain_vpa.models.SubcorticalModels.act` with every primitive enabled, the recorded
state, the previous command as the efference copy, the goal feature of the recorded pose and
waypoint, and one seeded noise draw (the same on every path). Against the reference, per path:

* the latent ``z``: the relative error ``||dz|| / ||z||``;
* the gate (Eq. 28): the latent distance to the goal, its change in units of ``tau`` and the
  decisions it moves across ``tau``;
* the thalamus: the class token's relative error and, with a calibration's NOVEL bank, the
  change of ``o_t`` and the decisions it moves across 1;
* the cerebellum: the ensemble dispersion ``sigma`` (Eq. 5), its relative change and the
  decisions it moves across ``sigma_crit`` (the unfiltered value);
* the basal ganglia: the primitive the selector picks (agreement; where they differ, the
  reference's margin between its two best logits);
* the chunk: the largest difference per decision [action units].

Besides, each path's time per decision (encode, act, both; warm, batch one, synchronised on
CUDA), as the fast loop pays it. A path whose device is missing is skipped with the reason
(``--require-cuda`` turns that into a failure, for the NCP's E0 block).

Usage::

    python -m brain_vpa.eval.inference_check --data DIR [--checkpoint PT] [--calibration DIR]
        [--paths cpu-fp32,cuda-fp32,cuda-fp16] [--max-frames 256] [--json OUT]
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from ..basal_ganglia.milestone_fsm import default_threshold
from ..config import StackConfig
from ..contracts.packets import InterfaceSpec
from ..embodiments.quadrotor import planar_goal_features
from ..models import TINY_MODEL, ModelConfig, SubcorticalModels, checkpoint_routing
from ..numerics import KnnScore
from ..runtime.placement import (
    InferencePlacement,
    inference_record,
    model_device,
    model_dtype,
    place_models,
    to_models,
)
from ..training.data import Episode, synthetic_episode
from .missions import seeded_models

__all__ = [
    "PATHS",
    "Frames",
    "PathRun",
    "compare",
    "load_frames",
    "main",
    "render",
    "run_check",
    "run_path",
    "synthetic_frames",
    "time_path",
]

#: The paths a check can run, by name.
PATHS: dict[str, InferencePlacement] = {
    "cpu-fp32": InferencePlacement(),
    "cuda-fp32": InferencePlacement(device="cuda"),
    "cuda-fp16": InferencePlacement(device="cuda", precision="fp16"),
    "cpu-fp16": InferencePlacement(precision="fp16"),
}
REFERENCE = "cpu-fp32"

F64 = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True, eq=False)
class Frames:
    """The inputs of ``n`` decisions (frames ``uint8``, as the shards keep them).

    Attributes:
        views, goals: the decision's frame and its goal frame, ``(n, B_v, C, H, W)``.
        state: ``S_t``, ``(n, d_s)``; a_bar: the previous command, ``(n, d_a)``.
        goal_feature: ``(n, d_goal)``; c_text: ``(n, d_c)``.
        source: where they come from (directory or ``synthetic``).
    """

    views: npt.NDArray[np.uint8]
    goals: npt.NDArray[np.uint8]
    state: npt.NDArray[np.float32]
    a_bar: npt.NDArray[np.float32]
    goal_feature: npt.NDArray[np.float32]
    c_text: npt.NDArray[np.float32]
    source: str

    def __len__(self) -> int:
        return int(self.views.shape[0])


def _episode_rows(episode: Episode, rows: npt.NDArray[np.int64], spec: InterfaceSpec) -> Frames:
    t = len(episode)
    milestone = np.asarray(episode.milestone, dtype=np.int64)
    action = np.asarray(episode.action, dtype=np.float32)
    a_bar = np.where(rows[:, None] > 0, action[np.maximum(rows - 1, 0)], 0.0).astype(np.float32)
    if spec.d_goal_feature and episode.pose is not None and episode.waypoint is not None:
        feature = planar_goal_features(episode.pose[rows], episode.waypoint[rows])
    else:
        feature = np.zeros((len(rows), spec.d_goal_feature), dtype=np.float32)
    return Frames(
        views=np.asarray(episode.views[rows]),
        goals=np.asarray(episode.views[np.clip(milestone[rows], 0, t - 1)]),
        state=np.asarray(episode.state[rows], dtype=np.float32),
        a_bar=a_bar,
        goal_feature=np.asarray(feature, dtype=np.float32),
        c_text=np.repeat(np.asarray(episode.c_text, dtype=np.float32)[None], len(rows), axis=0),
        source="",
    )


def _concat(parts: Sequence[Frames], source: str) -> Frames:
    return Frames(
        **{
            name: np.concatenate([getattr(p, name) for p in parts])
            for name in ("views", "goals", "state", "a_bar", "goal_feature", "c_text")
        },
        source=source,
    )


def load_frames(root: Path, spec: InterfaceSpec, *, max_frames: int) -> Frames:
    """Up to ``max_frames`` decisions from the shards under ``root`` (``*.npz``, sorted),
    spread evenly over the episodes and over each episode's decisions."""
    paths = sorted(Path(root).glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"no .npz episodes under {root}")
    episodes = [Episode.load(path) for path in paths]
    for episode in episodes:
        episode.check(spec)
    per = max(1, max_frames // len(episodes))
    parts = []
    for episode in episodes:
        t = len(episode)
        if t == 0:
            continue
        rows = np.unique(np.linspace(0, t - 1, num=min(per, t)).round().astype(np.int64))
        parts.append(_episode_rows(episode, rows, spec))
    frames = _concat(parts, str(root))
    if len(frames) > max_frames:
        keep = np.linspace(0, len(frames) - 1, num=max_frames).round().astype(np.int64)
        frames = Frames(
            **{
                name: getattr(frames, name)[keep]
                for name in ("views", "goals", "state", "a_bar", "goal_feature", "c_text")
            },
            source=frames.source,
        )
    return frames


def synthetic_frames(spec: InterfaceSpec, n: int, *, seed: int = 0) -> Frames:
    """``n`` decisions of random episodes (dry runs: the content means nothing)."""
    rng = np.random.default_rng(seed)
    episode = synthetic_episode(spec, max(n, 2), rng)
    return dataclasses.replace(
        _episode_rows(episode, np.arange(n, dtype=np.int64), spec), source="synthetic"
    )


@dataclass(slots=True, eq=False)
class PathRun:
    """One path's outputs per decision and its timing.

    Attributes:
        z, cls: latent and class tokens, ``(n, d)``, ``(n, k)``; distance: ``||z - z_goal||``;
        sigma: dispersion; u: the selected primitive; margin: its logit's lead over the
        second best; chunk: ``(n, H, d_a)``; ood: ``o_t`` with a NOVEL bank, else None.
    """

    name: str
    record: dict[str, Any]
    z: F64
    cls: F64
    distance: F64
    sigma: F64
    u: npt.NDArray[np.int64]
    margin: F64
    chunk: F64
    ood: F64 | None = None
    timing: dict[str, Any] = dataclasses.field(default_factory=dict)


def _views(models: SubcorticalModels, frames: npt.NDArray[np.uint8]) -> torch.Tensor:
    return to_models(models, frames.astype(np.float32) / np.float32(255.0))


def run_path(
    name: str,
    models: SubcorticalModels,
    frames: Frames,
    *,
    noise: torch.Tensor,
    euler_steps: int = 2,
    ood: KnnScore | None = None,
) -> PathRun:
    """Every decision of ``frames`` on ``models`` (already placed), one sample at a time."""
    spec = models.spec
    n = len(frames)
    z_out = np.zeros((n, spec.d_latent))
    cls_out: list[F64] = []
    distance, sigma, margin = np.zeros(n), np.zeros(n), np.zeros(n)
    u_out = np.zeros(n, dtype=np.int64)
    chunk = np.zeros((n, spec.horizon_knots, spec.d_action))
    enabled = torch.ones(models.n_primitives, dtype=torch.bool, device=model_device(models))
    noise_here = noise.to(device=model_device(models), dtype=model_dtype(models))
    with torch.no_grad():
        for i in range(n):
            z, cls = models.encode(_views(models, frames.views[i : i + 1]))
            z_goal, _ = models.encode(_views(models, frames.goals[i : i + 1]))
            out = models.act(
                z,
                z_goal,
                to_models(models, frames.c_text[i : i + 1]),
                to_models(models, frames.state[i : i + 1]),
                to_models(models, frames.a_bar[i : i + 1]),
                noise_here,
                enabled=enabled,
                goal_feature=to_models(models, frames.goal_feature[i : i + 1])
                if spec.d_goal_feature
                else None,
                euler_steps=euler_steps,
                n_active=spec.n_ensemble,
            )
            z64 = z[0].double().cpu().numpy()
            z_out[i] = z64
            cls_out.append(cls[0].double().cpu().numpy())
            distance[i] = float(np.linalg.norm(z64 - z_goal[0].double().cpu().numpy()))
            sigma[i] = out.sigma
            u_out[i] = out.u
            logits = np.sort(out.logits.double().cpu().numpy())
            margin[i] = float(logits[-1] - logits[-2]) if logits.shape[0] > 1 else math.inf
            chunk[i] = out.chunk.double().cpu().numpy()
    cls_arr = np.stack(cls_out) if cls_out else np.zeros((0, 0))
    scores = None if ood is None else np.array([ood.score(c) for c in cls_arr])
    return PathRun(
        name,
        inference_record(models),
        z_out,
        cls_arr,
        distance,
        sigma,
        u_out,
        margin,
        chunk,
        scores,
    )


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def time_path(
    models: SubcorticalModels,
    frames: Frames,
    *,
    noise: torch.Tensor,
    repeats: int,
    warm_up: int = 20,
    euler_steps: int = 2,
) -> dict[str, Any]:
    """One decision's time on ``models`` (encode, act, both) over ``repeats`` decisions
    after ``warm_up``, cycling through ``frames`` [us]: median, 99th percentile, largest."""
    spec = models.spec
    device = model_device(models)
    enabled = torch.ones(models.n_primitives, dtype=torch.bool, device=device)
    noise_here = noise.to(device=model_device(models), dtype=model_dtype(models))
    samples: dict[str, list[float]] = {"encode": [], "act": [], "decision": []}
    with torch.no_grad():
        for k in range(warm_up + repeats):
            i = k % len(frames)
            views = _views(models, frames.views[i : i + 1])
            inputs = [to_models(models, getattr(frames, a)[i : i + 1]) for a in ("c_text", "state")]
            a_bar = to_models(models, frames.a_bar[i : i + 1])
            feature = (
                to_models(models, frames.goal_feature[i : i + 1]) if spec.d_goal_feature else None
            )
            _sync(device)
            t0 = time.perf_counter_ns()
            z, cls = models.encode(views)
            z[0].float().cpu()  # the fast loop's host reads of z and the class token
            cls[0].float().cpu()
            t1 = time.perf_counter_ns()
            out = models.act(
                z,
                z,
                inputs[0],
                inputs[1],
                a_bar,
                noise_here,
                enabled=enabled,
                goal_feature=feature,
                euler_steps=euler_steps,
                n_active=spec.n_ensemble,
            )
            out.chunk.double().cpu()
            _sync(device)
            t2 = time.perf_counter_ns()
            if k >= warm_up:
                samples["encode"].append((t1 - t0) / 1e3)
                samples["act"].append((t2 - t1) / 1e3)
                samples["decision"].append((t2 - t0) / 1e3)
    return {
        part: {
            "p50_us": round(float(np.median(values)), 1),
            "p99_us": round(float(np.quantile(values, 0.99)), 1),
            "max_us": round(float(np.max(values)), 1),
        }
        for part, values in samples.items()
    } | {"repeats": repeats, "torch_threads": torch.get_num_threads()}


def _quantiles(values: npt.ArrayLike) -> dict[str, float | None]:
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"p50": None, "p99": None, "max": None}
    return {
        "p50": float(np.median(x)),
        "p99": float(np.quantile(x, 0.99)),
        "max": float(np.max(x)),
    }


def _relative(a: F64, b: F64) -> F64:
    """``||a - b|| / ||a||`` per row (0 where both are 0)."""
    scale = np.linalg.norm(a, axis=-1)
    diff = np.linalg.norm(a - b, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(scale > 0, diff / scale, np.where(diff > 0, np.inf, 0.0))


def compare(ref: PathRun, other: PathRun, *, tau: float, sigma_crit: float) -> dict[str, Any]:
    """``other`` against the reference (see the module docstring)."""
    flips = other.u != ref.u
    out: dict[str, Any] = {
        "decisions": int(ref.z.shape[0]),
        "latent_rel": _quantiles(_relative(ref.z, other.z)),
        "gate_distance_over_tau": _quantiles(np.abs(other.distance - ref.distance) / tau),
        "gate_flips": int(np.sum((ref.distance <= tau) != (other.distance <= tau))),
        "cls_rel": _quantiles(_relative(ref.cls, other.cls)),
        "sigma_rel": _quantiles(
            np.abs(other.sigma - ref.sigma) / np.maximum(np.abs(ref.sigma), 1e-12)
        ),
        "sigma_flips": int(np.sum((ref.sigma >= sigma_crit) != (other.sigma >= sigma_crit))),
        "primitive_agreement": float(np.mean(~flips)) if flips.size else None,
        "primitive_flips": int(np.sum(flips)),
        "margin_at_flips_min": float(np.min(ref.margin[flips])) if flips.any() else None,
        "margin_p01": float(np.quantile(ref.margin, 0.01)) if ref.margin.size else None,
        "chunk_abs": _quantiles(np.abs(other.chunk - ref.chunk).reshape(len(ref.chunk), -1).max(1)),
    }
    if ref.ood is not None and other.ood is not None:
        out["ood_abs"] = _quantiles(np.abs(other.ood - ref.ood))
        out["novel_flips"] = int(np.sum((ref.ood > 1.0) != (other.ood > 1.0)))
    return out


def _load_models(
    spec: InterfaceSpec, stack: StackConfig, checkpoint: Path | None
) -> SubcorticalModels:
    if checkpoint is None:
        return seeded_models(spec, stack)
    payload: dict[str, Any] = torch.load(checkpoint, map_location="cpu", weights_only=True)
    models = SubcorticalModels(spec, stack.model.with_routing(checkpoint_routing(payload)))
    models.load_checkpoint(payload)
    return models.eval()


def run_check(
    frames: Frames,
    models: SubcorticalModels,
    *,
    paths: Sequence[str],
    stack: StackConfig,
    ood: KnnScore | None = None,
    timing_repeats: int = 200,
    seed: int = 0,
    require: bool = False,
) -> dict[str, Any]:
    """Every path in ``paths`` on ``frames``, against the reference (see the module
    docstring). ``models`` are the reference's (CPU, FP32); each path gets a copy."""
    unknown = [p for p in paths if p not in PATHS]
    if unknown:
        raise ValueError(f"unknown paths {unknown}; known: {', '.join(PATHS)}")
    names = [REFERENCE, *(p for p in paths if p != REFERENCE)]
    spec = models.spec
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn((1, spec.horizon_knots, spec.d_action), generator=generator)
    scale = float(models.latent_scale.item())
    fast = stack.fast
    tau = (
        fast.gate_threshold
        if fast.gate_threshold is not None
        else default_threshold(fast.gate_kappa, spec.d_latent, scale)
    )
    runs: dict[str, PathRun] = {}
    skipped: dict[str, str] = {}
    for name in names:
        placement = PATHS[name]
        if placement.torch_device.type == "cuda" and not torch.cuda.is_available():
            if require:
                raise RuntimeError(f"{name}: no CUDA device (torch {torch.__version__})")
            skipped[name] = "no CUDA device"
            continue
        placed = place_models(copy.deepcopy(models), placement)
        device = model_device(placed)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)  # each path's own peak
        run = run_path(name, placed, frames, noise=noise, ood=ood)
        run.timing = time_path(placed, frames, noise=noise, repeats=timing_repeats)
        run.record = inference_record(placed)  # after the runs: the GPU memory they held
        runs[name] = run
        del placed
    ref = runs[REFERENCE]
    return {
        "source": frames.source,
        "decisions": len(frames),
        "tau": tau,
        "sigma_crit": fast.sigma_crit,
        "novel_bank": ood is not None,
        "paths": {name: {"record": r.record, "timing": r.timing} for name, r in runs.items()},
        "skipped": skipped,
        "comparisons": {
            name: compare(ref, run, tau=tau, sigma_crit=fast.sigma_crit)
            for name, run in runs.items()
            if name != REFERENCE
        },
    }


def _g(value: float | None, spec: str = ".2e") -> str:
    return "-" if value is None else format(value, spec)


def render(result: dict[str, Any], *, title: str = "") -> str:
    """The check as text to paste back."""
    lines = [
        f"inference check{': ' + title if title else ''} ({result['decisions']} decisions from "
        f"{result['source']}; tau {result['tau']:.4g}, sigma_crit {result['sigma_crit']:g}"
        f"{', NOVEL bank' if result['novel_bank'] else ''})",
        "path | device dtype | encode p50/p99 ms | act p50/p99 ms | decision p50/p99/max ms | GPU MB",
    ]
    for name, path in result["paths"].items():
        t, rec = path["timing"], path["record"]
        lines.append(
            f"{name} | {rec['device']} {rec['dtype']} | "
            f"{t['encode']['p50_us'] / 1e3:.2f}/{t['encode']['p99_us'] / 1e3:.2f} | "
            f"{t['act']['p50_us'] / 1e3:.2f}/{t['act']['p99_us'] / 1e3:.2f} | "
            f"{t['decision']['p50_us'] / 1e3:.2f}/{t['decision']['p99_us'] / 1e3:.2f}/"
            f"{t['decision']['max_us'] / 1e3:.2f} | {rec.get('max_allocated_mb', '-')}"
        )
    for name, reason in result["skipped"].items():
        lines.append(f"{name}: skipped ({reason})")
    lines.append(
        f"against {REFERENCE}: latent rel p99/max | gate |d dist|/tau max, flips | cls rel max | "
        "sigma rel max, flips | primitive agree, flips (min margin) | chunk max | o_t max, flips"
    )
    for name, c in result["comparisons"].items():
        ood = f"{_g(c['ood_abs']['max'])}, {c['novel_flips']}" if "ood_abs" in c else "- (no bank)"
        agree = c["primitive_agreement"]
        lines.append(
            f"{name} | {_g(c['latent_rel']['p99'])}/{_g(c['latent_rel']['max'])} | "
            f"{_g(c['gate_distance_over_tau']['max'])}, {c['gate_flips']} | "
            f"{_g(c['cls_rel']['max'])} | {_g(c['sigma_rel']['max'])}, {c['sigma_flips']} | "
            f"{'-' if agree is None else f'{agree:.4f}'}, {c['primitive_flips']} "
            f"({_g(c['margin_at_flips_min'])}) | {_g(c['chunk_abs']['max'])} | {ood}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m brain_vpa.eval.inference_check", description=__doc__.split("\n")[0]
    )
    parser.add_argument("--data", type=Path, help="a directory of DAgger shards (*.npz)")
    parser.add_argument(
        "--synthetic", type=int, metavar="N", help="N synthetic decisions instead of --data"
    )
    parser.add_argument("--checkpoint", type=Path, help="models.pt (default: seeded weights)")
    parser.add_argument("--tiny", action="store_true", help="tiny models (dry runs)")
    parser.add_argument("--stack-config", type=Path, help="stack YAML (tau, sigma_crit)")
    parser.add_argument(
        "--calibration",
        type=Path,
        help="directory written by brain-vpa-calibrate: its tau, sigma_crit and NOVEL bank",
    )
    parser.add_argument(
        "--paths",
        default="cpu-fp32,cuda-fp32,cuda-fp16",
        help=f"comma-separated paths (of {', '.join(PATHS)}); {REFERENCE} is always run",
    )
    parser.add_argument("--max-frames", type=int, default=256)
    parser.add_argument("--timing-repeats", type=int, default=200)
    parser.add_argument("--threads", type=int, default=1, help="torch threads (default 1)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the noise draw")
    parser.add_argument(
        "--require-cuda", action="store_true", help="fail when a CUDA path cannot run"
    )
    parser.add_argument("--title", default="", help="a label for the text summary")
    parser.add_argument("--json", type=Path, help="where to write the result")
    args = parser.parse_args(argv)
    if (args.data is None) == (args.synthetic is None):
        raise SystemExit("give --data or --synthetic")
    if args.max_frames < 1 or args.timing_repeats < 1 or args.threads < 1:
        raise SystemExit("--max-frames, --timing-repeats and --threads must be positive")
    torch.set_num_threads(args.threads)
    stack = StackConfig.from_yaml(args.stack_config) if args.stack_config else StackConfig()
    if args.tiny:
        stack = dataclasses.replace(stack, model=ModelConfig(**TINY_MODEL))
    ood: KnnScore | None = None
    if args.calibration is not None:
        from ..app.calibration import load_calibration

        calibration = load_calibration(args.calibration)
        stack = calibration.apply(stack)
        ood = calibration.ood_knn
    spec = stack.spec()
    frames = (
        synthetic_frames(spec, args.synthetic, seed=args.seed)
        if args.synthetic is not None
        else load_frames(args.data, spec, max_frames=args.max_frames)
    )
    models = _load_models(spec, stack, args.checkpoint)
    try:
        result = run_check(
            frames,
            models,
            paths=[p.strip() for p in args.paths.split(",") if p.strip()],
            stack=stack,
            ood=ood,
            timing_repeats=args.timing_repeats,
            seed=args.seed,
            require=args.require_cuda,
        )
    except (RuntimeError, ValueError) as exc:
        print(f"inference check: {exc}", file=sys.stderr)
        return 1
    result["checkpoint"] = None if args.checkpoint is None else str(args.checkpoint)
    result["torch"] = torch.__version__
    text = render(result, title=args.title)
    print(text)
    if args.json is not None:
        args.json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
