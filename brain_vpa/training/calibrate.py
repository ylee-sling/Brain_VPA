# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Calibration and readiness tools (run after training, before any closed-loop test).

* ``identify_delay``: fits the dead time ``T_dead`` and the first-order lag ``T_lag`` of the
  velocity loop from a logged command and response (remedy S2; inputs of Proposition 4).
* split-conformal gate threshold ``tau`` (Lemma 1) from held-out episodes; a threshold that
  is not positive (held-out frames identical to their milestone frame) is left out with a
  warning, so the stack keeps its variance-scaled default ``tau*``;
* dispersion thresholds ``sigma_lo`` and ``sigma_crit`` as quantiles of the statistic the
  amygdala compares: the filtered dispersion of Eq. (5), replayed over whole held-out
  episodes from zero as in a mission, standstill and hold decisions included. The release
  rate ``alpha_sigma`` is written with them;
* k-NN banks for the latent support test (G1) and the thalamic OOD score (G2);
* decision-latency profile of this machine for the governor's configuration set.

Thresholds are never transferred between domains (S3): rerun this on data from the domain
the stack will run in.

Launch::

    brain-vpa-calibrate --checkpoint runs/stage2/models.pt --data /data/brain_vpa/val \\
        --out runs/calibration --profile-latency 200 --delay-log logs/step_response.npz
"""

from __future__ import annotations

import argparse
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
import yaml

from ..amygdala.attenuation import AttenuationConfig
from ..basal_ganglia.milestone_fsm import conformal_threshold
from ..cerebellum.forward import dispersion, filter_dispersion
from ..models import TINY_MODEL, ModelConfig, SubcorticalModels, checkpoint_routing
from ..numerics import KnnScore
from .common import resolve_spec
from .data import Episode, EpisodeSet, synthetic_episodes
from .shards import cached_episodes

__all__ = [
    "CalibrationResult",
    "DelayModel",
    "calibrate_from_episodes",
    "dispersion_profile",
    "gate_scores",
    "identify_delay",
    "main",
    "profile_latency",
]

F64 = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class DelayModel:
    """First-order lag with dead time: ``T_lag v'(t) = u(t - T_dead) - v(t)``.

    Attributes:
        t_dead_us, t_lag_us: identified delays [us].
        residual: root-mean-square one-step prediction error in the units of the response.
    """

    t_dead_us: int
    t_lag_us: int
    residual: float


def identify_delay(
    t_us: npt.NDArray[Any],
    command: npt.NDArray[Any],
    response: npt.NDArray[Any],
    *,
    max_dead_us: int = 1_000_000,
) -> DelayModel:
    """Fit ``T_dead`` and ``T_lag`` to a uniformly sampled command/response log.

    The lag equation is discretised exactly for a command held over a sample,
    ``v[k+1] = a v[k] + (1 - a) u[k - n]`` with ``a = exp(-dt / T_lag)``. For each dead time
    ``n dt`` the coefficient ``a`` follows from least squares; the pair with the smallest
    residual is returned. The log must excite the loop (steps or a chirp).
    """
    times = np.asarray(t_us, dtype=np.int64)
    u = np.asarray(command, dtype=np.float64)
    v = np.asarray(response, dtype=np.float64)
    if not (times.shape == u.shape == v.shape) or times.ndim != 1 or times.shape[0] < 16:
        raise ValueError("need three equally long vectors with at least 16 samples")
    steps = np.diff(times)
    dt_us = int(np.median(steps))
    if dt_us <= 0 or int(np.abs(steps - dt_us).max()) > dt_us // 10:
        raise ValueError("the log must be uniformly sampled")
    best: tuple[float, int, float] | None = None
    for n in range(max_dead_us // dt_us + 1):
        if v.shape[0] - 1 - n < 8:
            break
        now, nxt = v[n:-1], v[n + 1 :]
        delayed = u[: v.shape[0] - 1 - n]
        # v[k+1] - u[k-n] = a (v[k] - u[k-n])
        x, y = now - delayed, nxt - delayed
        denominator = float(x @ x)
        if denominator <= 1e-12:
            continue
        a = min(max(float(x @ y) / denominator, 0.0), 1.0 - 1e-9)
        residual = float(np.sqrt(np.mean((y - a * x) ** 2)))
        if best is None or residual < best[0] - 1e-12:
            best = (residual, n, a)
    if best is None:
        raise ValueError("the command never differs from the response: nothing to identify")
    residual, n, a = best
    t_lag_us = 0 if a <= 0.0 else round(-dt_us / math.log(a))
    return DelayModel(t_dead_us=n * dt_us, t_lag_us=t_lag_us, residual=residual)


def _host(value: torch.Tensor) -> npt.NDArray[Any]:
    """``value`` as a host array, from any device."""
    out: npt.NDArray[Any] = value.detach().cpu().numpy()
    return out


@torch.no_grad()
def gate_scores(
    models: SubcorticalModels,
    data: EpisodeSet,
    *,
    batches: int,
    batch_size: int,
    rng: np.random.Generator,
) -> tuple[F64, F64, F64, npt.NDArray[np.float32]]:
    """Encode held-out samples and return the nonconformity scores ``||z_t - z_g||_2`` of
    states that have not reached their milestone (the sampler only draws steps at least
    ``max(nu, H)`` decisions before the end of an episode), the ensemble dispersion, the
    latents and the class tokens."""
    scores, sigmas, latents, tokens = [], [], [], []
    scale = float(models.latent_scale.item())
    device = models.latent_scale.device
    stream = data.batches(batch_size, rng)
    for _ in range(batches):
        batch = next(stream).to(device)
        z, cls = models.encode(batch.views)
        z_goal, _ = models.encode(batch.views_goal)
        heads = models.predict(z, batch.u, batch.a_bar)
        sigmas.append(_host(dispersion(heads, scale).double()))
        latents.append(_host(z.double()))
        tokens.append(_host(cls.float()))
        scores.append(_host(torch.linalg.vector_norm(z - z_goal, dim=-1).double()))
    return (
        np.concatenate(scores),
        np.concatenate(sigmas),
        np.concatenate(latents),
        np.concatenate(tokens),
    )


@torch.no_grad()
def dispersion_profile(
    models: SubcorticalModels,
    episodes: Sequence[Episode],
    *,
    alpha_sigma: float,
    batch_size: int = 64,
    max_decisions: int = 20_000,
) -> tuple[F64, F64]:
    """Dispersion of every decision of whole held-out episodes, raw and filtered.

    The amygdala compares the filtered dispersion of Eq. (5) with ``sigma_lo`` and
    ``sigma_crit``: a peak-holding filter that starts from zero at the start of a mission and
    is fed, decision after decision, with the dispersion of the forward heads on
    ``(z_t, u_t, a_bar_t)``. Each episode is replayed in decision order through the same filter
    (:func:`~brain_vpa.cerebellum.forward.filter_dispersion`), standstill and hold decisions
    included, so that quantiles of the result describe the statistic the runtime acts on.
    Whole episodes are taken in order until ``max_decisions`` is reached (at least one).

    Returns:
        ``(sigma, sigma_bar)``: raw and filtered dispersion, each ``(N,)`` float64.
    """
    if batch_size < 1 or max_decisions < 1:
        raise ValueError("batch_size and max_decisions must be positive")
    scale = float(models.latent_scale.item())
    device = models.latent_scale.device
    raw: list[F64] = []
    filtered: list[F64] = []
    used = 0
    for episode in episodes:
        if used >= max_decisions:
            break
        length = len(episode)
        sigma = np.empty(length, dtype=np.float64)
        for start in range(0, length, batch_size):
            stop = min(start + batch_size, length)
            frames = torch.from_numpy(np.array(episode.views[start:stop]))  # a writable copy
            views = frames.to(device).float().div_(255.0)  # the transform of Batch.to
            # Copies: the arrays of a memory-mapped shard are read-only.
            u = torch.from_numpy(np.array(episode.u[start:stop], dtype=np.int64)).to(device)
            command = np.array(episode.action[start:stop], dtype=np.float32)
            z, _ = models.encode(views)
            heads = models.predict(z, u, torch.from_numpy(command).to(device))
            sigma[start:stop] = _host(dispersion(heads, scale).double())
        raw.append(sigma)
        filtered.append(filter_dispersion(sigma, alpha_sigma))
        used += length
    if not raw:
        raise ValueError("no episodes to profile")
    return np.concatenate(raw), np.concatenate(filtered)


def profile_latency(models: SubcorticalModels, *, repeats: int, seed: int = 0) -> dict[str, Any]:
    """Wall-clock latency of one decision (encode, select, predict, solve) on this machine,
    for each ``(K, n_e)``: median and 99th percentile [us]. Run it on the target board in the
    power mode of interest; the numbers of a workstation say nothing about a Jetson."""
    spec = models.spec
    device = models.latent_scale.device
    generator = torch.Generator().manual_seed(seed)  # CPU stream: the same inputs on any device
    views = torch.rand((1, spec.n_views, *spec.obs_shape), generator=generator).to(device)
    state = torch.zeros(1, spec.d_state, device=device)
    a_bar = torch.zeros(1, spec.d_action, device=device)
    c_text = torch.zeros(1, spec.d_text, device=device)
    noise = torch.randn((1, spec.horizon_knots, spec.d_action), generator=generator).to(device)
    goal_feature = (
        torch.zeros(1, spec.d_goal_feature, device=device) if spec.d_goal_feature else None
    )
    enabled = torch.ones(models.n_primitives, dtype=torch.bool, device=device)

    def settle() -> None:  # CUDA launches are asynchronous: wait before reading the clock
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    out: dict[str, Any] = {}
    with torch.no_grad():
        for k in (1, 2):
            for n_e in sorted({min(3, spec.n_ensemble), spec.n_ensemble}):
                samples = []
                for _ in range(repeats):
                    settle()
                    start = time.perf_counter_ns()
                    z, _ = models.encode(views)
                    models.act(
                        z, z, c_text, state, a_bar, noise,
                        enabled=enabled, goal_feature=goal_feature, euler_steps=k, n_active=n_e,
                    )  # fmt: skip
                    settle()
                    samples.append((time.perf_counter_ns() - start) / 1_000.0)
                out[f"K{k}_ne{n_e}"] = {
                    "median_us": round(float(np.median(samples))),
                    "p99_us": round(float(np.quantile(samples, 0.99))),
                }
    return out


@dataclass(frozen=True, slots=True, eq=False)
class CalibrationResult:
    """What :func:`calibrate_from_episodes` computed.

    Attributes:
        overrides: a mapping that overrides ``StackConfig`` fields (``calibration.yaml``).
        arrays: the arrays of ``calibration.npz`` (k-NN banks and their scales, the gate
            scores, the raw and filtered dispersion profile).
        warnings: thresholds that were left out, and why.
    """

    overrides: dict[str, Any]
    arrays: dict[str, Any]
    warnings: tuple[str, ...]


def calibrate_from_episodes(
    models: SubcorticalModels,
    data: EpisodeSet,
    *,
    eps: float = 0.05,
    sigma_quantiles: tuple[float, float] = (0.90, 0.99),
    alpha_sigma: float = AttenuationConfig().alpha_sigma,
    batches: int = 16,
    batch_size: int = 32,
    max_decisions: int = 20_000,
    seed: int = 0,
) -> CalibrationResult:
    """Compute the calibrated thresholds and the k-NN banks.

    Args:
        eps: false-pass level of Lemma 1.
        sigma_quantiles: quantiles of the filtered dispersion that become ``sigma_lo`` and
            ``sigma_crit``.
        alpha_sigma: release rate of the runtime filter of Eq. (5); written with the
            thresholds, so that the stack filters with the constant they were set for.
        batches, batch_size: samples for the gate scores and the k-NN banks.
        max_decisions: decisions of the dispersion profile (whole episodes, in order).
    """
    rng = np.random.default_rng(seed)
    spec_dtype = models.spec.latent_dtype
    scores, _, latents, tokens = gate_scores(
        models, data, batches=batches, batch_size=batch_size, rng=rng
    )
    warnings: list[str] = []
    tau = conformal_threshold(scores, eps)
    fast: dict[str, Any] = {}
    if math.isfinite(tau) and tau > 0.0:
        fast["gate_threshold"] = float(tau)
    else:
        zero = float(np.mean(scores <= 0.0))
        warnings.append(
            f"conformal gate threshold tau = {tau:.6g} is not positive: {zero:.0%} of the "
            "held-out distances ||z_t - z_g|| are zero (frames identical to their milestone "
            "frame), so the latent gate cannot separate them. fast.gate_threshold is left "
            "out and the stack keeps its default tau* = gate_kappa sqrt(2 d) gamma_bar*; gate "
            "geometrically (runtime option preconditions) or calibrate on distinguishable "
            "frames."
        )
    # Goal latents travel as FP16 on the D-bus; the bank holds the same representable values,
    # so that a retrieved goal is a bank entry exactly.
    latents = latents.astype(spec_dtype).astype(np.float64)
    sigma, sigma_bar = dispersion_profile(
        models,
        data.episodes,
        alpha_sigma=alpha_sigma,
        batch_size=max(batch_size, 64),
        max_decisions=max_decisions,
    )
    sigma_lo, sigma_crit = (float(np.quantile(sigma_bar, q)) for q in sigma_quantiles)
    if sigma_crit <= sigma_lo:
        sigma_crit = sigma_lo * 1.5 + 1e-6
    k = min(5, latents.shape[0] - 1)

    # The scale is never below the FP16 resolution of the stored features.
    def resolution(x: npt.NDArray[Any]) -> float:
        return float(np.abs(x).max()) * 2.0**-10 * math.sqrt(x.shape[1]) + 1e-12

    support = KnnScore(latents, k=k, min_scale=resolution(latents))
    ood = KnnScore(tokens, k=k, min_scale=resolution(tokens))
    overrides: dict[str, Any] = {
        "attenuation": {
            "sigma_lo": sigma_lo,
            "sigma_crit": sigma_crit,
            "alpha_sigma": float(alpha_sigma),
        },
    }
    if fast:
        overrides["fast"] = fast
    arrays: dict[str, Any] = {
        "support_bank": latents.astype(np.float32),
        "support_scale": np.array(support.scale),
        "ood_bank": tokens.astype(np.float32),
        "ood_scale": np.array(ood.scale),
        "gate_scores": scores,
        "eps": np.array(eps),
        "sigma_raw": sigma,
        "sigma_bar": sigma_bar,
    }
    return CalibrationResult(overrides, arrays, tuple(warnings))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Brain-VPA calibration and readiness tools")
    parser.add_argument("--checkpoint", type=Path, help="models.pt of stage 2")
    parser.add_argument("--data", type=Path, help="held-out episodes (.npz directory)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--tiny", action="store_true", help="tiny model, for smoke tests")
    parser.add_argument("--eps", type=float, default=0.05, help="false-pass level of Lemma 1")
    parser.add_argument(
        "--alpha-sigma",
        type=float,
        default=AttenuationConfig().alpha_sigma,
        help="release rate of the dispersion filter (Eq. 5) the thresholds are set for",
    )
    parser.add_argument(
        "--max-decisions",
        type=int,
        default=20_000,
        help="decisions of whole held-out episodes in the dispersion profile",
    )
    parser.add_argument("--delay-log", type=Path, help=".npz with t_us, command, response")
    parser.add_argument("--profile-latency", type=int, default=0, metavar="N")
    parser.add_argument("--embodiment", default="quadrotor_px4_sitl")
    parser.add_argument("--device", default="cpu", help="torch device of the models")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        help="memory-mapped cache of --data (default DATA/.brain_vpa_cache)",
    )
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    spec = resolve_spec(args.embodiment)
    cfg = ModelConfig(**TINY_MODEL) if args.tiny else ModelConfig()
    payload: dict[str, Any] | None = None
    if args.checkpoint is not None:
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        # The checkpoint decides how its solver output is decoded (K1, K2).
        cfg = cfg.with_routing(checkpoint_routing(payload))
    models = SubcorticalModels(spec, cfg)
    if payload is not None:
        models.load_checkpoint(payload)
    models.to(torch.device(args.device)).eval()
    summary: dict[str, Any] = {}
    if args.delay_log is not None:
        with np.load(args.delay_log) as log:
            delay = identify_delay(log["t_us"], log["command"], log["response"])
        summary["delay"] = {
            "t_dead_us": delay.t_dead_us,
            "t_lag_us": delay.t_lag_us,
            "residual": delay.residual,
        }
    if args.synthetic or args.data is not None:
        episodes = (
            synthetic_episodes(spec, n_episodes=4, length=48, seed=1)
            if args.synthetic
            else cached_episodes(args.data, spec, cache_dir=args.cache_dir, progress=print)
        )
        data = EpisodeSet(episodes, spec, nu=cfg.nu)
        result = calibrate_from_episodes(
            models,
            data,
            eps=args.eps,
            alpha_sigma=args.alpha_sigma,
            max_decisions=args.max_decisions,
        )
        for warning in result.warnings:
            print(f"warning: {warning}", file=sys.stderr)
        (args.out / "calibration.yaml").write_text(
            yaml.safe_dump(result.overrides), encoding="utf-8"
        )
        np.savez(args.out / "calibration.npz", **result.arrays)
        summary["thresholds"] = result.overrides
        summary["warnings"] = list(result.warnings)
        profile = result.arrays["sigma_bar"]
        summary["dispersion"] = {
            "decisions": int(profile.shape[0]),
            "raw_quantiles": [
                float(np.quantile(result.arrays["sigma_raw"], q)) for q in (0.9, 0.99)
            ],
            "filtered_quantiles": [float(np.quantile(profile, q)) for q in (0.9, 0.99)],
        }
    if args.profile_latency > 0:
        summary["latency"] = profile_latency(models, repeats=args.profile_latency)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
