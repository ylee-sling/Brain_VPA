# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 6 verification: training pipelines, calibration, the end-to-end app.

Gates: Proposition 6 (rows P6-a to P6-d), Proposition 7 (rows P7-a to P7-g), Eq. (30), the
anti-copycat suite K1-K5, plant-delay identification, and one-step smoke runs of Stage 1,
Stage 2, calibration, the closed-loop runtime and the consolidation command on synthetic data.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from conftest import rng_for

from brain_vpa.app import consolidate as consolidate_cli
from brain_vpa.app import run_brain_vpa
from brain_vpa.cerebellum.forward import ensemble_mean
from brain_vpa.config import StackConfig
from brain_vpa.contracts import InterfaceSpec
from brain_vpa.embodiments.quadrotor import MockQuadConfig, MockQuadrotor
from brain_vpa.hippocampus.swr.registry import Registry
from brain_vpa.models import TINY_MODEL, ModelConfig, SubcorticalModels
from brain_vpa.training import calibrate, train_stage1_jepa, train_stage2_flow
from brain_vpa.training.calibrate import identify_delay, profile_latency
from brain_vpa.training.common import OptimConfig, Stage1Config, Stage2Config, cosine_lr
from brain_vpa.training.data import (
    Episode,
    EpisodeSet,
    load_episodes,
    synthetic_episodes,
    write_synthetic_dataset,
)
from brain_vpa.training.losses import (
    bilipschitz_loss,
    copycat_swap_test,
    euler_chunk,
    fel_loss,
    flow_matching_loss,
    innovation_scale,
    perturb_command,
    swap_loss,
    tail_start_knot,
)
from brain_vpa.training.vicreg import (
    LatentQueue,
    VicRegConfig,
    batch_covariance,
    covariance_floor,
    covariance_penalty,
    effective_rank,
    grouped_covariance_penalty,
    regulariser,
    split_covariance_penalty,
    variance_hinge,
)
from brain_vpa.verification.report import build_report
from brain_vpa.verification.suites import LockstepSuite

D, B, GAMMA, EPS = 256, 64, 1.0, 1e-4
SE_TOL = 4.0


# ===========================================================================
# NumPy references (as in the paper's verification script)
# ===========================================================================
def _cov(z: np.ndarray) -> np.ndarray:
    zc = z - z.mean(axis=0)
    return zc.T @ zc / (z.shape[0] - 1)


def _c(c: np.ndarray) -> float:
    return float((np.sum(c * c) - np.sum(np.diag(c) ** 2)) / c.shape[0])


def _v(c: np.ndarray) -> float:
    return float(np.mean(np.maximum(0.0, GAMMA - np.sqrt(np.diag(c) + EPS))))


def _c_split(z: np.ndarray) -> float:
    half = z.shape[0] // 2
    a, b = _cov(z[:half]), _cov(z[half:])
    return float((np.sum(a * b) - np.sum(np.diag(a) * np.diag(b))) / z.shape[1])


def _mean_se(values: list[float]) -> tuple[float, float]:
    x = np.asarray(values)
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(x.size))


def _tight_batch(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """A rank-63 batch with v(Z) = 0 whose covariance is an equal-norm tight frame."""
    rho, s2 = B - 1, GAMMA**2 - EPS
    j = np.arange(D)
    cols = [np.full(D, 1.0 / math.sqrt(D))]
    for m in range(1, (rho - 1) // 2 + 1):
        cols += [
            math.sqrt(2.0 / D) * np.cos(2 * math.pi * m * j / D),
            math.sqrt(2.0 / D) * np.sin(2 * math.pi * m * j / D),
        ]
    frame = np.column_stack(cols)
    q, _ = np.linalg.qr(np.column_stack([np.ones(B), rng.standard_normal((B, B - 1))]))
    u = q[:, 1:]
    return math.sqrt(B - 1) * math.sqrt(s2 * D / rho) * u @ frame.T, u


# ===========================================================================
# Proposition 6: mini-batch floor of the covariance penalty
# ===========================================================================
def test_covariance_floor_rows_P6_a_to_P6_c() -> None:
    floor = covariance_floor(B, D, gamma=GAMMA, eps=EPS)
    assert (
        f"{floor:.2f}" == "3.06" and covariance_floor(257, 256) == 0.0
    )  # the conflict needs B <= d
    rng = rng_for(5, 0)
    tight, _ = _tight_batch(rng)
    z = torch.from_numpy(tight)
    assert float(variance_hinge(z, gamma=GAMMA, eps=EPS)) <= 1e-12
    assert int(np.linalg.matrix_rank(_cov(tight))) == B - 1
    assert float(covariance_penalty(z)) == pytest.approx(
        floor, abs=1e-9
    )  # P6-b: the floor is attained
    lowest = math.inf
    s2 = GAMMA**2 - EPS
    for i in range(60):  # P6-c: batches with v(Z) = 0 never go below it
        raw = (
            rng.standard_normal((B, D)) * rng.uniform(0.5, 2.0, D)
            if i % 2
            else tight + 10 ** rng.uniform(-3, -1) * rng.standard_normal((B, D))
        )
        lifted = raw * np.sqrt(np.maximum(s2 / np.diag(_cov(raw)), 1.0))
        t = torch.from_numpy(lifted)
        assert float(variance_hinge(t, gamma=GAMMA, eps=EPS)) <= 1e-12
        lowest = min(lowest, float(covariance_penalty(t)) - floor)
    assert lowest >= -1e-9


def test_plain_penalty_is_biased_and_split_estimator_is_not_rows_P6_d_P7_a_to_P7_c() -> None:
    rng = rng_for(5, 1)
    plain, split = [], []
    for _ in range(500):
        z = torch.from_numpy(rng.standard_normal((B, D)))
        plain.append(float(covariance_penalty(z)))
        split.append(float(split_covariance_penalty(z)))
    mean, se = _mean_se(plain)
    theory = (D - 1) / (B - 1)
    assert (
        f"{theory:.2f}" == "4.05" and abs(mean - theory) <= SE_TOL * se
    )  # P6-d: pure sampling noise
    mean, se = _mean_se(split)
    assert abs(mean) <= SE_TOL * se  # P7-a: zero for a decorrelated population
    rng = rng_for(5, 2)
    mix = np.eye(D) + 0.05 * rng.standard_normal((D, D))
    mix = mix / np.sqrt(np.sum(mix * mix, axis=1))[:, None]
    sigma = mix @ mix.T
    true = (np.sum(sigma * sigma) - D) / D
    wishart = true * (1 + 1 / (B - 1)) + (D - 1) / (B - 1)
    plain, split = [], []
    for _ in range(500):
        z = torch.from_numpy(rng.standard_normal((B, D)) @ mix.T)
        plain.append(float(covariance_penalty(z)))
        split.append(float(split_covariance_penalty(z)))
    mean, se = _mean_se(split)
    assert abs(mean - true) <= SE_TOL * se  # P7-b: unbiased for the population penalty
    mean, se = _mean_se(plain)
    assert abs(mean - wishart) <= SE_TOL * se and mean - true > 3.0  # P7-c
    uniform = [
        float(
            split_covariance_penalty(
                torch.from_numpy((rng.uniform(-1, 1, (B, D)) * math.sqrt(3.0)) @ mix.T)
            )
        )
        for _ in range(500)
    ]
    mean, se = _mean_se(uniform)
    assert abs(mean - true) <= SE_TOL * se  # P7-d: no Gaussian assumption


def test_split_estimator_edges_queue_rank_and_groups_rows_P7_e_to_P7_g() -> None:
    rng = rng_for(5, 4)
    small = np.eye(8) + 0.3 * rng.standard_normal((8, 8))
    sig8 = small @ small.T
    true8 = (np.sum(sig8 * sig8) - np.sum(np.diag(sig8) ** 2)) / 8
    for size in (4, 5):  # P7-e: halves of 2 + 2 and 2 + 3 samples
        batches = rng.standard_normal((60_000, size, 8)) @ small.T
        half = size // 2

        def cov(x: np.ndarray) -> np.ndarray:
            xc = x - x.mean(axis=1, keepdims=True)
            return np.einsum("nbi,nbj->nij", xc, xc) / (x.shape[1] - 1)

        product = cov(batches[:, :half]) * cov(batches[:, half:])
        estimates = (product.sum(axis=(1, 2)) - np.einsum("nii->n", product)) / 8
        mean, se = float(estimates.mean()), float(estimates.std(ddof=1) / math.sqrt(estimates.size))
        assert abs(mean - true8) <= SE_TOL * se
        assert float(split_covariance_penalty(torch.from_numpy(batches[0]))) == pytest.approx(
            estimates[0]
        )
    with pytest.raises(ValueError, match="at least four"):
        split_covariance_penalty(torch.zeros(3, 8))
    # P7-f: a queue of Q batches has full rank from Q = ceil((d + 1) / B) = 5 on.
    assert LatentQueue.min_batches(B, D) == 5
    rng = rng_for(5, 5)
    ranks = []
    for q in (3, 4):  # with the current batch: 4 and 5 batches in the covariance
        queue = LatentQueue(q, B, D)
        for _ in range(q + 2):  # more pushes than capacity: the oldest are dropped
            queue.push(torch.from_numpy(rng.standard_normal((B, D))).float())
        assert len(queue) == q * B
        joint = torch.cat([torch.from_numpy(rng.standard_normal((B, D))).float(), queue.contents()])
        ranks.append(int(torch.linalg.matrix_rank(batch_covariance(joint.double()))))
    assert ranks == [4 * B - 1, D]
    # P7-g: eight groups of 32 can be decorrelated exactly by a rank-63 batch.
    rng = rng_for(5, 6)
    _, u = _tight_batch(rng)
    z = np.zeros((B, D))
    for g in range(8):
        basis, _ = np.linalg.qr(rng.standard_normal((B - 1, 32)))
        z[:, g * 32 : (g + 1) * 32] = math.sqrt(B - 1) * math.sqrt(GAMMA**2 - EPS) * u @ basis
    c = _cov(z)
    within = max(
        float(
            np.max(
                np.abs(
                    c[g * 32 : (g + 1) * 32, g * 32 : (g + 1) * 32]
                    - np.diag(np.diag(c)[g * 32 : (g + 1) * 32])
                )
            )
        )
        for g in range(8)
    )
    assert within < 1e-9 and _v(c) <= 1e-12 and _c(c) > covariance_floor(B, D) - 1e-9


def test_regulariser_implementations_gradients_and_queue() -> None:
    rng = rng_for(5, 7)
    raw = rng.standard_normal((B, D)) * rng.uniform(0.3, 1.5, D)
    z = torch.from_numpy(raw).requires_grad_(True)
    assert float(variance_hinge(z.detach(), gamma=GAMMA, eps=EPS)) == pytest.approx(_v(_cov(raw)))
    assert float(covariance_penalty(z.detach())) == pytest.approx(_c(_cov(raw)))
    assert float(split_covariance_penalty(z.detach())) == pytest.approx(_c_split(raw))
    split_covariance_penalty(z).backward()  # type: ignore[no-untyped-call]
    assert (
        z.grad is not None and bool(torch.isfinite(z.grad).all()) and float(z.grad.abs().sum()) > 0
    )
    generator = torch.Generator().manual_seed(0)
    full = grouped_covariance_penalty(z.detach(), group_size=D, generator=generator)
    assert float(full) == pytest.approx(_c(_cov(raw)))  # one group of d is the plain penalty
    grouped = [
        float(grouped_covariance_penalty(z.detach(), group_size=32, generator=generator))
        for _ in range(200)
    ]
    assert np.mean(grouped) == pytest.approx(
        _c(_cov(raw)) * 31 / 255, rel=0.05
    )  # pairs covered in expectation
    assert len(set(grouped)) > 100  # the partition is redrawn on every call
    queue = LatentQueue(5, B, D)
    stored = torch.from_numpy(rng.standard_normal((2 * B, D))).float().requires_grad_(True)
    queue.push(stored)
    current = torch.from_numpy(raw).float().requires_grad_(True)
    queue.penalty(current).backward()  # type: ignore[no-untyped-call]
    assert current.grad is not None and float(current.grad.abs().sum()) > 0 and stored.grad is None
    assert float(LatentQueue(5, B, D).penalty(current)) == pytest.approx(
        float(covariance_penalty(current))
    )
    for mode in ("split", "plain", "queue", "grouped"):
        v, c = regulariser(current, VicRegConfig(mode=mode), queue=queue, generator=generator)
        assert v.ndim == 0 and c.ndim == 0 and bool(torch.isfinite(c))
    with pytest.raises(ValueError, match="needs a LatentQueue"):
        regulariser(current, VicRegConfig(mode="queue"))
    with pytest.raises(ValueError):
        VicRegConfig(mode="barlow")
    assert effective_rank(torch.from_numpy(rng.standard_normal((2_560, D)))) > 0.9 * D
    assert effective_rank(
        torch.from_numpy(np.outer(rng.standard_normal(500), rng.standard_normal(D)))
    ) == pytest.approx(1.0, abs=1e-6)


# ===========================================================================
# Eq. (30) and the anti-copycat suite
# ===========================================================================
def test_bilipschitz_regulariser_eq30() -> None:
    generator = torch.Generator().manual_seed(0)
    y = torch.from_numpy(rng_for(30).standard_normal((64, 3)))
    lift = torch.from_numpy(
        np.linalg.qr(rng_for(30, 1).standard_normal((16, 3)))[0]
    )  # isometry R^3 -> R^16
    kwargs: dict[str, Any] = {"mu0": 0.5, "l0": 4.0, "nuisance_scale": 0.05, "generator": generator}
    assert float(bilipschitz_loss(2.0 * y @ lift.T, y, **kwargs)) == 0.0  # 0.5 <= 2 <= 4
    assert float(bilipschitz_loss(0.1 * y @ lift.T, y, **kwargs)) > 0.0  # contracts below mu0
    assert float(bilipschitz_loss(9.0 * y @ lift.T, y, **kwargs)) > 0.0  # expands above L0
    collapsed = torch.zeros(64, 16, dtype=torch.float64)
    near = y[:1].repeat(64, 1) + 1e-3 * y  # all pairs closer than the nuisance scale
    assert (
        float(bilipschitz_loss(collapsed, near, **kwargs)) == 0.0
    )  # the lower term is switched off
    assert float(bilipschitz_loss(collapsed, y, **kwargs)) > 0.0
    with pytest.raises(ValueError):
        bilipschitz_loss(collapsed, y, mu0=5.0, l0=4.0, nuisance_scale=0.0, generator=generator)


@pytest.fixture
def batch_and_models(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> tuple[SubcorticalModels, dict[str, torch.Tensor]]:
    torch.manual_seed(11)
    models = SubcorticalModels(spec, tiny_cfg).eval()
    g = torch.Generator().manual_seed(3)
    n = 12
    tensors = {
        "z": torch.randn(n, spec.d_latent, generator=g),
        "u": torch.randint(0, spec.n_primitives, (n,), generator=g),
        "a_bar": torch.randn(n, spec.d_action, generator=g),
        "state": torch.randn(n, spec.d_state, generator=g),
        "c_text": torch.randn(n, spec.d_text, generator=g),
    }
    return models, tensors


def test_k1_keeps_the_efference_copy_out_of_the_solver_conditioning(
    batch_and_models: Any, spec: InterfaceSpec
) -> None:
    models, t = batch_and_models
    state = t["state"].clone().requires_grad_(True)
    embed = models.embedding(t["u"])
    z_hat = ensemble_mean(models.predictor(t["z"], embed, t["a_bar"]))
    cond = models.conditioning(embed, t["z"], z_hat, state, t["c_text"])
    assert cond.shape[1] == spec.solver_conditioning_dim_k1 == 1065
    cond.sum().backward()
    assert state.grad is not None
    excluded, kept = list(spec.k1_excluded_state_idx), list(spec.k1_state_keep_idx)
    assert float(state.grad[:, excluded].abs().max()) == 0.0  # measured velocity and a_bar slots
    assert float(state.grad[:, kept].abs().min()) > 0.0
    # The previous command reaches the chunk only through z_hat (the forward model).
    noise = torch.randn(12, spec.horizon_knots, spec.d_action)
    common = {k: t[k] for k in ("z", "u", "state", "c_text")}
    raw, _ = euler_chunk(models, a_bar=t["a_bar"], noise=noise, steps=2, **common)
    other, _ = euler_chunk(
        models, a_bar=t["a_bar"], noise=noise, steps=2, predictor_a_bar=t["a_bar"].flip(0), **common
    )
    assert float((raw - other).abs().max()) > 0.0
    with torch.no_grad():  # cut that one path: the solver output no longer depends on a_bar
        for head in models.predictor.heads:
            head.fc1.base.weight[:, -spec.d_action :] = 0.0
    cut, _ = euler_chunk(models, a_bar=t["a_bar"], noise=noise, steps=2, **common)
    cut_other, _ = euler_chunk(
        models, a_bar=t["a_bar"], noise=noise, steps=2, predictor_a_bar=t["a_bar"].flip(0), **common
    )
    assert torch.equal(cut, cut_other)
    no_k1 = SubcorticalModels(spec, ModelConfig(**{**TINY_MODEL, "k1": False}))
    assert no_k1.solver.cond_dim == spec.solver_conditioning_dim == 1073  # ablation arm


def test_k2_innovation_scale_makes_persistence_cost_one(spec: InterfaceSpec) -> None:
    g = torch.Generator().manual_seed(4)
    a_bar = torch.randn(256, 4, generator=g)
    sigma = torch.tensor([0.02, 0.05, 0.01, 0.2])
    chunk = a_bar[:, None, :] + torch.randn(256, 16, 4, generator=g) * sigma
    scale = innovation_scale(chunk, a_bar)
    assert torch.allclose(scale, sigma, rtol=0.05)
    normalised = (chunk - a_bar[:, None, :]) / scale
    assert float(normalised.pow(2).mean()) == pytest.approx(1.0, abs=1e-5)  # persistence predicts 0
    assert float(
        innovation_scale(a_bar[:, None, :].repeat(1, 16, 1), a_bar).max()
    ) == pytest.approx(1e-3)
    moved = perturb_command(a_bar, bound=0.3, generator=g, channels=(0, 1))
    delta = moved - a_bar
    assert float(delta[:, :2].abs().max()) <= 0.3 and float(delta[:, :2].abs().mean()) > 0.1  # K3
    assert float(delta[:, 2:].abs().max()) == 0.0


def test_swap_loss_eq33_and_fel_loss_eq34(batch_and_models: Any, spec: InterfaceSpec) -> None:
    models, t = batch_and_models
    assert tail_start_knot(10_000, 20_000) == 0 and tail_start_knot(20_000, 20_000) == 1
    assert tail_start_knot(10_000, 20_000, 45_000) == 2  # knots after capture + age + fade
    g = torch.Generator().manual_seed(5)
    loss = swap_loss(models, generator=g, tail_start=2, steps=2, **t)
    assert float(loss) > 0.0 and loss.requires_grad
    test = copycat_swap_test(models, generator=g, **t)
    assert test["swap_command"] > 0.0 and test["swap_latent"] > 0.0
    with torch.no_grad():
        for head in models.predictor.heads:
            head.fc1.base.weight[:, -spec.d_action :] = 0.0
    assert (
        float(swap_loss(models, generator=g, tail_start=2, steps=2, **t)) == 0.0
    )  # nothing to penalise
    # L_FEL: only steps where the shield altered the command contribute.
    executed = torch.randn(12, spec.horizon_knots, spec.d_action, generator=g)
    none = torch.zeros(12, dtype=torch.bool)
    assert (
        float(fel_loss(models, executed=executed, shield_mask=none, generator=g, head_knots=3, **t))
        == 0.0
    )
    some = none.clone()
    some[[1, 5, 6]] = True
    gen_a, gen_b = torch.Generator().manual_seed(9), torch.Generator().manual_seed(9)
    value = fel_loss(
        models, executed=executed, shield_mask=some, generator=gen_a, head_knots=3, **t
    )
    rows = {k: v[some] for k, v in t.items()}
    noise = torch.randn(3, spec.horizon_knots, spec.d_action, generator=gen_b)
    _, chunk = euler_chunk(models, noise=noise, steps=2, **rows)
    expected = (chunk[:, :3] - executed[some][:, :3]).pow(2).sum(dim=(1, 2)).mean()
    assert float(value) == pytest.approx(float(expected), rel=1e-5) and value.requires_grad
    matched = executed.clone()
    matched[some, :3] = chunk[:, :3].detach()
    gen_c = torch.Generator().manual_seed(9)
    assert float(
        fel_loss(models, executed=matched, shield_mask=some, generator=gen_c, head_knots=3, **t)
    ) == pytest.approx(0.0, abs=1e-9)
    fm = flow_matching_loss(models, chunk=executed, generator=g, **t)
    assert fm.ndim == 0 and float(fm) > 0.0 and fm.requires_grad


# ===========================================================================
# Calibration tools
# ===========================================================================
def test_plant_delay_identification_recovers_dead_time_and_lag(spec: InterfaceSpec) -> None:
    dt, n = 10_000, 1_200
    t_us = np.arange(n) * dt
    command = np.where((t_us // 1_500_000) % 2 == 0, 1.0, -0.5)
    a = math.exp(-dt / 500_000)
    response = np.zeros(n)
    for k in range(n - 1):
        response[k + 1] = a * response[k] + (1 - a) * (command[k - 24] if k >= 24 else 0.0)
    fit = identify_delay(t_us, command, response)
    assert (fit.t_dead_us, fit.t_lag_us) == (240_000, 500_000) and fit.residual < 1e-9
    # The mock quadrotor has the same structure: a step response logged from it gives it back.
    plant = MockQuadrotor(
        spec, np.zeros((0, 2)), MockQuadConfig(t_dead_us=240_000, t_lag_us=500_000)
    )
    log_t, log_u, log_v = [], [], []
    for k in range(900):
        now = k * dt
        u = 1.0 if (k // 150) % 2 == 0 else 0.0
        plant.write(np.array([u, 0.0, 0.0, 0.0]), now)
        log_t.append(now)
        log_u.append(u)
        log_v.append(float(plant.velocity[0]))
        plant.step(dt)
    fit = identify_delay(np.array(log_t), np.array(log_u), np.array(log_v))
    assert abs(fit.t_dead_us - 240_000) <= dt and abs(fit.t_lag_us - 500_000) <= 25_000
    with pytest.raises(ValueError, match="uniformly sampled"):
        identify_delay(
            np.cumsum(rng_for(70).integers(5_000, 20_000, 100)), command[:100], response[:100]
        )
    with pytest.raises(ValueError, match="nothing to identify"):
        identify_delay(t_us[:100], np.ones(100), np.ones(100))


def test_cosine_schedule_and_latency_profile(spec: InterfaceSpec, tiny_cfg: ModelConfig) -> None:
    cfg = OptimConfig(lr=1e-3, warmup_steps=10, max_steps=110)
    assert cosine_lr(0, cfg) == pytest.approx(1e-4) and cosine_lr(9, cfg) == pytest.approx(1e-3)
    assert cosine_lr(60, cfg) == pytest.approx(1e-3 * 0.55) and cosine_lr(
        110, cfg
    ) == pytest.approx(1e-4)
    profile = profile_latency(SubcorticalModels(spec, tiny_cfg).eval(), repeats=5)
    assert set(profile) == {"K1_ne3", "K1_ne5", "K2_ne3", "K2_ne5"}
    assert all(0 < entry["median_us"] <= entry["p99_us"] for entry in profile.values())


# ===========================================================================
# Data format
# ===========================================================================
def test_episode_format_round_trip_and_batches(spec: InterfaceSpec, tmp_path: Path) -> None:
    paths = write_synthetic_dataset(tmp_path, spec, n_episodes=2, length=30, seed=3)
    assert [p.name for p in paths] == ["episode-000000.npz", "episode-000001.npz"]
    episodes = load_episodes(tmp_path)
    reference = synthetic_episodes(spec, n_episodes=2, length=30, seed=3)
    assert (
        np.array_equal(episodes[1].views, reference[1].views)
        and episodes[1].views.dtype == np.uint8
    )
    assert np.array_equal(episodes[0].expert_action, reference[0].expert_action)  # type: ignore[arg-type]
    data = EpisodeSet(episodes, spec, nu=5)
    assert len(data) == 2 * (30 - 16) and data.has_geometry and data.has_task_state
    batch = data.batch(np.array([0, 13, 14]))
    assert (
        batch.views.shape == (3, 1, 4, 128, 160)
        and float(batch.views.min()) >= 0.0
        and float(batch.views.max()) <= 1.0
    )
    assert (
        batch.chunk.shape == (3, 16, 4)
        and batch.u.dtype == torch.int64
        and batch.shield.dtype == torch.bool
    )
    first = episodes[0]
    assert torch.equal(batch.chunk[1], torch.from_numpy(first.expert_action[14:30]))  # type: ignore[index]
    assert torch.equal(batch.executed[1], torch.from_numpy(first.action[14:30]))  # the K5 teacher
    assert torch.equal(batch.a_bar[1], torch.from_numpy(first.action[13]))
    assert torch.equal(batch.views_next[0], torch.from_numpy(first.views[5]).float() / 255.0)
    assert torch.equal(
        batch.views_goal[0], torch.from_numpy(first.views[29]).float() / 255.0
    )  # hindsight goal
    assert batch.geometry is not None and batch.geometry.shape == (3, 3 + spec.n_sectors)
    plain = Episode(first.views, first.state, first.action, first.u, first.c_text, first.milestone)
    without = EpisodeSet([plain], spec, nu=5).batch(np.array([0]))
    assert (
        without.geometry is None
        and torch.equal(without.chunk, without.executed)
        and not bool(without.shield.any())
    )
    with pytest.raises(ValueError, match="state: expected shape"):
        EpisodeSet(
            [
                Episode(
                    first.views,
                    first.state[:, :5],
                    first.action,
                    first.u,
                    first.c_text,
                    first.milestone,
                )
            ],
            spec,
            nu=5,
        )
    with pytest.raises(ValueError, match="outside the vocabulary"):
        EpisodeSet(
            [
                Episode(
                    first.views,
                    first.state,
                    first.action,
                    first.u + 6,
                    first.c_text,
                    first.milestone,
                )
            ],
            spec,
            nu=5,
        )
    with pytest.raises(ValueError, match="shorter than"):
        EpisodeSet(synthetic_episodes(spec, n_episodes=1, length=10, seed=0), spec, nu=5)
    with pytest.raises(FileNotFoundError):
        load_episodes(tmp_path / "nothing")


# ===========================================================================
# Trainers
# ===========================================================================
def test_stage1_trainer_step_updates_only_what_it_should(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    for mode in ("split", "queue", "grouped"):
        cfg = Stage1Config(
            model=tiny_cfg,
            optim=OptimConfig(batch_size=8, max_steps=4, warmup_steps=1),
            vicreg=VicRegConfig(mode=mode, queue_batches=2),
        )
        trainer = train_stage1_jepa.Stage1Trainer(spec, cfg, torch.device("cpu"))
        data = EpisodeSet(synthetic_episodes(spec, n_episodes=2, length=28, seed=0), spec, nu=5)
        stream = data.batches(8, trainer.rng, pairs=cfg.training_pairs())
        before = {k: v.clone() for k, v in trainer.models.state_dict().items()}
        target_before = [p.clone() for p in trainer.target.parameters()]
        metrics = [trainer.step(next(stream)) for _ in range(2)]
        assert {
            "pred",
            "variance",
            "covariance",
            "bilipschitz",
            "geometry",
            "total",
            "grad_norm",
        } <= set(metrics[0])
        assert all(math.isfinite(v) for m in metrics for v in m.values())
        after = trainer.models.state_dict()
        changed = {k.split(".")[0] for k in before if not torch.equal(before[k], after[k])}
        assert changed == {
            "encoder",
            "embedding",
            "predictor",
        }  # the selector and the solver wait for stage 2
        assert any(
            not torch.equal(a, b)
            for a, b in zip(target_before, trainer.target.parameters(), strict=True)
        )  # EMA
        assert not any(p.requires_grad for p in trainer.target.parameters())
        assert (trainer.queue is not None) == (mode == "queue") and (
            mode != "queue" or len(trainer.queue or []) == 16
        )


def test_stage2_trainer_freezes_the_first_stage_and_trains_the_rest(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    cfg = Stage2Config(
        model=tiny_cfg,
        optim=OptimConfig(batch_size=8, max_steps=4, warmup_steps=1),
        scale_batches=2,
        lambda_fel=0.05,  # the K5 arm (K5 is off by default), so that L_FEL runs too
    )
    trainer = train_stage2_flow.Stage2Trainer(spec, cfg, torch.device("cpu"))
    data = EpisodeSet(synthetic_episodes(spec, n_episodes=2, length=28, seed=0), spec, nu=5)
    scale = trainer.calibrate_innovation_scale(data)
    assert (
        torch.equal(trainer.models.codec.scale, scale)
        and float(scale.min()) > 0
        and trainer.tail_start == 3  # (60 + 10) // 20 at J25's 60 ms (2 at run 5's 45 ms)
    )
    before = {k: v.clone() for k, v in trainer.models.state_dict().items()}
    stream = data.batches(8, trainer.rng)
    metrics = [trainer.step(next(stream)) for _ in range(2)]
    assert {"selector", "flow", "swap", "fel", "total"} <= set(metrics[0]) and all(
        math.isfinite(v) for m in metrics for v in m.values()
    )
    after = trainer.models.state_dict()
    changed = {k.split(".")[0] for k in before if not torch.equal(before[k], after[k])}
    assert changed == {"selector", "embedding", "solver"}  # E_psi and P_omega stay bit-identical
    assert not trainer.models.encoder.training and not trainer.models.predictor.training


# ===========================================================================
# One-step smoke runs: the launch commands of the README, on synthetic data
# ===========================================================================
def test_training_calibration_runtime_and_consolidation_launch_cleanly(
    spec: InterfaceSpec, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = tmp_path / "data"
    write_synthetic_dataset(
        data, spec, n_episodes=2, length=30, seed=7
    )  # stands in for a mounted data set
    stage1, stage2, calib = tmp_path / "stage1", tmp_path / "stage2", tmp_path / "calibration"
    small = ["--tiny", "--max-steps", "1", "--batch-size", "8"]
    assert train_stage1_jepa.main(["--data", str(data), "--out", str(stage1), *small]) == 0
    assert (stage1 / "models.pt").exists() and (stage1 / "stage1.pt").exists()
    first_log = json.loads((stage1 / "train.jsonl").read_text().splitlines()[0])
    assert first_log["step"] == 0 and math.isfinite(first_log["total"])
    assert json.loads((stage1 / "config.json").read_text())["vicreg"]["mode"] == "split"
    assert (
        train_stage2_flow.main(
            [
                "--data",
                str(data),
                "--stage1",
                str(stage1 / "models.pt"),
                "--out",
                str(stage2),
                *small,
            ]
        )
        == 0
    )
    payload = torch.load(stage2 / "models.pt", map_location="cpu", weights_only=True)
    one = torch.load(stage1 / "models.pt", map_location="cpu", weights_only=True)
    assert all(
        torch.equal(payload["state"][k], one["state"][k])
        for k in one["state"]
        if k.startswith(("encoder.", "predictor."))
    )
    assert not torch.equal(
        payload["state"]["codec.scale"], one["state"]["codec.scale"]
    )  # K2 scale is stored
    assert (
        float(payload["state"]["latent_scale"])
        == pytest.approx(float(one["state"]["latent_scale"]))
        != 1.0
    )
    with pytest.raises(SystemExit, match="--stage1"):
        train_stage2_flow.main(["--data", str(data), "--out", str(stage2), *small])
    with pytest.raises(SystemExit, match="--data DIR"):
        train_stage1_jepa.main(["--out", str(stage1), *small])
    # Calibration on held-out data, with a delay log and a latency profile.
    dt = 10_000
    t_us = np.arange(600) * dt
    command = np.where((t_us // 1_000_000) % 2 == 0, 1.0, 0.0)
    a, response = math.exp(-dt / 400_000), np.zeros(600)
    for k in range(599):
        response[k + 1] = a * response[k] + (1 - a) * (command[k - 10] if k >= 10 else 0.0)
    np.savez(tmp_path / "step.npz", t_us=t_us, command=command, response=response)
    assert (
        calibrate.main(
            [
                "--checkpoint",
                str(stage2 / "models.pt"),
                "--data",
                str(data),
                "--out",
                str(calib),
                "--tiny",
                "--delay-log",
                str(tmp_path / "step.npz"),
                "--profile-latency",
                "3",
            ]
        )
        == 0
    )
    summary = json.loads((calib / "summary.json").read_text())
    assert summary["delay"]["t_dead_us"] == 100_000 and summary["delay"]["t_lag_us"] == 400_000
    assert summary["thresholds"]["fast"]["gate_threshold"] > 0 and "K2_ne5" in summary["latency"]
    assert (
        0
        < summary["thresholds"]["attenuation"]["sigma_lo"]
        < summary["thresholds"]["attenuation"]["sigma_crit"]
    )
    with np.load(calib / "calibration.npz") as banks:
        assert banks["support_bank"].shape[1] == spec.d_latent and float(banks["ood_scale"]) > 0
    # The closed loop with the trained checkpoint, the calibration, a store and a registry.
    store, registry, out = tmp_path / "episodes", tmp_path / "registry", tmp_path / "run.json"
    capsys.readouterr()
    args = [
        "--tiny",
        "--checkpoint",
        str(stage2 / "models.pt"),
        "--calibration",
        str(calib),
        "--store",
        str(store),
        "--registry",
        str(registry),
        "--duration",
        "6",
        "--waypoints",
        "3,0,1.5,0;3,3,1.5,0",
        "--json",
        str(out),
    ]
    assert run_brain_vpa.main(args) == 0
    result = json.loads(out.read_text())
    assert result["ticks"] == 600 and result["decisions"] > 250 and result["trained_weights"]
    assert (
        result["plans_installed"] >= 1
        and result["cortex"]["submitted"] >= 1
        and not result["contact"]
    )
    assert result["memory_plan"]["planned_gb"] <= result["memory_plan"]["limit_gb"] == 5.5
    assert (
        result["governor"]["power_mode"] in ("7W", "15W", "25W") and result["episodic_records"] > 0
    )
    assert json.loads(capsys.readouterr().out)["ticks"] == 600  # the summary is printed as JSON
    assert ((store / "manifest.json").exists() and (store / "episodes.jsonl").exists()) or result[
        "interrupts"
    ] == 0
    # Consolidation command on that store: it must run to completion whatever it finds.
    assert (
        consolidate_cli.main(
            [
                "--store",
                str(store),
                "--registry",
                str(registry),
                "--checkpoint",
                str(stage2 / "models.pt"),
                "--tiny",
            ]
        )
        == 0
    )
    printed = capsys.readouterr().out
    report = json.loads(printed[printed.index("{") :])
    assert report["registry_current"] == 0 and Registry(registry).versions() == [
        0
    ]  # factory models registered
    assert (
        report["reason"]
        in (
            "no new episodes",
            "no candidate",
            "no rehearsal data: routine windows are too short to replay",
        )
        or report["committed_version"] is None
    )
    # A second run picks the registry up again.
    assert run_brain_vpa.main([*args[:-2], "--duration", "1"]) == 0


def test_lockstep_suite_and_readiness_report(tiny_cfg: ModelConfig) -> None:
    cfg = StackConfig(model=tiny_cfg)
    torch.manual_seed(2)
    models = SubcorticalModels(cfg.spec(), tiny_cfg).eval()
    suite = LockstepSuite(cfg, duration_s=3.0)
    regular = suite.run(models, [], seeds=(0, 1), anomalies=False)
    assert regular.success.shape == (2,) and regular.success.dtype == np.bool_
    assert (
        0.0 <= regular.shield_rate <= 1.0
        and regular.false_recruitment == 0.0
        and regular.wake_rate >= 0.0
    )
    again = suite.run(models, [], seeds=(0, 1), anomalies=False)
    assert (
        np.array_equal(again.success, regular.success) and again.shield_rate == regular.shield_rate
    )  # paired by seed
    blocked = suite.run(models, [], seeds=(0,), anomalies=True)
    assert blocked.success.shape == (1,)
    report, passed = build_report()
    assert passed and all(report["checks"].values())
    assert (
        report["parameters"]["total"]
        == 11_171_200 + 2_720_000 + 3_570_436 + report["parameters"]["selector"] + 192
    )
    assert report["weight_traffic_mb_per_decision_fp16"] == pytest.approx(43.4, abs=0.3)
    assert report["boards"]["jetson-orin-nano-super-8gb"]["online_gb"] <= 5.5
