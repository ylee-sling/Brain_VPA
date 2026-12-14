# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 2 verification: thalamus, cerebellum, amygdala, brainstem.

Gates: Proposition 8(i) (rows P8-a, P8-b, P8-c, P8-e), Proposition 9 (shield supremacy, with a
bypass control), the tensor interface and parameter counts of Table 3, and the traffic figures
of Table 1 and Table 9 (rows T1-d, T1-e, A2, A4).
"""

from __future__ import annotations

import dataclasses
import inspect
import itertools
import math

import numpy as np
import pytest
import torch
from conftest import rng_for

from brain_vpa.amygdala.attenuation import AttenuationConfig, attenuate
from brain_vpa.amygdala.shield import BarrierShield, ShieldParams
from brain_vpa.association.callosum import ViewFusion
from brain_vpa.brainstem.executor import Executor
from brain_vpa.brainstem.timeindex import ChunkReference, TimeIndexer, blend, fade_weights
from brain_vpa.cerebellum.forward import (
    DispersionFilter,
    ForwardPredictor,
    dispersion,
    ensemble_mean,
)
from brain_vpa.cerebellum.inverse import ActionCodec, FlowSolver, build_conditioning
from brain_vpa.cerebellum.lora import SkillGatedLinear, adapter_parameter_count, adapter_parameters
from brain_vpa.contracts import ChunkTiming, ExecutionChunk, InterfaceSpec, XBus
from brain_vpa.contracts.world import Pose, ShieldObservation, StepFlags
from brain_vpa.diencephalon.thalamus.encoder import BackboneConfig, ViTBackbone
from brain_vpa.diencephalon.thalamus.ood import OodMonitor, RoutingGate
from brain_vpa.models import ModelConfig, SubcorticalModels, count_parameters
from brain_vpa.numerics import KnnScore
from brain_vpa.platform.traffic import GB, MB, latency_floor_s, weight_traffic_bytes
from brain_vpa.verification.source_scan import scan_fast_path

DELTA = 20_000
XI = (
    ShieldParams(margin_m=0.55, gamma=0.5, v_cap_mps=3.0, sense_range_m=8.0),
    ShieldParams(margin_m=0.55, gamma=0.3, v_cap_mps=2.0, sense_range_m=8.0),
    ShieldParams(margin_m=0.80, gamma=0.3, v_cap_mps=1.0, sense_range_m=8.0),
    ShieldParams(margin_m=1.00, gamma=0.2, v_cap_mps=0.5, sense_range_m=8.0),
)


# ===========================================================================
# Table 3: sizes of the reference fast loop
# ===========================================================================
@pytest.fixture(scope="module")
def full_models(spec: InterfaceSpec) -> SubcorticalModels:
    return SubcorticalModels(spec, ModelConfig(k1=False))


def test_parameter_counts_match_table_3(full_models: SubcorticalModels) -> None:
    report = full_models.parameter_report()
    assert report["encoder"] == 11_171_200  # 11.17M, Aero-VPA column
    assert report["predictor"] == 2_720_000  # 2.72M: five heads 292 -> 512 -> 512 -> 256
    assert report["solver"] == 3_572_484  # 3.57M at the Table 3 conditioning width of 1073
    assert round(report["selector"] / 1e6, 2) == 0.79
    vpa_encoder = count_parameters(ViTBackbone(BackboneConfig(in_channels=3, image_hw=(224, 224))))
    vpa_encoder += count_parameters(ViewFusion(1, 384, 256))
    assert vpa_encoder == 11_117_440  # 11.12M, VPA column
    assert BackboneConfig(in_channels=4, image_hw=(128, 160)).n_patches == 80
    assert BackboneConfig(in_channels=3, image_hw=(224, 224)).n_patches == 196


def test_k1_narrows_the_conditioning_and_vit_s_is_about_22m(spec: InterfaceSpec) -> None:
    assert spec.solver_conditioning_dim == 1073
    assert spec.solver_conditioning_dim_k1 == 1073 - 8  # velocity (4) and efference copy (4) leave
    k1 = SubcorticalModels(spec, ModelConfig(encoder="vit_s", freeze_backbone=True))
    assert k1.solver.cond_dim == 1065
    assert 21.5e6 < k1.parameter_report()["encoder"] < 22.5e6
    assert all(not p.requires_grad for p in k1.encoder.backbone.parameters())
    assert all(p.requires_grad for p in k1.encoder.fusion.parameters())
    k1.train()
    assert not k1.encoder.backbone.training  # a frozen body stays in eval mode


def test_rank8_adapter_size_matches_table_9_row_A2(full_models: SubcorticalModels) -> None:
    models = SubcorticalModels(full_models.spec, ModelConfig(k1=False))
    token = models.add_primitive()
    assert token == models.spec.n_primitives == 6 and models.n_primitives == 7
    solver = adapter_parameter_count(models.solver, token)
    predictor = adapter_parameter_count(models.predictor, token)
    assert (solver, predictor) == (147_456, 103_840)
    assert solver + predictor == 251_296  # "one primitive adds about 0.25M parameters"
    assert round(100 * 251_296 / 18.13e6, 2) == 1.39
    base = weight_traffic_bytes(
        encoder=11.17e6, selector=0.67e6, predictor=2.72e6, solver=3.57e6, euler_steps=2
    )
    with_adapter = weight_traffic_bytes(
        encoder=11.17e6, selector=0.67e6, predictor=2.72e6, solver=3.57e6, euler_steps=2,
        adapter_solver=solver, adapter_predictor=predictor,
    )  # fmt: skip
    assert round(100 * (with_adapter - base) / base, 2) == 1.84


def test_weight_traffic_rows_T1d_T1e_and_A4() -> None:
    vpa = weight_traffic_bytes(
        encoder=11.12e6, selector=0.79e6, predictor=2.79e6, solver=3.55e6, euler_steps=2
    )
    aero = weight_traffic_bytes(
        encoder=11.17e6, selector=0.67e6, predictor=2.72e6, solver=3.57e6, euler_steps=2
    )
    assert round(vpa / MB, 1) == 43.6 and round(aero / MB, 1) == 43.4
    assert round(1e3 * latency_floor_s(vpa, 68 * GB), 4) == 0.6412
    assert round(1e3 * latency_floor_s(aero, 68 * GB), 4) == 0.6382
    vit_s = weight_traffic_bytes(
        encoder=22e6, selector=0.79e6, predictor=2.79e6, solver=3.55e6, euler_steps=2
    )
    assert (
        round(vit_s / MB, 2) == 65.36 and round(1e3 * latency_floor_s(vit_s, 68 * GB), 3) == 0.961
    )


# ===========================================================================
# Thalamus
# ===========================================================================
def test_encoder_fuses_views_with_one_linear_map(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    two_views = dataclasses.replace(spec, n_views=2)
    models = SubcorticalModels(two_views, tiny_cfg).eval()
    views = torch.rand(3, 2, *two_views.obs_shape)
    z, cls = models.encode(views)
    assert z.shape == (3, 256) and cls.shape == (3, 2 * 48)
    fused = models.encoder.fusion.w_cc(cls)  # Eq. (2): z = W_cc [cls(I^1); cls(I^2)]
    assert torch.allclose(z, fused, atol=1e-6)
    with pytest.raises(ValueError):
        models.encoder.fusion(torch.zeros(3, 1, 48))
    with pytest.raises(ValueError):
        BackboneConfig(in_channels=4, image_hw=(130, 160))


def test_ood_score_and_routing_gate() -> None:
    rng = rng_for(20)
    bank = rng.standard_normal((400, 16))
    knn = KnnScore(bank, k=5, quantile=0.95)
    inside = [knn.score(x) for x in rng.standard_normal((200, 16))]
    assert np.mean(np.array(inside) <= 1.0) > 0.7  # in-distribution queries mostly inside
    assert knn.score(np.full(16, 25.0)) > 5.0  # far outside the support
    monitor = OodMonitor(knn, sustain=3)
    for _ in range(2):
        monitor.update(np.full(16, 25.0))
    assert not monitor.novel
    monitor.update(np.full(16, 25.0))
    assert monitor.novel  # NOVEL only after a sustained excursion
    monitor.update(bank[0])
    assert not monitor.novel
    assert OodMonitor(None).update(bank[0]) == 0.0
    gate = RoutingGate(reservoir_every=4)
    admitted = [gate.admit(StepFlags.NONE)[0] for _ in range(8)]
    assert admitted == [False, False, False, True] * 2  # low reservoir rate
    stored, flags = gate.admit(StepFlags.SHIELD_ACTIVE)
    assert stored and not flags & StepFlags.RESERVOIR  # salient steps are always stored
    index, value = knn.nearest(bank[7] + 1e-6)
    assert index == 7 and np.allclose(value, bank[7])


# ===========================================================================
# Cerebellum
# ===========================================================================
def test_forward_ensemble_eq4_and_dispersion_eq5() -> None:
    predictor = ForwardPredictor(d_latent=256, d_embed=32, d_action=4, n_heads=5, hidden=32)
    z, e_u, a_bar = torch.randn(2, 256), torch.randn(2, 32), torch.randn(2, 4)
    heads = predictor(z, e_u, a_bar)
    assert heads.shape == (2, 5, 256)
    assert predictor(z, e_u, a_bar, n_active=3).shape == (2, 3, 256)
    assert torch.equal(predictor(z, e_u, a_bar, n_active=3), heads[:, :3])
    for head in predictor.heads:  # residual form: zero residual predicts z itself
        torch.nn.init.zeros_(head.fc3.base.weight)
        torch.nn.init.zeros_(head.fc3.base.bias)
    assert torch.equal(predictor(z, e_u, a_bar), z[:, None, :].expand(2, 5, 256))
    gamma_bar = 0.7
    sigma = dispersion(heads, gamma_bar)
    reference = heads.detach().double().numpy()
    centered = reference - reference.mean(axis=1, keepdims=True)
    expected = np.sqrt((centered**2).sum(-1).mean(1)) / (math.sqrt(256) * gamma_bar)
    assert np.allclose(sigma.detach().numpy(), expected, rtol=1e-5)
    assert torch.allclose(ensemble_mean(heads), heads.mean(1))
    with pytest.raises(ValueError):
        predictor(z, e_u, a_bar, n_active=6)


def test_dispersion_filter_attacks_fast_and_releases_slowly() -> None:
    filt = DispersionFilter(alpha_sigma=0.05)
    assert filt.update(0.5) == 0.5  # attack: jumps to the new value
    assert filt.update(0.0) == pytest.approx(0.475)  # release: 5% per decision
    assert filt.update(0.0) == pytest.approx(0.45125)
    assert filt.update(0.9) == 0.9
    with pytest.raises(ValueError):
        filt.update(-0.1)


def test_flow_solver_euler_map_eq6() -> None:
    solver = FlowSolver(d_action=4, horizon=16, cond_dim=40, width=32, depth=1, heads=4).eval()
    noise, cond = torch.randn(2, 16, 4), torch.randn(2, 40)
    with torch.no_grad():
        manual = noise
        for k in range(3):
            s = torch.full((2,), k / 3)
            manual = manual + solver.velocity(manual, s, cond) / 3
        assert torch.allclose(solver.euler(noise, cond, steps=3), manual, atol=1e-6)
        scaled = solver.euler(0.5 * noise, cond, steps=2)  # A(0) = g_t * xi_t
    assert scaled.shape == (2, 16, 4)
    with pytest.raises(ValueError):
        solver.euler(noise, cond, steps=0)


def test_k1_efference_copy_and_velocity_never_enter_the_conditioning(spec: InterfaceSpec) -> None:
    keep = spec.k1_state_keep_idx
    assert set(range(17)) - set(keep) == {0, 1, 2, 3, 13, 14, 15, 16}
    e_u, z, z_hat, c = (
        torch.randn(1, 32),
        torch.randn(1, 256),
        torch.randn(1, 256),
        torch.randn(1, 512),
    )
    state = torch.randn(1, 17)
    cond = build_conditioning(e_u, z, z_hat, state, c, keep_idx=keep)
    assert cond.shape == (1, spec.solver_conditioning_dim_k1)
    swapped = state.clone()
    swapped[0, [0, 1, 2, 3, 13, 14, 15, 16]] = torch.randn(8)  # swap a_bar and measured velocity
    assert torch.equal(build_conditioning(e_u, z, z_hat, swapped, c, keep_idx=keep), cond)
    # Control: without K1 the same swap changes e_t.
    assert build_conditioning(e_u, z, z_hat, state, c).shape == (1, 1073)
    assert not torch.equal(
        build_conditioning(e_u, z, z_hat, swapped, c), build_conditioning(e_u, z, z_hat, state, c)
    )
    for function in (FlowSolver.velocity, FlowSolver.euler, build_conditioning):
        assert not {"a_bar", "efference"} & set(inspect.signature(function).parameters)


def test_action_codec_innovation_targets_k2() -> None:
    codec = ActionCodec(4, innovation=True)
    codec.set_scale(torch.tensor([0.5, 0.5, 0.25, 1.0]))
    chunk, a_bar = torch.randn(3, 16, 4), torch.randn(3, 4)
    target = codec.encode(chunk, a_bar)
    assert torch.allclose(codec.decode(target, a_bar), chunk, atol=1e-6)
    persistence = a_bar[:, None, :].expand(3, 16, 4)
    assert torch.equal(
        codec.encode(persistence, a_bar), torch.zeros(3, 16, 4)
    )  # copying predicts 0
    raw = ActionCodec(4, innovation=False)
    assert raw.encode(chunk, a_bar) is chunk and raw.decode(chunk, a_bar) is chunk
    with pytest.raises(ValueError):
        codec.set_scale(torch.zeros(4))


def test_skill_gated_adapter_leaves_old_skills_bit_identical() -> None:
    layer = SkillGatedLinear(12, 7, rank=8)
    x = torch.randn(5, 3, 12)
    before = layer(x, None).clone()
    assert layer.add_skill(9) == 8 * (12 + 7)
    assert torch.equal(layer(x, 9), before)  # a new adapter starts as the zero update
    for parameter in adapter_parameters(layer, 9):
        torch.nn.init.normal_(parameter)
    assert torch.equal(layer(x, None), before)  # frozen base path, bit for bit
    assert torch.equal(layer(x, 3), before)  # an old primitive has no adapter
    assert not torch.equal(layer(x, 9), before)  # only the new primitive sees the update
    assert layer.skills == (9,)
    with pytest.raises(ValueError):
        layer.add_skill(9)
    half = SkillGatedLinear(12, 7).half()
    xh = torch.randn(4, 12).half()
    reference = half(xh, None).clone()
    half.add_skill(1)
    torch.nn.init.normal_(half.lora_b["1"])
    assert torch.equal(half(xh, None), reference) and half(xh, 1).dtype == torch.float16


# ===========================================================================
# Amygdala
# ===========================================================================
def test_attenuation_eq7_is_monotone_with_brake_and_hold() -> None:
    cfg = AttenuationConfig(sigma_lo=0.1, sigma_crit=0.3, alpha_min=0.2)
    assert attenuate(0.0, cfg) == attenuate(0.1, cfg)
    assert attenuate(0.1, cfg).alpha == 1.0 and not attenuate(0.1, cfg).brake_hold
    assert attenuate(0.2, cfg).alpha == pytest.approx(0.6)  # 1 - 0.8 * (0.2 - 0.1) / 0.2
    crit = attenuate(0.3, cfg)
    assert crit.alpha == 0.2 and crit.brake_hold  # at sigma_crit: alpha_min and brake-and-hold
    assert not attenuate(0.2999, cfg).brake_hold
    grid = [attenuate(s, cfg).alpha for s in np.linspace(0.0, 0.6, 121)]
    assert all(a >= b for a, b in itertools.pairwise(grid))
    for bad in ({"sigma_lo": 0.3, "sigma_crit": 0.3}, {"alpha_min": 0.0}, {"alpha_sigma": 1.5}):
        with pytest.raises(ValueError):
            AttenuationConfig(**bad)
    with pytest.raises(ValueError):
        attenuate(math.nan, cfg)


def _obstacle_field(rng: np.random.Generator, n: int = 24) -> np.ndarray:
    angles = rng.uniform(0.0, 2.0 * np.pi, n)
    radii = rng.uniform(1.5, 6.0, n)
    return np.column_stack(
        [radii * np.cos(angles), radii * np.sin(angles), rng.uniform(-0.3, 0.3, n)]
    )


def _fly(shielded: bool, stream: int, spec: InterfaceSpec, ticks: int = 3_000) -> float:
    """Single-integrator plant under adversarial commands; returns the smallest clearance."""
    rng = rng_for(21, stream)
    obstacles = _obstacle_field(rng)
    shield = BarrierShield(spec, XI, tick_us=10_000)
    position, yaw, dt, margin = np.zeros(3), 0.0, 0.01, XI[0].margin_m
    worst = math.inf
    for n in range(ticks):
        obs = ShieldObservation(Pose(position, yaw), obstacles)
        nearest = obstacles[np.argmin(np.linalg.norm(obstacles - position, axis=1))]
        toward = (nearest - position) / max(np.linalg.norm(nearest - position), 1e-9)
        if n % 7 == 3:  # garbage from a broken policy
            command = np.array([np.nan, np.inf, -np.inf, 1e9])
        else:  # drive at the nearest obstacle, far above the speed cap
            world = 6.0 * toward + rng.normal(0.0, 1.0, 3)
            body = (
                np.array([[np.cos(yaw), np.sin(yaw), 0], [-np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
                @ world
            )
            command = np.array([*body, rng.uniform(-2.0, 2.0)])
        if shielded:
            command, _ = shield.project(obs, command, 0)
        command = np.nan_to_num(command, nan=0.0, posinf=6.0, neginf=-6.0)
        world_v = (
            np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
            @ command[:3]
        )
        position = position + dt * world_v
        yaw = yaw + dt * float(np.clip(command[3], -2.0, 2.0))
        worst = min(worst, float(np.min(np.linalg.norm(obstacles - position, axis=1))) - margin)
    return worst


@pytest.mark.parametrize("stream", [0, 1, 2])
def test_shield_supremacy_proposition_9(stream: int, spec: InterfaceSpec) -> None:
    # Whatever the candidate command is, the state never leaves C_safe.
    assert _fly(True, stream, spec) >= -1e-7


def test_without_the_shield_the_same_commands_leave_the_safe_set_control(
    spec: InterfaceSpec,
) -> None:
    assert _fly(False, 0, spec, ticks=400) < 0.0


def test_shield_summary_b_t_and_parameter_set(spec: InterfaceSpec) -> None:
    shield = BarrierShield(spec, XI, tick_us=10_000)
    obs = ShieldObservation(Pose(np.zeros(3), math.pi / 2), np.array([[0.0, 3.0, 0.0]]))
    summary = shield.summary(obs, 0)  # heading +y, obstacle 3 m ahead
    assert summary.spec_violation(spec) is None
    assert np.allclose(summary.barrier_points_body_m[0], [3.0, 0.0, 0.0], atol=1e-6)
    ahead, behind = summary.sector_of(0.0 + 1e-3), summary.sector_of(math.pi - 1e-3)
    assert ahead is not None and behind is not None
    assert summary.free_range_m[ahead] == pytest.approx(3.0 - 0.55)
    assert summary.free_range_m[behind] == pytest.approx(8.0)  # nothing sensed: full sense range
    assert not summary.retrace_available
    command, intervened = shield.project(obs, np.array([0.5, 0.0, 0.0, 0.3]), 0)
    assert not intervened and np.allclose(command, [0.5, 0.0, 0.0, 0.3])  # far away: untouched
    fast, intervened = shield.project(obs, np.array([9.0, 0.0, 0.0, 0.0]), 1)
    assert intervened and np.linalg.norm(fast[:3]) <= XI[1].v_cap_mps + 1e-9
    for bad in ({"margin_m": 0.0}, {"v_cap_mps": 0.0}, {"gamma": 0.0}, {"sense_range_m": 0.5}):
        with pytest.raises(ValueError):  # Xi has no "off" element
            ShieldParams(
                **{"margin_m": 0.55, "gamma": 0.5, "v_cap_mps": 3.0, "sense_range_m": 8.0, **bad}
            )
    with pytest.raises(ValueError):
        BarrierShield(spec, XI[:2], tick_us=10_000)


def test_shield_backoff_retraces_breadcrumbs(spec: InterfaceSpec) -> None:
    shield = BarrierShield(spec, XI, tick_us=10_000, breadcrumb_spacing_m=0.5)
    position = np.zeros(3)
    for _ in range(300):  # fly 3 m along +x
        obs = ShieldObservation(Pose(position, 0.0), np.zeros((0, 3)))
        command, _ = shield.project(obs, np.array([1.0, 0.0, 0.0, 0.0]), 0)
        position = position + 0.01 * command[:3]
    obs = ShieldObservation(Pose(position, 0.0), np.zeros((0, 3)))
    assert shield.summary(obs, 0).retrace_available
    back = shield.backoff_command(obs, 0)
    assert back[0] < 0.0 and abs(back[1]) < 1e-9 and np.linalg.norm(back[:3]) <= 0.5 + 1e-9


# ===========================================================================
# Brainstem: capture-time indexing and cross-fade (Proposition 8(i))
# ===========================================================================
def _ramp_refs(
    arrivals: list[int], captures: list[int], lip: float, eps: float
) -> list[ChunkReference]:
    """Parallel ramps ``lip * t + i * eps``: consecutive chunks differ by exactly ``eps``."""
    refs = []
    for i, (arrival, capture) in enumerate(zip(arrivals, captures, strict=True)):
        times = capture + DELTA * np.arange(17)
        refs.append(
            ChunkReference(i, capture, arrival, DELTA, (lip * times * 1e-6 + i * eps)[:, None])
        )
    return refs


def _random_refs(
    rng: np.random.Generator, captures: np.ndarray, arrivals: np.ndarray, lip: float, jump: float
) -> list[ChunkReference]:
    """Piecewise-linear chunks with slope norm <= lip; chunk k starts within ``jump`` of chunk k-1."""
    refs: list[ChunkReference] = []
    for i, (capture, arrival) in enumerate(zip(captures, arrivals, strict=True)):
        if i == 0:
            start = rng.standard_normal(4)
        else:
            offset = rng.standard_normal(4)
            start = refs[-1].value(int(capture)) + offset * rng.uniform(0.0, jump) / np.linalg.norm(
                offset
            )
        steps = rng.standard_normal((16, 4))
        steps *= rng.uniform(0.0, lip * DELTA * 1e-6, (16, 1)) / np.linalg.norm(
            steps, axis=1, keepdims=True
        )
        knots = np.vstack([start, start + np.cumsum(steps, axis=0)])
        refs.append(ChunkReference(i, int(capture), int(arrival), DELTA, knots))
    return refs


def _slope_and_eps(refs: list[ChunkReference], fade: int, tick: int) -> tuple[float, float]:
    """Largest finite-difference slope of the blended reference and the measured eps_c."""
    times = range(refs[0].t_arrival_us, refs[-1].t_arrival_us + fade + 1, tick)
    values = []
    eps_c = 0.0
    for t in times:
        value, hold = blend(refs, t, fade, refs[0].knots.shape[1])
        assert not hold
        values.append(value)
        for older, newer in itertools.pairwise(refs):
            if older.defined_at(t) and newer.defined_at(t):
                eps_c = max(eps_c, float(np.linalg.norm(newer.value(t) - older.value(t))))
    diffs = np.linalg.norm(np.diff(np.array(values), axis=0), axis=1)
    return float(diffs.max() / (tick * 1e-6)), eps_c


def test_single_fade_lipschitz_bound_rows_P8a_P8b() -> None:
    rng, fade, lip = rng_for(6, 0), 40_000, 2.0
    worst = 0.0
    for _ in range(25):  # T_d = 50 ms, ages 20-30 ms: arrivals at least w apart
        captures = 50_000 * np.arange(6)
        arrivals = captures + rng.integers(20, 31, 6) * 1_000
        assert np.min(np.diff(arrivals)) >= fade
        slope, eps_c = _slope_and_eps(_random_refs(rng, captures, arrivals, lip, 0.3), fade, 250)
        worst = max(worst, slope / (lip + eps_c / (fade * 1e-6)))
    assert 0.5 < worst <= 1.0 + 1e-9  # Proposition 8(i): L_a + eps_c / w
    ramps = _ramp_refs([45_000, 95_000], [0, 50_000], lip, 0.25)
    slope, eps_c = _slope_and_eps(ramps, fade, 250)
    assert eps_c == pytest.approx(0.25)
    assert slope / (lip + eps_c / (fade * 1e-6)) == pytest.approx(
        1.0, abs=1e-6
    )  # the bound is attained


def test_overlapping_fades_need_the_two_fade_constant_rows_P8c_P8e() -> None:
    rng, fade, lip = rng_for(6, 1), 40_000, 2.0
    worst3, overlaps = 0.0, 0
    for _ in range(25):  # T_d = 33 ms < w = 40 ms: successive fades overlap
        captures = 33_000 * np.arange(6)
        arrivals = captures + rng.integers(20, 46, 6) * 1_000
        if np.min(arrivals[2:] - arrivals[:-2]) < fade:
            continue  # more than two fades active: outside the case bounded in Section 3.4.1
        overlaps += int(np.sum(np.diff(arrivals) < fade))
        slope, eps_c = _slope_and_eps(_random_refs(rng, captures, arrivals, lip, 0.3), fade, 250)
        worst3 = max(worst3, slope / (lip + 3 * eps_c / (fade * 1e-6)))
    assert overlaps > 20 and worst3 <= 1.0 + 1e-9  # L_a + 3 eps_c / w holds
    # Control (row P8-e): parallel ramps arriving 33 ms apart exceed the single-fade constant
    # by exactly the predicted factor, (L_a + (3 - delta/w) eps_c / w) / (L_a + eps_c / w) = 1.890.
    ramps = _ramp_refs([45_000, 78_000, 111_000], [0, 33_000, 66_000], lip, 0.25)
    slope, eps_c = _slope_and_eps(ramps, fade, 10)
    single = lip + eps_c / (fade * 1e-6)
    predicted = lip + (3 - 33_000 / fade) * eps_c / (fade * 1e-6)
    assert slope / single == pytest.approx(predicted / single, rel=2e-3)
    assert round(predicted / single, 3) == 1.890
    assert slope <= lip + 3 * eps_c / (fade * 1e-6)


def test_fade_weights_and_hard_switch() -> None:
    assert fade_weights([0], 5, 40_000) == [1.0]
    assert fade_weights([0, 100], 100, 40_000) == [1.0, 0.0]  # zero weight at the arrival instant
    assert fade_weights([0, 100], 100 + 10_000, 40_000) == pytest.approx([0.75, 0.25])
    assert fade_weights([0, 100], 100 + 40_000, 40_000) == [0.0, 1.0]
    three = fade_weights([0, 10_000, 30_000], 40_000, 40_000)  # two fades in progress
    assert three == pytest.approx([0.25 * 0.75, 0.75 * 0.75, 0.25]) and sum(three) == pytest.approx(
        1.0
    )
    assert fade_weights([0, 100], 100, 0) == [0.0, 1.0]  # w = 0: hard switch
    assert fade_weights([50, 100], 10, 40_000) == [0.0, 0.0]  # nothing has arrived


def test_capture_time_indexing_latency_shifts_the_index_not_the_action() -> None:
    knots = np.arange(17, dtype=np.float64)[:, None] * np.ones((1, 4))
    early = ChunkReference(0, 1_000_000, 1_010_000, DELTA, knots)
    late = ChunkReference(0, 1_000_000, 1_090_000, DELTA, knots)
    t = 1_130_000  # 6.5 knots after capture, whenever the chunk arrived
    assert np.allclose(blend([early], t, 10_000, 4)[0], 6.5)
    assert np.allclose(blend([late], t, 10_000, 4)[0], 6.5)
    assert blend([late], 1_089_999, 10_000, 4)[1]  # not arrived yet: hold
    assert not blend([early], 1_320_000, 10_000, 4)[1]  # last defined instant t_cap + H * Delta
    value, hold = blend([early], 1_320_001, 10_000, 4)
    assert hold and not value.any()  # past the horizon: r <- 0
    assert early.t_end_us == 1_320_000 and early.value(1_000_000)[0] == 0.0


def _chunk(t_cap: int, value: float, sigma: float = 0.0) -> ExecutionChunk:
    return ExecutionChunk(
        t_cap_us=t_cap,
        u=0,
        actions=np.full((16, 4), value, dtype=np.float16),
        sigma_bar=sigma,
        horizon_knots=16,
    )


class _Port:
    def __init__(self) -> None:
        self.written: list[tuple[int, np.ndarray]] = []

    def write(self, command: np.ndarray, t_us: int) -> None:
        self.written.append((t_us, command.copy()))


def _executor(
    spec: InterfaceSpec, fade: int = 10_000
) -> tuple[Executor, XBus, _Port, BarrierShield]:
    timing = ChunkTiming(horizon_knots=16, knot_spacing_us=DELTA, fade_us=fade, ell_max_us=45_000)
    xbus, port, shield = XBus(spec, timing), _Port(), BarrierShield(spec, XI, tick_us=10_000)
    cfg = AttenuationConfig()

    def attenuation(sigma_bar: float) -> tuple[float, bool]:
        result = attenuate(sigma_bar, cfg)
        return result.alpha, result.brake_hold

    return Executor(spec, timing, xbus, shield, port, attenuation), xbus, port, shield


def test_executor_composes_eq8_with_the_shield_outermost(spec: InterfaceSpec) -> None:
    executor, xbus, port, _ = _executor(spec)
    free = ShieldObservation(Pose(np.zeros(3), 0.0), np.zeros((0, 3)))
    out = executor.tick(0, free)
    assert out.hold and not out.a_exe.any() and port.written[-1][0] == 0  # no chunk: hold
    xbus.publish(_chunk(0, 1.0), 10_000)
    out = executor.tick(40_000, free)  # knot 0 is the executed command (0), knot 1 is 1.0
    assert not out.hold and np.allclose(out.reference, 1.0) and np.allclose(out.a_exe[:3], 1.0)
    capped = executor.tick(50_000, free, speed_cap_mps=0.5)  # alpha_allo = min{1, v_bar / ||r||}
    assert capped.alpha_allo == pytest.approx(0.5 / math.sqrt(3.0))
    assert np.linalg.norm(capped.a_exe[:3]) == pytest.approx(0.5) and capped.a_exe[
        3
    ] == pytest.approx(1.0)
    stopped = executor.tick(60_000, free, stop_scale=0.0)  # hyperdirect stop: reduce-only
    assert not stopped.a_exe[:3].any()
    wall = ShieldObservation(Pose(np.zeros(3), 0.0), np.array([[0.555, 0.0, 0.0]]))
    blocked = executor.tick(70_000, wall)  # 5 mm of clearance: the shield has the last word
    assert blocked.intervened and blocked.a_exe[0] <= 0.5 * 0.005 / 0.01 + 1e-6
    assert np.array_equal(executor.efference.read(), blocked.a_exe)
    summary = executor.shield_summary.read()
    assert summary is not None and summary.n_barrier_points == 1


def test_executor_brake_and_hold_and_single_writer(spec: InterfaceSpec) -> None:
    executor, xbus, port, shield = _executor(spec)
    free = ShieldObservation(Pose(np.zeros(3), 0.0), np.zeros((0, 3)))
    xbus.publish(_chunk(0, 1.0, sigma=0.2), 10_000)
    attenuated = executor.tick(40_000, free)
    assert attenuated.alpha == pytest.approx(0.6) and np.allclose(attenuated.a_exe[:3], 0.6)
    assert attenuated.a_exe[3] == pytest.approx(1.0)  # attenuation acts on translational speed
    xbus.publish(_chunk(20_000, 1.0, sigma=0.3), 50_000)
    braked = executor.tick(70_000, free)
    assert braked.brake_hold and not braked.a_exe.any()  # sigma_bar >= sigma_crit
    timing = ChunkTiming(horizon_knots=16, knot_spacing_us=DELTA, fade_us=10_000, ell_max_us=45_000)
    with pytest.raises(RuntimeError, match="one writer"):  # rule (A1)
        Executor(spec, timing, xbus, shield, port, lambda s: (1.0, False))


def test_time_indexer_uses_the_executed_command_as_boundary_knot(spec: InterfaceSpec) -> None:
    timing = ChunkTiming(horizon_knots=16, knot_spacing_us=DELTA, fade_us=10_000, ell_max_us=45_000)
    xbus, indexer = XBus(spec, timing), TimeIndexer(spec, timing)
    indexer.record_executed(90_000, np.full(4, 0.4))
    indexer.record_executed(100_000, np.full(4, 0.5))
    xbus.publish(_chunk(100_000, 1.5), 110_000)
    value, hold = indexer.reference(xbus.window(), 110_000)  # half a knot after capture
    assert not hold and np.allclose(value, 0.5 + 0.5 * (1.5 - 0.5))


def test_m2_fast_path_has_no_blocking_primitive() -> None:
    assert scan_fast_path() == {}
