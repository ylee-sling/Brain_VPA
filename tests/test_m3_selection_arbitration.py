# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 3 verification: basal ganglia, association tracts, LC-NE, arbitration, closed loop.

Gates: Lemma 1 (rows L1-1 to L1-8), Corollary 1 (row C1), Proposition 10 (bounded escalation,
with a control), Eq. (3), Eq. (27), Eq. (28), and the closed fast loop of Algorithm 1 in
lockstep on the mock quadrotor.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np
import pytest
import torch
from conftest import rng_for

from brain_vpa.analysis import composition_bound, optimal_milestone_count, reset_radii
from brain_vpa.app.assembly import Stack, build_stack
from brain_vpa.association.projectors import (
    BodyBearing,
    GoalProjector,
    LatentSupport,
    SummaryProjector,
    interrupt_feature_dim,
    interrupt_features,
)
from brain_vpa.basal_ganglia.escalation import (
    EscalationLadder,
    LadderConfig,
    Level,
    RuleEngine,
    StopLine,
    rule_goal_packet,
)
from brain_vpa.basal_ganglia.milestone_fsm import (
    MilestoneFSM,
    ProgressTracker,
    conformal_threshold,
    default_threshold,
)
from brain_vpa.basal_ganglia.selector import PrimitiveSelector, masked_argmax
from brain_vpa.brainstem.lc_ne import LcNeConfig, SolverNoise, surprise, wake_threshold
from brain_vpa.config import BusConfig, ChunkConfig, StackConfig, from_mapping, to_mapping
from brain_vpa.contracts import (
    AllostaticEnvelope,
    FeedbackKind,
    GoalPacket,
    InterfaceSpec,
    InterruptCause,
    InterruptPacket,
    LatestValue,
    SymbolicPrecondition,
    SystemMonotonicClock,
)
from brain_vpa.contracts.rules import Guard, RecoveryRule, RuleStep, rule_feature_dim, rule_features
from brain_vpa.contracts.world import Pose, StepFlags
from brain_vpa.embodiments.quadrotor import MockQuadConfig, MockQuadrotor, QuadrotorEmbodiment
from brain_vpa.models import ModelConfig
from brain_vpa.numerics import KnnScore
from brain_vpa.runtime.fast_loop import FastLoopConfig
from brain_vpa.runtime.lockstep import ThreadedRunner
from brain_vpa.verification.source_scan import cross_region_imports, scan_fast_path

FOREST = np.array([[4.0, 0.5], [6.0, -1.5], [3.0, -2.5], [7.5, 2.0], [-3.0, 3.0], [5.0, 4.0]])
FAST_LADDER = LadderConfig(
    t_det_us=200_000, n1=1, t1_us=200_000, n2=1, t2_us=200_000, n3=1, t3_us=600_000, t_settle_us=0
)
ENVELOPE = AllostaticEnvelope(
    energy_budget_j=2e4, theta_max_c=85.0, v_ref_mps=2.0, time_budget_us=60_000_000
)


# ===========================================================================
# Lemma 1: split-conformal gate thresholds
# ===========================================================================
def _false_pass_rate(
    rng: np.random.Generator,
    n: int,
    eps: float,
    trials: int,
    *,
    shift: float = 1.0,
    ties: bool = False,
) -> tuple[float, float, int]:
    k = math.floor(eps * (n + 1) + 1e-12)
    scores = rng.gamma(3.0, 1.0, size=(trials, n + 1))
    if ties:
        scores = np.floor(4.0 * scores)
    tau = np.partition(scores[:, :n], k - 1, axis=1)[:, k - 1]
    assert tau[0] == conformal_threshold(
        scores[0, :n], eps
    )  # the library picks the same order statistic
    passes = shift * scores[:, n] < tau
    rate = float(passes.mean())
    return rate, math.sqrt(max(rate * (1 - rate), 1e-12) / trials), k


@pytest.mark.parametrize(
    ("n", "eps", "k"),
    [(19, 0.05, 1), (57, 0.07, 4), (99, 0.10, 10), (199, 0.05, 10), (500, 0.02, 10)],
)
def test_conformal_false_pass_rate_rows_L1_1_to_L1_5(n: int, eps: float, k: int) -> None:
    rate, se, k_used = _false_pass_rate(rng_for(4, n), n, eps, 40_000)
    assert k_used == k
    assert rate <= k / (n + 1) + 4 * se  # P(s_{n+1} < tau) <= k / (n + 1) <= eps
    assert abs(rate - k / (n + 1)) <= 4 * se  # and the bound is tight for continuous scores


def test_conformal_ties_and_exchangeability_rows_L1_7_L1_8() -> None:
    tied, _, _ = _false_pass_rate(rng_for(4, 10), 199, 0.05, 40_000, ties=True)
    assert tied <= 0.05  # ties only make the gate more conservative
    shifted, se, _ = _false_pass_rate(rng_for(4, 11), 199, 0.05, 40_000, shift=0.8)
    assert shifted > 0.05 + 4 * se  # control: without exchangeability the guarantee is void
    with pytest.raises(ValueError, match="at least 19"):
        conformal_threshold(np.arange(18.0), 0.05)
    with pytest.raises(ValueError):
        conformal_threshold(np.arange(100.0), 1.0)
    assert default_threshold(0.35, 256, 1.0) == pytest.approx(0.35 * math.sqrt(512.0))


# ===========================================================================
# Corollary 1: milestone density
# ===========================================================================
def test_milestone_density_row_C1() -> None:
    rng = rng_for(7)
    worst = 0.0
    for _ in range(200):
        eps, horizon = rng.uniform(1e-4, 1e-2), rng.uniform(100.0, 2000.0)
        l_v, r_bar, c_rec = rng.uniform(0.1, 5.0), rng.uniform(0.01, 1.0), rng.uniform(0.0, 50.0)
        m_star, best = optimal_milestone_count(
            eps=eps, horizon=horizon, l_v=l_v, r_bar=r_bar, c_rec=c_rec
        )
        kwargs = {"eps": eps, "horizon": horizon, "l_v": l_v, "r_bar": r_bar, "c_rec": c_rec}
        grid = m_star * np.linspace(0.2, 5.0, 4_801)
        values = [composition_bound(n_milestones=m, **kwargs) for m in grid]
        worst = max(worst, abs(min(values) - best) / best)
        assert composition_bound(n_milestones=m_star, **kwargs) == pytest.approx(best, rel=1e-12)
        assert m_star == pytest.approx(horizon * math.sqrt(eps / (2 * l_v * r_bar)))
    assert (
        worst < 1e-9
    )  # the grid minimum is the closed form 2 T sqrt(2 eps L_V r_bar) + eps T C_rec
    r_bar, r = reset_radii(tau=1.0, delta_eta=0.2, mu_e=0.5, l_e=2.0)
    assert (r_bar, r) == (pytest.approx(2.4), pytest.approx(0.4))
    assert r_bar / r == pytest.approx((2.0 / 0.5) * (1.2 / 0.8))  # Eq. (29)
    with pytest.raises(ValueError):
        reset_radii(tau=0.1, delta_eta=0.2, mu_e=0.5, l_e=2.0)


# ===========================================================================
# Basal ganglia: selector, gate, stop line, ladder
# ===========================================================================
def _goal(spec: InterfaceSpec, z_goals: np.ndarray, **overrides: Any) -> GoalPacket:
    m = z_goals.shape[0]
    fields: dict[str, Any] = {
        "k": 1,
        "ack": 0,
        "t_snap_us": 0,
        "z_snap": np.zeros(spec.d_latent, dtype=np.float16),
        "c_text": np.zeros(spec.d_text, dtype=np.float16),
        "z_goals": z_goals.astype(np.float16),
        "preconditions": tuple(SymbolicPrecondition.always(spec.d_state) for _ in range(m)),
        "mask": np.ones(spec.n_primitives, dtype=np.bool_),
        "dwell_timeouts_us": np.full(m, 60_000_000, dtype=np.int64),
        "shield_param_index": 0,
        "envelope": ENVELOPE,
        "ttl_us": 600_000_000,
    }
    fields.update(overrides)
    return GoalPacket(**fields)


def test_masked_selection_eq3_and_logit_growth() -> None:
    assert masked_argmax(np.array([0.1, 0.9, 0.5, 0.7]), np.array([True, False, True, True])) == 3
    assert masked_argmax(np.array([0.3, 0.3]), np.array([True, True])) == 0  # ties: lowest index
    assert (
        masked_argmax(np.array([0.1, 0.2, 9.0]), np.array([True, True])) == 1
    )  # short mask disables new tokens
    with pytest.raises(ValueError):
        masked_argmax(np.array([0.1, 0.9]), np.array([False, False]))
    selector = PrimitiveSelector(
        d_latent=256, d_text=512, n_primitives=6, d_goal_feature=4, hidden=32
    )
    z, zg, c, g = (
        torch.randn(64, 256),
        torch.randn(64, 256),
        torch.randn(64, 512),
        torch.randn(64, 4),
    )
    before = selector(z, zg, c, g).clone()
    assert selector.add_logit() == 6
    torch.nn.init.normal_(selector.extra_w[0], std=0.5)
    after = selector(z, zg, c, g)
    assert after.shape == (64, 7) and torch.equal(
        after[:, :6], before
    )  # old logits are frozen, bit for bit
    recruited = after[:, 6] > before.max(dim=1).values
    changed = after.argmax(dim=1) != before.argmax(dim=1)
    assert torch.equal(changed, recruited)  # the choice changes exactly on the recruitment set R_k
    assert 0 < int(recruited.sum()) < 64
    with pytest.raises(ValueError):
        selector(z, zg, c)


def test_conjunctive_debounced_gate_eq28(spec: InterfaceSpec) -> None:
    z_goals = np.zeros((2, 256))
    z_goals[1] = 3.0
    altitude = SymbolicPrecondition.band(spec.d_state, index=8, low=1.0, high=2.0)
    goal = _goal(
        spec,
        z_goals,
        preconditions=(altitude, SymbolicPrecondition.always(17)),
        dwell_timeouts_us=np.array([500_000, 500_000], dtype=np.int64),
    )
    fsm = MilestoneFSM(goal, 1.0, n_dw=3, t_start_us=0)
    near, far = np.full(256, 0.01), np.full(256, 1.0)
    ok, low = np.zeros(17, dtype=np.float32), np.zeros(17, dtype=np.float32)
    ok[8] = 1.5
    assert not fsm.step(near, low, 0).gate  # latent test passes, symbolic precondition fails
    assert not fsm.step(far, ok, 20_000).gate  # precondition holds, latent test fails
    assert fsm.step(near, ok, 40_000).gate and fsm.m == 1  # holds once: debounced
    assert fsm.step(near, ok, 60_000).m == 1
    fsm.step(far, ok, 80_000)  # interrupted: the count restarts
    for t in (100_000, 120_000):
        assert not fsm.step(near, ok, t).advanced
    advanced = fsm.step(near, ok, 140_000)
    assert (
        advanced.advanced and advanced.m == 2 and fsm.dwell_us(140_000) == 0
    )  # pointer is monotone
    second = np.full(256, 3.0)
    assert not fsm.step(second, ok, 600_000).dwell_exceeded  # 460 ms on milestone 2
    assert fsm.step(far, ok, 640_001).dwell_exceeded  # 500.001 ms: DWELL instead of a silent stall
    for t in (660_000, 680_000):
        fsm.step(second, ok, t)
    done = fsm.step(second, ok, 700_000)
    assert done.complete and done.m == 2 and not done.dwell_exceeded
    with pytest.raises(ValueError):
        MilestoneFSM(goal, [1.0, 1.0, 1.0], n_dw=3, t_start_us=0)


def test_progress_events() -> None:
    tracker = ProgressTracker(delta_p=0.5)
    assert not tracker.update(10.0, False)  # first sample sets D_0
    assert not tracker.update(9.6, False)  # improves by less than delta_p
    assert tracker.update(9.5, False)  # new best by at least delta_p
    assert not tracker.update(9.4, False) and tracker.update(8.9, False)
    assert tracker.update(50.0, True) and not tracker.update(50.0, False)  # an advance is progress


def test_stop_line_only_reduces_motion() -> None:
    line = StopLine(("cortex", "governor"))
    assert line.scale(0) == 1.0
    line.request("cortex", 0.5, now_us=0, hold_us=1_000)
    line.request("governor", 0.0, now_us=0, hold_us=500)
    assert line.scale(400) == 0.0  # the minimum wins
    assert line.scale(501) == 0.5 and line.scale(1_001) == 1.0  # requests expire
    line.request("cortex", 0.2, now_us=2_000, hold_us=1_000)
    line.release("cortex")
    assert line.scale(2_500) == 1.0
    with pytest.raises(ValueError):
        line.request("cortex", 1.5, now_us=0, hold_us=1)  # adding motion needs the checks of (A4)


def _run_ladder(
    cfg: LadderConfig, step_us: int, *, until_us: int
) -> list[tuple[int, Level, int, bool]]:
    ladder = EscalationLadder(cfg, 0)
    trace = []
    for t in range(0, until_us + 1, step_us):
        status = ladder.update(t)
        trace.append((t, status.level, status.attempt, status.attempt_started))
    return trace


def test_bounded_escalation_proposition_10() -> None:
    cfg = LadderConfig(
        t_det_us=300_000,
        n1=2,
        t1_us=100_000,
        n2=3,
        t2_us=200_000,
        n3=2,
        t3_us=500_000,
        t_settle_us=0,
    )
    assert cfg.t_esc_us == 300_000 + 200_000 + 600_000 + 1_000_000
    trace = _run_ladder(cfg, 10_000, until_us=cfg.t_esc_us + 50_000)
    first_l4 = next(t for t, level, _, _ in trace if level is Level.L4)
    assert first_l4 == cfg.t_esc_us  # L4 exactly at T_esc when nothing makes progress
    starts = [(level, attempt) for _, level, attempt, started in trace if started]
    assert starts == [
        (Level.L1, 1),
        (Level.L1, 2),
        (Level.L2, 1),
        (Level.L2, 2),
        (Level.L2, 3),
        (Level.L3, 1),
        (Level.L3, 2),
        (Level.L4, 0),
    ]
    rng = rng_for(8)
    for _ in range(200):  # any update period, any hard-cause jumps: never later than T_esc
        ladder, t, reached = EscalationLadder(cfg, 0), 0, None
        while reached is None and t < 2 * cfg.t_esc_us:
            t += int(rng.integers(1, 90_000))
            jump = Level(int(rng.integers(1, 4))) if rng.random() < 0.02 else None
            if ladder.update(t, at_least=jump).level is Level.L4:
                reached = t
        assert reached is not None and reached - cfg.t_esc_us < 90_000
    skipping = LadderConfig(
        t_det_us=100_000, n1=0, t1_us=1, n2=0, t2_us=1, n3=1, t3_us=50_000, t_settle_us=0
    )
    assert (
        EscalationLadder(skipping, 0).update(100_000).level is Level.L3
    )  # empty levels are skipped


def test_mission_bound_and_counter_reset_control() -> None:
    cfg = LadderConfig(
        t_det_us=100_000,
        n1=1,
        t1_us=100_000,
        n2=1,
        t2_us=100_000,
        n3=1,
        t3_us=100_000,
        t_settle_us=0,
    )
    m_max, d0, delta_p = 3, 2.0, 0.5
    budget = m_max * (1 + math.ceil(d0 / delta_p))  # progress events a mission can have
    ladder, t, events = EscalationLadder(cfg, 0), 0, 0
    while ladder.level is not Level.L4:
        t += 10_000
        last_moment = (
            t - ladder._t_progress == cfg.t_esc_us - 10_000
        )  # progress as late as possible
        progress = last_moment and events < budget
        events += int(progress)
        ladder.update(t, progress=progress)
    assert events == budget and t <= cfg.mission_bound_us(m_max, d0, delta_p)
    # Control: if counters reset without a progress event, the ladder never terminates.
    cheating, t = EscalationLadder(cfg, 0), 0
    while t < 10 * cfg.mission_bound_us(m_max, d0, delta_p):
        t += 10_000
        status = cheating.update(t)
        if status.level is Level.L3 and status.attempt_started:
            cheating.update(t, progress=True)  # a "reset" that no progress event justifies
    assert cheating.level is not Level.L4


# ===========================================================================
# LC-NE gate (Eq. 27)
# ===========================================================================
def test_surprise_score_and_priced_threshold_eq27() -> None:
    cfg = LcNeConfig(
        w_sigma=1.0, w_dwell=2.0, w_backoff=0.5, w_ood=1.0, theta0=2.0, kappa_w=0.1, e_wake_j=30.0
    )
    assert wake_threshold(cfg, 0.0) == 2.0
    assert wake_threshold(cfg, 0.5) == pytest.approx(
        2.0 + 0.1 * 0.5 * 30.0
    )  # theta_0 + kappa_w mu_E E_wake
    kwargs = {
        "sigma_bar": 0.15,
        "sigma_crit": 0.3,
        "dwell_us": 2_500_000,
        "dwell_timeout_us": 10_000_000,
        "backoffs": 1,
        "n1": 2,
        "ood": 0.4,
    }
    result = surprise(cfg, threshold=2.0, **kwargs)
    assert result.score == pytest.approx(0.5 + 2.0 * 0.25 + 0.5 * 0.5 + 0.4)
    assert not result.wake and result.dominant is InterruptCause.UNCERTAINTY
    assert surprise(cfg, threshold=1.65, **kwargs).wake  # s_LC >= theta_w
    priced = surprise(cfg, threshold=wake_threshold(cfg, 0.5), **{**kwargs, "ood": 1.5})
    assert (
        priced.score == pytest.approx(2.75) and not priced.wake
    )  # a higher energy price keeps the cortex asleep
    assert priced.dominant is InterruptCause.NOVEL
    with pytest.raises(ValueError):
        LcNeConfig(g_tonic=0.0)


def test_solver_noise_phasic_persistence_and_tonic_redraw() -> None:
    noise = SolverNoise(16, 4, seed=3)
    first = noise.sample(tonic=False, gain=1.0)
    assert torch.equal(noise.sample(tonic=False, gain=1.0), first)  # phasic: persistent noise
    assert torch.equal(noise.sample(tonic=False, gain=0.5), 0.5 * first)  # A(0) = g_t xi_t
    explored = noise.sample(tonic=True, gain=1.0)
    assert explored.shape == (1, 16, 4) and not torch.equal(explored, first)  # tonic: fresh noise
    assert torch.equal(SolverNoise(16, 4, seed=3).sample(tonic=False, gain=1.0), first)  # seeded


# ===========================================================================
# Association tracts and rules
# ===========================================================================
def test_projectors_support_check_and_bearing(spec: InterfaceSpec) -> None:
    projector = GoalProjector(d_cortex=512, d_latent=256, hidden=32)
    z_snap = torch.randn(2, 256)
    assert torch.equal(projector(torch.randn(2, 512), z_snap), z_snap)  # untrained: "stay here"
    rng = rng_for(30)
    bank = rng.standard_normal((300, 256)) * 0.5
    support = LatentSupport(KnnScore(bank, k=5))
    inside = _goal(spec, bank[:2] + 0.01)
    outside = _goal(spec, np.stack([bank[0], np.full(256, 30.0)]))
    assert support(inside) and not support(outside)  # every milestone must lie in the support (G1)
    assert np.allclose(support.retrieve(np.full(256, 30.0)), bank[np.argmax(bank.sum(1))], atol=5.0)
    assert (
        support.score(support.retrieve(np.full(256, 30.0))) <= 1.0
    )  # retrieval is in-support by construction
    adapter = QuadrotorEmbodiment(spec)
    pose_box: LatestValue[Pose | None] = LatestValue(None, name="pose")
    bearing = BodyBearing(pose_box, adapter.bearing)
    ahead_left = _goal(
        spec, bank[:1], goal_features=np.array([2.0, 2.0, 1.5, 0.0], dtype=np.float32)
    )
    assert bearing(ahead_left) is None  # no pose yet: the sector check does not apply
    pose_box.publish(Pose(np.array([0.0, 0.0, 1.5]), 0.0))
    assert bearing(ahead_left) == pytest.approx(math.pi / 4)
    pose_box.publish(Pose(np.array([0.0, 0.0, 1.5]), math.pi / 2))
    assert bearing(ahead_left) == pytest.approx(-math.pi / 4)  # body frame
    assert bearing(inside) is None
    feature = adapter.goal_feature(
        Pose(np.array([1.0, 0.0, 1.5]), math.pi / 2), np.array([1.0, 3.0, 2.5, math.pi])
    )
    assert np.allclose(feature, [3.0, 0.0, 1.0, math.pi / 2], atol=1e-6)


def test_interrupt_features_for_p_up(spec: InterfaceSpec) -> None:
    from brain_vpa.contracts import EnergyThermalState, ShieldConstraintSummary

    summary = ShieldConstraintSummary(
        barrier_points_body_m=np.zeros((0, 3), dtype=np.float32),
        free_range_m=np.full(spec.n_sectors, 4.0, dtype=np.float32),
        azimuth_min_rad=-math.pi,
        azimuth_max_rad=math.pi,
        retrace_available=True,
    )
    packet = InterruptPacket(
        j=3, cause=InterruptCause.BLOCKED, t_us=10, z=np.ones(256, dtype=np.float16), m=2,
        sigma_bar_window=np.full(spec.sigma_window, 0.2, dtype=np.float32), b=summary, keyframes=(),
        energy_thermal=EnergyThermalState(energy_j=5_000.0, theta_c=60.0),
    )  # fmt: skip
    features = interrupt_features(packet)
    assert features.shape == (interrupt_feature_dim(spec),) and features.dtype == np.float32
    cause = features[256 + spec.sigma_window : 256 + spec.sigma_window + 6]
    assert cause.tolist() == [0, 0, 1, 0, 0, 0]
    out = SummaryProjector(interrupt_feature_dim(spec), 512, hidden=32)(
        torch.from_numpy(features)[None]
    )
    assert out.shape == (1, 512)


def _always(spec: InterfaceSpec) -> Guard:
    return Guard((SymbolicPrecondition.always(rule_feature_dim(spec)),))


def test_rule_engine_is_deterministic_and_bounded(spec: InterfaceSpec) -> None:
    step = RuleStep(
        u=2,
        z_goal=np.zeros(256, dtype=np.float16),
        precondition=SymbolicPrecondition.always(17),
        dwell_timeout_us=500_000,
    )
    narrow = Guard(
        (SymbolicPrecondition.band(rule_feature_dim(spec), index=17, low=2.0, high=3.0),)
    )  # m in [2, 3]
    general = RecoveryRule(
        "detour", InterruptCause.BLOCKED, _always(spec), (step, step), priority=1
    )
    special = RecoveryRule(
        "regrasp", InterruptCause.BLOCKED, narrow, (step,), priority=5, shield_param_index=1
    )
    other = RecoveryRule("wait", InterruptCause.DWELL, _always(spec), (step,))
    engine = RuleEngine([general, other, special])
    from brain_vpa.contracts import ShieldConstraintSummary

    summary = ShieldConstraintSummary(
        np.zeros((0, 3), dtype=np.float32),
        np.full(spec.n_sectors, 3.0, dtype=np.float32),
        -math.pi,
        math.pi,
        False,
    )
    state = np.zeros(17, dtype=np.float32)
    at_m2, at_m1 = rule_features(state, 2, summary), rule_features(state, 1, summary)
    assert at_m2.shape == (rule_feature_dim(spec),) and at_m2[17] == 2.0 and at_m2[18] == 3.0
    assert (
        engine.match(InterruptCause.BLOCKED, at_m2) is special
    )  # higher priority wins where guards overlap
    assert engine.match(InterruptCause.BLOCKED, at_m1) is general
    assert engine.match(InterruptCause.DWELL, at_m1) is other
    assert engine.match(InterruptCause.NOVEL, at_m1) is None
    engine.begin(general)
    assert (
        engine.match(InterruptCause.BLOCKED, at_m1) is None
    )  # max_reentry = 0: escalate instead of looping
    engine.reset()
    assert engine.match(InterruptCause.BLOCKED, at_m1) is general
    base = _goal(spec, np.ones((1, 256)))
    packet, forced = rule_goal_packet(
        special, base, n_primitives=6, t_snap_us=5, z_snap=np.zeros(256, dtype=np.float16)
    )
    assert forced == (2,) and packet.mask.tolist() == [False, False, True, False, False, False]
    assert packet.shield_param_index == 1 and packet.spec_violation(spec) is None
    assert general.total_timeout_us == 1_000_000


# ===========================================================================
# Closed fast loop in lockstep (Algorithm 1) on the mock quadrotor
# ===========================================================================
def _stack(tiny_cfg: ModelConfig, **overrides: Any) -> Stack:
    fields: dict[str, Any] = {
        "model": tiny_cfg,
        "ladder": FAST_LADDER,
        "fast": FastLoopConfig(cortex_link_required=False),
        "bus": BusConfig(refractory_us=100_000),
        "chunk": ChunkConfig(latency_ticks=2),
    }
    rules = overrides.pop("rules", None)
    obstacles = overrides.pop("obstacles", FOREST)
    fields.update(overrides)
    cfg = StackConfig(**fields)
    return build_stack(cfg, MockQuadrotor(cfg.spec(), obstacles), rules=rules)


def _z_now(stack: Stack) -> np.ndarray:
    obs = stack.plant.observe(0)
    with torch.no_grad():
        z, _ = stack.models.encode(torch.from_numpy(obs.views[None]))
    return z[0].numpy().astype(np.float64)


def test_without_a_plan_the_vehicle_holds_and_nothing_escalates(tiny_cfg: ModelConfig) -> None:
    stack = _stack(tiny_cfg)
    summary = stack.lockstep().run(400)
    plant = stack.plant
    assert isinstance(plant, MockQuadrotor)
    assert np.allclose(plant.position, [0.0, 0.0, 1.5]) and summary.decisions == 199
    assert summary.interrupts == 0 and summary.max_level == 0 and not summary.terminal
    assert stack.buses.x.stats().published == 199  # hold chunks keep the reference defined


def test_plan_installs_and_milestones_advance_to_completion(tiny_cfg: ModelConfig) -> None:
    stack = _stack(tiny_cfg)
    z0 = _z_now(stack)
    stack.buses.d.submit(_goal(stack.spec, np.stack([z0, z0])), 0)
    summary = stack.lockstep().run(40, keep_reports=True)
    assert summary.installs == 1 and summary.milestone_advances == 1 and summary.complete
    ack = stack.buses.d.poll_feedback()
    assert ack is not None and ack.kind is FeedbackKind.ACK
    reports = summary.reports
    assert [r.m for r in reports[:8]] == [1, 1, 2, 2, 2, 2, 2, 2]  # n_dw = 3 decisions per gate
    assert reports[2].advanced and reports[2].flags & StepFlags.MILESTONE
    assert reports[5].complete and reports[6].hold  # plan finished: hold until the next packet
    assert not any(r.hold for r in reports[:5]) and summary.max_level == 0


def test_stall_climbs_the_ladder_and_reaches_L4_within_T_esc(tiny_cfg: ModelConfig) -> None:
    stack = _stack(tiny_cfg)
    hippocampus = stack.buses.i.subscribe("hippocampus")
    far = _z_now(stack) + 100.0  # a milestone the random policy will never reach
    stack.buses.d.submit(_goal(stack.spec, far[None]), 0)
    runner = stack.lockstep()
    summary = runner.run(400, keep_reports=True)
    assert summary.terminal and summary.max_level == 4
    levels = [int(r.level) for r in summary.reports]
    assert sorted(set(levels)) == [0, 1, 2, 3, 4] and levels == sorted(
        levels
    )  # one way, no skipping
    t_d = stack.schedule.t_d_us
    last_progress = max(
        (i for i, r in enumerate(summary.reports) if r.progress or r.installed), default=0
    )
    first_l4 = next(i for i, r in enumerate(summary.reports) if r.terminal)
    assert (first_l4 - last_progress) * t_d <= FAST_LADDER.t_esc_us + t_d  # Proposition 10
    raised = [r.raised for r in summary.reports if r.raised is not None]
    assert raised == [InterruptCause.BLOCKED]  # the cortex is asked once, at L3
    packet = hippocampus.poll()
    assert packet is not None and packet.cause is InterruptCause.BLOCKED and packet.m == 1
    assert (
        packet.spec_violation(stack.spec) is None
        and len(packet.keyframes) <= stack.spec.max_keyframes
    )
    assert (
        stack.buses.i.outstanding_epoch is None
    )  # explicit hand-off to the terminal safe behavior
    recovery = [r for r in summary.reports if r.level is Level.L1]
    waiting = [r for r in summary.reports if r.level is Level.L3]
    assert recovery and all(
        r.hold for r in waiting[1:]
    )  # the subcortex holds while the cortex replans
    assert all(r.hold for r in summary.reports[first_l4 + 1 :])
    plant = stack.plant
    assert isinstance(plant, MockQuadrotor) and not plant.crashed


def test_cortical_replan_with_matching_epoch_resolves_the_interrupt(tiny_cfg: ModelConfig) -> None:
    stack = _stack(tiny_cfg)
    inbox = stack.buses.i.subscribe("cortex")
    far = _z_now(stack) + 100.0
    stack.buses.d.submit(_goal(stack.spec, far[None]), 0)
    answered: list[int] = []

    def cortex(now_us: int) -> None:  # a scripted planner that answers 100 ms after the interrupt
        stack.buses.d.keep_alive(now_us)
        packet = inbox.poll()
        if packet is not None:
            answered.append(now_us + 100_000)
        if answered and now_us >= answered[0]:
            interrupt = stack.buses.i.latest()
            assert interrupt is not None
            reachable = interrupt.z.astype(np.float64)[None]
            stack.buses.d.submit(
                _goal(stack.spec, reachable, k=2, ack=interrupt.j, t_snap_us=interrupt.t_us), now_us
            )
            answered.clear()

    summary = stack.lockstep(background=cortex).run(260, keep_reports=True)
    assert summary.installs == 2 and summary.interrupts == 1 and not summary.terminal
    assert summary.complete and summary.reports[-1].level is Level.L0  # progress reset the ladder
    assert stack.buses.i.outstanding_epoch is None
    installed = stack.buses.d.active()
    assert installed is not None and installed.ack == stack.buses.i.epoch == 1


def test_dwell_timeout_raises_dwell_instead_of_stalling(tiny_cfg: ModelConfig) -> None:
    # The raise at the timeout itself, so without stop-then-snapshot (on by default since M13).
    slow_ladder = LadderConfig(t_det_us=60_000_000, t_settle_us=0)
    stack = _stack(tiny_cfg, ladder=slow_ladder)
    log = stack.buses.i.subscribe("hippocampus")
    far = _z_now(stack) + 100.0
    stack.buses.d.submit(
        _goal(stack.spec, far[None], dwell_timeouts_us=np.array([300_000], dtype=np.int64)), 0
    )
    summary = stack.lockstep().run(60, keep_reports=True)
    raised = [(i, r.raised) for i, r in enumerate(summary.reports) if r.raised is not None]
    assert [cause for _, cause in raised] == [InterruptCause.DWELL]
    index = raised[0][0]
    assert 300_000 < index * stack.schedule.t_d_us <= 300_000 + 3 * stack.schedule.t_d_us
    packet = log.poll()
    assert packet is not None and packet.cause is InterruptCause.DWELL
    assert summary.reports[-1].level is Level.L3 and summary.reports[-1].hold


def _rule(spec: InterfaceSpec, z_goal: np.ndarray, timeout_us: int) -> RecoveryRule:
    step = RuleStep(
        u=1,
        z_goal=z_goal.astype(np.float16),
        precondition=SymbolicPrecondition.always(spec.d_state),
        dwell_timeout_us=timeout_us,
    )
    return RecoveryRule(
        "back-and-sidestep", InterruptCause.BLOCKED, _always(spec), (step,), shield_param_index=1
    )


def test_consolidated_rule_runs_at_L2_before_the_cortex_is_woken(
    tiny_cfg: ModelConfig, spec: InterfaceSpec
) -> None:
    probe = _stack(tiny_cfg)
    z0 = _z_now(probe)
    stack = _stack(tiny_cfg, rules=RuleEngine([_rule(spec, z0, 1_000_000)]))
    stack.buses.d.submit(_goal(stack.spec, (z0 + 100.0)[None]), 0)
    summary = stack.lockstep().run(400, keep_reports=True)
    switch = next(i for i, r in enumerate(summary.reports) if r.flags & StepFlags.SUBGOAL_SWITCH)
    first_interrupt = next(i for i, r in enumerate(summary.reports) if r.raised is not None)
    assert summary.reports[switch].level is Level.L2 and switch < first_interrupt
    in_rule = summary.reports[switch + 1 : switch + 3]
    assert all(r.u == 1 for r in in_rule)  # the rule forces its primitive
    assert not any(
        r.progress for r in summary.reports[switch:first_interrupt]
    )  # rule steps are not progress
    assert summary.interrupts == 1 and summary.terminal  # the rule did not help: escalate, then L4


def test_rule_step_timeout_escalates_at_once(tiny_cfg: ModelConfig, spec: InterfaceSpec) -> None:
    probe = _stack(tiny_cfg)
    z0 = _z_now(probe)
    failing = RuleEngine(
        [_rule(spec, z0 + 100.0, 60_000)]
    )  # the rule's own milestone is unreachable
    # The LC-NE gate is out of the way: its dwell term sees the rule step's 60 ms timeout too and
    # may wake the cortex (cause DWELL) a decision before ELSE ESCALATE, depending on the random
    # model's trajectory. This test is about ELSE ESCALATE.
    stack = _stack(tiny_cfg, rules=failing, lcne=LcNeConfig(theta0=1e9))
    stack.buses.d.submit(_goal(stack.spec, (z0 + 100.0)[None]), 0)
    summary = stack.lockstep().run(120, keep_reports=True)
    switch = next(i for i, r in enumerate(summary.reports) if r.flags & StepFlags.SUBGOAL_SWITCH)
    first_l3 = next(i for i, r in enumerate(summary.reports) if r.level is Level.L3)
    t_d = stack.schedule.t_d_us
    assert (
        (first_l3 - switch) * t_d <= 60_000 + 3 * t_d < FAST_LADDER.t2_us
    )  # ELSE ESCALATE, before T_2 runs out
    assert [r.raised for r in summary.reports if r.raised is not None][0] is InterruptCause.BLOCKED


def test_link_loss_finishes_held_milestones_then_goes_terminal(tiny_cfg: ModelConfig) -> None:
    stack = _stack(
        tiny_cfg,
        fast=FastLoopConfig(cortex_link_required=True),
        bus=BusConfig(cortex_timeout_us=300_000, refractory_us=100_000),
    )
    log = stack.buses.i.subscribe("hippocampus")
    z0 = _z_now(stack)
    stack.buses.d.submit(_goal(stack.spec, np.stack([z0, z0])), 0)  # then the cortex goes silent
    summary = stack.lockstep().run(80, keep_reports=True)
    assert summary.complete and summary.terminal  # it never waits on the link (G4)
    causes = [p.cause for p in log.drain()]
    assert causes == [InterruptCause.LINK]
    completed = next(i for i, r in enumerate(summary.reports) if r.complete)
    terminal = next(i for i, r in enumerate(summary.reports) if r.terminal)
    assert completed <= terminal  # the held milestones are finished first


def test_lockstep_runs_are_reproducible_and_the_shield_keeps_clearance(
    tiny_cfg: ModelConfig,
) -> None:
    # A wandering random policy: under K2 the random solver's innovations integrate, which
    # takes the vehicle into the trees and exercises the shield (not a deployed setting).
    wanderer = dataclasses.replace(tiny_cfg, k2=True)

    def fly() -> tuple[np.ndarray, float, int]:
        torch.manual_seed(1)
        stack = _stack(wanderer, ladder=LadderConfig(t_det_us=600_000_000))
        far = _z_now(stack) + 100.0
        stack.buses.d.submit(_goal(stack.spec, far[None]), 0)
        runner = stack.lockstep()
        trajectory = []
        for _ in range(1_500):
            runner.step()
            trajectory.append(stack.plant.position.copy())  # type: ignore[attr-defined]
        plant = stack.plant
        assert isinstance(plant, MockQuadrotor)
        return np.array(trajectory), plant.min_clearance_m, runner.summary.shield_interventions

    first, clearance, interventions = fly()
    second, _, _ = fly()
    assert np.array_equal(first, second)  # same seeds, same virtual time: bit-identical runs
    assert np.linalg.norm(first[-1] - first[0]) > 0.5  # the random policy does move the vehicle
    assert clearance > 0.0 and interventions > 0  # 15 s in the forest without contact


def test_threaded_runner_runs_both_tiers_on_the_wall_clock(tiny_cfg: ModelConfig) -> None:
    cfg = StackConfig(
        model=tiny_cfg,
        fast=FastLoopConfig(cortex_link_required=False),
        ladder=LadderConfig(t_det_us=600_000_000),
    )
    clock = SystemMonotonicClock()
    stack = build_stack(cfg, MockQuadrotor(cfg.spec(), FOREST, MockQuadConfig()), clock=clock)
    stack.buses.d.submit(
        _goal(stack.spec, (_z_now(stack) + 100.0)[None], t_snap_us=clock.now_us()), clock.now_us()
    )
    runner = ThreadedRunner(
        schedule=stack.schedule,
        clock=clock,
        plant=stack.plant,
        reflex=stack.reflex,
        fast=stack.fast,
    )
    runner.run(0.6)  # raises if either thread failed, including on a single-writer violation
    assert runner.reflex_ticks >= 20 and runner.decisions >= 5
    assert stack.buses.d.active() is not None and stack.buses.x.stats().published >= 5


def test_config_round_trips_through_plain_mappings() -> None:
    cfg = StackConfig(ladder=FAST_LADDER, chunk=ChunkConfig(fade_us=15_000))
    again = from_mapping(StackConfig, to_mapping(cfg))
    assert again == cfg and again.shield[0].margin_m == 0.55 and isinstance(again.shield, tuple)
    # (320 - 60 - 15) // 20 - 1 at the default ell_max of 60 ms (J25; 12 at run 5's 45 ms)
    assert cfg.chunk.build(cfg.spec()).missed_decision_tolerance(cfg.schedule.build().t_d_us) == 11
    default = StackConfig()
    timing = default.chunk.build(default.spec())
    # w = 10 ms: no overlap for up to 10 ms of age jitter (ell_max - ell_min), and overlap beyond.
    jitter = timing.ell_max_us - 10_000
    assert timing.fade_us == 10_000 and not timing.fades_can_overlap(20_000, jitter)
    assert timing.fades_can_overlap(20_000, jitter - 1)
    with pytest.raises(KeyError, match="unknown configuration keys"):
        from_mapping(StackConfig, {"laddr": {}})
    with pytest.raises(ValueError):
        StackConfig(embodiment="hexapod").spec()


def test_regions_do_not_import_each_other_and_the_fast_path_cannot_block() -> None:
    assert cross_region_imports() == {}
    assert scan_fast_path() == {}
