# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 8: evaluation harness (Section 4, Table 6) and DAgger data collection.

Statistics are checked against closed forms and against the numbers of the paper itself
(the Wilson intervals of Section 1 and the per-arm sample size of Section 4.1). The
registry is checked for coverage of Table 6 and for isolation of its overrides. The runtime
hooks are checked for transparency and for never making a hot path wait. Collection is
checked end to end: missions on the mock vehicle and through the PX4 adapter, shards on
disk, and one training step of Stage 1 and of Stage 2 on them.
"""

from __future__ import annotations

import dataclasses
import json
import math
import threading
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pytest
import torch

from brain_vpa.amygdala.shield import BarrierShield, MonitorShield
from brain_vpa.app import collect_dagger, run_eval
from brain_vpa.app.assembly import attach_governor, build_stack
from brain_vpa.basal_ganglia.escalation import LadderConfig
from brain_vpa.brainstem.timeindex import TimeIndexer
from brain_vpa.config import StackConfig, default_shield_set, from_mapping, to_mapping
from brain_vpa.contracts import InterfaceSpec
from brain_vpa.contracts.buses import LatestValue, SpscRing, XBus
from brain_vpa.contracts.clock import ChunkTiming, SystemMonotonicClock
from brain_vpa.contracts.packets import ExecutionChunk, ShieldConstraintSummary
from brain_vpa.contracts.world import Pose, ShieldObservation
from brain_vpa.diencephalon.hypothalamus.barriers import ThermalBarrier
from brain_vpa.diencephalon.hypothalamus.governor import GovernorConfig, GovernorInputs
from brain_vpa.diencephalon.hypothalamus.profiles import planning_profiles
from brain_vpa.embodiments.quadrotor import MockQuadrotor
from brain_vpa.eval import stats
from brain_vpa.eval.baselines import FixedModeGovernor, ReactiveGovernor
from brain_vpa.eval.dagger import (
    BOOTSTRAP_RUNTIME,
    BOOTSTRAP_STACK,
    DaggerConfig,
    assemble_episode,
    collect,
    hindsight_milestones,
)
from brain_vpa.eval.expert import PrivilegedExpert, label_primitive
from brain_vpa.eval.missions import (
    MissionConfig,
    Outcome,
    goal_precondition,
    mission_stack,
    mock_plant,
    seeded_models,
)
from brain_vpa.eval.probe import (
    CollectionProbe,
    LearnerContext,
    MixingConfig,
    PerturbationConfig,
    TickRecord,
)
from brain_vpa.eval.recorder import (
    DecisionLog,
    ResourceLog,
    RunLog,
    RunRecorder,
    TickLog,
    shield_geometry,
)
from brain_vpa.eval.registry import (
    ARMS,
    FAMILIES,
    KINDS,
    Arm,
    RuntimeOptions,
    apply_overrides,
    arm,
    arms_of,
    flatten,
)
from brain_vpa.eval.report import build_report, primary_metric, to_markdown, write_report
from brain_vpa.eval.runner import EpisodeMetrics, EvalConfig, EvalResult, run_paired
from brain_vpa.eval.scenarios import ScenarioConfig, make_scenario, scenario_seeds
from brain_vpa.hippocampus.swr.daemon import ConsolidationConfig
from brain_vpa.models import ModelConfig
from brain_vpa.platform.jetson import ORIN_NANO_SUPER_8GB
from brain_vpa.platform.resources import ActuationPower, ThermalParams
from brain_vpa.runtime.cortex_link import CortexInvocation
from brain_vpa.training import train_stage1_jepa, train_stage2_flow
from brain_vpa.training.common import OptimConfig, Stage1Config, Stage2Config
from brain_vpa.training.data import Episode, EpisodeSet, load_episodes
from brain_vpa.verification.source_scan import blocking_constructs, fast_path_files, scan_fast_path

REPO = Path(__file__).resolve().parents[1]

#: Bootstrap settings for random weights (see brain_vpa.eval.dagger).
BOOT_RUNTIME = RuntimeOptions(**BOOTSTRAP_RUNTIME)


def _boot_cfg(tiny_cfg: ModelConfig, **sections: Any) -> StackConfig:
    return apply_overrides(StackConfig(model=tiny_cfg, **sections), BOOTSTRAP_STACK)


# ===========================================================================
# Statistics: closed forms and the paper's own numbers
# ===========================================================================
def test_wilson_reproduces_the_intervals_reported_in_the_paper() -> None:
    vpa = stats.wilson_interval(80, 200)  # VPA on LIBERO-10: 40.0% (33.5-46.9%)
    assert (round(vpa.lower, 3), round(vpa.upper, 3)) == (0.335, 0.469)
    aero = stats.wilson_interval(94, 180)  # Aero-VPA with the shield: 52.2% (45.0-59.4%)
    assert (round(aero.estimate, 3), round(aero.lower, 3), round(aero.upper, 3)) == (
        0.522,
        0.450,
        0.594,
    )
    z2 = NormalDist().inv_cdf(0.975) ** 2
    full = stats.wilson_interval(10, 10)  # closed form: lower = n / (n + z^2), upper = 1
    assert full.upper == 1.0 and full.lower == pytest.approx(10 / (10 + z2), abs=1e-12)
    none = stats.wilson_interval(0, 10)
    assert none.lower == 0.0 and none.upper == pytest.approx(z2 / (10 + z2), abs=1e-12)
    for k in range(0, 31):  # symmetry under relabelling success and failure
        a, b = stats.wilson_interval(k, 30), stats.wilson_interval(30 - k, 30)
        assert a.lower == pytest.approx(1.0 - b.upper, abs=1e-12)
    empty = stats.wilson_interval(0, 0)
    assert math.isnan(empty.estimate) and (empty.lower, empty.upper) == (0.0, 1.0)
    with pytest.raises(ValueError):
        stats.wilson_interval(5, 4)


def test_mcnemar_exact_and_asymptotic_forms_match_closed_forms() -> None:
    # Exact: 2 P(X <= 2), X ~ Bin(12, 1/2) = 2 (1 + 12 + 66) / 4096.
    result = stats.mcnemar(10, 2, correction=False)
    assert result.p_exact == 158 / 4096
    assert result.statistic == pytest.approx(64 / 12)
    tail = 2.0 * (1.0 - NormalDist().cdf(math.sqrt(64 / 12)))  # chi2(1) via the normal tail
    assert result.p_asymptotic == pytest.approx(tail, rel=1e-12)
    corrected = stats.mcnemar(10, 2)
    assert corrected.statistic == pytest.approx(49 / 12) and corrected.corrected
    assert stats.chi2_sf_1df(3.841458820694124) == pytest.approx(0.05, abs=1e-12)
    assert stats.chi2_sf_1df(6.634896601021214) == pytest.approx(0.01, abs=1e-12)
    assert stats.mcnemar(2, 10).p_exact == result.p_exact  # symmetric in b and c
    assert stats.mcnemar(7, 7).p_exact == 1.0 and stats.mcnemar(0, 0).p_asymptotic == 1.0
    assert stats.binomial_two_sided_p(0, 5) == 2 / 32 and stats.binomial_two_sided_p(0, 1) == 1.0
    with pytest.raises(ValueError):
        stats.mcnemar(-1, 3)


def test_holm_adjustment_matches_a_worked_example_and_the_step_down_rule() -> None:
    assert stats.holm_adjust([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    adjusted = stats.holm_adjust([0.01, math.nan, 0.04])
    assert adjusted[0] == pytest.approx(0.02) and math.isnan(adjusted[1]) and adjusted[2] == 0.04
    assert stats.holm_adjust([0.9, 0.8]) == [1.0, 1.0]
    rng = np.random.default_rng([20261215, 8])
    for _ in range(200):  # adjusted <= alpha  <=>  rejected by the sequential procedure
        p = list(rng.uniform(0.0, 0.2, size=int(rng.integers(1, 9))))
        order, m, rejected = sorted(range(len(p)), key=lambda i: p[i]), len(p), set()
        for rank, i in enumerate(order):
            if p[i] > 0.05 / (m - rank):
                break
            rejected.add(i)
        assert {i for i, q in enumerate(stats.holm_adjust(p)) if q <= 0.05} == rejected
    with pytest.raises(ValueError):
        stats.holm_adjust([1.5])


def test_sample_size_of_section_4_1_and_the_sign_test_and_auroc() -> None:
    # "167 missions per arm (unpaired) detect a 15-point gain over 52.2% at 80% power".
    assert stats.two_proportion_sample_size(0.522, 0.672) == 167
    assert stats.auroc([0.1, 0.4, 0.35, 0.8], [False, False, True, True]) == 0.75
    assert stats.auroc([1.0, 1.0, 1.0], [True, False, True]) == 0.5  # ties count half
    assert math.isnan(stats.auroc([0.1, 0.2], [True, True]))
    x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 5, 5], dtype=float)
    y = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 5, 5], dtype=float)
    sign = stats.sign_test(x, y)
    assert (sign.positive, sign.negative, sign.ties) == (9, 1, 2)
    assert sign.p_exact == 2 * (1 + 10) / 1024
    paired = stats.paired_binary([1, 1, 0, 0, 1], [1, 0, 1, 0, 0])
    assert (paired.both, paired.neither, paired.a_only, paired.b_only) == (1, 1, 2, 1)
    assert paired.test.p_exact == 1.0 and paired.difference == pytest.approx(0.2)
    cont = stats.paired_continuous([1.0, math.nan, 3.0], [0.0, 1.0, 1.0])
    assert cont.n == 2 and cont.mean_difference == pytest.approx(1.5)


# ===========================================================================
# Registry: coverage of Table 6 and isolation of the overrides
# ===========================================================================
def test_registry_covers_every_variant_of_table_6() -> None:
    assert sorted(FAMILIES, key=lambda f: int(f[1:])) == [f"A{i}" for i in range(1, 11)]
    counts = {family: len(arms_of(family)) for family in FAMILIES}
    assert counts == {
        "A1": 3,  # fixed, clocked, surprise-gated
        "A2": 4,  # none, shield, attenuation, both
        "A3": 4,  # none, unprioritized, full fine-tuning, skill-gated
        "A4": 3,  # fixed, reactive, allostatic
        "A5": 4,  # latent, + precondition, + dwell, conformal
        "A6": 3,  # no z_hat, single head, five heads
        "A7": 10,  # none, K1..K5 singly, combined, K in {1, 2, 3}
        "A8": 6,  # scratch, frozen distilled, four covariance penalties
        "A9": 7,  # single-threaded, partitioned, arrival indexing, four fade widths
        "A10": 5,  # projected, +test, retrieved, +test, generated
    }
    for family in FAMILIES.values():
        assert family.reference in ARMS and ARMS[family.reference].family == family.family
    assert {a.kind for a in ARMS.values()} <= set(KINDS)
    missing = sorted(a.arm_id for a in ARMS.values() if a.kind == "missing")
    assert missing == ["A10.generated", "A3.full_finetune", "A6.no_zhat"]
    assert all(a.requires for a in ARMS.values() if a.kind not in ("runtime", "training"))
    assert primary_metric("A3") is None and primary_metric("A4") == "energy_j"
    with pytest.raises(KeyError, match="unknown arm"):
        arm("A11.nothing")


def test_arm_overrides_are_isolated_and_validated(tiny_cfg: ModelConfig) -> None:
    base = StackConfig(model=tiny_cfg)
    pristine = flatten(base)
    assert from_mapping(StackConfig, to_mapping(StackConfig())) == StackConfig()  # round trip
    runtime_base = RuntimeOptions()
    for item in ARMS.values():
        config = item.stack_config(base)
        changed = {k for k, v in flatten(config).items() if pristine[k] != v}
        declared = dict(item.stack)
        assert changed == {k for k, v in declared.items() if pristine[k] != v}, item.arm_id
        options = item.runtime_options(runtime_base)
        moved = {
            f.name
            for f in dataclasses.fields(RuntimeOptions)
            if getattr(options, f.name) != getattr(runtime_base, f.name)
        }
        assert moved <= {name for name, _ in item.runtime}, item.arm_id
        stage1 = {k[7:]: v for k, v in item.training if k.startswith("stage1.")}
        stage2 = {k[7:]: v for k, v in item.training if k.startswith("stage2.")}
        assert len(stage1) + len(stage2) == len(item.training), item.arm_id
        apply_overrides(Stage1Config(), stage1)  # every training path exists
        apply_overrides(Stage2Config(), stage2)
        apply_overrides(DaggerConfig(), dict(item.collection))
        apply_overrides(ConsolidationConfig(), dict(item.consolidation))
    assert flatten(base) == pristine and runtime_base == RuntimeOptions()  # nothing leaked
    assert arm("A9.fade_0ms").stack_config(base).chunk.fade_us == 0
    assert arm("A7.none").stack_config(base).model.k1 is False
    assert arm("A7.k1").stack_config(base).model.k1 and not arm("A7.k1").stack_config(base).model.k2
    assert dict(arm("A7.k2").collection) == {"perturbation.bound": []}
    # Negative controls.
    with pytest.raises(KeyError, match="unknown configuration key"):
        apply_overrides(base, {"chunk.no_such_key": 1})
    with pytest.raises(KeyError, match="not a configuration section"):
        apply_overrides(base, {"seed.deeper": 1})
    with pytest.raises(ValueError, match="encoder"):
        apply_overrides(base, {"model.encoder": "resnet"})
    with pytest.raises(KeyError, match="unknown runtime options"):
        Arm(arm_id="A1.bad", family="A1", label="x", runtime=(("warp", 9),))
    with pytest.raises(ValueError, match="must say what it requires"):
        Arm(arm_id="A1.bad", family="A1", label="x", kind="missing")
    with pytest.raises(ValueError, match="unknown governor"):
        RuntimeOptions(governor="psychic")


# ===========================================================================
# Runtime hooks: transparency, ablation switches, cortex modes, governors
# ===========================================================================
def _tiny_stack(
    tiny_cfg: ModelConfig, seed: int = 3, **build: Any
) -> tuple[Any, MockQuadrotor, Any]:
    cfg = _boot_cfg(tiny_cfg)
    spec = cfg.spec()
    scenario = make_scenario(seed, ScenarioConfig(p_blocker=1.0))
    plant = mock_plant(spec, scenario)
    stack = mission_stack(
        cfg, plant, scenario, models=seeded_models(spec, cfg), options=BOOT_RUNTIME, **build
    )
    return stack, plant, scenario


def test_recording_probe_and_trace_leave_the_flight_bit_identical(tiny_cfg: ModelConfig) -> None:
    plain, plain_plant, _ = _tiny_stack(tiny_cfg)
    tapped, tapped_plant, _ = _tiny_stack(tiny_cfg)
    recorder = RunRecorder(tapped.spec, keep_views=False)
    probe = recorder.attach(tapped)
    a, b = plain.lockstep(), tapped.lockstep()
    for _ in range(400):
        a.step()
        b.step()
    assert np.array_equal(plain_plant.position, tapped_plant.position)
    assert plain_plant.yaw == tapped_plant.yaw
    log = recorder.finish()
    assert len(log.ticks) == 400 and len(log.decisions) == b.summary.decisions
    assert log.dropped_decisions == log.dropped_ticks == 0
    assert np.array_equal(log.ticks.a_exe[-1], tapped.executor.efference.read())
    with pytest.raises(RuntimeError, match="already has a probe"):
        tapped.executor.attach_probe(probe)
    with pytest.raises(RuntimeError, match="already has a decision trace"):
        tapped.fast.attach_trace(recorder.decisions)


def test_probe_acts_only_on_an_active_learner_and_is_deterministic(spec: InterfaceSpec) -> None:
    ring: SpscRing[TickRecord] = SpscRing(64, name="ticks")
    context: LatestValue[LearnerContext | None] = LatestValue(None, name="ctx")
    expert = PrivilegedExpert(np.zeros((0, 2)), 0.3)
    bound = (0.2, 0.2, 0.05, 0.2)
    probe = CollectionProbe(
        ring,
        d_action=4,
        context=context,
        expert=expert,
        mixing=MixingConfig(beta=1.0),
        perturbation=PerturbationConfig(bound=bound, hold_us=20_000, seed=5),
    )
    obs = ShieldObservation(Pose(np.zeros(3), 0.0), np.zeros((0, 3)))
    reference = np.array([0.3, 0.0, 0.0, 0.0])
    assert probe.intervene(0, obs, reference, False) is reference  # no context yet
    waypoint = np.array([4.0, 0.0, 0.0, 0.0])
    context.publish(LearnerContext(False, waypoint, 0))
    assert probe.intervene(0, obs, reference, False) is reference  # learner holds
    context.publish(LearnerContext(True, waypoint, 0))
    assert probe.intervene(0, obs, reference, True) is reference  # brainstem holds
    out = probe.intervene(30_000, obs, reference, False)
    omega = out - expert.command(obs.pose, waypoint)
    assert np.all(np.abs(omega) <= np.array(bound) + 1e-12) and np.any(omega != 0.0)
    again = probe.intervene(39_999, obs, reference, False)  # same hold period: same omega
    later = probe.intervene(40_000, obs, reference, False)  # next period: a new draw
    assert np.array_equal(out, again) and not np.array_equal(out, later)
    twin = CollectionProbe(
        SpscRing(4, name="t"),
        d_action=4,
        context=context,
        expert=expert,
        mixing=MixingConfig(beta=1.0),
        perturbation=PerturbationConfig(bound=bound, hold_us=20_000, seed=5),
    )
    assert np.array_equal(twin.intervene(35_000, obs, reference, False), out)  # keyed draws
    mixed = CollectionProbe(
        SpscRing(4, name="m"),
        d_action=4,
        context=context,
        expert=expert,
        mixing=MixingConfig(beta=0.3, segment_us=1_000, seed=2),
    )
    share = np.mean(
        [mixed.intervene(t * 1_000, obs, reference, False) is not reference for t in range(2_000)]
    )
    assert 0.25 < share < 0.35
    with pytest.raises(ValueError, match="needs an expert"):
        CollectionProbe(ring, d_action=4, mixing=MixingConfig(beta=0.5))
    with pytest.raises(ValueError, match="entries"):
        CollectionProbe(ring, d_action=4, perturbation=PerturbationConfig(bound=(0.1,)))


def test_monitor_shield_and_attenuation_switch_are_harness_only_ablations(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    inner = BarrierShield(spec, default_shield_set(), tick_us=10_000)
    monitor = MonitorShield(inner)
    wall = ShieldObservation(Pose(np.zeros(3), 0.0), np.array([[0.6, 0.0, 0.0]]))
    command = np.array([1.0, 0.0, 0.0, 0.2])
    executed, altered = monitor.project(wall, command, 0)
    assert np.array_equal(executed, command) and not altered and monitor.would_intervene == 1
    reference = BarrierShield(spec, default_shield_set(), tick_us=10_000)
    assert reference.project(wall, command, 0)[1]  # the enforcing shield would act
    assert np.array_equal(
        monitor.summary(wall, 0).free_range_m, inner.summary(wall, 0).free_range_m
    )
    stack = build_stack(
        StackConfig(model=tiny_cfg), MockQuadrotor(spec, np.zeros((0, 2))), shield_mode="monitor"
    )
    assert stack.shield_monitor is not None and stack.shield_monitor.inner is stack.shield
    with pytest.raises(ValueError, match="shield_mode"):
        build_stack(
            StackConfig(model=tiny_cfg), MockQuadrotor(spec, np.zeros((0, 2))), shield_mode="off"
        )
    # Attenuation: with a threshold below every sigma_bar, Eq. (7) brakes; switched off, alpha = 1.
    harsh = {"attenuation.sigma_lo": 0.0, "attenuation.sigma_crit": 1e-6}
    alphas = {}
    for enabled in (True, False):
        cfg = apply_overrides(_boot_cfg(tiny_cfg), harsh)
        scenario = make_scenario(1)
        plant = mock_plant(cfg.spec(), scenario)
        stack = mission_stack(
            cfg,
            plant,
            scenario,
            models=seeded_models(cfg.spec(), cfg),
            options=dataclasses.replace(BOOT_RUNTIME, attenuation=enabled),
        )
        recorder = RunRecorder(cfg.spec(), keep_views=False)
        recorder.attach(stack)
        runner = stack.lockstep()
        for _ in range(200):
            runner.step()
        ticks = recorder.finish().ticks
        alphas[enabled] = (ticks.alpha.min(), bool(ticks.brake_hold.any()))
    assert alphas[False] == (1.0, False) and alphas[True][1]


def test_capture_time_indexing_switch_moves_knot_zero(spec: InterfaceSpec) -> None:
    def reference_at(capture: bool) -> np.ndarray:
        timing = ChunkTiming(
            horizon_knots=16,
            knot_spacing_us=20_000,
            fade_us=0,
            ell_max_us=45_000,
            capture_time_indexing=capture,
        )
        xbus = XBus(spec, timing)
        chunk = ExecutionChunk(
            t_cap_us=0,
            u=0,
            actions=np.arange(1, 17, dtype=np.float16)[:, None].repeat(4, axis=1),
            sigma_bar=0.0,
            horizon_knots=16,
        )
        xbus.publish(chunk, 40_000)  # arrives with an age of 40 ms
        indexer = TimeIndexer(spec, timing)
        value, hold = indexer.reference(xbus.read(40_000).window, 40_000)
        assert not hold
        return value

    assert np.allclose(reference_at(True), 2.0)  # knot 2 of a chunk captured at 0
    assert np.allclose(reference_at(False), 0.0)  # knot 0 (the boundary) at arrival
    assert StackConfig().chunk.build(spec).capture_time_indexing


def test_cortex_invocation_modes_answer_fixed_clocked_and_surprise(tiny_cfg: ModelConfig) -> None:
    cfg = _boot_cfg(tiny_cfg)
    spec = cfg.spec()
    models = seeded_models(spec, cfg)
    # No blocker on the line: a first plan refused by the shield-sector check (A3) would raise
    # BLOCKED, and the count of clocked plans would then depend on the length of the detour.
    scenario = make_scenario(4, ScenarioConfig(p_blocker=0.0))
    results = {}
    for mode in ("fixed", "clocked", "surprise"):
        options = dataclasses.replace(BOOT_RUNTIME, cortex=mode, cortex_period_us=1_000_000)
        stack = mission_stack(
            cfg, mock_plant(spec, scenario), scenario, models=models, options=options
        )
        runner = stack.lockstep()
        for _ in range(500):  # 5 s
            runner.step()
        assert stack.cortex is not None and stack.cortex.invocation.mode == mode
        results[mode] = stack.cortex.service.stats
    fixed, clocked, surprise = results["fixed"], results["clocked"], results["surprise"]
    assert fixed.submitted == 1 and fixed.requests == 1 and fixed.unsolicited == 0
    assert clocked.submitted >= 4 and clocked.requests == clocked.submitted
    assert surprise.unsolicited == 0 and surprise.ignored == 0
    with pytest.raises(ValueError):
        CortexInvocation("sometimes")


def _baseline_governors(stack: Any) -> tuple[FixedModeGovernor, ReactiveGovernor]:
    report = stack.models.parameter_report()
    profiles = planning_profiles(
        ORIN_NANO_SUPER_8GB,
        encoder=report["encoder"],
        selector=report["selector"],
        predictor=report["predictor"],
        solver=report["solver"],
        n_ensemble=stack.spec.n_ensemble,
    )
    barrier = ThermalBarrier(ThermalParams(), 0.1, stack.schedule.t_g_us / 1e6)
    common: dict[str, Any] = {
        "decision_period_us": stack.schedule.t_d_us,
        "wake_threshold": lambda mu: 2.0 + mu,
    }
    return (
        FixedModeGovernor(profiles, barrier, ActuationPower(), GovernorConfig(), **common),
        ReactiveGovernor(profiles, barrier, ActuationPower(), GovernorConfig(), **common),
    )


def test_baseline_governors_fixed_mode_and_reactive_throttling(tiny_cfg: ModelConfig) -> None:
    cfg = StackConfig(model=tiny_cfg)
    stack = build_stack(cfg, MockQuadrotor(cfg.spec(), np.zeros((0, 2))))
    fixed, reactive = _baseline_governors(stack)

    def inputs(theta: float, energy: float = 5.0e4, awake: bool = True) -> GovernorInputs:
        return GovernorInputs(
            t_us=0,
            energy_j=energy,
            theta_c=theta,
            free_range_m=5.0,
            cortex_awake=awake,
            e_reserve_j=1.0e3,
        )

    hot = fixed.step(inputs(84.9))  # no barrier: the fixed mode ignores the temperature
    assert hot.profile is fixed.profiles[fixed.fixed_index] and hot.cortex_allowed
    assert not hot.settings.budget_infeasible and hot.settings.speed_cap_mps > 0.0
    assert hot.heat_w == pytest.approx(hot.profile.power_w + GovernorConfig().p_ctx_w)
    assert fixed.profiles[fixed.fixed_index].quality_loss == min(
        p.quality_loss for p in fixed.profiles
    )
    lowest = min(reactive.profiles, key=lambda p: p.power_w)
    sequence = [(60.0, False), (83.5, True), (81.0, True), (79.9, False), (82.0, False)]
    for theta, throttled in sequence:  # throttle at 85 - 2, release at 85 - 5 (hysteresis)
        step = reactive.step(inputs(theta))
        assert reactive.throttled is throttled, theta
        assert (step.profile is lowest) is throttled and step.cortex_allowed is not throttled
    empty = reactive.step(inputs(60.0, energy=900.0))  # at the reserve: stop, after the fact
    assert empty.settings.budget_infeasible and empty.settings.speed_cap_mps == 0.0
    loop = attach_governor(stack, policy=ReactiveGovernor)
    assert loop.step(0, 0).speed_cap_mps > 0.0


# ===========================================================================
# Hot paths: static scan and a stalled consumer
# ===========================================================================
def test_collection_modules_on_the_brainstem_thread_are_scanned_and_clean() -> None:
    assert scan_fast_path() == {}
    names = {p.relative_to(REPO / "brain_vpa").as_posix() for p in fast_path_files()}
    assert {"eval/probe.py", "eval/expert.py", "brainstem/executor.py"} <= names
    assert {"runtime/fast_loop.py", "amygdala/shield.py"} <= names
    assert not names & {"eval/recorder.py", "eval/dagger.py", "eval/runner.py", "eval/report.py"}
    # Negative control: the scan sees a lock or a sleep slipped into the probe.
    source = (REPO / "brain_vpa/eval/probe.py").read_text("utf-8")
    tainted = (
        source
        + "\nimport threading\n_GUARD = threading.Lock()\n\ndef _nap():\n    time.sleep(0.1)\n"
    )
    assert {"threading.Lock", "sleep"} <= set(blocking_constructs(tainted))


def test_hot_paths_never_wait_for_a_stalled_recorder(tiny_cfg: ModelConfig) -> None:
    stack, _, _ = _tiny_stack(tiny_cfg)
    recorder = RunRecorder(stack.spec, keep_views=False, decision_capacity=4, tick_capacity=8)
    recorder.attach(stack)
    stack.background.remove(recorder)  # the consumer never runs
    runner = stack.lockstep()
    for _ in range(300):
        runner.step()
    assert runner.summary.ticks == 300 and runner.summary.decisions >= 140
    assert recorder.ticks.rejected == 300 - 8 and recorder.decisions.rejected > 100
    log = recorder.finish()  # what fitted in the rings is still there
    assert len(log.ticks) == 8 and log.dropped_ticks == 292


def test_recorder_drains_a_threaded_run_on_the_slow_thread(tiny_cfg: ModelConfig) -> None:
    cfg = StackConfig(model=tiny_cfg, ladder=LadderConfig(t_det_us=600_000_000))
    clock = SystemMonotonicClock()
    stack = build_stack(cfg, MockQuadrotor(cfg.spec(), np.zeros((0, 2))), clock=clock)
    recorder = RunRecorder(stack.spec, keep_views=True)
    recorder.attach(stack)
    runner = stack.threaded()
    flight = threading.Thread(target=runner.run, args=(1.2,), daemon=True)
    flight.start()
    flight.join(timeout=30.0)
    assert not flight.is_alive()
    log = recorder.finish()
    assert len(log.decisions) >= 10 and len(log.ticks) >= 20
    assert log.decisions.views is not None and log.decisions.views.dtype == np.uint8
    assert np.all(np.diff(log.ticks.t_us) > 0) and np.all(np.diff(log.decisions.t_us) > 0)
    assert log.dropped_decisions == log.dropped_ticks == 0


# ===========================================================================
# Expert, labels, scenarios
# ===========================================================================
def test_expert_flies_the_worlds_without_contact_and_labels_primitives(
    spec: InterfaceSpec,
) -> None:
    for seed in scenario_seeds(8, split="dev"):
        scenario = make_scenario(seed, ScenarioConfig(n_waypoints=2))
        plant = mock_plant(spec, scenario)
        expert = PrivilegedExpert(scenario.obstacles_xy, scenario.obstacle_radius_m)
        index, inside = 0, 0
        for _ in range(3_000):
            waypoint = np.array(scenario.waypoints[index])
            plant.write(expert.command(plant.pose, waypoint), plant.now_us)
            plant.step(10_000)
            distance = float(np.linalg.norm(plant.position[:2] - waypoint[:2]))
            if index < len(scenario.waypoints) - 1 and distance < 0.5:
                index += 1
            inside = inside + 1 if index == len(scenario.waypoints) - 1 and distance < 0.75 else 0
            if inside >= 100 or plant.crashed:
                break
        assert not plant.crashed and inside >= 100, seed
    assert np.array_equal(
        PrivilegedExpert(np.zeros((0, 2)), 0.3).command(plant.pose, None), np.zeros(4)
    )
    cases = {
        (0.0, 0.0, 0.0, 0.0): 0,
        (1.0, 0.1, 0.0, 0.0): 1,
        (0.5, 0.8, 0.0, 0.0): 2,
        (0.5, -0.8, 0.0, 0.0): 3,
        (-1.0, 0.0, 0.0, 0.0): 4,
        (0.0, 0.0, 0.0, 0.5): 5,
        (0.05, 0.0, 0.3, 0.0): 5,
    }
    for command, label in cases.items():
        assert label_primitive(np.array(command)) == label, command


def test_scenarios_are_pure_functions_of_the_seed_and_the_splits_are_disjoint() -> None:
    a, b = make_scenario(42), make_scenario(42)
    assert np.array_equal(a.obstacles_xy, b.obstacles_xy) and a.waypoints == b.waypoints
    assert not np.array_equal(make_scenario(43).obstacles_xy, a.obstacles_xy)
    assert not set(scenario_seeds(50, split="dev")) & set(scenario_seeds(50, split="test"))
    blocked = make_scenario(7, ScenarioConfig(p_blocker=1.0, n_waypoints=2))
    first = np.array(blocked.waypoints[0][:2])
    centre = blocked.obstacles_xy[-1]
    lateral = abs(first[0] * centre[1] - first[1] * centre[0]) / np.linalg.norm(first)
    assert blocked.blocked and lateral <= 0.1 + 1e-9
    for wp in blocked.waypoints:  # scattered cylinders keep clear of every waypoint
        gaps = np.linalg.norm(blocked.obstacles_xy[:-1] - np.array(wp[:2]), axis=1)
        assert gaps.min() >= 0.3 + 1.2 - 1e-9
    with pytest.raises(ValueError):
        scenario_seeds(3, split="train")


# ===========================================================================
# DAgger: alignment, tags, hindsight goals
# ===========================================================================
def test_hindsight_milestones_point_at_the_closest_approach_of_each_stretch() -> None:
    nan = np.full(4, np.nan)
    w1, w2 = np.array([2.0, 0, 0, 0]), np.array([4.0, 0, 0, 0])
    waypoint = np.stack([nan, w1, w1, w1, w1, w2, w2, nan])
    x = np.array([0.0, 0.5, 1.9, 2.5, 1.5, 3.0, 3.9, 3.9])
    pose = np.column_stack([x, np.zeros((8, 3))])
    assert hindsight_milestones(pose, waypoint).tolist() == [0, 2, 2, 3, 4, 6, 6, 7]


def _synthetic_log(spec: InterfaceSpec) -> RunLog:
    """Three decisions (the first held), ticks every 10 ms with known commands and tags."""
    n_dec, n_tick = 4, 9
    nan = np.full(4, np.nan)
    wp = np.array([4.0, 0.0, 1.5, 0.0])
    decisions = DecisionLog(
        t_cap_us=np.array([0, 20_000, 40_000, 60_000]),
        t_us=np.array([20_000, 40_000, 60_000, 80_000]),
        views=np.zeros((n_dec, spec.n_views, *spec.obs_shape), dtype=np.uint8),
        state=np.zeros((n_dec, spec.d_state), dtype=np.float32),
        z=np.zeros((n_dec, spec.d_latent), dtype=spec.latent_dtype),
        pose=np.array(
            [[0.0, 0, 1.5, 0.0], [0.5, 0, 1.5, 0.0], [1.0, 0, 1.5, 0.0], [1.5, 0, 1.5, np.pi / 2]]
        ),
        waypoint=np.stack([nan, wp, wp, wp]),
        u=np.array([0, 3, 3, 3]),
        m=np.array([0, 1, 1, 1]),
        level=np.zeros(n_dec, dtype=np.int64),
        hold=np.array([True, False, False, False]),
        complete=np.zeros(n_dec, dtype=bool),
        terminal=np.zeros(n_dec, dtype=bool),
        advanced=np.zeros(n_dec, dtype=bool),
        installed=np.array([False, True, False, False]),
        cause=(None, None, None, None),
        sigma_bar=np.zeros(n_dec),
        ood=np.zeros(n_dec),
        surprise=np.zeros(n_dec),
        flags=np.zeros(n_dec, dtype=np.int64),
        compute_ns=np.zeros(n_dec, dtype=np.int64),
    )
    a_exe = np.arange(n_tick, dtype=np.float64)[:, None].repeat(4, axis=1) / 10.0
    candidate = a_exe.copy()
    intervened = np.zeros(n_tick, dtype=bool)
    backoff = np.zeros(n_tick, dtype=bool)
    candidate[3] += 0.5  # tick at 30 ms: shield changed it by 1.0 -> K5 tag for decision 1
    intervened[3] = True
    candidate[5] += 0.5  # tick at 50 ms: changed, but during back-off -> no tag
    intervened[5] = backoff[5] = True
    candidate[6] += 0.01  # tick at 60 ms: below tolerance -> no tag
    intervened[6] = True
    free = np.full(spec.n_sectors, 8.0)
    geometry = np.stack(
        [np.concatenate([[float(i), 1.0, 0.0], free]).astype(np.float32) for i in range(n_tick)]
    )
    ticks = TickLog(
        t_us=np.arange(n_tick, dtype=np.int64) * 10_000,
        a_exe=a_exe,
        candidate=candidate,
        hold=np.zeros(n_tick, dtype=bool),
        intervened=intervened,
        backoff=backoff,
        brake_hold=np.zeros(n_tick, dtype=bool),
        alpha=np.ones(n_tick),
        alpha_allo=np.ones(n_tick),
        expert=np.ones(n_tick, dtype=bool),
        perturbed=np.zeros(n_tick, dtype=bool),
        omega=np.zeros((n_tick, 4)),
        geometry=geometry,
    )
    resources = ResourceLog(np.zeros(0, np.int64), np.zeros(0), np.zeros(0), ())
    return RunLog(decisions, ticks, resources, 0, 0)


def test_assemble_episode_aligns_ticks_tags_the_shield_and_labels_with_the_expert(
    spec: InterfaceSpec,
) -> None:
    log = _synthetic_log(spec)
    expert = PrivilegedExpert(np.zeros((0, 2)), 0.3)
    code = np.linspace(-1, 1, spec.d_text).astype(np.float32)
    record = assemble_episode(log, spec, expert=expert, c_text=code)
    assert record is not None
    ep = record.episode
    assert len(ep) == 3 and record.info["trimmed"] == 1  # the held first decision is cut
    # action[t] is the command executed at the capture of frame t (ticks 2, 4, 6).
    np.testing.assert_allclose(ep.action[:, 0], [0.2, 0.4, 0.6])
    np.testing.assert_allclose(ep.geometry[:, 0], [2.0, 4.0, 6.0])
    assert ep.shield_active is not None and ep.shield_active.tolist() == [True, False, False]
    assert ep.expert_action is not None
    pose = Pose(np.array([0.5, 0.0, 1.5]), 0.0)
    np.testing.assert_allclose(
        ep.expert_action[0], expert.command(pose, log.decisions.waypoint[1]), rtol=1e-6
    )
    assert ep.u.tolist()[0] == label_primitive(ep.expert_action[0])
    assert ep.milestone.tolist() == [2, 2, 2]  # closest approach to the waypoint
    np.testing.assert_allclose(ep.task_state[2], [1.5, 0, 1.5, 0.0, 1.0], atol=1e-6)
    np.testing.assert_array_equal(ep.c_text, code.astype(np.float16).astype(np.float32))
    assert record.extras["x_u_learner"].tolist() == [3, 3, 3]
    assert record.extras["x_shield_ticks"].tolist() == [1, 0, 0]
    # Without an expert the shard is a plain trajectory record with the learner's primitives.
    plain = assemble_episode(log, spec, expert=None, c_text=code)
    assert plain is not None and plain.episode.expert_action is None
    assert plain.episode.u.tolist() == [3, 3, 3]
    held = dataclasses.replace(log.decisions, hold=np.ones(4, dtype=bool))
    assert (
        assemble_episode(dataclasses.replace(log, decisions=held), spec, expert=expert, c_text=code)
        is None
    )


def test_shield_geometry_labels_follow_the_constraint_summary(spec: InterfaceSpec) -> None:
    free = np.linspace(1.0, 8.0, spec.n_sectors).astype(np.float32)
    summary = ShieldConstraintSummary(
        barrier_points_body_m=np.array([[3.0, 4.0, 0.0], [0.0, -2.0, 0.0]], dtype=np.float32),
        free_range_m=free,
        azimuth_min_rad=-np.pi,
        azimuth_max_rad=np.pi,
        retrace_available=False,
    )
    geometry = shield_geometry(summary, spec.n_sectors)
    np.testing.assert_allclose(geometry[:3], [2.0, 0.0, -1.0], atol=1e-6)
    np.testing.assert_array_equal(geometry[3:], free)
    empty = dataclasses.replace(summary, barrier_points_body_m=np.zeros((0, 3), dtype=np.float32))
    np.testing.assert_allclose(shield_geometry(empty, spec.n_sectors)[:3], [8.0, 1.0, 0.0])


# ===========================================================================
# End to end: collect -> shards -> Stage 1 and Stage 2 one-step training
# ===========================================================================
def test_dagger_cli_collects_shards_that_train_stage1_and_stage2(
    spec: InterfaceSpec, tmp_path: Path
) -> None:
    config = tmp_path / "dagger.yaml"
    config.write_text("episodes: 2\nmission:\n  duration_s: 12.0\n  tail_s: 0.4\n")
    data = tmp_path / "data"
    assert collect_dagger.main(["--config", str(config), "--out", str(data), "--tiny"]) == 0
    shards = sorted(data.glob("*.npz"))
    assert [p.name for p in shards] == ["dagger-it0-0000000.npz", "dagger-it0-0000001.npz"]
    episodes = load_episodes(data)
    for path, episode in zip(shards, episodes, strict=True):
        episode.check(spec)
        assert episode.expert_action is not None and episode.shield_active is not None
        assert episode.geometry is not None and episode.task_state is not None
        assert int(episode.milestone.max()) < len(episode) and int(episode.u.max()) < 6
        with np.load(path) as raw:
            assert {"x_u_learner", "x_expert_drove", "x_omega"} <= set(raw.files)
            assert bool(raw["x_expert_drove"].any())  # beta = 1: the expert drove
        sidecar = json.loads(path.with_suffix(".json").read_text())
        assert sidecar["outcome"] in ("success", "timeout") and sidecar["tag"] == "it0"
    manifest = json.loads((data / "manifest-it0.json").read_text())
    assert manifest["dagger"]["stack_overrides"] == BOOTSTRAP_STACK
    data_set = EpisodeSet(episodes, spec, nu=5)
    assert len(data_set) > 100
    small = ["--tiny", "--max-steps", "1", "--batch-size", "8"]
    stage1, stage2 = tmp_path / "stage1", tmp_path / "stage2"
    assert train_stage1_jepa.main(["--data", str(data), "--out", str(stage1), *small]) == 0
    first = json.loads((stage1 / "train.jsonl").read_text().splitlines()[0])
    assert {"geometry", "bilipschitz"} <= set(first) and math.isfinite(first["total"])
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
    second = json.loads((stage2 / "train.jsonl").read_text().splitlines()[0])
    assert math.isfinite(second["total"]) and math.isfinite(second["flow"])


def test_dagger_collection_through_the_px4_adapter_feeds_the_trainers(
    spec: InterfaceSpec, tiny_cfg: ModelConfig, tmp_path: Path
) -> None:
    cfg = DaggerConfig(
        episodes=1,
        plant="px4_loopback",
        mission=MissionConfig(duration_s=10.0, tail_s=0.4),
        mixing=MixingConfig(beta=0.5, segment_us=500_000),
    )
    summary = collect(cfg, StackConfig(model=tiny_cfg), tmp_path / "px4")
    assert len(summary.written) == 1 and not summary.skipped
    episode = Episode.load(summary.written[0])
    episode.check(spec)
    with np.load(summary.written[0]) as raw:
        drove = raw["x_expert_drove"]
        assert drove.any() and not drove.all()  # beta = 0.5: both sources drove
    data = EpisodeSet([episode], spec, nu=5)
    trainer = train_stage2_flow.Stage2Trainer(
        spec,
        Stage2Config(
            model=tiny_cfg,
            optim=OptimConfig(batch_size=8, max_steps=1, warmup_steps=1),
            scale_batches=2,
        ),
        torch.device("cpu"),
    )
    trainer.calibrate_innovation_scale(data)
    metrics = trainer.step(next(data.batches(8, trainer.rng)))
    assert all(math.isfinite(v) for v in metrics.values())
    stage1_cfg = Stage1Config(
        model=tiny_cfg, optim=OptimConfig(batch_size=8, max_steps=1, warmup_steps=1)
    )
    stage1 = train_stage1_jepa.Stage1Trainer(spec, stage1_cfg, torch.device("cpu"))
    batch = next(data.batches(8, stage1.rng, pairs=stage1_cfg.training_pairs()))
    assert all(math.isfinite(v) for v in stage1.step(batch).values())


# ===========================================================================
# Paired runner and report
# ===========================================================================
def test_paired_runner_is_deterministic_paired_and_shows_the_shield(tiny_cfg: ModelConfig) -> None:
    cfg = EvalConfig(
        arms=("A2.none", "A2.both"),
        episodes=2,
        policy="expert",
        expert_blind=True,  # straight at the goal: only the shield avoids the blocker
        mission=MissionConfig(duration_s=5.0),
        scenario=ScenarioConfig(p_blocker=1.0, n_scatter=0),
        stack_overrides=dict(BOOTSTRAP_STACK),
        # No governor: its safe-speed cap (Proposition 4) would also stop the vehicle in front
        # of the blocker, and this test isolates the shield.
        runtime={**BOOTSTRAP_RUNTIME, "governor": "none"},
    )
    stack_cfg = StackConfig(model=tiny_cfg)
    first, second = run_paired(cfg, stack_cfg), run_paired(cfg, stack_cfg)
    wall_clock = {"latency_ms_p50", "latency_ms_p95", "latency_ms_p99", "jitter_ms"}
    for arm_id in cfg.arms:
        a = [
            {k: v for k, v in e.export().items() if k not in wall_clock}
            for e in first.episodes[arm_id]
        ]
        b = [
            {k: v for k, v in e.export().items() if k not in wall_clock}
            for e in second.episodes[arm_id]
        ]
        assert a == b  # same seeds, same worlds, same flight
    none, both = first.episodes["A2.none"], first.episodes["A2.both"]
    assert [e.seed for e in none] == [e.seed for e in both] == list(first.seeds)
    assert all(e.collision for e in none) and not any(e.collision for e in both)
    assert all(e.would_intervene_fraction > 0.0 for e in none) and all(
        e.shield_fraction == 0.0 for e in none
    )
    assert all(e.shield_fraction > 0.0 for e in both)
    report = build_report(first)
    (comparison,) = report["comparisons"]
    assert comparison["arm"] == "A2.none" and comparison["reference"] == "A2.both"
    assert comparison["primary"]["metric"] == "collision"
    assert comparison["binary"]["collision"]["arm_only"] == 2
    assert comparison["primary"]["p"] == 0.5  # exact McNemar, b = 2, c = 0
    json.dumps(report, allow_nan=False)


def _metrics(arm_id: str, seed: int, outcome: Outcome, **values: Any) -> EpisodeMetrics:
    base: dict[str, Any] = {
        f.name: 0
        for f in dataclasses.fields(EpisodeMetrics)
        if f.name not in ("sigma_bar", "ood", "danger", "latents")
    }
    base.update(
        arm=arm_id,
        seed=seed,
        blocked=False,
        outcome=outcome.value,
        success=outcome is Outcome.SUCCESS,
        collision=outcome is Outcome.COLLISION,
        timeout=outcome is Outcome.TIMEOUT,
        terminal=outcome is Outcome.TERMINAL,
        completion_s=math.nan,
        refusal_rate=math.nan,
        interrupts_by_cause={},
        refusals_by_reason={},
        interrupts_by_kind={},
        interrupts_by_origin={},
        triggers={},
        gate_peak=math.nan,
        settle_waits_ms=(),
        firing_delays_ms=(),
        level_histogram=(0, 0, 0, 0, 0),
        mode_time_s={},
    )
    base.update(values)
    rng = np.random.default_rng(seed)
    return EpisodeMetrics(
        **base,
        sigma_bar=rng.random(20),
        ood=rng.random(20),
        danger=rng.random(20) < 0.3,
        latents=rng.standard_normal((4, 8)).astype(np.float32),
    )


def test_report_pairs_tests_corrects_and_exports(tmp_path: Path) -> None:
    seeds = list(range(12))
    outcomes = {
        "A1.fixed": [Outcome.SUCCESS] * 2 + [Outcome.TIMEOUT] * 10,
        "A1.clocked": [Outcome.SUCCESS] * 9 + [Outcome.TERMINAL] * 3,
        "A1.surprise": [Outcome.SUCCESS] * 11 + [Outcome.COLLISION],
        "A4.fixed": [Outcome.SUCCESS] * 12,
        "A4.allostatic": [Outcome.SUCCESS] * 12,
    }
    episodes = {
        arm_id: [
            _metrics(arm_id, s, o, energy_j=100.0 + (10.0 if arm_id == "A4.fixed" else 0.0) + s)
            for s, o in zip(seeds, outs, strict=True)
        ]
        for arm_id, outs in outcomes.items()
    }
    result = EvalResult(
        config=EvalConfig(arms=tuple(outcomes)),
        arms=tuple(ARMS[a] for a in outcomes),
        seeds=tuple(seeds),
        episodes=episodes,
        stack={},
    )
    report = build_report(result)
    by_arm = {c["arm"]: c for c in report["comparisons"]}
    fixed = by_arm["A1.fixed"]["binary"]["success"]
    assert (fixed["arm_only"], fixed["reference_only"]) == (0, 9)
    assert fixed["p_exact"] == pytest.approx(stats.binomial_two_sided_p(0, 9))
    energy = by_arm["A4.fixed"]["primary"]
    assert energy["metric"] == "energy_j" and energy["effect"] == pytest.approx(10.0)
    assert energy["p"] == pytest.approx(2 / 2**12)  # 12 of 12 paired differences positive
    raw = [by_arm[a]["primary"]["p"] for a in ("A1.fixed", "A1.clocked", "A4.fixed")]
    holm = stats.holm_adjust(raw)
    assert [
        by_arm[a]["primary"]["p_holm"] for a in ("A1.fixed", "A1.clocked", "A4.fixed")
    ] == pytest.approx(holm)
    assert by_arm["A1.fixed"]["primary"]["reject"] and not by_arm["A1.clocked"]["primary"]["reject"]
    surprise = report["arms"]["A1.surprise"]["success"]
    assert surprise["k"] == 11 and surprise["lower"] == pytest.approx(
        stats.wilson_interval(11, 12).lower
    )
    assert report["arms"]["A1.fixed"]["h7_violations"] == 10
    markdown = to_markdown(report)
    assert "| A1 | A1.fixed | A1.surprise | success | McNemar exact |" in markdown
    json_path, md_path = write_report(result, tmp_path / "eval")
    assert json.loads(json_path.read_text())["comparisons"] and md_path.read_text() == markdown
    unpaired = dict(episodes)
    unpaired["A1.fixed"] = list(reversed(episodes["A1.fixed"]))
    with pytest.raises(ValueError, match="paired"):
        build_report(dataclasses.replace(result, episodes=unpaired))


def test_eval_cli_lists_the_registry_and_writes_the_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_eval.main(["--list"]) == 0
    listed = capsys.readouterr().out
    assert all(f"| {arm_id} |" in listed for arm_id in ARMS)
    config = tmp_path / "eval.yaml"
    config.write_text("episodes: 1\nmission:\n  duration_s: 4.0\narms: [A1.fixed, A1.surprise]\n")
    out = tmp_path / "out"
    assert (
        run_eval.main(
            [
                "--config",
                str(config),
                "--out",
                str(out),
                "--tiny",
                "--policy",
                "expert",
                "--bootstrap",
            ]
        )
        == 0
    )
    report = json.loads((out / "report.json").read_text())
    assert set(report["arms"]) == {"A1.fixed", "A1.surprise"} and report["policy"] == "expert"
    # An evaluation under the geometric gate flies D13 (c) on the collection's stack (J42).
    assert report["stack_overrides"] == {**BOOTSTRAP_STACK, **run_eval.GEOMETRIC_EVAL_STACK}
    with pytest.raises(ValueError, match="cannot be flown"):
        run_paired(EvalConfig(arms=("A3.gated",)), StackConfig())
    with pytest.raises(ValueError, match="needs a checkpoint"):
        run_paired(EvalConfig(arms=("A8.plain",)), StackConfig())


def test_precondition_gate_is_geometric(spec: InterfaceSpec) -> None:
    gamma = goal_precondition(spec.d_state, 0.5)
    state = np.zeros(spec.d_state, dtype=np.float32)
    state[9:11] = (0.4, -0.3)
    assert gamma.holds(state)
    state[9] = 0.6
    assert not gamma.holds(state)
