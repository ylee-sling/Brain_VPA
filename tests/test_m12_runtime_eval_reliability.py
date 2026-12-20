# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Run-time and evaluation reliability after the third NCP pilot run (Milestone 12).

* Threads: a k-NN query runs NumPy's BLAS on one thread (the 2,048-frame NOVEL bank made the
  pool compete with torch's), with the same values; worker processes and torch threads never
  oversubscribe the CPUs, and two workers fly the same episodes as one.
* Interrupt accounting: every raised interrupt carries its origin (hard cause, LC-NE wake by
  its largest term, re-raise after a refused plan, escalation timeout, link loss), and reports
  state per trigger the share of flights it alarmed.
* ``brain-vpa-calibrate`` reads every held-out episode by default and says how many it read.
* ``theta_0`` of Eq. (27) is a split-conformal quantile of a per-flight statistic measured with
  the gate recording only; that statistic decides exactly which flights wake the cortex.
* Stop-then-snapshot at L3: the interrupt, and the snapshot the cortex plans on, wait for the
  held vehicle to come to rest, for at most ``ladder.t_settle_us``.
"""

from __future__ import annotations

import dataclasses
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml
from threadpoolctl import threadpool_limits

import brain_vpa.numerics as numerics_module
import brain_vpa.threads as threads_module
from brain_vpa.app import calibrate_wake as calibrate_wake_app
from brain_vpa.app import run_eval
from brain_vpa.app.calibration import load_calibration
from brain_vpa.basal_ganglia.escalation import LadderConfig
from brain_vpa.config import StackConfig
from brain_vpa.contracts import InterfaceSpec, quadrotor_px4_sitl_spec
from brain_vpa.contracts.packets import InterruptPacket
from brain_vpa.contracts.world import Observation, Pose
from brain_vpa.cortex.text import HashTextEncoder
from brain_vpa.embodiments.quadrotor import PassthroughEmbodiment, QuadrotorEmbodiment
from brain_vpa.eval.dagger import BOOTSTRAP_RUNTIME, BOOTSTRAP_STACK
from brain_vpa.eval.expert import ExpertConfig, PrivilegedExpert
from brain_vpa.eval.missions import MissionConfig, fly, mission_stack, mock_plant, seeded_models
from brain_vpa.eval.probe import MixingConfig, PerturbationConfig
from brain_vpa.eval.recorder import RunLog, RunRecorder
from brain_vpa.eval.registry import ARMS, RuntimeOptions, apply_overrides
from brain_vpa.eval.report import ALARM_TRIGGERS, build_report, to_markdown
from brain_vpa.eval.runner import (
    EpisodeMetrics,
    EvalConfig,
    EvalResult,
    episode_metrics,
    gate_peak,
    run_paired,
)
from brain_vpa.eval.scenarios import ScenarioConfig, make_scenario
from brain_vpa.eval.wake import calibrate_wake, wake_threshold, write_wake_calibration
from brain_vpa.models import ModelConfig, SubcorticalModels
from brain_vpa.numerics import KnnScore
from brain_vpa.threads import plan_parallelism, single_thread_blas
from brain_vpa.training import calibrate
from brain_vpa.training.calibrate import (
    calibrate_from_episodes,
    conformal_minimum,
    episodes_within,
)
from brain_vpa.training.data import EpisodeSet, synthetic_episodes

REPO = Path(__file__).resolve().parents[1]
#: No dispersion brake or UNCERTAINTY: the LC-NE score is then the dwell term alone, which
#: grows on a milestone and crosses a low theta_0 in mid-flight.
NO_DISPERSION = {"attenuation.sigma_lo": 1.0e8, "attenuation.sigma_crit": 1.0e9}
#: A clear test world (featureless views) and a blocked one (obstacles in view).
CLEAR, BLOCKED = 1_000_003, 1_000_015
TIMING = ("latency_ms_p50", "latency_ms_p95", "latency_ms_p99", "jitter_ms")
ARM = "A1.surprise"


@dataclasses.dataclass
class Flight:
    log: RunLog
    metrics: EpisodeMetrics
    packets: list[InterruptPacket]

    @property
    def speed(self) -> np.ndarray:
        """Measured speed at each decision [m/s] (state slots 0-2)."""
        return np.asarray(np.linalg.norm(self.log.decisions.state[:, 0:3], axis=1))

    def first(self, field: str, label: str) -> int:
        values = getattr(self.log.decisions, field)
        return next(i for i, v in enumerate(values) if v == label)


def _fly(
    tiny_cfg: ModelConfig, seed: int, overrides: dict[str, Any], *, duration_s: float = 12.0
) -> Flight:
    """One expert-driven test mission on tiny random weights with the geometric gate, recorded
    decision by decision, with every interrupt packet the I-bus carried. These tests were
    written for Milestone 12, when interrupts left at once: stop-then-snapshot (the default since
    Milestone 13) is off unless ``overrides`` sets ``ladder.t_settle_us``."""
    settle = {"ladder.t_settle_us": 0}
    cfg = apply_overrides(StackConfig(model=tiny_cfg), {**BOOTSTRAP_STACK, **settle, **overrides})
    spec = cfg.spec()
    scenario = make_scenario(seed, ScenarioConfig())
    plant = mock_plant(spec, scenario, ScenarioConfig().altitude_m)
    stack = mission_stack(
        cfg,
        plant,
        scenario,
        models=seeded_models(spec, cfg),
        options=dataclasses.replace(RuntimeOptions(), **BOOTSTRAP_RUNTIME),
        text=HashTextEncoder(spec.d_text),
    )
    ring = stack.buses.i.subscribe("test", capacity=256)
    recorder = RunRecorder(spec, keep_views=False)
    recorder.attach(
        stack,
        expert=PrivilegedExpert(scenario.obstacles_xy, scenario.obstacle_radius_m, ExpertConfig()),
        mixing=MixingConfig(beta=1.0),
        perturbation=PerturbationConfig(),
    )
    result = fly(stack, plant, scenario, MissionConfig(duration_s=duration_s))
    log = recorder.finish()
    metrics = episode_metrics(
        ARM,
        scenario,
        log,
        result,
        stack,
        min_clearance_m=plant.min_clearance_m,
        cfg=EvalConfig(),
    )
    return Flight(log, metrics, ring.drain())


# ===========================================================================
# 1. Threads
# ===========================================================================
def test_single_queries_run_blas_on_one_thread_with_the_same_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(1)
    # 2,048 x 384 is the NOVEL bank of Milestone 11: past OpenBLAS's threading threshold.
    bank = rng.standard_normal((2048, 384))
    queries = rng.standard_normal((5, 384))
    knn = KnnScore(bank, k=5, scale=1.0)
    seen: list[int] = []

    def spy() -> Any:
        block = single_thread_blas()

        class Spy:
            def __enter__(self) -> None:
                block.__enter__()
                seen.append(threads_module.blas_threads())

            def __exit__(self, *exc: object) -> None:
                block.__exit__(*exc)

        return Spy()

    monkeypatch.setattr(numerics_module, "single_thread_blas", spy)
    with threadpool_limits(limits=2, user_api="blas"):
        before = threads_module.blas_threads()
        values = [knn.distance(q) for q in queries]
        after = threads_module.blas_threads()
        # The same products on the multi-threaded pool (row-major bank, one query: split by
        # output rows, so the thread count does not change a value).
        sq = np.einsum("ij,ij->i", bank, bank)
        reference = [
            float(np.sqrt(max(float(np.partition(sq - 2.0 * (bank @ q) + q @ q, 4)[4]), 0.0)))
            for q in queries
        ]
    assert seen == [1] * len(queries)  # inside every query: one BLAS thread
    assert after == before  # the pool is restored
    assert values == reference  # bitwise


def test_parallelism_never_oversubscribes_the_cpus() -> None:
    for cpus in (1, 2, 3, 8, 16):
        for workers in (1, 2, 4, 8, 32):
            for threads in (None, 1, 2, 8):
                plan = plan_parallelism(workers, threads, tasks=50, cpus=cpus)
                assert 1 <= plan.workers <= min(workers, cpus)
                assert plan.workers * plan.threads <= cpus
                if threads is not None and plan.threads < threads:
                    assert plan.notes  # a reduced request says so
    # The NCP box (8 CPUs): 8 workers of one thread each, and never more workers than missions.
    ncp = plan_parallelism(8, None, tasks=50, cpus=8)
    assert (ncp.workers, ncp.threads) == (8, 1)
    few = plan_parallelism(8, None, tasks=3, cpus=8)
    assert (few.workers, few.threads) == (3, 2)
    # Negative control: an explicit 8 threads for each of 8 workers is cut to one thread.
    crowded = plan_parallelism(8, 8, tasks=50, cpus=8)
    assert (crowded.workers, crowded.threads) == (8, 1) and "exceed" in crowded.notes[0]
    with pytest.raises(ValueError):
        plan_parallelism(0)


def test_one_and_two_workers_fly_identical_episodes(
    tiny_cfg: ModelConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(threads_module, "available_cpus", lambda: 2)
    cfg = dataclasses.replace(
        EvalConfig(),
        arms=("A1.surprise",),
        episodes=3,
        seed_base=13,
        policy="expert",
        allow_untrained=True,
        stack_overrides={**BOOTSTRAP_STACK, **NO_DISPERSION, "lcne.theta0": 0.15},
        runtime=dict(BOOTSTRAP_RUNTIME),
        mission=MissionConfig(duration_s=8.0),
    )
    stack_cfg = StackConfig(model=tiny_cfg)
    one = run_paired(cfg, stack_cfg, workers=1, threads=1)
    two = run_paired(cfg, stack_cfg, workers=2, threads=1)
    assert one.seeds == two.seeds
    assert (one.execution["workers"], two.execution["workers"]) == (1, 2)
    assert two.execution["start_method"] == "spawn" and two.execution["torch_threads"] == 1
    assert torch.get_num_threads() == 2  # the in-process run restored the suite's setting
    first, second = one.episodes["A1.surprise"], two.episodes["A1.surprise"]
    assert [e.seed for e in first] == [e.seed for e in second]
    assert any(e.interrupts for e in first)  # the flights do raise interrupts
    for a, b in zip(first, second, strict=True):
        ea, eb = a.export(), b.export()
        for name in TIMING:
            ea.pop(name), eb.pop(name)
        assert ea == eb
        for name in ("sigma_bar", "ood", "danger", "latents"):
            assert np.array_equal(getattr(a, name), getattr(b, name))
    report = build_report(two)
    assert report["execution"]["workers"] == 2 and report["execution"]["cpus"] == 2
    json.dumps(report, allow_nan=False)


# ===========================================================================
# 2. Interrupt accounting
# ===========================================================================
def test_raise_origins_separate_gate_wakes_from_refusal_re_raises(tiny_cfg: ModelConfig) -> None:
    # A low theta_0 wakes the cortex in mid-flight; with kappa_stale near zero every replan is
    # refused as stale (J4) and raised again.
    flight = _fly(
        tiny_cfg, BLOCKED, {**NO_DISPERSION, "lcne.theta0": 0.15, "bus.kappa_stale": 1e-6}
    )
    m = flight.metrics
    refusals = m.refusals_by_reason.get("LATENT_STALE", 0)
    assert refusals >= 2
    assert m.interrupts_by_origin == {"gate:DWELL": 1, "refusal:LATENT_STALE": refusals}
    assert m.interrupts_by_kind == {"gate": 1, "refusal": refusals}
    assert m.triggers == {"gate:DWELL": 1}  # the re-raises are not triggers
    assert sum(m.interrupts_by_kind.values()) == m.interrupts == len(flight.packets)
    # Negative control: the wire causes, which reports counted before, cannot tell them apart
    # (a fresh interrupt keeps the cause of the one it replaces, as J4 asks).
    assert m.interrupts_by_cause == {"DWELL": 1 + refusals}
    # Each re-raise happens at the decision whose swap refused the plan.
    d = flight.log.decisions
    gate = flight.first("origin", "gate:DWELL")
    assert d.trigger[gate] == "gate:DWELL" and d.cause[gate] == "DWELL"


def test_hard_uncertainty_is_counted_as_a_hard_trigger(tiny_cfg: ModelConfig) -> None:
    flight = _fly(
        tiny_cfg,
        CLEAR,
        {"attenuation.sigma_lo": 0.0, "attenuation.sigma_crit": 1e-9, "lcne.theta0": 1.0e9},
        duration_s=4.0,
    )
    m = flight.metrics
    assert m.triggers.get("hard:UNCERTAINTY") == 1  # once per episode of the condition (N5)
    assert m.interrupts_by_origin.get("hard:UNCERTAINTY") == 1
    assert not any(label.startswith("gate:") for label in m.triggers)


def _episode(arm: str, seed: int, triggers: dict[str, int], kinds: dict[str, int]) -> Any:
    values: dict[str, Any] = {
        f.name: 0
        for f in dataclasses.fields(EpisodeMetrics)
        if f.name not in ("sigma_bar", "ood", "danger", "latents")
    }
    values.update(
        arm=arm, seed=seed, blocked=False, outcome="success", success=True, collision=False,
        timeout=False, terminal=False, completion_s=1.0, refusal_rate=math.nan,
        interrupts_by_cause={}, refusals_by_reason={}, interrupts_by_kind=kinds,
        interrupts_by_origin={f"{k}:X": v for k, v in kinds.items()}, triggers=triggers,
        gate_peak=1.5, settle_waits_ms=(), level_histogram=(0, 0, 0, 0, 0), mode_time_s={},
        firing_delays_ms=(),
    )  # fmt: skip
    return EpisodeMetrics(
        **values,
        sigma_bar=np.zeros(3),
        ood=np.zeros(3),
        danger=np.zeros(3, dtype=np.bool_),
        latents=np.zeros((0, 4), dtype=np.float32),
    )


def test_report_states_interrupts_by_kind_and_alarm_rates_per_trigger() -> None:
    flights = [
        _episode("A1.surprise", 0, {"hard:UNCERTAINTY": 2}, {"hard": 2, "refusal": 3}),
        _episode("A1.surprise", 1, {"gate:NOVEL": 1, "gate:UNCERTAINTY": 1}, {"gate": 2}),
        _episode("A1.surprise", 2, {}, {}),
        _episode("A1.surprise", 3, {"timeout:DWELL": 1}, {"timeout": 1}),
    ]
    result = EvalResult(
        config=EvalConfig(arms=("A1.surprise",)),
        arms=(ARMS["A1.surprise"],),
        seeds=(0, 1, 2, 3),
        episodes={"A1.surprise": flights},
        stack={},
        execution={"workers": 4, "torch_threads": 1, "cpus": 4, "start_method": "spawn"},
    )
    report = build_report(result)
    arm = report["arms"]["A1.surprise"]
    assert arm["interrupts_by_kind"] == {
        "hard": 0.5, "gate": 0.5, "refusal": 0.75, "timeout": 0.25, "link": 0.0
    }  # fmt: skip
    alarms = arm["alarms"]
    assert set(ALARM_TRIGGERS) <= set(alarms)
    assert alarms["hard:UNCERTAINTY"]["k"] == 1 and alarms["hard:NOVEL"]["k"] == 0
    assert alarms["gate"]["k"] == 1  # one flight, two gate terms
    assert alarms["any"]["k"] == 3 and alarms["timeout:DWELL"]["k"] == 1
    assert alarms["hard:UNCERTAINTY"]["rate"] == pytest.approx(0.25)
    assert alarms["hard:UNCERTAINTY"]["lower"] < 0.25 < alarms["hard:UNCERTAINTY"]["upper"]
    text = to_markdown(report)
    assert "## Interrupts and alarms" in text and "4 worker(s) x 1 torch thread(s)" in text
    json.dumps(report, allow_nan=False)


# ===========================================================================
# 3. brain-vpa-calibrate reads every held-out episode by default
# ===========================================================================
def test_calibration_reads_every_episode_by_default_and_says_so(
    spec: InterfaceSpec, tiny_cfg: ModelConfig, tmp_path: Path
) -> None:
    assert conformal_minimum(0.05) == 19  # 38 held-out episodes: half form the NOVEL bank
    assert episodes_within([10, 10, 10], None, at_least=2) == 3
    assert episodes_within([10, 10, 10], 5, at_least=2) == 2
    assert episodes_within([10, 10, 10], 15, at_least=1) == 2
    torch.manual_seed(0)
    models = SubcorticalModels(spec, tiny_cfg).eval()
    episodes = synthetic_episodes(spec, n_episodes=6, length=40, seed=3)
    data = EpisodeSet(episodes, spec, nu=tiny_cfg.nu)
    every = calibrate_from_episodes(models, data)
    assert every.episodes["available"] == every.episodes["dispersion"] == 6
    assert every.episodes["novelty"] == 6 and every.episodes["decisions"] == 240
    assert any("needs at least 38" in w for w in every.warnings)  # too few for ood_eps
    # Negative control: a cap leaves whole episodes out, and the result says so.
    capped = calibrate_from_episodes(models, data, max_decisions=60)
    assert (capped.episodes["dispersion"], capped.episodes["novelty"]) == (2, 2)
    assert capped.arrays["sigma_bar"].shape == (80,)
    assert any("reads 2 of 6" in w for w in capped.warnings)
    # The command line: no cap by default, and the counts in summary.json.
    assert calibrate.main(["--synthetic", "--tiny", "--out", str(tmp_path / "cal")]) == 0
    summary = json.loads((tmp_path / "cal" / "summary.json").read_text())
    assert summary["episodes"]["max_decisions"] is None
    assert summary["episodes"]["dispersion"] == summary["episodes"]["available"] == 4


# ===========================================================================
# 4. theta_0 of Eq. (27): split conformal on flights with the gate recording only
# ===========================================================================
def test_wake_threshold_is_a_split_conformal_order_statistic() -> None:
    statistics = np.random.default_rng(4).permutation(np.arange(1.0, 51.0))
    theta0, rank, level, warnings = wake_threshold(statistics, 0.05)
    assert rank == 49 and level == pytest.approx(2 / 51) and not warnings
    assert 49.0 < theta0 == np.nextafter(49.0, np.inf)
    assert int((statistics >= theta0).sum()) == 1  # only the largest would wake
    # A flight that never armed the gate never wakes (NaN and -inf alike).
    with_idle = np.concatenate([statistics, [np.nan, -np.inf]])
    assert wake_threshold(with_idle, 0.05)[0] == theta0
    # Too few flights: the largest statistic, and a warning naming the number needed.
    few, few_rank, few_level, few_warnings = wake_threshold(np.arange(10.0), 0.05)
    assert few_rank == 10 and few == np.nextafter(9.0, np.inf) and "19 flights" in few_warnings[0]
    assert few_level == pytest.approx(1 / 11)
    with pytest.raises(ValueError, match="armed"):
        wake_threshold(np.full(10, -np.inf), 0.2)
    with pytest.raises(ValueError):
        wake_threshold([], 0.05)


def test_shadow_gate_records_without_waking_and_hard_causes_still_fire(
    tiny_cfg: ModelConfig,
) -> None:
    low = {**NO_DISPERSION, "lcne.theta0": 0.15}
    active = _fly(tiny_cfg, CLEAR, low, duration_s=8.0).metrics
    assert active.triggers == {"gate:DWELL": 1}
    shadow = _fly(tiny_cfg, CLEAR, {**low, "lcne.shadow": True}, duration_s=8.0).metrics
    assert shadow.triggers == {} and shadow.interrupts == 0
    assert shadow.gate_peak >= 0.15  # it would have woken: the statistic says so
    # The hard causes bypass the gate, shadow or not.
    hard = _fly(
        tiny_cfg,
        CLEAR,
        {"attenuation.sigma_lo": 0.0, "attenuation.sigma_crit": 1e-9, "lcne.shadow": True},
        duration_s=4.0,
    ).metrics
    assert hard.triggers.get("hard:UNCERTAINTY") == 1


def test_the_shadow_statistic_decides_exactly_which_flights_wake(tiny_cfg: ModelConfig) -> None:
    seeds = (1_000_003, 1_000_007, 1_000_015, 1_000_021)
    shadow = {
        s: _fly(tiny_cfg, s, {**NO_DISPERSION, "lcne.shadow": True}, duration_s=6.0).metrics
        for s in seeds
    }
    peaks = sorted(m.gate_peak for m in shadow.values())
    theta0 = 0.5 * (peaks[1] + peaks[2])  # two flights above, two below
    for s in seeds:
        active = _fly(tiny_cfg, s, {**NO_DISPERSION, "lcne.theta0": theta0}, duration_s=6.0)
        woke = any(t.startswith("gate:") for t in active.metrics.triggers)
        assert woke == (shadow[s].gate_peak >= theta0), s
        # Up to the first wake the two flights are the same flight.
        if woke:
            first = active.first("trigger", next(iter(active.metrics.triggers)))
            assert (
                active.log.decisions.surprise[first] - active.log.decisions.gate_price[first]
                >= theta0
            )


def test_wake_calibration_writes_a_theta0_that_the_runtime_loads(
    tiny_cfg: ModelConfig, tmp_path: Path
) -> None:
    directory = tmp_path / "cal"
    assert calibrate.main(["--synthetic", "--tiny", "--out", str(directory)]) == 0
    cfg = dataclasses.replace(
        EvalConfig(),
        episodes=6,
        split="dev",
        seed_base=600_000,
        policy="expert",
        allow_untrained=True,
        calibration=str(directory),
        stack_overrides={**BOOTSTRAP_STACK, **NO_DISPERSION},
        runtime=dict(BOOTSTRAP_RUNTIME),
        mission=MissionConfig(duration_s=6.0),
    )
    wake = calibrate_wake(cfg, StackConfig(model=tiny_cfg), alpha=0.25)
    assert wake.seeds == tuple(range(600_000, 600_006)) and wake.rank == 6
    assert wake.level == pytest.approx(1 / 7) and wake.theta0_before == 2.0
    assert wake.theta0 > float(np.max(wake.statistics)) and wake.flights_waking == 0
    block = write_wake_calibration(directory, wake)
    assert block["flights"] == 6 and block["theta0"] == wake.theta0
    loaded = load_calibration(directory)
    assert loaded.apply(StackConfig()).lcne.theta0 == wake.theta0  # exactly, through YAML
    assert loaded.apply(StackConfig()).attenuation.sigma_crit > 0  # other thresholds kept
    with np.load(directory / "calibration.npz") as banks:
        assert np.array_equal(banks["wake_statistics"], wake.statistics)
        assert "ood_bank" in banks.files
    assert json.loads((directory / "summary.json").read_text())["wake"]["rank"] == 6


def test_calibrate_wake_command_uses_the_evaluation_protocol() -> None:
    args = calibrate_wake_app._parser().parse_args(["--calibration", "c", "--checkpoint", "m"])
    assert (args.flights, args.alpha, args.seed_base) == (50, 0.05, 600_000)
    assert args.policy == "expert" and args.workers == 1
    # The geometric gate unless --gate or --bootstrap says otherwise (Milestone 13).
    assert args.gate is None and args.bootstrap is None and args.default_gate == "geometric"
    cfg = run_eval.apply_shared_options(EvalConfig(), args)
    assert cfg.policy == "expert" and cfg.checkpoints == {"*": "m"} and cfg.calibration == "c"
    assert all(cfg.stack_overrides[k] == v for k, v in BOOTSTRAP_STACK.items())
    evaluation = run_eval._parser().parse_args(
        ["--out", "o", "--settle-us", "2000000", "--workers", "8", "--threads", "1"]
    )
    settled = run_eval.apply_shared_options(EvalConfig(), evaluation)
    assert settled.stack_overrides == {"ladder.t_settle_us": 2_000_000}
    assert (evaluation.workers, evaluation.threads) == (8, 1)


def test_gate_peak_needs_a_gate_record(tiny_cfg: ModelConfig) -> None:
    flight = _fly(tiny_cfg, CLEAR, {**NO_DISPERSION, "lcne.shadow": True}, duration_s=3.0)
    assert math.isfinite(gate_peak(flight.log))
    old = dataclasses.replace(
        flight.log.decisions, gate_armed=np.zeros(0, dtype=np.bool_), gate_price=np.zeros(0)
    )
    assert math.isnan(gate_peak(dataclasses.replace(flight.log, decisions=old)))


# ===========================================================================
# 5. Stop-then-snapshot at L3
# ===========================================================================
def test_stop_then_snapshot_raises_at_rest_within_its_bound(tiny_cfg: ModelConfig) -> None:
    low = {**NO_DISPERSION, "lcne.theta0": 0.15}
    # Negative control (t_settle_us = 0, the default before Milestone 13): the interrupt and
    # its snapshot leave at the waking decision, in mid-flight.
    now = _fly(tiny_cfg, CLEAR, low)
    wake = now.first("trigger", "gate:DWELL")
    assert now.log.decisions.origin[wake] == "gate:DWELL" and now.speed[wake] > 0.5
    # Stop-then-snapshot: the same wake; the vehicle holds and the interrupt leaves at rest.
    bound = 2_000_000
    settled = _fly(tiny_cfg, CLEAR, {**low, "ladder.t_settle_us": bound})
    d = settled.log.decisions
    assert settled.first("trigger", "gate:DWELL") == wake
    raised = settled.first("origin", "gate:DWELL")
    assert raised > wake and settled.speed[raised] <= 0.05
    assert 0 < d.t_us[raised] - d.t_us[wake] <= bound
    assert bool(d.hold[wake + 1 : raised + 1].all())
    assert all(o is None for o in d.origin[wake:raised])  # the request was not lost or doubled
    (packet,) = settled.packets
    assert packet.t_us == d.t_us[raised] and np.array_equal(packet.z, d.z[raised])
    # The bound: with a short one the interrupt leaves at the bound, still moving.
    short = 200_000
    hurried = _fly(tiny_cfg, CLEAR, {**low, "ladder.t_settle_us": short})
    h = hurried.log.decisions
    early = hurried.first("origin", "gate:DWELL")
    assert h.t_us[early] - h.t_us[wake] == short and hurried.speed[early] > 0.05


def test_settle_bound_leaves_t_esc_unchanged_and_is_validated(spec: InterfaceSpec) -> None:
    assert LadderConfig().t_settle_us == 2_000_000  # the default since Milestone 13
    assert LadderConfig().t_esc_us == LadderConfig(t_settle_us=0).t_esc_us
    with pytest.raises(ValueError, match="t3_us"):
        LadderConfig(t_settle_us=LadderConfig().t3_us)
    with pytest.raises(ValueError):
        LadderConfig(t_settle_us=-1)
    with pytest.raises(ValueError):
        LadderConfig(settle_speed_mps=-0.1)
    state = np.zeros(spec.d_state, dtype=np.float32)
    state[0:4] = (0.3, 0.4, 0.0, -0.2)
    obs = Observation(
        t_cap_us=0,
        views=np.zeros((spec.n_views, *spec.obs_shape), dtype=np.float32),
        state=state,
        pose=Pose(np.zeros(3), 0.0),
    )
    speed, yaw_rate = QuadrotorEmbodiment(spec).motion(obs) or (math.nan, math.nan)
    assert speed == pytest.approx(0.5) and yaw_rate == pytest.approx(0.2)
    assert PassthroughEmbodiment(quadrotor_px4_sitl_spec()).motion(obs) is None


def test_stack_yaml_states_the_new_defaults() -> None:
    data = yaml.safe_load((REPO / "configs" / "quadrotor_px4_sitl.yaml").read_text())
    assert data["ladder"]["t_settle_us"] == 2_000_000 and data["lcne"]["shadow"] is False


# ===========================================================================
# 6. Pilot script
# ===========================================================================
def test_pilot_script_runs_the_m12_steps() -> None:
    script = REPO / "scripts" / "pilot.sh"
    text = script.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert lines[1:3] == [
        "# Copyright (C) 2026 SLING AI Inc.",
        "# SPDX-License-Identifier: GPL-3.0-only",
    ]
    subprocess.run(["bash", "-n", str(script)], check=True)
    assert "brain-vpa-calibrate-wake" in text and '--workers "$EVAL_WORKERS"' in text
    assert ': "${CAL_PROCS:=2}"' in text and ': "${CAL_EPISODES:=50}"' in text
    assert "--max-decisions" not in text  # every held-out episode by default
    assert "took" in text  # per-step wall time
