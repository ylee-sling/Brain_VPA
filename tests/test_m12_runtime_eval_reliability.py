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
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from threadpoolctl import threadpool_limits

import brain_vpa.numerics as numerics_module
import brain_vpa.threads as threads_module
from brain_vpa.config import StackConfig
from brain_vpa.contracts import InterfaceSpec
from brain_vpa.contracts.packets import InterruptPacket
from brain_vpa.cortex.text import HashTextEncoder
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
    run_paired,
)
from brain_vpa.eval.scenarios import ScenarioConfig, make_scenario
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
    decision by decision, with every interrupt packet the I-bus carried."""
    cfg = apply_overrides(StackConfig(model=tiny_cfg), {**BOOTSTRAP_STACK, **overrides})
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
        level_histogram=(0, 0, 0, 0, 0), mode_time_s={},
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
