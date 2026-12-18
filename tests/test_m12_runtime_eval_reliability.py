# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Run-time and evaluation reliability after the third NCP pilot run (Milestone 12).

* Threads: a k-NN query runs NumPy's BLAS on one thread (the 2,048-frame NOVEL bank made the
  pool compete with torch's), with the same values; worker processes and torch threads never
  oversubscribe the CPUs, and two workers fly the same episodes as one.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from threadpoolctl import threadpool_limits

import brain_vpa.numerics as numerics_module
import brain_vpa.threads as threads_module
from brain_vpa.config import StackConfig
from brain_vpa.eval.dagger import BOOTSTRAP_RUNTIME, BOOTSTRAP_STACK
from brain_vpa.eval.missions import MissionConfig
from brain_vpa.eval.report import build_report
from brain_vpa.eval.runner import (
    EvalConfig,
    run_paired,
)
from brain_vpa.models import ModelConfig
from brain_vpa.numerics import KnnScore
from brain_vpa.threads import plan_parallelism, single_thread_blas

REPO = Path(__file__).resolve().parents[1]
#: No dispersion brake or UNCERTAINTY: the LC-NE score is then the dwell term alone, which
#: grows on a milestone and crosses a low theta_0 in mid-flight.
NO_DISPERSION = {"attenuation.sigma_lo": 1.0e8, "attenuation.sigma_crit": 1.0e9}
#: A clear test world (featureless views) and a blocked one (obstacles in view).
CLEAR, BLOCKED = 1_000_003, 1_000_015
TIMING = ("latency_ms_p50", "latency_ms_p95", "latency_ms_p99", "jitter_ms")
ARM = "A1.surprise"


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
