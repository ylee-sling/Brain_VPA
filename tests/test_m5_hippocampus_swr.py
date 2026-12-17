# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 5 verification: hippocampus and sharp-wave-ripple consolidation.

Gates: the storage figure of Section 2.3, Eq. (13), Eq. (14), Eq. (15), Proposition 2 (with
controls), rule checks V1-V5 (each passing and failing), the promotion criteria, the versioned
registry with rollback, and a full cycle of Algorithm 2 on a synthetic store.
"""

from __future__ import annotations

import copy
import dataclasses
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from conftest import rng_for

from brain_vpa.app.assembly import attach_cortex, attach_governor, attach_hippocampus, build_stack
from brain_vpa.association.projectors import GoalProjector
from brain_vpa.basal_ganglia.escalation import LadderConfig
from brain_vpa.config import BusConfig, StackConfig
from brain_vpa.contracts import InterfaceSpec, InterruptCause, SymbolicPrecondition
from brain_vpa.contracts.rules import (
    Guard,
    RecoveryRule,
    RuleStep,
    rule_feature_dim,
    rule_from_json,
    rule_to_json,
)
from brain_vpa.contracts.world import SALIENT_FLAGS, StepFlags, StepRecord
from brain_vpa.cortex.planner import MockCortex
from brain_vpa.diencephalon.thalamus.ood import RoutingGate
from brain_vpa.embodiments.quadrotor import MockQuadrotor
from brain_vpa.hippocampus.episodes import (
    Episode,
    EpisodeBook,
    SalienceWeights,
    episode_runs,
    salience,
)
from brain_vpa.hippocampus.store import (
    EpisodicStore,
    latent_bytes_per_hour,
    record_bytes_per_hour,
    record_dtype,
)
from brain_vpa.hippocampus.swr.daemon import ConsolidationConfig, consolidate, routine_window
from brain_vpa.hippocampus.swr.install import (
    InstallConfig,
    false_recruitment_rate,
    install_primitive,
    new_skill_parameters,
    non_interference_gap,
    selector_logits,
)
from brain_vpa.hippocampus.swr.novelty import (
    cluster_segments,
    cut_segments,
    flow_matching_loss,
    forward_surprise,
    novelty,
    routine_baselines,
)
from brain_vpa.hippocampus.swr.promotion import (
    PromotionConfig,
    SuiteResult,
    decide,
    non_inferiority_bound,
)
from brain_vpa.hippocampus.swr.registry import Registry
from brain_vpa.hippocampus.swr.replay import (
    Window,
    build_window,
    contiguous_runs,
    draw_replay,
    replay_distribution,
)
from brain_vpa.hippocampus.swr.rule_check import (
    RuleVerifierConfig,
    guard_satisfiable,
    guards_overlap,
    verify_rule,
)
from brain_vpa.models import ModelConfig, SubcorticalModels
from brain_vpa.platform.jetson import ORIN_NANO_SUPER_8GB, consolidation_memory_plan
from brain_vpa.platform.traffic import MB

T_D = 20_000
FOREST = np.array([[4.0, 0.5], [6.0, -1.5], [3.0, -2.5], [7.5, 2.0], [-3.0, 3.0], [5.0, 4.0]])


# ===========================================================================
# Store
# ===========================================================================
def _record(
    spec: InterfaceSpec,
    t_us: int,
    *,
    flags: StepFlags = StepFlags.NONE,
    z: float = 0.0,
    a: Sequence[float] = (0.0, 0.0, 0.0, 0.0),
    u: int = 0,
    m: int = 1,
    k: int = 1,
    epoch: int = 0,
    sigma: float = 0.05,
    free: float = 6.0,
    state: np.ndarray | None = None,
) -> StepRecord:
    return StepRecord(
        t_us=t_us,
        z=np.full(spec.d_latent, z, dtype=np.float16),
        state=np.zeros(spec.d_state, dtype=np.float32) if state is None else state,
        u=u,
        a_exe=np.array(a, dtype=np.float16),
        sigma_bar=sigma,
        flags=flags,
        m=m,
        epoch=epoch,
        k=k,
        free_range_m=np.full(spec.n_sectors, free, dtype=np.float16),
        retrace=True,
    )


def test_storage_figure_of_section_2_3(spec: InterfaceSpec) -> None:
    assert latent_bytes_per_hour(spec, 50.0) == 92.16 * MB  # 2 d bytes per step at 50 Hz
    dtype = record_dtype(spec)
    assert dtype["z"].itemsize == 2 * spec.d_latent == 512 and dtype["z"].base == np.dtype("<f2")
    assert (
        dtype.itemsize == 8 + 512 + 2 * 17 + 2 * 4 + 4 + 2 + 2 + 2 + 4 + 4 + 2 * spec.n_sectors + 1
    )
    assert record_bytes_per_hour(spec, 50.0) == dtype.itemsize * 180_000
    gate, stored = RoutingGate(25, 24), []
    for _ in range(6_000):
        keep, flags = gate.admit(StepFlags.NONE)
        stored.append(keep)
        assert not keep or flags & StepFlags.RESERVOIR
    assert sum(stored) == 6_000 // 25  # mean rate 1/25: 3.7 MB/h of latents instead of 92 MB/h
    runs = np.flatnonzero(np.diff(np.concatenate([[0], np.array(stored, dtype=int), [0]])))
    assert set((runs[1::2] - runs[::2]).tolist()) == {24}  # in windows a chunk can be rebuilt from
    always, _ = RoutingGate(25, 24).admit(StepFlags.SHIELD_ACTIVE)
    assert always


def test_store_round_trip_shards_reopen_and_crash_recovery(
    spec: InterfaceSpec, tmp_path: Path
) -> None:
    store = EpisodicStore(tmp_path, spec, shard_records=100, buffer_records=16)
    for i in range(250):
        flags = StepFlags.MILESTONE if i % 50 == 0 else StepFlags.RESERVOIR
        index = store.append(
            _record(
                spec,
                i * T_D,
                flags=flags,
                z=i / 256.0,
                u=i % 6,
                m=1 + i // 100,
                a=(0.5, -0.25, 0.0, 0.125),
            )
        )
        assert index == i
    assert len(store) == 250 and store.flushed == 240  # ten records still buffered
    data = store.read(95, 205)
    assert data.shape == (110,) and data["t_us"].tolist() == [i * T_D for i in range(95, 205)]
    assert data["z"].dtype == np.float16 and np.allclose(
        data["z"][:, 0], np.arange(95, 205) / 256.0
    )
    assert data["u"].tolist() == [i % 6 for i in range(95, 205)] and data["m"][-1] == 3
    assert np.allclose(data["a_exe"][0], [0.5, -0.25, 0.0, 0.125]) and bool(data["retrace"].all())
    assert sorted(p.name for p in tmp_path.glob("records-*.bin")) == [
        f"records-{i:06d}.bin" for i in range(3)
    ]
    assert store.keyframe_indices().tolist() == [0, 50, 100, 150, 200]
    assert store.support_bank(64, rng_for(50)).shape == (64, spec.d_latent)
    store.close()
    with (tmp_path / "records-000002.bin").open("ab") as handle:
        handle.write(b"\x00" * 100)  # a record cut short by a power loss
    again = EpisodicStore(tmp_path, spec, shard_records=100)
    assert len(again) == 250
    again.append(_record(spec, 250 * T_D, z=1.0))
    assert len(again) == 251 and float(again.read(250)["z"][0, 0]) == 1.0
    assert again.read(249, 250)["t_us"][0] == 249 * T_D
    again.close()
    with pytest.raises(ValueError, match="does not match"):
        EpisodicStore(tmp_path, dataclasses.replace(spec, n_sectors=8), shard_records=100)
    assert EpisodicStore(tmp_path / "empty", spec).read().shape == (0,)


# ===========================================================================
# Episodes, salience (Eq. 13) and the writer
# ===========================================================================
def test_salience_eq13_and_episode_runs() -> None:
    weights = SalienceWeights(
        w_sigma=1.0, w_cortical=2.0, w_shield=0.5, w_novelty=3.0, sigma_crit=0.3
    )
    value = salience(weights, max_sigma_bar=0.45, cortical=True, shield_fraction=0.2, novelty=0.1)
    assert value == pytest.approx(1.0 * 1.5 + 2.0 + 0.5 * 0.2 + 3.0 * 0.1)
    assert salience(weights, max_sigma_bar=0.0, cortical=False, shield_fraction=0.0) == 0.0
    e = int(StepFlags.EPISODE)
    flags = np.array([0, e, e, e, 0, e, e, 0, e], dtype=np.uint16)
    times = np.arange(9, dtype=np.int64) * T_D
    assert episode_runs(flags, times, 2 * T_D) == [(1, 4), (5, 7), (8, 9)]
    times[6:] += 10 * T_D  # a time gap also ends an episode
    assert episode_runs(flags, times, 2 * T_D) == [(1, 4), (5, 6), (6, 7), (8, 9)]


def test_closed_loop_run_writes_episodes_with_cause_trace_and_pressure(
    tiny_cfg: ModelConfig, tmp_path: Path
) -> None:
    cfg = StackConfig(
        model=tiny_cfg,
        ladder=LadderConfig(
            t_det_us=200_000, n1=1, t1_us=200_000, n2=1, t2_us=200_000, n3=2, t3_us=4_000_000
        ),
        bus=BusConfig(refractory_us=100_000, cortex_timeout_us=1_000_000),
    )
    stack = build_stack(cfg, MockQuadrotor(cfg.spec(), FOREST))
    attach_governor(stack, idle=lambda: True)
    writer = attach_hippocampus(stack, tmp_path)
    projector = GoalProjector(stack.spec.d_text, stack.spec.d_latent, hidden=32)
    with torch.no_grad():
        projector.fc2.bias.fill_(50.0)  # unreachable milestones: the mission stalls
    cortex = MockCortex(
        [(2.0, 0.0, 1.5, 0.0)],
        detour_primitive=1,
        n_rule_features=rule_feature_dim(stack.spec),
        min_free_index=stack.spec.d_state + 1,
        sidestep="always",  # the stall is an unreachable latent goal, not an obstacle
    )
    attach_cortex(stack, cortex, instruction="survey", projector=projector)
    summary = stack.lockstep().run(1_300)
    writer.close()
    assert summary.terminal and summary.interrupts == 2
    store = EpisodicStore(tmp_path, stack.spec)
    book = EpisodeBook(tmp_path / "episodes.jsonl")
    assert len(store) == writer.records and 0 < len(store) < summary.decisions
    assert len(book) == 1  # one stretch of trouble, from the stall to the terminal state
    episode = book.episodes[0]
    assert episode.causes == ("BLOCKED", "BLOCKED") and episode.epochs == (1, 2)
    assert episode.cortical and not episode.outcome  # the cortex answered, but nothing advanced
    assert episode.rule is not None and rule_from_json(episode.rule).cause is InterruptCause.BLOCKED
    records = store.read(episode.start, episode.stop)
    assert bool(((records["flags"] & int(StepFlags.EPISODE)) != 0).all())
    assert set(np.diff(records["t_us"]).tolist()) == {T_D}  # contiguous at the decision rate
    assert float(records["free_range_m"].max()) > 0.0 and set(records["k"].tolist()) <= {1, 2, 3}
    assert all(store.has_plan(k) for k in (1, 2, 3)) and store.plan(2) is not None
    expected = salience(
        SalienceWeights(),
        max_sigma_bar=episode.max_sigma_bar,
        cortical=True,
        shield_fraction=episode.shield_fraction,
    )
    assert episode.salience == pytest.approx(expected) and writer.pressure == pytest.approx(
        expected
    )
    assert stack.sleep_pressure.read() == pytest.approx(expected)
    routine = records = store.read(0, episode.start)
    assert routine.shape[0] > 0 and bool(((routine["flags"] & int(StepFlags.EPISODE)) == 0).all())
    # Sleep pressure reaches the governor; with a low threshold a docked platform is due.
    assert stack.governor is not None and not stack.ports.settings.read().consolidation_due
    writer.pressure = 80.0
    writer(0)
    stack.governor.step(0, stack.clock.now_us())
    assert stack.ports.settings.read().consolidation_due
    writer.reset_pressure()
    assert stack.sleep_pressure.read() == 0.0


# ===========================================================================
# Replay (Eq. 14) and windows
# ===========================================================================
def test_replay_distribution_eq14() -> None:
    s, age = np.array([0.0, 1.0, 2.0, 2.0]), np.array([0.0, 0.0, 0.0, 100.0])
    q = replay_distribution(s, age, eta=1.5, lambda_a=0.01)
    raw = np.exp(1.5 * s - 0.01 * age)
    assert np.allclose(q, raw / raw.sum()) and q.sum() == pytest.approx(1.0)
    assert q[2] > q[3] > q[1] > q[0]  # salient first, older later
    assert np.allclose(replay_distribution(s + 1e4, age, eta=1.5, lambda_a=0.01), q)  # no overflow
    rng = rng_for(14)
    counts = np.zeros(4)
    for _ in range(4_000):
        counts[draw_replay(q, 1, rng)[0]] += 1
    assert np.abs(counts / 4_000 - q).max() < 0.03
    assert draw_replay(q, 10, rng).tolist() == [0, 1, 2, 3]  # never more than there is
    with pytest.raises(ValueError):
        replay_distribution(np.array([]), np.array([]), eta=1.0, lambda_a=0.0)


def test_windows_rebuild_executed_chunks_from_records(spec: InterfaceSpec, tmp_path: Path) -> None:
    store = EpisodicStore(tmp_path, spec)
    for i in range(60):
        store.append(
            _record(
                spec, 1_000_000 + i * T_D, z=i / 64.0, a=(0.01 * i, 0.0, 0.0, 0.0), u=2, m=1, k=7
            )
        )
    for i in range(10):  # a second run after a gap
        store.append(_record(spec, 9_000_000 + i * T_D, z=5.0))
    assert contiguous_runs(store.read()["t_us"].astype(np.int64), 3 * T_D) == [(0, 60), (60, 70)]
    window = build_window(store, 0, 60, nu=5)
    assert window is not None and len(window) == 60 - 16  # the chunk horizon needs 16 later knots
    assert window.chunk.shape == (44, 16, 4) and window.index.tolist() == list(range(44))
    # Row j of A_t is the command executed at t + (j + 1) Delta.
    assert np.allclose(window.chunk[3, :, 0], 0.01 * (3 + 1 + np.arange(16)), atol=2e-4)
    assert np.allclose(window.a_bar[:, 0], 0.01 * np.arange(44), atol=2e-4)
    assert np.allclose(window.z_next[:, 0] - window.z[:, 0], 5 / 64.0)
    assert (
        window.features.shape == (44, rule_feature_dim(spec))
        and float(window.features[0, spec.d_state]) == 1.0
    )
    assert not window.z_goal.any()  # plan 7 was never stored: no context
    assert len(build_window(store, 0, 60, nu=5, stride=4) or ()) == 11
    assert build_window(store, 60, 70, nu=5) is None  # too short for one chunk
    half = window.take(slice(0, 10))
    assert len(Window.concatenate([half, half])) == 20


def test_segments_are_cut_at_surprise_and_flag_boundaries() -> None:
    surprise = np.array([0.1] * 20)
    surprise[7] = 0.9
    flags = np.zeros(20, dtype=np.uint16)
    flags[12] = int(StepFlags.SUBGOAL_SWITCH)
    flags[15] = int(StepFlags.SHIELD_ACTIVE)  # not a boundary
    # The spike at step 7 starts and stops there; the switch at step 12 is a boundary too.
    cuts = cut_segments(surprise, flags, threshold=0.5, min_length=1)
    assert cuts == [(0, 7), (7, 8), (8, 12), (12, 20)]
    assert cut_segments(surprise, flags, threshold=0.5, min_length=6) == [(0, 7), (12, 20)]
    assert cut_segments(surprise, flags, threshold=1.0, min_length=1) == [(0, 12), (12, 20)]
    surprise[7:12] = 0.9  # a stretch that is surprising throughout stays in one piece
    assert cut_segments(surprise, flags, threshold=0.5, min_length=1) == [(0, 7), (7, 12), (12, 20)]
    features = [
        np.array([0.0, 0.0]),
        np.array([0.1, 0.0]),
        np.array([5.0, 5.0]),
        np.array([0.05, 0.05]),
        np.array([5.1, 5.0]),
    ]
    assert cluster_segments(features, radius=0.5).tolist() == [0, 0, 1, 0, 1]
    assert cluster_segments([], radius=0.5).tolist() == []


# ===========================================================================
# Synthetic store: routine flight plus recoveries that share one manoeuvre
# ===========================================================================
def _swr_cfg(tiny_cfg: ModelConfig) -> ModelConfig:
    """Untrained models under K2: innovation targets make a weave surprising against routine
    flight even before training, which is what these tests of the SWR machinery need."""
    return dataclasses.replace(tiny_cfg, k2=True)


def _models(spec: InterfaceSpec, tiny_cfg: ModelConfig) -> SubcorticalModels:
    torch.manual_seed(5)
    models = SubcorticalModels(spec, _swr_cfg(tiny_cfg)).eval()
    models.codec.set_scale(torch.full((spec.d_action,), 0.5))  # innovation scale s_Delta (K2)
    with torch.no_grad():  # a trained selector is confident; an untrained one is nearly uniform
        models.selector.head.weight.mul_(40.0)
        models.selector.head.bias.mul_(40.0)
    return models


def _fill_store(
    store: EpisodicStore,
    spec: InterfaceSpec,
    *,
    episodes: int = 4,
    failed: int = 1,
    rule: dict[str, Any] | None = None,
) -> EpisodeBook:
    """Routine windows (steady commands, 6 m of free range) and recoveries that share one
    manoeuvre, a lateral weave of 1.2 m/s amplitude that begins where the free range has
    dropped below 1 m. Under innovation targets (K2) a steady command carries no novelty,
    whatever its size; a manoeuvre is new through how its commands change."""
    rng = rng_for(60)
    book = EpisodeBook(store.root / "episodes.jsonl")
    plan_latents = rng.standard_normal((2, spec.d_latent)).astype(np.float16)
    from brain_vpa.contracts import AllostaticEnvelope, GoalPacket

    store.save_plan(
        GoalPacket(
            k=1, ack=0, t_snap_us=0, z_snap=np.zeros(spec.d_latent, dtype=np.float16),
            c_text=rng.standard_normal(spec.d_text).astype(np.float16), z_goals=plan_latents,
            preconditions=tuple(SymbolicPrecondition.always(spec.d_state) for _ in range(2)),
            mask=np.ones(spec.n_primitives, dtype=np.bool_), dwell_timeouts_us=np.full(2, 10_000_000, dtype=np.int64),
            shield_param_index=0, envelope=AllostaticEnvelope(energy_budget_j=1e4, theta_max_c=85.0, v_ref_mps=2.0, time_budget_us=60_000_000),
            ttl_us=5_000_000, goal_features=np.zeros((2, 4), dtype=np.float32),
        )
    )  # fmt: skip
    t = 0
    z = rng.standard_normal(spec.d_latent) * 0.2

    obstacle_code = 1.0 * rng.standard_normal(spec.d_latent)  # what the encoder sees when boxed in

    def step(
        flags: StepFlags,
        command: Sequence[float],
        *,
        free: float,
        u: int,
        epoch: int,
        m: int = 1,
        boxed: bool = False,
    ) -> None:
        nonlocal t, z
        z = z + 0.002 * rng.standard_normal(spec.d_latent)
        seen = z + obstacle_code if boxed else z
        state = np.zeros(spec.d_state, dtype=np.float32)
        state[8] = 1.5
        store.append(StepRecord(
            t_us=t, z=seen.astype(np.float16), state=state, u=u, a_exe=np.array(command, dtype=np.float16),
            sigma_bar=0.05 if free > 2 else 0.2, flags=flags, m=m, epoch=epoch, k=1,
            free_range_m=np.full(spec.n_sectors, free, dtype=np.float16), retrace=True,
        ))  # fmt: skip
        t += T_D

    for block in range(6):  # routine windows of 40 decisions, as the reservoir stores them
        for _ in range(40):
            command = [0.8 + 0.02 * rng.standard_normal(), 0.02 * rng.standard_normal(), 0.0, 0.0]
            step(StepFlags.RESERVOIR, command, free=6.0, u=block % 2, epoch=0)
        t += 10_000_000
    for index in range(episodes + failed):
        good = index < episodes
        start = len(store)
        epoch = index + 1
        for i in range(44):
            flags = StepFlags.EPISODE
            if i == 0:
                flags |= StepFlags.INTERRUPT
            if i == 2:
                flags |= StepFlags.CORTICAL
            if i < 6:
                flags |= StepFlags.SHIELD_ACTIVE
            if good and i == 30:
                flags |= StepFlags.MILESTONE
            weave = 1.2 * math.sin(2.0 * math.pi * i / 14.0) + 0.02 * rng.standard_normal()
            command = [0.3, weave, 0.0, 0.0] if 2 <= i < 30 else [0.6, 0.0, 0.0, 0.0]
            step(
                flags,
                command,
                free=(0.6 if good else 1.6) if i < 6 else 3.0,  # failed ones began elsewhere
                u=0,
                epoch=epoch,
                m=1 if i < 30 else 2,
                boxed=i < 30,
            )
        book.add(Episode(
            episode_id=len(book), start=start, stop=len(store), t_start_us=t - 44 * T_D, t_end_us=t - T_D,
            causes=("BLOCKED",), epochs=(epoch,), cortical=True, outcome=good, max_sigma_bar=0.2,
            shield_fraction=6 / 44, salience=salience(SalienceWeights(), max_sigma_bar=0.2, cortical=True, shield_fraction=6 / 44),
            rule=rule if good else None,
        ))  # fmt: skip
        t += 10_000_000
    store.flush()
    return book


def _sidestep_rule(
    spec: InterfaceSpec,
    *,
    rule_id: str = "sidestep-when-boxed",
    high: float = 1.0,
    priority: int = 0,
    u: int = 1,
    xi: int = 1,
    cause: InterruptCause = InterruptCause.BLOCKED,
    steps: int = 1,
    timeout_us: int = 4_000_000,
    reentry: int = 0,
) -> RecoveryRule:
    guard = Guard(
        (
            SymbolicPrecondition.band(
                rule_feature_dim(spec),
                index=spec.d_state + 1,
                low=0.0,
                high=high,
                label="min_free_range_m",
            ),
        )
    )
    step = RuleStep(
        u=u,
        z_goal=np.zeros(spec.d_latent, dtype=np.float16),
        precondition=SymbolicPrecondition.always(spec.d_state),
        dwell_timeout_us=timeout_us,
    )
    return RecoveryRule(
        rule_id,
        cause,
        guard,
        (step,) * steps,
        shield_param_index=xi,
        priority=priority,
        max_reentry=reentry,
    )


# ===========================================================================
# Novelty (Eq. 15)
# ===========================================================================
def test_novelty_separates_new_manoeuvres_from_routine_flight(
    spec: InterfaceSpec, tiny_cfg: ModelConfig, tmp_path: Path
) -> None:
    store = EpisodicStore(tmp_path, spec)
    book = _fill_store(store, spec)
    models = _models(spec, tiny_cfg)
    routine = routine_window(store, nu=5, max_gap_us=200_000, limit=10_000, rng=rng_for(61))
    assert (
        routine is not None and len(routine) == 6 * (40 - 16) and set(routine.u.tolist()) == {0, 1}
    )
    assert (
        float(np.abs(routine.z_goal).max()) > 0 and float(np.abs(routine.c_text).max()) > 0
    )  # plan context
    generator = torch.Generator().manual_seed(0)
    baselines = routine_baselines(models, routine, n_mc=8, generator=generator)
    assert set(baselines) == set(range(6)) and baselines[4] == pytest.approx(
        (baselines[0] + baselines[1]) / 2
    )
    surprise = forward_surprise(models, routine)
    assert surprise.shape == (len(routine),) and bool((surprise > 0).all())
    # A routine stretch is explained by the primitive that produced it: novelty near zero.
    own = routine.take(np.flatnonzero(routine.u == 1))
    value, _ = novelty(models, own, baselines, n_mc=32, generator=generator)
    assert abs(value) < 0.1 * baselines[1]
    # The weave is explained by no primitive: its loss is well above every baseline.
    episode = book.episodes[0]
    window = build_window(store, episode.start, episode.stop, nu=5)
    assert window is not None
    sidestep = window.take(slice(2, 12))
    value, explained_by = novelty(models, sidestep, baselines, n_mc=8, generator=generator)
    assert (
        value > 0.4 * max(baselines.values()) and 0 <= explained_by < 6
    )  # several times the routine spread
    manual = min(
        float(flow_matching_loss(models, sidestep, u, n_mc=64, generator=generator).mean())
        - baselines[u]
        for u in range(6)
    )
    assert value == pytest.approx(manual, rel=0.2)  # the definition, recomputed with other draws


# ===========================================================================
# Proposition 2: non-interference of skill-gated consolidation
# ===========================================================================
@pytest.fixture
def installed(
    spec: InterfaceSpec, tiny_cfg: ModelConfig, tmp_path: Path
) -> tuple[SubcorticalModels, SubcorticalModels, Window, Window, Any]:
    store = EpisodicStore(tmp_path, spec)
    book = _fill_store(store, spec)
    models = _models(spec, tiny_cfg)
    routine = routine_window(store, nu=5, max_gap_us=200_000, limit=10_000, rng=rng_for(62))
    pieces = []
    for episode in book.episodes[:4]:
        window = build_window(store, episode.start, episode.stop, nu=5)
        assert window is not None
        pieces.append(window.take(slice(2, 12)))
    skill = Window.concatenate(pieces)
    assert routine is not None
    grown, report = install_primitive(
        models, skill, routine, InstallConfig(steps=150, batch=32, lr=5e-3)
    )
    return models, grown, skill, routine, report


def test_installation_is_bit_identical_for_old_primitives_P2(installed: Any) -> None:
    models, grown, skill, routine, report = installed
    assert report.token == 6 and grown.n_primitives == 7 and models.n_primitives == 6
    assert report.interference == 0.0  # measured inside the installer
    probe = Window.concatenate([skill, routine])
    assert (
        non_interference_gap(models, grown, probe) == 0.0
    )  # P_omega, v_theta, K-step chunks, logits
    with torch.no_grad():
        assert torch.equal(selector_logits(grown, probe)[:, :6], selector_logits(models, probe))
    for name, parameter in models.named_parameters():  # base weights were frozen, bit for bit
        assert torch.equal(parameter, dict(grown.named_parameters())[name]), name
    trained = new_skill_parameters(grown, 6)
    assert report.parameters == sum(p.numel() for p in trained) and all(
        p.requires_grad for p in grown.parameters()
    )
    assert any(float(p.detach().abs().max()) > 0 for p in trained[:-3:2])  # the B factors left zero
    # The capacity is used: the new primitive explains its own replay better than at the start.
    assert report.loss_last < 0.5 * report.loss_first


def test_recruitment_set_and_false_recruitment(installed: Any) -> None:
    models, grown, skill, routine, report = installed
    assert report.recruitment > 0.9 and report.false_recruitment < 0.05
    assert false_recruitment_rate(grown, 6, routine) == report.false_recruitment
    with torch.no_grad():
        probe = Window.concatenate([skill, routine])
        before, after = selector_logits(models, probe), selector_logits(grown, probe)
    recruited = after[:, 6] > before.max(dim=1).values
    changed = after.argmax(dim=1) != before.argmax(dim=1)
    assert torch.equal(changed, recruited)  # the choice changes only on R_k
    assert int(recruited.sum()) >= len(skill) * 0.9


def test_second_installation_leaves_the_first_skill_untouched(installed: Any) -> None:
    _, grown, skill, routine, _ = installed
    shifted = dataclasses.replace(skill, chunk=-skill.chunk)
    twice, report = install_primitive(grown, shifted, routine, InstallConfig(steps=5, batch=16))
    assert report.token == 7 and report.interference == 0.0
    probe = Window.concatenate([skill, routine])
    assert non_interference_gap(grown, twice, probe) == 0.0  # covers primitive 6 and its adapters


def test_non_interference_controls(installed: Any) -> None:
    models, grown, skill, routine, _ = installed
    probe = Window.concatenate([skill.take(slice(0, 16)), routine.take(slice(0, 16))])
    # Control 1: an update that is not gated by the token reaches old primitives.
    ungated = copy.deepcopy(grown)
    with torch.no_grad():
        layer = next(m for m in ungated.solver.modules() if hasattr(m, "lora_b") and len(m.lora_b))
        layer.base.weight += layer.lora_b["6"] @ layer.lora_d["6"]
    assert non_interference_gap(models, ungated, probe) > 1e-6
    # Control 2: touching one frozen base weight is detected.
    nudged = copy.deepcopy(grown)
    with torch.no_grad():
        nudged.predictor.heads[0].fc1.base.weight[0, 0] += 1e-3
    assert non_interference_gap(models, nudged, probe) > 0.0
    # Control 3: changing an old logit is detected.
    relabelled = copy.deepcopy(grown)
    with torch.no_grad():
        relabelled.selector.head.bias[2] += 0.5
    assert non_interference_gap(models, relabelled, probe) == pytest.approx(0.5, abs=1e-5)
    with pytest.raises(ValueError, match="not a consolidated skill"):
        new_skill_parameters(models, 3)


# ===========================================================================
# Rule checks V1-V5
# ===========================================================================
def _examples(
    spec: InterfaceSpec, *, boxed: int = 6, free: int = 40
) -> tuple[np.ndarray, np.ndarray]:
    width = rule_feature_dim(spec)
    positives = np.zeros((boxed, width), dtype=np.float32)
    positives[:, spec.d_state] = 1.0
    positives[:, spec.d_state + 1] = 0.6
    positives[:, spec.d_state + 3 :] = 0.6
    negatives = np.zeros((free, width), dtype=np.float32)
    negatives[:, spec.d_state] = 1.0
    negatives[:, spec.d_state + 1] = 6.0
    negatives[:, spec.d_state + 3 :] = 6.0
    return positives, negatives


def test_a_sound_rule_passes_all_five_checks(spec: InterfaceSpec) -> None:
    positives, negatives = _examples(spec)
    rule = _sidestep_rule(spec)
    verdict = verify_rule(
        rule, [], spec=spec, n_primitives=6, positives=positives, negatives=negatives
    )
    assert verdict.admitted and [c.name for c in verdict.checks] == ["V1", "V2", "V3", "V4", "V5"]
    assert "recall 1.00 on 6 tagged, precision 1.00" in verdict.checks[4].detail
    assert "terminates within 4000000 us" in verdict.checks[2].detail
    again = rule_from_json(rule_to_json(rule))  # the registry stores rules as JSON
    assert (
        again.rule_id == rule.rule_id
        and again.guard.holds(positives[0])
        and not again.guard.holds(negatives[0])
    )
    assert verify_rule(
        again, [], spec=spec, n_primitives=6, positives=positives, negatives=negatives
    ).admitted


def test_v1_rejects_ill_typed_rules_and_dead_guards(spec: InterfaceSpec) -> None:
    positives, negatives = _examples(spec)
    kwargs: dict[str, Any] = {
        "spec": spec,
        "n_primitives": 6,
        "positives": positives,
        "negatives": negatives,
    }
    unknown = verify_rule(_sidestep_rule(spec, u=6), [], **kwargs)
    assert unknown.failed()[0] == "V1" and "only 6 are installed" in unknown.checks[0].detail
    assert verify_rule(
        _sidestep_rule(spec, u=6), [], **{**kwargs, "n_primitives": 7}
    ).admitted  # once installed
    width = rule_feature_dim(spec)
    # min_free_range >= 2 together with free_range[0] <= 1 contradicts min <= every sector.
    a = np.zeros((2, width), dtype=np.float32)
    a[0, spec.d_state + 1], a[1, spec.d_state + 3] = -1.0, 1.0
    dead_guard = Guard((SymbolicPrecondition(a=a, b=np.array([-2.0, 1.0], dtype=np.float32)),))
    assert not guard_satisfiable(spec, dead_guard) and guard_satisfiable(
        spec, _sidestep_rule(spec).guard
    )
    dead = dataclasses.replace(_sidestep_rule(spec), guard=dead_guard)
    assert "cannot be satisfied" in verify_rule(dead, [], **kwargs).checks[0].detail
    duplicate = verify_rule(_sidestep_rule(spec), [_sidestep_rule(spec, priority=5)], **kwargs)
    assert "already in use" in duplicate.checks[0].detail
    narrow = dataclasses.replace(
        _sidestep_rule(spec), guard=Guard((SymbolicPrecondition.always(5),))
    )
    assert verify_rule(narrow, [], **kwargs).failed() == ("V1", "V2", "V5")


def test_v2_determinism_is_decided_by_the_smt_solver(spec: InterfaceSpec) -> None:
    positives, negatives = _examples(spec)
    kwargs: dict[str, Any] = {
        "spec": spec,
        "n_primitives": 6,
        "positives": positives,
        "negatives": negatives,
    }
    tight = _sidestep_rule(spec, rule_id="tight", high=1.0)
    wide = _sidestep_rule(spec, rule_id="wide", high=2.0)
    overlap, witness = guards_overlap(spec, tight.guard, wide.guard)
    assert overlap and witness is not None
    point = witness.astype(np.float32)
    assert tight.guard.holds(point) and wide.guard.holds(point)  # the solver's witness is real
    clash = verify_rule(wide, [tight], **kwargs)
    assert (
        clash.failed() == ("V2",)
        and "overlaps ['tight'] at equal priority" in clash.checks[1].detail
    )
    assert verify_rule(
        dataclasses.replace(wide, priority=1), [tight], **kwargs
    ).admitted  # strictly ordered
    assert verify_rule(
        dataclasses.replace(wide, cause=InterruptCause.DWELL), [tight], **kwargs
    ).admitted
    # Disjoint only because of what the features mean: sector 0 below 0.5 m forces the minimum
    # below 0.5 m, which excludes "minimum at least 1 m". Z3 proves it from the domain facts.
    width = rule_feature_dim(spec)
    near = Guard((SymbolicPrecondition.band(width, index=spec.d_state + 3, low=0.0, high=0.5),))
    open_space = Guard(
        (SymbolicPrecondition.band(width, index=spec.d_state + 1, low=1.0, high=50.0),)
    )
    assert guards_overlap(spec, near, open_space) == (False, None)
    far_rule = dataclasses.replace(wide, guard=open_space, rule_id="open")
    near_rule = dataclasses.replace(tight, guard=near, rule_id="near")
    assert verify_rule(near_rule, [far_rule], **kwargs).checks[1].passed
    two_clauses = Guard((*near.clauses, *open_space.clauses))  # a disjunction overlaps both
    assert (
        guards_overlap(spec, two_clauses, near)[0]
        and guards_overlap(spec, two_clauses, open_space)[0]
    )


def test_v3_v4_v5_termination_shield_set_and_replay_statistics(spec: InterfaceSpec) -> None:
    positives, negatives = _examples(spec)
    kwargs: dict[str, Any] = {
        "spec": spec,
        "n_primitives": 6,
        "positives": positives,
        "negatives": negatives,
    }
    assert verify_rule(_sidestep_rule(spec, steps=9), [], **kwargs).failed() == ("V3",)
    assert verify_rule(_sidestep_rule(spec, timeout_us=61_000_000), [], **kwargs).failed() == (
        "V3",
    )
    assert verify_rule(_sidestep_rule(spec, reentry=3), [], **kwargs).failed() == ("V3",)
    bounded = verify_rule(_sidestep_rule(spec, steps=2, reentry=2), [], **kwargs)
    assert bounded.admitted and "terminates within 24000000 us" in bounded.checks[2].detail
    assert verify_rule(_sidestep_rule(spec, xi=4), [], **kwargs).failed() == ("V4",)  # |Xi| = 4
    assert verify_rule(_sidestep_rule(spec, xi=3), [], **kwargs).admitted
    blind = verify_rule(
        _sidestep_rule(spec, high=0.5), [], **kwargs
    )  # never fires on the tagged episodes
    assert blind.failed() == ("V5",) and "recall 0.00" in blind.checks[4].detail
    trigger_happy = verify_rule(
        _sidestep_rule(spec, high=10.0), [], **kwargs
    )  # fires on routine flight too
    assert trigger_happy.failed() == ("V5",) and "precision 0.13" in trigger_happy.checks[4].detail
    nothing_tagged = verify_rule(_sidestep_rule(spec), [], **{**kwargs, "positives": positives[:0]})
    assert nothing_tagged.failed() == ("V5",)
    lenient = RuleVerifierConfig(min_recall=0.0, min_precision=0.1)
    assert verify_rule(_sidestep_rule(spec, high=10.0), [], cfg=lenient, **kwargs).admitted


# ===========================================================================
# Promotion gate and registry
# ===========================================================================
def _result(
    successes: int, n: int = 8, *, shield: float = 0.05, recruit: float = 0.0, wake: float = 1.0
) -> SuiteResult:
    return SuiteResult(np.arange(n) < successes, shield, recruit, wake)


def test_non_inferiority_bound() -> None:
    base = np.array([1, 1, 1, 0, 1, 1, 0, 1], dtype=bool)
    cand = np.array([1, 1, 1, 1, 1, 1, 0, 1], dtype=bool)
    diff = cand.astype(float) - base.astype(float)
    expected = diff.mean() - 1.6448536269514722 * diff.std(ddof=1) / math.sqrt(8)
    assert non_inferiority_bound(base, cand, alpha=0.05) == pytest.approx(expected)
    assert non_inferiority_bound(base, base, alpha=0.05) == 0.0  # identical paired arms
    unpaired = non_inferiority_bound(base, np.ones(20, dtype=bool), alpha=0.05)
    assert unpaired == pytest.approx(0.25 - 1.6448536269514722 * math.sqrt(0.75 * 0.25 / 8))
    assert (
        non_inferiority_bound(np.ones(1, dtype=bool), np.ones(1, dtype=bool), alpha=0.05)
        == -math.inf
    )


def test_promotion_needs_all_three_criteria() -> None:
    base, hard = _result(6), _result(2, wake=1.0)
    good = decide(base, _result(6), hard, _result(5, wake=0.25))
    assert good.promoted and good.non_inferior and good.rates_ok and good.wake_rate_falls
    worse = decide(base, _result(3), hard, _result(5, wake=0.25))  # (a) fails
    assert not worse.promoted and not worse.non_inferior and worse.ni_bound < -0.05
    recruits = decide(base, _result(6, recruit=0.02), hard, _result(5, wake=0.25))  # (b)
    assert not recruits.promoted and not recruits.rates_ok
    shielded = decide(base, _result(6, shield=0.08), hard, _result(5, wake=0.25))  # (b)
    assert not shielded.promoted and not shielded.rates_ok
    no_gain = decide(base, _result(6), hard, _result(5, wake=1.0))  # (c)
    assert (
        not no_gain.promoted and not no_gain.wake_rate_falls and "(c) wake rate" in no_gain.detail
    )
    tolerant = PromotionConfig(rate_tolerance=0.05)
    assert decide(base, _result(6, shield=0.08), hard, _result(5, wake=0.25), tolerant).promoted


def test_registry_versions_growth_cap_and_rollback(
    spec: InterfaceSpec, tiny_cfg: ModelConfig, tmp_path: Path
) -> None:
    registry = Registry(tmp_path, max_new_primitives=1)
    assert registry.current is None and registry.versions() == []
    with pytest.raises(FileNotFoundError):
        registry.manifest()
    base = _models(spec, tiny_cfg)
    assert registry.commit(base, [], notes={"origin": "factory"}) == 0
    grown = copy.deepcopy(base)
    token = grown.add_primitive()
    with torch.no_grad():
        for parameter in new_skill_parameters(grown, token):
            parameter.normal_()
    rule = _sidestep_rule(spec, u=token)
    assert registry.commit(grown, [rule], skills={token: "sidestep"}) == 1
    assert registry.versions() == [0, 1] and registry.current == 1
    info = registry.manifest()
    assert (info.parent, info.n_primitives, info.n_base, info.skills, info.rule_ids) == (
        0,
        7,
        6,
        {6: "sidestep"},
        ("sidestep-when-boxed",),
    )
    restored = SubcorticalModels(spec, _swr_cfg(tiny_cfg))
    assert registry.load_into(restored).version == 1 and restored.n_primitives == 7
    for name, parameter in grown.named_parameters():
        assert torch.equal(parameter, dict(restored.named_parameters())[name]), name
    loaded = registry.rules()
    assert len(loaded) == 1 and loaded[0].steps[0].u == 6 and loaded[0].shield_param_index == 1
    two_more = copy.deepcopy(grown)
    two_more.add_primitive()
    two_more.add_primitive()
    with pytest.raises(ValueError, match="the cap is 1"):
        registry.commit(two_more, [rule])  # G3: vocabulary growth per cycle is capped
    with pytest.raises(ValueError, match="smaller vocabulary"):
        registry.commit(base, [])
    with pytest.raises(ValueError, match="unique"):
        registry.commit(grown, [rule, rule])
    (tmp_path / "v0002.staging").mkdir()  # a cycle that crashed while writing
    assert registry.versions() == [0, 1] and registry.current == 1
    assert registry.rollback() == 0 and registry.current == 0  # back to the parent
    fresh = SubcorticalModels(spec, _swr_cfg(tiny_cfg))
    assert registry.load_into(fresh).n_primitives == 6 and registry.rules() == []
    assert registry.rollback(1) == 1 and registry.manifest().skills == {6: "sidestep"}
    with pytest.raises(ValueError):
        registry.rollback(9)


# ===========================================================================
# Algorithm 2, end to end
# ===========================================================================
class _ScriptedSuite:
    """Stands in for simulated missions: the candidate is recognised by its vocabulary."""

    def __init__(self, *, candidate_success: int = 6, candidate_wake: float = 0.25) -> None:
        self.calls: list[tuple[int, int, bool, tuple[int, ...]]] = []
        self._success = candidate_success
        self._wake = candidate_wake

    def run(
        self,
        models: SubcorticalModels,
        rules: Sequence[RecoveryRule],
        *,
        seeds: Sequence[int],
        anomalies: bool,
    ) -> SuiteResult:
        self.calls.append((models.n_primitives, len(rules), anomalies, tuple(seeds)))
        candidate = models.n_primitives > 6 or len(rules) > 0
        if anomalies:
            return _result(5 if candidate else 2, len(seeds), wake=self._wake if candidate else 1.0)
        return _result(self._success if candidate else 6, len(seeds))


def _cycle_config() -> ConsolidationConfig:
    return ConsolidationConfig(
        surprise_quantile=1.0, min_segment=6, n_min=3, n_mc=4, cluster_radius=2.0,
        install=InstallConfig(steps=120, batch=32, lr=5e-3), max_false_recruitment=0.05,
    )  # fmt: skip


def test_consolidation_cycle_installs_a_skill_admits_a_rule_and_commits(
    spec: InterfaceSpec, tiny_cfg: ModelConfig, tmp_path: Path
) -> None:
    store = EpisodicStore(tmp_path / "store", spec)
    book = _fill_store(store, spec, rule=rule_to_json(_sidestep_rule(spec)))
    models = _models(spec, tiny_cfg)
    reference = copy.deepcopy(models)
    registry = Registry(tmp_path / "registry")
    suite = _ScriptedSuite()
    unloaded: list[bool] = []
    plan = consolidation_memory_plan(
        ORIN_NANO_SUPER_8GB,
        fast_loop_params=18.13e6,
        adapter_params=251_296,
        replay_latents=len(store),
        record_bytes=store.dtype.itemsize,
    )
    report = consolidate(
        store,
        book,
        models,
        registry,
        suite,
        _cycle_config(),
        unload_cortex=lambda: unloaded.append(True),
        memory_plan=plan,
    )
    assert unloaded == [True] and report.reason == "committed registry version 1"
    assert (
        report.episodes_replayed == 5 and report.novel_segments >= 4 and max(report.clusters) >= 4
    )
    install = report.installs[0]
    assert len(report.installs) == 1 and install.token == 6 and install.interference == 0.0
    assert install.loss_last < install.loss_first and report.shadow["false_recruitment"][6] <= 0.05
    assert [v.admitted for v in report.verdicts] == [True] + [
        False
    ] * 3  # one rule, proposed four times
    assert (
        "already in use" in report.verdicts[1].checks[0].detail
    )  # the same id again: V1 rejects it
    assert report.decision is not None and report.decision.promoted
    assert [c[:3] for c in suite.calls] == [
        (6, 0, False),
        (7, 1, False),
        (6, 0, True),
        (7, 1, True),
    ]
    for name, parameter in reference.named_parameters():
        assert torch.equal(
            parameter, dict(models.named_parameters())[name]
        )  # the input models were not touched
    # The registry holds the factory models as version 0 and the candidate as version 1.
    assert registry.versions() == [0, 1] and registry.current == 1
    info = registry.manifest()
    assert info.n_primitives == 7 and info.rule_ids == ("sidestep-when-boxed",) and 6 in info.skills
    promoted = SubcorticalModels(spec, _swr_cfg(tiny_cfg))
    registry.load_into(promoted)
    routine = routine_window(store, nu=5, max_gap_us=200_000, limit=10_000, rng=rng_for(63))
    assert (
        routine is not None and non_interference_gap(models, promoted, routine) == 0.0
    )  # Proposition 2 on disk
    # Episodes that were used are marked; their salience now includes the novelty term.
    reread = EpisodeBook(tmp_path / "store" / "episodes.jsonl")
    assert [e.consolidated for e in reread.episodes] == [True, True, True, True, False]
    assert reread.episodes[0].salience > book.episodes[4].salience
    second = consolidate(store, reread, promoted, registry, suite, _cycle_config())
    assert second.committed_version is None and second.reason in ("no candidate", "no new episodes")
    assert registry.current == 1


def test_candidates_that_fail_the_gate_are_discarded_and_episodes_kept(
    spec: InterfaceSpec, tiny_cfg: ModelConfig, tmp_path: Path
) -> None:
    store = EpisodicStore(tmp_path / "store", spec)
    book = _fill_store(store, spec, rule=rule_to_json(_sidestep_rule(spec)))
    models = _models(spec, tiny_cfg)
    registry = Registry(tmp_path / "registry")
    regress = consolidate(
        store, book, models, registry, _ScriptedSuite(candidate_success=2), _cycle_config()
    )
    assert (
        regress.committed_version is None
        and regress.decision is not None
        and not regress.decision.non_inferior
    )
    assert "discarded" in regress.reason and len(regress.installs) == 1
    assert registry.versions() == [0] and registry.current == 0  # only the factory models
    assert not any(
        e.consolidated for e in EpisodeBook(tmp_path / "store" / "episodes.jsonl").episodes
    )
    no_gain = consolidate(
        store, book, models, registry, _ScriptedSuite(candidate_wake=1.0), _cycle_config()
    )
    assert (
        no_gain.committed_version is None
        and no_gain.decision is not None
        and not no_gain.decision.wake_rate_falls
    )
    tight = ORIN_NANO_SUPER_8GB
    plan = consolidation_memory_plan(
        tight,
        fast_loop_params=18.13e6,
        adapter_params=251_296,
        replay_latents=20_000_000,
        record_bytes=600,
    )
    with pytest.raises(MemoryError):
        consolidate(
            store, book, models, registry, _ScriptedSuite(), _cycle_config(), memory_plan=plan
        )


def test_cycle_without_candidates_or_rehearsal_changes_nothing(
    spec: InterfaceSpec, tiny_cfg: ModelConfig, tmp_path: Path
) -> None:
    models = _models(spec, tiny_cfg)
    registry = Registry(tmp_path / "registry")
    suite = _ScriptedSuite()
    empty_store = EpisodicStore(tmp_path / "empty", spec)
    report = consolidate(
        empty_store, EpisodeBook(tmp_path / "empty" / "episodes.jsonl"), models, registry, suite
    )
    assert report.reason == "no new episodes" and registry.versions() == [0]
    store = EpisodicStore(tmp_path / "store", spec)
    book = _fill_store(
        store, spec, episodes=1, failed=2
    )  # one success: no cluster reaches n_min, no rule
    quiet = consolidate(store, book, models, registry, suite, _cycle_config())
    assert quiet.reason == "no candidate" and quiet.installs == () and quiet.decision is None
    assert suite.calls == [] and registry.current == 0  # no canary was flown for nothing
    assert SALIENT_FLAGS & StepFlags.EPISODE
