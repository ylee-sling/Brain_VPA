# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Imagery and goal latents (Milestone 13), phase 2.

* F5 ``P_down`` reads a waypoint-aware code (instruction, snapshot latent, the milestone
  waypoint's goal feature at the snapshot pose), is trained offline on G1's triples
  (instruction, current latent, later milestone latent) from recorded poses, resumes, and
  travels with the models into Stage 2 and the runtime. Training rebuilds the goal route the
  composer uses at run time, including milestones planned from an earlier snapshot.
* F6 The support scale of ``P_down``'s goals is split conformal over run-time goals of
  held-out episodes against a bank of other episodes; evaluations report the fallback rate.
* F7 Stage 2 trains the selector on the goal the frozen ``P_down`` composes at run time.
* F8 ``tau`` (Lemma 1, outside the tolerance ball) and ``kappa_stale`` (Eq. 37) are
  calibrated on held-out flights, with the certified false-pass level and the arrival power.
* F9 Gate modes and goal routes: geometric, latent and combined gates; the projected goal or
  the simulator's oracle (the encoded view at the waypoint).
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
import yaml

from brain_vpa.app import run_eval
from brain_vpa.association.composer import GoalComposer
from brain_vpa.association.projectors import (
    GoalProjector,
    LatentSupport,
    goal_projector_from_payload,
    goal_projector_payload,
    on_the_bus,
)
from brain_vpa.config import StackConfig
from brain_vpa.contracts import InterfaceSpec
from brain_vpa.contracts.buses import within_latent_staleness
from brain_vpa.contracts.packets import AllostaticEnvelope
from brain_vpa.contracts.rules import MilestoneSpec, PlanRequest, PlanResponse
from brain_vpa.contracts.world import Pose
from brain_vpa.cortex.text import HashTextEncoder
from brain_vpa.embodiments.quadrotor import QuadrotorEmbodiment, planar_goal_features
from brain_vpa.eval.dagger import BOOTSTRAP_RUNTIME, BOOTSTRAP_STACK, hindsight_milestones
from brain_vpa.eval.expert import ExpertConfig, PrivilegedExpert
from brain_vpa.eval.missions import (
    MissionConfig,
    fly,
    mission_stack,
    mock_plant,
    scene_goal_oracle,
    seeded_models,
)
from brain_vpa.eval.probe import MixingConfig, PerturbationConfig
from brain_vpa.eval.recorder import RunRecorder
from brain_vpa.eval.registry import ARMS, RuntimeOptions, apply_overrides
from brain_vpa.eval.report import build_report, to_markdown
from brain_vpa.eval.runner import EvalConfig, EvalResult, episode_metrics
from brain_vpa.eval.scenarios import ScenarioConfig, make_scenario
from brain_vpa.eval.wake import (
    WakeCalibration,
    debounced_minima,
    gate_threshold,
    stale_threshold,
    write_wake_calibration,
)
from brain_vpa.models import ModelConfig, SubcorticalModels
from brain_vpa.numerics import KnnScore
from brain_vpa.training import train_pdown, train_stage1_jepa, train_stage2_flow
from brain_vpa.training.calibrate import calibrate_goal_support, unrelated_staleness
from brain_vpa.training.common import OptimConfig, PdownConfig, Stage2Config
from brain_vpa.training.data import Episode, EpisodeSet, synthetic_episode
from brain_vpa.training.loader import MemorySource, StepBatches

REPO = Path(__file__).resolve().parents[1]
ARM = "A1.surprise"
GOAL = [9, 10, 11, 12]
CLEAR = 1_000_003
#: Two milestones: A is reached (closest approach 0.2 m), B is not (2 m off the track).
WAYPOINT_A = (4.0, 0.0, 1.5, 0.0)
WAYPOINT_B = (8.0, 2.0, 1.5, 0.5)
#: One packet planned at this frame holds both milestones.
SNAPSHOT = 5


def _route_episode(spec: InterfaceSpec, seed: int = 0, length: int = 40) -> Episode:
    """A synthetic episode with a recorded goal route: the vehicle flies along +x at 0.2 m per
    decision; milestone A until frame 19, B after; one packet planned at frame
    :data:`SNAPSHOT` covers both, so B's snapshot precedes its segment."""
    base = synthetic_episode(spec, length, np.random.default_rng(seed))
    t = np.arange(length, dtype=np.float64)
    pose = np.column_stack([0.2 * t, np.zeros(length), np.full(length, 1.5), 0.1 * np.sin(t)])
    waypoint = np.array([WAYPOINT_A if i < 20 else WAYPOINT_B for i in range(length)])
    state = base.state.copy()
    state[:, GOAL] = planar_goal_features(pose, waypoint)
    snapshot = np.where(np.arange(length) < SNAPSHOT, np.arange(length), SNAPSHOT)
    return dataclasses.replace(
        base,
        state=state,
        milestone=hindsight_milestones(pose, waypoint),
        snapshot=snapshot.astype(np.int64),
        pose=pose.astype(np.float32),
        waypoint=waypoint.astype(np.float32),
    )


# ===========================================================================
# F5. The waypoint-aware code, the goal route, and P_down's training
# ===========================================================================
def test_planar_goal_features_are_the_runtime_goal_feature(spec: InterfaceSpec) -> None:
    rng = np.random.default_rng(0)
    pose = rng.uniform(-20.0, 20.0, (500, 4))
    waypoint = rng.uniform(-20.0, 20.0, (500, 4))
    waypoint[::9] = np.nan  # no waypoint
    embodiment = QuadrotorEmbodiment(spec)
    expected = np.stack(
        [
            embodiment.goal_feature(
                Pose(p[:3].copy(), float(p[3])), None if np.isnan(w).any() else w
            )
            for p, w in zip(pose, waypoint, strict=True)
        ]
    )
    found = planar_goal_features(pose, waypoint)
    assert found.dtype == np.float32
    np.testing.assert_array_equal(found, expected)
    assert not found[::9].any()
    with pytest.raises(ValueError, match="N, 4"):
        planar_goal_features(pose[:, :3], waypoint[:, :3])


def test_goal_projector_reads_the_goal_feature_and_round_trips(spec: InterfaceSpec) -> None:
    torch.manual_seed(0)
    projector = GoalProjector(spec.d_text, spec.d_latent, hidden=32, d_goal=4).eval()
    c, z = torch.randn(3, spec.d_text), torch.randn(3, spec.d_latent)
    goal_a, goal_b = torch.randn(3, 4), torch.randn(3, 4)
    # Zero-initialised output layer: an untrained projector proposes the snapshot itself.
    torch.testing.assert_close(projector(c, z, goal_a), z, rtol=0.0, atol=0.0)
    with torch.no_grad():
        projector.fc2.weight.normal_()
    assert not torch.allclose(projector(c, z, goal_a), projector(c, z, goal_b))
    restored = goal_projector_from_payload(goal_projector_payload(projector)).eval()
    assert torch.equal(restored(c, z, goal_a), projector(c, z, goal_a))
    payload = goal_projector_payload(projector)
    payload["d_goal"] = 3  # the state no longer fits the declared code
    with pytest.raises(RuntimeError):
        goal_projector_from_payload(payload)


def test_models_carry_p_down_outside_their_state(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    models = SubcorticalModels(spec, tiny_cfg)
    count = sum(p.numel() for p in models.parameters())
    assert models.goal_projector is None and "p_down" not in models.checkpoint()
    projector = GoalProjector(spec.d_text, spec.d_latent, hidden=16, d_goal=4)
    with torch.no_grad():
        projector.fc2.weight.normal_()
    models.goal_projector = projector
    assert sum(p.numel() for p in models.parameters()) == count  # not a submodule
    assert not any(k.startswith("goal") or "p_down" in k for k in models.state_dict())
    payload = models.checkpoint()
    restored = SubcorticalModels(spec, tiny_cfg)
    restored.load_checkpoint(payload)
    assert restored.goal_projector is not None
    c, z, g = torch.randn(2, spec.d_text), torch.randn(2, spec.d_latent), torch.randn(2, 4)
    assert torch.equal(restored.goal_projector.eval()(c, z, g), projector.eval()(c, z, g))
    restored.load_checkpoint({k: v for k, v in payload.items() if k != "p_down"})
    assert restored.goal_projector is None
    with pytest.raises(ValueError):
        models.goal_projector = GoalProjector(spec.d_text, spec.d_latent + 1, d_goal=4)


def test_training_rebuilds_the_route_the_composer_uses(spec: InterfaceSpec) -> None:
    episode = _route_episode(spec)
    steps = np.array([10, 25, 39])
    snaps, features = episode.route_goals(steps, goal_idx=GOAL, goal_features=planar_goal_features)
    assert snaps.tolist() == [SNAPSHOT] * 3
    # The composer at the packet's snapshot, with the plan's two milestones.
    composer = GoalComposer(
        spec,
        GoalProjector(spec.d_text, spec.d_latent, hidden=16, d_goal=4),
        goal_feature=QuadrotorEmbodiment(spec).goal_feature,
    )
    pose = episode.pose[SNAPSHOT].astype(np.float64)
    request = PlanRequest(
        instruction="fly",
        epoch=0,
        t_us=0,
        z_snap=np.zeros(spec.d_latent, dtype=np.float16),
        pose=Pose(pose[:3].copy(), float(pose[3])),
    )
    response = PlanResponse(
        milestones=tuple(
            MilestoneSpec(description=name, waypoint=w, dwell_timeout_us=1_000_000)
            for name, w in (("A", WAYPOINT_A), ("B", WAYPOINT_B))
        ),
        envelope=AllostaticEnvelope(
            energy_budget_j=1.0e4, theta_max_c=85.0, v_ref_mps=2.0, time_budget_us=60_000_000
        ),
        ttl_us=5_000_000,
    )
    planned = composer.goal_features(response, request)
    np.testing.assert_array_equal(features[0], planned[0])  # milestone A
    np.testing.assert_array_equal(features[1], planned[1])  # B, planned before its segment
    np.testing.assert_array_equal(features[2], planned[1])
    # Negative control: the goal slots of S at the snapshot point at A, not at B.
    assert not np.allclose(episode.state[SNAPSHOT, GOAL], planned[1], atol=1e-3)
    # Without poses (or the function), the route starts each segment afresh, where S's goal
    # slots hold the feature exactly (shards from before the snapshot record).
    snaps, features = episode.route_goals(steps, goal_idx=GOAL)
    assert snaps.tolist() == [0, 20, 20]
    np.testing.assert_array_equal(features, episode.state[snaps][:, GOAL])


def test_old_shards_read_their_pose_extras(tmp_path: Path, spec: InterfaceSpec) -> None:
    episode = _route_episode(spec)
    arrays = {
        name: getattr(episode, name)
        for name in ("views", "state", "action", "u", "c_text", "milestone", "snapshot")
    }
    path = tmp_path / "old.npz"
    np.savez(path, **arrays, x_pose=episode.pose, x_waypoint=episode.waypoint)
    loaded = Episode.load(path)
    assert loaded.pose is not None and loaded.waypoint is not None
    np.testing.assert_array_equal(loaded.pose, episode.pose)
    np.testing.assert_array_equal(loaded.waypoint, episode.waypoint)
    episode.save(tmp_path / "new.npz")
    with np.load(tmp_path / "new.npz") as z:
        assert {"pose", "waypoint", "snapshot"} <= set(z.files)
    with pytest.raises(ValueError, match="pose"):
        dataclasses.replace(episode, pose=episode.pose[:, :3]).check(spec)


def test_later_goal_triples_reach_later_milestones(spec: InterfaceSpec) -> None:
    episode = _route_episode(spec)
    data = EpisodeSet([episode], spec, nu=5, goal_features=planar_goal_features)
    picks = np.arange(len(data))
    batch = data.batch(picks, later_rng=np.random.default_rng(3))
    again = data.batch(picks, later_rng=np.random.default_rng(3))
    assert batch.goal_later is not None and again.goal_later is not None
    assert torch.equal(batch.goal_later, again.goal_later)  # seeded
    target = {
        w: int(episode.milestone[0 if w == WAYPOINT_A else 30]) for w in (WAYPOINT_A, WAYPOINT_B)
    }
    later = 0
    for t in picks.tolist():
        options = {
            w: planar_goal_features(episode.pose[t][None], np.array([w], dtype=np.float32))[0]
            for w in (WAYPOINT_A, WAYPOINT_B)
            if t < 20 or w == WAYPOINT_B  # t' >= t: a milestone behind is never drawn
        }
        (chosen,) = [
            w for w, g in options.items() if np.array_equal(batch.goal_later[t].numpy(), g)
        ]
        assert batch.views_later is not None and batch.state_later is not None
        assert torch.equal(
            batch.views_later[t], torch.from_numpy(episode.views[target[chosen]]).float() / 255.0
        )
        assert torch.equal(batch.state_later[t], torch.from_numpy(episode.state[target[chosen]]))
        later += int(t < 20 and chosen == WAYPOINT_B)
    assert later > 0  # snapshots in A's segment are paired with B too
    # Without poses: the current milestone and the goal slots of S.
    plain = EpisodeSet([episode], spec, nu=5).batch(picks, later_rng=np.random.default_rng(3))
    assert plain.goal_later is not None and plain.views_later is not None
    torch.testing.assert_close(plain.goal_later, torch.from_numpy(episode.state[picks][:, GOAL]))
    assert torch.equal(plain.views_later, data.batch(picks).views_goal)


def test_p_down_trains_only_on_reached_milestones(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    episode = _route_episode(spec, length=60)
    data = EpisodeSet([episode], spec, nu=5, goal_features=planar_goal_features)
    cfg = PdownConfig(model=tiny_cfg, optim=OptimConfig(batch_size=8, max_steps=2), hidden=16)
    trainer = train_pdown.PdownTrainer(spec, cfg, torch.device("cpu"), None)
    # Decisions on B's segment: their only later milestone is B, which was never reached.
    unreached = data.batch(np.arange(22, 30), later_rng=np.random.default_rng(0))
    terms = trainer.losses(unreached)
    assert not bool(terms.reached.any()) and float(terms.losses["pdown"]) == 0.0
    reached = data.batch(np.arange(0, 8), later_rng=np.random.default_rng(1))
    terms = trainer.losses(reached)
    assert bool(terms.reached.any())  # A was reached within 0.5 m
    before = [p.detach().clone() for p in trainer.models.parameters()]
    trainer.step(reached)
    assert all(torch.equal(a, b) for a, b in zip(before, trainer.models.parameters(), strict=True))
    with pytest.raises(ValueError, match="later_goal"):
        trainer.losses(data.batch(np.arange(4)))


def _write_route_data(root: Path, spec: InterfaceSpec) -> Path:
    root.mkdir()
    for i in range(3):
        _route_episode(spec, seed=i).save(root / f"route-{i}.npz")
    return root


def test_p_down_cli_resumes_and_travels_into_stage2(tmp_path: Path, spec: InterfaceSpec) -> None:
    data = _write_route_data(tmp_path / "data", spec)
    common = ["--tiny", "--data", str(data), "--batch-size", "8"]
    assert train_stage1_jepa.main([*common, "--max-steps", "1", "--out", str(tmp_path / "s1")]) == 0
    pd = tmp_path / "pd"
    stage1 = str(tmp_path / "s1" / "models.pt")
    assert (
        train_pdown.main([*common, "--stage1", stage1, "--max-steps", "2", "--out", str(pd)]) == 0
    )
    assert (
        train_pdown.main([*common, "--max-steps", "3", "--resume", "auto", "--out", str(pd)]) == 0
    )
    lines = [json.loads(x) for x in (pd / "train.jsonl").read_text().splitlines() if x.strip()]
    assert any(r.get("event") == "resume" and r.get("at_step") == 2 for r in lines)
    payload = torch.load(pd / "models.pt", weights_only=True)
    assert "p_down" in payload
    s2 = tmp_path / "s2"
    assert (
        train_stage2_flow.main(
            [*common, "--stage1", str(pd / "models.pt"), "--max-steps", "1", "--out", str(s2)]
        )
        == 0
    )
    carried = torch.load(s2 / "models.pt", weights_only=True)["p_down"]
    for key, value in payload["p_down"]["state"].items():
        assert torch.equal(carried["state"][key], value)  # frozen in Stage 2
    # Negative control: asking for the P_down goal without a P_down is refused.
    no_pdown = tmp_path / "s1.yaml"
    no_pdown.write_text(yaml.safe_dump({"goal_source": "pdown"}))
    with pytest.raises(SystemExit, match="P_down"):
        train_stage2_flow.main(
            [
                *common,
                "--config",
                str(no_pdown),
                "--stage1",
                stage1,
                "--max-steps",
                "1",
                "--out",
                str(tmp_path / "s2x"),
            ]
        )


# ===========================================================================
# F6. The support scale of P_down's goals and the fallback rate
# ===========================================================================
def _models_with_pdown(
    spec: InterfaceSpec, tiny_cfg: ModelConfig, seed: int = 0
) -> SubcorticalModels:
    torch.manual_seed(seed)
    models = SubcorticalModels(spec, tiny_cfg).eval()
    projector = GoalProjector(spec.d_text, spec.d_latent, hidden=16, d_goal=4)
    with torch.no_grad():
        projector.fc2.weight.normal_(std=0.01)
    models.goal_projector = projector
    return models


def test_support_scale_is_split_conformal_over_run_time_goals(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    models = _models_with_pdown(spec, tiny_cfg)
    episodes = [_route_episode(spec, seed=i, length=32) for i in range(4)]
    eps = 0.2
    result = calibrate_goal_support(
        models,
        episodes,
        k=2,
        eps=eps,
        bank_frames=48,
        goals=40,
        seed=1,
        goal_features=planar_goal_features,
    )
    n = int(result.statistics.shape[0])
    rank = math.ceil((n + 1) * (1.0 - eps))
    assert result.rank == rank and result.level == pytest.approx(1.0 - rank / (n + 1))
    assert result.level <= eps
    assert result.scale >= float(np.sort(result.statistics)[rank - 1])
    assert result.admitted == pytest.approx(float(np.mean(result.statistics <= result.scale)))
    assert result.admitted >= rank / n
    assert result.bank_episodes + result.calibration_episodes == 4
    # Every goal of one calibration episode is a run-time goal of a decision with a milestone.
    assert n <= 2 * 32
    with pytest.raises(ValueError, match="two held-out episodes"):
        calibrate_goal_support(models, episodes[:1], k=2, eps=eps, bank_frames=8, goals=4)
    models.goal_projector = None
    with pytest.raises(ValueError, match="P_down"):
        calibrate_goal_support(models, episodes, k=2, eps=eps, bank_frames=48, goals=40)


def _mission(
    tiny_cfg: ModelConfig,
    options: RuntimeOptions,
    *,
    support: LatentSupport | None = None,
    overrides: dict[str, Any] | None = None,
    duration_s: float = 8.0,
) -> Any:
    cfg = apply_overrides(StackConfig(model=tiny_cfg), {**BOOTSTRAP_STACK, **(overrides or {})})
    spec = cfg.spec()
    scenario = make_scenario(CLEAR, ScenarioConfig())
    plant = mock_plant(spec, scenario, ScenarioConfig().altitude_m)
    stack = mission_stack(
        cfg,
        plant,
        scenario,
        models=seeded_models(spec, cfg),
        options=options,
        text=HashTextEncoder(spec.d_text),
        support=support,
    )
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
        ARM, scenario, log, result, stack, min_clearance_m=plant.min_clearance_m, cfg=EvalConfig()
    )
    return log, metrics, stack


def test_flights_record_goal_routes_and_report_the_fallback_rate(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    options = dataclasses.replace(RuntimeOptions(), **BOOTSTRAP_RUNTIME, goal_support="retrieval")
    bank = np.random.default_rng(0).standard_normal((16, spec.d_latent)) * 50.0
    nothing = LatentSupport(KnnScore(bank, k=2, scale=1e-9))  # admits no projected goal
    log, metrics, stack = _mission(tiny_cfg, options, support=nothing)
    d = log.decisions
    active = d.goal_t_snap_us >= 0
    assert active.any() and np.isfinite(d.goal_distance[active]).all()
    assert np.isnan(d.goal_distance[~active]).all()
    assert (d.goal_t_snap_us[active] <= d.t_us[active]).all()  # never in the future
    assert metrics.goals_composed == stack.cortex.service.stats.composed > 0
    assert metrics.goals_retrieved == metrics.goals_composed  # 100 % fallback
    assert metrics.goal_scores.shape == metrics.goal_offsets.shape and metrics.goal_scores.size
    assert metrics.goal_segments.shape == metrics.goal_scores.shape
    assert metrics.goal_segments[0] == 0 and (np.diff(metrics.goal_segments) >= 0).all()
    assert metrics.stale_checks.size > 0
    everything = LatentSupport(KnnScore(bank, k=2, scale=1e9))
    _, admitted, _ = _mission(tiny_cfg, options, support=everything)
    assert admitted.goals_composed > 0 and admitted.goals_retrieved == 0
    report = build_report_for({"A1.admitted": admitted, "A1.refused": metrics})
    assert report["arms"]["A1.refused"]["goals"]["fallback_rate"] == 1.0
    assert report["arms"]["A1.admitted"]["goals"]["fallback_rate"] == 0.0
    markdown = to_markdown(report)
    assert "## Goal latents" in markdown and "| A1.refused | " in markdown


def build_report_for(metrics: dict[str, Any]) -> dict[str, Any]:
    """A report of single-episode arms, all named after the flown arm's registry entry."""
    result = EvalResult(
        config=EvalConfig(arms=tuple(metrics)),
        arms=tuple(dataclasses.replace(ARMS[ARM], arm_id=name) for name in metrics),
        seeds=(CLEAR,),
        episodes={name: [m] for name, m in metrics.items()},
        stack={name: {} for name in metrics},
    )
    return build_report(result)


# ===========================================================================
# F7. Stage 2 on the run-time goal of the frozen P_down
# ===========================================================================
def test_stage2_selector_sees_the_p_down_goal(spec: InterfaceSpec, tiny_cfg: ModelConfig) -> None:
    episode = _route_episode(spec)
    data = EpisodeSet([episode], spec, nu=5, goal_features=planar_goal_features)
    cfg = Stage2Config(model=tiny_cfg, optim=OptimConfig(batch_size=8, max_steps=2))
    trainer = train_stage2_flow.Stage2Trainer(spec, cfg, torch.device("cpu"))
    assert trainer.select_goal_source() == "milestone"  # no P_down: the milestone frame
    batch = data.batch(np.arange(8), goal_route=True)
    torch.testing.assert_close(
        trainer._goal_latent(batch), trainer.models.encode(batch.views_goal)[0]
    )
    projector = GoalProjector(spec.d_text, spec.d_latent, hidden=16, d_goal=4)
    with torch.no_grad():
        projector.fc2.weight.normal_(std=0.1)
    trainer.models.goal_projector = projector
    assert trainer.select_goal_source() == "pdown" and trainer.goal_route
    assert not any(p.requires_grad for p in projector.parameters())
    with torch.no_grad():
        z_snap = trainer.models.encode(batch.views_snap)[0]
        expected = on_the_bus(
            projector(batch.c_text, on_the_bus(z_snap, spec), batch.goal_snap), spec
        )
        torch.testing.assert_close(trainer._goal_latent(batch), expected, rtol=0.0, atol=0.0)
    frozen = [p.detach().clone() for p in projector.parameters()]
    trainer.step(batch)
    assert all(torch.equal(a, b) for a, b in zip(frozen, projector.parameters(), strict=True))
    with pytest.raises(ValueError, match="goal_route"):
        trainer._goal_latent(data.batch(np.arange(8)))
    with pytest.raises(ValueError, match="P_down"):
        train_stage2_flow.Stage2Trainer(
            spec, dataclasses.replace(cfg, goal_source="pdown"), torch.device("cpu")
        )


def test_loader_threads_the_route_through_workers(spec: InterfaceSpec) -> None:
    episodes = [_route_episode(spec, seed=i) for i in range(2)]
    source = MemorySource(episodes, ["a", "b"])
    batches = StepBatches(
        source,
        spec,
        nu=5,
        batch_size=6,
        seed=4,
        stream=0,
        goal_route=True,
        later_goal=True,
        goal_features=planar_goal_features,
    )
    first, second = batches[3], batches[3]
    assert first.goal_snap is not None and first.goal_later is not None
    assert second.goal_snap is not None and second.goal_later is not None
    assert torch.equal(first.goal_snap, second.goal_snap)
    assert torch.equal(first.goal_later, second.goal_later)
    import pickle

    clone = pickle.loads(pickle.dumps(batches))
    assert torch.equal(clone[3].goal_later, first.goal_later)  # type: ignore[arg-type]


# ===========================================================================
# F8. tau and kappa_stale from held-out flights
# ===========================================================================
def test_tau_is_lemma1_outside_the_tolerance_ball() -> None:
    rng = np.random.default_rng(0)

    def draws(n: int) -> tuple[np.ndarray, np.ndarray]:
        offsets = np.concatenate([rng.uniform(1.01, 6.0, n), rng.uniform(0.0, 0.5, n // 4)])
        scores = np.concatenate(
            [np.abs(rng.normal(2.0, 0.6, n)), np.abs(rng.normal(0.6, 0.2, n // 4))]
        )
        return scores, offsets

    scores, offsets = draws(2000)
    gate = gate_threshold(scores, offsets, eps=0.05)
    outside = np.sort(scores[offsets > 1.0])
    k = math.floor(0.05 * (outside.size + 1))
    assert gate.tau == outside[k - 1] and gate.k == k and gate.n == outside.size
    assert gate.level == pytest.approx(k / (outside.size + 1)) and gate.level <= 0.05
    arrival = scores[offsets <= 0.5]
    assert gate.arrival_power == pytest.approx(float(np.mean(arrival < gate.tau)))
    assert gate.arrivals == arrival.size and gate.arrival_power > 0.9
    # Lemma 1 is marginal over the calibration set: over many calibration sets of 60
    # decisions outside the ball, a fresh one passes the latent term at most k/(n+1) of the time.
    trials = rng.normal(2.0, 0.6, (2000, 61))
    passes = [
        float(row[60]) < float(gate_threshold(row[:60], np.full(60, 2.0), eps=0.05).tau or 0.0)
        for row in trials
    ]
    assert float(np.mean(passes)) <= 3 / 61 + 0.015
    # The ball radius matters: counting arrivals as "outside" lowers tau (negative control).
    assert gate_threshold(scores, offsets, eps=0.05, tolerance_m=0.4, arrival_m=0.4).tau < gate.tau
    few = gate_threshold(scores[:10], np.full(10, 2.0), eps=0.05)
    assert few.tau is None and "fewer than" in few.warnings[0] and math.isnan(few.arrival_power)
    zeros = gate_threshold(np.zeros(100), np.full(100, 2.0), eps=0.05)
    assert zeros.tau is None and "zero" in zeros.warnings[0]
    assert json.loads(json.dumps(few.summary()))["level"] is None  # no NaN in JSON


def _approach(rng: np.random.Generator, n_dw: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """One milestone segment: the vehicle closes from 6 m to the waypoint, and the latent
    distance to the goal shrinks with it, with noise correlated along the approach."""
    offsets = np.linspace(6.0, 0.0, 61)
    noise = np.convolve(rng.normal(0.0, 0.6, 61 + 4), np.ones(5) / 5.0, mode="valid")
    return 2.0 + 2.0 * offsets + noise, offsets


def _fires_outside(scores: np.ndarray, offsets: np.ndarray, tau: float, n_dw: int = 3) -> bool:
    """The FSM's debounced latent term passes at a decision farther than 1 m."""
    held = 0
    for score, offset in zip(scores, offsets, strict=True):
        held = held + 1 if score < tau else 0
        if held >= n_dw:
            return bool(offset > 1.0)
    return False


def test_tau_certifies_debounced_false_passes_per_segment() -> None:
    rng = np.random.default_rng(5)
    segments = [_approach(rng) for _ in range(199)]
    scores = np.concatenate([a for a, _ in segments])
    offsets = np.concatenate([b for _, b in segments])
    ids = np.repeat(np.arange(199), 61)
    gate = gate_threshold(scores, offsets, segments=ids, n_dw=3, eps=0.05)
    assert gate.segments == 199 and gate.segment_k == 10 and gate.n_dw == 3
    assert gate.segment_level == pytest.approx(10 / 200)
    assert gate.tau is not None and gate.tau_segment is not None and gate.tau_decision is not None
    assert gate.tau == min(gate.tau_segment, gate.tau_decision) == gate.tau_segment
    # Every approach crosses the per-decision threshold before 1 m: debounced, it fires
    # outside the ball in most segments (negative control). The segment threshold does not.
    fresh = [_approach(rng) for _ in range(400)]
    per_decision = np.mean([_fires_outside(a, b, gate.tau_decision) for a, b in fresh])
    per_segment = np.mean([_fires_outside(a, b, gate.tau) for a, b in fresh])
    assert per_decision > 0.5
    assert per_segment <= 0.05 + 0.03
    assert gate.decision_pass_rate < 0.05  # the stricter tau passes fewer decisions too
    assert gate.arrival_segments == 199 and 0.0 < gate.segment_arrival_power <= 1.0
    summary = json.loads(json.dumps(gate.summary()))
    assert summary["segment_level"] == pytest.approx(0.05) and summary["n_dw"] == 3
    few = gate_threshold(scores[:610], offsets[:610], segments=ids[:610], n_dw=3, eps=0.05)
    assert few.tau is not None and few.tau_segment is None  # 10 segments certify nothing
    assert any("milestone segments" in w for w in few.warnings)


def test_debounced_minima_follow_the_fsm() -> None:
    scores = np.array([5.0, 1.0, 1.0, 1.0, 5.0, 0.5, 0.4, 0.3, 9.0, 0.1])
    segments = np.array([0] * 8 + [1, 1])
    every = np.ones(10, dtype=bool)
    assert debounced_minima(scores, every, segments, 3).tolist() == [0.5, math.inf]
    # A window counts only if it ends where the flag holds (outside the ball): the last
    # window of segment 0 ends inside, so its 0.5 does not count.
    ends = np.array([True] * 7 + [False, False, True])
    assert debounced_minima(scores, ends, segments, 3).tolist() == [1.0, math.inf]
    assert debounced_minima(scores, ends, segments, 1).tolist() == [0.4, 0.1]
    with pytest.raises(ValueError, match="n_dw"):
        debounced_minima(scores, ends, segments, 0)


def test_kappa_stale_is_held_against_unrelated_places(
    tmp_path: Path, spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    models = SubcorticalModels(spec, tiny_cfg).eval()
    episodes = [_route_episode(spec, seed=i, length=24) for i in range(3)]
    unrelated = unrelated_staleness(models, episodes, pairs=64, seed=0)
    assert unrelated.shape == (64,) and (unrelated >= 0.0).all()
    assert np.array_equal(unrelated, unrelated_staleness(models, episodes, pairs=64, seed=0))
    with pytest.raises(ValueError, match="two"):
        unrelated_staleness(models, episodes[:1])
    reference = {"pairs": 64, "unrelated_quantiles": {"0.01": 0.6, "0.05": 0.8, "0.5": 1.0}}
    loose = stale_threshold(np.linspace(0.0, 0.9, 100), alpha=0.05, kappa_before=0.5)
    held = loose.against(reference)
    assert held.unrelated["0.05"] == 0.8 and any("another world" in w for w in held.warnings)
    tight = stale_threshold(np.linspace(0.0, 0.3, 100), alpha=0.05, kappa_before=0.5)
    assert not tight.against(reference).warnings  # negative control: well below
    root = tmp_path / "cal"
    root.mkdir()
    (root / "calibration.yaml").write_text(yaml.safe_dump({"bus": {"kappa_stale": 0.5}}))
    (root / "summary.json").write_text(json.dumps({"stale_reference": reference}))
    write_wake_calibration(root, dataclasses.replace(_wake(1.0, 0.25), stale=loose))
    block = json.loads((root / "summary.json").read_text())["stale"]
    assert block["unrelated"]["0.05"] == 0.8 and any(
        "another world" in w for w in block["warnings"]
    )
    # Reported, not written: Eq. (37) keeps the stack's value.
    assert block["admits_unrelated"] and not block["written"]
    assert yaml.safe_load((root / "calibration.yaml").read_text())["bus"]["kappa_stale"] == 0.5
    write_wake_calibration(
        root, dataclasses.replace(_wake(1.0, 0.25), stale=loose), force_kappa_stale=True
    )
    assert loose.kappa is not None
    forced = yaml.safe_load((root / "calibration.yaml").read_text())["bus"]["kappa_stale"]
    assert forced == pytest.approx(loose.kappa)
    assert json.loads((root / "summary.json").read_text())["stale"]["written"]


def test_kappa_stale_bounds_refusals_and_admits_its_order_statistic() -> None:
    rng = np.random.default_rng(1)
    draws = rng.exponential(0.1, 400)
    stale = stale_threshold(draws, alpha=0.05, kappa_before=0.5)
    rank = math.ceil(401 * 0.95)
    order = float(np.sort(draws)[rank - 1])
    assert stale.rank == rank and stale.kappa is not None
    assert stale.kappa == pytest.approx(order, rel=1e-8) and stale.kappa >= order
    assert stale.level == pytest.approx(1.0 - rank / 401) and stale.level <= 0.05
    # Marginal over the calibration set: a fresh packet of an exchangeable flight is refused
    # at most 1 - rank/(n+1) of the time (60 draws: rank 58, level 0.049).
    trials = rng.exponential(0.1, (2000, 61))
    refused = [
        float(row[60]) > float(stale_threshold(row[:60], alpha=0.05, kappa_before=0.5).kappa or 0.0)
        for row in trials
    ]
    assert float(np.mean(refused)) <= 3 / 61 + 0.015
    # The D-bus admits a plan exactly at the order statistic (squares compared, no sqrt).
    d, scale = 32, 0.7
    z_snap = np.zeros(d, dtype=np.float16)
    z_now = np.zeros(d, dtype=np.float16)
    z_now[0] = np.float16(order * math.sqrt(2.0 * d) * scale)
    exact = float(z_now[0]) / (math.sqrt(2.0 * d) * scale)  # what the bus measures
    at_order = stale_threshold(
        np.append(np.sort(draws)[: rank - 1], [exact] * (400 - rank + 1)),
        alpha=0.05,
        kappa_before=0.5,
    )
    assert at_order.kappa is not None
    assert within_latent_staleness(z_now, z_snap, scale, at_order.kappa)
    assert not within_latent_staleness(z_now, z_snap, scale, exact * (1.0 - 1e-6))
    few = stale_threshold(draws[:5], alpha=0.05, kappa_before=0.5)
    assert few.kappa is None and "no threshold written" in few.warnings[0]
    assert stale_threshold([], alpha=0.05, kappa_before=0.5).kappa is None


def _wake(gate_tau: float | None, kappa: float | None) -> WakeCalibration:
    scores = np.linspace(0.2, 3.0, 200)
    offsets = np.where(np.arange(200) < 40, 0.2, 2.0)
    gate = gate_threshold(scores, offsets, eps=0.05)
    if gate_tau is None:
        gate = dataclasses.replace(gate, tau=None)
    stale = stale_threshold(np.linspace(0.0, 0.3, 100), alpha=0.05, kappa_before=0.5)
    if kappa is None:
        stale = dataclasses.replace(stale, kappa=None)
    return WakeCalibration(
        theta0=1.5,
        statistics=np.linspace(0.0, 1.0, 20),
        seeds=tuple(range(20)),
        alpha=0.05,
        rank=20,
        level=1 / 21,
        theta0_before=2.0,
        flights_waking_before=0,
        flights_waking=0,
        gate=gate,
        stale=stale,
    )


def test_flight_calibration_writes_tau_and_kappa_and_keeps_the_rest(tmp_path: Path) -> None:
    root = tmp_path / "cal"
    root.mkdir()
    original = {"attenuation": {"sigma_lo": 1.0}, "fast": {"gate_threshold": 0.9, "sustain": 3}}
    (root / "calibration.yaml").write_text(yaml.safe_dump(original))
    (root / "summary.json").write_text(json.dumps({"renderer": 2, "support": {"scale": 1.0}}))
    wake = _wake(1.0, 0.25)
    write_wake_calibration(root, wake)
    data = yaml.safe_load((root / "calibration.yaml").read_text())
    assert wake.gate is not None and wake.stale is not None
    assert data["fast"] == {"gate_threshold": wake.gate.tau, "sustain": 3}
    assert data["bus"]["kappa_stale"] == wake.stale.kappa and data["attenuation"]["sigma_lo"] == 1.0
    summary = json.loads(
        (root / "summary.json").read_text(),
        parse_constant=lambda name: pytest.fail(f"{name} in summary.json"),
    )
    assert summary["gate"]["tau_before"] == 0.9 and summary["gate"]["tau"] == wake.gate.tau
    assert (
        summary["stale"]["kappa_stale"] == wake.stale.kappa and summary["support"]["scale"] == 1.0
    )
    assert summary["wake"]["theta0"] == 1.5 and summary["renderer"] == 2
    # Nothing certified: the calibration keeps its tau and kappa_stale.
    write_wake_calibration(root, _wake(None, None))
    kept = yaml.safe_load((root / "calibration.yaml").read_text())
    assert (
        kept["fast"]["gate_threshold"] == wake.gate.tau
        and kept["bus"]["kappa_stale"] == wake.stale.kappa
    )


# ===========================================================================
# F9. Gate modes and the oracle goal route
# ===========================================================================
def test_gate_options_map_onto_the_stack_and_the_runtime() -> None:
    parser = run_eval._parser()

    def resolved(*argv: str) -> EvalConfig:
        return run_eval.apply_shared_options(EvalConfig(), parser.parse_args(["--out", "x", *argv]))

    geometric = resolved("--gate", "geometric")
    assert (
        geometric.stack_overrides["fast.gate_threshold"] == BOOTSTRAP_STACK["fast.gate_threshold"]
    )
    assert geometric.runtime["preconditions"] is True
    assert resolved("--bootstrap").stack_overrides == geometric.stack_overrides
    latent = resolved("--gate", "latent", "--goal", "oracle", "--goal-support", "retrieval")
    assert (
        "fast.gate_threshold" not in latent.stack_overrides
        and "preconditions" not in latent.runtime
    )
    assert latent.runtime["goal"] == "oracle" and latent.runtime["goal_support"] == "retrieval"
    combined = resolved("--gate", "combined", "--combined-radius-m", "0.8")
    assert "fast.gate_threshold" not in combined.stack_overrides
    assert (
        combined.runtime["preconditions"] is True
        and combined.runtime["precondition_radius_m"] == 0.8
    )
    with pytest.raises(SystemExit, match="contradicts"):
        resolved("--gate", "latent", "--bootstrap")
    with pytest.raises(SystemExit, match="positive"):
        resolved("--gate", "combined", "--combined-radius-m", "0")
    with pytest.raises(ValueError, match="goal source"):
        RuntimeOptions(goal="imagined")


def test_oracle_goal_is_the_encoded_view_at_the_waypoint(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    cfg = StackConfig(model=tiny_cfg)
    scenario = make_scenario(CLEAR, ScenarioConfig())
    plant = mock_plant(spec, scenario, ScenarioConfig().altitude_m)
    models = seeded_models(spec, cfg)
    oracle = scene_goal_oracle(models, plant, scenario)
    waypoint = np.asarray(scenario.waypoints[-1], dtype=np.float64)
    request = PlanRequest(instruction="fly", epoch=0, t_us=0, z_snap=np.zeros(spec.d_latent))
    latent = oracle(
        request, MilestoneSpec(description="B", waypoint=tuple(waypoint), dwell_timeout_us=1)
    )
    plant.position = waypoint[:3].copy()
    plant.yaw = float(waypoint[3])
    views = plant.observe(0).views  # what the vehicle sees on arrival
    with torch.no_grad():
        expected = models.encode(torch.from_numpy(views)[None].float())[0][0].double().numpy()
    np.testing.assert_array_equal(latent, expected)
    with pytest.raises(ValueError, match="waypoint"):
        oracle(request, MilestoneSpec(description="?", waypoint=None, dwell_timeout_us=1))
    with pytest.raises(ValueError, match="mock plant"):
        scene_goal_oracle(models, object(), scenario)  # type: ignore[arg-type]


def test_oracle_route_composes_without_projection_or_support(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    options = dataclasses.replace(
        RuntimeOptions(), **BOOTSTRAP_RUNTIME, goal="oracle", goal_support="retrieval"
    )
    bank = np.random.default_rng(0).standard_normal((16, spec.d_latent)) * 50.0
    nothing = LatentSupport(KnnScore(bank, k=2, scale=1e-9))
    log, metrics, _ = _mission(tiny_cfg, options, support=nothing, duration_s=6.0)
    assert metrics.goals_composed > 0 and metrics.goals_retrieved == 0  # no support test
    d = log.decisions
    assert np.isfinite(d.goal_distance[d.goal_t_snap_us >= 0]).all()
