# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 15, phase D: what limits ``P_down`` (``brain_vpa.eval.pdown_study``).

Seeded tests with controls: the nested subsets, the attitude reading, the triples and metrics
against the trainer's own validation on the same batches (predictions matched to the wrong
samples do not agree), ridge regression and nearest neighbours on maps whose answer is known
(and on noise, where they must not find one), the oracle attitude lowering the ceiling only where
the milestone latent depends on it, D8 at each boundary, and the whole study on a tiny run-5
layout: it trains each size once, collapses sizes past the data, resumes without retraining,
and trains from scratch when the Stage 1 checkpoint carries a ``P_down``."""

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
from conftest import rng_for

from brain_vpa.association.projectors import GoalProjector, on_the_bus
from brain_vpa.config import from_mapping, load_yaml
from brain_vpa.contracts import InterfaceSpec
from brain_vpa.eval import camera_study as cs
from brain_vpa.eval import pdown_study as pd
from brain_vpa.eval.scenarios import ScenarioConfig, make_scenario
from brain_vpa.models import TINY_MODEL, SubcorticalModels
from brain_vpa.training.common import PdownConfig, resolve_goal_features, save_models
from brain_vpa.training.data import write_synthetic_dataset
from brain_vpa.training.loader import VALIDATION_STREAM, CachedSource, StepBatches
from brain_vpa.training.shards import ShardCache
from brain_vpa.training.train_pdown import PdownTrainer

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "train_pdown.yaml"
CPU = torch.device("cpu")


def _cfg(**top: Any) -> PdownConfig:
    """The repository's ``train_pdown.yaml`` with tiny models and ``top`` overrides."""
    data: dict[str, Any] = load_yaml(CONFIG)
    data["model"] = {**dict(data["model"]), **TINY_MODEL}
    data["loader"] = {**dict(data["loader"]), "num_workers": 0}
    for key, value in top.items():
        data[key] = {**dict(data.get(key, {})), **value} if isinstance(value, dict) else value
    cfg: PdownConfig = from_mapping(PdownConfig, data)
    return cfg


def _stage1(path: Path, spec: InterfaceSpec, cfg: PdownConfig, *, p_down: bool = False) -> Path:
    torch.manual_seed(11)
    models = SubcorticalModels(spec, cfg.model)
    if p_down:
        models.goal_projector = GoalProjector(
            spec.d_text, spec.d_latent, cfg.hidden, d_goal=spec.d_goal_feature
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    save_models(models, path)
    return path


def _source(root: Path, spec: InterfaceSpec, *, n: int, length: int, seed: int) -> CachedSource:
    write_synthetic_dataset(root / "episodes", spec, n_episodes=n, length=length, seed=seed)
    cache = ShardCache(root / "cache")
    cache.sync(root / "episodes", spec)
    return CachedSource(cache)


# -- the pure parts --------------------------------------------------------------------------------
def test_nested_subsets_are_prefixes_of_one_seeded_order() -> None:
    """Every size is a prefix of the next, the order is the seed's, a size past the data takes
    all of it (sizes past it collapse), and another seed draws another order (control)."""
    names = [f"ep-{i:03d}" for i in range(20)]
    subsets = pd.nested_subsets(names, (3, 8, 5), seed=0)
    assert list(subsets) == [3, 5, 8]
    assert subsets[3] == subsets[5][:3] == subsets[8][:3]
    assert subsets[5] == subsets[8][:5]
    assert len(set(subsets[8])) == 8 and set(subsets[8]) <= set(names)
    assert pd.nested_subsets(names, (3, 8, 5), seed=0) == subsets
    assert pd.nested_subsets(names, (8,), seed=1)[8] != subsets[8]  # control: another seed
    past = pd.nested_subsets(names, (10, 30, 40), seed=0)
    assert list(past) == [10, 20]
    assert sorted(past[20]) == sorted(names) and past[10] == past[20][:10]
    assert pd.nested_subsets([], (5,), seed=0) == {}


def test_attitude_is_phase_0s_reading() -> None:
    """Nose-up pitch and roll of the oracle input are phase 0's (``camera_study``'s) for random
    attitudes, round-trip their quaternions, and a zero row reads level."""
    rng = rng_for(1531)
    angles = np.column_stack(
        [rng.uniform(-math.pi, math.pi, 64), rng.uniform(-30, 30, 64), rng.uniform(-30, 30, 64)]
    )
    q = np.stack([cs.quat_from_euler(*row) for row in angles])
    q *= rng.uniform(0.5, 2.0, (64, 1))  # unnormalised rows read the same
    pitch, roll = pd._attitude_deg(q)
    for i in range(64):
        _, nose_up, rolled = cs.euler_from_quat(q[i])
        assert pitch[i] == pytest.approx(nose_up, abs=1e-9)
        assert roll[i] == pytest.approx(rolled, abs=1e-9)
    np.testing.assert_allclose(pitch, angles[:, 1], atol=1e-9)
    np.testing.assert_allclose(roll, angles[:, 2], atol=1e-9)
    level_pitch, level_roll = pd._attitude_deg(np.zeros((1, 4)))
    assert level_pitch[0] == 0.0 and level_roll[0] == 0.0


def test_triples_score_as_the_trainer_validates(tmp_path: Path, spec: InterfaceSpec) -> None:
    """On the trainer's own batches the triples, scored by :func:`pdown_metrics`, give the
    trainer's validation of a ``P_down`` moved off its initialisation (every metric and the share
    reached); the snapshot itself scores 1 and the milestone latent 0; the same predictions
    matched to the wrong samples do not agree (control)."""
    cfg = _cfg(optim={"batch_size": 8}, reach_m=1.5)
    trainer = PdownTrainer(spec, cfg, CPU, _stage1(tmp_path / "stage1.pt", spec, cfg))
    source = _source(tmp_path / "val", spec, n=4, length=48, seed=3)
    batches = StepBatches(
        source,
        spec,
        nu=cfg.model.nu,
        batch_size=cfg.optim.batch_size,
        seed=cfg.optim.seed,
        stream=VALIDATION_STREAM,
        later_goal=True,
        goal_features=resolve_goal_features(cfg.embodiment),
    )
    trainer.step(batches[100])
    generator = torch.Generator().manual_seed(1530)
    with torch.no_grad():  # off the snapshot it proposes at initialisation
        for parameter in trainer.projector.parameters():
            parameter.add_(0.2 * torch.randn(parameter.shape, generator=generator))
    expected = trainer.validate(batches[k] for k in range(6))
    t = pd.draw_triples(trainer.models, batches, 6, reach_m=cfg.reach_m, device=CPU)
    assert len(t) == 48 and 0 < int(t.reached.sum()) < 48
    trainer.projector.eval()
    with torch.no_grad():
        predicted = trainer.projector(
            torch.from_numpy(t.c_text), torch.from_numpy(t.z_bus), torch.from_numpy(t.goal)
        ).numpy()
    got = pd.pdown_metrics(predicted, t)
    for key in ("pdown", "rel_err", "m3_err"):
        assert got[key] == pytest.approx(expected[key], rel=1e-4), key
    assert int(got["samples"] or 0) / len(t) == pytest.approx(expected["reached"])
    assert abs(expected["rel_err"] - 1.0) > 0.05
    assert pd.pdown_metrics(t.z_bus, t)["rel_err"] == pytest.approx(1.0, abs=5e-3)
    assert pd.pdown_metrics(t.z_m, t)["rel_err"] == 0.0
    wrong = predicted[np.roll(np.arange(len(t)), 1)]
    assert abs(float(pd.pdown_metrics(wrong, t)["rel_err"] or 0.0) - expected["rel_err"]) > 1e-2
    none = t.select(np.zeros(len(t), dtype=np.bool_))
    assert pd.pdown_metrics(np.zeros((0, t.z.shape[1])), none)["rel_err"] is None


def test_ridge_recovers_a_linear_map_and_not_noise() -> None:
    """Fitted on a noisy linear map, ridge predicts held-out rows to the noise; on targets drawn
    apart from the inputs it predicts no better than their mean (control); the penalty shrinks."""
    rng = rng_for(1532)
    x = rng.standard_normal((600, 6))
    w = rng.standard_normal((6, 3))
    y = x @ w + 2.0 + 0.01 * rng.standard_normal((600, 3))
    fit, held = slice(0, 500), slice(500, 600)
    predict = pd.ridge_fit(x[fit], y[fit], 1e-6)
    assert float(np.sqrt(np.mean((predict(x[held]) - y[held]) ** 2))) < 0.02
    noise = rng.standard_normal((600, 3))
    guess = pd.ridge_fit(x[fit], noise[fit], 1e-6)(x[held])
    baseline = float(np.mean((noise[held] - noise[fit].mean(axis=0)) ** 2))
    assert float(np.mean((guess - noise[held]) ** 2)) > 0.95 * baseline
    shrunk = pd.ridge_fit(x[fit], y[fit], 1e3)(x[held])
    assert float(np.std(shrunk)) < 0.1 * float(np.std(y[held]))


def test_neighbours_are_the_nearest_rows() -> None:
    """``knn_predict`` is the brute-force mean over the ``k`` nearest rows, across chunk
    boundaries; ``k`` past the rows takes them all; a training row is its own nearest."""
    rng = rng_for(1533)
    x = rng.standard_normal((50, 4))
    y = rng.standard_normal((50, 2))
    q = rng.standard_normal((23, 4))
    d = np.linalg.norm(q[:, None, :] - x[None, :, :], axis=2)
    for k in (1, 3, 7):
        expected = y[np.argsort(d, axis=1)[:, :k]].mean(axis=1)
        np.testing.assert_allclose(pd.knn_predict(x, y, q, k, chunk=5), expected, atol=1e-12)
    np.testing.assert_allclose(pd.knn_predict(x, y, q, 500), np.broadcast_to(y.mean(0), (23, 2)))
    np.testing.assert_allclose(pd.knn_predict(x, y, x[:9], 1), y[:9], atol=1e-12)


def _synthetic_triples(rng: np.random.Generator, n: int, *, attitude: bool) -> pd.Triples:
    """Triples whose milestone latent is a nonlinear function of the goal feature, plus (with
    ``attitude``) a term in the milestone frame's pitch, which no other input carries."""
    d, d_goal, d_text = 16, 3, 4
    goal = rng.uniform(-1.0, 1.0, (n, d_goal)).astype(np.float32)
    z = (0.3 * rng.standard_normal((n, d))).astype(np.float32)
    pitch = rng.uniform(-4.0, 4.0, n)
    roll = rng.uniform(-1.0, 1.0, n)
    a = rng_for(1534, 1).standard_normal((d_goal, d))
    b = rng_for(1534, 2).standard_normal(d)
    z_m = np.tanh(goal @ a) + 0.1 * z + (np.outer(pitch, b) * 0.4 if attitude else 0.0)
    return pd.Triples(
        z=z,
        z_bus=z,
        goal=goal,
        c_text=np.ones((n, d_text), dtype=np.float32),  # one instruction: constant columns
        z_m=z_m.astype(np.float32),
        reached=np.ones(n, dtype=np.bool_),
        pitch_deg=pitch,
        roll_deg=roll,
        gamma=1.0,
    )


@pytest.mark.parametrize("depends", [True, False], ids=["pitch-dependent", "control"])
def test_the_oracle_attitude_lowers_the_ceiling_only_where_it_matters(depends: bool) -> None:
    """Where the milestone latent carries the arrival pitch, the ceilings with the oracle input
    fall well below those without; where it does not (control), the oracle input buys nothing.
    Both ceilings beat the snapshot and the mean, and choose on the episodes held apart."""
    rng = rng_for(1535, int(depends))
    fit, select, val = (_synthetic_triples(rng, n, attitude=depends) for n in (1500, 300, 600))
    out = pd.ceilings(fit, select, val)
    assert out["fit_samples"] == 1500 and out["selection_samples"] == 300
    for name in ("ridge", "neighbours"):
        plain = float(out[name]["rel_err"])
        oracle = float(out[f"{name}_attitude"]["rel_err"])
        assert plain < 0.9 * float(out["mean"]["rel_err"])
        assert out[name]["chosen_by"] == "selection"
        if depends:
            assert oracle < 0.7 * plain, name
        else:
            assert oracle > 0.9 * plain, name
    assert out["ridge"]["lambda"] in pd.LAMBDAS and out["neighbours"]["k"] in pd.NEIGHBOURS
    assert out["snapshot"]["rel_err"] == pytest.approx(1.0)


def test_ceilings_without_a_held_apart_arrival_use_the_defaults() -> None:
    """With no reached triple held apart (a tiny dry run) the defaults are used and said so."""
    rng = rng_for(1536)
    fit, val = (
        _synthetic_triples(rng, 200, attitude=False),
        _synthetic_triples(rng, 50, attitude=False),
    )
    select = _synthetic_triples(rng, 20, attitude=False)
    select = dataclasses.replace(select, reached=np.zeros(20, dtype=np.bool_))
    out = pd.ceilings(fit, select, val)
    assert out["selection_samples"] == 0
    assert out["ridge"]["lambda"] == pd.DEFAULT_LAMBDA
    assert out["neighbours"]["k"] == pd.DEFAULT_NEIGHBOURS
    assert out["ridge"]["chosen_by"].startswith("default")
    assert out["ridge"]["rel_err"] is not None
    nothing = dataclasses.replace(fit, reached=np.zeros(len(fit), dtype=np.bool_))
    bare = pd.ceilings(nothing, select, val)  # nothing reached anywhere: recorded, not a crash
    assert bare["ridge"]["chosen_by"] == pd.NOTHING_TO_FIT and bare["ridge"]["rel_err"] is None
    assert bare["snapshot"]["rel_err"] is not None
    assert pd.d8_verdict({6: 0.9}, {"ridge": None, "neighbours": None}).startswith("undecided")


def test_d8_reads_each_rule_at_its_boundary() -> None:
    """Each reading holds at its margin and not just inside it; more than one can hold; one size
    gives no more-data reading; nothing to read is undecided."""
    v = pd.d8_verdict
    assert v({400: 0.85, 800: 0.80}, {"ridge": 0.80, "neighbours": 0.80}).startswith("more data")
    assert "more data" not in v({400: 0.85, 800: 0.8001}, {"ridge": 0.80})
    assert "another model (ridge 0.750" in v({800: 0.80}, {"ridge": 0.75, "neighbours": 0.9})
    assert "another model" not in v({800: 0.80}, {"ridge": 0.7501, "neighbours": 0.9})
    assert "retrieval" in v({800: 0.76}, {"ridge": 0.76, "neighbours": 0.80})
    assert "retrieval" not in v({800: 0.76}, {"ridge": 0.75, "neighbours": 0.80})
    assert "retrieval" not in v({800: 0.75}, {"ridge": 0.80, "neighbours": 0.80})
    both = v({400: 0.95, 800: 0.90}, {"ridge": 0.80, "neighbours": 0.85})
    assert all(r in both for r in ("more data", "another model", "retrieval"))
    assert v({800: 0.70}, {"ridge": 0.68}).startswith("no single limit")
    assert v({800: 0.90}, {"ridge": 0.88}) == v({800: 0.90}, {"ridge": 0.88, "neighbours": None})
    assert "more data" not in v({800: 0.90}, {"ridge": 0.88})
    assert v({800: None}, {"ridge": 0.8}).startswith("undecided")
    assert v({800: 0.8}, {"ridge": None}).startswith("undecided")


# -- the whole study on a tiny layout --------------------------------------------------------------
def _layout(root: Path, spec: InterfaceSpec, cfg: PdownConfig, *, carried: bool = False) -> Path:
    run5 = root / "run5"
    _stage1(run5 / "runs" / "it1" / "stage1" / "best.pt", spec, cfg, p_down=carried)
    _stage1(run5 / "runs" / "it1" / "pdown" / "best.pt", spec, cfg, p_down=True)
    write_synthetic_dataset(run5 / "data" / "dagger", spec, n_episodes=6, length=40, seed=5)
    cal = write_synthetic_dataset(run5 / "data" / "cal", spec, n_episodes=3, length=60, seed=6)
    for k, path in enumerate(cal):
        scenario = make_scenario(700 + k, ScenarioConfig(renderer=3, goal_distance_m=3.0))
        side = {"plant": "px4_gazebo", "scenario": scenario.to_json()}
        path.with_suffix(".json").write_text(json.dumps(side), encoding="utf-8")
    return run5


def test_the_probe_feeds_p_down_on_its_own_device_and_dtype(
    tmp_path: Path, spec: InterfaceSpec
) -> None:
    """``P_down`` travels with the models but is no submodule, so placing the models on a GPU
    leaves it where it was loaded (on the L4, the CPU). The probe's inputs follow the projector's
    own device and dtype, as the runtime's goal composer feeds it. A projector in float64 beside
    float32 models stands in for one on another device here: the probe's goals are its outputs on
    the same inputs, from either snapshot; fed the models' float32 inputs, as before the fix, it
    refuses (control)."""
    cfg = _cfg()
    run5 = _layout(tmp_path, spec, cfg)
    episodes = [
        cs.load_episode(i, p) for i, p in enumerate(sorted((run5 / "data" / "cal").glob("*.npz")))
    ]
    sets, _ = cs.build_segments(episodes, None)
    assert len(sets.goal) >= 1
    torch.manual_seed(1537)
    models = SubcorticalModels(spec, cfg.model).eval()
    projector = GoalProjector(spec.d_text, spec.d_latent, cfg.hidden, d_goal=spec.d_goal_feature)
    with torch.no_grad():  # off the snapshot it proposes at initialisation
        for parameter in projector.parameters():
            parameter.add_(0.1 * torch.randn(parameter.shape))
    projector = projector.double()
    latents = {e.index: cs.encode_views(models, e.views()) for e in episodes}
    c_text: dict[int, np.ndarray] = {}
    for e in episodes:
        with np.load(e.path) as z:
            c_text[e.index] = np.asarray(z["c_text"], dtype=np.float32)
    features = resolve_goal_features("quadrotor_px4_sitl")
    for snapshot in ("episode", "segment"):
        goals = pd._goals(models, projector, episodes, sets, latents, c_text, snapshot)
        assert sorted(goals) == list(range(len(sets.goal)))
        for k, (ei, g) in enumerate(sets.goal):
            e = episodes[ei]
            rows = np.flatnonzero(sets.segment == k)
            s0 = 0 if snapshot == "episode" else int(sets.index[rows].min())
            feature = features(
                np.asarray(e.pose[s0][None], dtype=np.float32),
                np.asarray(e.waypoint[g][None], dtype=np.float32),
            )
            z_s = on_the_bus(torch.from_numpy(latents[ei][s0][None]), spec)
            with torch.no_grad():
                expected = projector(
                    torch.from_numpy(c_text[ei][None]).double(),
                    z_s.double(),
                    torch.from_numpy(np.asarray(feature, dtype=np.float32)).double(),
                )
            np.testing.assert_allclose(goals[k], expected[0].numpy(), rtol=1e-12, atol=1e-12)
            assert np.abs(goals[k] - latents[ei][s0]).max() > 1e-3  # not the snapshot itself
    ei, g = sets.goal[0]
    with pytest.raises(RuntimeError):  # the models' float32 inputs, as before the fix
        projector(
            torch.from_numpy(c_text[ei][None]),
            on_the_bus(torch.from_numpy(latents[ei][0][None]), spec),
            torch.from_numpy(np.zeros((1, spec.d_goal_feature), dtype=np.float32)),
        )


def _config_file(root: Path) -> Path:
    """The repository's YAML with four validation batches (a quick test) and a reach that the
    synthetic episodes' random goal slots meet often."""
    data = load_yaml(CONFIG)
    data["validation"] = {**dict(data["validation"]), "batches": 4}
    data["reach_m"] = 1.5
    path = root / "train_pdown.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _args(root: Path, run5: Path, out: str, *extra: str) -> list[str]:
    return [
        "--out", str(root / out), "--run5", str(run5), "--config", str(_config_file(root)),
        "--sizes", "2,4,10", "--steps", "4", "--every", "2", "--batch-size", "8",
        "--num-workers", "0", "--ceiling-batches", "3", "--selection-batches", "2",
        "--device", "cpu", "--threads", "2", "--tiny", *extra,
    ]  # fmt: skip


def test_phase_d_on_a_tiny_layout_reads_d8_and_resumes(tmp_path: Path, spec: InterfaceSpec) -> None:
    """The study trains one ``P_down`` per size (sizes past the six episodes collapse into one),
    validates them on the trainer's batches of the held-out episodes, scores the ceilings and
    probes both ``P_down``s, writes the summary with a D8 reading, and a rerun trains nothing."""
    cfg = _cfg()
    run5 = _layout(tmp_path, spec, cfg)
    assert pd.main(_args(tmp_path, run5, "study")) == 0
    out = tmp_path / "study"
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert sorted(int(n) for n in summary["curve"]) == [2, 4, 6]
    for rec in summary["curve"].values():
        assert rec["best"]["rel_err"] is not None and rec["best_step"] in (2, 4)
        assert [r["step"] for r in rec["curve"]] == [2, 4]
    episodes = {
        n: json.loads((out / "curve" / f"n{n}" / "episodes.json").read_text()) for n in (2, 4, 6)
    }
    assert episodes[2] == episodes[4][:2] == episodes[6][:2] and len(set(episodes[6])) == 6
    ceiling = summary["ceiling"]
    for key in ("snapshot", "mean", "ridge", "neighbours", "ridge_attitude", "neighbours_attitude"):
        assert key in ceiling
    assert ceiling["validation_samples"] == 4 * 8
    probe = summary["probe"]
    assert probe["episodes"] == 3 and probe["segments"] >= 1
    assert probe["later_segments"] == 0  # one segment per synthetic episode, from its first frame
    for rec in probe["goals"].values():
        assert rec["episode"] == rec["segment"]  # the same snapshot: the same goals
    assert set(probe["goals"]) == {"run 5's P_down", "phase D's P_down (6 episodes)"}
    for rec in probe["goals"].values():
        assert set(rec) >= {"episode", "segment", "own"}
    assert summary["verdict"].startswith(
        ("more data", "another model", "retrieval", "no single limit")
    )
    text = (out / "summary.txt").read_text(encoding="utf-8")
    assert "READING D8: " + summary["verdict"] in text
    assert not (out / "stage1-without-pdown.pt").exists()  # control: nothing to strip
    log = (out / "study.log").read_text(encoding="utf-8")
    assert "sizes [10] exceed the 6 episodes" in log
    finished = {p: p.stat().st_mtime_ns for p in out.glob("**/*.json")}
    assert pd.main(_args(tmp_path, run5, "study")) == 0
    rerun = (out / "study.log").read_text(encoding="utf-8")[len(log) :]
    assert "loader:" not in rerun and "ceiling: triples" not in rerun
    for path, mtime in finished.items():
        if path.name != "summary.json":
            assert path.stat().st_mtime_ns == mtime, path


def test_phase_d_trains_from_scratch_on_a_stage_1_that_carries_a_pdown(
    tmp_path: Path, spec: InterfaceSpec
) -> None:
    """The trainer would continue a ``P_down`` its Stage 1 checkpoint carries; the curve leaves
    it out of a copy (same weights otherwise) and says so."""
    cfg = _cfg()
    run5 = _layout(tmp_path, spec, cfg, carried=True)
    args = _args(tmp_path, run5, "study", "--stages", "curve")
    args[args.index("--sizes") + 1] = "2"
    assert pd.main(args) == 0
    plain = tmp_path / "study" / "stage1-without-pdown.pt"
    payload = torch.load(plain, map_location="cpu", weights_only=True)
    original = torch.load(
        run5 / "runs" / "it1" / "stage1" / "best.pt", map_location="cpu", weights_only=True
    )
    assert "p_down" not in payload and "p_down" in original
    assert payload.keys() == original.keys() - {"p_down"}
    for key, value in payload["state"].items():
        assert torch.equal(value, original["state"][key]), key
    assert "carries a P_down: the curve uses" in (tmp_path / "study" / "study.log").read_text()
