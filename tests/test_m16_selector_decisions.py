# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 16, D15: the selector's training decisions (``Stage2Config.selector_decisions``).

Seeded tests with controls: the flag ``milestone_active`` as DAgger records it and as it is
derived for run 5's shards (only where the runtime held a hold label; a hold label the runtime
did not hold, and a move label it held at L3, stay targets); the memory-mapped cache, which must
rebuild a version-2 cache to carry it (control: a stripped cache at the current version is served
as it is); the masked cross-entropy, which gives the decisions without an active milestone no
gradient (control: under ``all`` they have one) and leaves the solver's losses bit for bit as
they were; the refusal of data without the flag; the checkpoints' record; DAgger's record, which
the derivation misses only at an L3 wait; and a tiny Stage 2 on shards whose only holds follow a completed plan, which
learns to hold near a waypoint under ``all`` and not under ``active``."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from conftest import rng_for

from brain_vpa.basal_ganglia.escalation import Level
from brain_vpa.contracts import InterfaceSpec
from brain_vpa.contracts.world import Pose
from brain_vpa.eval.dagger import assemble_episode, save_episode
from brain_vpa.eval.expert import PRIMITIVE_NAMES, PrivilegedExpert, label_primitive
from brain_vpa.eval.recorder import DecisionLog, ResourceLog, RunLog, TickLog
from brain_vpa.models import (
    SELECTOR_DECISIONS,
    TINY_MODEL,
    ModelConfig,
    SubcorticalModels,
    checkpoint_selector_decisions,
)
from brain_vpa.training import train_stage2_flow
from brain_vpa.training.common import OptimConfig, Stage2Config, save_models
from brain_vpa.training.data import (
    HOLD_LABEL,
    OPTIONAL,
    REQUIRED,
    Episode,
    EpisodeSet,
    derive_milestone_active,
    synthetic_episodes,
)
from brain_vpa.training.shards import MANIFEST, VERSION, ShardCache
from brain_vpa.training.train_stage2_flow import Stage2Trainer, active_cross_entropy

FORWARD = PRIMITIVE_NAMES.index("forward")
CPU = torch.device("cpu")


def _save_with_extras(path: Path, episode: Episode, **extras: np.ndarray) -> None:
    arrays: dict[str, Any] = {n: getattr(episode, n) for n in REQUIRED}
    arrays.update({n: getattr(episode, n) for n in OPTIONAL if getattr(episode, n) is not None})
    np.savez_compressed(path, **arrays, **extras)


def _unflagged(spec: InterfaceSpec, n: int, length: int, seed: int) -> list[Episode]:
    return [
        dataclasses.replace(e, milestone_active=None)
        for e in synthetic_episodes(spec, n_episodes=n, length=length, seed=seed)
    ]


# -- the flag and its derivation ----------------------------------------------------------------
def test_the_flag_is_derived_only_where_the_runtime_held_a_hold_label() -> None:
    """No active milestone: the hold label and the runtime's hold together. Controls: a hold
    label the runtime did not hold, and a move label it held (an L3 wait), keep their milestone."""
    assert HOLD_LABEL == PRIMITIVE_NAMES.index("hold") == 0
    u = np.array([FORWARD, 0, 0, 3, 0, 5])
    x_hold = np.array([False, True, False, True, True, False])
    flag = derive_milestone_active(u, x_hold)
    assert flag.dtype == np.bool_
    assert flag.tolist() == [True, False, True, True, False, True]
    assert derive_milestone_active(np.zeros(4), np.zeros(4, dtype=bool)).all()  # never held
    assert not derive_milestone_active(np.zeros(3), np.ones(3, dtype=bool)).any()
    with pytest.raises(ValueError, match="decisions"):
        derive_milestone_active(u, x_hold[:-1])


def test_loading_derives_the_flag_and_a_recorded_one_wins(
    spec: InterfaceSpec, tmp_path: Path
) -> None:
    """Run 5's shards (``x_hold``, no flag) get it derived; a recorded flag is read as written,
    even where the derivation would say otherwise; without either there is none. A flag of the
    wrong length is refused."""
    (episode,) = _unflagged(spec, 1, 30, seed=4)
    u = episode.u.copy()
    u[20:] = HOLD_LABEL
    episode = dataclasses.replace(episode, u=u)
    x_hold = np.zeros(30, dtype=bool)
    x_hold[[3, 21, 22, 23]] = True
    _save_with_extras(tmp_path / "run5.npz", episode, x_hold=x_hold)
    derived = Episode.load(tmp_path / "run5.npz").milestone_active
    assert derived is not None and derived.dtype == np.bool_
    assert derived.tolist() == derive_milestone_active(u, x_hold).tolist()
    assert not derived[21] and derived[20] and derived[3] == (u[3] != HOLD_LABEL)
    recorded = np.ones(30, dtype=bool)
    flagged = dataclasses.replace(episode, milestone_active=recorded)
    _save_with_extras(tmp_path / "new.npz", flagged, x_hold=x_hold)
    loaded = Episode.load(tmp_path / "new.npz").milestone_active
    assert loaded is not None and loaded.all()  # the record, not the derivation
    flagged.save(tmp_path / "plain.npz")
    again = Episode.load(tmp_path / "plain.npz").milestone_active
    assert again is not None and again.all()
    episode.save(tmp_path / "none.npz")
    assert Episode.load(tmp_path / "none.npz").milestone_active is None  # control
    with pytest.raises(ValueError, match="milestone_active"):
        dataclasses.replace(episode, milestone_active=recorded[:-1]).check(spec)


def test_batches_carry_the_flag_and_count_the_active_usable_steps(spec: InterfaceSpec) -> None:
    """Each sample carries its decision's flag; an episode without a record counts as active.
    ``active_steps`` counts usable steps only (``t < T - max(nu, H)``)."""
    first, second = _unflagged(spec, 2, 30, seed=5)
    flag = np.ones(30, dtype=bool)
    flag[[2, 5, 13, 20]] = False  # 20 is past the usable steps (30 - 16 = 14)
    data = EpisodeSet([dataclasses.replace(first, milestone_active=flag), second], spec, nu=5)
    assert len(data) == 28 and data.active_steps() == 28 - 3
    assert not data.has_milestone_active
    picks = np.arange(28, dtype=np.int64)
    batch = data.batch(picks)
    assert batch.milestone_active is not None and batch.milestone_active.dtype == torch.bool
    expected = [bool(flag[t]) for t in range(14)] + [True] * 14
    assert batch.milestone_active.tolist() == expected
    assert batch.to(CPU).milestone_active is not None  # travels with the batch


def test_the_cache_keeps_the_flag_and_rebuilds_a_version_2_cache(
    spec: InterfaceSpec, tmp_path: Path
) -> None:
    """The cache stores the derived flag. A cache as Milestone 15 left it (version 2, no flag)
    is rebuilt once and then carries it. Control: the same stripped cache labelled with the
    current version is served without the flag: the version is what forces the rebuild."""
    assert VERSION == 3
    data = tmp_path / "data"
    data.mkdir()
    for i, episode in enumerate(_unflagged(spec, 3, 24, seed=6)):
        x_hold = rng_for(16, i).random(24) < 0.4
        _save_with_extras(data / f"dagger-it0-{i}.npz", episode, x_hold=x_hold)
    root = tmp_path / "cache"
    cache = ShardCache(root).sync(data, spec)
    for path, cached in zip(sorted(data.glob("*.npz")), cache.episodes(), strict=True):
        loaded = Episode.load(path).milestone_active
        assert loaded is not None and cached.milestone_active is not None
        assert np.array_equal(cached.milestone_active, loaded)

    def strip(version: int) -> int:
        manifest = json.loads((root / MANIFEST).read_text())
        manifest["version"] = version
        manifest["arrays"].pop("milestone_active", None)
        for entry in manifest["episodes"]:
            entry["rows"].pop("milestone_active", None)
        (root / MANIFEST).write_text(json.dumps(manifest))
        return (root / "views.bin").stat().st_ino

    before = strip(VERSION)  # control: served as it is, without the flag
    served = ShardCache(root).sync(data, spec)
    assert all(e.milestone_active is None for e in served.episodes())
    assert (root / "views.bin").stat().st_ino == before
    before = strip(2)  # Milestone 15's cache: rebuilt
    rebuilt = ShardCache(root).sync(data, spec)
    assert (root / "views.bin").stat().st_ino != before
    assert all(e.milestone_active is not None for e in rebuilt.episodes())


# -- the selector's loss ------------------------------------------------------------------------
def test_the_masked_cross_entropy_gives_inactive_samples_no_gradient() -> None:
    """The mean over the active samples; zero gradient on the others. Controls: an all-active
    mask is the plain cross-entropy, and the plain one does give every sample a gradient."""
    gen = torch.Generator().manual_seed(16)
    logits = torch.randn(8, 6, generator=gen, requires_grad=True)
    u = torch.randint(0, 6, (8,), generator=gen)
    active = torch.tensor([True, False, True, True, False, False, True, True])
    loss = active_cross_entropy(logits, u, active)
    torch.testing.assert_close(loss, F.cross_entropy(logits[active], u[active]))
    (grad,) = torch.autograd.grad(loss, logits)
    assert torch.all(grad[~active] == 0) and torch.all(grad[active].abs().sum(dim=1) > 0)
    plain = F.cross_entropy(logits, u)
    torch.testing.assert_close(
        active_cross_entropy(logits, u, torch.ones(8, dtype=torch.bool)), plain
    )
    (every,) = torch.autograd.grad(plain, logits)
    assert torch.all(every.abs().sum(dim=1) > 0)
    none = active_cross_entropy(logits, u, torch.zeros(8, dtype=torch.bool))
    assert float(none) == 0.0
    (zero,) = torch.autograd.grad(none, logits)
    assert torch.all(zero == 0)
    with pytest.raises(ValueError, match="milestone_active"):
        active_cross_entropy(logits, u, None)


def _trainers(
    spec: InterfaceSpec, tiny_cfg: ModelConfig, seed: int = 16
) -> dict[str, Stage2Trainer]:
    out = {}
    for decisions in SELECTOR_DECISIONS:
        torch.manual_seed(seed)
        cfg = Stage2Config(
            model=tiny_cfg, optim=OptimConfig(batch_size=8), selector_decisions=decisions
        )
        out[decisions] = Stage2Trainer(spec, cfg, CPU)
    return out


def test_active_changes_the_selector_term_only(spec: InterfaceSpec, tiny_cfg: ModelConfig) -> None:
    """Same weights, batch and noise: the flow and swap losses and the solver's gradients are
    bit for bit the same under both settings; only the selector term differs. Under ``all`` it is
    the plain cross-entropy over the batch. On a batch of inactive samples only, the selector gets
    no gradient under ``active`` (control: under ``all`` it does)."""
    trainers = _trainers(spec, tiny_cfg)
    a, b = trainers["all"], trainers["active"]
    for (name, x), (_, y) in zip(
        a.models.state_dict().items(), b.models.state_dict().items(), strict=True
    ):
        assert torch.equal(x, y), name
    data = EpisodeSet(synthetic_episodes(spec, n_episodes=3, length=40, seed=16), spec, nu=5)
    batch = data.batch(np.arange(0, len(data), 4, dtype=np.int64))
    assert batch.milestone_active is not None
    assert 0 < int(batch.milestone_active.sum()) < batch.u.shape[0]  # both kinds in the batch
    terms = {
        k: t.losses(batch, generator=torch.Generator().manual_seed(3)) for k, t in trainers.items()
    }
    for name in ("flow", "swap"):
        assert torch.equal(terms["all"].losses[name], terms["active"].losses[name]), name
    assert torch.equal(terms["all"].logits, terms["active"].logits)
    plain = F.cross_entropy(terms["all"].logits, batch.u)
    assert torch.equal(terms["all"].losses["selector"], plain)
    mask = batch.milestone_active
    masked = F.cross_entropy(terms["active"].logits[mask], batch.u[mask])
    torch.testing.assert_close(terms["active"].losses["selector"], masked)
    assert not torch.equal(terms["active"].losses["selector"], plain)
    # Gradients on a batch whose samples all lack an active milestone (the usable-step index
    # is episode-major: 24 usable steps per 40-decision episode).
    inactive = [
        24 * e + t
        for e, episode in enumerate(data.episodes)
        for t in range(24)
        if episode.milestone_active is not None and not episode.milestone_active[t]
    ]
    only = data.batch(np.asarray(inactive[:6], dtype=np.int64))
    assert only.milestone_active is not None and not bool(only.milestone_active.any())
    grads: dict[str, dict[str, torch.Tensor]] = {}
    for k, t in trainers.items():
        t.optimiser.zero_grad(set_to_none=True)
        total = t.losses(only, generator=torch.Generator().manual_seed(4)).losses["total"]
        total.backward()
        grads[k] = {
            n: (p.grad.clone() if p.grad is not None else torch.zeros_like(p))
            for n, p in t.models.named_parameters()
            if n.startswith(("selector.", "solver."))
        }
    selector = [n for n in grads["all"] if n.startswith("selector.")]
    assert selector and all(torch.all(grads["active"][n] == 0) for n in selector)
    assert any(bool(grads["all"][n].abs().sum() > 0) for n in selector)  # control
    for n in grads["all"]:
        if n.startswith("solver."):
            assert torch.equal(grads["all"][n], grads["active"][n]), n


def test_validation_scores_the_selector_on_the_active_samples(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    """``selector_acc`` under ``active`` is the accuracy on the active samples of the held-out
    batches; under ``all`` on every sample (control)."""
    trainers = _trainers(spec, tiny_cfg)
    data = EpisodeSet(synthetic_episodes(spec, n_episodes=2, length=40, seed=17), spec, nu=5)
    batch = data.batch(np.arange(len(data), dtype=np.int64))
    assert batch.milestone_active is not None
    mask = batch.milestone_active
    for k, t in trainers.items():
        t.models.eval()
        with torch.no_grad():
            hits = t.losses(batch).logits.argmax(dim=-1) == batch.u
        expected = float(hits[mask].float().mean()) if k == "active" else float(hits.float().mean())
        result = t.validate([batch])
        assert result["selector_acc"] == pytest.approx(expected, abs=1e-12), k
    assert trainers["active"].validation_metrics(data) == trainers["all"].validation_metrics(data)


def test_stage2_config_names_the_two_settings() -> None:
    assert Stage2Config().selector_decisions == "active"  # the default since J42 (was "all")
    assert SELECTOR_DECISIONS == ("all", "active")
    with pytest.raises(ValueError, match="selector_decisions"):
        Stage2Config(selector_decisions="labelled")


# -- the record and the refusal -----------------------------------------------------------------
def test_checkpoints_record_the_selector_decisions(
    spec: InterfaceSpec, tiny_cfg: ModelConfig, tmp_path: Path
) -> None:
    """Stage 2's models carry the setting into their checkpoint and loading restores it; a
    continuation trains its own configuration's. A checkpoint without a record reads as runs
    1-5's (``all``); ``None`` means not trained by Stage 2 (control: untrained models)."""
    trainer = _trainers(spec, tiny_cfg)["active"]
    assert trainer.models.selector_decisions == "active"
    path = tmp_path / "models.pt"
    save_models(trainer.deployable(), path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload["selector_decisions"] == "active"
    loaded = SubcorticalModels(spec, tiny_cfg)
    assert loaded.selector_decisions is None  # control: never trained
    loaded.load_checkpoint(payload)
    assert loaded.selector_decisions == "active"
    state = trainer.training_state()
    state["models"]["selector_decisions"] = "all"  # a state written under the other setting
    trainer.load_training_state(state)
    assert trainer.models.selector_decisions == "active"
    assert checkpoint_selector_decisions({}) == "all"
    assert checkpoint_selector_decisions({"selector_decisions": None}) is None
    assert checkpoint_selector_decisions({"selector_decisions": "all"}) == "all"
    with pytest.raises(ValueError, match="selector_decisions"):
        checkpoint_selector_decisions({"selector_decisions": "some"})


def test_stage2_refuses_active_on_shards_without_the_flag(
    spec: InterfaceSpec, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Shards with neither the flag nor ``x_hold`` would make every decision a target: Stage 2
    refuses ``active`` on them, by default (J42) as when the configuration names it, and the
    refusal names the setting that trains them. Controls: the same shards train under ``all``,
    and shards with the derived flag train under the default, whose checkpoint records
    ``active``."""
    stage1 = tmp_path / "stage1.pt"
    torch.manual_seed(16)
    save_models(SubcorticalModels(spec, ModelConfig(**TINY_MODEL)), stage1)
    plain, run5 = tmp_path / "plain", tmp_path / "run5"
    plain.mkdir()
    run5.mkdir()
    for i, episode in enumerate(_unflagged(spec, 3, 30, seed=18)):
        episode.save(plain / f"episode-{i}.npz")
        held = episode.u == HOLD_LABEL
        _save_with_extras(run5 / f"dagger-it0-{i}.npz", episode, x_hold=held)
    active, every = tmp_path / "active.yaml", tmp_path / "all.yaml"
    active.write_text("selector_decisions: active\n")
    every.write_text("selector_decisions: all\n")
    small = ["--tiny", "--max-steps", "1", "--batch-size", "8", "--stage1", str(stage1)]

    def train(data: Path, out: str, *extra: str) -> int:
        return train_stage2_flow.main(
            ["--data", str(data), "--out", str(tmp_path / out), *small, *extra]
        )

    for extra in ((), ("--config", str(active))):  # the default, and the setting named
        with pytest.raises(SystemExit, match="needs milestone_active on every episode") as refused:
            train(plain, "refused", *extra)
        assert "selector_decisions: all in the Stage 2 configuration" in str(refused.value)
    assert train(plain, "all", "--config", str(every)) == 0
    assert "selector decisions: all " in capsys.readouterr().out
    assert train(run5, "active") == 0  # the default
    out = capsys.readouterr().out
    assert "selector decisions: active, " in out and "have an active milestone (D15)" in out
    for name, expected in (("all", "all"), ("active", "active")):
        payload = torch.load(tmp_path / name / "models.pt", map_location="cpu", weights_only=True)
        assert checkpoint_selector_decisions(payload) == expected
    dumped = json.loads((tmp_path / "active" / "config.json").read_text())
    assert dumped["selector_decisions"] == "active"


# -- DAgger's record and the audit's bound ------------------------------------------------------
def _run_log(spec: InterfaceSpec, *, wait_at_waypoint: bool) -> RunLog:
    """Six decisions: no plan yet (held), flying, an L3 wait (held), flying, the plan complete
    (held) and L4 (held), with ticks every 10 ms. With ``wait_at_waypoint`` the vehicle waits at
    L3 on its waypoint, where the expert's command is the hold."""
    n_dec, n_tick = 6, 13
    nan = np.full(4, np.nan)
    wp = np.array([4.0, 0.0, 1.5, 0.0])
    x = [0.0, 0.5, 4.0 if wait_at_waypoint else 1.0, 1.5, 4.0, 4.0]
    t_cap = np.arange(n_dec, dtype=np.int64) * 20_000
    decisions = DecisionLog(
        t_cap_us=t_cap,
        t_us=t_cap + 20_000,
        views=np.zeros((n_dec, spec.n_views, *spec.obs_shape), dtype=np.uint8),
        state=np.zeros((n_dec, spec.d_state), dtype=np.float32),
        z=np.zeros((n_dec, spec.d_latent), dtype=spec.latent_dtype),
        pose=np.array([[xi, 0.0, 1.5, 0.0] for xi in x]),
        waypoint=np.stack([nan, wp, wp, wp, wp, wp]),
        u=np.array([0, 1, 0, 1, 0, 0]),
        m=np.array([0, 1, 1, 1, 1, 1]),
        level=np.array([0, 0, 3, 0, 0, 4]),
        hold=np.array([True, False, True, False, True, True]),
        complete=np.array([False, False, False, False, True, False]),
        terminal=np.array([False, False, False, False, False, True]),
        advanced=np.zeros(n_dec, dtype=bool),
        installed=np.zeros(n_dec, dtype=bool),
        cause=(None,) * n_dec,
        sigma_bar=np.zeros(n_dec),
        ood=np.zeros(n_dec),
        surprise=np.zeros(n_dec),
        flags=np.zeros(n_dec, dtype=np.int64),
        compute_ns=np.zeros(n_dec, dtype=np.int64),
    )
    free = np.full(spec.n_sectors, 8.0)
    ticks = TickLog(
        t_us=np.arange(n_tick, dtype=np.int64) * 10_000,
        a_exe=np.zeros((n_tick, 4)),
        candidate=np.zeros((n_tick, 4)),
        hold=np.zeros(n_tick, dtype=bool),
        intervened=np.zeros(n_tick, dtype=bool),
        backoff=np.zeros(n_tick, dtype=bool),
        brake_hold=np.zeros(n_tick, dtype=bool),
        alpha=np.ones(n_tick),
        alpha_allo=np.ones(n_tick),
        expert=np.ones(n_tick, dtype=bool),
        perturbed=np.zeros(n_tick, dtype=bool),
        omega=np.zeros((n_tick, 4)),
        geometry=np.stack([np.concatenate([[8.0, 1.0, 0.0], free]) for _ in range(n_tick)]),
    )
    resources = ResourceLog(np.zeros(0, np.int64), np.zeros(0), np.zeros(0), ())
    return RunLog(decisions, ticks, resources, 0, 0)


def test_dagger_records_the_flag_and_the_derivation_errs_only_at_an_l3_wait(
    spec: InterfaceSpec, tmp_path: Path
) -> None:
    """DAgger's shard records which decisions had an active milestone (flying and the L3 wait:
    yes; the completed plan and L4: no), and loading reads the record. Where the L3 wait's expert
    label is a move the derivation agrees with it everywhere; where the vehicle waits on its
    waypoint the expert's label is the hold and the derivation drops that one decision: an L3
    wait, the only place it can be wrong (the study's audit counts them, ``flag_audit``)."""
    expert = PrivilegedExpert(np.zeros((0, 2)), 0.3)
    code = np.zeros(spec.d_text, dtype=np.float32)
    for at_waypoint in (False, True):
        record = assemble_episode(
            _run_log(spec, wait_at_waypoint=at_waypoint), spec, expert=expert, c_text=code
        )
        assert record is not None and record.info["trimmed"] == 1
        episode = record.episode
        assert episode.milestone_active is not None
        assert episode.milestone_active.tolist() == [True, True, True, False, False]
        pose = episode.pose[1].astype(np.float64)
        wait = label_primitive(expert.command(Pose(pose[:3], float(pose[3])), episode.waypoint[1]))
        assert episode.u[1] == wait and (wait == HOLD_LABEL) == at_waypoint
        x_hold = record.extras["x_hold"]
        assert x_hold.tolist() == [False, True, False, True, True]
        derived = derive_milestone_active(episode.u, x_hold)
        assert derived.tolist() == [True, not at_waypoint, True, False, False]
        path = save_episode(tmp_path / f"dagger-{int(at_waypoint)}.npz", record, {})
        with np.load(path) as z:
            assert "milestone_active" in z.files
            arrays = {k: z[k] for k in ("u", "x_hold", "x_level", "milestone_active")}
        loaded = Episode.load(path).milestone_active
        assert loaded is not None and loaded.tolist() == [True, True, True, False, False]
        wrong = arrays["milestone_active"] != derived
        assert wrong.tolist() == [False, at_waypoint, False, False, False]
        assert np.all(arrays["x_level"][wrong] == int(Level.L3))  # only ever at an L3 wait


# -- the behaviour D15 removes ------------------------------------------------------------------
def _approach(spec: InterfaceSpec, group: int, *, length: int = 64, flying: int = 24) -> Episode:
    """An approach from 4 m to 1.5 m of a waypoint with the forward label and an active
    milestone, then the completed plan: 0.1-0.5 m off, the hold label, no active milestone. The
    waypoint's offset in ``S_t``'s goal slots is the only input that changes (black frames, no
    instruction): any input that looks alike near a waypoint and after the plan completes would
    carry the holds the same way."""
    t = length
    offset = np.concatenate(
        [np.linspace(4.0, 1.5, flying), rng_for(group, 0).uniform(0.1, 0.5, t - flying)]
    )
    state = np.zeros((t, spec.d_state), dtype=np.float32)
    state[:, spec.goal_state_idx[0]] = offset
    flies = np.arange(t) < flying
    return Episode(
        views=np.zeros((t, spec.n_views, *spec.obs_shape), dtype=np.uint8),
        state=state,
        action=np.zeros((t, spec.d_action), dtype=np.float32),
        u=np.where(flies, FORWARD, HOLD_LABEL).astype(np.int64),
        c_text=np.zeros(spec.d_text, dtype=np.float32),
        milestone=np.full(t, t - 1, dtype=np.int64),
        milestone_active=flies,
    )


def _probe(spec: InterfaceSpec, group: int, offset: tuple[float, float]) -> EpisodeSet:
    """Decisions approaching an intermediate waypoint (an active milestone) ``offset`` m off."""
    episode = _approach(spec, group, length=40, flying=40)
    state = episode.state.copy()
    state[:, spec.goal_state_idx[0]] = rng_for(group, 1).uniform(*offset, size=40)
    return EpisodeSet([dataclasses.replace(episode, state=state)], spec, nu=5)


def test_a_tiny_stage2_learns_post_completion_holds_only_under_all(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    """Shards whose only hold labels follow a completed plan, close to the waypoint as an
    approach ends. Under ``all`` the selector learns to hold 0.2-0.4 m from a waypoint it is
    still flying to; under ``active`` it does not. Control: 3 m off neither holds."""
    data = EpisodeSet([_approach(spec, 160 + k) for k in range(4)], spec, nu=5)
    assert data.active_steps() == 4 * 24 and len(data) == 4 * 48
    near, far = _probe(spec, 170, (0.2, 0.4)), _probe(spec, 171, (2.8, 3.2))
    p_hold: dict[str, dict[str, float]] = {}
    for decisions in SELECTOR_DECISIONS:
        torch.manual_seed(16)
        optim = OptimConfig(lr=1e-2, warmup_steps=5, max_steps=200, batch_size=32, seed=16)
        cfg = Stage2Config(model=tiny_cfg, optim=optim, selector_decisions=decisions)
        trainer = Stage2Trainer(spec, cfg, CPU)
        rng = np.random.default_rng(16)
        for _ in range(optim.max_steps):
            trainer.step(data.batch(rng.integers(0, len(data), size=optim.batch_size)))
        trainer.models.eval()
        p_hold[decisions] = {}
        for name, probe in (("near", near), ("far", far)):
            with torch.no_grad():
                logits = trainer.losses(probe.batch(np.arange(len(probe)))).logits
            p_hold[decisions][name] = float(torch.softmax(logits, dim=-1)[:, HOLD_LABEL].mean())
    assert p_hold["all"]["near"] > 0.6, p_hold
    assert p_hold["active"]["near"] < 0.01, p_hold
    assert p_hold["all"]["far"] < 0.1 and p_hold["active"]["far"] < 0.01, p_hold
