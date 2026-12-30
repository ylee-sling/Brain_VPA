# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 15, E2: why the selector holds early (``brain_vpa.eval.hold_study``), and
Milestone 16's D15 reading on the same study.

Seeded tests with controls: which decisions count and how they group into goal packets; the
three ways of choosing on stub selectors whose answer is known (one driven by the goal latent,
one by the goal feature, one by neither); the bands; the reading rule at each of its
boundaries; and the whole study on synthetic shards with tiny models, whose flight choices,
computed here decision by decision as the fast loop makes them, the study repeats. Control:
flight choices that the selector did not make are not repeated, and the study gives no
verdict. For D15: its rule at each boundary, the models' names, the label agreement, and the
study with run 5's round 0 beside a candidate that never holds (control: one trained on every
decision gets no verdict), with the audit of the training shards' flag."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from conftest import rng_for

from brain_vpa.association.projectors import GoalProjector, on_the_bus
from brain_vpa.contracts import InterfaceSpec
from brain_vpa.embodiments.quadrotor import planar_goal_features
from brain_vpa.eval import camera_study as cs
from brain_vpa.eval import hold_study as hs
from brain_vpa.models import ModelConfig, SubcorticalModels
from brain_vpa.training.common import save_models


# -- which decisions count, and their packets ---------------------------------------------------
def test_kept_decisions_and_their_packets() -> None:
    """A decision counts with a waypoint and no fast-loop hold, and in the learner set only where
    the learner drove; decisions with one snapshot and one waypoint share a packet. Control: a
    learner episode without its driver flags is refused."""
    t = 8
    waypoint = np.tile(np.array([3.0, 1.0, 1.5, 0.2], dtype=np.float32), (t, 1))
    waypoint[1] = np.nan
    waypoint[5:] = [6.0, 1.0, 1.5, 0.2]
    arrays: dict[str, Any] = {
        "waypoint": waypoint,
        "x_hold": np.array([0, 0, 1, 0, 0, 0, 0, 0], dtype=bool),
        "x_expert_drove": np.array([0, 0, 0, 1, 0, 0, 0, 0], dtype=bool),
        "snapshot": np.array([0, 0, 0, 0, 0, 0, 6, 6], dtype=np.int64),
    }
    assert hs.kept_decisions(arrays, learner=True).tolist() == [0, 4, 5, 6, 7]
    assert hs.kept_decisions(arrays, learner=False).tolist() == [0, 3, 4, 5, 6, 7]
    rows = hs.kept_decisions(arrays, learner=False)
    packet, snap, points = hs.packet_keys(arrays["snapshot"], waypoint, rows)
    assert len(snap) == 3  # (0, first waypoint), (0, second), (6, second)
    groups = {tuple(rows[packet == p].tolist()) for p in range(3)}
    assert groups == {(0, 3, 4), (5,), (6, 7)}
    for p in range(3):
        first = rows[packet == p][0]
        assert snap[p] == arrays["snapshot"][first]
        assert np.array_equal(points[p], waypoint[first])
    del arrays["x_hold"]
    assert hs.kept_decisions(arrays, learner=False).tolist() == [0, 2, 3, 4, 5, 6, 7]
    del arrays["x_expert_drove"]
    with pytest.raises(ValueError, match="x_expert_drove"):
        hs.kept_decisions(arrays, learner=True)
    empty = hs.packet_keys(arrays["snapshot"], waypoint, np.zeros(0, dtype=np.int64))
    assert [a.shape[0] for a in empty] == [0, 0, 0]


def test_swap_partners_are_another_packet_drawn_apart_from_e1() -> None:
    """Every packet takes another's goal, the same for one seed, from its own stream (not E1's
    swap); one packet has no other."""
    for n in (2, 3, 17, 400):
        partners = hs.swap_partners(n, 0)
        assert partners is not None and not np.any(partners == np.arange(n))
        assert sorted(partners.tolist()) == list(range(n))
    assert not np.array_equal(np.asarray(hs.swap_partners(40, 0)), np.asarray(cs.swap_order(40, 0)))
    assert hs.swap_partners(1, 0) is None


def test_bands_include_their_lower_edge() -> None:
    edges = hs.OFFSET_EDGES_M
    values = np.array([0.0, 0.1999, 0.2, 0.4999, 0.5, 0.9999, 1.0, 7.0])
    assert hs.band_index(values, edges).tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    assert hs.band_index(np.array([0.149, 0.15, 0.5]), hs.SPEED_EDGES_MPS).tolist() == [0, 1, 2]
    rows = {
        "offset_m": np.array([0.3499, 0.35, 1.3, 1.3001]),
        "speed_mps": np.zeros(4),
        "label": np.zeros(4, dtype=np.int64),
        "u": np.zeros((4, 3), dtype=np.int64),
        "p_hold": np.ones((4, 3), dtype=np.float32),
    }
    assert hs.hold_tables(rows)["rule"]["n"] == 2  # the rule's band is closed


# -- the three ways, on stub selectors ------------------------------------------------------------
def _stub_rows(select: hs.Select, n_packets: int = 60, per: int = 5) -> dict[str, Any]:
    """Decisions 0.35-1.3 m from their waypoints in ``n_packets`` packets, each latent near its
    packet's goal latent (in all but the first coordinate, which alternates in sign), a live
    forward distance in the band and a snapshot feature far away (5 m), chosen by ``select``
    three ways."""
    rng = rng_for(31, 1)
    d = 8
    goals = rng.normal(size=(n_packets, d)).astype(np.float32)
    packet = np.repeat(np.arange(n_packets), per)
    k = packet.shape[0]
    z = (goals[packet] + 0.05 * rng.normal(size=(k, d))).astype(np.float32)
    z[:, 0] = np.where(np.arange(k) % 4 == 0, 1.0, -1.0)
    offset = rng.uniform(0.36, 1.29, size=k)
    live = np.column_stack([offset, np.zeros(k), np.zeros(k), np.zeros(k)]).astype(np.float32)
    frozen = live.copy()
    frozen[:, 0] = 5.0
    partners = hs.swap_partners(n_packets, 0)
    assert partners is not None
    u, p_hold = hs.variant_choices(
        select,
        z,
        goals[packet],
        goals[partners[packet]],
        np.zeros(4, dtype=np.float32),
        live,
        frozen,
    )
    assert np.all((p_hold >= 0.0) & (p_hold <= 1.0))
    return {
        "offset_m": offset,
        "speed_mps": np.full(k, 0.3),
        "label": np.ones(k, dtype=np.int64),
        "u": u,
        "p_hold": p_hold,
    }


def _logits(hold: np.ndarray) -> np.ndarray:
    """Hold where ``hold`` is true, forward otherwise."""
    out = np.zeros((hold.shape[0], 6))
    out[:, hs.HOLD] = np.where(hold, 5.0, -5.0)
    return out


@pytest.mark.parametrize(
    ("cue", "reading"),
    [
        ("latent", "the goal latent drives the early holds"),
        ("feature", "the goal feature drives them"),
        ("neither", "the cue lies elsewhere"),
    ],
)
def test_stub_selectors_give_their_own_reading(cue: str, reading: str) -> None:
    """A selector that holds where ``z_t`` lies near its goal latent ("arrived") moves when the
    goal latent is swapped, one that holds within a metre of the waypoint (the live goal
    feature) moves when it is frozen, and one that holds on ``z_t`` alone moves under neither:
    the rule reads each one so, and each variant releases the holds it should."""

    def select(z: Any, z_goal: Any, c_text: Any, feature: Any) -> np.ndarray:
        if cue == "latent":
            near = np.linalg.norm(np.asarray(z)[:, 1:] - np.asarray(z_goal)[:, 1:], axis=1)
            return _logits(near < 1.0)
        if cue == "feature":
            return _logits(np.asarray(feature)[:, 0] < 1.0)
        return _logits(np.asarray(z)[:, 0] > 0.0)

    rule = hs.hold_tables(_stub_rows(select))["rule"]
    assert rule["n"] == 300 and rule["flight"] >= hs.MIN_RATE
    verdict = hs.hold_verdict({"it0": rule, "it1": rule}, 1.0)
    assert verdict.startswith(reading), verdict
    assert ("goal latent drives" in verdict) == (cue == "latent")
    assert ("goal feature drives" in verdict) == (cue == "feature")
    assert rule["swapped_releases"] == (1.0 if cue == "latent" else 0.0)
    assert rule["frozen_releases"] == (1.0 if cue == "feature" else 0.0)


def test_a_swap_that_moves_holds_between_decisions_keeps_the_rate() -> None:
    """Why the tables carry the released share beside the rate: a selector that holds on its
    goal latent's own sign keeps the rate when goals of the other sign are swapped in, though
    every hold moves; the rule reads no change, and the released share shows the move."""

    def select(z: Any, z_goal: Any, c_text: Any, feature: Any) -> np.ndarray:
        return _logits(np.asarray(z_goal)[:, 1] > 0.0)

    rows = _stub_rows(select)
    rule = hs.hold_tables(rows)["rule"]
    assert abs(rule["swapped"] - rule["flight"]) < hs.DRIVES * rule["flight"]
    assert rule["swapped_releases"] > 0.3
    assert hs.hold_verdict({"it0": rule, "it1": rule}, 1.0).startswith("the cue lies elsewhere")


# -- the rule ---------------------------------------------------------------------------------
def test_the_hold_rule_at_its_boundaries() -> None:
    """Reproduction 0.9, 100 decisions and a hold rate of 0.05 in the band, and a change of half
    the flight's rate for both rounds."""

    def rec(n: int = 200, flight: float = 0.4, swapped: float = 0.4, frozen: float = 0.4) -> Any:
        return {"n": n, "flight": flight, "swapped": swapped, "frozen": frozen}

    both = {"it0": rec(swapped=0.2), "it1": rec(swapped=0.6)}
    assert hs.hold_verdict(both, 0.9).startswith("the goal latent drives")
    assert hs.hold_verdict(both, 0.8999).startswith("no verdict: offline")
    assert hs.hold_verdict(both, None).startswith("undecided")
    one = {"it0": rec(swapped=0.2), "it1": rec(swapped=0.2001)}
    assert hs.hold_verdict(one, 1.0).startswith("the cue lies elsewhere")
    assert hs.hold_verdict({"it0": rec(frozen=0.0), "it1": rec(frozen=0.8)}, 1.0).startswith(
        "the goal feature drives"
    )
    both_cues = {"it0": rec(swapped=0.2, frozen=0.6), "it1": rec(swapped=0.6, frozen=0.2)}
    verdict = hs.hold_verdict(both_cues, 1.0)
    assert "goal latent drives" in verdict and "goal feature drives" in verdict
    assert hs.hold_verdict({"it0": rec(n=100), "it1": rec()}, 1.0).startswith("the cue")
    assert hs.hold_verdict({"it0": rec(n=99), "it1": rec()}, 1.0).startswith("no verdict: too few")
    low = {"it0": rec(flight=0.05, swapped=0.025), "it1": rec(flight=0.05, swapped=0.025)}
    assert hs.hold_verdict(low, 1.0).startswith("the goal latent drives")
    lower = {"it0": rec(flight=0.0499, swapped=0.0), "it1": rec(flight=0.05, swapped=0.0)}
    assert hs.hold_verdict(lower, 1.0).startswith("no verdict: too few")
    assert hs.hold_verdict({"it0": rec(), "it1": None}, 1.0).startswith("undecided")
    assert hs.hold_verdict({"it0": rec(), "it1": {"n": 0, "flight": None}}, 1.0).startswith(
        "undecided"
    )


# -- the whole study ----------------------------------------------------------------------------
def _round_models(spec: InterfaceSpec, tiny_cfg: ModelConfig, seed: int) -> SubcorticalModels:
    torch.manual_seed(seed)
    models = SubcorticalModels(spec, tiny_cfg)
    projector = GoalProjector(spec.d_text, spec.d_latent, hidden=16, d_goal=spec.d_goal_feature)
    torch.nn.init.normal_(projector.fc2.weight, std=0.5)  # goals that differ from the snapshot
    models.goal_projector = projector
    return models.eval()


def _episode(directory: Path, name: str, spec: InterfaceSpec, group: int, *, learner: bool) -> None:
    """An episode as brain-vpa-collect writes it, reduced to what E2 reads: an approach from
    3 m to the waypoint and past it, a re-plan (a new snapshot) half-way, a second waypoint for
    the last decisions, some fast-loop holds and, in the learner set, some decisions the expert
    drove."""
    rng = rng_for(group, 0)
    t = 48
    views = rng.integers(0, 256, size=(t, spec.n_views, *spec.obs_shape), dtype=np.uint8)
    x = np.linspace(-3.0, 0.4, t)
    pose = np.column_stack([x, 0.05 * np.sin(x), np.full(t, 1.5), np.zeros(t)]).astype(np.float32)
    waypoint = np.tile(np.array([0.0, 0.0, 1.5, 0.1], dtype=np.float32), (t, 1))
    waypoint[40:] = [2.0, 0.5, 1.5, 0.3]
    state = np.zeros((t, spec.d_state), dtype=np.float32)
    state[:, 0] = 0.6
    state[:, list(spec.goal_state_idx)] = planar_goal_features(pose, waypoint)
    snapshot = np.where(np.arange(t) < 24, 0, 24).astype(np.int64)
    x_hold = np.zeros(t, dtype=bool)
    x_hold[[5, 30]] = True
    expert = np.zeros(t, dtype=bool)
    if learner:
        expert[[7, 8, 9]] = True
    np.savez_compressed(
        directory / f"{name}.npz",
        views=views,
        state=state,
        pose=pose,
        waypoint=waypoint,
        snapshot=snapshot,
        c_text=rng.normal(size=spec.d_text).astype(np.float16).astype(np.float32),
        u=rng.integers(0, 6, size=t).astype(np.int64),
        milestone=np.full(t, t - 1, dtype=np.int64),
        x_hold=x_hold,
        x_expert_drove=expert,
        x_u_learner=np.zeros(t, dtype=np.int64),
    )


@torch.no_grad()
def _flight_choices(models: SubcorticalModels, path: Path) -> np.ndarray:
    """The selector's choice at every decision of one episode, one decision at a time as the
    fast loop makes it: ``z_t``; the goal its packet's snapshot gives through ``P_down`` (the
    snapshot and the goal rounded as the buses carry them); the live goal slots of ``S_t``."""
    spec = models.spec
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    latents = cs.encode_views(models, arrays["views"])
    projector = models.goal_projector
    assert projector is not None
    code = torch.from_numpy(arrays["c_text"])[None]
    out = np.zeros(arrays["state"].shape[0], dtype=np.int64)
    for t in range(out.shape[0]):
        snap = int(arrays["snapshot"][t])
        feature = planar_goal_features(arrays["pose"][snap][None], arrays["waypoint"][t][None])
        goal = projector(
            code,
            on_the_bus(torch.from_numpy(latents[snap][None]), spec),
            torch.from_numpy(np.asarray(feature, dtype=np.float32)),
        )
        logits = models.selector(
            torch.from_numpy(latents[t][None]),
            on_the_bus(goal, spec),
            code,
            torch.from_numpy(arrays["state"][t][None][:, list(spec.goal_state_idx)]),
        )
        out[t] = int(torch.argmax(logits[0]).item())
    return out


def _layout(root: Path, spec: InterfaceSpec, tiny_cfg: ModelConfig) -> Path:
    run5 = root / "run5"
    for name, seed in (("it0", 11), ("it1", 12)):
        target = run5 / "runs" / name / "stage2"
        target.mkdir(parents=True)
        save_models(_round_models(spec, tiny_cfg, seed), target / "best.pt")
    (run5 / "data" / "dagger").mkdir(parents=True)
    (run5 / "data" / "cal").mkdir(parents=True)
    for k in range(3):
        _episode(run5 / "data" / "dagger", f"dagger-it1-{k}", spec, 40 + k, learner=True)
        _episode(run5 / "data" / "dagger", f"dagger-it0-{k}", spec, 50 + k, learner=True)
    for k in range(2):
        _episode(run5 / "data" / "cal", f"dagger-cal-{k}", spec, 60 + k, learner=False)
    # The learner's choices in flight: the round-0 selector's, decision by decision.
    models, _ = cs.load_encoder(run5 / "runs" / "it0" / "stage2" / "best.pt", _cpu())
    for path in sorted((run5 / "data" / "dagger").glob("dagger-it1-*.npz")):
        with np.load(path) as z:
            arrays = {k: z[k] for k in z.files}
        arrays["x_u_learner"] = _flight_choices(models, path)
        np.savez_compressed(path, **arrays)
    return run5


def _cpu() -> Any:
    from brain_vpa.runtime.placement import InferencePlacement

    return InferencePlacement(device="cpu", precision="fp32")


def _args(root: Path, run5: Path, out: str, *extra: str) -> list[str]:
    return ["--out", str(root / out), "--run5", str(run5), "--threads", "2", *extra]


def test_e2_on_synthetic_shards_repeats_the_flight_choices(
    tmp_path: Path, spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    """The study counts the right decisions of each set (the round-1 shards only, no hold, the
    learner driving), repeats every flight choice of the round-0 selector, tables both rounds
    three ways and reads D13. A rerun keeps its units; another seed is refused. Control: flight
    choices it did not make are not repeated, and no verdict is given."""
    run5 = _layout(tmp_path, spec, tiny_cfg)
    assert hs.main(_args(tmp_path, run5, "e2")) == 0, (tmp_path / "e2" / "study.log").read_text()
    out = tmp_path / "e2"
    summary = json.loads((out / "summary.json").read_text())
    assert summary["sets"]["learner"]["episodes"] == 3  # dagger-it1 only
    assert summary["sets"]["learner"]["decisions"] == 3 * (48 - 2 - 3)
    assert summary["sets"]["held-out"]["decisions"] == 2 * (48 - 2)
    assert summary["reproduction"]["share"] == 1.0
    assert summary["reproduction"]["decisions"] == 3 * 43
    for r in hs.ROUNDS:
        for name in hs.SETS:
            table = summary["tables"][r][name]
            assert sum(rec["n"] for rec in table["offset"]) == summary["sets"][name]["decisions"]
            assert table["rule"]["n"] == sum(rec["n"] for rec in table["speed_in_rule"])
    unit = np.load(out / "decide" / "learner" / "dagger-it1-0.npz")
    assert 5 not in unit["rows"] and 8 not in unit["rows"]
    assert unit["it0/u"].shape == (43, 3) and bool(unit["swapped"])
    goals = np.load(out / "goals" / "learner" / "dagger-it1-0.npz")
    assert goals["snap"].tolist() == [0, 24, 24]  # three packets: a re-plan, a new waypoint
    assert summary["verdict"] == hs.hold_verdict(
        {r: summary["tables"][r]["learner"]["rule"] for r in hs.ROUNDS},
        summary["reproduction"]["share"],
    )
    text = (out / "summary.txt").read_text()
    assert text.startswith("M15 E2") and "READING E2 (D13)" in text
    # A rerun keeps every unit; a changed seed meets the first start's swap and is refused.
    stamp = (out / "decide" / "learner" / "dagger-it1-0.npz").stat().st_mtime_ns
    assert hs.main(_args(tmp_path, run5, "e2")) == 0
    assert (out / "decide" / "learner" / "dagger-it1-0.npz").stat().st_mtime_ns == stamp
    assert hs.main(_args(tmp_path, run5, "e2", "--seed", "1")) == 2
    assert "differ from this directory's first start" in (out / "study.log").read_text()
    # Control: flight choices the round-0 selector did not make.
    for path in sorted((run5 / "data" / "dagger").glob("dagger-it1-*.npz")):
        with np.load(path) as z:
            arrays = {k: z[k] for k in z.files}
        arrays["x_u_learner"] = (arrays["x_u_learner"] + 1) % 6
        np.savez_compressed(path, **arrays)
    assert hs.main(_args(tmp_path, run5, "e2-control")) == 0
    control = json.loads((tmp_path / "e2-control" / "summary.json").read_text())
    assert control["reproduction"]["share"] == 0.0
    assert control["verdict"].startswith("no verdict: offline the round-0 selector")
    assert math.isclose(
        control["tables"]["it0"]["learner"]["rule"]["flight"] or 0.0,
        summary["tables"]["it0"]["learner"]["rule"]["flight"] or 0.0,
    )


# -- D15 (Milestone 16) -------------------------------------------------------------------------
def test_the_d15_rule_at_its_boundaries() -> None:
    """Half of the base's hold rate and an agreement drop of 0.01, both inclusive; the round-0
    reproduction guard; the candidate's record. Controls: just past either bar keeps run 5's
    Stage 2, and a candidate trained on every decision gets no verdict."""

    def rule(base: float, cand: float) -> Any:
        return {"it0": {"n": 300, "flight": base}, "d15": {"n": 300, "flight": cand}}

    def agree(base: float, cand: float) -> Any:
        return {"it0": {"n": 500, "share": base}, "d15": {"n": 500, "share": cand}}

    def read(
        r: Any, a: Any, reproduction: float | None = 1.0, trained: str | None = "active"
    ) -> str:
        return hs.d15_verdict("it0", "d15", r, a, reproduction, trained)

    assert hs.D15_HOLD_SHARE == 0.5 and hs.D15_AGREEMENT_DROP == 0.01
    assert read(rule(0.119, 0.0595), agree(0.80, 0.79)).startswith("adopt: ")
    assert read(rule(0.119, 0.0596), agree(0.80, 0.79)).startswith("keep run 5's Stage 2 (the hold")
    assert read(rule(0.119, 0.03), agree(0.80, 0.7899)).startswith(
        "keep run 5's Stage 2 (the agreement"
    )
    both = read(rule(0.119, 0.07), agree(0.80, 0.70))
    assert both.startswith("keep") and "hold rate is above" in both and "agreement drops" in both
    assert read(rule(0.119, 0.0), agree(0.80, 0.85)).startswith("adopt")  # agreement may rise
    assert read(rule(0.119, 0.0), agree(0.8, 0.8), reproduction=0.9).startswith("adopt")
    assert read(rule(0.119, 0.0), agree(0.8, 0.8), reproduction=0.8999).startswith("no verdict")
    assert read(rule(0.119, 0.0), agree(0.8, 0.8), reproduction=None).startswith("undecided")
    assert read(rule(0.119, 0.0), agree(0.8, 0.8), trained="all").startswith(
        "no verdict: d15's selector was trained on 'all'"
    )
    assert read({"it0": {"n": 0, "flight": None}, "d15": None}, agree(0.8, 0.8)).startswith(
        "undecided: no learner decision in the rule's band for it0"
    )
    assert read(rule(0.1, 0.0), {"it0": {"n": 0, "share": None}}).startswith(
        "undecided: no held-out decision"
    )


def test_the_flag_audit_counts_where_the_derivation_can_be_wrong() -> None:
    """Over all decisions and the sampled ones: the hold labels, those the runtime held (derived
    to have no active milestone), those of them held at L3 (the derivation's only possible
    errors), the hold labels the runtime did not hold, and the disagreements with a recorded
    flag. Control: a shard without ``x_hold`` has nothing to audit."""
    u = np.array([1, 0, 0, 1, 0, 0, 0, 2])
    arrays: dict[str, Any] = {
        "u": u,
        "x_hold": np.array([0, 1, 1, 1, 0, 1, 1, 0], dtype=bool),
        "x_level": np.array([0, 3, 0, 3, 0, 0, 4, 0]),
        "milestone_active": np.array([1, 1, 0, 1, 1, 0, 0, 1], dtype=bool),
    }
    audit = hs.flag_audit(arrays, reach=3)
    assert audit["all"] == {
        "decisions": 8,
        "hold_labels": 5,
        "derived_inactive": 4,
        "derived_inactive_at_l3": 1,
        "unheld_hold_labels": 1,
        "recorded_differs": 1,
    }
    assert audit["sampled"] == {
        "decisions": 5,
        "hold_labels": 3,
        "derived_inactive": 2,
        "derived_inactive_at_l3": 1,
        "unheld_hold_labels": 1,
        "recorded_differs": 1,
    }
    del arrays["milestone_active"]
    assert hs.flag_audit(arrays, reach=3)["all"]["recorded_differs"] == 0
    assert hs.flag_audit({"u": u}, reach=3) == {}


def test_model_names_and_the_label_agreement() -> None:
    names = hs.model_names(["it0"], ["d15=/runs/d15/stage2"])
    assert list(names) == ["it0", "d15"] and names["it0"] is None
    assert names["d15"] == Path("/runs/d15/stage2")
    assert list(hs.model_names(["it0", "it1"], [])) == ["it0", "it1"]
    for bad, message in (
        ((["it0"], ["it0=/x"]), "twice"),
        ((["it0"], ["d/15=/x"]), "letters"),
        ((["it0"], ["d15"]), "NAME=PATH"),
        (([], []), "no model"),
    ):
        with pytest.raises(ValueError, match=message):
            hs.model_names(*bad)
    u = np.array([[0, 1, 1], [2, 0, 0], [3, 3, 3], [4, 4, 0]])
    assert hs.label_agreement(u, np.array([0, 2, 1, 4])) == {"n": 4, "share": 0.75}
    assert hs.label_agreement(np.zeros((0, 3), dtype=np.int64), np.zeros(0)) == {
        "n": 0,
        "share": None,
    }


def _candidate(run5: Path, target: Path, *, record: str, never_hold: bool) -> Path:
    """Run 5's round-0 models saved as a retrain would be: the same encoder and ``P_down``, the
    record ``record`` and, with ``never_hold``, a hold logit far below the others."""
    models, _ = cs.load_encoder(run5 / "runs" / "it0" / "stage2" / "best.pt", _cpu())
    if never_hold:
        with torch.no_grad():
            models.selector.head.bias[hs.HOLD] -= 1.0e4
    models.selector_decisions = record
    target.mkdir(parents=True)
    save_models(models, target / "models.pt")
    return target


def test_d15_reads_a_candidate_beside_run5s_round_0(
    tmp_path: Path, spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    """With run 5's round 0 and a candidate on the same decisions: round 0 repeats its flight
    choices, the candidate's tables show it never holds, its label agreement is tabled, and the
    reading is D15's rule on these numbers (E2's own reading needs both rounds). The audit counts
    the training shards' derived flag. A start with other models in the same directory is
    refused. Control: a candidate trained on every decision gets no verdict."""
    run5 = _layout(tmp_path, spec, tiny_cfg)
    training = tmp_path / "d15-data"
    training.mkdir()
    for path in sorted((run5 / "data" / "dagger").glob("dagger-it0-*.npz")):
        (training / path.name).symlink_to(path)
    # The block audits before the candidate exists: that start records no models.
    early = _args(tmp_path, run5, "study", "--rounds", "it0", "--stages", "audit")
    assert hs.main([*early, "--training-data", str(training)]) == 0
    assert (tmp_path / "study" / "audit.json").is_file()
    assert not (tmp_path / "study" / "models.json").exists()
    cand = _candidate(run5, tmp_path / "d15" / "stage2", record="active", never_hold=True)
    extra = ["--rounds", "it0", "--checkpoint", f"d15={cand}", "--compare", "it0:d15"]
    args = _args(tmp_path, run5, "study", *extra, "--training-data", str(training))
    assert hs.main(args) == 0, (tmp_path / "study" / "study.log").read_text()
    out = tmp_path / "study"
    summary = json.loads((out / "summary.json").read_text())
    assert list(summary["tables"]) == ["it0", "d15"]
    assert summary["models"]["d15"]["selector_decisions"] == "active"
    # This layout's round 0 is untrained (no Stage 2 record); run 5's carry none and read "all".
    assert summary["models"]["it0"]["selector_decisions"] is None
    assert summary["reproduction"]["share"] == 1.0
    for name in hs.SETS:
        table = summary["tables"]["d15"][name]
        assert all(rec["flight"] in (0.0, None) for rec in table["offset"])
        assert summary["agreement"]["d15"][name]["n"] == summary["sets"][name]["decisions"]
    assert summary["verdict"] is None
    rule = {r: summary["tables"][r]["learner"]["rule"] for r in ("it0", "d15")}
    held_out = {r: summary["agreement"][r]["held-out"] for r in ("it0", "d15")}
    assert summary["d15"]["verdict"] == hs.d15_verdict("it0", "d15", rule, held_out, 1.0, "active")
    assert summary["d15"]["bar_hold"] == pytest.approx(0.5 * rule["it0"]["flight"])
    # The audit: the derived flag of the round-0 shards, counted by hand.
    expected = dict.fromkeys(("decisions", "hold_labels", "derived_inactive"), 0)
    for path in sorted(training.glob("*.npz")):
        with np.load(path) as z:
            u, held = z["u"][: len(z["u"]) - 16], z["x_hold"][: len(z["u"]) - 16]
        expected["decisions"] += len(u)
        expected["hold_labels"] += int(np.sum(u == 0))
        expected["derived_inactive"] += int(np.sum((u == 0) & held))
    audit = summary["audit"]
    assert audit["episodes"] == 3 and audit["without_x_hold"] == 0
    assert {k: audit["sampled"][k] for k in expected} == expected
    assert audit["sampled"]["derived_inactive_at_l3"] == 0  # no x_level: no level recorded
    text = (out / "summary.txt").read_text()
    assert "READING E2 (D13): not read here" in text and "READING D15 (d15 against it0): " in text
    assert "D15's flag on the training shards (3 episodes" in text
    # The same directory with another candidate is refused; its units stay as they were.
    other = _candidate(run5, tmp_path / "other" / "stage2", record="active", never_hold=False)
    moved = _args(tmp_path, run5, "study", "--rounds", "it0", "--checkpoint", f"d15={other}")
    assert hs.main([*moved, "--compare", "it0:d15"]) == 2
    assert "differ from this directory's first start" in (out / "study.log").read_text()
    with pytest.raises(SystemExit, match="--compare"):
        hs.main(_args(tmp_path, run5, "study", "--rounds", "it0", "--compare", "it0:d15"))
    # Control: a candidate whose selector trained on every decision.
    plain = _candidate(run5, tmp_path / "plain" / "stage2", record="all", never_hold=True)
    control = ["--rounds", "it0", "--checkpoint", f"d15={plain}", "--compare", "it0:d15"]
    assert (
        hs.main(_args(tmp_path, run5, "control", *control, "--stages", "goals,decide,summary")) == 0
    )
    verdict = json.loads((tmp_path / "control" / "summary.json").read_text())["d15"]["verdict"]
    assert verdict.startswith("no verdict: d15's selector was trained on 'all'")
