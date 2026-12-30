# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 15, E2: why the learner's selector holds early (J32), offline, on run 5's data.

In run 5's evaluations 8 of the learner's 15 failures were held by its own selector 0.35-1.3 m
from the waypoint (J32). The selector (Eq. 3) reads the latent ``z_t``, the milestone's goal
latent (``P_down``'s, G1), the instruction code and the live goal feature (the waypoint in the
vehicle's yaw frame). This module asks which of these inputs carries the early holds, before
Stage 2 is changed (M15's D13). With no flight, run 5's Stage 2 selectors of both rounds
(``runs/<round>/stage2``, each with its own encoder and ``P_down``) choose at every decision of
two sets:

* **learner**: the round-1 collection (``data/dagger/dagger-it1-*``), where the round-0 learner
  drove and the expert labelled, at the decisions where the learner drove and the fast loop
  consulted its selector;
* **held-out**: run 5's held-out episodes (``data/cal``), where the expert drove.

A decision counts if its milestone has a waypoint and the fast loop did not hold (``x_hold``,
where the selector is not consulted); in the learner set also if the learner drove
(``x_expert_drove``). Each choice is made three ways:

* **flight**: as in flight and in Stage 2's training, the goal of the decision's goal packet,
  ``P_down(c_text, z_snap, g)`` with the packet's snapshot latent and the goal feature its
  waypoint has at the snapshot pose, both as the buses carry them (FP16), and the live goal
  feature (``S_t``'s goal slots);
* **swapped**: the goal latent of another packet of the same set (:func:`swap_partners`, a
  cyclic shift of a seeded order), the rest as in flight;
* **frozen**: the goal feature held at its value at the snapshot pose, the rest as in flight.

A goal packet is a decision's snapshot frame and waypoint (:func:`packet_keys`): the runtime's
composer projects one goal per milestone of a packet, from the packet's snapshot. ``P_down``
runs where its weights are (the CPU, as in the runtime) and the selector on ``--device`` in
FP32, as run 5 flew. The choice is the selector's argmax over every primitive: the scripted
planner of the SITL missions enables them all.

**Reading rule** (M15's D13, approved 2026-12-28), on the learner set, per round, in the rule's
band ``RULE_BAND_M`` of the horizontal distance to the waypoint, with the hold rate the share of
decisions whose choice is the hold primitive:

* the goal latent drives the early holds if swapping it changes the hold rate by ``DRIVES`` of
  the flight's rate or more, for both rounds;
* the goal feature drives them if freezing it does;
* otherwise the cue lies elsewhere (the labels or the latent ``z_t``), and Stage 2's data is
  looked at next.

No verdict unless the offline choices reproduce the flight's: the round-0 selector's flight
choice equals the one it made in flight (``x_u_learner``) at ``REPRODUCE`` of the learner set's
decisions or more; and none for a round with fewer than ``MIN_DECISIONS`` decisions in the band
or a flight hold rate there below ``MIN_RATE``. Hold rates are also tabled by distance band
(``OFFSET_EDGES_M``) and, inside the rule's band, by speed (``SPEED_EDGES_MPS``), beside the
expert labels' hold rate and the share of the flight's holds each variant releases: a swap can
move holds from one decision to another and keep the rate, which the rule reads as no change.

**D15's reading** (Milestone 16, J38, approved 2026-12-29). ``--checkpoint NAME=PATH`` adds a
Stage 2 beside run 5's rounds (``--rounds``), such as run 5's round 0 retrained with
``selector_decisions: active``, and ``--compare BASE:CAND`` reads D15 on the same decisions:
every Stage 2 of run 6 takes the option if, on the learner set in the rule's band, ``CAND``'s
hold rate as in flight is at most ``D15_HOLD_SHARE`` of ``BASE``'s, and its agreement with the
expert's labels on the held-out set's counted decisions (:func:`label_agreement`, as in flight)
is lower by at most ``D15_AGREEMENT_DROP``; otherwise run 6's Stage 2 is run 5's. The
reproduction guard above applies to run 5's round 0, and ``CAND`` must have been trained with
the option (its checkpoint's record). E2's own reading needs both of run 5's rounds.

The ``audit`` stage (with ``--training-data``, the candidate's training shards) checks D15's flag
where it was derived from ``x_hold`` (:func:`flag_audit`): the runtime holds at every decision
without an active milestone and otherwise only at an L3 wait, so the derived decisions held at L3
bound the ones it can have got wrong (an L3 wait whose expert label is the hold).

``python -m brain_vpa.eval.hold_study --out DIR --run5 RUN5 [--stages ...]`` runs ``audit goals
decide summary`` in order (each resumes: finished units are kept; a directory refuses other
models than its first start's) and prints the summary.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from ..association.projectors import on_the_bus
from ..basal_ganglia.escalation import Level
from ..contracts.packets import InterfaceSpec
from ..embodiments.rendering import GAZEBO_RENDERER
from ..models import ModelConfig, SubcorticalModels
from ..runtime.placement import InferencePlacement
from ..training.common import resolve_goal_features, resolve_spec
from ..training.data import HOLD_LABEL, derive_milestone_active
from . import camera_study as cs
from .expert import PRIMITIVE_NAMES

__all__ = [
    "D15_AGREEMENT_DROP",
    "D15_HOLD_SHARE",
    "DRIVES",
    "HOLD",
    "MIN_DECISIONS",
    "MIN_RATE",
    "REPRODUCE",
    "ROUNDS",
    "RULE_BAND_M",
    "SETS",
    "STAGES",
    "VARIANTS",
    "band_index",
    "d15_verdict",
    "flag_audit",
    "hold_rates",
    "hold_verdict",
    "kept_decisions",
    "label_agreement",
    "main",
    "model_names",
    "packet_keys",
    "swap_partners",
    "variant_choices",
]

F32 = npt.NDArray[np.float32]
F64 = npt.NDArray[np.float64]
I64 = npt.NDArray[np.int64]
B = npt.NDArray[np.bool_]

STAGES = ("audit", "goals", "decide", "summary")
ROUNDS = ("it0", "it1")
SETS = ("learner", "held-out")
VARIANTS = ("flight", "swapped", "frozen")
#: The hold primitive's token.
HOLD = PRIMITIVE_NAMES.index("hold")
#: The distance bands' inner edges [m] (bands 0-0.2, 0.2-0.5, 0.5-1 and beyond 1 m), the rule's
#: band [m] (J32's early holds) and the speed bands' inner edges [m/s].
OFFSET_EDGES_M = (0.2, 0.5, 1.0)
RULE_BAND_M = (0.35, 1.3)
SPEED_EDGES_MPS = (0.15, 0.5)
#: The reading's bars: a change of this share of the flight's hold rate; the fewest decisions
#: and the lowest flight hold rate in the rule's band for a round to be read; the share of the
#: learner set's flight choices the offline round-0 selector must repeat.
DRIVES = 0.5
MIN_DECISIONS = 100
MIN_RATE = 0.05
REPRODUCE = 0.9
#: D15's bars (J38): the candidate's hold rate in the rule's band at most this share of the
#: base's, and its held-out agreement with the expert's labels lower by at most this much.
D15_HOLD_SHARE = 0.5
D15_AGREEMENT_DROP = 0.01
#: The embodiment of run 5's flights.
EMBODIMENT = "quadrotor_px4_sitl"
#: The counts of :func:`flag_audit`, in its order.
AUDIT_KEYS = (
    "decisions",
    "hold_labels",
    "derived_inactive",
    "derived_inactive_at_l3",
    "unheld_hold_labels",
    "recorded_differs",
)
#: A model's name: a key prefix of the study's files.
NAME = re.compile(r"[A-Za-z0-9_-]+")
#: The seed word of the swap (after ``--seed``).
SWAP_STREAM = 30
#: ``S_t``'s velocity slots [m/s] (I1).
VELOCITY_SLOTS = slice(0, 3)

#: A selector as the study calls it: ``(z (K, d), z_goal (K, d), c_text (d_c,), goal feature
#: (K, d_g)) -> logits (K, N_u)``.
Select = Callable[[F32, F32, F32, F32], npt.NDArray[Any]]


# -- the study's pure parts -------------------------------------------------------------------
def kept_decisions(arrays: Mapping[str, npt.NDArray[Any]], *, learner: bool) -> I64:
    """The decisions of one episode that count (module docstring): a waypoint, no fast-loop
    hold (``x_hold``) and, in the learner set, the learner driving (``x_expert_drove``)."""
    waypoint = np.asarray(arrays["waypoint"], dtype=np.float64)
    keep = np.isfinite(waypoint).all(axis=1)
    if "x_hold" in arrays:
        keep &= ~np.asarray(arrays["x_hold"], dtype=np.bool_)
    if learner:
        if "x_expert_drove" not in arrays:
            raise ValueError("a learner episode needs x_expert_drove (who drove each decision)")
        keep &= ~np.asarray(arrays["x_expert_drove"], dtype=np.bool_)
    out: I64 = np.flatnonzero(keep).astype(np.int64)
    return out


def packet_keys(
    snapshot: npt.ArrayLike, waypoint: npt.ArrayLike, rows: npt.ArrayLike
) -> tuple[I64, I64, F32]:
    """The goal packets of decisions ``rows``: each one's packet (an index into the returned
    lists), and per packet its snapshot frame and its waypoint ``(x, y, z, yaw)``."""
    index = np.asarray(rows, dtype=np.int64).reshape(-1)
    snaps = np.asarray(snapshot, dtype=np.int64).reshape(-1)[index]
    points = np.asarray(waypoint, dtype=np.float32).reshape(-1, 4)[index]
    if index.size == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, 4), np.float32)
    keys = np.column_stack([snaps.astype(np.float64), points.astype(np.float64)])
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    return (
        inverse.reshape(-1).astype(np.int64),
        unique[:, 0].astype(np.int64),
        unique[:, 1:].astype(np.float32),
    )


def swap_partners(n: int, seed: int) -> I64 | None:
    """For each of ``n`` packets another whose goal latent replaces its own (the swapped
    variant): a cyclic shift of a seeded order, so none keeps its own; None for fewer than
    two."""
    return cs.swap_order(n, seed, stream=SWAP_STREAM)


def variant_choices(
    select: Select,
    z: F32,
    goal: F32,
    swapped: F32,
    c_text: F32,
    live: F32,
    frozen: F32,
) -> tuple[I64, F32]:
    """The choice (argmax over every primitive) and the hold probability of decisions with
    latents ``z`` ``(K, d)``, three ways (:data:`VARIANTS`): their packet's goal ``goal`` with
    the live goal feature ``live``, another packet's goal ``swapped`` with ``live``, and
    ``goal`` with the goal feature at the snapshot ``frozen``. Returns ``(K, 3)`` int64 and
    ``(K, 3)`` float32."""
    k = int(np.asarray(z).shape[0])
    u = np.zeros((k, len(VARIANTS)), dtype=np.int64)
    p_hold = np.zeros((k, len(VARIANTS)), dtype=np.float32)
    if k == 0:
        return u, p_hold
    inputs = ((goal, live), (swapped, live), (goal, frozen))
    for v, (z_goal, feature) in enumerate(inputs):
        logits = np.asarray(select(z, z_goal, c_text, feature), dtype=np.float64)
        shifted = logits - logits.max(axis=1, keepdims=True)
        p = np.exp(shifted)
        p /= p.sum(axis=1, keepdims=True)
        u[:, v] = np.argmax(logits, axis=1)
        p_hold[:, v] = p[:, HOLD]
    return u, p_hold


def band_index(values: npt.ArrayLike, edges: Sequence[float]) -> I64:
    """The band of each value: 0 below ``edges[0]``, ``i`` in ``[edges[i - 1], edges[i])``, and
    ``len(edges)`` at or above the last edge."""
    out: I64 = np.searchsorted(np.asarray(edges, dtype=np.float64), values, side="right").astype(
        np.int64
    )
    return out


def hold_rates(u: I64, p_hold: F32, label: I64, mask: B) -> dict[str, Any]:
    """Over the decisions ``mask``: their number, each variant's hold rate and mean hold
    probability, the share of the flight's holds that each other variant releases (a
    per-decision view the rate alone does not give: swapped goals can move holds between
    decisions and keep the rate), and the expert labels' hold rate (None without decisions)."""
    n = int(np.count_nonzero(mask))
    out: dict[str, Any] = {"n": n}
    held = mask & (u[:, 0] == HOLD)
    for v, name in enumerate(VARIANTS):
        out[name] = float(np.mean(u[mask, v] == HOLD)) if n else None
        out[f"{name}_p_hold"] = float(np.mean(p_hold[mask, v])) if n else None
        if v:
            out[f"{name}_releases"] = (
                float(np.mean(u[held, v] != HOLD)) if bool(held.any()) else None
            )
    out["label"] = float(np.mean(label[mask] == HOLD)) if n else None
    return out


def _band_label(edges: Sequence[float], i: int, unit: str) -> str:
    lo = 0.0 if i == 0 else edges[i - 1]
    if i == len(edges):
        return f">= {lo:g} {unit}"
    return f"{lo:g}-{edges[i]:g} {unit}"


def hold_tables(rows: Mapping[str, npt.NDArray[Any]]) -> dict[str, Any]:
    """One round's rates on one set: by distance band, in the rule's band, and by speed band
    inside the rule's band. ``rows`` holds ``offset_m``, ``speed_mps``, ``label``, ``u`` and
    ``p_hold`` of its decisions."""
    offset = np.asarray(rows["offset_m"], dtype=np.float64)
    speed = np.asarray(rows["speed_mps"], dtype=np.float64)
    label = np.asarray(rows["label"], dtype=np.int64)
    u = np.asarray(rows["u"], dtype=np.int64).reshape(-1, len(VARIANTS))
    p_hold = np.asarray(rows["p_hold"], dtype=np.float32).reshape(-1, len(VARIANTS))
    bands = band_index(offset, OFFSET_EDGES_M)
    rule = (offset >= RULE_BAND_M[0]) & (offset <= RULE_BAND_M[1])
    speeds = band_index(speed, SPEED_EDGES_MPS)
    return {
        "offset": [
            {
                "band": _band_label(OFFSET_EDGES_M, i, "m"),
                **hold_rates(u, p_hold, label, bands == i),
            }
            for i in range(len(OFFSET_EDGES_M) + 1)
        ],
        "rule": {
            "band": f"{RULE_BAND_M[0]:g}-{RULE_BAND_M[1]:g} m",
            **hold_rates(u, p_hold, label, rule),
        },
        "speed_in_rule": [
            {
                "band": _band_label(SPEED_EDGES_MPS, i, "m/s"),
                **hold_rates(u, p_hold, label, rule & (speeds == i)),
            }
            for i in range(len(SPEED_EDGES_MPS) + 1)
        ],
    }


def _changes(flight: float, other: float) -> bool:
    """Whether ``other`` differs from ``flight`` by ``DRIVES`` of ``flight`` or more."""
    return abs(other - flight) >= DRIVES * flight - 1e-12


def hold_verdict(rule: Mapping[str, Mapping[str, Any] | None], reproduction: float | None) -> str:
    """E2's rule (D13) on the learner set's rule band, per round: ``rule[round]`` holds ``n``
    and the hold rates ``flight``, ``swapped`` and ``frozen``; ``reproduction`` is the share of
    the round-0 selector's flight choices repeated offline (module docstring)."""
    if reproduction is None:
        return "undecided: no learner decision to reproduce the flight's choices on"
    if reproduction < REPRODUCE:
        return (
            f"no verdict: offline the round-0 selector repeats only {reproduction:.3f} of its "
            f"choices in flight (needs {REPRODUCE:g})"
        )
    records: dict[str, Mapping[str, Any]] = {}
    for r in ROUNDS:
        rec = rule.get(r)
        if rec is not None and rec.get("flight") is not None:
            records[r] = rec
    missing = [r for r in ROUNDS if r not in records]
    if missing:
        return f"undecided: no learner decision in the rule's band for {', '.join(missing)}"
    thin = [
        f"{r} ({rec['n']} decisions, flight hold rate {float(rec['flight']):.3f})"
        for r, rec in records.items()
        if int(rec["n"]) < MIN_DECISIONS or float(rec["flight"]) < MIN_RATE
    ]
    if thin:
        return (
            f"no verdict: too few holds to read in {RULE_BAND_M[0]:g}-{RULE_BAND_M[1]:g} m for "
            f"{'; '.join(thin)} (needs {MIN_DECISIONS} decisions and {MIN_RATE:g})"
        )
    text = "; ".join(
        f"{r} flight {float(rec['flight']):.3f}, swapped {float(rec['swapped']):.3f}, frozen "
        f"{float(rec['frozen']):.3f}"
        for r, rec in records.items()
    )
    latent = all(_changes(float(rec["flight"]), float(rec["swapped"])) for rec in records.values())
    feature = all(_changes(float(rec["flight"]), float(rec["frozen"])) for rec in records.values())
    readings = []
    if latent:
        readings.append("the goal latent drives the early holds (swapping it moves the rate)")
    if feature:
        readings.append("the goal feature drives them (freezing it moves the rate)")
    if not readings:
        readings.append(
            "the cue lies elsewhere (the labels or the latent z_t): Stage 2's data is looked at "
            "next"
        )
    return "; ".join(readings) + f" ({text})"


def label_agreement(u: I64, label: I64) -> dict[str, Any]:
    """The share of decisions whose choice as in flight (``u`` ``(K, 3)``, variant 0) is the
    expert's label ``label`` ``(K,)``, and their number (the share is None without one)."""
    choice = np.asarray(u, dtype=np.int64).reshape(-1, len(VARIANTS))[:, 0]
    labels = np.asarray(label, dtype=np.int64).reshape(-1)
    n = int(labels.shape[0])
    return {"n": n, "share": float(np.mean(choice == labels)) if n else None}


def d15_verdict(
    base: str,
    cand: str,
    rule: Mapping[str, Mapping[str, Any] | None],
    agreement: Mapping[str, Mapping[str, Any] | None],
    reproduction: float | None,
    trained_on: str | None,
) -> str:
    """D15's rule (J38; module docstring): ``rule[name]`` holds ``n`` and the hold rate
    ``flight`` on the learner set's rule band, ``agreement[name]`` the held-out set's
    :func:`label_agreement`, for ``base`` and ``cand``; ``reproduction`` is the round-0
    guard's share and ``trained_on`` the candidate's ``selector_decisions`` record."""
    if reproduction is None:
        return "undecided: no learner decision to reproduce the flight's choices on"
    if reproduction < REPRODUCE:
        return (
            f"no verdict: offline the round-0 selector repeats only {reproduction:.3f} of its "
            f"choices in flight (needs {REPRODUCE:g})"
        )
    if trained_on != "active":
        return (
            f"no verdict: {cand}'s selector was trained on {trained_on!r} decisions, not "
            "selector_decisions 'active'"
        )
    rates: dict[str, float] = {}
    for name in (base, cand):
        rec = rule.get(name)
        if rec is None or rec.get("flight") is None:
            return f"undecided: no learner decision in the rule's band for {name}"
        rates[name] = float(rec["flight"])
    shares: dict[str, float] = {}
    for name in (base, cand):
        rec = agreement.get(name)
        if rec is None or rec.get("share") is None:
            return f"undecided: no held-out decision to compare {name}'s choices with the labels"
        shares[name] = float(rec["share"])
    bar = D15_HOLD_SHARE * rates[base]
    holds = rates[cand] <= bar + 1e-12
    drop = shares[base] - shares[cand]
    agrees = drop <= D15_AGREEMENT_DROP + 1e-12
    text = (
        f"hold rate {RULE_BAND_M[0]:g}-{RULE_BAND_M[1]:g} m {rates[cand]:.3f} against "
        f"{rates[base]:.3f} (bar {bar:.3f}); held-out agreement {shares[cand]:.3f} against "
        f"{shares[base]:.3f} (drop {drop:+.3f}, bar {D15_AGREEMENT_DROP:g})"
    )
    if holds and agrees:
        return f"adopt: every Stage 2 of run 6 takes selector_decisions 'active' ({text})"
    failed = [
        reason
        for reason, ok in (
            (f"the hold rate is above {D15_HOLD_SHARE:g} of {base}'s", holds),
            ("the agreement drops by more than the bar", agrees),
        )
        if not ok
    ]
    return f"keep run 5's Stage 2 ({'; '.join(failed)}; {text})"


def flag_audit(arrays: Mapping[str, npt.NDArray[Any]], reach: int) -> dict[str, dict[str, int]]:
    """D15's flag on one training episode, over all its decisions and over the sampled ones
    (``t < T - reach``): the hold labels; those the runtime held, the decisions derived to have
    no active milestone (:func:`~brain_vpa.training.data.derive_milestone_active`); those of
    them held at L3 (``x_level``), the only ones the derivation can have got wrong; the hold
    labels the runtime did not hold (targets under both settings); and, where the shard records
    ``milestone_active``, the decisions where the record and the derivation differ. Empty
    without ``x_hold``."""
    if "x_hold" not in arrays:
        return {}
    u = np.asarray(arrays["u"], dtype=np.int64).reshape(-1)
    held = np.asarray(arrays["x_hold"], dtype=np.bool_).reshape(-1)
    inactive = ~derive_milestone_active(u, held)
    level = np.asarray(arrays.get("x_level", np.zeros(u.shape[0])), dtype=np.int64).reshape(-1)
    hold = u == HOLD_LABEL
    recorded = arrays.get("milestone_active")
    differs = (
        np.zeros(u.shape[0], dtype=np.bool_)
        if recorded is None
        else np.asarray(recorded, dtype=np.bool_).reshape(-1) == inactive
    )
    columns = (hold, inactive, inactive & (level == int(Level.L3)), hold & ~held, differs)
    out: dict[str, dict[str, int]] = {}
    for scope, end in (("all", u.shape[0]), ("sampled", max(u.shape[0] - reach, 0))):
        out[scope] = {
            "decisions": int(end),
            **{
                key: int(np.count_nonzero(column[:end]))
                for key, column in zip(AUDIT_KEYS[1:], columns, strict=True)
            },
        }
    return out


def model_names(rounds: Sequence[str], checkpoints: Sequence[str]) -> dict[str, Path | None]:
    """The study's models in order: run 5's ``rounds`` (``None``: ``runs/<round>/stage2``),
    then each ``NAME=PATH`` of ``checkpoints``; names are distinct key prefixes."""
    out: dict[str, Path | None] = {}
    entries: list[tuple[str, Path | None]] = [(r, None) for r in rounds]
    for item in checkpoints:
        given, sep, text = item.partition("=")
        if not sep or not text:
            raise ValueError(f"--checkpoint {item!r}: expected NAME=PATH")
        entries.append((given, Path(text).expanduser()))
    for name, where in entries:
        if NAME.fullmatch(name) is None:
            raise ValueError(f"model name {name!r}: use letters, digits, '_' and '-'")
        if name in out:
            raise ValueError(f"model name {name!r} given twice")
        out[name] = where
    if not out:
        raise ValueError("no model: give --rounds or --checkpoint")
    return out


# -- the study --------------------------------------------------------------------------------
def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(data, indent=1, default=_default) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON: {type(value)}")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_npz(path: Path, **arrays: npt.NDArray[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp.npz")
    with temporary.open("wb") as handle:
        np.savez(handle, **arrays)  # type: ignore[arg-type]
    os.replace(temporary, path)


def _checkpoint(directory: Path) -> Path:
    best = directory / "best.pt"
    return best if best.is_file() and best.stat().st_size else directory / "models.pt"


class Study:
    """The stages' shared state (settings, episodes, models)."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.out: Path = args.out
        self.out.mkdir(parents=True, exist_ok=True)
        self.placement = InferencePlacement(device=args.device, precision="fp32")
        self.features = resolve_goal_features(EMBODIMENT)
        self.checkpoints: dict[str, Path] = {
            name: (
                _checkpoint(args.run5 / "runs" / name / "stage2")
                if given is None
                else _checkpoint(given)
                if given.is_dir()
                else given
            )
            for name, given in args.models.items()
        }
        #: The models' names, in order.
        self.names: tuple[str, ...] = tuple(self.checkpoints)
        #: Each model's ``selector_decisions`` record (set when the models load).
        self.trained_on: dict[str, str | None] = {}
        self._models: dict[str, SubcorticalModels] | None = None

    def check_models(self) -> None:
        """Record the models (name, checkpoint, size, mtime) at the directory's first start;
        later starts must name the same, unchanged ones, or the kept units would mix them."""
        missing = [f"{n} ({p})" for n, p in self.checkpoints.items() if not p.is_file()]
        if missing:
            raise SystemExit(f"no Stage 2 checkpoint for {', '.join(missing)}")
        record = self.out / "models.json"
        now = {
            name: {
                "path": str(path),
                "size": path.stat().st_size,
                "mtime_ns": path.stat().st_mtime_ns,
            }
            for name, path in self.checkpoints.items()
        }
        if record.is_file():
            before = _read_json(record)
            if before != now:
                raise SystemExit(
                    "the models differ from this directory's first start, or a checkpoint changed "
                    f"since ({before} against {now}): use another --out"
                )
        else:
            _write_json(record, now)

    def say(self, text: str) -> None:
        """Print a line and append it to ``study.log`` at once (a stopped start keeps it)."""
        print(text, flush=True)
        with (self.out / "study.log").open("a", encoding="utf-8") as log:
            log.write(text + "\n")

    def paths(self, name: str) -> list[Path]:
        """The set's episodes (module docstring), at most ``--max-episodes``."""
        data = self.args.run5 / "data"
        if name == "learner":
            paths = sorted((data / "dagger").glob("dagger-it1-*.npz"))
        else:
            paths = sorted((data / "cal").glob("*.npz"))
        if self.args.max_episodes:
            paths = paths[: self.args.max_episodes]
        return paths

    def models(self) -> dict[str, SubcorticalModels]:
        """The study's Stage 2 models (run 5's rounds, then ``--checkpoint``s), with their
        ``P_down`` (left on the CPU)."""
        if self._models is None:
            self._models = {}
            for name, checkpoint in self.checkpoints.items():
                if not checkpoint.is_file():
                    raise SystemExit(f"no Stage 2 checkpoint for {name} at {checkpoint}")
                models, size = cs.load_encoder(checkpoint, self.placement)
                if models.renderer not in (None, GAZEBO_RENDERER):
                    raise SystemExit(
                        f"{checkpoint} was trained on renderer {models.renderer}, not Gazebo's"
                    )
                if models.goal_projector is None:
                    raise SystemExit(f"{checkpoint} holds no P_down: its selector's goals")
                self._models[name] = models
                self.trained_on[name] = models.selector_decisions
                self.say(
                    f"model {name}: {checkpoint} ({size}, {self.placement.device}; selector "
                    f"trained on {models.selector_decisions} decisions)"
                )
        return self._models

    def encode(self, models: SubcorticalModels, views: npt.NDArray[Any]) -> F32:
        batch = 128 if self.placement.device.startswith("cuda") else 32
        return cs.encode_views(models, views, batch=batch)


def _load(path: Path) -> dict[str, npt.NDArray[Any]]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


@torch.no_grad()
def compose_goals(models: SubcorticalModels, z_snap: F32, c_text: F32, feature: F32) -> F32:
    """The goal latents of packets ``(P, d)`` as the selector receives them: ``P_down`` on its
    own device and dtype (the runtime's composer), from the snapshot latents and the instruction
    code as the buses carry them, rounded as the D-bus carries the goals (FP16)."""
    projector = models.goal_projector
    if projector is None:
        raise ValueError("these models hold no P_down")
    n = int(z_snap.shape[0])
    if n == 0:
        return np.zeros((0, models.spec.d_latent), dtype=np.float32)
    weight = next(projector.parameters())
    device, dtype = weight.device, weight.dtype
    projector.eval()
    snap = on_the_bus(torch.from_numpy(np.ascontiguousarray(z_snap, dtype=np.float32)), models.spec)
    code = torch.from_numpy(np.ascontiguousarray(c_text, dtype=np.float32))[None].expand(n, -1)
    goal = projector(
        code.to(device, dtype),
        snap.to(device, dtype),
        torch.from_numpy(np.ascontiguousarray(feature, dtype=np.float32)).to(device, dtype),
    )
    rounded = on_the_bus(goal.float(), models.spec)
    out: F32 = rounded.detach().cpu().numpy().astype(np.float32)
    return out


def selector_of(models: SubcorticalModels) -> Select:
    """The models' selector as :data:`Select`, on their device and dtype."""
    weight = next(models.selector.parameters())
    device, dtype = weight.device, weight.dtype
    spec: InterfaceSpec = models.spec

    @torch.no_grad()
    def select(z: F32, z_goal: F32, c_text: F32, feature: F32) -> npt.NDArray[Any]:
        k = int(z.shape[0])
        logits = models.selector(
            torch.from_numpy(np.ascontiguousarray(z, dtype=np.float32)).to(device, dtype),
            torch.from_numpy(np.ascontiguousarray(z_goal, dtype=np.float32)).to(device, dtype),
            torch.from_numpy(np.ascontiguousarray(c_text, dtype=np.float32))[None]
            .expand(k, -1)
            .to(device, dtype),
            torch.from_numpy(np.ascontiguousarray(feature, dtype=np.float32)).to(device, dtype)
            if spec.d_goal_feature
            else None,
        )
        out: npt.NDArray[Any] = logits.float().cpu().numpy()
        return out

    return select


def stage_audit(study: Study) -> None:
    """:func:`flag_audit` summed over ``--training-data``'s shards (``audit.json``); skipped
    without it."""
    source: Path | None = study.args.training_data
    if source is None:
        study.say("audit: no --training-data (D15's training shards): skipped")
        return
    paths = sorted(source.glob("*.npz"))
    if not paths:
        raise SystemExit(f"audit: no shards in {source}")
    spec = resolve_spec(EMBODIMENT)
    reach = max(ModelConfig().nu, spec.horizon_knots)
    totals = {scope: dict.fromkeys(AUDIT_KEYS, 0) for scope in ("all", "sampled")}
    without = 0
    for path in paths:
        with np.load(path) as z:
            names = ("u", "x_hold", "x_level", "milestone_active")
            counts = flag_audit({k: z[k] for k in names if k in z.files}, reach)
        if not counts:
            without += 1
            continue
        for scope, record in counts.items():
            for key, value in record.items():
                totals[scope][key] += value
    audit = {"source": str(source), "episodes": len(paths), "without_x_hold": without, **totals}
    _write_json(study.out / "audit.json", audit)
    study.say(render_audit(audit))


def render_audit(audit: Mapping[str, Any]) -> str:
    """One paragraph on :func:`stage_audit`'s counts."""
    s = audit["sampled"]
    return (
        f"  D15's flag on the training shards ({audit['episodes']} episodes, "
        f"{audit['without_x_hold']} without x_hold): of {s['decisions']} sampled decisions, "
        f"{s['hold_labels']} carry the hold label and {s['derived_inactive']} are derived to have "
        f"no active milestone (held by the runtime); {s['derived_inactive_at_l3']} of those were "
        f"held at L3 (the most the derivation can have got wrong), {s['unheld_hold_labels']} hold "
        f"labels were not held (targets either way), {s['recorded_differs']} differ from a "
        "recorded flag"
    )


def stage_goals(study: Study) -> None:
    """Per set and episode, the counted decisions, their goal packets and each packet's goal
    latent for both rounds (``goals/<set>/<episode>.npz``)."""
    for name in SETS:
        target = study.out / "goals" / name
        paths = study.paths(name)
        todo = [p for p in paths if not (target / f"{p.stem}.npz").is_file()]
        study.say(f"goals: {name}: {len(paths)} episodes, {len(todo)} to do")
        started = time.monotonic()
        for done, path in enumerate(todo, 1):
            arrays = _load(path)
            rows = kept_decisions(arrays, learner=name == "learner")
            packet, snap, waypoint = packet_keys(arrays["snapshot"], arrays["waypoint"], rows)
            out: dict[str, npt.NDArray[Any]] = {
                "rows": rows,
                "packet": packet,
                "snap": snap,
                "waypoint": waypoint,
            }
            feature = study.features(
                np.asarray(arrays["pose"], dtype=np.float32)[snap], waypoint
            ).astype(np.float32)
            c_text = np.asarray(arrays["c_text"], dtype=np.float32).reshape(-1)
            for round_name, models in study.models().items():
                z_snap = study.encode(models, arrays["views"][snap])
                out[f"{round_name}/goal"] = compose_goals(models, z_snap, c_text, feature)
            _write_npz(target / f"{path.stem}.npz", **out)
            if done % 50 == 0 or done == len(todo):
                study.say(
                    f"goals: {name}: {done}/{len(todo)} episodes in "
                    f"{time.monotonic() - started:.0f} s"
                )


def _goal_table(study: Study, name: str) -> tuple[list[Path], dict[str, F32], I64]:
    """The set's episodes, every packet's goal per round (packets in episode order) and each
    episode's first packet in that order."""
    paths = study.paths(name)
    missing = [
        p.stem for p in paths if not (study.out / "goals" / name / f"{p.stem}.npz").is_file()
    ]
    if missing:
        raise SystemExit(
            f"decide: the goals stage has not finished {name} ({len(missing)} episodes left)"
        )
    goals: dict[str, list[F32]] = {r: [] for r in study.names}
    first = np.zeros(len(paths) + 1, dtype=np.int64)
    for i, path in enumerate(paths):
        with np.load(study.out / "goals" / name / f"{path.stem}.npz") as z:
            for r in study.names:
                goals[r].append(np.asarray(z[f"{r}/goal"], dtype=np.float32))
            first[i + 1] = first[i] + int(z["snap"].shape[0])
    lead = study.names[0]
    d = 0 if not goals[lead] else goals[lead][0].shape[-1]
    table = {
        r: np.concatenate(parts) if parts else np.zeros((0, d), np.float32)
        for r, parts in goals.items()
    }
    return paths, table, first


def stage_decide(study: Study) -> None:
    """Per set and episode, both rounds' choices at the counted decisions, three ways
    (``decide/<set>/<episode>.npz``)."""
    idx = None
    for name in SETS:
        paths, table, first = _goal_table(study, name)
        n_packets = int(first[-1])
        partners = swap_partners(n_packets, study.args.seed)
        target = study.out / "decide" / name
        record = target / "swap.json"
        settings = {"packets": n_packets, "seed": int(study.args.seed), "episodes": len(paths)}
        if record.is_file():
            before = _read_json(record)
            if {k: before.get(k) for k in settings} != settings:
                raise SystemExit(
                    f"decide: {name}'s packets, seed or episodes differ from this directory's "
                    f"first start ({before} against {settings})"
                )
        else:
            _write_json(record, settings)
        todo = [(i, p) for i, p in enumerate(paths) if not (target / f"{p.stem}.npz").is_file()]
        study.say(
            f"decide: {name}: {len(paths)} episodes, {n_packets} goal packets, {len(todo)} to do"
        )
        started = time.monotonic()
        for done, (i, path) in enumerate(todo, 1):
            arrays = _load(path)
            with np.load(study.out / "goals" / name / f"{path.stem}.npz") as z:
                rows = np.asarray(z["rows"], dtype=np.int64)
                packet = np.asarray(z["packet"], dtype=np.int64)
                snap = np.asarray(z["snap"], dtype=np.int64)
                waypoint = np.asarray(z["waypoint"], dtype=np.float32)
            state = np.asarray(arrays["state"], dtype=np.float32)
            pose = np.asarray(arrays["pose"], dtype=np.float32)
            if idx is None:
                idx = list(next(iter(study.models().values())).spec.goal_state_idx)
            live = state[rows][:, idx]
            frozen = study.features(pose[snap[packet]], waypoint[packet]).astype(np.float32)
            gap = np.asarray(arrays["waypoint"], dtype=np.float64)[rows, :2] - pose[rows, :2]
            label = np.asarray(arrays["u"], dtype=np.int64)[rows]
            learner_u = (
                np.asarray(arrays["x_u_learner"], dtype=np.int64)[rows]
                if "x_u_learner" in arrays
                else np.full(rows.shape[0], -1, dtype=np.int64)
            )
            out: dict[str, npt.NDArray[Any]] = {
                "rows": rows,
                "offset_m": np.hypot(gap[:, 0], gap[:, 1]),
                "speed_mps": np.linalg.norm(state[rows][:, VELOCITY_SLOTS], axis=1).astype(
                    np.float64
                ),
                "label": label,
                "x_u_learner": learner_u,
            }
            c_text = np.asarray(arrays["c_text"], dtype=np.float32).reshape(-1)
            global_packet = first[i] + packet
            for round_name, models in study.models().items():
                z = study.encode(models, arrays["views"][rows])
                goal = table[round_name][global_packet]
                swapped = goal if partners is None else table[round_name][partners[global_packet]]
                u, p_hold = variant_choices(
                    selector_of(models), z, goal, swapped, c_text, live, frozen
                )
                out[f"{round_name}/u"] = u
                out[f"{round_name}/p_hold"] = p_hold
            out["swapped"] = np.asarray(partners is not None)
            _write_npz(target / f"{path.stem}.npz", **out)
            if done % 50 == 0 or done == len(todo):
                study.say(
                    f"decide: {name}: {done}/{len(todo)} episodes in "
                    f"{time.monotonic() - started:.0f} s"
                )


def summarize(study: Study) -> dict[str, Any]:
    """The tables, the label agreement, the reproduction check, D13's reading (with both of
    run 5's rounds) and D15's (with ``--compare``; module docstring)."""
    names = study.names
    out: dict[str, Any] = {
        "models": {n: {"checkpoint": str(study.checkpoints[n])} for n in names},
        "sets": {},
        "tables": {r: {} for r in names},
        "agreement": {r: {} for r in names},
    }
    rows: dict[str, dict[str, npt.NDArray[Any]]] = {}
    for name in SETS:
        files = [
            study.out / "decide" / name / f"{p.stem}.npz"
            for p in study.paths(name)
            if (study.out / "decide" / name / f"{p.stem}.npz").is_file()
        ]
        if not files:
            out["sets"][name] = {"episodes": 0, "decisions": 0}
            continue
        parts = [_load(f) for f in files]
        merged = {
            key: np.concatenate([p[key] for p in parts])
            for key in parts[0]
            if key not in ("swapped",)
        }
        rows[name] = merged
        out["sets"][name] = {
            "episodes": len(files),
            "decisions": int(merged["rows"].shape[0]),
            "swap": bool(all(bool(p["swapped"]) for p in parts)),
        }
        for r in names:
            out["tables"][r][name] = hold_tables(
                {
                    "offset_m": merged["offset_m"],
                    "speed_mps": merged["speed_mps"],
                    "label": merged["label"],
                    "u": merged[f"{r}/u"],
                    "p_hold": merged[f"{r}/p_hold"],
                }
            )
            out["agreement"][r][name] = label_agreement(merged[f"{r}/u"], merged["label"])
    audit_path = study.out / "audit.json"
    if audit_path.is_file():
        out["audit"] = _read_json(audit_path)
    study.models()  # the checkpoints' records
    for n in names:
        out["models"][n]["selector_decisions"] = study.trained_on.get(n)
    reproduction = None
    learner = rows.get("learner")
    if learner is not None and ROUNDS[0] in names:
        flown = learner["x_u_learner"] >= 0
        if bool(flown.any()):
            same = learner[f"{ROUNDS[0]}/u"][flown, 0] == learner["x_u_learner"][flown]
            reproduction = float(np.mean(same))
            out["reproduction"] = {
                "share": reproduction,
                "decisions": int(flown.sum()),
                "flight_holds": float(np.mean(learner["x_u_learner"][flown] == HOLD)),
                "offline_holds": float(np.mean(learner[f"{ROUNDS[0]}/u"][flown, 0] == HOLD)),
            }
    rule = {
        r: out["tables"][r]["learner"]["rule"] if "learner" in out["tables"][r] else None
        for r in names
    }
    both = all(r in names for r in ROUNDS)
    out["verdict"] = hold_verdict(rule, reproduction) if both else None
    compare = study.args.compare
    if compare is not None:
        base, cand = compare
        held_out = {r: out["agreement"][r].get("held-out") for r in names}
        base_rule = rule.get(base)
        flight = None if base_rule is None else base_rule.get("flight")
        out["d15"] = {
            "base": base,
            "candidate": cand,
            "bar_hold": None if flight is None else D15_HOLD_SHARE * float(flight),
            "verdict": d15_verdict(
                base, cand, rule, held_out, reproduction, study.trained_on.get(cand)
            ),
        }
    return out


def _f(value: Any, spec: str = ".3f") -> str:
    return "-" if value is None else format(float(value), spec)


def _rate_line(rec: Mapping[str, Any]) -> str:
    return (
        f"      {rec['band']:12s} n {rec['n']:7d}: hold {_f(rec['flight'])}, swapped "
        f"{_f(rec['swapped'])} (releases {_f(rec['swapped_releases'], '.2f')}), frozen "
        f"{_f(rec['frozen'])} (releases {_f(rec['frozen_releases'], '.2f')}); label "
        f"{_f(rec['label'])}"
    )


def render_summary(summary: Mapping[str, Any]) -> str:
    lines = ["M15 E2: why the selector holds early (run 5's Stage 2 selectors, offline)"]
    names = list(summary["tables"])
    for n, rec in summary.get("models", {}).items():
        lines.append(
            f"  model {n}: {rec['checkpoint']} (selector trained on "
            f"{rec.get('selector_decisions')} decisions)"
        )
    sets = summary["sets"]
    lines.append(
        "  sets: learner = the round-1 collection where the round-0 learner drove "
        f"({sets.get('learner', {}).get('decisions', 0)} decisions, "
        f"{sets.get('learner', {}).get('episodes', 0)} episodes); held-out = run 5's held-out "
        f"expert episodes ({sets.get('held-out', {}).get('decisions', 0)} decisions, "
        f"{sets.get('held-out', {}).get('episodes', 0)} episodes)"
    )
    rep = summary.get("reproduction")
    if rep is not None:
        lines.append(
            f"  reproduction: offline, the {ROUNDS[0]} selector's choice equals its choice in "
            f"flight at {rep['share']:.3f} of the learner set's {rep['decisions']} decisions "
            f"(holds: {rep['flight_holds']:.3f} in flight, {rep['offline_holds']:.3f} offline)"
        )
    for r in names:
        for name in SETS:
            table = summary["tables"][r].get(name)
            if table is None:
                continue
            lines.append(
                f"  model {r}, {name} set: hold rate by distance to the waypoint as in flight, "
                "with the goal latent swapped and with the goal feature frozen (and the share of "
                "the flight's holds each releases); the expert labels' hold rate"
            )
            for rec in table["offset"]:
                lines.append(_rate_line(rec))
            lines.append(_rate_line(table["rule"]))
            lines.append(f"    by speed, {table['rule']['band']} from the waypoint:")
            for rec in table["speed_in_rule"]:
                lines.append(_rate_line(rec))
            agree = summary.get("agreement", {}).get(r, {}).get(name)
            if agree is not None:
                lines.append(
                    f"    agreement with the expert's labels as in flight: "
                    f"{_f(agree['share'])} of {agree['n']} counted decisions"
                )
    audit = summary.get("audit")
    if audit is not None:
        lines.append(render_audit(audit))
    verdict = summary.get("verdict")
    lines.append(
        f"  READING E2 (D13): {verdict}"
        if verdict is not None
        else f"  READING E2 (D13): not read here (needs run 5's rounds {', '.join(ROUNDS)})"
    )
    d15 = summary.get("d15")
    if d15 is not None:
        lines.append(f"  READING D15 ({d15['candidate']} against {d15['base']}): {d15['verdict']}")
    return "\n".join(lines)


def stage_summary(study: Study) -> None:
    summary = summarize(study)
    _write_json(study.out / "summary.json", summary)
    text = render_summary(summary)
    (study.out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    for line in text.splitlines():
        study.say(line)


STAGE_FUNCTIONS: dict[str, Callable[[Study], None]] = {
    "audit": stage_audit,
    "goals": stage_goals,
    "decide": stage_decide,
    "summary": stage_summary,
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="the study's directory")
    parser.add_argument("--run5", type=Path, required=True, help="run 5's directory (data/, runs/)")
    parser.add_argument(
        "--stages",
        default=",".join(STAGES),
        help=f"comma-separated, of {STAGES} (default: all)",
    )
    parser.add_argument("--device", default="cpu", help="the selectors' device (cpu, cuda)")
    parser.add_argument("--threads", type=int, default=4, help="torch CPU threads")
    parser.add_argument(
        "--max-episodes", type=int, default=0, help="at most this many episodes per set (0: all)"
    )
    parser.add_argument("--seed", type=int, default=0, help="the swap's seed")
    parser.add_argument(
        "--rounds",
        default=",".join(ROUNDS),
        help=f"run 5's rounds to read, comma-separated (default: {','.join(ROUNDS)}; '' none)",
    )
    parser.add_argument(
        "--checkpoint",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="another Stage 2 checkpoint (a file, or a run directory: best.pt, else models.pt)",
    )
    parser.add_argument(
        "--training-data",
        type=Path,
        help="the candidate's training shards, for the audit stage (D15's flag)",
    )
    parser.add_argument(
        "--compare",
        metavar="BASE:CAND",
        help="read D15 for model CAND against model BASE (module docstring)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        raise SystemExit(f"unknown stages {unknown} (of {STAGES})")
    args.out = args.out.expanduser()
    args.run5 = args.run5.expanduser()
    if args.training_data is not None:
        args.training_data = args.training_data.expanduser()
    rounds = [r.strip() for r in args.rounds.split(",") if r.strip()]
    try:
        args.models = model_names(rounds, args.checkpoint)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    if args.compare is not None:
        base, sep, cand = args.compare.partition(":")
        if not sep or base not in args.models or cand not in args.models or base == cand:
            raise SystemExit(
                f"--compare {args.compare!r}: expected BASE:CAND, two of {list(args.models)}"
            )
        args.compare = (base, cand)
    torch.set_num_threads(args.threads)
    study = Study(args)
    status = 0
    try:
        if any(s != "audit" for s in stages):  # the audit reads no model
            study.check_models()
        for stage in STAGES:
            if stage not in stages:
                continue
            started = time.monotonic()
            study.say(f"== stage {stage}")
            STAGE_FUNCTIONS[stage](study)
            study.say(f"== stage {stage}: {time.monotonic() - started:.0f} s")
    except SystemExit as exc:
        study.say(str(exc))
        status = 2
    except Exception:
        traceback.print_exc()
        status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
