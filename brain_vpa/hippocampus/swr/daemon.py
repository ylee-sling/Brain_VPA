# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Offline consolidation cycle (Algorithm 2).

Runs while the platform is docked or idle. The caller unloads the cortical VLM first (the
``unload_cortex`` hook), so that its memory is free for the training copy of the fast loop,
the replay set and the rule verifier. Nothing here touches the online stack: the cycle works
on a copy of the models and either commits a new registry version or leaves everything as it
was.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from ...contracts.rules import RecoveryRule, rule_from_json
from ...contracts.world import StepFlags
from ...models import SubcorticalModels
from ...platform.jetson import MemoryPlan
from ..episodes import Episode, EpisodeBook, SalienceWeights, salience
from ..store import EpisodicStore
from .install import InstallConfig, InstallReport, install_primitive
from .novelty import (
    Segment,
    cluster_segments,
    cut_segments,
    forward_surprise,
    novelty,
    routine_baselines,
    segment_feature,
)
from .promotion import MissionSuite, PromotionConfig, PromotionDecision, decide
from .registry import Registry
from .replay import Window, build_window, contiguous_runs, draw_replay, replay_distribution
from .rule_check import RuleVerdict, RuleVerifierConfig, verify_rule

__all__ = [
    "ConsolidationConfig",
    "ConsolidationReport",
    "consolidate",
    "descriptions",
    "routine_window",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class ConsolidationConfig:
    """Settings of one cycle.

    Attributes:
        replay_episodes: episodes drawn from ``q`` (Eq. 14).
        eta, lambda_a: priority temperature and age decay [1/s] of Eq. (14).
        stride: temporal stride ``c`` of latent replay.
        surprise_quantile: quantile of the routine forward surprise that places a boundary.
        min_segment: shortest segment kept [samples].
        epsilon_nov: novelty threshold of Eq. (15).
        n_mc: noise draws per sample when estimating flow-matching losses.
        cluster_radius: radius of the leader clustering of novel segments.
        n_min: smallest cluster that becomes a candidate primitive.
        max_rehearsal: routine samples kept for rehearsal.
        max_false_recruitment: shadow-mode limit on the false-recruitment rate of a candidate.
        max_gap_us: largest time gap inside a contiguous run [us].
        seed: seed of every sampling stream of the cycle.
    """

    replay_episodes: int = 64
    eta: float = 1.0
    lambda_a: float = 1.0e-4
    stride: int = 1
    surprise_quantile: float = 0.95
    min_segment: int = 4
    epsilon_nov: float = 0.0
    n_mc: int = 4
    cluster_radius: float = 0.75
    n_min: int = 3
    max_rehearsal: int = 4_096
    max_false_recruitment: float = 0.01
    max_gap_us: int = 200_000
    seed: int = 0
    install: InstallConfig = field(default_factory=InstallConfig)
    rules: RuleVerifierConfig = field(default_factory=RuleVerifierConfig)
    promotion: PromotionConfig = field(default_factory=PromotionConfig)
    weights: SalienceWeights = field(default_factory=SalienceWeights)


@dataclass(frozen=True, slots=True)
class ConsolidationReport:
    """What a cycle did.

    Attributes:
        episodes_replayed: episodes drawn.
        segments, novel_segments: segments cut and those above the novelty threshold.
        clusters: sizes of the clusters of novel segments.
        installs: one report per candidate primitive that was trained.
        verdicts: one verdict per candidate rule.
        shadow: shadow-mode measurements (computed and logged, never executed).
        decision: outcome of the promotion gate, or ``None`` if there was no candidate.
        committed_version: new registry version, or ``None`` when nothing was committed.
        reason: one-line summary.
    """

    episodes_replayed: int
    segments: int
    novel_segments: int
    clusters: tuple[int, ...]
    installs: tuple[InstallReport, ...]
    verdicts: tuple[RuleVerdict, ...]
    shadow: dict[str, Any]
    decision: PromotionDecision | None
    committed_version: int | None
    reason: str


def routine_window(
    store: EpisodicStore, *, nu: int, max_gap_us: int, limit: int, rng: np.random.Generator
) -> Window | None:
    """Replay samples of the records outside every episode (rehearsal data)."""
    records = store.read()
    if records.shape[0] == 0:
        return None
    outside = (records["flags"] & np.uint16(int(StepFlags.EPISODE))) == 0
    windows = []
    for start, stop in contiguous_runs(records["t_us"].astype(np.int64), max_gap_us):
        run = np.flatnonzero(outside[start:stop])
        if run.size == 0:
            continue
        # Maximal stretches of routine records inside this time-contiguous run.
        cuts = np.flatnonzero(np.diff(run) > 1) + 1
        for piece in np.split(run, cuts):
            window = build_window(store, start + int(piece[0]), start + int(piece[-1]) + 1, nu=nu)
            if window is not None:
                windows.append(window)
    if not windows:
        return None
    merged = Window.concatenate(windows)
    if len(merged) > limit:
        merged = merged.take(np.sort(rng.choice(len(merged), size=limit, replace=False)))
    return merged


def _interrupt_features(window: Window) -> npt.NDArray[np.float32]:
    """Guard features at the step that raised the interrupt (the first step otherwise)."""
    raised = np.flatnonzero((window.flags & np.uint16(int(StepFlags.INTERRUPT))) != 0)
    row: npt.NDArray[np.float32] = window.features[int(raised[0]) if raised.size else 0]
    return row


def consolidate(
    store: EpisodicStore,
    book: EpisodeBook,
    models: SubcorticalModels,
    registry: Registry,
    suite: MissionSuite,
    cfg: ConsolidationConfig | None = None,
    *,
    unload_cortex: Callable[[], None] | None = None,
    memory_plan: MemoryPlan | None = None,
    now_us: int | None = None,
) -> ConsolidationReport:
    """Run one consolidation cycle and return its report.

    Args:
        store, book: the episodic store and its episode index.
        models: the fast-loop models of the current registry version (not modified).
        registry: where a promoted candidate is committed.
        suite: simulated missions for the canary stage.
        unload_cortex: called first; must free the cortical VLM.
        memory_plan: checked against the device limit before any training starts.
        now_us: reference time for record ages (default: time of the newest record).
    """
    cfg = cfg if cfg is not None else ConsolidationConfig()
    if unload_cortex is not None:
        unload_cortex()
    if memory_plan is not None:
        memory_plan.require()
    rng = np.random.default_rng(cfg.seed)
    generator = torch.Generator().manual_seed(cfg.seed)
    nu = models.cfg.nu
    if registry.current is None:
        registry.commit(models, [], notes={"origin": "factory models"})
    existing = registry.rules()
    empty: dict[str, Any] = {}

    def nothing(reason: str, **counts: Any) -> ConsolidationReport:
        base = {"episodes_replayed": 0, "segments": 0, "novel_segments": 0, "clusters": ()}
        return ConsolidationReport(
            **{**base, **counts},
            installs=(),
            verdicts=(),
            shadow=empty,
            decision=None,
            committed_version=None,
            reason=reason,
        )

    pending = [e for e in book.episodes if not e.consolidated]
    if not pending:
        return nothing("no new episodes")
    routine = routine_window(
        store, nu=nu, max_gap_us=cfg.max_gap_us, limit=cfg.max_rehearsal, rng=rng
    )
    if routine is None:
        return nothing("no rehearsal data: routine windows are too short to replay")

    # Line 1: draw a replay batch from q and cut each trajectory at start/stop boundaries.
    newest = int(store.read(len(store) - 1)["t_us"][0]) if now_us is None else now_us
    ages = np.array([(newest - e.t_end_us) / 1e6 for e in pending])
    q = replay_distribution(
        np.array([e.salience for e in pending]), ages, eta=cfg.eta, lambda_a=cfg.lambda_a
    )
    drawn = [pending[i] for i in draw_replay(q, cfg.replay_episodes, rng)]
    threshold = float(np.quantile(forward_surprise(models, routine), cfg.surprise_quantile))
    baselines = routine_baselines(models, routine, n_mc=cfg.n_mc, generator=generator)
    latent_scale = float(models.latent_scale.item())
    action_scale = models.codec.scale.double().cpu().numpy()
    windows: dict[int, Window] = {}
    segments: list[Segment] = []
    for episode in drawn:
        window = build_window(store, episode.start, episode.stop, nu=nu, stride=cfg.stride)
        if window is None:
            continue
        windows[episode.episode_id] = window
        if not episode.outcome:
            continue  # failed recoveries are never distilled; they only inform rule guards
        cuts = cut_segments(
            forward_surprise(models, window),
            window.flags,
            threshold=threshold,
            min_length=cfg.min_segment,
        )
        # Line 2: novelty of every segment (Eq. 15).
        for start, stop in cuts:
            piece = window.take(slice(start, stop))
            value, explained_by = novelty(
                models, piece, baselines, n_mc=cfg.n_mc, generator=generator
            )
            feature = segment_feature(piece, latent_scale=latent_scale, action_scale=action_scale)
            segments.append(Segment(episode.episode_id, piece, value, explained_by, feature))
    novel = [s for s in segments if s.novelty > cfg.epsilon_nov]
    labels = cluster_segments([s.feature for s in novel], radius=cfg.cluster_radius)
    sizes = tuple(int(n) for n in np.bincount(labels)) if novel else ()
    counts = {
        "episodes_replayed": len(drawn),
        "segments": len(segments),
        "novel_segments": len(novel),
        "clusters": sizes,
    }

    # Lines 3-5: candidate primitives, largest cluster first, within the growth cap.
    candidate = models
    installs: list[InstallReport] = []
    skills: dict[int, str] = {}
    used_episodes: set[int] = set()
    order = sorted(range(len(sizes)), key=lambda j: (-sizes[j], j))
    for cluster in order[: registry.max_new_primitives]:
        if sizes[cluster] < cfg.n_min:
            continue
        members = [s for s, label in zip(novel, labels, strict=True) if label == cluster]
        skill_window = Window.concatenate([s.window for s in members])
        grown, report = install_primitive(candidate, skill_window, routine, cfg.install)
        if report.false_recruitment > cfg.max_false_recruitment:
            continue  # shadow mode: it would fire on routine data; do not even try a canary
        candidate = grown
        installs.append(report)
        sources = sorted({s.episode_id for s in members})
        used_episodes.update(sources)
        skills[report.token] = (
            f"consolidated from {len(members)} segments of episodes {sources}; "
            f"the closest older primitive was {members[0].explained_by}"
        )

    # Lines 6-10: candidate rules of successful cortical recoveries, checks V1-V5.
    verdicts: list[RuleVerdict] = []
    admitted: list[RecoveryRule] = []
    for episode in drawn:
        if episode.rule is None or not (episode.cortical and episode.outcome):
            continue
        if episode.episode_id not in windows:
            continue
        rule = rule_from_json(episode.rule)
        same_cause = [e for e in drawn if rule.cause.name in e.causes and e.episode_id in windows]
        positives = np.array(
            [_interrupt_features(windows[e.episode_id]) for e in same_cause if e.outcome]
        )
        failed = [_interrupt_features(windows[e.episode_id]) for e in same_cause if not e.outcome]
        negatives = np.concatenate(
            [routine.features, np.array(failed).reshape(-1, routine.features.shape[1])]
        )
        verdict = verify_rule(
            rule,
            [*existing, *admitted],
            spec=models.spec,
            n_primitives=candidate.n_primitives,
            positives=positives,
            negatives=negatives,
            cfg=cfg.rules,
        )
        verdicts.append(verdict)
        if verdict.admitted:
            admitted.append(rule)
            used_episodes.add(episode.episode_id)

    shadow = {
        "false_recruitment": {r.token: r.false_recruitment for r in installs},
        "recruitment_on_skill": {r.token: r.recruitment for r in installs},
        "interference": {r.token: r.interference for r in installs},
        "rules_admitted": [rule.rule_id for rule in admitted],
        "rules_rejected": {v.rule_id: v.failed() for v in verdicts if not v.admitted},
    }
    report_fields: dict[str, Any] = {
        **counts,
        "installs": tuple(installs),
        "verdicts": tuple(verdicts),
        "shadow": shadow,
    }
    if not installs and not admitted:
        return ConsolidationReport(
            **report_fields, decision=None, committed_version=None, reason="no candidate"
        )

    # Line 11: canary missions with and without the candidates.
    promotion = cfg.promotion
    new_rules = [*existing, *admitted]
    baseline = suite.run(models, existing, seeds=promotion.canary_seeds, anomalies=False)
    trial = suite.run(candidate, new_rules, seeds=promotion.canary_seeds, anomalies=False)
    hard_before = suite.run(models, existing, seeds=promotion.anomaly_seeds, anomalies=True)
    hard_after = suite.run(candidate, new_rules, seeds=promotion.anomaly_seeds, anomalies=True)
    decision = decide(baseline, trial, hard_before, hard_after, promotion)

    # Lines 12-16: commit a new registry version, or discard and keep the episodes.
    if not decision.promoted:
        return ConsolidationReport(
            **report_fields,
            decision=decision,
            committed_version=None,
            reason="candidates discarded by the promotion gate; episodes kept",
        )
    version = registry.commit(
        candidate,
        new_rules,
        skills=skills,
        notes={
            "promotion": decision.detail,
            "installs": [dataclasses.asdict(r) for r in installs],
            "rules": [v.rule_id for v in verdicts if v.admitted],
        },
    )
    max_novelty = {e.episode_id: 0.0 for e in drawn}
    for segment in segments:
        max_novelty[segment.episode_id] = max(max_novelty[segment.episode_id], segment.novelty)

    def updated(episode: Episode) -> Episode:
        if episode.episode_id not in max_novelty:
            return episode
        return dataclasses.replace(
            episode,
            consolidated=episode.consolidated or episode.episode_id in used_episodes,
            salience=salience(
                cfg.weights,
                max_sigma_bar=episode.max_sigma_bar,
                cortical=episode.cortical,
                shield_fraction=episode.shield_fraction,
                novelty=max(max_novelty[episode.episode_id], 0.0),
            ),
        )

    book.rewrite([updated(e) for e in book.episodes])
    return ConsolidationReport(
        **report_fields,
        decision=decision,
        committed_version=version,
        reason=f"committed registry version {version}",
    )


def descriptions(registry: Registry) -> Sequence[str]:
    """Text descriptions of the consolidated primitives of the current version, for the
    cortex prompt (``mask_k`` and the skill descriptions of Section 3.1)."""
    info = registry.manifest()
    return [f"{token}: {text}" for token, text in sorted(info.skills.items())]
