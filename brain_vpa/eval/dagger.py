# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""DAgger data collection with a privileged expert (remedy K3, Section 3.3.3).

One collection iteration flies the full stack on a set of scenarios. A
:class:`~brain_vpa.eval.recorder.RunRecorder` taps it, and every episode becomes one
``.npz`` shard of the training format (:mod:`brain_vpa.training.data`). Stage 1 and
Stage 2 read these shards unchanged.

* Driving. In segments drawn with probability ``beta`` the expert's command replaces the
  cerebellar reference; otherwise the learner drives. Use ``beta = 1`` for the first
  iteration, then ``beta = 0`` (or a decaying schedule) with a trained checkpoint. A bounded
  perturbation ``omega`` is added in both cases (K3). The shield, the speed cap, the stop
  line and the back-off still apply to whatever drives.
* Labels. ``expert_action`` is the expert's command at the state of each decision, toward
  that decision's own milestone. That keeps the goal slots of ``S_t`` consistent with the
  label whatever the learner's milestone pointer did. DAgger's label is the expert's action
  in the visited state, so a decision on which the fast loop held for a cortical reply (L3)
  still gets the expert's command: the hold belongs to the runtime, which the learner does
  not observe, and a zero label there teaches it to stop in mid-course. Only decisions
  without an active milestone carry the hold (zero): no plan, the plan complete (the vehicle
  settles at the goal), or terminal at L4. ``u`` is the heuristic primitive of the label
  (:func:`~brain_vpa.eval.expert.label_primitive`).
* Alignment. Frame, ``S_t`` and ``u`` come from the decision; ``action``, ``geometry`` and
  the shield tag come from the brainstem ticks at its capture time. ``action[t]`` is the
  command executed at the capture of frame ``t``, which is the boundary knot of chunk
  ``A_t``. ``shield_active[t]`` (K5) is set when the shield altered a command during
  decision period ``t`` by more than ``shield_tolerance``, outside back-off.
* Hindsight goals. ``milestone[t]`` is the frame, from ``t`` to the end of the stretch of
  decisions that share ``t``'s milestone, at which the vehicle came closest to that
  milestone's waypoint. Decisions without a milestone point to themselves.
* ``task_state`` is ``(x, y, z, cos psi, sin psi)``: position plus heading on a unit circle
  (one metre per radian), the simulator state ``y`` of Eq. (30).
* Run-time goal routes (Milestone 13). ``snapshot[t]`` is the decision whose latent was the
  ``z_snap`` of the goal packet active at ``t``; ``pose`` and ``waypoint`` (the vehicle pose and
  the active milestone's waypoint) let training rebuild the goal feature the composer gave
  ``P_down`` for each milestone (:meth:`brain_vpa.training.data.Episode.route_goals`).

Each shard also carries arrays prefixed ``x_`` (learner primitive, driving source,
perturbation, ladder level). The training loader ignores them (shards written before
Milestone 13 also kept ``x_pose`` and ``x_waypoint`` there, which it reads as ``pose`` and
``waypoint``). A JSON
sidecar holds the scenario and the outcome. Bootstrap (random weights): the latent gate
carries no information, so the default overrides make the milestone gate geometric through a
symbolic precondition, and push stall detection beyond the mission.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from ..app.assembly import Stack
from ..app.calibration import load_calibration
from ..association.projectors import LatentSupport
from ..config import StackConfig, to_mapping
from ..contracts.clock import ManualClock
from ..contracts.packets import InterfaceSpec
from ..contracts.world import F64, Pose
from ..cortex.text import HashTextEncoder, TextEncoder
from ..diencephalon.thalamus.ood import OodMonitor
from ..embodiments.quadrotor import Plant
from ..embodiments.rendering import GAZEBO_RENDERER
from ..models import SubcorticalModels, require_chunk_tail
from ..runtime.placement import InferencePlacement, inference_record, place_models
from ..training.data import OPTIONAL, REQUIRED, Episode
from .expert import ExpertConfig, PrimitiveLabelConfig, PrivilegedExpert, label_primitive
from .missions import (
    MissionConfig,
    MissionPlant,
    MissionResult,
    check_renderers,
    fly,
    mission_stack,
    mock_plant,
    seeded_models,
)
from .probe import MixingConfig, PerturbationConfig
from .realtime import (
    PLANTS,
    GazeboPlantConfig,
    RealtimeSession,
    WorldCache,
    gazebo_goal_oracle,
    make_simulator,
    realtime_mission_stack,
)
from .recorder import RunLog, RunRecorder
from .registry import ARRIVAL_M, RuntimeOptions, apply_overrides, plant_runtime
from .scenarios import Scenario, ScenarioConfig, episode_seed, make_scenario, scenario_seeds

__all__ = [
    "BOOTSTRAP_RUNTIME",
    "BOOTSTRAP_STACK",
    "CollectionSummary",
    "DaggerConfig",
    "EpisodeRecord",
    "RealtimeEpisode",
    "assemble_episode",
    "collect",
    "episode_metadata",
    "fly_realtime_episode",
    "hindsight_milestones",
    "save_episode",
]

#: Stack overrides for collection with random weights (iteration 0).
BOOTSTRAP_STACK: dict[str, Any] = {"fast.gate_threshold": 1.0e9, "ladder.t_det_us": 60_000_000}
#: Runtime options for collection with random weights: the gate needs the geometric
#: precondition, the pose test (the waypoint within 0.5 m in the body frame and, since Milestone
#: 14, its yaw within ``RuntimeOptions.precondition_yaw_rad`` of the vehicle's).
BOOTSTRAP_RUNTIME: dict[str, Any] = {"preconditions": True, "precondition_radius_m": ARRIVAL_M}


@dataclass(frozen=True, slots=True, kw_only=True)
class DaggerConfig:
    """One collection iteration (``configs/dagger.yaml``).

    Attributes:
        episodes: scenarios to fly.
        split, seed_base: scenario seeds (development worlds by default).
        tag: name of the iteration; shards are ``dagger-<tag>-<seed>.npz``.
        plant: ``"mock"``, ``"px4_loopback"`` (adapter, link and fake PX4 in lockstep) or
            ``"px4_gazebo"`` (real time, PX4 SITL in Gazebo on its camera's frames, renderer 3;
            :mod:`~brain_vpa.eval.realtime`; the sidecar adds the flight's timing record).
        gazebo: the ``px4_gazebo`` plant's settings (its simulator instance among them).
        mission: budget, success criterion and tail.
        scenario, expert, labels: world generator, expert gains, primitive heuristic.
        mixing: DAgger's ``beta`` mixture; perturbation: remedy K3.
        shield_tolerance: K5 tag threshold on ``||a_exe - candidate||`` (action units).
        min_decisions: shorter episodes are not written.
        stack_overrides: dotted overrides of the stack configuration.
        runtime: overrides of :class:`~brain_vpa.eval.registry.RuntimeOptions`.
        calibration: directory written by ``brain-vpa-calibrate`` (or its
            ``calibration.yaml``), applied as ``brain-vpa-run`` applies it: thresholds under
            ``stack_overrides``, a fresh OOD monitor per mission, and the support bank for
            runtime options that use a latent support.
        inference: where the fast-loop models run (Milestone 14, E0; the CPU in FP32 by
            default).
    """

    episodes: int = 8
    split: str = "dev"
    seed_base: int = 0
    tag: str = "it0"
    plant: str = "mock"
    mission: MissionConfig = field(default_factory=lambda: MissionConfig(tail_s=0.4))
    scenario: ScenarioConfig = field(default_factory=ScenarioConfig)
    expert: ExpertConfig = field(default_factory=ExpertConfig)
    labels: PrimitiveLabelConfig = field(default_factory=PrimitiveLabelConfig)
    mixing: MixingConfig = field(default_factory=lambda: MixingConfig(beta=1.0))
    perturbation: PerturbationConfig = field(
        default_factory=lambda: PerturbationConfig(bound=(0.2, 0.2, 0.05, 0.2))
    )
    shield_tolerance: float = 0.05
    min_decisions: int = 32
    stack_overrides: dict[str, Any] = field(default_factory=lambda: dict(BOOTSTRAP_STACK))
    runtime: dict[str, Any] = field(default_factory=lambda: dict(BOOTSTRAP_RUNTIME))
    calibration: str | None = None
    gazebo: GazeboPlantConfig = field(default_factory=GazeboPlantConfig)
    inference: InferencePlacement = field(default_factory=InferencePlacement)

    def __post_init__(self) -> None:
        if self.episodes < 0 or self.min_decisions < 1 or self.shield_tolerance < 0.0:
            raise ValueError("need episodes >= 0, min_decisions >= 1, shield_tolerance >= 0")
        if self.plant not in PLANTS:
            raise ValueError(f"plant must be one of {PLANTS}")
        if (self.plant == "px4_gazebo") != (self.scenario.renderer == GAZEBO_RENDERER):
            raise ValueError(
                f"renderer {GAZEBO_RENDERER} is Gazebo's camera: the px4_gazebo plant collects "
                f"renderer-{GAZEBO_RENDERER} worlds, and only it (scenario.renderer is "
                f"{self.scenario.renderer}, plant {self.plant!r})"
            )
        if not self.tag or any(c not in _TAG_CHARS for c in self.tag):
            raise ValueError("tag must be letters, digits, '-' or '_'")

    def runtime_options(self) -> RuntimeOptions:
        """``runtime``, over the plant's defaults (the pose test's yaw tolerance, the governor's
        ``T_age``; :func:`~brain_vpa.eval.registry.plant_runtime`)."""
        runtime = {**plant_runtime(self.plant), **self.runtime}
        return dataclasses.replace(RuntimeOptions(), **runtime)


_TAG_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_")


@dataclass(frozen=True, slots=True, eq=False)
class EpisodeRecord:
    """An assembled episode: the training shard, the extra arrays, and metadata."""

    episode: Episode
    extras: dict[str, npt.NDArray[Any]]
    info: dict[str, Any]


def hindsight_milestones(pose: F64, waypoint: F64) -> npt.NDArray[np.int64]:
    """``milestone[t]`` of the module docstring.

    Args:
        pose: ``(T, 4)`` capture poses ``(x, y, z, yaw)``.
        waypoint: ``(T, 4)`` milestone waypoint of every decision, NaN rows for none.
    """
    t_len = int(pose.shape[0])
    out = np.arange(t_len, dtype=np.int64)
    start = 0
    while start < t_len:
        stop = start + 1
        no_goal = bool(np.isnan(waypoint[start]).all())
        while stop < t_len and (
            (no_goal and bool(np.isnan(waypoint[stop]).all()))
            or (not no_goal and np.array_equal(waypoint[stop], waypoint[start]))
        ):
            stop += 1
        if not no_goal:
            distance = np.linalg.norm(pose[start:stop, :3] - waypoint[start, :3][None, :], axis=1)
            best = stop - 1
            for t in range(stop - 1, start - 1, -1):
                if distance[t - start] <= distance[best - start]:
                    best = t
                out[t] = best
        start = stop
    return out


def assemble_episode(
    log: RunLog,
    spec: InterfaceSpec,
    *,
    expert: PrivilegedExpert | None,
    c_text: npt.NDArray[Any],
    labels: PrimitiveLabelConfig | None = None,
    shield_tolerance: float = 0.05,
    decision_period_us: int = 20_000,
    trim_before_plan: bool = True,
) -> EpisodeRecord | None:
    """Turn a recorded run into a training episode (``None`` if no decision was active).

    Without an expert, ``u`` is the learner's own primitive and there is no
    ``expert_action``: the shard is a plain trajectory record.
    """
    d, ticks = log.decisions, log.ticks
    if d.views is None:
        raise ValueError("the run was recorded without views")
    if len(d) == 0 or len(ticks) == 0:
        return None
    active = ~d.hold
    if not bool(active.any()):
        return None
    start = int(np.flatnonzero(active)[0]) if trim_before_plan else 0
    keep = np.arange(start, len(d))
    t_cap = d.t_cap_us[keep]
    # Brainstem tick at (or just before) each capture time.
    aligned = np.searchsorted(ticks.t_us, t_cap, side="right") - 1
    aligned = np.clip(aligned, 0, len(ticks) - 1)
    action = ticks.a_exe[aligned].astype(np.float32)
    geometry = ticks.geometry[aligned].astype(np.float32)
    # K5 tags: shield alterations above tolerance, outside back-off, per decision period.
    change = np.linalg.norm(ticks.a_exe - ticks.candidate, axis=1)
    k5 = ticks.intervened & ~ticks.backoff & (change > shield_tolerance)
    ends = np.append(t_cap[1:], t_cap[-1] + decision_period_us)
    lo = np.searchsorted(ticks.t_us, t_cap, side="left")
    hi = np.searchsorted(ticks.t_us, ends, side="left")
    cumulative = np.concatenate([[0], np.cumsum(k5.astype(np.int64))])
    k5_count = cumulative[hi] - cumulative[lo]
    pose = d.pose[keep]
    waypoint = d.waypoint[keep]
    hold = d.hold[keep]
    # A decision with an active milestone is labelled whether or not the fast loop held for
    # a cortical reply (L3); without one (no plan, plan complete, L4) it keeps the hold. The
    # shard records which is which (milestone_active, Milestone 16), so that Stage 2 can
    # leave the second kind out of the selector's targets (D15).
    labelled = ~np.isnan(waypoint).any(axis=1) & ~d.complete[keep] & ~d.terminal[keep]
    cfg = labels if labels is not None else PrimitiveLabelConfig()
    t_len = int(keep.shape[0])
    expert_action: npt.NDArray[np.float32] | None = None
    if expert is not None:
        expert_action = np.zeros((t_len, spec.d_action), dtype=np.float32)
        u = np.zeros(t_len, dtype=np.int64)
        for i in np.flatnonzero(labelled):
            command = expert.command(Pose(pose[i, :3].copy(), float(pose[i, 3])), waypoint[i])
            expert_action[i] = command
            u[i] = label_primitive(command, cfg)
    else:
        u = d.u[keep].astype(np.int64)
    if spec.n_primitives <= int(u.max(initial=0)):
        raise ValueError("primitive labels exceed the vocabulary of the specification")
    task_state = np.column_stack([pose[:, :3], np.cos(pose[:, 3]), np.sin(pose[:, 3])]).astype(
        np.float32
    )
    code = np.asarray(c_text, dtype=spec.latent_dtype).astype(np.float32).reshape(-1)
    # The snapshot of the goal packet active at each decision: the latest decision at or
    # before its snapshot time (the latent the cortex was given), else the decision itself.
    snapshot = np.arange(t_len, dtype=np.int64)
    if d.goal_t_snap_us.shape[0] == len(d):
        t_snap = d.goal_t_snap_us[keep]
        has = t_snap >= 0
        index = np.searchsorted(d.t_us[keep], t_snap[has], side="right") - 1
        snapshot[has] = np.clip(index, 0, t_len - 1)
    episode = Episode(
        views=np.ascontiguousarray(d.views[keep]),
        state=d.state[keep].astype(np.float32),
        action=action,
        u=u,
        c_text=code,
        milestone=hindsight_milestones(pose, waypoint),
        expert_action=expert_action,
        shield_active=k5_count > 0,
        geometry=geometry,
        task_state=task_state,
        snapshot=snapshot,
        pose=pose.astype(np.float32),
        waypoint=waypoint.astype(np.float32),
        milestone_active=labelled,
    )
    episode.check(spec)
    extras: dict[str, npt.NDArray[Any]] = {
        "x_t_cap_us": t_cap.astype(np.int64),
        "x_u_learner": d.u[keep].astype(np.int64),
        "x_expert_drove": ticks.expert[aligned],
        "x_omega": ticks.omega[aligned].astype(np.float32),
        "x_hold": hold,
        "x_level": d.level[keep].astype(np.int64),
        "x_sigma_bar": d.sigma_bar[keep].astype(np.float32),
        "x_shield_ticks": k5_count.astype(np.int64),
    }
    info = {
        "decisions": t_len,
        "trimmed": int(start),
        "active_fraction": float(active[keep].mean()),
        "held_labelled": int((hold & labelled).sum()) if expert is not None else 0,
        "expert_fraction": float(ticks.expert.mean()),
        "perturbed_fraction": float(ticks.perturbed.mean()),
        "shield_steps": int((k5_count > 0).sum()),
        "dropped_decisions": log.dropped_decisions,
        "dropped_ticks": log.dropped_ticks,
    }
    return EpisodeRecord(episode, extras, info)


def save_episode(path: str | Path, record: EpisodeRecord, metadata: dict[str, Any]) -> Path:
    """Write the shard (training arrays plus ``x_`` extras) and its JSON sidecar."""
    target = Path(path)
    if target.suffix != ".npz":
        raise ValueError("episode shards end in .npz")
    episode = record.episode
    arrays: dict[str, Any] = {name: getattr(episode, name) for name in REQUIRED}
    arrays.update(
        {name: getattr(episode, name) for name in OPTIONAL if getattr(episode, name) is not None}
    )
    clash = set(arrays) & set(record.extras)
    if clash or any(not key.startswith("x_") for key in record.extras):
        raise ValueError("extra arrays must be prefixed 'x_'")
    arrays.update(record.extras)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **arrays)
    sidecar = target.with_suffix(".json")
    sidecar.write_text(json.dumps({**metadata, **record.info}, indent=2, sort_keys=True) + "\n")
    return target


@dataclass(frozen=True, slots=True)
class CollectionSummary:
    """What one collection iteration wrote."""

    written: tuple[Path, ...]
    skipped: tuple[int, ...]
    outcomes: dict[str, int]
    manifest: Path


def episode_metadata(
    cfg: DaggerConfig,
    scenario: Scenario,
    result: MissionResult,
    real_time: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The sidecar of an episode's shard: the iteration, the world, the outcome, the mixing and,
    for a real-time flight, its record (timing validity, timing, true clearance)."""
    metadata: dict[str, Any] = {
        "tag": cfg.tag,
        "plant": cfg.plant,
        "scenario": scenario.to_json(),
        "outcome": result.outcome.value,
        "duration_s": result.duration_s,
        "completion_s": None if math.isnan(result.completion_s) else result.completion_s,
        "final_distance_m": None
        if math.isnan(result.final_distance_m)
        else result.final_distance_m,
        "beta": cfg.mixing.beta,
        "perturbation_bound": list(cfg.perturbation.bound),
    }
    if real_time is not None:
        metadata["real_time"] = real_time
    return metadata


@dataclass(frozen=True, slots=True, eq=False)
class RealtimeEpisode:
    """One real-time collection flight: its outcome, recording, stack and record."""

    result: MissionResult
    log: RunLog
    stack: Stack
    real_time: dict[str, Any]


def fly_realtime_episode(
    session: RealtimeSession,
    scenario: Scenario,
    cfg: DaggerConfig,
    *,
    stack_config: StackConfig,
    models: SubcorticalModels,
    options: RuntimeOptions,
    expert: PrivilegedExpert,
    recorder: RunRecorder,
    support: LatentSupport | None = None,
    ood: OodMonitor | None = None,
) -> RealtimeEpisode:
    """Fly ``scenario`` once on ``session`` with the collection's mixing and perturbation
    (seeded per world), the recorder on the slow thread. ``brain-vpa-collect --plant
    px4_gazebo`` and ``brain-vpa-sitl --record`` share it."""
    mixing = dataclasses.replace(cfg.mixing, seed=episode_seed(cfg.mixing.seed, scenario.seed))
    perturbation = dataclasses.replace(
        cfg.perturbation, seed=episode_seed(cfg.perturbation.seed, scenario.seed)
    )

    def build() -> tuple[Stack, RunRecorder]:
        stack = realtime_mission_stack(
            stack_config,
            session.adapter,
            scenario,
            models=models,
            options=options,
            clock=session.clock,
            support=support,
            ood=ood,
            oracle=gazebo_goal_oracle(models, session.receiver)
            if options.goal == "oracle"
            else None,
        )
        recorder.attach(stack, expert=expert, mixing=mixing, perturbation=perturbation)
        return stack, recorder

    flight = session.fly_mission(scenario, cfg.mission, build)
    assert flight.log is not None and flight.stack is not None
    real_time = {**flight.record(), "simulator": session.simulator.describe()}
    return RealtimeEpisode(flight.result, flight.log, flight.stack, real_time)


class _KnownMapVehicle:
    """Ground truth of a PX4 loopback vehicle in a known-map world (for :func:`fly`)."""

    def __init__(self, plant: Any, obstacles_xy: F64, radius_m: float) -> None:
        self._plant = plant
        self._obstacles = np.asarray(obstacles_xy, dtype=np.float64).reshape(-1, 2)
        self._radius = radius_m
        self.min_clearance_m = math.inf

    @property
    def position(self) -> F64:
        return np.asarray(self._plant.adapter.shield_observation().pose.position_m)

    @property
    def crashed(self) -> bool:
        if self._obstacles.shape[0] == 0:
            return False
        p = self.position
        clearance = float(np.linalg.norm(self._obstacles - p[None, :2], axis=1).min()) - (
            self._radius
        )
        self.min_clearance_m = min(self.min_clearance_m, clearance)
        return clearance < 0.0


def _px4_loopback(
    spec: InterfaceSpec, scenario: Scenario, altitude_m: float
) -> tuple[Plant, MissionPlant, ManualClock]:
    from ..embodiments.px4.config import PerceptionConfig, Px4LinkConfig, Px4SitlConfig
    from ..embodiments.px4.fake import LoopbackPx4Plant
    from ..embodiments.px4.ports import LinkState

    config = Px4SitlConfig(
        link=Px4LinkConfig(prestream_us=200_000, takeoff_altitude_m=altitude_m),
        perception=PerceptionConfig(
            source="known_map",
            obstacles_xy=tuple((float(x), float(y)) for x, y in scenario.obstacles_xy),
            obstacle_radius_m=scenario.obstacle_radius_m,
            renderer=scenario.renderer,
            texture_seed=scenario.seed,
        ),
    )
    clock = ManualClock()
    plant = LoopbackPx4Plant.create(spec, config, t0_us=clock.now_us())
    if not plant.run_until(lambda: plant.link.state is LinkState.CONNECTED, 2_000_000, clock):
        raise RuntimeError(f"PX4 loopback did not connect: {plant.link.reason}")
    plant.adapter.engage()
    if not plant.run_until(lambda: plant.link.state is LinkState.ACTIVE, 10_000_000, clock):
        raise RuntimeError(f"PX4 loopback did not become active: {plant.link.reason}")
    vehicle = _KnownMapVehicle(plant, scenario.obstacles_xy, scenario.obstacle_radius_m)
    return plant, vehicle, clock


def collect(
    cfg: DaggerConfig,
    stack_cfg: StackConfig,
    out_dir: str | Path,
    *,
    models: SubcorticalModels | None = None,
    text: TextEncoder | None = None,
    progress: Callable[[str], None] | None = None,
) -> CollectionSummary:
    """Fly ``cfg.episodes`` scenarios and write one shard per episode under ``out_dir``."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    calibration = load_calibration(cfg.calibration) if cfg.calibration is not None else None
    base = stack_cfg if calibration is None else calibration.apply(stack_cfg)
    stack_config = apply_overrides(base, cfg.stack_overrides)
    spec = stack_config.spec()
    fast_models = place_models(
        models if models is not None else seeded_models(spec, stack_config), cfg.inference
    )
    # The learner's checkpoint and the calibration must come from frames of the worlds'
    # renderer (Milestone 13); the expert's iteration-0 collection has neither.
    check_renderers(
        cfg.scenario.renderer,
        calibration_renderer=None if calibration is None else calibration.renderer,
        calibration=cfg.calibration,
        models=fast_models,
    )
    # The learner's solver must have been held to K3 on this stack's tail (Milestone 15, D9);
    # the expert's untrained weights have none.
    tail_note = require_chunk_tail(
        fast_models.chunk_tail, stack_config.chunk.build(spec), source="the collecting models"
    )
    if tail_note is not None and progress is not None:
        progress(tail_note)
    encoder = text if text is not None else HashTextEncoder(spec.d_text)
    options = cfg.runtime_options()
    support = None
    if options.needs_support:
        if calibration is None or not calibration.has_banks:
            raise ValueError("runtime options that use a latent support need calibration banks")
        support = calibration.support()
    written: list[Path] = []
    skipped: list[int] = []
    outcomes: dict[str, int] = {}
    session: RealtimeSession | None = None
    if cfg.plant == "px4_gazebo":
        plant_cfg = cfg.gazebo
        session = RealtimeSession(
            spec,
            plant_cfg,
            make_simulator(plant_cfg),
            WorldCache(
                plant_cfg.worlds_dir(),
                None if plant_cfg.simulator == "fake" else plant_cfg.px4_dir(),
            ),
        )
    timing_invalid = 0
    try:
        for seed in scenario_seeds(cfg.episodes, split=cfg.split, base=cfg.seed_base):
            scenario = make_scenario(seed, cfg.scenario)
            expert = PrivilegedExpert(scenario.obstacles_xy, scenario.obstacle_radius_m, cfg.expert)
            recorder = RunRecorder(spec)
            mixing = dataclasses.replace(cfg.mixing, seed=episode_seed(cfg.mixing.seed, seed))
            perturbation = dataclasses.replace(
                cfg.perturbation, seed=episode_seed(cfg.perturbation.seed, seed)
            )
            real_time: dict[str, Any] | None = None
            if session is not None:
                episode = fly_realtime_episode(
                    session,
                    scenario,
                    cfg,
                    stack_config=stack_config,
                    models=fast_models,
                    options=options,
                    support=support,
                    ood=None if calibration is None else calibration.ood_monitor(),
                    expert=expert,
                    recorder=recorder,
                )
                result: MissionResult = episode.result
                log, stack, real_time = episode.log, episode.stack, episode.real_time
                timing_invalid += int(not real_time["timing_valid"])
            else:
                clock: ManualClock | None = None
                if cfg.plant == "mock":
                    mock = mock_plant(spec, scenario, cfg.scenario.altitude_m)
                    plant: Plant = mock
                    vehicle: MissionPlant = mock
                else:
                    plant, vehicle, clock = _px4_loopback(spec, scenario, cfg.scenario.altitude_m)
                stack = mission_stack(
                    stack_config,
                    plant,
                    scenario,
                    models=fast_models,
                    options=options,
                    clock=clock,
                    text=encoder,
                    support=support,
                    ood=None if calibration is None else calibration.ood_monitor(),
                )
                recorder.attach(stack, expert=expert, mixing=mixing, perturbation=perturbation)
                result = fly(stack, vehicle, scenario, cfg.mission)
                log = recorder.finish()
            outcomes[result.outcome.value] = outcomes.get(result.outcome.value, 0) + 1
            record = assemble_episode(
                log,
                spec,
                expert=expert,
                c_text=encoder.encode(scenario.instruction),
                labels=cfg.labels,
                shield_tolerance=cfg.shield_tolerance,
                decision_period_us=stack.schedule.t_d_us,
            )
            if record is None or len(record.episode) < cfg.min_decisions:
                skipped.append(seed)
                continue
            metadata = episode_metadata(cfg, scenario, result, real_time)
            path = save_episode(root / f"dagger-{cfg.tag}-{seed:07d}.npz", record, metadata)
            written.append(path)
            if progress is not None:
                timing = ""
                if real_time is not None:
                    timing = (
                        "; timing valid"
                        if real_time["timing_valid"]
                        else f"; timing INVALID ({'; '.join(real_time['timing_reasons'][:2])})"
                    )
                progress(
                    f"{path.name}: {result.outcome.value}, {len(record.episode)} decisions, "
                    f"{record.info['shield_steps']} shield steps{timing}"
                )
    finally:
        if session is not None:
            session.close()
    manifest = root / f"manifest-{cfg.tag}.json"
    manifest.write_text(
        json.dumps(
            {
                "tag": cfg.tag,
                "episodes": [p.name for p in written],
                "skipped_seeds": skipped,
                "outcomes": outcomes,
                "timing_invalid": timing_invalid,
                "inference": inference_record(fast_models),
                "chunk_tail": tail_note,
                "dagger": to_mapping(cfg),
                "stack": to_mapping(stack_config),
                "calibration": None if calibration is None else calibration.summary(),
            },
            indent=2,
            sort_keys=True,
            default=str,
        )
        + "\n"
    )
    return CollectionSummary(tuple(written), tuple(skipped), outcomes, manifest)
