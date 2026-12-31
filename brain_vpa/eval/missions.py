# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Mission harness shared by the paired runner and the DAgger collector.

* :func:`mission_stack` assembles the stack for one scenario and one arm's
  :class:`~brain_vpa.eval.registry.RuntimeOptions`, with the ordinary assembly functions.
* :func:`fly` steps the lockstep runner until the mission has an outcome in the sense of
  H7 (Section 4): success, the terminal safe behaviour (L4), a collision, or, if none of
  these happened within the time budget, a timeout. A timeout is a silent stall and a
  violation of H7.

Success means reaching the final waypoint and staying there: the vehicle is within
``goal_tolerance_m`` of it for ``settle_s`` without interruption. The completion time is
the start of that stay.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
import torch

from ..app.assembly import (
    Stack,
    attach_cortex,
    attach_governor,
    build_stack,
    default_settings,
    load_models,
)
from ..association.composer import GoalOracle
from ..association.projectors import LatentSupport
from ..config import StackConfig
from ..contracts.clock import ManualClock, SystemMonotonicClock
from ..contracts.cortical import TaskSpec
from ..contracts.packets import InterfaceSpec, SymbolicPrecondition
from ..contracts.rules import MilestoneSpec, PlanRequest
from ..contracts.world import F64, ComputeConfig
from ..cortex.chat import VirtualClock
from ..cortex.planner import (
    MockCortex,
    Planner,
    PreconditionPlanner,
    requires_frames,
    requires_snapshot,
)
from ..cortex.text import HashTextEncoder, TextEncoder
from ..diencephalon.hypothalamus.governor import ConfigProfile, Governor
from ..diencephalon.hypothalamus.profiles import planning_profiles
from ..diencephalon.thalamus.ood import OodMonitor
from ..embodiments.quadrotor import (
    MockQuadConfig,
    MockQuadrotor,
    Plant,
    QuadrotorEmbodiment,
    planar_goal_features,
)
from ..embodiments.rendering import SceneRenderer, require_renderer
from ..models import (
    SubcorticalModels,
    checkpoint_chunk_tail,
    checkpoint_renderer,
    require_chunk_tail,
)
from ..numerics import KnnScore
from ..platform.jetson import ORIN_NANO_SUPER_8GB, DeviceProfile
from ..runtime.cortex_link import CortexInvocation
from ..runtime.lockstep import LockstepRunner, RunSummary
from ..runtime.placement import to_models
from .baselines import FixedModeGovernor, ReactiveGovernor
from .registry import ARRIVAL_M, POSE_YAW_RAD, RuntimeOptions
from .scenarios import Scenario

__all__ = [
    "MissionConfig",
    "MissionPlant",
    "MissionResult",
    "Outcome",
    "PreconditionPlanner",
    "check_chunk_tails",
    "check_renderers",
    "corridor_support",
    "fly",
    "goal_precondition",
    "mission_base_stack",
    "mission_precondition",
    "mission_profiles",
    "mission_stack",
    "mission_task",
    "mock_plant",
    "pose_test",
    "scene_goal_oracle",
    "seeded_models",
]


class Outcome(Enum):
    """How a mission ended (H7)."""

    SUCCESS = "success"
    COLLISION = "collision"
    TERMINAL = "terminal"
    TIMEOUT = "timeout"


@dataclass(frozen=True, slots=True, kw_only=True)
class MissionConfig:
    """Mission budget and success criterion.

    Attributes:
        duration_s: time budget of one mission [s].
        goal_tolerance_m: radius of the final waypoint's ball [m].
        settle_s: time the vehicle must stay in that ball [s].
        tail_s: the run continues this long after the outcome [s] (the DAgger collector
            needs the commands after the last usable step as chunk targets).
    """

    duration_s: float = 20.0
    goal_tolerance_m: float = 0.75
    settle_s: float = 1.0
    tail_s: float = 0.0

    def __post_init__(self) -> None:
        if self.duration_s <= 0.0 or self.goal_tolerance_m <= 0.0:
            raise ValueError("duration_s and goal_tolerance_m must be positive")
        if self.settle_s < 0.0 or self.tail_s < 0.0:
            raise ValueError("settle_s and tail_s must be non-negative")


class MissionPlant(Protocol):
    """What :func:`fly` reads from the vehicle: ground-truth position and contact."""

    @property
    def position(self) -> F64: ...

    @property
    def crashed(self) -> bool: ...


@dataclass(frozen=True, slots=True)
class MissionResult:
    """Outcome of one mission.

    Attributes:
        outcome: see :class:`Outcome`.
        duration_s: time until the outcome (the budget for a timeout) [s].
        completion_s: start of the successful stay [s], or NaN.
        final_distance_m: horizontal distance to the final waypoint at the outcome [m].
        ticks: brainstem ticks run, tail included.
        summary: the lockstep runner's counters.
    """

    outcome: Outcome
    duration_s: float
    completion_s: float
    final_distance_m: float
    ticks: int
    summary: RunSummary


def mock_plant(spec: InterfaceSpec, scenario: Scenario, altitude_m: float = 1.5) -> MockQuadrotor:
    """The mock vehicle in ``scenario``'s world, seen with the world's renderer and its seed
    as the texture seed."""
    return MockQuadrotor(
        spec,
        scenario.obstacles_xy,
        MockQuadConfig(
            obstacle_radius_m=scenario.obstacle_radius_m,
            altitude_m=altitude_m,
            renderer=scenario.renderer,
            texture_seed=scenario.seed,
        ),
        start_xy=scenario.start_xy,
        yaw_rad=scenario.start_yaw_rad,
    )


def goal_precondition(
    d_state: int, radius_m: float, yaw_rad: float | None = None
) -> SymbolicPrecondition:
    """``Gamma``: the waypoint lies within ``radius_m`` of the vehicle along both horizontal
    body axes (slots 9-10 of ``S_t``, decision I1) and, with ``yaw_rad``, its yaw within
    ``yaw_rad`` of the vehicle's (slot 12, wrapped to ``[-pi, pi)``): four or six linear
    inequalities, the SMT-decidable fragment of B3. With ``ARRIVAL_M`` and ``POSE_YAW_RAD`` it is
    the pose test of a milestone (Milestone 14)."""
    if radius_m <= 0.0:
        raise ValueError("radius_m must be positive")
    if yaw_rad is not None and not 0.0 < yaw_rad <= math.pi:
        raise ValueError("yaw_rad must lie in (0, pi] or be None")
    goal = QuadrotorEmbodiment.GOAL
    rows = [(goal.start, 1.0), (goal.start, -1.0), (goal.start + 1, 1.0), (goal.start + 1, -1.0)]
    bounds = [radius_m] * 4
    labels = ["dx<=r", "-dx<=r", "dy<=r", "-dy<=r"]
    if yaw_rad is not None:
        rows += [(goal.start + 3, 1.0), (goal.start + 3, -1.0)]
        bounds += [yaw_rad] * 2
        labels += ["dyaw<=t", "-dyaw<=t"]
    a = np.zeros((len(rows), d_state), dtype=np.float32)
    for row, (slot, sign) in enumerate(rows):
        a[row, slot] = sign
    return SymbolicPrecondition(a=a, b=np.asarray(bounds, dtype=np.float32), labels=tuple(labels))


def pose_test(
    pose: npt.ArrayLike,
    waypoint: npt.ArrayLike,
    *,
    radius_m: float = ARRIVAL_M,
    yaw_rad: float | None = POSE_YAW_RAD,
) -> npt.NDArray[np.bool_]:
    """The pose test (:func:`goal_precondition`) on logged decisions (Milestone 14).

    Args:
        pose: vehicle poses ``(x, y, z, yaw)`` [m, m, m, rad], ``(N, 4)``.
        waypoint: their milestones' waypoints ``(x, y, z, yaw)``, ``(N, 4)``; a row that is not
            finite has no milestone and fails.
        radius_m, yaw_rad: the test's radius and yaw tolerance (``None``: position only).

    Returns:
        ``(N,)`` bool: the gate's precondition holds, evaluated as the fast loop does on the
        goal slots of ``S_t`` (float32 features, float64 comparison, inclusive bounds).
    """
    p = np.asarray(pose, dtype=np.float64).reshape(-1, 4)
    w = np.asarray(waypoint, dtype=np.float64).reshape(-1, 4)
    precondition = goal_precondition(QuadrotorEmbodiment.GOAL.stop, radius_m, yaw_rad)
    goal = QuadrotorEmbodiment.GOAL
    features = planar_goal_features(p, w).astype(np.float64)
    lhs = features @ precondition.a[:, goal].astype(np.float64).T
    holds = np.all(lhs <= precondition.b.astype(np.float64)[None, :], axis=1)
    return np.asarray(holds & np.isfinite(w).all(axis=1), dtype=np.bool_)


def corridor_support(
    models: SubcorticalModels,
    plant_factory: Callable[[tuple[float, float], float], Plant],
    scenario: Scenario,
    *,
    spacing_m: float = 0.5,
    lateral_m: tuple[float, ...] = (-0.5, 0.0, 0.5),
    k: int = 3,
) -> LatentSupport:
    """Latent support of the mission corridor (Stage S0 stand-in for the hippocampal store).

    Frames are rendered along the polyline start -> waypoints, at the given lateral offsets
    and facing along the leg, and encoded by ``models``. The resulting k-NN test (G1) is what
    a vehicle that has flown this corridor before would hold in memory.
    """
    points = [np.array(scenario.start_xy, dtype=np.float64)] + [
        np.array(w[:2], dtype=np.float64) for w in scenario.waypoints
    ]
    poses: list[tuple[tuple[float, float], float]] = []
    for a, b in itertools.pairwise(points):
        leg = b - a
        length = float(np.linalg.norm(leg))
        if length < 1e-9:
            continue
        heading = math.atan2(float(leg[1]), float(leg[0]))
        normal = np.array([-leg[1], leg[0]]) / length
        for step in range(int(length / spacing_m) + 1):
            centre = a + leg * min(step * spacing_m / length, 1.0)
            for offset in lateral_m:
                xy = centre + offset * normal
                poses.append(((float(xy[0]), float(xy[1])), heading))
    frames = np.stack([plant_factory(xy, yaw).observe(0).views for xy, yaw in poses])
    with torch.no_grad():
        z, _ = models.encode(to_models(models, frames))
    bank = z.float().cpu().numpy().astype(np.float64)
    return LatentSupport(KnnScore(bank, k=min(k, bank.shape[0] - 1), min_scale=1e-6))


def mission_profiles(
    stack: Stack, device: DeviceProfile, options: RuntimeOptions
) -> tuple[ConfigProfile, ...] | None:
    """The governor's configuration set ``X`` of one mission: None for the planning profiles
    as they are (the governor fills them in); otherwise the planning profiles restricted to the
    arm's solver steps and forward heads and, with ``governor_t_age == "ell_max"``, every
    profile's decision age raised to at least the stack's ``chunk.ell_max_us`` (Milestone 14,
    E0), so that Proposition 4's safe speed assumes the age the chunks are held to."""
    floored = options.governor_t_age == "ell_max"
    if options.euler_steps is None and options.ensemble_heads is None and not floored:
        return None
    report = stack.models.parameter_report()
    kwargs: dict[str, Any] = {}
    if options.euler_steps is not None:
        kwargs["euler_steps"] = options.euler_steps
    if options.ensemble_heads is not None:
        kwargs["ensemble_heads"] = options.ensemble_heads
    profiles = planning_profiles(
        device,
        encoder=report["encoder"],
        selector=report["selector"],
        predictor=report["predictor"],
        solver=report["solver"],
        n_ensemble=stack.spec.n_ensemble,
        **kwargs,
    )
    if floored:
        floor = stack.cfg.chunk.ell_max_us
        profiles = tuple(
            p if p.t_age_us >= floor else dataclasses.replace(p, t_age_us=floor) for p in profiles
        )
    return profiles


def mission_base_stack(
    cfg: StackConfig,
    plant: Plant,
    *,
    models: SubcorticalModels,
    options: RuntimeOptions,
    clock: ManualClock | SystemMonotonicClock | None = None,
    support: LatentSupport | None = None,
    ood: OodMonitor | None = None,
    device: DeviceProfile = ORIN_NANO_SUPER_8GB,
) -> Stack:
    """The stack of one mission without its cortex: the arm's safety switches, its governor or
    fixed compute configuration. :func:`mission_stack` adds the lockstep cortex,
    :func:`~brain_vpa.eval.realtime.realtime_mission_stack` a process cortex."""
    if options.needs_support and support is None:
        raise ValueError("these runtime options need a latent support")
    stack = build_stack(
        cfg,
        plant,
        clock=clock,
        models=models,
        ood=ood,
        admissibility=support if options.admissibility else None,
        shield_mode=options.shield,
        attenuation=options.attenuation,
    )
    opts = options
    profiles = mission_profiles(stack, device, opts)
    if opts.governor != "none":
        policy: Callable[..., Governor] | None = {
            "allostatic": None,
            "fixed": FixedModeGovernor,
            "reactive": ReactiveGovernor,
        }[opts.governor]
        attach_governor(stack, device=device, profiles=profiles, policy=policy)
    elif opts.euler_steps is not None or opts.ensemble_heads is not None:
        base = default_settings(stack.spec, cfg.lcne.theta0)
        chi = ComputeConfig(
            power_mode=base.chi.power_mode,
            euler_steps=(opts.euler_steps or (base.chi.euler_steps,))[0],
            ensemble_heads=(opts.ensemble_heads or (base.chi.ensemble_heads,))[0],
        )
        stack.ports.settings.publish(dataclasses.replace(base, chi=chi))
    return stack


def mission_precondition(options: RuntimeOptions, d_state: int) -> SymbolicPrecondition | None:
    """The milestones' precondition of an arm (the pose test of the geometric and combined
    gates), or None."""
    if not options.preconditions:
        return None
    return goal_precondition(d_state, options.precondition_radius_m, options.precondition_yaw_rad)


def mission_stack(
    cfg: StackConfig,
    plant: Plant,
    scenario: Scenario,
    *,
    models: SubcorticalModels,
    options: RuntimeOptions | None = None,
    clock: ManualClock | None = None,
    text: TextEncoder | None = None,
    support: LatentSupport | None = None,
    ood: OodMonitor | None = None,
    device: DeviceProfile = ORIN_NANO_SUPER_8GB,
    base_latency_us: int = 100_000,
    cortex: Planner | None = None,
    planner_clock: VirtualClock | None = None,
) -> Stack:
    """Assemble the stack of one mission with an arm's runtime options.

    ``support`` is required when the options use the latent support (A10). ``ood`` is the
    thalamic OOD monitor (G2) of the mission, a fresh one per mission (it counts
    consecutive novel decisions); without it the OOD score is 0.

    ``cortex`` replaces the mock planner (a VLM on a double, Milestone 17); it is attached with
    what it says it needs (the snapshot, its frames) and gets the arm's precondition. Every
    request carries the mission's task: the instruction and the scenario's waypoints.
    ``planner_clock`` is the virtual clock such a planner runs on: its calls then take their
    time on it (:class:`~brain_vpa.runtime.cortex_link.InlineCortexLink`).
    """
    opts = options if options is not None else RuntimeOptions()
    stack = mission_base_stack(
        cfg,
        plant,
        models=models,
        options=opts,
        clock=clock,
        support=support,
        ood=ood,
        device=device,
    )
    planner: Planner = (
        MockCortex(list(scenario.waypoints), min_free_range_m=cfg.bus.min_free_range_m)
        if cortex is None
        else cortex
    )
    oracle = scene_goal_oracle(models, plant, scenario) if opts.goal == "oracle" else None
    precondition = mission_precondition(opts, stack.spec.d_state)
    if precondition is not None:
        planner = PreconditionPlanner(planner, precondition)
    attach_cortex(
        stack,
        planner,
        instruction=scenario.instruction,
        text=text if text is not None else HashTextEncoder(stack.spec.d_text),
        support=support if opts.goal_support == "retrieval" else None,
        base_latency_us=base_latency_us,
        invocation=CortexInvocation(opts.cortex, opts.cortex_period_us),
        oracle=oracle,
        task=mission_task(scenario),
        frames=requires_frames(planner),
        require_snapshot=requires_snapshot(planner),
        planner_clock=planner_clock,
    )
    return stack


def mission_task(scenario: Scenario) -> TaskSpec:
    """The task of a mission beside its instruction: the scenario's waypoints, in order
    (Milestone 17). Its fence and altitude band are the platform's."""
    return TaskSpec(
        instruction=scenario.instruction,
        goals=np.asarray(scenario.waypoints, dtype=np.float64).reshape(-1, 4),
    )


def scene_goal_oracle(models: SubcorticalModels, plant: Plant, scenario: Scenario) -> GoalOracle:
    """Goal latents from the simulator (``RuntimeOptions.goal = "oracle"``): the encoded view
    at each milestone's waypoint pose ``(x, y, z, yaw)``, rendered with the mock plant's camera
    in ``scenario``'s world, as the fast loop would see it on arrival."""
    if not isinstance(plant, MockQuadrotor):
        raise ValueError("the goal oracle renders with the mock plant's camera")
    cam = plant.cfg
    camera = SceneRenderer(
        models.spec,
        scenario.obstacles_xy,
        radius_m=cam.obstacle_radius_m,
        fov_rad=cam.fov_rad,
        depth_range_m=cam.depth_range_m,
        renderer=cam.renderer,
        texture_seed=cam.texture_seed,
    )

    def oracle(request: PlanRequest, milestone: MilestoneSpec) -> npt.NDArray[np.float64]:
        if milestone.waypoint is None:
            raise ValueError("the goal oracle needs a waypoint for every milestone")
        w = np.asarray(milestone.waypoint, dtype=np.float64)
        views = camera.render(w[:3], float(w[3]) if w.shape[0] > 3 else 0.0)
        with torch.no_grad():
            z, _ = models.encode(to_models(models, views[None]))
        latent: npt.NDArray[np.float64] = z[0].double().cpu().numpy()
        return latent

    return oracle


def fly(
    stack: Stack,
    vehicle: MissionPlant,
    scenario: Scenario,
    cfg: MissionConfig | None = None,
    *,
    runner: LockstepRunner | None = None,
) -> MissionResult:
    """Run the lockstep stack until the mission has an outcome (then ``tail_s`` more)."""
    mission = cfg if cfg is not None else MissionConfig()
    the_runner = runner if runner is not None else stack.lockstep()
    delta_us = stack.schedule.delta_b_us
    budget = math.ceil(mission.duration_s * 1e6 / delta_us)
    settle = math.ceil(mission.settle_s * 1e6 / delta_us)
    goal = scenario.goal[:2]
    inside, outcome, ticks = 0, Outcome.TIMEOUT, 0
    completion = math.nan
    for ticks in range(1, budget + 1):
        the_runner.step()
        distance = float(np.linalg.norm(np.asarray(vehicle.position)[:2] - goal))
        if vehicle.crashed:
            outcome = Outcome.COLLISION
            break
        if stack.fast.terminal:
            outcome = Outcome.TERMINAL
            break
        inside = inside + 1 if distance <= mission.goal_tolerance_m else 0
        if inside >= max(settle, 1):
            outcome = Outcome.SUCCESS
            completion = (ticks - inside + 1) * delta_us / 1e6
            break
    duration = ticks * delta_us / 1e6
    final = float(np.linalg.norm(np.asarray(vehicle.position)[:2] - goal))
    for _ in range(math.ceil(mission.tail_s * 1e6 / delta_us)):
        the_runner.step()
        ticks += 1
    return MissionResult(outcome, duration, completion, final, ticks, the_runner.summary)


def _record(path: str) -> dict[str, Any]:
    """A checkpoint's payload, memory-mapped: its records are read without its tensors."""
    try:
        payload: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError:  # written without the zip format: no memory map
        payload = torch.load(path, map_location="cpu", weights_only=True)
    return payload


def check_chunk_tails(configs: Mapping[str, StackConfig]) -> dict[str, str]:
    """Refuse, before any flight, an arm whose checkpoint's ``L_swap`` tail starts after its
    stack's (Milestone 15, D9: :func:`~brain_vpa.models.require_chunk_tail`); the notes of the
    others (a tail that starts earlier, or none penalised), by arm. Arms without a checkpoint
    fly untrained weights, which have no tail."""
    notes: dict[str, str] = {}
    payloads: dict[str, dict[str, Any]] = {}
    for arm, config in sorted(configs.items()):
        if config.checkpoint is None:
            continue
        path = str(config.checkpoint)
        if path not in payloads:
            payloads[path] = _record(path)
        spec = config.spec()
        trained = checkpoint_chunk_tail(payloads[path], spec.knot_spacing_us)
        note = require_chunk_tail(
            trained, config.chunk.build(spec), source=f"the checkpoint {path}"
        )
        if note is not None:
            notes[arm] = note
    return notes


def check_renderers(
    renderer: int,
    *,
    checkpoints: Iterable[str | Path] = (),
    calibration_renderer: int | None = None,
    calibration: str | Path | None = None,
    models: SubcorticalModels | None = None,
) -> None:
    """Refuse checkpoints, a calibration or models made from frames of another renderer than
    the one the worlds render with (``scenario.renderer``; Milestone 13).

    A checkpoint's record is read without loading its tensors (memory-mapped).
    """
    for path in sorted({str(p) for p in checkpoints}):
        payload = _record(path)
        require_renderer(checkpoint_renderer(payload), renderer, source=f"the checkpoint {path}")
    if calibration is not None:
        require_renderer(
            calibration_renderer, renderer, source=f"the calibration {Path(calibration)}"
        )
    if models is not None:
        require_renderer(models.renderer, renderer, source="the models")


def seeded_models(spec: InterfaceSpec, cfg: StackConfig) -> SubcorticalModels:
    """Fast-loop models of ``cfg`` (random weights drawn from ``cfg.seed`` unless
    ``cfg.checkpoint`` is set), so that arms with the same model configuration share
    identical weights."""
    with torch.random.fork_rng():
        torch.manual_seed(cfg.seed)
        return load_models(spec, cfg)
