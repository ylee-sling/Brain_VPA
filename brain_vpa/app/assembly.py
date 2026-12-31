# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Composition root: wires the eight parts and the three buses into one online stack.

This is the one place that imports several regions. It builds single-writer mailboxes, hands
each tier exactly the endpoints it owns, and returns the pieces a runner needs.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from ..amygdala.attenuation import attenuate
from ..amygdala.shield import BarrierShield, MonitorShield
from ..association.composer import GoalComposer, GoalOracle
from ..association.projectors import BodyBearing, GoalProjector, LatentSupport
from ..basal_ganglia.escalation import RuleEngine, StopLine
from ..brainstem.executor import Executor
from ..brainstem.lc_ne import wake_threshold
from ..config import StackConfig
from ..contracts.buses import (
    AdmissibilityCheck,
    BusSet,
    LatestValue,
    SpscRing,
    always_admissible,
    make_buses,
)
from ..contracts.clock import ChunkTiming, ManualClock, SystemMonotonicClock, TierSchedule
from ..contracts.cortical import SnapshotWindow, TaskSpec
from ..contracts.packets import EnergyThermalState, InterfaceSpec
from ..contracts.rules import CorticalTrace
from ..contracts.world import ComputeConfig, GovernorSettings, Pose, Shield, StepRecord
from ..cortex.chat import VirtualClock
from ..cortex.planner import Planner, requires_frames, requires_snapshot
from ..cortex.text import HashTextEncoder, TextEncoder
from ..diencephalon.hypothalamus.barriers import ThermalBarrier
from ..diencephalon.hypothalamus.governor import ConfigProfile, Governor, GovernorConfig
from ..diencephalon.hypothalamus.profiles import planning_profiles
from ..diencephalon.thalamus.ood import OodMonitor
from ..embodiments.quadrotor import Embodiment, Plant, QuadrotorEmbodiment
from ..hippocampus.episodes import EpisodeBook, HippocampusWriter, SalienceWeights
from ..hippocampus.store import EpisodicStore
from ..models import SubcorticalModels, require_chunk_tail
from ..platform.jetson import ORIN_NANO_SUPER_8GB, DeviceProfile
from ..platform.resources import (
    ActuationPower,
    PowerThermalSensor,
    SimulatedPowerThermal,
    ThermalParams,
)
from ..runtime.cortex_link import (
    CortexInvocation,
    CortexService,
    InlineCortexLink,
    ProcessCortexLink,
)
from ..runtime.fast_loop import FastLoop, FastLoopPorts
from ..runtime.governor_loop import GovernorLoop
from ..runtime.lockstep import LockstepRunner, ThreadedRunner
from ..runtime.reflex_loop import ReflexLoop

__all__ = [
    "Stack",
    "attach_cortex",
    "attach_governor",
    "attach_hippocampus",
    "build_stack",
    "cortex_service",
    "default_settings",
    "load_models",
]


def default_settings(spec: InterfaceSpec, theta0: float) -> GovernorSettings:
    """Settings in force before the governor has run: full configuration, no speed cap."""
    chi = ComputeConfig(power_mode="default", euler_steps=2, ensemble_heads=spec.n_ensemble)
    return GovernorSettings(t_us=0, chi=chi, speed_cap_mps=math.inf, theta_w=theta0)


def load_models(spec: InterfaceSpec, cfg: StackConfig) -> SubcorticalModels:
    """Build the fast-loop models and restore ``cfg.checkpoint`` if one is given."""
    models = SubcorticalModels(spec, cfg.model)
    if cfg.checkpoint is not None:
        payload: dict[str, Any] = torch.load(
            Path(cfg.checkpoint), map_location="cpu", weights_only=True
        )
        models.load_checkpoint(payload)
    return models.eval()


@dataclass(slots=True)
class Stack:
    """The assembled online stack."""

    cfg: StackConfig
    spec: InterfaceSpec
    schedule: TierSchedule
    timing: ChunkTiming
    clock: ManualClock | SystemMonotonicClock
    buses: BusSet
    models: SubcorticalModels
    shield: BarrierShield
    executor: Executor
    reflex: ReflexLoop
    fast: FastLoop
    ports: FastLoopPorts
    stop_line: StopLine
    log: SpscRing[StepRecord]
    plant: Plant
    embodiment: Embodiment
    traces: SpscRing[CorticalTrace]
    sleep_pressure: LatestValue[float]
    governor: GovernorLoop | None = None
    #: The lockstep cortex (a background party) or a process cortex (its own thread, started
    #: and stopped by whoever runs the stack: the real-time missions of Milestone 14).
    cortex: InlineCortexLink | ProcessCortexLink | None = None
    hippocampus: HippocampusWriter | None = None
    background: list[Callable[[int], None]] = field(default_factory=list)
    shield_monitor: MonitorShield | None = None

    def lockstep(self, **kwargs: Any) -> LockstepRunner:
        """Lockstep runner over this stack; requires a :class:`ManualClock`.

        An attached governor runs on governor ticks; attached background parties (cortex
        link, hippocampus writer) run on every tick, after the two fast tiers.
        """
        if not isinstance(self.clock, ManualClock):
            raise TypeError("lockstep needs a ManualClock")
        kwargs.setdefault("latency_ticks", self.cfg.chunk.latency_ticks)
        kwargs.setdefault(
            "decision_divider", lambda: self.ports.settings.read().chi.decision_divider
        )
        if self.governor is not None:
            kwargs.setdefault("governor", self.governor.step)
        extra = kwargs.pop("background", None)
        parties = [*self.background, *([extra] if extra is not None else [])]
        if parties:

            def background(now_us: int) -> None:
                for party in parties:
                    party(now_us)

            kwargs["background"] = background
        return LockstepRunner(
            schedule=self.schedule,
            clock=self.clock,
            plant=self.plant,
            reflex=self.reflex,
            fast=self.fast,
            **kwargs,
        )

    def threaded(self, **kwargs: Any) -> ThreadedRunner:
        """Wall-clock runner over this stack; requires a :class:`SystemMonotonicClock`.

        An attached governor and the background parties (and ``background=``) run on the
        runner's slow thread. A lockstep cortex (:class:`InlineCortexLink`) is left out: a
        threaded stack talks to its cortex through a :class:`ProcessCortexLink`.
        """
        if not isinstance(self.clock, SystemMonotonicClock):
            raise TypeError("a threaded runner needs a SystemMonotonicClock")
        if self.governor is not None:
            kwargs.setdefault("governor", self.governor.step)
        extra = kwargs.pop("background", None)
        parties = [p for p in self.background if not isinstance(p, InlineCortexLink)]
        parties += [extra] if extra is not None else []
        if parties:

            def background(now_us: int) -> None:
                for party in parties:
                    party(now_us)

            kwargs["background"] = background
        return ThreadedRunner(
            schedule=self.schedule,
            clock=self.clock,
            plant=self.plant,
            reflex=self.reflex,
            fast=self.fast,
            **kwargs,
        )


def build_stack(
    cfg: StackConfig,
    plant: Plant,
    *,
    clock: ManualClock | SystemMonotonicClock | None = None,
    models: SubcorticalModels | None = None,
    embodiment: Embodiment | None = None,
    admissibility: AdmissibilityCheck | None = None,
    ood: OodMonitor | None = None,
    rules: RuleEngine | None = None,
    enforce_ownership: bool = True,
    log_capacity: int = 4_096,
    shield_mode: str = "enforce",
    attenuation: bool = True,
) -> Stack:
    """Assemble the online stack around ``plant``.

    Args:
        cfg: stack configuration.
        plant: vehicle or simulator; also the actuator port, which the executor claims.
        clock: the one monotonic clock (a fresh :class:`ManualClock` by default).
        models: prebuilt fast-loop models (default: from ``cfg.model`` and ``cfg.checkpoint``).
        embodiment: embodiment adapter (default: quadrotor).
        admissibility: D-bus admissibility check (G1); default accepts every goal.
        ood: thalamic out-of-distribution monitor.
        rules: consolidated recovery rules.
        enforce_ownership: keep the single-writer debug guards on.
        shield_mode: ``"enforce"`` executes ``Pi``; ``"monitor"`` runs it without executing
            its output (:class:`MonitorShield`, ablation A2 "no shield" only).
        attenuation: apply the amygdala's speed attenuation and brake-and-hold of Eq. (7).
            ``False`` is ablation A2 only; ``sigma_crit`` still drives the fast loop's
            UNCERTAINTY cause and the LC-NE gate.

    The two ablation switches are arguments, not configuration keys, so that no deployment
    file can turn a safety layer off.
    """
    if shield_mode not in ("enforce", "monitor"):
        raise ValueError("shield_mode must be 'enforce' or 'monitor'")
    base_spec = cfg.spec()
    fast_models = models if models is not None else load_models(base_spec, cfg)
    # A registry version with consolidated skills has a larger vocabulary than the base spec.
    spec = dataclasses.replace(base_spec, n_primitives=fast_models.n_primitives)
    schedule = cfg.schedule.build()
    timing = cfg.chunk.build(spec)
    # Every knot this stack executes beyond the cross-fade must have been held to K3 in
    # training (Milestone 15, D9); the flying tools report the notes of an earlier tail.
    require_chunk_tail(fast_models.chunk_tail, timing, source="the models")
    the_clock = clock if clock is not None else ManualClock()
    adapter = embodiment if embodiment is not None else QuadrotorEmbodiment(spec)
    pose_box: LatestValue[Pose | None] = LatestValue(
        None, name="pose", enforce_ownership=enforce_ownership
    )
    buses = make_buses(
        spec,
        schedule,
        timing,
        cfg.bus.build(),
        refractory_us=cfg.bus.refractory_us,
        admissibility=admissibility if admissibility is not None else always_admissible,
        milestone_bearing=BodyBearing(pose_box, adapter.bearing),
        t0_us=the_clock.now_us(),
        n_miss_required=cfg.chunk.n_miss_required,
        x_history_depth=cfg.chunk.history_depth,
        enforce_ownership=enforce_ownership,
    )
    shield = BarrierShield(spec, cfg.shield, tick_us=schedule.delta_b_us)
    monitor = MonitorShield(shield) if shield_mode == "monitor" else None
    executed: Shield = shield if monitor is None else monitor
    attenuation_cfg = cfg.attenuation
    attenuate_speed = bool(attenuation)

    def amygdala(sigma_bar: float) -> tuple[float, bool]:
        if not attenuate_speed:
            return 1.0, False
        result = attenuate(sigma_bar, attenuation_cfg)
        return result.alpha, result.brake_hold

    executor = Executor(
        spec, timing, buses.x, executed, plant, amygdala, enforce_ownership=enforce_ownership
    )
    ports = FastLoopPorts(
        settings=LatestValue(
            default_settings(spec, cfg.lcne.theta0),
            name="governor settings",
            enforce_ownership=enforce_ownership,
        ),
        shield_summary=executor.shield_summary,
        efference=executor.efference,
        shield_active=LatestValue(False, name="shield active", enforce_ownership=enforce_ownership),
        energy=LatestValue(
            EnergyThermalState(energy_j=1.0e5, theta_c=40.0),
            name="energy and thermal state",
            enforce_ownership=enforce_ownership,
        ),
        recover=LatestValue(False, name="recover", enforce_ownership=enforce_ownership),
        shield_index=LatestValue(0, name="shield index", enforce_ownership=enforce_ownership),
        pose=pose_box,
        latent=LatestValue(None, name="latent snapshot", enforce_ownership=enforce_ownership),
        snapshots=LatestValue(
            SnapshotWindow(), name="snapshot window", enforce_ownership=enforce_ownership
        ),
    )
    stop_line = StopLine(("cortex", "governor", "operator"), enforce_ownership=enforce_ownership)
    reflex = ReflexLoop(
        executor,
        plant.shield_observation,
        settings=ports.settings,
        stop_line=stop_line,
        recover=ports.recover,
        shield_index=ports.shield_index,
        shield_active=ports.shield_active,
    )
    log: SpscRing[StepRecord] = SpscRing(
        log_capacity, name="episodic log", enforce_ownership=enforce_ownership
    )
    fast_cfg = dataclasses.replace(
        cfg.fast, sigma_crit=cfg.attenuation.sigma_crit, alpha_sigma=cfg.attenuation.alpha_sigma
    )
    fast = FastLoop(
        spec=spec,
        buses=buses,
        models=fast_models,
        embodiment=adapter,
        ports=ports,
        cfg=fast_cfg,
        ladder=cfg.ladder,
        lcne=cfg.lcne,
        ood=ood,
        rules=rules,
        log=log,
    )
    return Stack(
        cfg=cfg,
        spec=spec,
        schedule=schedule,
        timing=timing,
        clock=the_clock,
        buses=buses,
        models=fast_models,
        shield=shield,
        executor=executor,
        reflex=reflex,
        fast=fast,
        ports=ports,
        stop_line=stop_line,
        log=log,
        plant=plant,
        embodiment=adapter,
        traces=SpscRing(64, name="cortical traces", enforce_ownership=enforce_ownership),
        sleep_pressure=LatestValue(0.0, name="sleep pressure", enforce_ownership=enforce_ownership),
        shield_monitor=monitor,
    )


def attach_governor(
    stack: Stack,
    *,
    device: DeviceProfile = ORIN_NANO_SUPER_8GB,
    sensor: PowerThermalSensor | None = None,
    profiles: tuple[ConfigProfile, ...] | None = None,
    thermal: ThermalParams | None = None,
    actuation: ActuationPower | None = None,
    cfg: GovernorConfig | None = None,
    gamma_theta: float = 0.1,
    e_reserve_j: float | Callable[[], float] = 0.0,
    e_need_j: Callable[[], float] | None = None,
    sleep_pressure: LatestValue[float] | None = None,
    idle: Callable[[], bool] | None = None,
    policy: Callable[..., Governor] | None = None,
) -> GovernorLoop:
    """Build the hypothalamic governor for ``device`` and attach it to the stack.

    Without ``profiles`` the configuration set is filled from the roofline model
    (:func:`planning_profiles`); without ``sensor`` the battery and the junction temperature
    are simulated with Eqs. (19)-(20). ``policy`` replaces the allostatic :class:`Governor`
    by a class with the same constructor (the baselines of ablation A4).
    """
    thermal_params = thermal if thermal is not None else ThermalParams()
    power = actuation if actuation is not None else ActuationPower()
    governor_cfg = cfg if cfg is not None else GovernorConfig()
    if profiles is None:
        report = stack.models.parameter_report()
        profiles = planning_profiles(
            device,
            encoder=report["encoder"],
            selector=report["selector"],
            predictor=report["predictor"],
            solver=report["solver"],
            n_ensemble=stack.spec.n_ensemble,
        )
    t_g_s = stack.schedule.t_g_us / 1e6
    governor = (policy if policy is not None else Governor)(
        profiles,
        ThermalBarrier(thermal_params, gamma_theta, t_g_s),
        power,
        governor_cfg,
        decision_period_us=stack.schedule.t_d_us,
        wake_threshold=functools.partial(wake_threshold, stack.cfg.lcne),
    )
    loop = GovernorLoop(
        governor,
        sensor if sensor is not None else SimulatedPowerThermal(thermal_params, power),
        ports=stack.ports,
        buses=stack.buses,
        stop_line=stack.stop_line,
        speed_channels=stack.spec.speed_idx,
        e_reserve_j=e_reserve_j,
        e_need_j=e_need_j,
        sleep_pressure=sleep_pressure if sleep_pressure is not None else stack.sleep_pressure,
        idle=idle,
    )
    stack.governor = loop
    return loop


def cortex_service(
    stack: Stack,
    *,
    instruction: str,
    projector: GoalProjector | None = None,
    support: LatentSupport | None = None,
    traces: SpscRing[CorticalTrace] | None = None,
    oracle: GoalOracle | None = None,
    task: TaskSpec | None = None,
    frames: bool = False,
    require_snapshot: bool = False,
    reply_budget_us: int | None = None,
    ttl_cover: bool = True,
) -> CortexService:
    """Cortex-side endpoint of the D-bus and the I-bus for this stack.

    ``P_down`` is ``projector``, else the one the models carry (trained by
    ``brain-vpa-train-pdown``), else an untrained one (it proposes the snapshot latent). Its
    waypoint-aware code uses the embodiment's goal feature. ``oracle`` replaces it by goal
    latents from the simulator (Milestone 13 diagnostic arm).

    The service reads the stack's snapshot window (the cortical contract, Milestone 17), so
    a request carries the snapshot it is made from. ``task`` is the task beside its
    instruction; ``frames`` passes the snapshots' frames on to the planner (off: none is);
    ``require_snapshot`` makes the first request wait for the first snapshot (a planner that
    plans from it; implied by ``frames``). ``reply_budget_us`` is each request's reply budget
    (default ``T_C^max``) and ``ttl_cover`` lengthens a plan's TTL to cover its reply time
    (Milestone 17, phase C; see :class:`~brain_vpa.runtime.cortex_link.CortexService`).
    """
    spec = stack.spec
    p_down = projector if projector is not None else stack.models.goal_projector
    if p_down is None:
        p_down = GoalProjector(spec.d_text, spec.d_latent, d_goal=spec.d_goal_feature)
    return CortexService(
        GoalComposer(
            spec, p_down, support, goal_feature=stack.embodiment.goal_feature, oracle=oracle
        ),
        stack.buses.d,
        stack.buses.i.subscribe("cortex"),
        instruction=instruction,
        pose=stack.ports.pose,
        snapshot=stack.ports.latent,
        traces=traces if traces is not None else stack.traces,
        snapshots=stack.ports.snapshots,
        task=task,
        frames=frames,
        require_snapshot=require_snapshot,
        reply_budget_us=reply_budget_us,
        ttl_cover=ttl_cover,
    )


def attach_cortex(
    stack: Stack,
    planner: Planner,
    *,
    instruction: str,
    text: TextEncoder | None = None,
    projector: GoalProjector | None = None,
    support: LatentSupport | None = None,
    traces: SpscRing[CorticalTrace] | None = None,
    base_latency_us: int = 100_000,
    invocation: CortexInvocation | None = None,
    oracle: GoalOracle | None = None,
    task: TaskSpec | None = None,
    frames: bool = False,
    require_snapshot: bool = False,
    reply_budget_us: int | None = None,
    retry_interval_us: int = 1_000_000,
    ttl_cover: bool = True,
    planner_clock: VirtualClock | None = None,
) -> InlineCortexLink:
    """Attach an in-process cortex for lockstep runs (Stage S0); ``invocation`` selects when
    it answers (ablation A1; default: every interrupt, at once). ``oracle``, ``task``,
    ``frames``, ``require_snapshot``, ``reply_budget_us`` and ``ttl_cover``: see
    :func:`cortex_service`; ``retry_interval_us`` and ``planner_clock``: see
    :class:`~brain_vpa.runtime.cortex_link.InlineCortexLink`.

    A planner that plans from the snapshot (``requires_snapshot``, a VLM) is attached only with
    ``require_snapshot=True``, and one that reads its frames only with ``frames=True``, stated
    here: the service's own ``frames`` implies the snapshot, the attachment does not (Milestone
    17). Both raise ``ValueError`` otherwise."""
    if requires_frames(planner) and not frames:
        raise ValueError("this planner reads the snapshot's frames: attach it with frames=True")
    if requires_snapshot(planner) and not require_snapshot:
        raise ValueError(
            "this planner plans from the snapshot: attach it with require_snapshot=True"
        )
    service = cortex_service(
        stack,
        instruction=instruction,
        projector=projector,
        support=support,
        traces=traces,
        oracle=oracle,
        task=task,
        frames=frames,
        require_snapshot=require_snapshot,
        reply_budget_us=reply_budget_us,
        ttl_cover=ttl_cover,
    )
    link = InlineCortexLink(
        service,
        planner,
        text if text is not None else HashTextEncoder(stack.spec.d_text),
        settings=stack.ports.settings if stack.governor is not None else None,
        base_latency_us=base_latency_us,
        invocation=invocation,
        retry_interval_us=retry_interval_us,
        planner_clock=planner_clock,
    )
    stack.cortex = link
    stack.background.append(link)
    return link


def attach_hippocampus(
    stack: Stack,
    root: str | Path,
    *,
    weights: SalienceWeights | None = None,
) -> HippocampusWriter:
    """Open the episodic store under ``root`` and attach the online hippocampus.

    The writer drains the fast loop's log ring, the hippocampus subscription of the I-bus and
    the ring of cortical traces; it publishes sleep pressure for the governor. In lockstep it
    runs as a background party; on hardware it gets its own low-priority thread.
    """
    store = EpisodicStore(Path(root), stack.spec)
    writer = HippocampusWriter(
        store,
        EpisodeBook(Path(root) / "episodes.jsonl"),
        log=stack.log,
        interrupts=stack.buses.i.subscribe("hippocampus"),
        traces=stack.traces,
        dbus=stack.buses.d,
        sleep_pressure=stack.sleep_pressure,
        weights=weights
        if weights is not None
        else SalienceWeights(sigma_crit=stack.cfg.attenuation.sigma_crit),
        max_gap_us=10 * stack.schedule.t_d_us,
    )
    stack.hippocampus = writer
    stack.background.append(writer)
    return writer
