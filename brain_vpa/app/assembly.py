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
from ..amygdala.shield import BarrierShield
from ..association.composer import GoalComposer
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
from ..contracts.packets import EnergyThermalState, InterfaceSpec
from ..contracts.rules import CorticalTrace
from ..contracts.world import ComputeConfig, GovernorSettings, Pose, StepRecord
from ..cortex.planner import Planner
from ..cortex.text import HashTextEncoder, TextEncoder
from ..diencephalon.hypothalamus.barriers import ThermalBarrier
from ..diencephalon.hypothalamus.governor import ConfigProfile, Governor, GovernorConfig
from ..diencephalon.hypothalamus.profiles import planning_profiles
from ..diencephalon.thalamus.ood import OodMonitor
from ..embodiments.quadrotor import Embodiment, Plant, QuadrotorEmbodiment
from ..hippocampus.episodes import EpisodeBook, HippocampusWriter, SalienceWeights
from ..hippocampus.store import EpisodicStore
from ..models import SubcorticalModels
from ..platform.jetson import ORIN_NANO_SUPER_8GB, DeviceProfile
from ..platform.resources import (
    ActuationPower,
    PowerThermalSensor,
    SimulatedPowerThermal,
    ThermalParams,
)
from ..runtime.cortex_link import CortexService, InlineCortexLink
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
    cortex: InlineCortexLink | None = None
    hippocampus: HippocampusWriter | None = None
    background: list[Callable[[int], None]] = field(default_factory=list)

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
    """
    base_spec = cfg.spec()
    fast_models = models if models is not None else load_models(base_spec, cfg)
    # A registry version with consolidated skills has a larger vocabulary than the base spec.
    spec = dataclasses.replace(base_spec, n_primitives=fast_models.n_primitives)
    schedule = cfg.schedule.build()
    timing = cfg.chunk.build(spec)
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
    attenuation_cfg = cfg.attenuation

    def attenuation(sigma_bar: float) -> tuple[float, bool]:
        result = attenuate(sigma_bar, attenuation_cfg)
        return result.alpha, result.brake_hold

    executor = Executor(
        spec, timing, buses.x, shield, plant, attenuation, enforce_ownership=enforce_ownership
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
) -> GovernorLoop:
    """Build the hypothalamic governor for ``device`` and attach it to the stack.

    Without ``profiles`` the configuration set is filled from the roofline model
    (:func:`planning_profiles`); without ``sensor`` the battery and the junction temperature
    are simulated with Eqs. (19)-(20).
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
    governor = Governor(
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
) -> CortexService:
    """Cortex-side endpoint of the D-bus and the I-bus for this stack."""
    spec = stack.spec
    p_down = projector if projector is not None else GoalProjector(spec.d_text, spec.d_latent)
    return CortexService(
        GoalComposer(spec, p_down, support),
        stack.buses.d,
        stack.buses.i.subscribe("cortex"),
        instruction=instruction,
        pose=stack.ports.pose,
        snapshot=stack.ports.latent,
        traces=traces if traces is not None else stack.traces,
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
) -> InlineCortexLink:
    """Attach an in-process cortex for lockstep runs (Stage S0)."""
    service = cortex_service(
        stack, instruction=instruction, projector=projector, support=support, traces=traces
    )
    link = InlineCortexLink(
        service,
        planner,
        text if text is not None else HashTextEncoder(stack.spec.d_text),
        settings=stack.ports.settings if stack.governor is not None else None,
        base_latency_us=base_latency_us,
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
