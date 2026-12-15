# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Collection probe: the brainstem-side half of the run recorder.

The probe implements :class:`brain_vpa.brainstem.executor.ExecutorProbe`. It runs inside
the reflex tick, so this module is on the scanned fast path: every call is a few array
operations and one ``SpscRing.try_push``. A full ring drops the record and counts it; the
tick never waits.

What it can do to the reference ``r`` (everything downstream still applies: attenuation,
the speed cap, the stop line, back-off and the shield):

* DAgger mixture: in time segments drawn with probability ``beta``, the privileged expert's
  command replaces ``r``.
* Remedy K3 (interventional aggregation): a bounded perturbation ``omega`` is added, held
  for ``hold_us``, so that the executed command decorrelates from the expert's label.

Both act only while the learner is active, which the recorder publishes from the newest
decision. The probe never acts on a hold of the brainstem (no valid chunk), and never on a
hold of the fast loop (no plan, waiting for the cortex, complete, or terminal at L4).
Random draws are keyed by ``(seed, segment)``, so a run is reproducible whatever the tick
pattern.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..brainstem.executor import ExecutorOutput
from ..contracts.buses import LatestValue, SpscRing
from ..contracts.packets import ShieldConstraintSummary
from ..contracts.world import F64, ShieldObservation
from .expert import PrivilegedExpert

__all__ = [
    "CollectionProbe",
    "LearnerContext",
    "MixingConfig",
    "PerturbationConfig",
    "TickRecord",
]


@dataclass(frozen=True, slots=True)
class LearnerContext:
    """What the probe needs to know about the learner (published from the newest decision).

    Attributes:
        active: the fast loop is executing a milestone (it published a non-hold chunk).
        waypoint: the milestone's goal feature source ``(x, y, z, yaw)``, odometry frame.
        t_us: time of the decision it comes from [us].
    """

    active: bool
    waypoint: F64 | None
    t_us: int


@dataclass(frozen=True, slots=True, eq=False)
class TickRecord:
    """One brainstem tick as the probe saw it.

    Attributes:
        t_us: tick time [us].
        a_exe: executed command, shape ``(d_a,)``.
        candidate: command handed to the shield, shape ``(d_a,)``.
        hold: no valid chunk covered the tick.
        intervened: the shield altered the candidate.
        backoff: the tick ran the shield-local back-off (ladder level L1).
        brake_hold: the amygdala's brake-and-hold overrode the primitive.
        alpha, alpha_allo: amygdala attenuation and hypothalamic speed factor.
        expert: the privileged expert supplied the reference.
        omega: K3 perturbation added to the reference, or ``None``.
        summary: constraint summary ``b_t`` of the tick.
    """

    t_us: int
    a_exe: F64
    candidate: F64
    hold: bool
    intervened: bool
    backoff: bool
    brake_hold: bool
    alpha: float
    alpha_allo: float
    expert: bool
    omega: F64 | None
    summary: ShieldConstraintSummary


@dataclass(frozen=True, slots=True, kw_only=True)
class MixingConfig:
    """DAgger's ``beta`` mixture, in time segments.

    Attributes:
        beta: probability that the expert drives a segment (1 for the first iteration, which
            is behaviour cloning data; 0 for pure on-policy collection with expert labels).
        segment_us: segment length [us]. Long segments keep the closed loop coherent: a
            vehicle with 0.24 s dead time does not respond to a source that switches every tick.
        seed: seed of the segment draws.
    """

    beta: float = 0.0
    segment_us: int = 1_000_000
    seed: int = 0

    def __post_init__(self) -> None:
        if not 0.0 <= self.beta <= 1.0:
            raise ValueError("beta must lie in [0, 1]")
        if self.segment_us <= 0:
            raise ValueError("segment_us must be positive")


@dataclass(frozen=True, slots=True, kw_only=True)
class PerturbationConfig:
    """Remedy K3: bounded command perturbation ``omega`` (noise-injected imitation).

    Attributes:
        bound: per-channel bound of the uniform perturbation, in action units; empty
            disables it.
        hold_us: how long one draw is held [us] (one decision period by default).
        seed: seed of the draws.
    """

    bound: tuple[float, ...] = ()
    hold_us: int = 20_000
    seed: int = 0

    def __post_init__(self) -> None:
        if any(b < 0.0 for b in self.bound):
            raise ValueError("perturbation bounds are non-negative")
        if self.hold_us <= 0:
            raise ValueError("hold_us must be positive")

    @property
    def enabled(self) -> bool:
        return any(b > 0.0 for b in self.bound)


class CollectionProbe:
    """Executor probe of the run recorder.

    Args:
        ring: where tick records go (the recorder drains it off the hot path).
        d_action: action dimension ``d_a``.
        context: learner context published by the recorder; ``None`` disables intervention.
        expert: privileged expert used by the mixture; ``None`` disables it.
        mixing: the ``beta`` mixture.
        perturbation: the K3 perturbation.
    """

    def __init__(
        self,
        ring: SpscRing[TickRecord],
        *,
        d_action: int,
        context: LatestValue[LearnerContext | None] | None = None,
        expert: PrivilegedExpert | None = None,
        mixing: MixingConfig | None = None,
        perturbation: PerturbationConfig | None = None,
    ) -> None:
        self._ring = ring
        self._d_action = int(d_action)
        self._context = context
        self._expert = expert
        self._mixing = mixing if mixing is not None else MixingConfig()
        self._perturbation = perturbation if perturbation is not None else PerturbationConfig()
        if self._perturbation.enabled and len(self._perturbation.bound) != self._d_action:
            raise ValueError(f"perturbation.bound needs {self._d_action} entries")
        if self._mixing.beta > 0.0 and expert is None:
            raise ValueError("a beta mixture needs an expert")
        self._bound = np.asarray(self._perturbation.bound, dtype=np.float64)
        self._segment = -1
        self._segment_expert = False
        self._period = -1
        self._omega = np.zeros(self._d_action, dtype=np.float64)
        self._tick_expert = False
        self._tick_omega: F64 | None = None
        self.ticks = 0
        self.expert_ticks = 0
        self.perturbed_ticks = 0

    # -- deterministic draws ------------------------------------------------------------
    def _expert_drives(self, now_us: int) -> bool:
        mixing = self._mixing
        if mixing.beta <= 0.0:
            return False
        if mixing.beta >= 1.0:
            return True
        segment = now_us // mixing.segment_us
        if segment != self._segment:
            self._segment = segment
            draw = np.random.default_rng([mixing.seed, 0, segment]).random()
            self._segment_expert = bool(draw < mixing.beta)
        return self._segment_expert

    def _perturbation_at(self, now_us: int) -> F64:
        config = self._perturbation
        period = now_us // config.hold_us
        if period != self._period:
            self._period = period
            unit = np.random.default_rng([config.seed, 1, period]).uniform(
                -1.0, 1.0, self._d_action
            )
            self._omega = unit * self._bound
        return self._omega

    # -- ExecutorProbe --------------------------------------------------------------------
    def intervene(self, now_us: int, obs: ShieldObservation, reference: F64, hold: bool) -> F64:
        self._tick_expert, self._tick_omega = False, None
        if hold or self._context is None:
            return reference
        context = self._context.read()
        if context is None or not context.active:
            return reference
        out = reference
        if (
            self._expert is not None
            and context.waypoint is not None
            and self._expert_drives(now_us)
        ):
            out = self._expert.command(obs.pose, context.waypoint)
            self._tick_expert = True
        if self._perturbation.enabled:
            omega = self._perturbation_at(now_us)
            out = np.asarray(out, dtype=np.float64) + omega
            self._tick_omega = omega.copy()
        return np.asarray(out, dtype=np.float64)

    def record(
        self,
        now_us: int,
        candidate: F64,
        out: ExecutorOutput,
        summary: ShieldConstraintSummary,
        backoff: bool,
    ) -> None:
        self.ticks += 1
        self.expert_ticks += int(self._tick_expert)
        self.perturbed_ticks += int(self._tick_omega is not None)
        self._ring.try_push(
            TickRecord(
                t_us=now_us,
                a_exe=np.array(out.a_exe, dtype=np.float64, copy=True),
                candidate=np.array(candidate, dtype=np.float64, copy=True),
                hold=out.hold,
                intervened=out.intervened,
                backoff=backoff,
                brake_hold=out.brake_hold,
                alpha=out.alpha,
                alpha_allo=out.alpha_allo,
                expert=self._tick_expert,
                omega=self._tick_omega,
                summary=summary,
            )
        )

    @property
    def dropped(self) -> int:
        """Tick records refused because the ring was full."""
        return self._ring.rejected
