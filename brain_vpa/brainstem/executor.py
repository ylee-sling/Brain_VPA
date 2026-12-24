# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Brainstem executor: the only writer of the actuators (Eq. 8; Section 3.4.2, rule A1).

On every tick:

    a_exe(tau) = Pi( x(tau), min{alpha(sigma_bar), alpha_allo} * r(tau) )

with ``r`` the time-indexed reference, ``alpha`` the amygdala attenuation (Eq. 7),
``alpha_allo = min{1, v_bar / ||r||}`` the hypothalamic speed cap, and ``Pi`` the shield, which
is applied last and on every tick. The order of composition is the order of authority:
shield > hypothalamic caps > amygdala attenuation > cerebellar chunk.

An optional :class:`ExecutorProbe` instruments data collection and evaluation (DAgger,
remedies K3 and K5, Section 4). It may replace or perturb the cerebellar reference ``r``,
which sits below every stage of higher authority: attenuation, the speed cap, the stop line,
back-off and the shield all still apply to what it returns. Without a probe the executor
does exactly what it did before.
"""

from __future__ import annotations

import math
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from ..contracts.buses import LatestValue, XBus
from ..contracts.clock import ChunkTiming
from ..contracts.packets import InterfaceSpec, ShieldConstraintSummary
from ..contracts.world import F64, Shield, ShieldObservation
from .timeindex import TimeIndexer

__all__ = ["ActuatorPort", "Executor", "ExecutorOutput", "ExecutorProbe"]


class ActuatorPort(Protocol):
    """Sink of actuator setpoints. Exactly one :class:`Executor` may hold a given port."""

    def write(self, command: F64, t_us: int) -> None: ...


@dataclass(frozen=True, slots=True, eq=False)
class ExecutorOutput:
    """What one tick did.

    Attributes:
        a_exe: executed command, shape ``(d_a,)``, action units.
        reference: time-indexed reference ``r`` before attenuation, shape ``(d_a,)`` (as
            returned by the probe, if one is attached).
        hold: no valid chunk covered the tick (``r <- 0``).
        alpha: amygdala attenuation ``alpha(sigma_bar)``.
        alpha_allo: hypothalamic factor ``min{1, v_bar / ||r||}``.
        brake_hold: ``sigma_bar >= sigma_crit`` overrode the primitive.
        intervened: the shield altered the candidate command.
    """

    a_exe: F64
    reference: F64
    hold: bool
    alpha: float
    alpha_allo: float
    brake_hold: bool
    intervened: bool


class ExecutorProbe(Protocol):
    """Collection-time instrument of the executor. Both calls run on the brainstem thread,
    inside the tick, and must return without waiting (no locks, sleeps or I/O).

    ``intervene`` sees the time-indexed reference before any other stage and returns the
    reference to use (unchanged, perturbed, or replaced by an expert's command). ``record``
    sees the outcome of the tick: the candidate handed to the shield, the tick's output, the
    constraint summary ``b_t`` and whether the tick ran the shield-local back-off.
    """

    def intervene(self, now_us: int, obs: ShieldObservation, reference: F64, hold: bool) -> F64:
        """Reference to use this tick, shape ``(d_a,)``, action units."""
        ...

    def record(
        self,
        now_us: int,
        candidate: F64,
        out: ExecutorOutput,
        summary: ShieldConstraintSummary,
        backoff: bool,
    ) -> None:
        """Observe one finished tick."""
        ...


_CLAIMED_PORTS: weakref.WeakSet[Any] = weakref.WeakSet()


class Executor:
    """Reads the X-bus, composes Eq. (8) and writes the actuators. Brainstem thread only.

    ``attenuation`` maps ``sigma_bar`` to ``(alpha, brake_hold)`` (Eq. 7); it is injected so
    that the brainstem does not import the amygdala.

    Published for other tiers (single writer: this object):
        efference: last executed command ``a_bar`` (the efference copy), ``(d_a,)``.
        shield_summary: latest constraint summary ``b_t``.
    """

    def __init__(
        self,
        spec: InterfaceSpec,
        timing: ChunkTiming,
        xbus: XBus,
        shield: Shield,
        actuator: ActuatorPort,
        attenuation: Callable[[float], tuple[float, bool]],
        *,
        enforce_ownership: bool = True,
    ) -> None:
        if actuator in _CLAIMED_PORTS:
            raise RuntimeError("this actuator port already has a writer (rule A1: one writer)")
        _CLAIMED_PORTS.add(actuator)
        self._spec = spec
        self._xbus = xbus
        self._shield = shield
        self._actuator = actuator
        self._attenuation = attenuation
        self._indexer = TimeIndexer(spec, timing)
        self._speed_idx = np.array(spec.speed_idx, dtype=np.intp)
        self.efference: LatestValue[F64] = LatestValue(
            np.zeros(spec.d_action, dtype=np.float64),
            name="efference copy",
            enforce_ownership=enforce_ownership,
        )
        self.shield_summary: LatestValue[ShieldConstraintSummary | None] = LatestValue(
            None, name="shield summary", enforce_ownership=enforce_ownership
        )
        self._probe: ExecutorProbe | None = None

    def release_actuator(self) -> None:
        """Give the actuator port up once this executor's thread has stopped for good, so that
        the next stack on the same port (the next mission of a real-time session, Milestone 14)
        may claim it: one writer at a time (rule A1)."""
        _CLAIMED_PORTS.discard(self._actuator)

    def attach_probe(self, probe: ExecutorProbe) -> None:
        """Attach a collection probe; call before the first tick. One probe per executor."""
        if self._probe is not None:
            raise RuntimeError("this executor already has a probe")
        self._probe = probe

    def tick(
        self,
        now_us: int,
        obs: ShieldObservation,
        *,
        shield_index: int = 0,
        speed_cap_mps: float = math.inf,
        stop_scale: float = 1.0,
        recover: bool = False,
    ) -> ExecutorOutput:
        """Run one brainstem tick.

        Args:
            now_us: tick time [us].
            obs: shield state ``x``.
            shield_index: parameter set ``xi_Pi`` of the active goal packet.
            speed_cap_mps: hypothalamic speed cap ``v_bar`` [m/s].
            stop_scale: reduce-only factor of the hyperdirect stop line in ``[0, 1]``.
            recover: run shield-local back-off instead of the reference (ladder level L1).
        """
        read = self._xbus.read(now_us)
        reference, hold = self._indexer.reference(read.window, now_us)
        probe = self._probe
        if probe is not None:
            reference = np.asarray(probe.intervene(now_us, obs, reference, hold), dtype=np.float64)
        newest = read.window.newest
        sigma_bar = 0.0 if newest is None else newest.chunk.sigma_bar
        alpha, brake_hold = self._attenuation(sigma_bar)
        candidate = np.zeros_like(reference) if brake_hold else reference.copy()
        speed = float(np.linalg.norm(candidate[self._speed_idx]))
        alpha_allo = 1.0 if speed <= speed_cap_mps else speed_cap_mps / speed
        scale = min(alpha, alpha_allo) * min(max(stop_scale, 0.0), 1.0)
        candidate[self._speed_idx] *= scale
        if recover:
            candidate = self._shield.backoff_command(obs, shield_index)
        a_exe, intervened = self._shield.project(obs, candidate, shield_index)
        self._actuator.write(a_exe, now_us)
        self._indexer.record_executed(now_us, a_exe)
        self.efference.publish(a_exe)
        summary = self._shield.summary(obs, shield_index)
        self.shield_summary.publish(summary)
        out = ExecutorOutput(a_exe, reference, hold, alpha, alpha_allo, brake_hold, intervened)
        if probe is not None:
            probe.record(now_us, candidate, out, summary, recover)
        return out
