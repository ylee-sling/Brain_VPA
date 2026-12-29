# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Basal ganglia: milestone finite-state machine with a conjunctive, debounced gate (Eq. 28).

``Gamma_t = [ ||z_t - z_g^(m_t)||_2 < tau_{m_t}  AND  Gamma^(m_t)(S_t) ]`` held for ``n_dw``
consecutive decisions. The pointer is monotone, ``m <- m + 1[Gamma_t AND m < M]`` (Eq. 3), and
a phase that exceeds its dwell timeout ``T_dw^(m)`` is reported so that a ``DWELL`` interrupt
is raised instead of stalling silently.

Thresholds: VPA scales one threshold ``tau* = kappa sqrt(2 d) gamma_bar*``; Brain-VPA calibrates
one threshold per milestone type by split conformal prediction (Lemma 1), which bounds the
false-pass rate by ``k / (n + 1) <= eps`` without any regularity assumption.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ..contracts.clock import as_timestamp_us
from ..contracts.packets import FloatArray, GoalPacket

__all__ = [
    "FsmStep",
    "MilestoneFSM",
    "ProgressTracker",
    "conformal_threshold",
    "default_threshold",
]


def default_threshold(kappa: float, d_latent: int, latent_scale: float) -> float:
    """VPA's variance-scaled threshold ``tau* = kappa sqrt(2 d) gamma_bar*``."""
    if kappa <= 0.0 or latent_scale <= 0.0:
        raise ValueError("kappa and latent_scale must be positive")
    return kappa * math.sqrt(2.0 * d_latent) * latent_scale


def conformal_threshold(scores: npt.ArrayLike, eps: float) -> float:
    """Split-conformal gate threshold (Lemma 1).

    Args:
        scores: latent distances ``||z - z_g||_2`` of ``n`` calibration states that lie
            OUTSIDE the physical tolerance ball of the milestone.
        eps: target false-pass rate in ``(0, 1)``.

    Returns:
        ``tau``, the ``k``-th smallest score with ``k = floor(eps (n + 1))``. For a new
        exchangeable state outside the ball, ``P(s_{n+1} < tau) <= k / (n + 1) <= eps``.

    Raises:
        ValueError: if ``k < 1`` (too few calibration states for this ``eps``).
    """
    values = np.sort(np.asarray(scores, dtype=np.float64).reshape(-1))
    if not 0.0 < eps < 1.0:
        raise ValueError("eps must lie in (0, 1)")
    k = math.floor(eps * (values.shape[0] + 1) + 1e-12)
    if k < 1:
        raise ValueError(
            f"need at least {math.ceil(1.0 / eps) - 1} calibration scores for eps={eps}, "
            f"got {values.shape[0]}"
        )
    return float(values[k - 1])


@dataclass(frozen=True, slots=True)
class FsmStep:
    """Result of one decision.

    Attributes:
        m: milestone pointer after the step (1-based).
        advanced: the pointer advanced at this decision.
        complete: the gate of the last milestone has fired; the plan is finished.
        dwell_exceeded: the current phase has lasted longer than ``T_dw^(m)``.
        distance: latent distance ``||z_t - z_g^(m)||_2`` to the milestone that was current
            at the start of the step.
        gate: the conjunctive condition held at this decision (before debouncing).
    """

    m: int
    advanced: bool
    complete: bool
    dwell_exceeded: bool
    distance: float
    gate: bool


class MilestoneFSM:
    """Monotone milestone pointer for one goal packet.

    Args:
        goal: the installed goal packet.
        thresholds: gate thresholds ``tau_m``, one per milestone, or a single value for all.
        n_dw: consecutive decisions the gate must hold before the pointer moves.
        t_start_us: installation time [us]; dwell is measured from the start of each phase.
    """

    def __init__(
        self,
        goal: GoalPacket,
        thresholds: float | Sequence[float],
        *,
        n_dw: int,
        t_start_us: int,
    ) -> None:
        if n_dw < 1:
            raise ValueError("n_dw must be >= 1")
        tau = np.atleast_1d(np.asarray(thresholds, dtype=np.float64))
        if tau.shape[0] == 1:
            tau = np.repeat(tau, goal.n_milestones)
        if tau.shape != (goal.n_milestones,) or not bool((tau > 0).all()):
            raise ValueError("need one positive threshold per milestone")
        self.goal = goal
        self._tau = tau
        self._z_goals = goal.z_goals.astype(np.float64)
        self._n_dw = n_dw
        self._held = 0
        self._t_enter = as_timestamp_us(t_start_us, "t_start_us")
        self.m = 1
        self.complete = False

    @property
    def n_milestones(self) -> int:
        return self.goal.n_milestones

    def dwell_us(self, now_us: int) -> int:
        """Time spent on the current milestone [us]."""
        return max(0, now_us - self._t_enter)

    @property
    def dwell_timeout_us(self) -> int:
        return int(self.goal.dwell_timeouts_us[self.m - 1])

    def step(self, z: npt.NDArray[np.float64], state: FloatArray, now_us: int) -> FsmStep:
        """Evaluate Eq. (28) for the current latent ``z`` (``(d,)``) and state ``S_t`` (``(d_s,)``)."""
        index = self.m - 1
        distance = float(np.linalg.norm(z - self._z_goals[index]))
        gate = distance < self._tau[index] and self.goal.preconditions[index].holds(state)
        advanced = False
        if self.complete:
            return FsmStep(self.m, False, True, False, distance, gate)
        self._held = self._held + 1 if gate else 0
        if self._held >= self._n_dw:
            self._held = 0
            if self.m < self.n_milestones:
                self.m += 1
                self._t_enter = now_us
                advanced = True
            else:
                self.complete = True
        dwell_exceeded = not self.complete and self.dwell_us(now_us) > self.dwell_timeout_us
        return FsmStep(self.m, advanced, self.complete, dwell_exceeded, distance, gate)


class ProgressTracker:
    """Progress events of Section 3.4.2 (A5): a milestone advance, or a new best distance to
    the current milestone that improves the previous best by at least ``delta_p`` (in the
    distance's own units: latent, or metres under the fast loop's ``progress: metres``).

    A distance that is not finite is no sample (a milestone with no distance in the tracker's
    space, such as one without a waypoint under metres): only an advance is progress then, and
    the phase's starting distance ``D_0`` is its first finite one."""

    def __init__(self, delta_p: float) -> None:
        if delta_p <= 0.0:
            raise ValueError("delta_p must be positive")
        self._delta_p = delta_p
        self._best = math.inf

    def reset(self) -> None:
        self._best = math.inf

    def update(self, distance: float, advanced: bool) -> bool:
        """Return whether this decision is a progress event."""
        if advanced:
            self._best = math.inf
            return True
        if not math.isfinite(distance):
            return False
        if math.isinf(self._best):
            self._best = distance  # first sample of a phase: the starting distance D_0
            return False
        if distance <= self._best - self._delta_p:
            self._best = distance
            return True
        return False
