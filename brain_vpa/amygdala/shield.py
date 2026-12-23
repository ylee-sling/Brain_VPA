# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Amygdala, low road: zero-parameter deterministic runtime shield ``Pi`` (Eq. 8, Prop. 9).

The reference shield is a discrete-time barrier filter on the commanded translational
velocity. For every remembered obstacle point ``p_j`` with clearance
``h_j(x) = ||x - p_j|| - margin`` it enforces the half-space constraint

    n_j . v >= -gamma * h_j / dt,        n_j = (x - p_j) / ||x - p_j||.

Because ``||y|| >= n . y`` for a unit vector ``n``, a command that satisfies the constraint gives
``h_j(x + dt v) >= (1 - gamma) h_j(x) >= 0``. The filter projects onto the most violated
half-space a bounded number of times and, if any constraint is still violated, commands zero
velocity, which satisfies all of them. Hence for a plant that tracks the commanded velocity
within one tick, ``C_safe = {x : h_j(x) >= 0 for all j}`` is forward invariant for every
candidate command, which is the hypothesis of Proposition 9.

That guarantee is as strong as its assumptions: exact velocity tracking and obstacles that
are in the shield's memory. A vehicle with dead time and lag, or an unobserved obstacle, is
outside it (Section 3.4.2 says the same of Aero-VPA's map-free shield).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from ..contracts.packets import InterfaceSpec, ShieldConstraintSummary
from ..contracts.world import F64, Shield, ShieldObservation
from ..numerics import rot_z

__all__ = ["BarrierShield", "MonitorShield", "Shield", "ShieldParams"]


@dataclass(frozen=True, slots=True, kw_only=True)
class ShieldParams:
    """One element of the pre-verified parameter set ``Xi``. There is no "off" element.

    Attributes:
        margin_m: clearance radius ``d_m`` kept around every obstacle point [m], ``> 0``.
        gamma: barrier rate in ``(0, 1]``; the clearance may shrink by at most this fraction per tick.
        v_cap_mps: cap on translational speed [m/s], ``> 0``.
        sense_range_m: range within which obstacle points constrain the command [m].
    """

    margin_m: float
    gamma: float
    v_cap_mps: float
    sense_range_m: float

    def __post_init__(self) -> None:
        if self.margin_m <= 0.0 or self.v_cap_mps <= 0.0:
            raise ValueError("margin_m and v_cap_mps must be positive: the shield cannot be off")
        if not 0.0 < self.gamma <= 1.0:
            raise ValueError("gamma must lie in (0, 1]")
        if self.sense_range_m <= self.margin_m:
            raise ValueError("sense_range_m must exceed margin_m")


class BarrierShield:
    """Barrier filter on body-frame velocity commands with a point memory and breadcrumbs.

    Args:
        spec: interface specification; ``spec.speed_idx`` must name the three translational
            channels ``(v_x, v_y, v_z)`` of the body-frame command.
        param_sets: the set ``Xi``; its length must equal ``spec.n_shield_param_sets``.
        tick_us: brainstem tick ``delta_b`` [us], the step over which the barrier is enforced.
        memory_points: obstacle points remembered (oldest evicted first).
        breadcrumb_spacing_m: spacing of the retrace trail [m].
        max_breadcrumbs: length of the retrace trail.
        max_projections: half-space projections per tick before falling back to zero velocity.
        backoff_speed_mps: speed of shield-local back-off (ladder level L1) [m/s].
    """

    def __init__(
        self,
        spec: InterfaceSpec,
        param_sets: Sequence[ShieldParams],
        *,
        tick_us: int,
        memory_points: int = 256,
        breadcrumb_spacing_m: float = 0.5,
        max_breadcrumbs: int = 64,
        max_projections: int = 16,
        backoff_speed_mps: float = 0.5,
    ) -> None:
        if len(param_sets) != spec.n_shield_param_sets:
            raise ValueError(
                f"Xi has {len(param_sets)} parameter sets, spec expects {spec.n_shield_param_sets}"
            )
        if len(spec.speed_idx) != 3:
            raise ValueError("BarrierShield needs exactly three translational action channels")
        self._spec = spec
        self._params = tuple(param_sets)
        self._dt = tick_us / 1_000_000.0
        for params in self._params:
            if params.v_cap_mps * self._dt >= params.sense_range_m - params.margin_m:
                raise ValueError("v_cap * dt must be smaller than sense_range - margin")
        self._idx = np.array(spec.speed_idx, dtype=np.intp)
        self._memory: dict[tuple[float, float, float], F64] = {}
        self._capacity = memory_points
        # The memory as one array (None once it changed), and the last observed points with
        # their keys: an observation equal to them is walked with the same keys instead of
        # rounding every coordinate again (a depth memory's points stay the same until the
        # camera's next frame, while the shield ticks at 100 Hz; Milestone 14, D3). The walk
        # itself, and so what the shield computes, does not change.
        self._stacked: F64 | None = None
        self._remembered: F64 | None = None
        self._remembered_keys: list[tuple[float, float, float]] = []
        self._crumbs: list[F64] = []
        self._crumb_spacing = breadcrumb_spacing_m
        self._max_crumbs = max_breadcrumbs
        self._max_projections = max_projections
        self._backoff_speed = backoff_speed_mps

    @property
    def param_sets(self) -> tuple[ShieldParams, ...]:
        return self._params

    @property
    def spec(self) -> InterfaceSpec:
        return self._spec

    # -- memory -----------------------------------------------------------
    def _active(self, obs: ShieldObservation, params: ShieldParams) -> F64:
        obstacles = obs.obstacles_m
        last = self._remembered
        if last is not None and last.shape == obstacles.shape and np.array_equal(last, obstacles):
            keys = self._remembered_keys
        else:
            keys = [(round(x, 3), round(y, 3), round(z, 3)) for x, y, z in obstacles.tolist()]
            self._remembered, self._remembered_keys = obstacles, keys
        memory = self._memory
        for i, key in enumerate(keys):
            if key not in memory:
                if len(memory) >= self._capacity:
                    del memory[next(iter(memory))]
                memory[key] = np.array(obstacles[i], dtype=np.float64)
                self._stacked = None
        if not self._memory:
            return np.zeros((0, 3), dtype=np.float64)
        if self._stacked is None:
            self._stacked = np.stack(list(self._memory.values()))
        points = self._stacked
        near = np.linalg.norm(points - obs.pose.position_m[None, :], axis=1) <= params.sense_range_m
        return np.asarray(points[near], dtype=np.float64)

    def _remember_position(self, position: F64) -> None:
        if (
            not self._crumbs
            or float(np.linalg.norm(position - self._crumbs[-1])) >= self._crumb_spacing
        ):
            self._crumbs.append(position.copy())
            if len(self._crumbs) > self._max_crumbs:
                del self._crumbs[0]

    @staticmethod
    def _limit(v: F64, cap: float) -> F64:
        speed = float(np.linalg.norm(v))
        return v if speed <= cap else v * (cap / speed)

    # -- Pi ---------------------------------------------------------------
    def project(
        self, obs: ShieldObservation, command: npt.NDArray[Any], xi: int
    ) -> tuple[F64, bool]:
        """Apply ``Pi(x, a)``.

        Args:
            obs: shield state ``x``.
            command: candidate command, shape ``(d_a,)``, body frame.
            xi: index of the parameter set in ``Xi``.

        Returns:
            The command to execute, shape ``(d_a,)`` float64, and whether it differs from the
            candidate.
        """
        params = self._params[xi]
        candidate = np.array(command, dtype=np.float64, copy=True)
        if candidate.shape != (self._spec.d_action,) or not bool(np.isfinite(candidate).all()):
            candidate = np.zeros(self._spec.d_action, dtype=np.float64)
        rotation = rot_z(obs.pose.yaw_rad)
        v_in = rotation @ candidate[self._idx]
        v = self._limit(v_in.copy(), params.v_cap_mps)
        points = self._active(obs, params)
        if points.shape[0]:
            diff = obs.pose.position_m[None, :] - points
            dist = np.linalg.norm(diff, axis=1)
            normals = diff / np.maximum(dist, 1e-9)[:, None]
            clearance = dist - params.margin_m
            worst = int(np.argmin(clearance))
            if clearance[worst] < 0.0:
                # Outside C_safe (the invariance hypothesis was already violated): leave it.
                escape = min(params.v_cap_mps, max(-float(clearance[worst]) / self._dt, 0.1))
                v = normals[worst] * escape
            else:
                bound = -params.gamma * clearance / self._dt
                for _ in range(self._max_projections):
                    slack = bound - normals @ v
                    j = int(np.argmax(slack))
                    if slack[j] <= 0.0:
                        break
                    v = v + float(slack[j]) * normals[j]
                if float(np.max(bound - normals @ v)) > 1e-9:
                    v = np.zeros(3, dtype=np.float64)
                v = self._limit(v, params.v_cap_mps)
        out = candidate
        out[self._idx] = rotation.T @ v
        self._remember_position(obs.pose.position_m)
        return out, bool(np.linalg.norm(v - v_in) > 1e-6)

    def backoff_command(self, obs: ShieldObservation, xi: int) -> F64:
        """Shield-local recovery (ladder level L1): retreat along the breadcrumb trail."""
        params = self._params[xi]
        position = obs.pose.position_m
        while (
            self._crumbs
            and float(np.linalg.norm(self._crumbs[-1] - position)) < 0.5 * self._crumb_spacing
        ):
            if len(self._crumbs) == 1:
                break
            self._crumbs.pop()
        out = np.zeros(self._spec.d_action, dtype=np.float64)
        if not self._crumbs:
            return out
        offset = self._crumbs[-1] - position
        distance = float(np.linalg.norm(offset))
        if distance < 1e-6:
            return out
        speed = min(params.v_cap_mps, self._backoff_speed, distance / self._dt)
        out[self._idx] = rot_z(obs.pose.yaw_rad).T @ (offset / distance * speed)
        return out

    # -- b_t ----------------------------------------------------------------
    def summary(self, obs: ShieldObservation, xi: int) -> ShieldConstraintSummary:
        """Constraint summary ``b_t``: nearest barrier points (body frame), free range per
        azimuth sector over ``[-pi, pi)``, and whether a retrace path exists."""
        params = self._params[xi]
        spec = self._spec
        points = self._active(obs, params)
        relative = (points - obs.pose.position_m[None, :]) @ rot_z(obs.pose.yaw_rad)
        order = np.argsort(np.linalg.norm(relative, axis=1))[: spec.max_barrier_points]
        n = spec.n_sectors
        free = np.full(n, params.sense_range_m, dtype=np.float64)
        if relative.shape[0] and n:
            azimuth = np.arctan2(relative[:, 1], relative[:, 0])
            horizontal = np.hypot(relative[:, 0], relative[:, 1])
            half = np.arcsin(np.clip(params.margin_m / np.maximum(horizontal, 1e-9), 0.0, 1.0))
            centers = -np.pi + (np.arange(n) + 0.5) * (2.0 * np.pi / n)
            delta = np.abs((azimuth[:, None] - centers[None, :] + np.pi) % (2.0 * np.pi) - np.pi)
            blocked = delta <= half[:, None] + np.pi / n
            reach = np.where(
                blocked, np.maximum(horizontal - params.margin_m, 0.0)[:, None], np.inf
            )
            free = np.minimum(free, reach.min(axis=0))
        return ShieldConstraintSummary(
            barrier_points_body_m=relative[order].astype(np.float32),
            free_range_m=free.astype(np.float32),
            azimuth_min_rad=-np.pi,
            azimuth_max_rad=np.pi,
            retrace_available=len(self._crumbs) > 1,
        )


class MonitorShield:
    """Ablation A2 only ("no shield"): computes ``Pi`` and executes the candidate unchanged.

    The wrapped shield still runs on every tick, so its point memory, the breadcrumb trail of
    the back-off, the constraint summary ``b_t`` and the count of ticks on which ``Pi`` would
    have altered the command stay exactly as in a shielded run. ``project`` reports no
    alteration, because none happened. No configuration file selects this class: the
    evaluation harness builds it through ``build_stack(shield_mode="monitor")``.
    """

    def __init__(self, inner: BarrierShield) -> None:
        self._inner = inner
        self._d_action = inner.spec.d_action
        self.would_intervene = 0

    @property
    def inner(self) -> BarrierShield:
        return self._inner

    @property
    def param_sets(self) -> tuple[ShieldParams, ...]:
        return self._inner.param_sets

    def project(
        self, obs: ShieldObservation, command: npt.NDArray[Any], xi: int
    ) -> tuple[F64, bool]:
        candidate = np.array(command, dtype=np.float64, copy=True)
        _, altered = self._inner.project(obs, candidate, xi)
        self.would_intervene += int(altered)
        if candidate.shape != (self._d_action,) or not bool(np.isfinite(candidate).all()):
            candidate = np.zeros(self._d_action, dtype=np.float64)
        return candidate, False

    def backoff_command(self, obs: ShieldObservation, xi: int) -> F64:
        return self._inner.backoff_command(obs, xi)

    def summary(self, obs: ShieldObservation, xi: int) -> ShieldConstraintSummary:
        return self._inner.summary(obs, xi)
