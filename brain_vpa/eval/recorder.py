# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Run recorder: taps a stack at its two collection points and drains them off the hot paths.

* The fast loop pushes a :class:`~brain_vpa.runtime.fast_loop.DecisionTrace` of every
  decision into one SPSC ring.
* The executor's :class:`~brain_vpa.eval.probe.CollectionProbe` pushes a
  :class:`~brain_vpa.eval.probe.TickRecord` of every brainstem tick into another.

Both pushes are ``try_push`` calls on bounded rings. The recorder is the rings' only
consumer and runs as a background party. In lockstep that is after the fast tiers of every
tick; in a threaded run it is the slow thread. It converts frames to ``uint8``, keeps the
small per-step arrays, samples the governor's energy and thermal state, and publishes the
learner context that the probe needs. :meth:`RunRecorder.finish` returns everything as a
:class:`RunLog`. It works the same whatever the plant is (mock, PX4 adapter, loopback).

Memory: one ``uint8`` frame per decision (80 KB for 4 x 128 x 160), so a 20 s mission at
50 Hz holds about 80 MB. Pass ``keep_views=False`` for evaluation runs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from ..contracts.buses import LatestValue, SpscRing
from ..contracts.packets import InterfaceSpec, ShieldConstraintSummary
from ..runtime.fast_loop import DecisionTrace
from .expert import PrivilegedExpert
from .probe import CollectionProbe, LearnerContext, MixingConfig, PerturbationConfig, TickRecord

if TYPE_CHECKING:
    from ..app.assembly import Stack

__all__ = ["DecisionLog", "ResourceLog", "RunLog", "RunRecorder", "TickLog", "shield_geometry"]

F32 = npt.NDArray[np.float32]
F64 = npt.NDArray[np.float64]
I64 = npt.NDArray[np.int64]
B = npt.NDArray[np.bool_]


def shield_geometry(summary: ShieldConstraintSummary, n_sectors: int) -> F32:
    """K4 labels from ``b_t``: nearest clearance [m], cos and sin of its body-frame bearing,
    and the free range of every azimuth sector [m]. Shape ``(3 + n_sectors,)``.

    With no obstacle in range the clearance is the largest free range (the sensing range)
    and the bearing is straight ahead.
    """
    free = np.asarray(summary.free_range_m, dtype=np.float32).reshape(-1)
    if free.shape[0] != n_sectors:
        raise ValueError(f"expected {n_sectors} sectors, got {free.shape[0]}")
    points = np.asarray(summary.barrier_points_body_m, dtype=np.float64).reshape(-1, 3)
    if points.shape[0]:
        horizontal = np.hypot(points[:, 0], points[:, 1])
        j = int(np.argmin(horizontal))
        clearance = float(horizontal[j])
        bearing = math.atan2(float(points[j, 1]), float(points[j, 0]))
    else:
        clearance = float(free.max()) if free.size else 0.0
        bearing = 0.0
    out = np.empty(3 + n_sectors, dtype=np.float32)
    out[:3] = (clearance, math.cos(bearing), math.sin(bearing))
    out[3:] = free
    return out


@dataclass(frozen=True, slots=True, eq=False)
class DecisionLog:
    """Per-decision arrays (``T`` decisions, in order).

    ``pose`` is ``(x, y, z, yaw)`` at capture time in the odometry frame; ``waypoint`` rows
    are NaN when the decision had no milestone; ``cause`` holds the name of the interrupt
    raised by the decision, or ``None``.

    Accounting (Milestone 12; empty in logs built without it): ``trigger`` and ``origin`` hold
    the labels of :class:`~brain_vpa.runtime.fast_loop.RaiseOrigin` (what escalated the ladder,
    why the raised interrupt was requested); ``gate_price`` and ``gate_armed`` are the price
    term of Eq. (27) and whether a wake would have escalated.

    Stop-then-snapshot (Milestone 13): ``settle_wait_us`` is the wait of an interrupt raised
    after the vehicle came to rest (or at the bound), -1 elsewhere; ``settle_capped`` marks a
    wait that ended at the bound.

    Goal latents (Milestone 13): ``goal_t_snap_us`` is the snapshot time of the goal packet the
    gate evaluated (-1 without one), and ``goal_distance`` the gate's latent distance to the
    current milestone (``nan`` without one).
    """

    t_cap_us: I64
    t_us: I64
    views: npt.NDArray[np.uint8] | None
    state: F32
    z: npt.NDArray[Any]
    pose: F64
    waypoint: F64
    u: I64
    m: I64
    level: I64
    hold: B
    complete: B
    terminal: B
    advanced: B
    installed: B
    cause: tuple[str | None, ...]
    sigma_bar: F64
    ood: F64
    surprise: F64
    flags: I64
    compute_ns: I64
    trigger: tuple[str | None, ...] = ()
    origin: tuple[str | None, ...] = ()
    gate_price: F64 = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    gate_armed: B = field(default_factory=lambda: np.zeros(0, dtype=np.bool_))
    settle_wait_us: I64 = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    settle_capped: B = field(default_factory=lambda: np.zeros(0, dtype=np.bool_))
    goal_t_snap_us: I64 = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    goal_distance: F64 = field(default_factory=lambda: np.zeros(0, dtype=np.float64))

    def __len__(self) -> int:
        return int(self.t_cap_us.shape[0])


@dataclass(frozen=True, slots=True, eq=False)
class TickLog:
    """Per-tick arrays (``N`` brainstem ticks, in order)."""

    t_us: I64
    a_exe: F64
    candidate: F64
    hold: B
    intervened: B
    backoff: B
    brake_hold: B
    alpha: F64
    alpha_allo: F64
    expert: B
    perturbed: B
    omega: F64
    geometry: F32

    def __len__(self) -> int:
        return int(self.t_us.shape[0])


@dataclass(frozen=True, slots=True, eq=False)
class ResourceLog:
    """Samples of the governor's state, one per published update."""

    t_us: I64
    energy_j: F64
    theta_c: F64
    power_mode: tuple[str, ...]


@dataclass(frozen=True, slots=True, eq=False)
class RunLog:
    """Everything one run recorded, plus what the rings dropped."""

    decisions: DecisionLog
    ticks: TickLog
    resources: ResourceLog
    dropped_decisions: int
    dropped_ticks: int


class RunRecorder:
    """Background party that owns the two collection rings of one stack.

    Args:
        spec: interface specification of the stack.
        keep_views: keep a ``uint8`` copy of every frame (needed for training data).
        decision_capacity, tick_capacity: ring sizes. The drain runs every tick in lockstep
            and every slow-thread period otherwise, so a few hundred entries are seconds of
            slack.
        enforce_ownership: single-producer / single-consumer debug guards of the rings.
    """

    def __init__(
        self,
        spec: InterfaceSpec,
        *,
        keep_views: bool = True,
        decision_capacity: int = 512,
        tick_capacity: int = 1_024,
        enforce_ownership: bool = True,
    ) -> None:
        self.spec = spec
        self.keep_views = keep_views
        self.decisions: SpscRing[DecisionTrace] = SpscRing(
            decision_capacity, name="decision trace", enforce_ownership=enforce_ownership
        )
        self.ticks: SpscRing[TickRecord] = SpscRing(
            tick_capacity, name="tick trace", enforce_ownership=enforce_ownership
        )
        self.context: LatestValue[LearnerContext | None] = LatestValue(
            None, name="learner context", enforce_ownership=enforce_ownership
        )
        self.probe: CollectionProbe | None = None
        self._stack: Stack | None = None
        self._d: dict[str, list[Any]] = {name: [] for name in _DECISION_FIELDS}
        self._t: dict[str, list[Any]] = {name: [] for name in _TICK_FIELDS}
        self._r: dict[str, list[Any]] = {name: [] for name in ("t_us", "energy", "theta", "mode")}
        self._last_energy: object = None
        self._finished = False

    # -- wiring ----------------------------------------------------------------------------
    def attach(
        self,
        stack: Stack,
        *,
        expert: PrivilegedExpert | None = None,
        mixing: MixingConfig | None = None,
        perturbation: PerturbationConfig | None = None,
    ) -> CollectionProbe:
        """Tap ``stack``: decision trace, executor probe, and this recorder as a background
        party. Call before the stack runs."""
        if self._stack is not None:
            raise RuntimeError("this recorder is already attached")
        probe = CollectionProbe(
            self.ticks,
            d_action=stack.spec.d_action,
            context=self.context,
            expert=expert,
            mixing=mixing,
            perturbation=perturbation,
        )
        stack.fast.attach_trace(self.decisions)
        stack.executor.attach_probe(probe)
        stack.background.append(self)
        self.probe, self._stack = probe, stack
        return probe

    # -- background party -----------------------------------------------------------------
    def __call__(self, now_us: int) -> None:
        newest: DecisionTrace | None = None
        for trace in self.decisions.drain():
            self._absorb_decision(trace)
            newest = trace
        for record in self.ticks.drain():
            self._absorb_tick(record)
        if newest is not None:
            waypoint = None
            if newest.waypoint is not None:
                waypoint = np.array(newest.waypoint, dtype=np.float64, copy=True)
            self.context.publish(LearnerContext(not newest.report.hold, waypoint, newest.t_us))
        self._sample_resources(now_us)

    def _absorb_decision(self, trace: DecisionTrace) -> None:
        d, obs, report = self._d, trace.obs, trace.report
        d["t_cap_us"].append(obs.t_cap_us)
        d["t_us"].append(trace.t_us)
        if self.keep_views:
            frame = np.clip(np.asarray(obs.views, dtype=np.float32), 0.0, 1.0)
            d["views"].append(np.rint(frame * 255.0).astype(np.uint8))
        d["state"].append(np.asarray(trace.state, dtype=np.float32))
        d["z"].append(np.asarray(trace.z))
        position = np.asarray(obs.pose.position_m, dtype=np.float64)
        d["pose"].append(
            (float(position[0]), float(position[1]), float(position[2]), obs.pose.yaw_rad)
        )
        if trace.waypoint is None:
            d["waypoint"].append((math.nan,) * 4)
        else:
            w = np.asarray(trace.waypoint, dtype=np.float64).reshape(-1)
            d["waypoint"].append(tuple(float(x) for x in np.resize(w, 4)))
        d["u"].append(report.u)
        d["m"].append(report.m)
        d["level"].append(int(report.level))
        d["hold"].append(report.hold)
        d["complete"].append(report.complete)
        d["terminal"].append(report.terminal)
        d["advanced"].append(report.advanced)
        d["installed"].append(report.installed)
        d["cause"].append(None if report.raised is None else report.raised.name)
        d["sigma_bar"].append(report.sigma_bar)
        d["ood"].append(report.ood)
        d["surprise"].append(report.surprise)
        d["flags"].append(int(report.flags))
        d["compute_ns"].append(trace.compute_ns)
        d["trigger"].append(None if report.trigger is None else report.trigger.label)
        d["origin"].append(None if report.origin is None else report.origin.label)
        d["gate_price"].append(report.gate_price)
        d["gate_armed"].append(report.gate_armed)
        d["settle_wait_us"].append(-1 if report.settle_wait_us is None else report.settle_wait_us)
        d["settle_capped"].append(report.settle_capped)
        d["goal_t_snap_us"].append(report.goal_t_snap_us)
        d["goal_distance"].append(report.goal_distance)

    def _absorb_tick(self, record: TickRecord) -> None:
        t = self._t
        t["t_us"].append(record.t_us)
        t["a_exe"].append(record.a_exe)
        t["candidate"].append(record.candidate)
        t["hold"].append(record.hold)
        t["intervened"].append(record.intervened)
        t["backoff"].append(record.backoff)
        t["brake_hold"].append(record.brake_hold)
        t["alpha"].append(record.alpha)
        t["alpha_allo"].append(record.alpha_allo)
        t["expert"].append(record.expert)
        t["perturbed"].append(record.omega is not None)
        t["omega"].append(np.zeros(self.spec.d_action) if record.omega is None else record.omega)
        t["geometry"].append(shield_geometry(record.summary, self.spec.n_sectors))

    def _sample_resources(self, now_us: int) -> None:
        stack = self._stack
        if stack is None:
            return
        energy = stack.ports.energy.read()
        if energy is self._last_energy:
            return
        self._last_energy = energy
        self._r["t_us"].append(now_us)
        self._r["energy"].append(float(energy.energy_j))
        self._r["theta"].append(float(energy.theta_c))
        self._r["mode"].append(str(stack.ports.settings.read().chi.power_mode))

    # -- result ---------------------------------------------------------------------------
    def finish(self) -> RunLog:
        """Drain what is left and return the run. Call once, after the runner has stopped
        (the rings' endpoints are handed to the calling thread)."""
        if self._finished:
            raise RuntimeError("finish() was already called")
        self.decisions.release_endpoints()
        self.ticks.release_endpoints()
        self.context.release_writer()
        self(self._d["t_us"][-1] if self._d["t_us"] else 0)
        self._finished = True
        spec = self.spec
        d, t, r = self._d, self._t, self._r
        n_dec = len(d["t_us"])
        decisions = DecisionLog(
            t_cap_us=np.asarray(d["t_cap_us"], dtype=np.int64),
            t_us=np.asarray(d["t_us"], dtype=np.int64),
            views=(
                np.stack(d["views"]).astype(np.uint8)
                if self.keep_views and d["views"]
                else (
                    np.zeros((0, spec.n_views, *spec.obs_shape), dtype=np.uint8)
                    if self.keep_views
                    else None
                )
            ),
            state=_stack(d["state"], (0, spec.d_state), np.float32),
            z=_stack(d["z"], (0, spec.d_latent), spec.latent_dtype),
            pose=_stack(d["pose"], (0, 4), np.float64),
            waypoint=_stack(d["waypoint"], (0, 4), np.float64),
            u=np.asarray(d["u"], dtype=np.int64),
            m=np.asarray(d["m"], dtype=np.int64),
            level=np.asarray(d["level"], dtype=np.int64),
            hold=np.asarray(d["hold"], dtype=np.bool_),
            complete=np.asarray(d["complete"], dtype=np.bool_),
            terminal=np.asarray(d["terminal"], dtype=np.bool_),
            advanced=np.asarray(d["advanced"], dtype=np.bool_),
            installed=np.asarray(d["installed"], dtype=np.bool_),
            cause=tuple(d["cause"]),
            sigma_bar=np.asarray(d["sigma_bar"], dtype=np.float64),
            ood=np.asarray(d["ood"], dtype=np.float64),
            surprise=np.asarray(d["surprise"], dtype=np.float64),
            flags=np.asarray(d["flags"], dtype=np.int64),
            compute_ns=np.asarray(d["compute_ns"], dtype=np.int64),
            trigger=tuple(d["trigger"]),
            origin=tuple(d["origin"]),
            gate_price=np.asarray(d["gate_price"], dtype=np.float64),
            gate_armed=np.asarray(d["gate_armed"], dtype=np.bool_),
            settle_wait_us=np.asarray(d["settle_wait_us"], dtype=np.int64),
            settle_capped=np.asarray(d["settle_capped"], dtype=np.bool_),
            goal_t_snap_us=np.asarray(d["goal_t_snap_us"], dtype=np.int64),
            goal_distance=np.asarray(d["goal_distance"], dtype=np.float64),
        )
        assert len(decisions) == n_dec
        width = 3 + spec.n_sectors
        ticks = TickLog(
            t_us=np.asarray(t["t_us"], dtype=np.int64),
            a_exe=_stack(t["a_exe"], (0, spec.d_action), np.float64),
            candidate=_stack(t["candidate"], (0, spec.d_action), np.float64),
            hold=np.asarray(t["hold"], dtype=np.bool_),
            intervened=np.asarray(t["intervened"], dtype=np.bool_),
            backoff=np.asarray(t["backoff"], dtype=np.bool_),
            brake_hold=np.asarray(t["brake_hold"], dtype=np.bool_),
            alpha=np.asarray(t["alpha"], dtype=np.float64),
            alpha_allo=np.asarray(t["alpha_allo"], dtype=np.float64),
            expert=np.asarray(t["expert"], dtype=np.bool_),
            perturbed=np.asarray(t["perturbed"], dtype=np.bool_),
            omega=_stack(t["omega"], (0, spec.d_action), np.float64),
            geometry=_stack(t["geometry"], (0, width), np.float32),
        )
        resources = ResourceLog(
            t_us=np.asarray(r["t_us"], dtype=np.int64),
            energy_j=np.asarray(r["energy"], dtype=np.float64),
            theta_c=np.asarray(r["theta"], dtype=np.float64),
            power_mode=tuple(r["mode"]),
        )
        return RunLog(decisions, ticks, resources, self.decisions.rejected, self.ticks.rejected)


_DECISION_FIELDS = (
    "t_cap_us",
    "t_us",
    "views",
    "state",
    "z",
    "pose",
    "waypoint",
    "u",
    "m",
    "level",
    "hold",
    "complete",
    "terminal",
    "advanced",
    "installed",
    "cause",
    "sigma_bar",
    "ood",
    "surprise",
    "flags",
    "compute_ns",
    "trigger",
    "origin",
    "gate_price",
    "gate_armed",
    "settle_wait_us",
    "settle_capped",
    "goal_t_snap_us",
    "goal_distance",
)
_TICK_FIELDS = (
    "t_us",
    "a_exe",
    "candidate",
    "hold",
    "intervened",
    "backoff",
    "brake_hold",
    "alpha",
    "alpha_allo",
    "expert",
    "perturbed",
    "omega",
    "geometry",
)


def _stack(rows: list[Any], empty: tuple[int, ...], dtype: Any) -> npt.NDArray[Any]:
    if not rows:
        return np.zeros(empty, dtype=dtype)
    return np.asarray(np.stack([np.asarray(row) for row in rows]), dtype=dtype)
