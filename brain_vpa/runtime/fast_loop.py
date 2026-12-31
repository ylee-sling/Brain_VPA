# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Fast subcortical loop: one decision of Algorithm 1 (lines 6-19 and 23-29).

Thalamus -> basal ganglia -> cerebellum -> X-bus, then the LC-NE gate, the escalation ladder
and the I-bus. Everything here runs on the fast-loop thread and nothing waits: goal packets
are taken from the D-bus if present, interrupts are pushed into bounded rings, and settings
are read from mailboxes.

Interrupt policy (see DECISIONS.md). One interrupt is outstanding at a time. An interrupt is
raised when the ladder starts a cortical replan (level L3), when the D-bus asks for a fresh
one after a stale or expired plan (J4), as ``BLOCKED`` with ``b_t`` when it refused a plan
whose first milestone lies in a blocked sector (A3), or when the cortical link expires. A
stall first tries shield-local recovery (L1) and basal-ganglia re-selection or a consolidated
rule (L2), so a rule that handles an anomaly keeps the cortex asleep, which is what
Hypothesis 5 measures.
A lasting condition (UNCERTAINTY, NOVEL) escalates once per contiguous episode, whether it
arrives as a hard cause or as the dominant term of an LC-NE wake; a stall that outlasts it
still escalates through the dwell and stall budgets (Proposition 10).

Every raised interrupt carries a :class:`RaiseOrigin` in the decision report (Milestone 12): a
hard cause, an LC-NE wake with the cause of its largest term, a fresh interrupt after a refused
plan (J4, A3), an escalation timeout (milestone dwell, a rule step's dwell, a stall), or link
loss. The cause on the I-bus is unchanged; the origin is for accounting only. With
``ladder.t_settle_us > 0`` (2 s by default since Milestone 13) an interrupt that asks for a
replan while the subcortex holds waits, for at most that long, until the vehicle is at rest, so
that the snapshot the cortex plans on is the state its plan will be installed in
(stop-then-snapshot); the report of the decision that raises it gives the wait and whether it
ended at the bound.

The loop runs its models where they are (Milestone 14, E0): it reads the device and the
floating-point type of their parameters once, moves each decision's inputs there and reads every
result back through ``.cpu()`` (:mod:`brain_vpa.runtime.placement`). Models on the CPU in FP32
compute exactly as before.

The cortical contract (Milestone 17). With a ``snapshots`` port the loop publishes, once per
decision, a :class:`~brain_vpa.contracts.cortical.SnapshotWindow`: this decision's snapshot (the
frame by reference, its capture time and pose, ``z_t``, ``S_t``, ``b_t`` and the loop's status)
and the contexts of the last interrupts. An interrupt's context is in the window before the
interrupt is on the I-bus, and a keyframe carries the handle of its snapshot. The window is a
side channel for the cortex: it changes no decision, and a snapshot that cannot be built is
counted (``snapshot_rejects``) and left out, never raised into the decision.
"""

from __future__ import annotations

import enum
import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from ..basal_ganglia.escalation import (
    EscalationLadder,
    LadderConfig,
    Level,
    RuleEngine,
    rule_goal_packet,
)
from ..basal_ganglia.milestone_fsm import MilestoneFSM, ProgressTracker, default_threshold
from ..brainstem.lc_ne import LcNeConfig, SolverNoise, surprise
from ..cerebellum.forward import filter_step
from ..contracts.buses import (
    BusSet,
    LatestValue,
    NackReason,
    RaiseStatus,
    Resolution,
    SpscRing,
)
from ..contracts.cortical import (
    MAX_INTERRUPT_CONTEXTS,
    CortexSnapshot,
    InterruptContext,
    SnapshotWindow,
    SubcorticalStatus,
)
from ..contracts.packets import (
    EnergyThermalState,
    ExecutionChunk,
    GoalPacket,
    InterfaceSpec,
    InterruptCause,
    Keyframe,
    PacketValidationError,
    ShieldConstraintSummary,
)
from ..contracts.rules import rule_features
from ..contracts.timing import DurationHistogram
from ..contracts.world import (
    F64,
    SALIENT_FLAGS,
    GovernorSettings,
    Observation,
    Pose,
    StepFlags,
    StepRecord,
)
from ..diencephalon.thalamus.ood import OodMonitor, RoutingGate
from ..embodiments.quadrotor import Embodiment
from ..models import SubcorticalModels

__all__ = [
    "DecisionReport",
    "DecisionTrace",
    "FastLoop",
    "FastLoopConfig",
    "FastLoopPorts",
    "RaiseKind",
    "RaiseOrigin",
]

#: Causes that describe a lasting condition (filtered dispersion above ``sigma_crit``, a novel
#: observation). One escalation per contiguous episode of the condition: the cause re-arms
#: when the condition clears (``sigma_bar < sigma_crit``, ``o_t <= 1``).
_EPISODIC_CAUSES = frozenset({InterruptCause.UNCERTAINTY, InterruptCause.NOVEL})


class RaiseKind(enum.Enum):
    """What made the fast loop escalate or raise (accounting only; the I-bus carries the
    cause of ``C``)."""

    HARD = "hard"  #: a hard cause: sustained UNCERTAINTY, NOVEL, BUDGET
    GATE = "gate"  #: an LC-NE wake (Eq. 27)
    REFUSAL = "refusal"  #: a fresh interrupt after a refused plan (J4, A3)
    TIMEOUT = "timeout"  #: milestone dwell, a rule step's dwell, or a stall (ladder budgets)
    LINK = "link"  #: the cortical link expired (G4)


@dataclass(frozen=True, slots=True)
class RaiseOrigin:
    """A kind and its detail: the cause (``HARD``, ``GATE``: the cause of the largest term of
    Eq. 27), the refusal reason (``REFUSAL``), or ``DWELL``, ``RULE``, ``STALL`` (``TIMEOUT``).
    """

    kind: RaiseKind
    detail: str

    @property
    def label(self) -> str:
        """``"kind:detail"``, e.g. ``"gate:NOVEL"`` or ``"refusal:LATENT_STALE"``."""
        return f"{self.kind.value}:{self.detail}"


_STALL = RaiseOrigin(RaiseKind.TIMEOUT, "STALL")
#: The distances the ladder's progress can be measured in (``FastLoopConfig.progress``).
PROGRESS_SPACES: tuple[str, ...] = ("latent", "metres")
_LINK = RaiseOrigin(RaiseKind.LINK, InterruptCause.LINK.name)


@dataclass(frozen=True, slots=True, kw_only=True)
class FastLoopConfig:
    """Thresholds of the fast loop. Uncalibrated defaults; ``training.calibrate`` replaces them.

    Attributes:
        gate_threshold: calibrated gate threshold ``tau`` (Lemma 1); ``None`` uses VPA's
            ``tau* = gate_kappa sqrt(2 d) gamma_bar*``.
        gate_kappa: multiplier ``kappa`` of the default threshold.
        n_dw: decisions the gate must hold (Eq. 28).
        progress: the distance of the ladder's progress events (A5, Proposition 10).
            ``"latent"``: the latent distance to the milestone, with ``delta_p`` =
            ``progress_fraction`` ``sqrt(2 d) gamma_bar*`` (runs 1-5); ``"metres"``: the
            horizontal distance to the milestone's waypoint, from ``S_t``'s goal slots (the plane
            of the pose test), with ``delta_p`` = ``progress_m`` (D13 (c), Milestone 16, for the
            geometric gate, whose milestones are waypoints). Under metres a milestone without a
            waypoint has no distance, and only its advance is progress.
        progress_fraction: ``delta_p`` as a fraction of ``sqrt(2 d) gamma_bar*`` (latent).
        progress_m: ``delta_p`` [m] (metres; 5 cm, the improvement J27's record counts).
        sigma_crit: critical dispersion (Eq. 7); alpha_sigma: release rate of Eq. (5).
        sustain: decisions a condition must persist to become a hard cause.
        reservoir_every, reservoir_burst: mean reservoir rate of the episodic log and the
            length of each stored window [decisions].
        episode_tail: decisions logged after a recovery ends, so that its outcome is on record.
        noise_seed: seed of the solver noise.
        cortex_link_required: raise ``LINK`` when the cortex has been silent for ``T_C^max``.
    """

    gate_threshold: float | None = None
    gate_kappa: float = 0.35
    n_dw: int = 3
    progress: str = "latent"
    progress_fraction: float = 0.02
    progress_m: float = 0.05
    sigma_crit: float = 0.30
    alpha_sigma: float = 0.05
    sustain: int = 5
    reservoir_every: int = 25
    reservoir_burst: int = 24
    episode_tail: int = 10
    noise_seed: int = 0
    cortex_link_required: bool = True

    def __post_init__(self) -> None:
        if self.progress not in PROGRESS_SPACES:
            raise ValueError(f"progress must be one of {PROGRESS_SPACES}, got {self.progress!r}")
        for name in ("progress_fraction", "progress_m"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")


@dataclass(slots=True)
class FastLoopPorts:
    """Mailboxes that connect the fast loop to the other tiers (each has one writer).

    Read by the fast loop: ``settings`` (governor), ``shield_summary``, ``efference`` and
    ``shield_active`` (brainstem), ``energy`` (governor).
    Written by the fast loop: ``recover`` (ask the brainstem for shield back-off, L1),
    ``shield_index`` (``xi_Pi`` of the active plan), ``pose`` (for the bearing check of A3),
    ``latent`` (capture time and latent of the last decision, the snapshot the cortex plans on),
    ``snapshots`` (the snapshot window of the cortical contract, Milestone 17; ``None`` publishes
    none and leaves keyframes without a frame handle).
    """

    settings: LatestValue[GovernorSettings]
    shield_summary: LatestValue[ShieldConstraintSummary | None]
    efference: LatestValue[F64]
    shield_active: LatestValue[bool]
    energy: LatestValue[EnergyThermalState]
    recover: LatestValue[bool]
    shield_index: LatestValue[int]
    pose: LatestValue[Pose | None]
    latent: LatestValue[tuple[int, npt.NDArray[Any]] | None]
    snapshots: LatestValue[SnapshotWindow] | None = None


@dataclass(frozen=True, slots=True)
class DecisionReport:
    """What one decision did (for logs, metrics and tests).

    Attributes (accounting, Milestone 12):
        trigger: what escalated the ladder at this decision (a hard cause, an LC-NE wake or a
            dwell timeout), else ``None``.
        origin: why the interrupt raised at this decision (``raised``) was requested.
        gate_price: the price term ``theta_w - theta_0 = kappa_w mu_E E_wake`` of Eq. (27).
        gate_armed: an LC-NE wake at this decision would have escalated (an active plan, the
            ladder below L3, the largest term's condition not already reported).

    Attributes (stop-then-snapshot, Milestone 13):
        settle_wait_us: for an interrupt raised at this decision after waiting for the vehicle
            to come to rest, the time from its request to the raise [us]; ``None`` for a
            decision that raised nothing or raised without waiting (the setting off, no hold,
            link loss, an embodiment without motion data).
        settle_capped: that wait ended at ``ladder.t_settle_us`` with the vehicle still moving.

    Attributes (goal latents, Milestone 13):
        goal_t_snap_us: snapshot time ``t_snap`` of the goal packet whose milestone the gate
            evaluated at this decision [us]; -1 without one.
        goal_distance: the gate's latent distance ``||z_t - z_g^(m)||_2`` at this decision
            (Eq. 28; the milestone current at the start of the step); ``nan`` without one.
    """

    tick: int
    m: int
    u: int
    level: Level
    hold: bool
    installed: bool
    advanced: bool
    progress: bool
    complete: bool
    terminal: bool
    raised: InterruptCause | None
    sigma_bar: float
    surprise: float
    ood: float
    flags: StepFlags
    trigger: RaiseOrigin | None = None
    origin: RaiseOrigin | None = None
    gate_price: float = 0.0
    gate_armed: bool = False
    settle_wait_us: int | None = None
    settle_capped: bool = False
    goal_t_snap_us: int = -1
    goal_distance: float = math.nan


@dataclass(frozen=True, slots=True, eq=False)
class DecisionTrace:
    """One decision as seen by an attached collection ring (data collection, evaluation).

    Attributes:
        obs: the sensor sample the decision used (capture time ``obs.t_cap_us``).
        t_us: time of the decision [us].
        z: latent ``z_t``, shape ``(d,)``, latent dtype.
        state: ``S_t`` exactly as the models received it, shape ``(d_s,)`` float32.
        waypoint: goal feature source of ``S_t`` (quadrotor: ``(x, y, z, yaw)`` in the odometry
            frame), or ``None`` when the decision had no milestone.
        report: what the decision did.
        compute_ns: host time spent in :meth:`FastLoop.decide` [ns] (``perf_counter_ns``).
    """

    obs: Observation
    t_us: int
    z: npt.NDArray[Any]
    state: npt.NDArray[np.float32]
    waypoint: npt.NDArray[Any] | None
    report: DecisionReport
    compute_ns: int


class FastLoop:
    """One instance per subcortical process; :meth:`decide` is called once per decision."""

    def __init__(
        self,
        *,
        spec: InterfaceSpec,
        buses: BusSet,
        models: SubcorticalModels,
        embodiment: Embodiment,
        ports: FastLoopPorts,
        cfg: FastLoopConfig,
        ladder: LadderConfig,
        lcne: LcNeConfig,
        ood: OodMonitor | None = None,
        rules: RuleEngine | None = None,
        log: SpscRing[StepRecord] | None = None,
    ) -> None:
        self._spec = spec
        self._buses = buses
        self._models = models.eval()
        self._embodiment = embodiment
        self._ports = ports
        self._cfg = cfg
        self._ladder_cfg = ladder
        self._lcne = lcne
        self._ood = ood if ood is not None else OodMonitor(None)
        self._rules = rules
        self._log = log
        self._trace: SpscRing[DecisionTrace] | None = None
        self._arrival_clock: Callable[[], int] | None = None
        first = next(models.parameters())
        self._dtype, self._device = first.dtype, first.device
        self._scale = float(models.latent_scale.item())
        unit = float(np.sqrt(2.0 * spec.d_latent)) * self._scale
        self._tau = (
            cfg.gate_threshold
            if cfg.gate_threshold is not None
            else default_threshold(cfg.gate_kappa, spec.d_latent, self._scale)
        )
        # Progress (A5): the latent distance, or the waypoint's horizontal offset in S_t's goal
        # slots (D13 (c)); delta_p in the same units, as Proposition 10's bound needs.
        self._progress_slots: tuple[int, int] | None = None
        if cfg.progress == "metres":
            if spec.d_goal_feature < 2:
                raise ValueError(
                    "fast.progress 'metres' needs the embodiment's goal feature: its first two "
                    "entries are the waypoint's horizontal offset"
                )
            goal = spec.goal_state_idx
            self._progress_slots = (int(goal[0]), int(goal[1]))
            self._delta_p = float(cfg.progress_m)
        else:
            self._delta_p = cfg.progress_fraction * unit
        self._progress = ProgressTracker(self._delta_p)
        self._ladder = EscalationLadder(ladder, 0)
        self._gate = RoutingGate(cfg.reservoir_every, cfg.reservoir_burst)
        self._episode_open = False
        self._episode_tail = 0
        self._noise = SolverNoise(spec.horizon_knots, spec.d_action, seed=cfg.noise_seed)
        self._sigma_bar = 0.0
        self._sigma_hist: deque[float] = deque(maxlen=spec.sigma_window)
        self._sigma_run = 0
        self._keyframes: deque[Keyframe] = deque(maxlen=max(spec.max_keyframes, 1))
        # The cortical contract (Milestone 17): the snapshot of each keyframe above, entry for
        # entry (None for one without a snapshot), and the contexts of the last interrupts.
        self._keyframe_snaps: deque[CortexSnapshot | None] = deque(
            maxlen=max(spec.max_keyframes, 1)
        )
        self._contexts: deque[InterruptContext] = deque(maxlen=MAX_INTERRUPT_CONTEXTS)
        #: Snapshots or interrupt contexts that failed their validation and were left out.
        self.snapshot_rejects = 0
        self._fsm: MilestoneFSM | None = None
        self._resume: MilestoneFSM | None = None
        self._forced: tuple[int, ...] | None = None
        self._rule_cause: InterruptCause | None = None
        self._c_text = torch.zeros(1, spec.d_text, dtype=self._dtype, device=self._device)
        self._complete = False
        self._terminal = False
        self._waiting = False
        self._link_lost = False
        self._cause: InterruptCause | None = None
        self._last_cause: InterruptCause | None = None
        self._pending_cause: InterruptCause | None = None
        self._pending_origin: RaiseOrigin | None = None
        self._pending_since_us: int | None = None
        # (wait [us], ended at the bound) of the stop-then-snapshot decision just taken.
        self._settle_note: tuple[int, bool] | None = None
        self._stalled_u: int | None = None
        self._backoffs = 0
        # Conditions that have escalated the ladder and have not cleared since (see
        # ``_EPISODIC_CAUSES``).
        self._reported: set[InterruptCause] = set()
        self._empty_summary = ShieldConstraintSummary(
            barrier_points_body_m=np.zeros((0, 3), dtype=np.float32),
            free_range_m=np.zeros(spec.n_sectors, dtype=np.float32),
            azimuth_min_rad=-np.pi,
            azimuth_max_rad=np.pi,
            retrace_available=False,
        )

    # -- state visible to tests and the runner ------------------------------------
    @property
    def progress_delta(self) -> float:
        """``delta_p`` of the progress events, in the units of ``FastLoopConfig.progress``
        (latent, or metres): with ``D_0`` in the same units it gives Proposition 10's bound."""
        return self._delta_p

    def _progress_distance(
        self, latent: float, state: npt.NDArray[Any], waypoint: npt.NDArray[Any] | None
    ) -> float:
        """The distance progress is measured on: the FSM's latent distance, or under metres
        the horizontal distance to the milestone's waypoint (NaN without one)."""
        if self._progress_slots is None:
            return latent
        if waypoint is None:
            return math.nan
        i, j = self._progress_slots
        return math.hypot(float(state[i]), float(state[j]))

    @property
    def terminal(self) -> bool:
        """The ladder reached L4: terminal safe behavior, operator requested."""
        return self._terminal

    @property
    def complete(self) -> bool:
        return self._complete

    @property
    def level(self) -> Level:
        return self._ladder.level

    @property
    def pointer(self) -> int:
        return 0 if self._fsm is None else self._fsm.m

    def attach_trace(self, ring: SpscRing[DecisionTrace]) -> None:
        """Push a :class:`DecisionTrace` of every decision into ``ring`` (``try_push``: a full
        ring drops the trace and counts it, the decision never waits). Call before the first
        decision; one trace per fast loop."""
        if self._trace is not None:
            raise RuntimeError("this fast loop already has a decision trace")
        self._trace = ring

    def record_chunk_ages(self, histogram: DurationHistogram | None) -> None:
        """Record the age ``now - t_cap`` of every chunk this loop publishes on the X-bus in
        ``histogram`` (a histogram of the thread that runs :meth:`decide`)."""
        self._buses.x.record_ages(histogram)

    def stamp_arrivals(self, clock_us: Callable[[], int] | None) -> None:
        """Stamp each chunk's arrival on the X-bus with ``clock_us()`` read as it is published,
        instead of the decision's time (Milestone 14, phase D). A wall-clock runner needs it: its
        chunk becomes available to the brainstem when the decision has computed it, which is the
        switching time ``tau_s`` of Eq. (35)'s cross-fade and the end of the age that ``ell_max``
        bounds (Eq. 36). A lockstep runner calls :meth:`decide` at the tick its emulated latency
        ends, so the decision's time is the arrival there (None, the default)."""
        self._arrival_clock = clock_us

    # -- helpers --------------------------------------------------------------------
    def _tensor(self, array: npt.NDArray[Any]) -> torch.Tensor:
        """``array`` on the models' device, in their floating-point type."""
        return torch.from_numpy(array).to(device=self._device, dtype=self._dtype)

    def _new_fsm(self, goal: GoalPacket, now_us: int) -> MilestoneFSM:
        return MilestoneFSM(goal, self._tau, n_dw=self._cfg.n_dw, t_start_us=now_us)

    def _install(self, goal: GoalPacket, now_us: int) -> None:
        idle = self._fsm is None or self._complete
        self._fsm = self._new_fsm(goal, now_us)  # Algorithm 1, line 25: m <- 1
        self._resume, self._forced, self._rule_cause = None, None, None
        self._c_text = self._tensor(goal.c_text.astype(np.float32))[None]
        self._progress.reset()
        self._complete = False
        self._waiting = False
        if idle or self._ladder.level is Level.L0:
            self._ladder = EscalationLadder(self._ladder_cfg, now_us)
        self._ports.shield_index.publish(goal.shield_param_index)

    def _raise(
        self,
        cause: InterruptCause,
        now_us: int,
        z16: npt.NDArray[Any],
        m: int,
        summary: ShieldConstraintSummary,
    ) -> bool:
        window = np.zeros(self._spec.sigma_window, dtype=np.float32)
        if self._sigma_hist:
            window[-len(self._sigma_hist) :] = np.array(self._sigma_hist, dtype=np.float32)
        result = self._buses.i.raise_interrupt(
            cause=cause,
            t_us=now_us,
            z=z16,
            m=m,
            sigma_bar_window=window,
            b=summary,
            keyframes=tuple(self._keyframes),
            energy_thermal=self._ports.energy.read(),
        )
        if result.status is not RaiseStatus.RAISED:
            return False  # refractory period: retried at the next decision
        self._last_cause = cause
        return True

    def _snapshot(
        self,
        tick: int,
        now_us: int,
        obs: Observation,
        z16: npt.NDArray[Any],
        state: npt.NDArray[Any],
        waypoint: npt.NDArray[Any] | None,
        summary: ShieldConstraintSummary,
        *,
        hold: bool,
        u: int,
        ood: float,
        score: float,
        theta_w: float,
        shield_active: bool,
    ) -> CortexSnapshot | None:
        """This decision as the cortex may see it (Milestone 17), with the frame by reference.
        ``None``, counted, when a value fails the contract's validation: the snapshot is a side
        channel and never stops a decision."""
        fsm, ladder = self._fsm, self._ladder
        try:
            status = SubcorticalStatus(
                k=0 if fsm is None else fsm.goal.k,
                m=0 if fsm is None else fsm.m,
                n_milestones=0 if fsm is None else fsm.n_milestones,
                level=int(ladder.level),
                attempt=ladder.attempt,
                waiting=self._waiting,
                hold=hold,
                complete=self._complete,
                terminal=self._terminal,
                in_rule=self._resume is not None,
                backoffs=self._backoffs,
                since_progress_us=max(now_us - ladder.t_progress_us, 0),
                dwell_us=0 if fsm is None else fsm.dwell_us(now_us),
                dwell_timeout_us=0 if fsm is None else fsm.dwell_timeout_us,
                u=u,
                sigma_bar=self._sigma_bar,
                ood=ood,
                surprise=score,
                theta_w=theta_w,
                shield_active=shield_active,
            )
            return CortexSnapshot(
                frame_id=tick,
                t_cap_us=obs.t_cap_us,
                t_decide_us=now_us,
                z=z16,
                pose=obs.pose,
                state=state,
                waypoint=waypoint,
                b=summary,
                status=status,
                views=obs.views,
            )
        except PacketValidationError:
            self.snapshot_rejects += 1
            return None

    def _context(
        self,
        snapshot: CortexSnapshot | None,
        cause: InterruptCause,
        origin: RaiseOrigin | None,
        now_us: int,
    ) -> InterruptContext | None:
        """The context of the interrupt this decision is about to raise (``None`` without a
        snapshot): its snapshot, and those of the keyframes the interrupt will carry."""
        if snapshot is None:
            return None
        try:
            return InterruptContext(
                t_us=now_us,
                cause=cause,
                origin=origin.label if origin is not None else f"unknown:{cause.name}",
                snapshot=snapshot,
                keyframes=tuple(s for s in self._keyframe_snaps if s is not None),
            )
        except PacketValidationError:
            self.snapshot_rejects += 1
            return None

    def _request(self, cause: InterruptCause, origin: RaiseOrigin, now_us: int) -> None:
        """Ask for an interrupt at the end of this decision. A later request replaces the cause
        and origin of one still pending; the stop-then-snapshot clock keeps the first request's
        time, so the wait stays bounded by ``t_settle_us``."""
        if self._pending_cause is None:
            self._pending_since_us = now_us
        self._pending_cause, self._pending_origin = cause, origin

    def _ready_to_raise(self, now_us: int, obs: Observation) -> bool:
        """Stop-then-snapshot (``ladder.t_settle_us > 0``). An interrupt that asks for a replan
        while the subcortex holds (L3) waits until the vehicle is at rest, or until
        ``t_settle_us`` has passed since it was requested. The interrupt's latent is the snapshot
        the cortex plans on, and a plan made while the vehicle still decelerates is refused as
        stale (J4) once it stops. Link loss, an interrupt without a hold, and an embodiment that
        reports no motion are raised at once. A decision taken by the wait (at rest, or at the
        bound) is noted for the report as ``(wait [us], ended at the bound)``."""
        self._settle_note = None
        cfg = self._ladder_cfg
        origin = self._pending_origin
        if cfg.t_settle_us == 0 or not self._waiting or origin is None:
            return True
        if origin.kind is RaiseKind.LINK:
            return True
        motion = self._embodiment.motion(obs)
        if motion is None:
            return True
        since = now_us if self._pending_since_us is None else self._pending_since_us
        waited = now_us - since
        speed, yaw_rate = motion
        at_rest = speed <= cfg.settle_speed_mps and yaw_rate <= cfg.settle_yaw_rate_rps
        if at_rest or waited >= cfg.t_settle_us:
            self._settle_note = (waited, not at_rest)
            return True
        return False

    def _start_rule(
        self,
        cause: InterruptCause,
        state: npt.NDArray[Any],
        summary: ShieldConstraintSummary,
        z16: npt.NDArray[Any],
        now_us: int,
    ) -> bool:
        fsm = self._fsm
        if self._rules is None or fsm is None or self._resume is not None:
            return False
        rule = self._rules.match(cause, rule_features(state, fsm.m, summary))
        if rule is None:
            return False
        packet, forced = rule_goal_packet(
            rule, fsm.goal, n_primitives=self._models.n_primitives, t_snap_us=now_us, z_snap=z16
        )
        self._rules.begin(rule)
        self._resume, self._fsm = fsm, self._new_fsm(packet, now_us)
        self._forced, self._rule_cause = forced, cause
        self._ports.shield_index.publish(rule.shield_param_index)
        return True

    def _end_rule(self) -> None:
        if self._resume is not None:
            self._fsm, self._resume, self._forced = self._resume, None, None
            self._ports.shield_index.publish(self._fsm.goal.shield_param_index)

    # -- one decision ------------------------------------------------------------------
    def decide(self, tick: int, now_us: int, obs: Observation) -> DecisionReport:
        """Run one decision.

        Args:
            tick: decision tick at which the frame was captured (a chunk boundary).
            now_us: current time [us]; ``now_us - obs.t_cap_us`` is the chunk age.
            obs: sensor sample.
        """
        started_ns = time.perf_counter_ns() if self._trace is not None else 0
        spec, cfg, ports = self._spec, self._cfg, self._ports
        settings = ports.settings.read()
        flags = StepFlags.NONE
        with torch.no_grad():
            z_t, cls_t = self._models.encode(self._tensor(obs.views[None]))
        z16 = z_t[0].float().cpu().numpy().astype(spec.latent_dtype)
        z64 = z16.astype(np.float64)
        ood = self._ood.update(cls_t[0].float().cpu().numpy())
        summary = ports.shield_summary.read() or self._empty_summary
        ports.pose.publish(obs.pose)
        ports.latent.publish((obs.t_cap_us, z16))

        # Lines 23-29: install a pending goal packet at this chunk boundary, or refuse it.
        swap = self._buses.try_swap(
            tick=tick, now_us=now_us, z_now=z16, latent_scale=self._scale, shield_summary=summary
        )
        installed = swap.installed is not None
        if swap.installed is not None:
            self._install(swap.installed, now_us)
            flags |= StepFlags.CORTICAL
        elif swap.replan_blocked:
            # A3: the plan's first milestone lies in a blocked sector; ask the cortex to plan
            # around it with b_t (a refused first plan would otherwise never be replaced).
            self._request(
                InterruptCause.BLOCKED,
                RaiseOrigin(RaiseKind.REFUSAL, NackReason.SHIELD_INFEASIBLE.name),
                now_us,
            )
        elif swap.raise_fresh_interrupt:
            reason = next(
                (fb.reason for fb in swap.feedback if fb.fresh_interrupt and fb.reason is not None),
                NackReason.LATENT_STALE,
            )
            self._request(
                self._last_cause or InterruptCause.LINK,
                RaiseOrigin(RaiseKind.REFUSAL, reason.name),
                now_us,
            )

        # The cortex has no plan for the current epoch (Table 4: an explicit hand-off to the
        # terminal safe behavior; Milestone 17, decision 6): L4 at this decision, before a first
        # plan too. Only the current epoch's hand-off counts; L4 is the top, so it never lowers
        # the ladder.
        if not self._terminal and self._buses.d.take_hand_off(self._buses.i.epoch) is not None:
            self._ladder.update(now_us, at_least=Level.L4)
            self._terminal = True

        # Lines 8-10: milestone gate and pointer.
        a_bar = ports.efference.read()
        fsm = self._fsm
        waypoint = None
        if fsm is not None and fsm.goal.goal_features is not None:
            waypoint = fsm.goal.goal_features[fsm.m - 1]
        state = self._embodiment.assemble_state(obs, waypoint, a_bar)
        advanced, progress = False, False
        hard: InterruptCause | None = None
        hard_origin: RaiseOrigin | None = None
        at_least: Level | None = None
        active = fsm is not None and not self._terminal and not self._complete
        goal_t_snap_us, goal_distance = -1, math.nan
        if fsm is not None and active:
            in_rule = self._resume is not None
            step = fsm.step(z64, state, now_us)
            goal_t_snap_us, goal_distance = int(fsm.goal.t_snap_us), step.distance
            if not in_rule:
                # Progress events count the plan's own progress only (Proposition 10); the
                # steps of a recovery rule do not reset the ladder.
                advanced = step.advanced
                progress = self._progress.update(
                    self._progress_distance(step.distance, state, waypoint), step.advanced
                )
            if advanced:
                flags |= StepFlags.MILESTONE
            if step.complete:
                if in_rule:  # rule body finished: THEN RESUME the interrupted plan
                    self._end_rule()
                else:  # the last gate fired: the plan is done, which is progress
                    self._complete, active, progress = True, False, True
                    self._ladder.update(now_us, progress=True)
                    self._backoffs, self._stalled_u, self._cause = 0, None, None
            elif step.dwell_exceeded:
                if in_rule:  # a rule step timed out: ELSE ESCALATE
                    hard, at_least = self._rule_cause or InterruptCause.BLOCKED, Level.L3
                    hard_origin = RaiseOrigin(RaiseKind.TIMEOUT, "RULE")
                    self._end_rule()
                else:
                    hard = InterruptCause.DWELL
                    hard_origin = RaiseOrigin(RaiseKind.TIMEOUT, InterruptCause.DWELL.name)
            fsm = self._fsm

        # Lines 11-13: select, predict, solve, publish.
        level = self._ladder.level
        hold = fsm is None or not active or (level is Level.L3 and self._waiting)
        u = 0
        if hold or fsm is None:
            chunk = np.zeros((spec.horizon_knots, spec.d_action), dtype=np.float64)
            flags |= StepFlags.HOLD
        else:
            index = fsm.m - 1
            enabled = torch.zeros(self._models.n_primitives, dtype=torch.bool)
            count = min(fsm.goal.mask.shape[0], enabled.shape[0])
            enabled[:count] = torch.from_numpy(fsm.goal.mask[:count].copy())
            forced = None if self._forced is None else self._forced[index]
            if forced is None and level is Level.L2 and self._stalled_u is not None:
                alternative = enabled.clone()
                alternative[self._stalled_u] = False
                if bool(alternative.any()):
                    enabled = alternative
            tonic = level >= Level.L2
            gain = self._lcne.g_tonic if tonic else self._lcne.g_phasic
            goal_feature = None
            if spec.d_goal_feature:
                feature = self._embodiment.goal_feature(obs.pose, waypoint)
                goal_feature = self._tensor(feature)[None]
            out = self._models.act(
                z_t,
                self._tensor(fsm.goal.z_goals[index].astype(np.float32))[None],
                self._c_text,
                self._tensor(state)[None],
                self._tensor(a_bar.astype(np.float32))[None],
                # Drawn on the CPU from its seeded stream, so every device sees the same noise.
                self._noise.sample(tonic=tonic, gain=gain).to(
                    device=self._device, dtype=self._dtype
                ),
                enabled=enabled.to(self._device),
                goal_feature=goal_feature,
                euler_steps=settings.chi.euler_steps,
                n_active=min(settings.chi.ensemble_heads, spec.n_ensemble),
                forced_u=forced,
            )
            u = out.u
            self._sigma_bar = filter_step(self._sigma_bar, out.sigma, cfg.alpha_sigma)
            chunk = np.clip(np.nan_to_num(out.chunk.double().cpu().numpy()), -1.0e4, 1.0e4)
        self._sigma_hist.append(self._sigma_bar)
        executable = ExecutionChunk(
            t_cap_us=obs.t_cap_us,
            u=u,
            actions=chunk.astype(spec.action_dtype),
            sigma_bar=self._sigma_bar,
            horizon_knots=spec.horizon_knots,
        )
        arrival = now_us if self._arrival_clock is None else max(now_us, self._arrival_clock())
        self._buses.x.publish(executable, arrival)

        # Lines 15-18: surprise, causes, escalation, interrupts.
        self._sigma_run = self._sigma_run + 1 if self._sigma_bar >= cfg.sigma_crit else 0
        # A condition that has escalated the ladder stays reported until it clears, so that a
        # persistent condition wakes the cortex once and not again after every progress event.
        if self._sigma_run == 0:
            self._reported.discard(InterruptCause.UNCERTAINTY)
        if not self._ood.elevated:
            self._reported.discard(InterruptCause.NOVEL)
        reported = self._reported
        if (
            hard is None
            and self._sigma_run >= cfg.sustain
            and InterruptCause.UNCERTAINTY not in reported
        ):
            hard = InterruptCause.UNCERTAINTY
        if hard is None and self._ood.novel and InterruptCause.NOVEL not in reported:
            hard = InterruptCause.NOVEL
        if hard is None and settings.budget_infeasible:
            hard = InterruptCause.BUDGET
        if hard is not None and hard_origin is None:
            hard_origin = RaiseOrigin(RaiseKind.HARD, hard.name)
        score = surprise(
            self._lcne,
            sigma_bar=self._sigma_bar,
            sigma_crit=cfg.sigma_crit,
            dwell_us=0 if fsm is None else fsm.dwell_us(now_us),
            dwell_timeout_us=1 if fsm is None else fsm.dwell_timeout_us,
            backoffs=self._backoffs,
            n1=self._ladder_cfg.n1,
            ood=ood,
            threshold=settings.theta_w,
        )
        raised: InterruptCause | None = None
        origin: RaiseOrigin | None = None
        settle_wait_us: int | None = None
        settle_capped = False
        trigger: RaiseOrigin | None = None
        # The price term of theta_w, and whether a wake here would escalate: the statistic
        # whose per-flight maximum calibrates theta_0 (Milestone 12).
        price = settings.theta_w - self._lcne.theta0
        armed = False
        if fsm is not None and active:
            armed = self._ladder.level < Level.L3 and score.dominant not in reported
            woken = armed and score.wake and not self._lcne.shadow
            cause = hard if hard is not None else (score.dominant if woken else None)
            if cause is not None and self._ladder.level < Level.L3:
                trigger = (
                    hard_origin
                    if hard_origin is not None
                    else RaiseOrigin(RaiseKind.GATE, score.dominant.name)
                )
                self._cause = cause
                if cause in _EPISODIC_CAUSES:
                    reported.add(cause)
                if at_least is None:
                    rule_ready = (
                        self._rules is not None
                        and self._resume is None
                        and self._ladder.level < Level.L2
                        and self._rules.match(cause, rule_features(state, fsm.m, summary))
                        is not None
                    )
                    at_least = Level.L2 if rule_ready else Level.L3
            status = self._ladder.update(now_us, progress=progress, at_least=at_least)
            if progress:
                self._backoffs, self._stalled_u, self._cause = 0, None, None
                if self._rules is not None and self._resume is None:
                    self._rules.reset()
            if status.attempt_started:
                if status.level is Level.L1:
                    self._backoffs += 1
                    self._stalled_u = u
                    flags |= StepFlags.RECOVERY
                elif status.level is Level.L2:
                    if self._start_rule(
                        self._cause or InterruptCause.BLOCKED, state, summary, z16, now_us
                    ):
                        flags |= StepFlags.SUBGOAL_SWITCH
                elif status.level is Level.L3:
                    self._end_rule()
                    # The trigger of this decision if it asked for L3 at once; otherwise the
                    # ladder's own budgets ran out (stall, or L2 without progress).
                    started_by = trigger if trigger is not None and at_least is Level.L3 else _STALL
                    self._request(self._cause or InterruptCause.BLOCKED, started_by, now_us)
                    self._waiting = True
                elif status.level is Level.L4:
                    self._terminal = True
            ports.recover.publish(self._ladder.level is Level.L1)
        else:
            ports.recover.publish(False)

        # Link loss (G4): finish the milestones already held, then go to L4. Never wait. Before a
        # first plan nothing is held: terminal at once (Milestone 17, decision 6).
        if cfg.cortex_link_required:
            expired = self._buses.d.link_expired(now_us)
            if expired and not self._link_lost:
                self._request(InterruptCause.LINK, _LINK, now_us)
            self._link_lost = expired
            if expired and (self._complete or self._waiting or self._fsm is None):
                self._terminal = True
        if self._terminal and self._buses.i.outstanding_epoch is not None:
            self._buses.i.resolve(self._buses.i.outstanding_epoch, Resolution.TERMINAL_HANDOFF)

        # The cortical contract (Milestone 17): this decision's snapshot, and the window that
        # holds it. An interrupt's context is published before the interrupt is raised, so that
        # whoever takes I_j from the I-bus finds it; a raise the refractory period suppresses
        # withdraws it again.
        shield_active = ports.shield_active.read()
        window = ports.snapshots
        snapshot = (
            None
            if window is None
            else self._snapshot(
                tick,
                now_us,
                obs,
                z16,
                state,
                waypoint,
                summary,
                hold=hold,
                u=u,
                ood=ood,
                score=score.score,
                theta_w=settings.theta_w,
                shield_active=shield_active,
            )
        )
        published = False
        pending = self._pending_cause
        if pending is not None and self._ready_to_raise(now_us, obs):
            context = self._context(snapshot, pending, self._pending_origin, now_us)
            if window is not None and context is not None:
                kept = (*self._contexts, context)[-MAX_INTERRUPT_CONTEXTS:]
                window.publish(SnapshotWindow(newest=snapshot, interrupts=kept))
            if self._raise(pending, now_us, z16, self.pointer, summary):
                raised, origin = pending, self._pending_origin
                self._pending_cause = self._pending_origin = self._pending_since_us = None
                flags |= StepFlags.INTERRUPT
                if self._settle_note is not None:
                    settle_wait_us, settle_capped = self._settle_note
                if context is not None:
                    self._contexts.append(context)
                    published = True
        if window is not None and snapshot is not None and not published:
            window.publish(SnapshotWindow(newest=snapshot, interrupts=tuple(self._contexts)))

        # An episode stays on record from the first sign of trouble until progress resumes
        # (Section 3.1, "tagging while awake"), plus a short tail that shows the outcome.
        trouble = raised is not None or self._ladder.level > Level.L0
        if trouble and not self._terminal:
            self._episode_open = True
        elif self._episode_open and (progress or self._complete or self._terminal):
            self._episode_open, self._episode_tail = False, cfg.episode_tail
        if self._episode_open:
            flags |= StepFlags.EPISODE
        elif self._episode_tail > 0:
            self._episode_tail -= 1
            flags |= StepFlags.EPISODE

        # Line 14: episodic log through the thalamic routing gate.
        if shield_active:
            flags |= StepFlags.SHIELD_ACTIVE
        if flags & SALIENT_FLAGS:
            # A keyframe's handle names its snapshot (-1, as before, when there is none).
            handle = -1 if snapshot is None else snapshot.frame_id
            self._keyframes.append(Keyframe(t_cap_us=obs.t_cap_us, z=z16, frame_id=handle))
            self._keyframe_snaps.append(snapshot)
        if self._log is not None:
            store, flags = self._gate.admit(flags)
            if store:
                self._log.try_push(
                    StepRecord(
                        t_us=now_us,
                        z=z16,
                        state=state,
                        u=u,
                        a_exe=a_bar.astype(spec.action_dtype),
                        sigma_bar=self._sigma_bar,
                        flags=flags,
                        m=self.pointer,
                        epoch=self._buses.i.epoch,
                        k=0 if self._fsm is None else self._fsm.goal.k,
                        free_range_m=summary.free_range_m,
                        retrace=summary.retrace_available,
                    )
                )
        report = DecisionReport(
            tick=tick,
            m=self.pointer,
            u=u,
            level=self._ladder.level,
            hold=hold,
            installed=installed,
            advanced=advanced,
            progress=progress,
            complete=self._complete,
            terminal=self._terminal,
            raised=raised,
            sigma_bar=self._sigma_bar,
            surprise=score.score,
            ood=ood,
            flags=flags,
            trigger=trigger,
            origin=origin,
            gate_price=price,
            gate_armed=armed,
            settle_wait_us=settle_wait_us,
            settle_capped=settle_capped,
            goal_t_snap_us=goal_t_snap_us,
            goal_distance=goal_distance,
        )
        if self._trace is not None:
            elapsed = time.perf_counter_ns() - started_ns
            self._trace.try_push(DecisionTrace(obs, now_us, z16, state, waypoint, report, elapsed))
        return report
