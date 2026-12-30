# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Basal ganglia: escalation ladder, hyperdirect stop line, and run-time recovery rules.

Escalation ladder (Section 3.4.2, A5). Blocked situations are handled by levels with budgets:

* L0  shield projection and attenuation on every tick (always on);
* L1  shield-local recovery (back-off along breadcrumbs), at most ``N_1`` attempts;
* L2  basal-ganglia re-selection of another primitive or a consolidated rule, at most ``N_2``;
* L3  cortical replanning with ``b_t`` while the subcortex holds, at most ``N_3`` replans;
* L4  terminal safe behavior and a request to the operator.

A stall is declared when no progress event occurs for ``T_det``; level ``l`` allows ``N_l``
attempts of duration ``T_l``; the counters reset only on progress events. Proposition 10: after
any progress event, another progress event occurs or the system is in L4 within
``T_esc = T_det + sum_l N_l T_l``. All times are integer microseconds and attempts start at
their nominal times, so the bound holds exactly, whatever the update period.

Hyperdirect stop line (A2). Requests that only reduce motion are accepted from any level
without validation. Each source owns one slot; the effective factor is the minimum.
"""

from __future__ import annotations

import enum
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..contracts.buses import LatestValue
from ..contracts.clock import as_count, as_duration_us, as_timestamp_us
from ..contracts.packets import FloatArray, GoalPacket, InterruptCause
from ..contracts.rules import RecoveryRule

__all__ = [
    "EscalationLadder",
    "LadderConfig",
    "LadderStatus",
    "Level",
    "RuleEngine",
    "StopLine",
    "rule_goal_packet",
]


class Level(enum.IntEnum):
    L0 = 0
    L1 = 1
    L2 = 2
    L3 = 3
    L4 = 4


@dataclass(frozen=True, slots=True, kw_only=True)
class LadderConfig:
    """Budgets of the ladder.

    Attributes:
        t_det_us: stall detection time ``T_det`` [us].
        n1, t1_us: attempts and attempt duration of L1.
        n2, t2_us: attempts and attempt duration of L2.
        n3, t3_us: replans and replan duration of L3; ``t3_us`` must cover the cortical reply
            time ``T_C^max`` plus the time allowed for the new plan to show progress.
        t_settle_us: stop-then-snapshot at L3 (Milestone 12; 2 s by default since Milestone
            13): while the subcortex holds for a replan, the interrupt (and with it the snapshot
            the cortex plans on) waits until the vehicle is at rest, for at most this long after
            it was requested; 0 raises at once. Shorter than ``t3_us``, so the request still
            falls inside its L3 attempt; the ladder's own times, and with them ``T_esc``, do not
            change. An embodiment without motion data raises at once whatever the value.
        settle_speed_mps, settle_yaw_rate_rps: the vehicle is at rest when its speed and the
            magnitude of its yaw rate are at most these [m/s, rad/s].
    """

    t_det_us: int = 2_000_000
    n1: int = 2
    t1_us: int = 2_000_000
    n2: int = 2
    t2_us: int = 3_000_000
    n3: int = 2
    t3_us: int = 20_000_000
    t_settle_us: int = 2_000_000
    settle_speed_mps: float = 0.05
    settle_yaw_rate_rps: float = 0.1

    def __post_init__(self) -> None:
        as_duration_us(self.t_det_us, "t_det_us")
        for name in ("n1", "n2", "n3"):
            as_count(getattr(self, name), name)
        for name in ("t1_us", "t2_us", "t3_us"):
            as_duration_us(getattr(self, name), name)
        as_duration_us(self.t_settle_us, "t_settle_us", allow_zero=True)
        if self.t_settle_us >= self.t3_us:
            raise ValueError(
                f"t_settle_us = {self.t_settle_us} must be shorter than an L3 attempt (t3_us = "
                f"{self.t3_us}); with a shorter t3_us set t_settle_us below it (0 turns "
                "stop-then-snapshot off)"
            )
        for name in ("settle_speed_mps", "settle_yaw_rate_rps"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")

    @property
    def t_esc_us(self) -> int:
        """``T_esc = T_det + N_1 T_1 + N_2 T_2 + N_3 T_3`` [us] (Proposition 10)."""
        return self.t_det_us + self.n1 * self.t1_us + self.n2 * self.t2_us + self.n3 * self.t3_us

    def mission_bound_us(self, m_max: int, d0: float, delta_p: float) -> int:
        """``(M_max (1 + ceil(D_0 / delta_p)) + 1) T_esc`` [us] (Proposition 10)."""
        events = m_max * (1 + int(np.ceil(d0 / delta_p)))
        return (events + 1) * self.t_esc_us


@dataclass(frozen=True, slots=True)
class LadderStatus:
    """State after an update.

    Attributes:
        level: current level.
        attempt: attempt number within the level (1-based; 0 at L0 and L4).
        attempt_started: this update began a new attempt (or entered L4).
    """

    level: Level
    attempt: int
    attempt_started: bool


class EscalationLadder:
    """Bounded escalation. Owned by the fast-loop thread."""

    def __init__(self, cfg: LadderConfig, t0_us: int) -> None:
        self._cfg = cfg
        self._budget = (0, cfg.n1, cfg.n2, cfg.n3)
        self._duration = (0, cfg.t1_us, cfg.t2_us, cfg.t3_us)
        self.level = Level.L0
        self.attempt = 0
        self._t_progress = as_timestamp_us(t0_us, "t0_us")
        self._t_mark = self._t_progress

    @property
    def config(self) -> LadderConfig:
        return self._cfg

    @property
    def t_progress_us(self) -> int:
        """Time of the last progress event, or of the ladder's start before one [us]: the
        instant ``T_det`` and with it ``T_esc`` are counted from (Proposition 10)."""
        return self._t_progress

    def _terminal(self) -> bool:
        return int(self.level) == int(Level.L4)

    def _enter(self, level: int, t_start_us: int) -> None:
        while level < Level.L4 and self._budget[level] == 0:
            level += 1
        self.level = Level(level)
        self.attempt = 1 if level < Level.L4 else 0
        self._t_mark = t_start_us

    def update(
        self, now_us: int, *, progress: bool = False, at_least: Level | None = None
    ) -> LadderStatus:
        """Advance the ladder to time ``now_us``.

        Args:
            now_us: current time [us].
            progress: a progress event occurred; counters reset and the ladder returns to L0.
            at_least: escalate at once to this level if below it (a hard interrupt cause).
                Jumps only move upward, so they cannot lengthen the time to L4.
        """
        if self.level is Level.L4:
            return LadderStatus(Level.L4, 0, False)
        if progress:
            self.level, self.attempt = Level.L0, 0
            self._t_progress = self._t_mark = now_us
            return LadderStatus(Level.L0, 0, False)
        started = False
        # First bring the ladder to ``now`` at nominal attempt times, then apply the jump, so
        # that a jump can only move the entry into a level earlier, never later.
        while not self._terminal():
            if self.level is Level.L0:
                if now_us - self._t_progress < self._cfg.t_det_us:
                    break
                self._enter(Level.L1, self._t_progress + self._cfg.t_det_us)
            else:
                duration = self._duration[self.level]
                if now_us - self._t_mark < duration:
                    break
                if self.attempt < self._budget[self.level]:
                    self.attempt += 1
                    self._t_mark += duration
                else:
                    self._enter(self.level + 1, self._t_mark + duration)
            started = True
        if at_least is not None and not self._terminal() and self.level < at_least:
            self._enter(int(at_least), now_us)
            started = True
        return LadderStatus(self.level, self.attempt, started)


class StopLine:
    """Hyperdirect stop line: reduce-only speed factors from several sources (A2).

    Each source has its own single-writer slot, so any thread may be a source without a lock.
    A request carries an expiry time so that a dead source cannot hold the vehicle forever.
    """

    def __init__(self, sources: Sequence[str], *, enforce_ownership: bool = True) -> None:
        self._slots: dict[str, LatestValue[tuple[float, int]]] = {
            name: LatestValue(
                (1.0, 0), name=f"stop line {name}", enforce_ownership=enforce_ownership
            )
            for name in sources
        }

    def request(self, source: str, scale: float, *, now_us: int, hold_us: int) -> None:
        """Ask for the speed to be scaled by ``scale`` in ``[0, 1]`` until ``now + hold``."""
        if not 0.0 <= scale <= 1.0:
            raise ValueError("the stop line only reduces motion: scale must lie in [0, 1]")
        self._slots[source].publish((float(scale), now_us + as_duration_us(hold_us, "hold_us")))

    def release(self, source: str) -> None:
        """Withdraw this source's own request."""
        self._slots[source].publish((1.0, 0))

    def scale(self, now_us: int) -> float:
        """Smallest factor among requests that have not expired."""
        factor = 1.0
        for slot in self._slots.values():
            scale, expires = slot.read()
            if now_us <= expires:
                factor = min(factor, scale)
        return factor


class RuleEngine:
    """Run-time side of consolidated recovery rules (Eq. 18): deterministic matching by
    priority, and a re-entry counter that forces escalation (check V3)."""

    def __init__(self, rules: Sequence[RecoveryRule] = ()) -> None:
        self._by_cause: dict[InterruptCause, list[RecoveryRule]] = {}
        for rule in sorted(rules, key=lambda r: (-r.priority, r.rule_id)):
            self._by_cause.setdefault(rule.cause, []).append(rule)
        self._entries: dict[str, int] = {}

    @property
    def rules(self) -> tuple[RecoveryRule, ...]:
        return tuple(rule for rules in self._by_cause.values() for rule in rules)

    def match(self, cause: InterruptCause, features: FloatArray) -> RecoveryRule | None:
        """Highest-priority rule for ``cause`` whose guard holds and may still be entered."""
        for rule in self._by_cause.get(cause, ()):
            if self._entries.get(rule.rule_id, 0) > rule.max_reentry:
                continue
            if rule.guard.n_features == features.shape[0] and rule.guard.holds(features):
                return rule
        return None

    def begin(self, rule: RecoveryRule) -> None:
        self._entries[rule.rule_id] = self._entries.get(rule.rule_id, 0) + 1

    def reset(self) -> None:
        """Forget re-entry counts (called on a progress event)."""
        self._entries.clear()


def rule_goal_packet(
    rule: RecoveryRule, base: GoalPacket, *, n_primitives: int, t_snap_us: int, z_snap: FloatArray
) -> tuple[GoalPacket, tuple[int, ...]]:
    """Turn a rule body into a local sub-plan and the primitive forced at each step.

    The sub-plan never travels on the D-bus; the basal ganglia run it and then RESUME the
    interrupted goal packet, or ESCALATE if a step exceeds its dwell timeout.
    """
    forced = tuple(step.u for step in rule.steps)
    mask = np.zeros(n_primitives, dtype=np.bool_)
    mask[list(forced)] = True
    packet = GoalPacket(
        k=base.k,
        ack=base.ack,
        t_snap_us=t_snap_us,
        z_snap=z_snap,
        c_text=base.c_text,
        z_goals=np.stack([step.z_goal.astype(base.z_goals.dtype) for step in rule.steps]),
        preconditions=tuple(step.precondition for step in rule.steps),
        mask=mask,
        dwell_timeouts_us=np.array([step.dwell_timeout_us for step in rule.steps], dtype=np.int64),
        shield_param_index=rule.shield_param_index,
        envelope=base.envelope,
        ttl_us=rule.total_timeout_us + 1,
    )
    return packet, forced
