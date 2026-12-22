# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Runners: lockstep (virtual time, Stage S0) and threaded (wall clock).

``LockstepRunner`` is Algorithm 1 executed by one thread in virtual time. Every run with the
same seeds is identical, which is what paired missions and the tests need. A decision can be
given a compute latency in ticks; the chunk then arrives that much after its capture time, so
capture-time indexing and the cross-fade are exercised as on hardware.

``ThreadedRunner`` runs the reflex tier and the fast tier on two threads against the wall
clock, and optionally the governor and background parties (plant supervisor, hippocampus
writer) on a third, slow thread. It is a functional test bed: under the GIL it gives no
timing guarantee. The pacing sleeps live here, outside the fast path, and each loop only
sleeps until its own next tick. With a :class:`~brain_vpa.contracts.timing.TimingRecorder`
each thread records its lateness, period and compute time, and the fast thread the age of
every chunk it publishes (Milestone 14, Phase A), each in histograms of its own. A thread-start
hook lets the caller place each thread (Milestone 14, phase D: CPU affinity) before its loop.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

from ..contracts.clock import ManualClock, MultiRateTicker, SystemMonotonicClock, TierSchedule
from ..contracts.timing import TimingRecorder
from ..contracts.world import Observation
from ..embodiments.quadrotor import Plant
from .fast_loop import DecisionReport, FastLoop
from .reflex_loop import ReflexLoop

__all__ = ["LockstepRunner", "RunSummary", "ThreadedRunner"]


@dataclass(slots=True)
class RunSummary:
    """Counters of a run."""

    ticks: int = 0
    decisions: int = 0
    interrupts: int = 0
    installs: int = 0
    milestone_advances: int = 0
    holds: int = 0
    shield_interventions: int = 0
    max_level: int = 0
    complete: bool = False
    terminal: bool = False
    reports: list[DecisionReport] = field(default_factory=list)

    def absorb(self, report: DecisionReport, *, keep: bool) -> None:
        self.decisions += 1
        self.interrupts += int(report.raised is not None)
        self.installs += int(report.installed)
        self.milestone_advances += int(report.advanced)
        self.max_level = max(self.max_level, int(report.level))
        self.complete, self.terminal = report.complete, report.terminal
        if keep:
            self.reports.append(report)


class LockstepRunner:
    """Deterministic single-thread scheduler over the three tiers.

    Args:
        schedule: tier schedule.
        clock: virtual clock shared by every module.
        plant: vehicle or simulator.
        reflex, fast: the two fast tiers.
        governor: called on governor ticks with ``(tick, now_us)`` (Algorithm 1, lines 20-22).
        background: called on every tick with ``now_us``; stands in for the asynchronous
            parties (cortex link, hippocampus writer), which never block the tiers above.
        decision_divider: returns the governor's current divider of the decision rate.
        latency_ticks: compute latency of a decision in ticks.
    """

    def __init__(
        self,
        *,
        schedule: TierSchedule,
        clock: ManualClock,
        plant: Plant,
        reflex: ReflexLoop,
        fast: FastLoop,
        governor: Callable[[int, int], None] | None = None,
        background: Callable[[int], None] | None = None,
        decision_divider: Callable[[], int] | None = None,
        latency_ticks: int = 0,
    ) -> None:
        if latency_ticks < 0:
            raise ValueError("latency_ticks must be >= 0")
        self._schedule = schedule
        self._clock = clock
        self._plant = plant
        self._reflex = reflex
        self._fast = fast
        self._governor = governor
        self._background = background
        self._divider = decision_divider
        self._latency = latency_ticks
        self._ticker = MultiRateTicker(schedule, t0_us=clock.now_us())
        self._pending: deque[tuple[int, int, Observation]] = deque()
        self.summary = RunSummary()

    def step(self, *, keep_reports: bool = False) -> DecisionReport | None:
        """Run one brainstem tick and whatever slower work falls on it."""
        event = self._ticker.step()
        now = self._clock.set(event.t_nominal_us)
        out = self._reflex.tick(now)
        self.summary.ticks += 1
        self.summary.holds += int(out.hold)
        self.summary.shield_interventions += int(out.intervened)
        divider = 1 if self._divider is None else max(1, self._divider())
        if event.is_decision and event.decision_index % divider == 0:
            self._pending.append((event.n + self._latency, event.n, self._plant.observe(now)))
        report: DecisionReport | None = None
        while self._pending and self._pending[0][0] <= event.n:
            _, capture_tick, obs = self._pending.popleft()
            report = self._fast.decide(capture_tick, now, obs)
            self.summary.absorb(report, keep=keep_reports)
        if event.is_governor and self._governor is not None:
            self._governor(event.n, now)
        if self._background is not None:
            self._background(now)
        self._plant.step(self._schedule.delta_b_us)
        return report

    def run(self, n_ticks: int, *, keep_reports: bool = False) -> RunSummary:
        for _ in range(n_ticks):
            self.step(keep_reports=keep_reports)
        return self.summary


class ThreadedRunner:
    """Reflex and fast tiers on separate threads against the wall clock.

    A decision needs a new observation (Algorithm 1, line 6): the fast thread decides only on an
    observation captured later than the last one it decided on, and after a start at time 0 (a
    camera source's capture time before its first frame). A period without one is a missed
    decision (``missed_decisions``, Eq. (36)), and so is a period the fast thread skipped
    because its previous decision ran past it (``skipped_periods``, counted in both; Milestone
    14, phase C); the executor plays on the chunk it has. ``max_missed_run`` is the longest run
    of consecutive missed decisions, which Eq. (36) bounds by ``n_miss``.

    A chunk arrives on the X-bus when the fast thread publishes it
    (:meth:`~brain_vpa.runtime.fast_loop.FastLoop.stamp_arrivals`), so its age includes the
    decision's compute (Milestone 14, phase D). ``skipped_ticks`` counts the reflex ticks the
    reflex thread passed over because it woke too late for them (its ticker emits the newest
    tick due): a stall of the reflex thread shows there and in ``reflex.period_us``, never in
    ``reflex.lateness_us``, which is measured from the newest tick and stays below one period.

    Args:
        schedule, clock, plant, reflex, fast: as for :class:`LockstepRunner`.
        governor: called on governor ticks with ``(tick, now_us)`` on the slow thread.
        background: called every ``background_period_us`` with ``now_us`` on the slow thread.
        background_period_us: period of the slow thread (default: the decision period).
        timing: where the threads record their timing (``reflex.*``, ``decision.*``,
            ``chunk.age_us``, ``slow.*``); None records nothing beyond the counters.
        on_thread_start: called by each thread before its loop with its name (``"reflex"``,
            ``"fast"``, ``"slow"``); an exception there stops the run like one in the loop.
    """

    def __init__(
        self,
        *,
        schedule: TierSchedule,
        clock: SystemMonotonicClock,
        plant: Plant,
        reflex: ReflexLoop,
        fast: FastLoop,
        governor: Callable[[int, int], None] | None = None,
        background: Callable[[int], None] | None = None,
        background_period_us: int | None = None,
        timing: TimingRecorder | None = None,
        on_thread_start: Callable[[str], None] | None = None,
    ) -> None:
        period = schedule.t_d_us if background_period_us is None else background_period_us
        if period <= 0:
            raise ValueError("background_period_us must be positive")
        self._schedule = schedule
        self._clock = clock
        self._plant = plant
        self._reflex = reflex
        self._fast = fast
        self._governor = governor
        self._background = background
        self._slow_period_us = period
        self.timing = timing
        self._on_thread_start = on_thread_start
        self._stop = threading.Event()
        #: Set once the reflex thread has stopped writing (whoever takes the actuator next may
        #: start then, before the other tiers have wound down).
        self.reflex_stopped = threading.Event()
        self._errors: list[BaseException] = []
        self.reflex_ticks = 0
        self.skipped_ticks = 0
        self.decisions = 0
        self.missed_decisions = 0
        self.skipped_periods = 0
        self.max_missed_run = 0
        self.governor_steps = 0
        self.slow_ticks = 0
        self.max_reflex_lateness_us = 0

    def _started(self, name: str) -> None:
        if self._on_thread_start is not None:
            self._on_thread_start(name)

    def _sleep_until(self, deadline_us: int) -> None:
        remaining = deadline_us - self._clock.now_us()
        if remaining > 0:
            time.sleep(remaining / 1e6)

    def _reflex_thread(self, t0_us: int) -> None:
        ticker = MultiRateTicker(self._schedule, t0_us=t0_us)
        timing = self.timing
        if timing is not None:
            late = timing.histogram("reflex.lateness_us")
            period = timing.histogram("reflex.period_us")
            compute = timing.histogram("reflex.compute_us")
        last: int | None = None
        try:
            self._started("reflex")
            while not self._stop.is_set():
                self._sleep_until(ticker.next_deadline_us())
                event = ticker.advance_to(self._clock.now_us())
                if event is None:
                    continue
                now = self._clock.now_us()
                self._reflex.tick(now)
                self._plant.step((1 + event.skipped) * self._schedule.delta_b_us)
                self.reflex_ticks += 1
                self.skipped_ticks += event.skipped
                lateness = ticker.lateness_us(now)
                self.max_reflex_lateness_us = max(self.max_reflex_lateness_us, lateness)
                if timing is not None:
                    late.record(lateness)
                    compute.record(self._clock.now_us() - now)
                    if last is not None:
                        period.record(now - last)
                last = now
        except BaseException as exc:
            self._errors.append(exc)
            self._stop.set()
        finally:
            self.reflex_stopped.set()

    def _fast_thread(self, t0_us: int) -> None:
        period = self._schedule.t_d_us
        index = 0
        timing = self.timing
        if timing is not None:
            late = timing.histogram("decision.lateness_us")
            spacing = timing.histogram("decision.period_us")
            compute = timing.histogram("decision.compute_us")
            age = timing.histogram("decision.observation_age_us")
            self._fast.record_chunk_ages(timing.histogram("chunk.age_us"))
        self._fast.stamp_arrivals(self._clock.now_us)  # a chunk arrives when it is published
        last: int | None = None
        captured = 0  # capture time of the last observation decided on
        run = 0  # consecutive missed decisions
        try:
            self._started("fast")
            while not self._stop.is_set():
                self._sleep_until(t0_us + index * period)
                now = self._clock.now_us()
                due = t0_us + index * period
                caught_up = max(index, (now - t0_us) // period)
                run += caught_up - index  # periods that passed without a decision
                self.missed_decisions += caught_up - index
                self.skipped_periods += caught_up - index
                index = caught_up
                observation = self._plant.observe(now)
                index += 1
                if observation.t_cap_us <= captured:
                    self.missed_decisions += 1
                    run += 1
                    self.max_missed_run = max(self.max_missed_run, run)
                    continue
                self.max_missed_run = max(self.max_missed_run, run)
                run = 0
                captured = observation.t_cap_us
                self._fast.decide((index - 1) * self._schedule.n_d, now, observation)
                self.decisions += 1
                if timing is not None:
                    late.record(now - due)
                    compute.record(self._clock.now_us() - now)
                    age.record(max(now - observation.t_cap_us, 0))
                    if last is not None:
                        spacing.record(now - last)
                last = now
        except BaseException as exc:
            self._errors.append(exc)
            self._stop.set()

    def _slow_thread(self, t0_us: int) -> None:
        period, t_g = self._slow_period_us, self._schedule.t_g_us
        next_governor, index = t0_us, 0
        timing = self.timing
        compute = None if timing is None else timing.histogram("slow.compute_us")
        try:
            self._started("slow")
            while not self._stop.is_set():
                self._sleep_until(t0_us + index * period)
                now = self._clock.now_us()
                index = max(index + 1, (now - t0_us) // period + 1)
                if self._governor is not None and now >= next_governor:
                    self._governor((now - t0_us) // self._schedule.delta_b_us, now)
                    self.governor_steps += 1
                    next_governor += t_g * max(1, (now - next_governor) // t_g + 1)
                if self._background is not None:
                    self._background(now)
                self.slow_ticks += 1
                if compute is not None:
                    compute.record(self._clock.now_us() - now)
        except BaseException as exc:
            self._errors.append(exc)
            self._stop.set()

    def stop(self) -> None:
        """Ask a running :meth:`run` to return early (callable from any thread)."""
        self._stop.set()

    def run(self, duration_s: float) -> None:
        """Run the tiers for ``duration_s`` seconds, then stop and re-raise any error.

        A runner runs once: the tiers claim their endpoints for the threads started here.
        """
        if self._stop.is_set():
            raise RuntimeError("this runner has already run; build a new stack to run again")
        t0_us = self._clock.now_us() + 10_000
        threads = [
            threading.Thread(target=self._reflex_thread, args=(t0_us,), name="reflex", daemon=True),
            threading.Thread(target=self._fast_thread, args=(t0_us,), name="fast", daemon=True),
        ]
        if self._governor is not None or self._background is not None:
            threads.append(
                threading.Thread(target=self._slow_thread, args=(t0_us,), name="slow", daemon=True)
            )
        for thread in threads:
            thread.start()
        self._stop.wait(duration_s)
        self._stop.set()
        for thread in threads:
            thread.join(timeout=5.0)
        if self._errors:
            raise self._errors[0]
