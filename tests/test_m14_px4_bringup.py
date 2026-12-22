# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 14, Phase A: the PX4 link against a PX4 that behaves like a real one at start-up.

Arming waits through ``TEMPORARILY_REJECTED`` for PX4 to be ready, PX4's ``STATUSTEXT`` reaches
the link's status, PX4's clock is mapped onto ours from ``ODOMETRY`` timestamps and checked by
``TIMESYNC``, and the run-time histograms that the timing report is built from. Every test is
seeded and has a negative control. No PX4 binary: :class:`FakePx4Vehicle` in virtual time.
"""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from brain_vpa.contracts import InterfaceSpec
from brain_vpa.contracts.clock import ManualClock
from brain_vpa.contracts.timing import DurationHistogram, TimingRecorder
from brain_vpa.embodiments.px4.clock import ClockEstimate, ClockMap, TimesyncTracker
from brain_vpa.embodiments.px4.config import Px4LinkConfig, Px4SitlConfig
from brain_vpa.embodiments.px4.fake import FakePx4Config, LoopbackPx4Plant
from brain_vpa.embodiments.px4.mavlink import (
    Command,
    MavlinkCodec,
    Odometry,
    Severity,
    StatusText,
)
from brain_vpa.embodiments.px4.ports import LinkState
from brain_vpa.verification.source_scan import blocking_constructs, fast_path_files, scan_fast_path


def _cfg(**link: Any) -> Px4SitlConfig:
    """Short bring-up (0.2 s prestream, 0.8 m takeoff), as in the adapter tests."""
    fields: dict[str, Any] = {"prestream_us": 200_000, "takeoff_altitude_m": 0.8}
    fields.update(link)
    return Px4SitlConfig(link=Px4LinkConfig(**fields))


def _plant(
    spec: InterfaceSpec, cfg: Px4SitlConfig | None = None, **vehicle: Any
) -> tuple[LoopbackPx4Plant, ManualClock]:
    clock = ManualClock()
    plant = LoopbackPx4Plant.create(
        spec, cfg or _cfg(), vehicle=FakePx4Config(**vehicle), t0_us=clock.now_us()
    )
    return plant, clock


def _connected(plant: LoopbackPx4Plant, clock: ManualClock) -> None:
    assert plant.run_until(lambda: plant.link.state is LinkState.CONNECTED, 2_000_000, clock)


#: What PX4 v1.17 says when it refuses to arm, as the link quotes it: the failed check, then
#: the refusal (the fake sends PX4's texts; ``not_ready_text`` is the check).
_NOT_READY_SAID = (
    "PX4: Preflight Fail: ekf2 not ready / Arming denied: Resolve system health failures first"
)


def _arming(plant: LoopbackPx4Plant) -> list[Any]:
    return [m for _, m in plant.vehicle.commands if m.command == Command.COMPONENT_ARM_DISARM]


# ===========================================================================
# Bring-up: arming waits for PX4 to be ready
# ===========================================================================
def test_arming_waits_through_temporary_rejections_until_px4_is_ready(spec: InterfaceSpec) -> None:
    # Ready 8 s after boot: beyond the 11 unanswered attempts over 5.5 s of the old policy.
    plant, clock = _plant(spec, ready_after_us=8_000_000)
    _connected(plant, clock)
    plant.adapter.engage()
    reasons: list[str] = []

    def armed_or_failed() -> bool:
        reasons.append(plant.link.reason)
        return plant.link.state in (LinkState.ACTIVE, LinkState.FAILED)

    assert plant.run_until(armed_or_failed, 20_000_000, clock)
    assert plant.link.state is LinkState.ACTIVE, plant.link.reason
    arming = _arming(plant)
    assert len(arming) > 11  # more commands than the unanswered-retry limit allows
    # Each answered rejection starts a new command: confirmation 0, not a retransmission.
    assert all(m.confirmation == 0 for m in arming)
    armed_at = next(t for t, m in plant.vehicle.commands if m is arming[-1])
    assert armed_at >= 8_000_000
    waiting = [r for r in reasons if r.startswith("waiting for PX4 to be ready to arm")]
    assert waiting and waiting[-1].endswith(_NOT_READY_SAID)
    status = plant.adapter.status
    assert status.state is LinkState.ACTIVE
    assert status.px4_text == "CRITICAL: Arming denied: Resolve system health failures first"


def test_a_px4_that_never_gets_ready_fails_after_the_ready_timeout(spec: InterfaceSpec) -> None:
    # Negative control of the wait: it is bounded by ready_timeout_us.
    plant, clock = _plant(spec, _cfg(ready_timeout_us=3_000_000), ready_after_us=60_000_000)
    _connected(plant, clock)
    plant.adapter.engage()
    assert plant.run_until(lambda: plant.link.state is LinkState.FAILED, 10_000_000, clock)
    reason = plant.link.reason
    assert reason.startswith("PX4 refused to arm (result TEMPORARILY_REJECTED for 3.")
    assert reason.endswith("; " + _NOT_READY_SAID)
    assert not plant.vehicle.armed
    count = len(plant.vehicle.setpoints)
    plant.advance_to(plant.now_us + 1_000_000, clock)
    assert len(plant.vehicle.setpoints) == count  # FAILED stops streaming


def test_px4s_data_link_check_needs_a_ground_station_heartbeat(spec: InterfaceSpec) -> None:
    # PX4's x500 SITL airframe sets NAV_DLL_ACT 2: arming needs a GCS heartbeat, and PX4 sends
    # STATUSTEXT only to a link with one. The link's heartbeat is a GCS's by default.
    plant, clock = _plant(spec, nav_dll_act=2)
    _connected(plant, clock)
    plant.adapter.engage()
    assert plant.run_until(lambda: plant.link.state is LinkState.ACTIVE, 10_000_000, clock)
    assert plant.vehicle.gcs_connected(plant.now_us) and len(_arming(plant)) == 1
    # Negative control, as found on PX4 v1.17: an onboard controller's heartbeat is refused
    # until the ready timeout, and PX4 never says why.
    cfg = _cfg(heartbeat_type="onboard_controller", ready_timeout_us=3_000_000)
    plant, clock = _plant(spec, cfg, nav_dll_act=2)
    _connected(plant, clock)
    plant.adapter.engage()
    assert plant.run_until(lambda: plant.link.state is LinkState.FAILED, 10_000_000, clock)
    assert plant.link.reason.startswith("PX4 refused to arm (result TEMPORARILY_REJECTED for 3.")
    assert "PX4:" not in plant.link.reason and not plant.link.px4_messages
    assert plant.vehicle.texts_sent == [] and len(_arming(plant)) > 5
    with pytest.raises(ValueError, match="heartbeat_type"):
        Px4LinkConfig(heartbeat_type="companion")


def test_a_refusal_still_ends_the_bring_up_at_once(spec: InterfaceSpec) -> None:
    # Negative control: DENIED is not "not yet", whatever the ready timeout.
    plant, clock = _plant(spec, _cfg(ready_timeout_us=60_000_000))
    plant.vehicle.deny_arming = True
    _connected(plant, clock)
    plant.adapter.engage()
    start = plant.now_us
    assert plant.run_until(lambda: plant.link.state is LinkState.FAILED, 5_000_000, clock)
    assert plant.now_us - start < 2_000_000
    assert plant.link.reason == "PX4 refused to arm (result DENIED)"
    assert len(_arming(plant)) == 1
    with pytest.raises(ValueError, match="ready_timeout_us"):
        Px4LinkConfig(ready_timeout_us=100_000)
    with pytest.raises(ValueError, match="timesync_period_us"):
        Px4LinkConfig(timesync_period_us=-1)


def test_the_hold_before_the_runtimes_first_command_is_not_a_stall(spec: InterfaceSpec) -> None:
    # Commands every 10 ms from 0.3 s after ACTIVE, then silence: hold, forward, stall.
    plant, clock = _plant(spec)
    _connected(plant, clock)
    plant.adapter.engage()
    assert plant.run_until(lambda: plant.link.state is LinkState.ACTIVE, 10_000_000, clock)
    active_us = plant.now_us
    assert plant.run_until(lambda: plant.adapter.status.override.name == "HOVER", 50_000, clock)
    assert plant.adapter.status.override_reason == "waiting for the runtime's first command"
    plant.advance_to(active_us + 300_000, clock)
    end = plant.now_us + 500_000
    while plant.now_us < end:
        plant.write(np.array([0.3, 0.0, 0.0, 0.0]), plant.now_us)
        plant.advance_to(plant.now_us + 10_000, clock)
    assert plant.adapter.status.override.name == "NONE"
    assert plant.run_until(lambda: plant.adapter.status.override.name == "HOVER", 200_000, clock)
    assert plant.adapter.status.override_reason == "runtime commands stale"  # control
    # A runtime that never starts: the landing says so.
    plant, clock = _plant(spec)
    _connected(plant, clock)
    plant.adapter.engage()
    assert plant.run_until(lambda: plant.link.state is LinkState.ACTIVE, 10_000_000, clock)
    assert plant.run_until(lambda: plant.link.state is LinkState.LANDING, 5_200_000, clock)
    assert plant.link.reason.startswith("no runtime command for 5.0")


def test_statustext_reaches_the_status_and_chunks_are_joined(spec: InterfaceSpec) -> None:
    # As PX4 v1.17 sends them (streams/STATUSTEXT.hpp): one id per text, starting at 0; a text
    # of exactly 50 characters is one chunk with no terminator; a tab marks an event's text.
    plant, clock = _plant(spec)
    _connected(plant, clock)
    px4 = MavlinkCodec(1, 1)  # the fake's ids: the link's target
    other = MavlinkCodec(42, 1)
    link = plant.link
    now = plant.now_us

    def send(severity: Severity, text: str, ident: int, codec: MavlinkCodec = px4) -> None:
        for seq, start in enumerate(range(0, len(text), 50)):
            chunk = StatusText(int(severity), text[start : start + 50], ident, seq)
            link.receive(codec.encode(chunk), now)

    count = len(link.px4_messages)
    send(Severity.INFO, "Ready for takeoff!", 0)
    assert link.px4_messages[-1][1:] == (int(Severity.INFO), "Ready for takeoff!")
    assert plant.adapter.status.px4_text == ""  # INFO is logged, not raised
    fifty = "Preflight Fail: horizontal velocity unstable, wait"
    assert len(fifty) == 50
    send(Severity.WARNING, fifty, 1)  # one chunk, logged at once
    assert link.px4_messages[-1][2] == fifty
    refusal = "Arming denied: Resolve system health failures first\t"
    send(Severity.CRITICAL, refusal, 2)  # 52 characters: two chunks, joined, tab dropped
    assert link.px4_messages[-1][2] == refusal.rstrip()
    assert len(link.px4_messages) == count + 3  # the continuation extended its first chunk
    plant.advance_to(plant.now_us + 20_000, clock)
    assert plant.adapter.status.px4_text == f"CRITICAL: {refusal.rstrip()}"
    spaced = "Preflight Fail: horizontal position is not stable yet, wait for GPS"
    assert spaced[49] == " "  # a chunk that ends in a space must not run two words together
    send(Severity.WARNING, spaced, 3)
    assert link.px4_messages[-1][2] == spaced and len(link.px4_messages) == count + 4
    # Negative controls: a next text is not a continuation (its seq is 0), and another
    # system's text is not PX4's.
    send(Severity.WARNING, "ing", 4)
    assert link.px4_messages[-1][2] == "ing" and len(link.px4_messages) == count + 5
    foreign = link.foreign_messages
    send(Severity.CRITICAL, "not PX4", 5, other)
    assert link.foreign_messages == foreign + 1 and link.px4_messages[-1][2] == "ing"


# ===========================================================================
# PX4's clock
# ===========================================================================
def _pairs(seed: int, *, held: bool) -> tuple[np.ndarray, np.ndarray]:
    """PX4 at 0.8 of our clock, a sample every 10 ms of ours, 300 us minimum delay plus
    exponential jitter; ``held``: 5 % of the samples 20-80 ms late as well."""
    rng = np.random.default_rng(seed)
    local = 5_000_000 + np.arange(0, 20_000_000, 10_000)
    px4 = 123_456_789 + np.round(0.8 * (local - 5_000_000)).astype(np.int64)
    delay = 300 + rng.exponential(400.0, local.size)
    late = rng.random(local.size) < 0.05
    extra = rng.uniform(20_000, 80_000, local.size)
    if held:
        delay = delay + np.where(late, extra, 0.0)
    return px4, (local + np.round(delay)).astype(np.int64)


def test_clock_map_recovers_rate_and_minimum_delay_and_ignores_late_packets() -> None:
    def earliest(px4: np.ndarray) -> np.ndarray:  # sent at 5 s + (px4 - p0) / 0.8, plus 300 us
        return 5_000_000 + (px4 - 123_456_789) / 0.8 + 300

    fits = {}
    for held in (False, True):
        px4, rx = _pairs(140, held=held)
        clock = ClockMap(window_us=8_000_000)
        for k, (a, b) in enumerate(zip(px4.tolist(), rx.tolist(), strict=True)):
            clock.add(a, b)
            if k % 100 == 99:  # as the link does, about once a second
                clock.estimate()
        estimate = clock.estimate()
        assert estimate is not None and abs(estimate.rate - 0.8) < 1e-4
        mapped = np.array([estimate.to_local_us(int(p)) for p in px4[-200:]])
        assert np.max(np.abs(mapped - earliest(px4[-200:]))) <= 2.0
        # Every pair lies on or above the line (rounding and the stale estimate aside).
        assert clock.excess.count > 1_000 and clock.excess.min_us is not None
        assert clock.excess.min_us >= -5
        a = np.c_[np.ones(px4.size), (px4 - px4[0]).astype(np.float64)]
        coef = np.linalg.lstsq(a, (rx - rx[0]).astype(np.float64), rcond=None)[0]
        fits[held] = (mapped, rx[0] + coef[0] + coef[1] * (px4[-200:] - px4[0]))
    # The late packets do not move the map (they never touch the lower hull) ...
    assert np.max(np.abs(fits[True][0] - fits[False][0])) <= 2
    # ... while a least-squares fit follows them (negative control).
    assert np.median(fits[True][1] - fits[False][1]) > 1_000


def test_clock_map_starts_over_when_px4_restarts() -> None:
    clock = ClockMap(window_us=4_000_000)
    for k in range(400):
        clock.add(10_000_000 + 10_000 * k, 1_000 + 10_000 * k)
    assert clock.estimate() is not None and abs(clock.estimate().rate - 1.0) < 1e-9  # type: ignore[union-attr]
    clock.add(13_490_000, 4_000_000)  # 0.5 s out of order: less than the restart threshold
    assert clock.out_of_order == 1 and clock.restarts == 0
    clock.add(5_000, 5_000_000)  # PX4 time far behind: a restart
    assert clock.restarts == 1 and clock.last is None and clock.estimate() is None


def test_link_maps_px4_clock_through_jitter_and_late_packets(spec: InterfaceSpec) -> None:
    def fly(held: bool) -> tuple[Any, list[tuple[int, int]], LoopbackPx4Plant]:
        plant, clock = _plant(spec, clock_rate=0.8)
        rng_down, rng_up, rng_late = (np.random.default_rng(s) for s in (141, 142, 143))

        def down() -> int:
            late = rng_late.random() < 0.05
            extra = int(rng_late.uniform(20_000, 80_000)) if late and held else 0
            return 300 + int(rng_down.exponential(400.0)) + extra

        plant.downlink_delay = down
        plant.uplink_delay = lambda: 300 + int(rng_up.exponential(400.0))
        pairs: list[tuple[int, int]] = []
        add = plant.link.clock.add

        def record(px4_us: int, rx_us: int) -> None:
            pairs.append((px4_us, rx_us))
            add(px4_us, rx_us)

        plant.link.clock.add = record  # type: ignore[method-assign]
        _connected(plant, clock)
        plant.advance_to(plant.now_us + 12_000_000, clock)
        return plant.adapter.status, pairs, plant

    plain, pairs_plain, plant = fly(held=False)
    late, pairs_late, _ = fly(held=True)
    for status in (plain, late):
        assert status.clock is not None and abs(status.clock.rate - 0.8) < 1e-3
    # The stack time at which the fake's clock would read zero.
    boot = 10_000_000 - plant.vehicle.px4_time_us(10_000_000) / 0.8
    # Telemetry is sent on the 1 ms grid of the loopback and arrives on it: the earliest
    # arrival of a sample stamped p is at most one grid step after it was sent.
    for p in (2_000_000, 6_000_000):
        sent = boot + p / 0.8
        assert 0 < plain.clock.to_local_us(p) - sent <= 1_000 + 2  # type: ignore[union-attr]
        assert abs(late.clock.to_local_us(p) - plain.clock.to_local_us(p)) <= 50  # type: ignore[union-attr]

    # Negative control: a least-squares line through the same pairs moves with the late ones.
    def lstsq_at(pairs: list[tuple[int, int]], p: int) -> float:
        x = np.array([a for a, _ in pairs], dtype=np.float64)
        y = np.array([b for _, b in pairs], dtype=np.float64)
        coef = np.polyfit(x - x[0], y - y[0], 1)
        return float(y[0] + np.polyval(coef, p - x[0]))

    assert lstsq_at(pairs_late, 6_000_000) - lstsq_at(pairs_plain, 6_000_000) > 1_000
    # TIMESYNC: round trips are both delays on the 1 ms grid; the map check lies between
    # minus one grid step and the round trip (the fake answers at once).
    ts = plain.timesync
    assert ts is not None and ts.replies >= 10 and ts.rtt_p50_us is not None
    assert 1_000 <= ts.rtt_p50_us <= 10_000
    assert ts.map_check_n >= 5 and ts.map_check_p50_us is not None
    assert -1_000 <= ts.map_check_min_us <= ts.map_check_p50_us  # type: ignore[operator]
    assert ts.map_check_p50_us <= ts.map_check_max_us <= ts.rtt_p50_us  # type: ignore[operator]
    # ODOMETRY at the requested 100 Hz, none missing.
    link = plant.link
    assert link.interval_outcome == "accepted" and link.odometry_missing == 0
    gaps = link.odometry_interarrival.snapshot()
    assert gaps.count > 500 and gaps.percentile_us(0.5) is not None


def test_missing_odometry_is_counted_by_px4_timestamps(spec: InterfaceSpec) -> None:
    plant, clock = _plant(spec)
    _connected(plant, clock)
    plant.advance_to(plant.now_us + 2_000_000, clock)
    assert plant.link.odometry_missing == 0
    plant.drop_downlink = True  # 55 ms without telemetry: 5 samples at 100 Hz
    plant.advance_to(plant.now_us + 55_000, clock)
    plant.drop_downlink = False
    plant.advance_to(plant.now_us + 200_000, clock)
    assert plant.link.odometry_missing == 5


def test_px4s_stamp_grid_is_not_counted_as_missing_odometry(spec: InterfaceSpec) -> None:
    # PX4 v1.17 under SIH, measured: ODOMETRY requested every 10 ms arrives with stamps 8 or
    # 16 ms apart on its 4 ms step (8, 8, 8, 16: 10 ms on average); then 3 datagrams are lost.
    plant, clock = _plant(spec)
    _connected(plant, clock)
    plant.advance_to(plant.now_us + 1_500_000, clock)  # the interval is accepted and settled
    plant.drop_downlink = True  # only the samples below reach the link
    link, codec = plant.link, MavlinkCodec(1, 1)
    window = link.clock.estimate()
    assert window is not None and link.odometry_missing == 0
    stamp, rx, sent = window.last_px4_us, plant.now_us, []  # continue after the fake's samples
    for i in range(400):
        stamp += 16_000 if i % 4 == 3 else 8_000
        rx += 10_000
        if i in (200, 201, 202):
            continue  # lost
        message = Odometry(
            stamp, 1, 8, (0.0, 0.0, -1.0), (1.0, 0.0, 0.0, 0.0), (0.0,) * 3, (0.0,) * 3
        )
        link.receive(codec.encode(message), rx)
        sent.append(stamp)
    assert link.odometry_missing == 3
    gaps = link.odometry_px4_gap.snapshot()
    p50 = gaps.percentile_us(0.5)
    assert gaps.max_us == 40_000 and p50 is not None and 8_000 <= p50 < 8_300  # loss: 8+8+8+16
    # Negative control: the per-gap rule (a gap of at least 1.5 intervals hides samples)
    # counts PX4's grid as losses.
    per_gap = sum((2 * g + 10_000) // 20_000 - 1 for g in np.diff(sent) if 2 * g >= 30_000)
    assert per_gap > 90


def test_link_answers_px4s_timesync_requests(spec: InterfaceSpec) -> None:
    plant, clock = _plant(spec, clock_rate=0.8)
    _connected(plant, clock)
    plant.advance_to(plant.now_us + 500_000, clock)
    vehicle = plant.vehicle
    asked_at = plant.now_us
    vehicle.request_timesync(asked_at)
    plant.advance_to(plant.now_us + 5_000, clock)
    assert len(vehicle.timesync_answers) == 1
    _, tc1_ns, ts1_ns = vehicle.timesync_answers[0]
    assert ts1_ns == vehicle.px4_time_us(asked_at) * 1000  # PX4's own stamp, echoed
    assert asked_at <= tc1_ns // 1000 <= asked_at + 3_000  # our clock, at the next poll
    # Our own requests: answered by PX4 with PX4's time; a stray reply matches nothing.
    tracker = TimesyncTracker(max_pending=2)
    first = tracker.request(1_000)
    tracker.request(2_000)
    tracker.request(3_000)  # the oldest (first) is dropped
    assert not tracker.reply(99, first, 4_000) and tracker.unmatched == 1
    assert tracker.reply(5_000_000, 3_000 * 1000, 4_000) and tracker.rtt.max_us == 1_000
    # The map check uses replies inside the map's window only (control: one inside counts).
    window = ClockEstimate(
        pairs=10, span_us=2_000_000, rate=1.0, ref_px4_us=21_000_000, ref_local_us=1_000_000,
        first_px4_us=20_000_000, last_px4_us=22_000_000,
    )  # fmt: skip
    assert tracker.estimate(window).map_check_n == 0  # PX4 time 5 ms: before the window
    sent = tracker.request(1_500_000)
    assert tracker.reply(21_499_000 * 1000, sent, 1_500_200)
    check = tracker.estimate(window)
    assert check.map_check_n == 1 and check.map_check_p50_us == (1_000_000 + 499_000) - 1_500_100


# ===========================================================================
# Timing histograms
# ===========================================================================
def test_histogram_percentiles_bounds_and_ownership() -> None:
    h = DurationHistogram("decision.compute_us")
    for value in (5, 7, 7, 63, 64, 100, 1_000, 20_000):
        h.record(value)
    snap = h.snapshot()
    assert snap.count == 8 and snap.min_us == 5 and snap.max_us == 20_000
    assert snap.percentile_us(0.0) == 5 and snap.percentile_us(0.5) == 63  # exact below 64 us
    p99 = snap.percentile_us(0.99)
    assert p99 == 20_000  # capped at the largest value
    assert snap.percentile_us(0.75) is not None and 100 <= snap.percentile_us(0.75) <= 103  # type: ignore[operator]
    h.record(-3)
    h.record(1 << 40)
    snap = h.snapshot()
    assert snap.negative == 1 and snap.overflow == 1 and snap.percentile_us(0.0) == -3
    assert snap.summary()["n"] == 10
    with pytest.raises(TypeError, match="integer microseconds"):
        h.record(1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        snap.percentile_us(1.5)
    assert DurationHistogram("empty").snapshot().percentile_us(0.5) is None
    # Relative bin width at most 1/32: a percentile is within one bin of the truth.
    rng = np.random.default_rng(144)
    values = rng.integers(0, 2_000_000, 5_000)
    g = DurationHistogram("random")
    for v in values.tolist():
        g.record(v)
    for q in (0.5, 0.95, 0.99):
        true = int(np.sort(values)[math.ceil(q * values.size) - 1])
        got = g.snapshot().percentile_us(q)
        assert got is not None and true <= got <= true + true / 32 + 1
    # One writer per histogram: a second thread gets an error, not a shared writer.
    recorder = TimingRecorder()
    recorder.histogram("reflex.lateness_us").record(12)
    errors: list[str] = []

    def other() -> None:
        try:
            recorder.histogram("reflex.lateness_us")
        except RuntimeError as exc:
            errors.append(str(exc))
        recorder.histogram("fast.compute_us").record(4)

    worker = threading.Thread(target=other)
    worker.start()
    worker.join()
    assert errors and "another thread" in errors[0]
    assert recorder.names == ("fast.compute_us", "reflex.lateness_us")
    assert recorder.report()["reflex.lateness_us"]["max_us"] == 12
    recorder.release("fast.compute_us")
    assert recorder.adopt("fast.compute_us").count == 1  # handed over to this thread
    # Negative control: without ownership checks the second thread would share the writer.
    loose = TimingRecorder(enforce_ownership=False)
    loose.histogram("x")
    shared: list[DurationHistogram] = []
    thread = threading.Thread(target=lambda: shared.append(loose.histogram("x")))
    thread.start()
    thread.join()
    assert shared and shared[0] is loose.histogram("x")


def test_timing_and_clock_modules_are_on_the_scanned_fast_path() -> None:
    assert scan_fast_path() == {}
    names = {p.as_posix() for p in fast_path_files()}
    assert any(n.endswith("brain_vpa/contracts/timing.py") for n in names)
    assert any(n.endswith("brain_vpa/embodiments/px4/clock.py") for n in names)
    # Negative control: the scan does flag a lock where one would appear.
    assert "threading.Lock" in blocking_constructs("import threading\nlock = threading.Lock()\n")


# ===========================================================================
# brain-vpa-sitl: stall test, step response, timing report (against the fake over UDP)
# ===========================================================================
def _sitl_yaml(tmp_path: Path, extra: str = "") -> Path:
    path = tmp_path / "sitl.yaml"
    path.write_text(
        "link:\n  prestream_us: 200000\n  takeoff_altitude_m: 0.8\n" + extra, encoding="utf-8"
    )
    return path


def test_stalled_runtime_hovers_then_lands_and_the_timing_report_is_written(
    tmp_path: Path,
) -> None:
    from brain_vpa.app.run_px4_sitl import main

    sitl = _sitl_yaml(tmp_path, "safety:\n  command_loss_land_us: 1500000\n")
    out, timing = tmp_path / "run.json", tmp_path / "timing.json"
    live = tmp_path / "transitions.jsonl"
    code = main(
        ["--fake", "--engage", "--tiny", "--duration", "30", "--stall-runtime-after", "1.0",
         "--sitl-config", str(sitl), "--json", str(out), "--timing-report", str(timing),
         "--transitions-log", str(live)]
    )  # fmt: skip
    result = json.loads(out.read_text("utf-8"))
    assert code == 0, result
    lines = live.read_text("utf-8").splitlines()
    assert [json.loads(line) for line in lines] == result["transitions"]  # written as they came
    assert result["link"]["state"] == "landed" and "runtime stalled after" in result["notes"][0]
    steps = [(t["state"], t["override"]) for t in result["transitions"]]
    active = steps.index(("active", "NONE"))
    hover = steps.index(("active", "HOVER"), active)
    landing = next(i for i, s in enumerate(steps) if s[0] == "landing")
    assert active < hover < landing and steps[-1][0] == "landed"
    reasons = [t["reason"] for t in result["transitions"]]
    assert reasons[hover] == "runtime commands stale"
    assert reasons[landing].startswith("runtime commands lost for")
    # The landing came from the link's own fallback, not from the launcher (control below).
    assert all("operator requested" not in r for r in reasons)
    report = json.loads(timing.read_text("utf-8"))
    runtime = report["runtime"]
    for name in ("reflex.lateness_us", "reflex.period_us", "decision.compute_us", "chunk.age_us"):
        assert runtime[name]["n"] > 0, name
    assert runtime["reflex.period_us"]["p50_us"] is not None
    assert report["link"]["link.setpoint_gap_us"]["n"] > 50
    assert report["link"]["odometry.interarrival_us"]["n"] > 50
    assert report["io"]["io.loop_period_us"]["n"] > 100
    assert report["odometry"]["interval"] == "accepted"
    assert report["clock"] is not None and abs(report["clock"]["rate"] - 1.0) < 0.01
    assert report["timesync"]["replies"] >= 1
    assert result["link"]["clock"]["rate"] == report["clock"]["rate"]


def test_lost_telemetry_hovers_and_a_long_loss_lands(tmp_path: Path) -> None:
    from brain_vpa.app.run_px4_sitl import main

    def fly(window: str) -> dict[str, Any]:
        sitl = _sitl_yaml(tmp_path, "safety:\n  telemetry_loss_land_us: 1000000\n")
        out = tmp_path / f"run-{window}.json"
        code = main(
            ["--fake", "--engage", "--tiny", "--duration", "4", "--drop-telemetry", window,
             "--sitl-config", str(sitl), "--json", str(out)]
        )  # fmt: skip
        result: dict[str, Any] = json.loads(out.read_text("utf-8"))
        assert code == 0, result
        return result

    # 0.6 s: hover while telemetry is stale, then forward again (control: no landing).
    short = fly("1.0,0.6")
    steps = [(t["state"], t["override"], t["reason"]) for t in short["transitions"]]
    forwarding = steps.index(("active", "NONE", "forwarding runtime commands"))
    stale = next(i for i, t in enumerate(steps) if t[2].startswith("telemetry stale"))
    assert forwarding < stale and steps[stale][:2] == ("active", "HOVER")
    assert ("active", "NONE", "forwarding runtime commands") in steps[stale:]
    assert not any(t[2].startswith("telemetry lost") for t in steps)
    assert short["driver"]["datagrams_dropped"] > 50
    # 2 s against a 1 s limit: the link lands on its own.
    long = fly("1.0,2.0")
    reasons = [t["reason"] for t in long["transitions"]]
    assert any(r.startswith("telemetry lost for 1.0") for r in reasons)
    assert long["link"]["state"] == "landed" and "operator requested" not in long["link"]["reason"]
    with pytest.raises(SystemExit, match="S,D"):
        main(["--fake", "--drop-telemetry", "1"])


def test_step_response_flies_the_sequence_and_identifies_the_fakes_delay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from brain_vpa.app import run_px4_sitl

    monkeypatch.setattr(
        run_px4_sitl, "STEP_SEQUENCE", ((0.0, 0.5), (0.6, 2.0), (0.0, 2.0), (0.4, 2.0))
    )
    sitl = _sitl_yaml(tmp_path)
    log, out = tmp_path / "steps.npz", tmp_path / "run.json"
    code = run_px4_sitl.main(
        ["--fake", "--engage", "--tiny", "--step-response", str(log), "--sitl-config",
         str(sitl), "--json", str(out)]
    )  # fmt: skip
    result = json.loads(out.read_text("utf-8"))
    assert code == 0, result
    assert result["link"]["state"] == "landed" and result["runtime"] is None
    with np.load(log) as data:
        t_us, command, response = data["t_us"], data["command"], data["response"]
    assert np.all(np.diff(t_us) == 10_000) and t_us.size == 650  # 6.5 s at 100 Hz
    assert set(np.unique(command).tolist()) == {0.0, 0.4, 0.6}
    assert np.isfinite(response).all() and response.max() > 0.5  # the vehicle followed
    identified = result["step_response"]
    # The fake's velocity loop: 240 ms dead time, 500 ms lag; the link and the 100 Hz
    # telemetry add a few milliseconds.
    assert 220_000 <= identified["t_dead_us"] <= 290_000
    assert 380_000 <= identified["t_lag_us"] <= 620_000
    # Negative control: the sequence flies the vehicle, so it refuses to run unengaged.
    with pytest.raises(SystemExit, match="--engage"):
        run_px4_sitl.main(["--fake", "--tiny", "--step-response", str(log)])
