# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 1 verification: the contracts layer (clock, payloads, three buses).

Determinism. Random draws come from ``numpy.random.default_rng([20261210, group, stream])``,
the seeding scheme of ``verify_brain_vpa.py``. Time comes from ``ManualClock``. Threaded
tests assert invariants that must hold for every interleaving, so their verdict does not
depend on scheduling.

Controls. Following Appendix A.1 of the paper ("a check that cannot fail is not
evidence"), tests whose name ends in ``_control`` remove one mechanism and require the
conclusion to fail.

Paper rows mirrored here: P8-f, P8-g and P8-h (Proposition 8(ii), Eq. 36), with the same
tick-level executor simulation, in integer microseconds.
"""

from __future__ import annotations

import ast
import dataclasses
import math
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from brain_vpa.contracts import (
    NOT_SCHEDULABLE,
    AllostaticEnvelope,
    BusSet,
    ChunkTiming,
    DBus,
    DBusConfig,
    EnergyThermalState,
    ExecutionChunk,
    FeedbackKind,
    GoalPacket,
    IBus,
    InterfaceSpec,
    InterruptCause,
    InterruptPacket,
    Keyframe,
    LatestValue,
    ManualClock,
    MonotonicClock,
    MultiRateTicker,
    NackReason,
    OwnershipError,
    PacketValidationError,
    RaiseStatus,
    Resolution,
    ScheduleError,
    ShieldConstraintSummary,
    SpscRing,
    SubmitStatus,
    SwapContext,
    SwapOutcome,
    SymbolicPrecondition,
    SystemMonotonicClock,
    TierSchedule,
    XBus,
    XPublishStatus,
    always_admissible,
    as_duration_us,
    as_int64,
    as_timestamp_us,
    chunk_validity_holds,
    latent_staleness,
    make_buses,
    manipulator_spec,
    missed_decision_tolerance,
    no_spatial_bearing,
    period_us_from_hz,
    quadrotor_px4_sitl_spec,
    us_from_ms,
    us_to_seconds,
    within_latent_staleness,
)
from brain_vpa.contracts import buses as buses_module

# ---------------------------------------------------------------------------
# Project configuration under test: quadrotor, f_b = 100 Hz, f_d = 50 Hz, f_g = 2 Hz
# ---------------------------------------------------------------------------
SEED = 20261210
SPEC = quadrotor_px4_sitl_spec()
SCHEDULE = TierSchedule.from_rates_hz(f_b_hz=100, f_d_hz=50, f_g_hz=2)
TIMING = ChunkTiming(horizon_knots=16, knot_spacing_us=20_000, fade_us=40_000, ell_max_us=45_000)
GAMMA_BAR = 1.0
KAPPA = 0.5
T_REF_US = 100_000
CONFIG = DBusConfig(kappa_stale=KAPPA, min_free_range_m=1.0, cortex_timeout_us=2_000_000)
CONTRACTS_DIR = Path(buses_module.__file__).resolve().parent


def rng_for(group: int, stream: int = 0) -> np.random.Generator:
    return np.random.default_rng([SEED, group, stream])


def latent(fill: float = 0.0, *, d: int = SPEC.d_latent, dtype: Any = np.float16) -> np.ndarray:
    return np.full((d,), fill, dtype=dtype)


def goal_fields(**overrides: Any) -> dict[str, Any]:
    n_milestones = overrides.pop("n_milestones", 2)
    fields: dict[str, Any] = {
        "k": 0,
        "ack": 0,
        "t_snap_us": 0,
        "z_snap": latent(),
        "c_text": np.zeros((SPEC.d_text,), dtype=np.float16),
        "z_goals": np.zeros((n_milestones, SPEC.d_latent), dtype=np.float16),
        "preconditions": tuple(
            SymbolicPrecondition.always(SPEC.d_state) for _ in range(n_milestones)
        ),
        "mask": np.ones((SPEC.n_primitives,), dtype=np.bool_),
        "dwell_timeouts_us": np.full((n_milestones,), 5_000_000, dtype=np.int64),
        "shield_param_index": 0,
        "envelope": AllostaticEnvelope(
            energy_budget_j=2.0e4, theta_max_c=85.0, v_ref_mps=2.0, time_budget_us=60_000_000
        ),
        "ttl_us": 2_000_000,
    }
    fields.update(overrides)
    return fields


def make_goal(**overrides: Any) -> GoalPacket:
    return GoalPacket(**goal_fields(**overrides))


def chunk_fields(t_cap_us: int = 0, **overrides: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "t_cap_us": t_cap_us,
        "u": 0,
        "actions": np.full((SPEC.horizon_knots, SPEC.d_action), 0.5, dtype=np.float16),
        "sigma_bar": 0.1,
        "horizon_knots": SPEC.horizon_knots,
    }
    fields.update(overrides)
    return fields


def make_chunk(t_cap_us: int = 0, **overrides: Any) -> ExecutionChunk:
    return ExecutionChunk(**chunk_fields(t_cap_us, **overrides))


def make_summary(
    *,
    free: float = 5.0,
    blocked: dict[int, float] | None = None,
    n_sectors: int = SPEC.n_sectors,
    azimuth: tuple[float, float] = (-math.pi, math.pi),
) -> ShieldConstraintSummary:
    ranges = np.full((n_sectors,), free, dtype=np.float32)
    for index, value in (blocked or {}).items():
        ranges[index] = value
    return ShieldConstraintSummary(
        barrier_points_body_m=np.array([[1.5, 0.0, 0.0]], dtype=np.float32),
        free_range_m=ranges,
        azimuth_min_rad=azimuth[0],
        azimuth_max_rad=azimuth[1],
        retrace_available=True,
    )


def interrupt_fields(t_us: int, **overrides: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "cause": InterruptCause.BLOCKED,
        "t_us": t_us,
        "z": latent(),
        "m": 1,
        "sigma_bar_window": np.full((SPEC.sigma_window,), 0.25, dtype=np.float32),
        "b": make_summary(),
        "keyframes": (),
        "energy_thermal": EnergyThermalState(energy_j=5.0e4, theta_c=55.0),
    }
    fields.update(overrides)
    return fields


def swap_ctx(**overrides: Any) -> SwapContext:
    fields: dict[str, Any] = {
        "tick": 0,
        "now_us": 0,
        "epoch": 0,
        "z_now": latent(),
        "latent_scale": GAMMA_BAR,
        "shield_summary": None,
    }
    fields.update(overrides)
    return SwapContext(**fields)


def make_dbus(
    *,
    config: DBusConfig = CONFIG,
    admissibility: Any = always_admissible,
    bearing: Any = no_spatial_bearing,
    cls: type[DBus] = DBus,
    spec: InterfaceSpec = SPEC,
) -> DBus:
    return cls(
        spec, SCHEDULE, config, admissibility=admissibility, milestone_bearing=bearing, t0_us=0
    )


def make_busset(**overrides: Any) -> BusSet:
    kwargs: dict[str, Any] = {
        "refractory_us": T_REF_US,
        "admissibility": always_admissible,
        "milestone_bearing": no_spatial_bearing,
        "t0_us": 0,
    }
    kwargs.update(overrides)
    config = kwargs.pop("config", CONFIG)
    return make_buses(SPEC, SCHEDULE, TIMING, config, **kwargs)


def only_feedback(result: Any) -> Any:
    assert len(result.feedback) == 1, result.feedback
    return result.feedback[0]


class UnfencedDBus(DBus):
    """Control: a D-bus whose epoch check always passes."""

    def _check_epoch(self, packet: GoalPacket, ctx: SwapContext) -> Any:
        return buses_module._ACCEPT


# ===========================================================================
# 1. Clock: integer microseconds, nested tiers, Eq. (36)
# ===========================================================================
def test_project_schedule_nests_exactly() -> None:
    assert (SCHEDULE.delta_b_us, SCHEDULE.n_d, SCHEDULE.n_g) == (10_000, 2, 25)
    assert SCHEDULE.t_d_us == 20_000
    assert SCHEDULE.t_g_us == 500_000
    assert SCHEDULE.ticks_per_governor == 50
    assert TierSchedule(10_000, 2, 25) == SCHEDULE
    assert (
        TierSchedule.from_periods_us(delta_b_us=10_000, t_d_us=20_000, t_g_us=500_000) == SCHEDULE
    )


def test_rates_without_an_integer_microsecond_period_are_rejected() -> None:
    with pytest.raises(ScheduleError, match="no exact integer-microsecond period"):
        period_us_from_hz(30)
    with pytest.raises(ScheduleError):
        TierSchedule.from_rates_hz(f_b_hz=300, f_d_hz=50, f_g_hz=2)
    assert period_us_from_hz(Fraction(1000, 33)) == 33_000
    assert period_us_from_hz(1000) == 1_000
    with pytest.raises(TypeError):
        period_us_from_hz(50.0)  # type: ignore[arg-type]
    with pytest.raises(ScheduleError):
        period_us_from_hz(0)


def test_periods_must_nest_and_respect_table2() -> None:
    # Aero-VPA's 33 ms decision period nests in a 1 ms tick, not in a 10 ms tick.
    with pytest.raises(ScheduleError, match="integer multiple of delta_b"):
        TierSchedule.from_periods_us(delta_b_us=10_000, t_d_us=33_000, t_g_us=330_000)
    aero = TierSchedule.from_periods_us(delta_b_us=1_000, t_d_us=33_000, t_g_us=330_000)
    assert (aero.n_d, aero.n_g) == (33, 10)
    with pytest.raises(ScheduleError, match="integer multiple of T_d"):
        TierSchedule.from_periods_us(delta_b_us=10_000, t_d_us=20_000, t_g_us=510_000)
    # f_b = 50 Hz is below the Table 2 range of 100-1,000 Hz.
    with pytest.raises(ScheduleError, match="Table 2"):
        TierSchedule(20_000, 1, 25)
    assert TierSchedule(20_000, 1, 25, enforce_table2_ranges=False).t_d_us == 20_000
    # f_d = 10 Hz and f_g = 0.5 Hz are out of range as well.
    with pytest.raises(ScheduleError, match="T_d"):
        TierSchedule(10_000, 10, 5)
    with pytest.raises(ScheduleError, match="T_g"):
        TierSchedule(10_000, 2, 100)


@pytest.mark.parametrize(
    ("value", "error"),
    [
        (20000.0, TypeError),
        (True, TypeError),
        ("20000", TypeError),
        (Fraction(20000), TypeError),
        (None, TypeError),
        (np.float64(20000.0), TypeError),
        (2**63, OverflowError),
        (-(2**63) - 1, OverflowError),
    ],
)
def test_non_integer_and_out_of_range_times_are_rejected(value: object, error: type) -> None:
    with pytest.raises(error):
        as_int64(value, "t")


def test_integer_scalars_are_accepted_and_normalised() -> None:
    assert as_int64(np.int64(7), "t") == 7
    assert type(as_int64(np.int64(7), "t")) is int
    assert as_int64(2**63 - 1, "t") == 2**63 - 1
    assert as_timestamp_us(0, "t") == 0
    assert as_duration_us(0, "t", allow_zero=True) == 0
    with pytest.raises(ValueError, match="non-negative"):
        as_timestamp_us(-1, "t")
    with pytest.raises(ValueError, match="> 0"):
        as_duration_us(0, "t")
    assert us_from_ms(20) == 20_000
    assert us_to_seconds(320_000) == 0.32


def test_decision_and_governor_ticks_follow_algorithm_1() -> None:
    for n in range(0, 400):
        assert SCHEDULE.is_decision_tick(n) == (n % 2 == 0)
        assert SCHEDULE.is_governor_tick(n) == (n % 50 == 0)
        if SCHEDULE.is_governor_tick(n):
            assert SCHEDULE.is_decision_tick(n)  # slow cycles start on fast boundaries
        assert SCHEDULE.decision_index(n) == n // 2
        assert SCHEDULE.governor_index(n) == n // 50
    with pytest.raises(ValueError):
        SCHEDULE.is_decision_tick(-1)
    with pytest.raises(TypeError):
        SCHEDULE.is_decision_tick(2.0)  # type: ignore[arg-type]


def test_ticker_lockstep_matches_modulo_arithmetic() -> None:
    ticker = MultiRateTicker(SCHEDULE, t0_us=1_000)
    assert ticker.n == -1
    for n in range(200):
        event = ticker.step()
        assert event.n == n
        assert event.t_nominal_us == 1_000 + n * 10_000
        assert event.is_decision == (n % 2 == 0)
        assert event.is_governor == (n % 50 == 0)
        assert event.skipped == 0
    assert ticker.next_deadline_us() == 1_000 + 200 * 10_000


def test_ticker_overrun_keeps_slow_boundaries_and_phase() -> None:
    ticker = MultiRateTicker(SCHEDULE, t0_us=1_000)
    assert ticker.advance_to(999) is None  # before the loop start
    first = ticker.advance_to(1_000)
    assert first is not None and (first.n, first.is_decision, first.is_governor) == (0, True, True)
    assert ticker.advance_to(10_999) is None  # still inside tick 0
    late = ticker.advance_to(36_000)  # ticks 1 and 2 were never served
    assert late is not None
    assert (late.n, late.skipped) == (3, 2)
    assert late.is_decision  # the decision boundary at n = 2 is reported, not lost
    assert not late.is_governor
    on_time = ticker.advance_to(41_000)
    assert on_time is not None and (on_time.n, on_time.is_decision, on_time.skipped) == (4, True, 0)
    odd = ticker.advance_to(51_000)
    assert odd is not None and (odd.n, odd.is_decision) == (5, False)
    far = ticker.advance_to(1_000 + 513_000)  # long stall across a governor boundary
    assert far is not None
    assert (far.n, far.skipped, far.is_governor, far.is_decision) == (51, 45, True, True)
    assert (far.decision_index, far.governor_index) == (25, 1)
    assert ticker.lateness_us(1_000 + 513_000) == 3_000


def test_float_time_fails_where_integer_microseconds_are_exact_control() -> None:
    # Control: the same quantities in binary floating point give wrong answers.
    assert math.floor(0.3 / 0.1) == 2  # tick index of t = 0.3 s at a 0.1 s tick
    assert 300_000 // 100_000 == 3
    accumulated = 0.0
    for _ in range(1_000_000):
        accumulated += 0.01  # one million 10 ms ticks
    assert accumulated != 10_000.0
    assert SCHEDULE.tick_time_us(1_000_000) == 10_000_000_000
    big = 2**40
    assert SCHEDULE.tick_index_at(SCHEDULE.tick_time_us(big)) == big
    assert SCHEDULE.tick_index_at(SCHEDULE.tick_time_us(big) - 1) == big - 1
    assert SCHEDULE.tick_index_at(1_000 + 9_999, t0_us=1_000) == 0
    assert SCHEDULE.tick_index_at(1_000 + 10_000, t0_us=1_000) == 1
    with pytest.raises(ValueError):
        SCHEDULE.tick_index_at(999, t0_us=1_000)


def test_eq36_paper_values_row_P8f() -> None:
    # Aero-VPA: H*Delta = 0.32 s, w = 40 ms, ell_max = 45 ms -> 6 misses at 33 ms, 3 at 50 ms.
    kwargs = {"horizon_us": 320_000, "ell_max_us": 45_000, "fade_us": 40_000}
    assert missed_decision_tolerance(period_us=33_000, **kwargs) == 6
    assert missed_decision_tolerance(period_us=50_000, **kwargs) == 3
    assert TIMING.missed_decision_tolerance(33_000) == 6
    assert TIMING.missed_decision_tolerance(50_000) == 3


def test_eq36_equality_edge_row_P8h() -> None:
    # 0.3 = 2 x 0.05 + 0.1 + 0.1 s: exactly one miss is tolerated.
    kwargs = {
        "horizon_us": 300_000,
        "period_us": 50_000,
        "ell_max_us": 100_000,
        "fade_us": 100_000,
    }
    assert missed_decision_tolerance(**kwargs) == 1
    assert chunk_validity_holds(n_miss=1, **kwargs)
    assert not chunk_validity_holds(n_miss=2, **kwargs)
    # Control: the floating-point floor of the same expression loses that miss.
    assert math.floor((0.3 - 0.1 - 0.1) / 0.05) - 1 == 0


def test_eq36_project_configuration() -> None:
    # f_d = 50 Hz: (320 - 45 - 40) // 20 - 1 = 10 consecutive missed decisions.
    assert TIMING.missed_decision_tolerance(SCHEDULE.t_d_us) == 10
    assert TIMING.tolerates(SCHEDULE.t_d_us, 10)
    assert not TIMING.tolerates(SCHEDULE.t_d_us, 11)
    TIMING.require_tolerance(SCHEDULE.t_d_us, 10)
    with pytest.raises(ScheduleError, match=r"Eq\. \(36\)"):
        TIMING.require_tolerance(SCHEDULE.t_d_us, 11)
    with pytest.raises(ScheduleError):
        make_busset(n_miss_required=11)
    assert isinstance(make_busset(n_miss_required=10), BusSet)


def test_eq36_not_schedulable_and_input_validation() -> None:
    kwargs = {"horizon_us": 100_000, "ell_max_us": 45_000, "fade_us": 40_000}
    assert missed_decision_tolerance(period_us=20_000, **kwargs) == NOT_SCHEDULABLE == -1
    assert not chunk_validity_holds(period_us=20_000, n_miss=0, **kwargs)
    assert missed_decision_tolerance(period_us=15_000, **kwargs) == 0
    with pytest.raises(TypeError):
        missed_decision_tolerance(
            horizon_us=0.32,  # type: ignore[arg-type]
            period_us=20_000,
            ell_max_us=45_000,
            fade_us=40_000,
        )
    with pytest.raises(ValueError):
        ChunkTiming(horizon_knots=16, knot_spacing_us=0, fade_us=0, ell_max_us=0)


def test_eq36_closed_form_is_tight_on_random_integers() -> None:
    rng = rng_for(1)
    for _ in range(3_000):
        horizon = int(rng.integers(1, 2_000_000))
        period = int(rng.integers(1, 200_000))
        ell_max = int(rng.integers(0, 300_000))
        fade = int(rng.integers(0, 300_000))
        kwargs = {
            "horizon_us": horizon,
            "period_us": period,
            "ell_max_us": ell_max,
            "fade_us": fade,
        }
        tolerance = missed_decision_tolerance(**kwargs)
        if tolerance == NOT_SCHEDULABLE:
            assert not chunk_validity_holds(n_miss=0, **kwargs)
        else:
            assert tolerance >= 0
            assert chunk_validity_holds(n_miss=tolerance, **kwargs)
            assert not chunk_validity_holds(n_miss=tolerance + 1, **kwargs)


def _schedule_chunks(
    period: int, ages: np.ndarray, first_miss: int = 0, n_miss: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Capture and arrival times of the chunks delivered when ``n_miss`` decisions drop."""
    k = np.arange(ages.size, dtype=np.int64)
    kept = (k < first_miss) | (k >= first_miss + n_miss)
    obs = k[kept] * period
    arrivals = obs + ages[kept].astype(np.int64)
    assert np.all(np.diff(arrivals) > 0), "chunks out of order"
    return obs, arrivals


def _reads_undefined(
    obs: np.ndarray, arrivals: np.ndarray, fade: int, horizon: int, tick: int = 250
) -> bool:
    """True if the executor reads some chunk beyond its horizon at one of its ticks.

    Chunk i is in use from its arrival until its successor has finished fading in. Integer
    replica of ``reads_undefined`` in ``verify_brain_vpa.py``.
    """
    t = np.arange(arrivals[0], arrivals[-1] + fade + 1, tick, dtype=np.int64)
    for i in range(obs.size):
        in_use = (t >= arrivals[i]) if i == 0 else (t > arrivals[i])
        if i + 1 < obs.size:
            in_use = in_use & (t < arrivals[i + 1] + fade)
        if bool(np.any(in_use & (t - obs[i] > horizon))):
            return True
    return False


@pytest.mark.parametrize(("period", "expected"), [(33_000, 6), (50_000, 3), (20_000, 10)])
def test_eq36_agrees_with_tick_level_executor_rows_P8f_P8g(period: int, expected: int) -> None:
    fade, horizon, age_max, n_dec = 40_000, 320_000, 45_000, 24
    formula = missed_decision_tolerance(
        horizon_us=horizon, period_us=period, ell_max_us=age_max, fade_us=fade
    )
    assert formula == expected
    worst_ages = np.full(n_dec, age_max, dtype=np.int64)
    clean = [
        n
        for n in range(formula + 3)
        if not _reads_undefined(*_schedule_chunks(period, worst_ages, 2, n), fade, horizon)
    ]
    assert clean == list(range(formula + 1))  # tolerated up to the formula, and no further
    # Ages of 20-45 ms as in the paper. At T_d = 20 ms that jitter would exceed the period
    # and let chunks overtake each other, so the lower age is raised to keep arrivals ordered.
    age_min_ms = max(20, 45 - (period // 1_000 - 2))
    rng = rng_for(6, 2)
    undefined_reads = 0
    for _ in range(300):  # shorter ages, any burst position, any burst within the tolerance
        ages = rng.integers(age_min_ms, 46, n_dec) * 1_000
        n_miss, first = int(rng.integers(0, formula + 1)), int(rng.integers(1, 5))
        obs, arrivals = _schedule_chunks(period, ages, first, n_miss)
        undefined_reads += int(_reads_undefined(obs, arrivals, fade, horizon))
    assert undefined_reads == 0


def test_eq36_one_miss_too_many_reads_past_the_horizon_control() -> None:
    fade, horizon, age_max = 40_000, 320_000, 45_000
    ages = np.full(24, age_max, dtype=np.int64)
    for period in (33_000, 50_000, 20_000):
        tolerance = TIMING.missed_decision_tolerance(period)
        obs, arrivals = _schedule_chunks(period, ages, 2, tolerance + 1)
        assert _reads_undefined(obs, arrivals, fade, horizon)


def test_cross_fade_overlap_condition() -> None:
    # Section 3.4.1: fades cannot overlap iff w <= T_d - (ell_max - ell_min).
    assert TIMING.max_nonoverlapping_fade_us(33_000, 20_000) == 8_000
    assert TIMING.fades_can_overlap(33_000, 20_000)  # w = 40 ms at T_d = 33 ms overlaps
    assert TIMING.fades_can_overlap(SCHEDULE.t_d_us, 20_000)  # and at the project's 20 ms
    tight = ChunkTiming(horizon_knots=16, knot_spacing_us=20_000, fade_us=15_000, ell_max_us=25_000)
    assert tight.max_nonoverlapping_fade_us(SCHEDULE.t_d_us, 20_000) == 15_000
    assert not tight.fades_can_overlap(SCHEDULE.t_d_us, 20_000)
    with pytest.raises(ScheduleError):
        TIMING.max_nonoverlapping_fade_us(33_000, 50_000)


def test_clocks_are_monotone_integer_microseconds() -> None:
    manual = ManualClock(5)
    assert isinstance(manual, MonotonicClock)
    assert manual.advance(10) == 15
    assert manual.set(15) == 15
    with pytest.raises(ValueError, match="backwards"):
        manual.set(14)
    with pytest.raises(ValueError):
        manual.advance(-1)
    with pytest.raises(TypeError):
        manual.advance(0.5)  # type: ignore[arg-type]
    system = SystemMonotonicClock()
    assert isinstance(system, MonotonicClock)
    readings = [system.now_us() for _ in range(100)]
    assert all(type(r) is int and r >= 0 for r in readings)
    assert readings == sorted(readings)
    # A second process built with the same origin reads the same time line.
    twin = SystemMonotonicClock(origin_ns=system.origin_ns)
    before, shared, after = system.now_us(), twin.now_us(), system.now_us()
    assert before <= shared <= after


# ===========================================================================
# 2. Payloads: strict typing, shapes, units, immutability
# ===========================================================================
def test_quadrotor_spec_matches_table_3() -> None:
    assert SPEC.obs_shape == (4, 128, 160)
    assert (SPEC.d_latent, SPEC.d_text, SPEC.d_action, SPEC.n_primitives) == (256, 512, 4, 6)
    assert (SPEC.horizon_knots, SPEC.knot_spacing_us, SPEC.horizon_us) == (16, 20_000, 320_000)
    assert SPEC.n_ensemble == 5
    assert SPEC.solver_conditioning_dim == 1073  # e_t in R^1073 (Table 3, Aero-VPA)
    assert SPEC.latent_dtype == np.float16 and SPEC.action_dtype == np.float16
    assert SPEC.state_dtype == np.float32
    assert len(SPEC.action_units) == SPEC.d_action


def test_manipulator_spec_plugs_in_by_configuration() -> None:
    arm = manipulator_spec(
        d_action=7,
        d_state=9,
        d_primitive_embed=32,
        action_labels=[f"dq{i}" for i in range(6)] + ["gripper"],
        action_units=["rad/s"] * 6 + ["1"],
        n_views=2,
    )
    assert (arm.d_action, arm.n_primitives, arm.obs_shape) == (7, 8, (3, 224, 224))
    assert arm.n_sectors == 0
    assert arm.solver_conditioning_dim == 32 + 2 * 256 + 9 + 512
    chunk = ExecutionChunk(
        t_cap_us=0,
        u=7,
        actions=np.zeros((16, 7), dtype=np.float16),
        sigma_bar=0.0,
        horizon_knots=16,
    )
    assert chunk.spec_violation(arm) is None
    assert chunk.spec_violation(SPEC) is not None  # the quadrotor expects d_a = 4
    with pytest.raises(ValueError, match="action_labels"):
        manipulator_spec(
            d_action=8,
            d_state=9,
            d_primitive_embed=32,
            action_labels=["a"],
            action_units=["rad/s"] * 8,
        )
    with pytest.raises(ValueError, match="latent_dtype"):
        quadrotor_px4_sitl_spec(latent_dtype=np.dtype(np.float64))


def test_goal_packet_is_copied_frozen_and_well_typed() -> None:
    source = np.ones((SPEC.d_latent,), dtype=np.float16)
    goal = make_goal(z_snap=source, k=3, ack=2, n_milestones=3)
    source[:] = 7.0  # the sender keeps writing into its own buffer
    assert float(goal.z_snap.max()) == 1.0
    assert goal.n_milestones == 3
    assert goal.z_goals.shape == (3, SPEC.d_latent) and goal.z_goals.dtype == np.float16
    assert goal.dwell_timeouts_us.dtype == np.int64
    assert goal.spec_violation(SPEC) is None
    goal.check_spec(SPEC)
    with pytest.raises(ValueError, match="read-only"):
        goal.z_snap[0] = 3.0
    with pytest.raises(ValueError, match="read-only"):
        goal.mask[0] = False
    with pytest.raises(dataclasses.FrozenInstanceError):
        goal.k = 9  # type: ignore[misc]
    assert isinstance(
        make_goal(preconditions=list(goal_fields()["preconditions"])).preconditions, tuple
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"z_snap": np.zeros((256,), dtype=np.float64)},
        {"z_snap": [0.0] * 256},
        {"z_snap": np.full((256,), np.nan, dtype=np.float16)},
        {"z_snap": np.zeros((1, 256), dtype=np.float16)},
        {"z_goals": np.zeros((2, 128), dtype=np.float16)},
        {"z_goals": np.zeros((2, 256), dtype=np.float32)},
        {"z_goals": np.zeros((0, 256), dtype=np.float16)},
        {"c_text": np.full((512,), np.inf, dtype=np.float16)},
        {"mask": np.zeros((6,), dtype=np.bool_)},
        {"mask": np.ones((6,), dtype=np.int8)},
        {"dwell_timeouts_us": np.full((2,), 5.0e6, dtype=np.float64)},
        {"dwell_timeouts_us": np.array([5_000_000, 0], dtype=np.int64)},
        {"dwell_timeouts_us": np.full((3,), 5_000_000, dtype=np.int64)},
        {"preconditions": (SymbolicPrecondition.always(17),)},
        {"preconditions": SymbolicPrecondition.always(17)},
        {"preconditions": (SymbolicPrecondition.always(17), SymbolicPrecondition.always(9))},
        {"preconditions": (SymbolicPrecondition.always(17), "gripper closed")},
        {"ttl_us": 0},
        {"ttl_us": 2.0e6},
        {"k": -1},
        {"ack": -1},
        {"t_snap_us": True},
        {"t_snap_us": 1.5},
        {"shield_param_index": -1},
        {"envelope": None},
    ],
)
def test_malformed_goal_packets_cannot_be_constructed(overrides: dict[str, Any]) -> None:
    with pytest.raises(PacketValidationError):
        make_goal(**overrides)


def test_goal_packet_conformance_to_the_embodiment() -> None:
    assert "z_snap shape" in str(
        make_goal(
            z_snap=latent(d=128), z_goals=np.zeros((2, 128), dtype=np.float16)
        ).spec_violation(SPEC)
    )
    assert "mask shape" in str(make_goal(mask=np.ones((8,), dtype=np.bool_)).spec_violation(SPEC))
    assert "max_milestones" in str(make_goal(n_milestones=9).spec_violation(SPEC))
    assert "c_text" in str(
        make_goal(c_text=np.zeros((384,), dtype=np.float16)).spec_violation(SPEC)
    )
    wrong_state = tuple(SymbolicPrecondition.always(9) for _ in range(2))
    assert "d_state" in str(make_goal(preconditions=wrong_state).spec_violation(SPEC))
    fp32 = make_goal(
        z_snap=latent(dtype=np.float32),
        c_text=np.zeros((512,), dtype=np.float32),
        z_goals=np.zeros((2, 256), dtype=np.float32),
    )
    assert "latent dtype" in str(fp32.spec_violation(SPEC))
    assert fp32.spec_violation(quadrotor_px4_sitl_spec(latent_dtype=np.dtype(np.float32))) is None
    with pytest.raises(PacketValidationError, match="mask shape"):
        make_goal(mask=np.ones((8,), dtype=np.bool_)).check_spec(SPEC)


def test_goal_ttl_boundary_is_exact_to_the_microsecond() -> None:
    goal = make_goal(t_snap_us=1_000, ttl_us=500_000)
    assert goal.age_us(501_000) == 500_000
    assert not goal.is_expired(501_000)  # age == TTL is still within TTL
    assert goal.is_expired(501_001)
    assert goal.age_us(0) == -1_000  # a snapshot from the future is visible as a negative age
    with pytest.raises(TypeError):
        goal.is_expired(501_000.0)  # type: ignore[arg-type]


def test_symbolic_precondition_semantics() -> None:
    altitude = SymbolicPrecondition.band(SPEC.d_state, index=2, low=1.0, high=3.0, label="z")
    assert (altitude.n_constraints, altitude.d_state) == (2, 17)
    assert altitude.labels == ("z>=low", "z<=high")
    state = np.zeros((17,), dtype=np.float32)
    for value, expected in [(2.0, True), (1.0, True), (3.0, True), (0.999, False), (3.001, False)]:
        state[2] = value
        assert altitude.holds(state) is expected, value
    state[2] = 2.5
    assert np.allclose(altitude.margins(state), [1.5, 0.5])
    assert SymbolicPrecondition.always(17).holds(state)
    assert SymbolicPrecondition.always(17).n_constraints == 0
    # Conjunction: altitude band AND "gripper closed" (feature 5 >= 0.5).
    a = np.zeros((3, 17), dtype=np.float32)
    a[0, 2], a[1, 2], a[2, 5] = -1.0, 1.0, -1.0
    both = SymbolicPrecondition(a=a, b=np.array([-1.0, 3.0, -0.5], dtype=np.float32))
    assert not both.holds(state)
    state[5] = 1.0
    assert both.holds(state)
    with pytest.raises(PacketValidationError):
        altitude.holds(np.zeros((9,), dtype=np.float32))
    with pytest.raises(PacketValidationError):
        altitude.holds(np.zeros((17,), dtype=np.float64))
    with pytest.raises(PacketValidationError):
        SymbolicPrecondition(a=a, b=np.zeros((2,), dtype=np.float32))
    with pytest.raises(PacketValidationError):
        SymbolicPrecondition(a=a, b=np.zeros((3,), dtype=np.float32), labels=("only one",))
    with pytest.raises(PacketValidationError):
        SymbolicPrecondition.band(17, index=17, low=0.0, high=1.0)
    with pytest.raises(PacketValidationError):
        SymbolicPrecondition.band(17, index=0, low=2.0, high=1.0)


def test_execution_chunk_coverage_boundaries() -> None:
    chunk = make_chunk(1_000_000, u=5, sigma_bar=0.2)
    delta = SPEC.knot_spacing_us
    assert chunk.spec_violation(SPEC) is None
    assert chunk.horizon_us(delta) == 320_000
    assert chunk.expires_at_us(delta) == 1_320_000
    assert not chunk.covers(999_999, delta)
    assert chunk.covers(1_000_000, delta)
    assert chunk.covers(1_320_000, delta)  # closed interval [t_cap, t_cap + H*Delta]
    assert not chunk.covers(1_320_001, delta)
    assert chunk.age_us(1_045_000) == 45_000
    with pytest.raises(ValueError, match="read-only"):
        chunk.actions[0, 0] = 1.0


@pytest.mark.parametrize(
    "overrides",
    [
        {"actions": np.zeros((16, 4), dtype=np.float64)},
        {"actions": np.full((16, 4), np.nan, dtype=np.float16)},
        {"actions": np.zeros((16,), dtype=np.float16)},
        {"actions": np.zeros((15, 4), dtype=np.float16)},
        {"horizon_knots": 17},
        {"horizon_knots": 0},
        {"sigma_bar": -0.1},
        {"sigma_bar": math.nan},
        {"sigma_bar": "0.1"},
        {"t_cap_us": 1.0},
        {"t_cap_us": -1},
        {"u": -1},
        {"u": 1.0},
    ],
)
def test_malformed_execution_chunks_cannot_be_constructed(overrides: dict[str, Any]) -> None:
    with pytest.raises(PacketValidationError):
        make_chunk(**overrides)


def test_execution_chunk_conformance_to_the_embodiment() -> None:
    assert "outside N_u" in str(make_chunk(u=6).spec_violation(SPEC))
    seven = make_chunk(actions=np.zeros((16, 7), dtype=np.float16))
    assert "d_action" in str(seven.spec_violation(SPEC))
    short = make_chunk(actions=np.zeros((8, 4), dtype=np.float16), horizon_knots=8)
    assert "H_t" in str(short.spec_violation(SPEC))
    fp32 = make_chunk(actions=np.zeros((16, 4), dtype=np.float32))
    assert "action dtype" in str(fp32.spec_violation(SPEC))
    with pytest.raises(PacketValidationError):
        seven.check_spec(SPEC)


def test_interrupt_cause_set_is_exactly_C() -> None:
    assert [c.name for c in InterruptCause] == [
        "UNCERTAINTY",
        "DWELL",
        "BLOCKED",
        "NOVEL",
        "BUDGET",
        "LINK",
    ]
    assert sorted(int(c) for c in InterruptCause) == [1, 2, 3, 4, 5, 6]


def test_interrupt_packet_is_well_typed() -> None:
    frame = Keyframe(t_cap_us=90_000, z=latent(0.5), frame_id=12)
    packet = InterruptPacket(j=1, **interrupt_fields(100_000, keyframes=[frame], m=2))
    assert packet.spec_violation(SPEC) is None
    assert packet.keyframes == (frame,)
    assert packet.sigma_bar_window.shape == (SPEC.sigma_window,)
    assert packet.b.n_sectors == SPEC.n_sectors
    with pytest.raises(ValueError, match="read-only"):
        packet.z[0] = 1.0
    wrong_sectors = InterruptPacket(j=1, **interrupt_fields(0, b=make_summary(n_sectors=8)))
    assert "sectors" in str(wrong_sectors.spec_violation(SPEC))
    short = np.zeros((4,), dtype=np.float32)
    short_window = InterruptPacket(j=1, **interrupt_fields(0, sigma_bar_window=short))
    assert "sigma_bar_window" in str(short_window.spec_violation(SPEC))


@pytest.mark.parametrize(
    "overrides",
    [
        {"cause": "BLOCKED"},
        {"cause": 3},
        {"cause": None},
        {"z": np.zeros((256,), dtype=np.float64)},
        {"m": -1},
        {"sigma_bar_window": np.full((16,), -0.1, dtype=np.float32)},
        {"sigma_bar_window": np.zeros((16,), dtype=np.float64)},
        {"sigma_bar_window": np.zeros((0,), dtype=np.float32)},
        {"b": None},
        {"keyframes": (Keyframe(t_cap_us=200_000, z=np.zeros((256,), dtype=np.float16)),)},
        {"keyframes": (Keyframe(t_cap_us=0, z=np.zeros((128,), dtype=np.float16)),)},
        {"keyframes": ("frame",)},
        {"energy_thermal": (5.0e4, 55.0)},
    ],
)
def test_malformed_interrupt_packets_cannot_be_constructed(overrides: dict[str, Any]) -> None:
    with pytest.raises(PacketValidationError):
        InterruptPacket(j=1, **interrupt_fields(100_000, **overrides))


def test_interrupt_epoch_field_starts_at_one() -> None:
    with pytest.raises(PacketValidationError):
        InterruptPacket(j=0, **interrupt_fields(0))
    with pytest.raises(PacketValidationError):
        InterruptPacket(j=1.0, **interrupt_fields(0))  # type: ignore[arg-type]


def test_shield_summary_sector_geometry() -> None:
    full = make_summary(blocked={6: 0.4})
    assert full.n_sectors == 12 and full.n_barrier_points == 1
    assert full.sector_of(0.2) == 6
    assert full.sector_of(-0.2) == 5
    assert full.sector_of(-math.pi) == 0
    assert full.sector_of(math.pi - 0.01) == 11
    assert full.sector_of(math.pi + 0.2) == 0  # wraps to -pi + 0.2
    assert full.free_range_at(0.2) == pytest.approx(0.4)
    assert full.free_range_at(1.0) == pytest.approx(5.0)
    front = make_summary(azimuth=(-math.pi / 4, math.pi / 4))  # a narrow field of view
    assert front.sector_of(0.01) == 6
    assert front.sector_of(math.pi / 2) is None
    assert front.free_range_at(math.pi) is None
    no_histogram = make_summary(n_sectors=0, azimuth=(0.0, 0.0))
    assert no_histogram.sector_of(0.0) is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"free_range_m": np.full((12,), -1.0, dtype=np.float32)},
        {"free_range_m": np.full((12,), 5.0, dtype=np.float64)},
        {"free_range_m": np.full((12,), np.inf, dtype=np.float32)},
        {"barrier_points_body_m": np.zeros((2, 2), dtype=np.float32)},
        {"azimuth_min_rad": 1.0, "azimuth_max_rad": 1.0},
        {"azimuth_max_rad": 4.0},
        {"retrace_available": 1},
    ],
)
def test_malformed_shield_summaries_cannot_be_constructed(overrides: dict[str, Any]) -> None:
    fields: dict[str, Any] = {
        "barrier_points_body_m": np.zeros((1, 3), dtype=np.float32),
        "free_range_m": np.full((12,), 5.0, dtype=np.float32),
        "azimuth_min_rad": -math.pi,
        "azimuth_max_rad": math.pi,
        "retrace_available": True,
    }
    fields.update(overrides)
    with pytest.raises(PacketValidationError):
        ShieldConstraintSummary(**fields)


def test_resource_records_validate_units_and_ranges() -> None:
    state = EnergyThermalState(energy_j=0.0, theta_c=-40.0)
    assert (state.energy_j, state.theta_c) == (0.0, -40.0)
    for bad in ({"energy_j": -1.0}, {"theta_c": -300.0}, {"theta_c": math.nan}, {"energy_j": True}):
        with pytest.raises(PacketValidationError):
            EnergyThermalState(**{"energy_j": 1.0, "theta_c": 50.0, **bad})
    envelope = {"energy_budget_j": 1.0, "theta_max_c": 85.0, "v_ref_mps": 2.0, "time_budget_us": 1}
    assert AllostaticEnvelope(**envelope).time_budget_us == 1
    for bad in (
        {"energy_budget_j": 0.0},
        {"v_ref_mps": 0.0},
        {"time_budget_us": 1.0},
        {"time_budget_us": 0},
        {"theta_max_c": math.inf},
    ):
        with pytest.raises(PacketValidationError):
            AllostaticEnvelope(**{**envelope, **bad})


# ===========================================================================
# 3. Cross-thread primitives
# ===========================================================================
def test_spsc_ring_is_fifo_and_a_full_ring_refuses_at_once() -> None:
    ring: SpscRing[int] = SpscRing(3, name="test ring")
    assert ring.try_pop() is None
    assert [ring.try_push(i) for i in (1, 2, 3)] == [True, True, True]
    assert ring.try_push(4) is False  # returns immediately; nothing waits
    assert (ring.rejected, ring.approx_size(), ring.capacity) == (1, 3, 3)
    assert ring.try_pop() == 1
    assert ring.try_push(5) is True  # the freed slot is reusable (wrap-around)
    assert ring.drain() == [2, 3, 5]
    assert ring.try_pop() is None
    with pytest.raises(ValueError):
        ring.try_push(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SpscRing(0, name="empty")


def test_spsc_ring_keeps_order_under_real_concurrency() -> None:
    total = 20_000
    ring: SpscRing[int] = SpscRing(8, name="stress ring")
    received: list[int] = []
    old_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    try:

        def produce() -> None:
            for value in range(total):
                while not ring.try_push(value):
                    time.sleep(0)  # the test harness yields; the ring itself never waits

        def consume() -> None:
            while len(received) < total:
                item = ring.try_pop()
                if item is None:
                    time.sleep(0)
                else:
                    received.append(item)

        threads = [threading.Thread(target=produce), threading.Thread(target=consume)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)
        assert not any(thread.is_alive() for thread in threads)
    finally:
        sys.setswitchinterval(old_interval)
    assert received == list(range(total))  # nothing lost, duplicated or reordered


def test_latest_value_readers_never_see_a_torn_record() -> None:
    box: LatestValue[tuple[int, int]] = LatestValue((0, 0), name="pair")
    torn: list[tuple[int, int]] = []
    backwards: list[tuple[int, int]] = []
    finished = threading.Event()
    old_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    try:

        def write() -> None:
            for i in range(1, 30_001):
                box.publish((i, -i))
            finished.set()

        def read() -> None:
            last = 0
            while not finished.is_set():
                a, b = box.read()
                if a != -b:
                    torn.append((a, b))
                if a < last:
                    backwards.append((last, a))
                last = a

        threads = [threading.Thread(target=write), threading.Thread(target=read)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)
        assert not any(thread.is_alive() for thread in threads)
    finally:
        sys.setswitchinterval(old_interval)
    assert torn == [] and backwards == []
    assert box.read() == (30_000, -30_000)


def test_single_writer_ownership_is_enforced() -> None:
    ring: SpscRing[int] = SpscRing(4, name="owned ring")
    assert ring.try_push(1)  # this thread is now the producer
    caught: list[BaseException] = []

    def intrude() -> None:
        try:
            ring.try_push(2)
        except OwnershipError as exc:
            caught.append(exc)

    thread = threading.Thread(target=intrude)
    thread.start()
    thread.join()
    assert len(caught) == 1 and "single-threaded by contract" in str(caught[0])
    assert ring.drain() == [1]  # the intruder's item never entered the ring

    ring.release_endpoints()  # explicit hand-over before another thread starts
    handed: list[bool] = []
    thread = threading.Thread(target=lambda: handed.append(ring.try_push(3)))
    thread.start()
    thread.join()
    assert handed == [True]

    box: LatestValue[int] = LatestValue(0, name="owned box")
    box.publish(1)
    thread = threading.Thread(target=lambda: caught.append(_raises_ownership(box)))
    thread.start()
    thread.join()
    assert isinstance(caught[-1], OwnershipError)

    unguarded: SpscRing[int] = SpscRing(4, name="unguarded", enforce_ownership=False)
    assert unguarded.try_push(1)
    thread = threading.Thread(target=lambda: handed.append(unguarded.try_push(2)))
    thread.start()
    thread.join()
    assert handed == [True, True]


def _raises_ownership(box: LatestValue[int]) -> BaseException:
    try:
        box.publish(2)
    except OwnershipError as exc:
        return exc
    return AssertionError("a second writer was not detected")


# ===========================================================================
# 4. X-bus
# ===========================================================================
def test_xbus_publishes_time_stamped_chunks_in_order() -> None:
    bus = XBus(SPEC, TIMING)
    assert bus.read(0).hold and bus.read(0).newest_age_us is None
    first = bus.publish(make_chunk(0), 30_000)
    assert (first.status, first.seq, first.age_us, first.late) == (
        XPublishStatus.PUBLISHED,
        0,
        30_000,
        False,
    )
    second = bus.publish(make_chunk(20_000), 70_000)  # age 50 ms > ell_max = 45 ms
    assert (second.status, second.seq, second.late) == (XPublishStatus.PUBLISHED, 1, True)
    window = bus.window()
    assert [e.seq for e in window.entries] == [0, 1]
    assert window.newest is not None and window.newest.t_arrival_us == 70_000  # tau_s, Eq. 35
    assert window.previous is not None and window.previous.chunk.t_cap_us == 0
    stats = bus.stats()
    assert (stats.published, stats.late, stats.max_age_us) == (2, 1, 50_000)


def test_xbus_rejects_chunks_that_break_the_sender_contract() -> None:
    bus = XBus(SPEC, TIMING)
    assert bus.publish(make_chunk(20_000), 40_000).status is XPublishStatus.PUBLISHED
    assert bus.publish(make_chunk(20_000), 50_000).status is XPublishStatus.OUT_OF_ORDER
    assert bus.publish(make_chunk(10_000), 50_000).status is XPublishStatus.OUT_OF_ORDER
    assert bus.publish(make_chunk(30_000), 39_999).status is XPublishStatus.OUT_OF_ORDER
    assert bus.publish(make_chunk(100_000), 90_000).status is XPublishStatus.FUTURE_CAPTURE
    expired = bus.publish(make_chunk(40_000), 40_000 + 320_001)
    assert expired.status is XPublishStatus.EXPIRED_ON_ARRIVAL and expired.seq == -1
    wrong_arm = make_chunk(60_000, actions=np.zeros((16, 7), dtype=np.float16))
    assert bus.publish(wrong_arm, 60_000).status is XPublishStatus.SPEC_MISMATCH
    assert [e.seq for e in bus.window().entries] == [0]  # none of the rejects changed the window
    assert sum(bus.stats().rejected.values()) == 6
    edge = bus.publish(make_chunk(60_000), 60_000 + 320_000)  # age == H*Delta is still usable
    assert edge.status is XPublishStatus.PUBLISHED
    with pytest.raises(TypeError):
        bus.publish("chunk", 0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        bus.publish(make_chunk(400_000), 400_000.0)  # type: ignore[arg-type]


def test_xbus_holds_exactly_when_no_chunk_covers_now() -> None:
    bus = XBus(SPEC, TIMING)
    bus.publish(make_chunk(1_000_000), 1_030_000)
    assert bus.read(1_029_999).hold  # not yet arrived
    assert not bus.read(1_030_000).hold
    assert not bus.read(1_320_000).hold  # last defined instant, t_cap + H*Delta
    assert bus.read(1_320_001).hold  # Algorithm 1, lines 2-4: r <- 0
    assert bus.read(1_320_001).newest_age_us == 320_001
    bus.publish(make_chunk(1_300_000), 1_330_000)  # a late successor ends the hold
    assert not bus.read(1_330_000).hold


def test_xbus_window_is_an_atomic_immutable_snapshot() -> None:
    bus = XBus(SPEC, TIMING, history_depth=3)
    for i in range(2):
        bus.publish(make_chunk(i * 20_000), i * 20_000 + 5_000)
    snapshot = bus.window()
    for i in range(2, 7):
        bus.publish(make_chunk(i * 20_000), i * 20_000 + 5_000)
    assert [e.seq for e in snapshot.entries] == [0, 1]  # a reader's snapshot never changes
    assert [e.seq for e in bus.window().entries] == [4, 5, 6]  # bounded history
    with pytest.raises(dataclasses.FrozenInstanceError):
        snapshot.entries = ()  # type: ignore[misc]
    covering = bus.window().covering(125_000, SPEC.knot_spacing_us)
    assert [e.seq for e in covering] == [4, 5, 6]
    assert [e.seq for e in bus.window().covering(104_999, SPEC.knot_spacing_us)] == [4]
    with pytest.raises(ValueError):
        XBus(SPEC, TIMING, history_depth=1)
    mismatched = ChunkTiming(horizon_knots=8, knot_spacing_us=20_000, fade_us=0, ell_max_us=0)
    with pytest.raises(ValueError, match="disagree"):
        XBus(SPEC, mismatched)


# ===========================================================================
# 5. I-bus: cause set, refractory period, epoch
# ===========================================================================
def test_ibus_refractory_period_boundary() -> None:
    bus = IBus(SPEC, refractory_us=T_REF_US)
    assert bus.epoch == 0 and bus.latest() is None and bus.refractory_remaining_us(0) == 0
    first = bus.raise_interrupt(**interrupt_fields(0))
    assert (first.status, first.epoch, first.retry_after_us) == (RaiseStatus.RAISED, 1, 0)
    assert first.packet is not None and first.packet.j == 1
    assert bus.refractory_remaining_us(60_000) == 40_000
    early = bus.raise_interrupt(**interrupt_fields(T_REF_US - 1, cause=InterruptCause.UNCERTAINTY))
    assert (early.status, early.epoch, early.packet, early.retry_after_us) == (
        RaiseStatus.SUPPRESSED_REFRACTORY,
        1,
        None,
        1,
    )
    assert bus.epoch == 1  # a suppressed interrupt does not move the epoch
    on_time = bus.raise_interrupt(**interrupt_fields(T_REF_US, cause=InterruptCause.UNCERTAINTY))
    assert (on_time.status, on_time.epoch) == (RaiseStatus.RAISED, 2)
    latest = bus.latest()
    assert latest is not None and (latest.j, latest.cause) == (2, InterruptCause.UNCERTAINTY)
    stats = bus.stats()
    assert stats.suppressed == 1
    assert stats.raised[InterruptCause.BLOCKED] == 1
    assert stats.raised[InterruptCause.UNCERTAINTY] == 1


def test_ibus_without_refractory_period_raises_every_time_control() -> None:
    # Control: with T_ref = 0 the interrupt at T_ref - 1 is raised, so the suppression in
    # the previous test is the refractory period and nothing else.
    bus = IBus(SPEC, refractory_us=0)
    assert bus.raise_interrupt(**interrupt_fields(0)).status is RaiseStatus.RAISED
    assert bus.raise_interrupt(**interrupt_fields(T_REF_US - 1)).status is RaiseStatus.RAISED
    assert bus.raise_interrupt(**interrupt_fields(T_REF_US - 1)).status is RaiseStatus.RAISED
    assert bus.epoch == 3


def test_ibus_rejects_malformed_interrupts_without_moving_the_epoch() -> None:
    bus = IBus(SPEC, refractory_us=T_REF_US)
    with pytest.raises(PacketValidationError):
        bus.raise_interrupt(**interrupt_fields(0, cause="BLOCKED"))
    with pytest.raises(PacketValidationError):  # eight sectors where the spec has twelve
        bus.raise_interrupt(**interrupt_fields(0, b=make_summary(n_sectors=8)))
    assert bus.epoch == 0 and bus.latest() is None and bus.outstanding_epoch is None
    assert bus.raise_interrupt(**interrupt_fields(500_000)).epoch == 1
    with pytest.raises(ValueError, match="backwards"):
        bus.raise_interrupt(**interrupt_fields(499_999))
    with pytest.raises(TypeError):
        bus.raise_interrupt(**interrupt_fields(700_000.0))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        IBus(SPEC, refractory_us=-1)


def test_ibus_fans_out_and_a_stalled_subscriber_never_blocks() -> None:
    bus = IBus(SPEC, refractory_us=T_REF_US)
    cortex = bus.subscribe("cortex", capacity=2)
    hippocampus = bus.subscribe("hippocampus", capacity=8)
    with pytest.raises(ValueError, match="duplicate"):
        bus.subscribe("cortex")
    results = [bus.raise_interrupt(**interrupt_fields(i * T_REF_US)) for i in range(5)]
    assert [r.epoch for r in results] == [1, 2, 3, 4, 5]
    assert [r.undelivered for r in results] == [(), (), ("cortex",), ("cortex",), ("cortex",)]
    assert cortex.dropped == 3 and hippocampus.dropped == 0
    assert [p.j for p in hippocampus.drain()] == [1, 2, 3, 4, 5]  # the full history
    assert [p.j for p in cortex.drain()] == [1, 2]
    latest = bus.latest()
    assert latest is not None and latest.j == 5  # the current interrupt is never lost
    assert cortex.poll() is None
    assert bus.stats().undelivered == {"cortex": 3, "hippocampus": 0}
    with pytest.raises(RuntimeError, match="fixed"):
        bus.subscribe("late subscriber")


def test_ibus_tracks_the_outstanding_interrupt() -> None:
    bus = IBus(SPEC, refractory_us=T_REF_US)
    assert bus.outstanding_epoch is None
    bus.raise_interrupt(**interrupt_fields(0))
    assert bus.outstanding_epoch == 1  # the subcortex holds a safe primitive
    assert bus.resolve(1, Resolution.GOAL_ACCEPTED) is True
    assert bus.outstanding_epoch is None
    assert bus.resolve(1, Resolution.GOAL_ACCEPTED) is False  # already resolved
    bus.raise_interrupt(**interrupt_fields(T_REF_US))
    bus.raise_interrupt(**interrupt_fields(2 * T_REF_US))
    assert bus.outstanding_epoch == 3
    assert bus.resolve(2, Resolution.GOAL_ACCEPTED) is False  # superseded: cannot resolve
    assert bus.outstanding_epoch == 3
    assert bus.resolve(3, Resolution.TERMINAL_HANDOFF) is True  # explicit hand-off to L4
    with pytest.raises(TypeError):
        bus.resolve(3, "goal_accepted")  # type: ignore[arg-type]


# ===========================================================================
# 6. D-bus: chunk-boundary swap, epoch fencing, TTL, D_stale, admission checks
# ===========================================================================
def test_dbus_installs_only_at_a_chunk_boundary_and_answers_within_T_d() -> None:
    bus = make_dbus()
    assert bus.active() is None
    assert bus.try_swap(swap_ctx(tick=0, now_us=0)).outcome is SwapOutcome.NO_PENDING
    plan = make_goal(k=1)
    submitted_at = 5_000
    assert bus.submit(plan, submitted_at) is SubmitStatus.ENQUEUED
    off_boundary = bus.try_swap(swap_ctx(tick=1, now_us=10_000))
    assert off_boundary.outcome is SwapOutcome.DEFERRED
    assert bus.active() is None and bus.poll_feedback() is None  # untouched off the boundary
    at_boundary = bus.try_swap(swap_ctx(tick=2, now_us=20_000))
    assert at_boundary.outcome is SwapOutcome.INSTALLED
    assert at_boundary.installed is plan and bus.active() is plan  # one reference, swapped whole
    ack = bus.poll_feedback()
    assert ack is not None and ack is only_feedback(at_boundary)
    assert (ack.kind, ack.k, ack.ack, ack.epoch, ack.reason) == (FeedbackKind.ACK, 1, 0, 0, None)
    assert ack.t_us - submitted_at <= SCHEDULE.t_d_us  # ACK or NACK within T_d (Table 4)
    assert bus.poll_feedback() is None
    assert bus.try_swap(swap_ctx(tick=4, now_us=40_000)).outcome is SwapOutcome.NO_PENDING
    assert bus.stats().installed == 1
    with pytest.raises(TypeError):
        bus.submit("plan", 0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        bus.try_swap("ctx")  # type: ignore[arg-type]


def test_epoch_fencing_refuses_a_plan_for_a_superseded_interrupt() -> None:
    buses = make_busset()
    cortex = buses.i.subscribe("cortex")
    buses.i.raise_interrupt(**interrupt_fields(0))
    first = cortex.poll()
    assert first is not None and first.j == 1
    # The cortex deliberates on I_1. Before it answers, the subcortex raises I_2.
    buses.i.raise_interrupt(**interrupt_fields(T_REF_US, cause=InterruptCause.UNCERTAINTY))
    stale_plan = make_goal(k=1, ack=first.j, t_snap_us=first.t_us)
    buses.d.submit(stale_plan, 110_000)
    refused = buses.try_swap(tick=12, now_us=120_000, z_now=latent(), latent_scale=GAMMA_BAR)
    nack = only_feedback(refused)
    assert refused.outcome is SwapOutcome.REJECTED and refused.installed is None
    assert (nack.kind, nack.reason, nack.ack, nack.epoch) == (
        FeedbackKind.NACK,
        NackReason.EPOCH_MISMATCH,
        1,
        2,
    )
    assert not refused.raise_fresh_interrupt  # I_2 is already outstanding
    assert buses.d.active() is None and buses.i.outstanding_epoch == 2
    # A plan that answers the current interrupt is installed and resolves it.
    buses.d.submit(make_goal(k=2, ack=2, t_snap_us=T_REF_US), 130_000)
    accepted = buses.try_swap(tick=14, now_us=140_000, z_now=latent(), latent_scale=GAMMA_BAR)
    assert accepted.outcome is SwapOutcome.INSTALLED
    assert accepted.installed is not None and accepted.installed.ack == buses.i.epoch == 2
    assert buses.i.outstanding_epoch is None
    assert buses.d.stats().refused[NackReason.EPOCH_MISMATCH] == 1


def test_epoch_fencing_refuses_a_plan_from_a_future_epoch() -> None:
    bus = make_dbus()
    bus.submit(make_goal(k=1, ack=3), 0)
    result = bus.try_swap(swap_ctx(epoch=2))
    assert only_feedback(result).reason is NackReason.EPOCH_MISMATCH
    assert bus.active() is None


def test_without_epoch_fencing_the_superseded_plan_is_installed_control() -> None:
    bus = make_dbus(cls=UnfencedDBus)
    bus.submit(make_goal(k=1, ack=1), 0)
    result = bus.try_swap(swap_ctx(epoch=2))
    assert result.outcome is SwapOutcome.INSTALLED  # the failure that fencing prevents
    assert result.installed is not None and result.installed.ack != 2


def test_dbus_ttl_boundary_is_exact_to_the_microsecond() -> None:
    on_time = make_dbus()
    on_time.submit(make_goal(k=1, t_snap_us=1_000, ttl_us=500_000), 501_000)
    assert on_time.try_swap(swap_ctx(now_us=501_000)).outcome is SwapOutcome.INSTALLED
    late = make_dbus()
    late.submit(make_goal(k=1, t_snap_us=1_000, ttl_us=500_000), 501_001)
    refused = late.try_swap(swap_ctx(now_us=501_001))
    nack = only_feedback(refused)
    assert nack.reason is NackReason.TTL_EXPIRED and "501000" not in nack.detail
    assert refused.raise_fresh_interrupt and nack.fresh_interrupt
    skewed = make_dbus()
    skewed.submit(make_goal(k=1, t_snap_us=10_000), 0)
    assert only_feedback(skewed.try_swap(swap_ctx(now_us=9_999))).reason is NackReason.CLOCK_SKEW


def test_dstale_boundary_of_eq37() -> None:
    # kappa = 0.5, d = 256, gamma_bar* = 1: the boundary is ||dz||^2 = 0.25 * 512 = 128.
    z_snap = latent(0.0)
    on_boundary = latent(0.0)
    on_boundary[:128] = 1.0
    assert math.isclose(latent_staleness(on_boundary, z_snap, GAMMA_BAR), 0.5, rel_tol=1e-12)
    assert within_latent_staleness(on_boundary, z_snap, GAMMA_BAR, KAPPA)  # D_stale == kappa
    beyond = on_boundary.copy()
    beyond[128] = 2.0**-5  # one more FP16 step of drift
    assert not within_latent_staleness(beyond, z_snap, GAMMA_BAR, KAPPA)

    accepted = make_dbus()
    accepted.submit(make_goal(k=1, z_snap=z_snap), 0)
    result = accepted.try_swap(swap_ctx(z_now=on_boundary))
    assert result.outcome is SwapOutcome.INSTALLED
    assert math.isclose(only_feedback(result).d_stale, 0.5, rel_tol=1e-12)

    refusing = make_dbus()
    refusing.submit(make_goal(k=1, z_snap=z_snap), 0)
    refused = refusing.try_swap(swap_ctx(z_now=beyond))
    nack = only_feedback(refused)
    assert refused.outcome is SwapOutcome.REJECTED and refusing.active() is None
    assert nack.reason is NackReason.LATENT_STALE and nack.d_stale > 0.5
    assert refused.raise_fresh_interrupt  # J4: refuse and raise a fresh interrupt
    assert not refused.replan_blocked  # staleness asks again with the same cause, not BLOCKED
    assert refusing.stats().refused[NackReason.LATENT_STALE] == 1


def test_dstale_scales_with_the_latent_scale_and_threshold_control() -> None:
    z_snap, moved = latent(0.0), latent(0.0)
    moved[:200] = 1.0  # D_stale = sqrt(200 / 512) = 0.625 at gamma_bar* = 1
    assert math.isclose(latent_staleness(moved, z_snap, 1.0), 0.625, rel_tol=1e-12)
    assert math.isclose(latent_staleness(moved, z_snap, 2.0), 0.3125, rel_tol=1e-12)
    strict = make_dbus()
    strict.submit(make_goal(k=1, z_snap=z_snap), 0)
    assert only_feedback(strict.try_swap(swap_ctx(z_now=moved))).reason is NackReason.LATENT_STALE
    # Control 1: the same drift passes a looser threshold, so kappa_stale decides.
    loose = make_dbus(
        config=DBusConfig(kappa_stale=0.7, min_free_range_m=1.0, cortex_timeout_us=2_000_000)
    )
    loose.submit(make_goal(k=1, z_snap=z_snap), 0)
    assert loose.try_swap(swap_ctx(z_now=moved)).outcome is SwapOutcome.INSTALLED
    # Control 2: the same drift passes when the latent scale is twice as large.
    rescaled = make_dbus()
    rescaled.submit(make_goal(k=1, z_snap=z_snap), 0)
    result = rescaled.try_swap(swap_ctx(z_now=moved, latent_scale=2.0))
    assert result.outcome is SwapOutcome.INSTALLED
    for bad_scale in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError):
            latent_staleness(moved, z_snap, bad_scale)
    with pytest.raises(ValueError):
        within_latent_staleness(moved, z_snap, 1.0, -0.1)
    with pytest.raises(ValueError):
        latent_staleness(moved, latent(d=128), 1.0)


def test_dstale_matches_eq37_on_random_fp16_latents() -> None:
    rng = rng_for(2)
    for _ in range(500):
        a = (rng.standard_normal(SPEC.d_latent) * rng.uniform(0.1, 4.0)).astype(np.float16)
        b = (rng.standard_normal(SPEC.d_latent) * rng.uniform(0.1, 4.0)).astype(np.float16)
        scale = float(rng.uniform(0.2, 3.0))
        kappa = float(rng.uniform(0.05, 2.0))
        reference = float(
            np.linalg.norm(a.astype(np.float64) - b.astype(np.float64))
            / (np.sqrt(2.0 * SPEC.d_latent) * scale)
        )
        value = latent_staleness(a, b, scale)
        assert math.isclose(value, reference, rel_tol=1e-12)
        if abs(reference - kappa) > 1e-9:
            assert within_latent_staleness(a, b, scale, kappa) == (reference <= kappa)


def test_dstale_is_computed_in_float64_not_in_fp16() -> None:
    high, low = latent(60_000.0), latent(-60_000.0)  # legal FP16 values
    value = latent_staleness(high, low, 1.0)
    assert math.isclose(value, 120_000.0 * 16.0 / math.sqrt(512.0), rel_tol=1e-12)
    # Control: subtracting in FP16 overflows to infinity.
    with np.errstate(over="ignore"):
        assert not np.isfinite(high - low).any()


def test_dbus_requires_monotone_sequence_numbers() -> None:
    bus = make_dbus()
    bus.submit(make_goal(k=5), 0)
    assert bus.try_swap(swap_ctx(tick=0)).outcome is SwapOutcome.INSTALLED
    installed = bus.active()
    for replay_k in (5, 4):
        bus.submit(make_goal(k=replay_k), 0)
        result = bus.try_swap(swap_ctx(tick=2))
        assert only_feedback(result).reason is NackReason.NON_MONOTONE_K
        assert bus.active() is installed  # NACK keeps the current behavior
    bus.submit(make_goal(k=6), 0)
    assert bus.try_swap(swap_ctx(tick=4)).outcome is SwapOutcome.INSTALLED


def test_dbus_newest_valid_packet_wins_at_one_boundary() -> None:
    bus = make_dbus()
    bus.submit(make_goal(k=1), 0)
    bus.submit(make_goal(k=2), 0)
    bus.submit(make_goal(k=3, ack=7), 0)  # wrong epoch
    result = bus.try_swap(swap_ctx())
    assert result.outcome is SwapOutcome.INSTALLED
    assert result.installed is not None and result.installed.k == 2
    assert [(f.kind, f.k, f.reason) for f in result.feedback] == [
        (FeedbackKind.NACK, 1, NackReason.SUPERSEDED_BY_NEWER),
        (FeedbackKind.NACK, 3, NackReason.EPOCH_MISMATCH),
        (FeedbackKind.ACK, 2, None),
    ]
    polled = [bus.poll_feedback() for _ in range(3)]
    assert [f.k for f in polled if f is not None] == [1, 3, 2]  # every packet gets an answer


def test_dbus_admissibility_check_and_fail_closed_validators() -> None:
    def outside_support(packet: GoalPacket) -> bool:
        return False

    def broken(packet: GoalPacket) -> bool:
        raise RuntimeError("k-NN index unavailable")

    refusing = make_dbus(admissibility=outside_support)
    refusing.submit(make_goal(k=1), 0)
    nack = only_feedback(refusing.try_swap(swap_ctx()))
    assert nack.reason is NackReason.INADMISSIBLE and not nack.fresh_interrupt
    assert nack.d_stale == 0.0  # staleness was evaluated before admissibility

    faulty = make_dbus(admissibility=broken)
    faulty.submit(make_goal(k=1), 0)
    result = faulty.try_swap(swap_ctx())  # the fast loop does not see the exception
    nack = only_feedback(result)
    assert nack.reason is NackReason.VALIDATOR_FAULT and "k-NN index unavailable" in nack.detail
    assert faulty.active() is None

    def broken_bearing(packet: GoalPacket) -> float:
        raise ZeroDivisionError("no pose")

    faulty_bearing = make_dbus(bearing=broken_bearing)
    faulty_bearing.submit(make_goal(k=1), 0)
    result = faulty_bearing.try_swap(swap_ctx(shield_summary=make_summary()))
    assert only_feedback(result).reason is NackReason.VALIDATOR_FAULT


def test_dbus_shield_parameters_must_come_from_the_verified_set() -> None:
    bus = make_dbus()
    bus.submit(make_goal(k=1, shield_param_index=SPEC.n_shield_param_sets), 0)
    result = bus.try_swap(swap_ctx())
    assert only_feedback(result).reason is NackReason.SHIELD_PARAMS_NOT_VERIFIED
    bus.submit(make_goal(k=2, shield_param_index=SPEC.n_shield_param_sets - 1), 0)
    assert bus.try_swap(swap_ctx(tick=2)).outcome is SwapOutcome.INSTALLED


def test_dbus_shield_aware_sector_feasibility() -> None:
    def ahead(packet: GoalPacket) -> float:
        return 0.2  # sector 6 of 12 over [-pi, pi)

    blocked = make_summary(blocked={6: 0.99})  # below the 1.0 m minimum
    bus = make_dbus(bearing=ahead)
    bus.submit(make_goal(k=1), 0)
    refused = bus.try_swap(swap_ctx(shield_summary=blocked))
    nack = only_feedback(refused)
    assert nack.reason is NackReason.SHIELD_INFEASIBLE and "sector 6" in nack.detail
    assert not refused.raise_fresh_interrupt
    # A3, shield-aware replanning: the subcortex raises BLOCKED with b_t, so that a refused
    # plan (the first one included) is replaced by one around the blocked sector.
    assert refused.replan_blocked and nack.fresh_interrupt

    at_minimum = make_summary(blocked={6: 1.0})  # "below a minimum" is strict
    bus.submit(make_goal(k=2), 0)
    assert (
        bus.try_swap(swap_ctx(tick=2, shield_summary=at_minimum)).outcome is SwapOutcome.INSTALLED
    )

    # Control: the same blocked sector does not matter for a goal that points elsewhere,
    # for a goal without bearing, or before the shield has reported.
    elsewhere = make_dbus(bearing=lambda packet: 2.0)
    elsewhere.submit(make_goal(k=1), 0)
    assert elsewhere.try_swap(swap_ctx(shield_summary=blocked)).outcome is SwapOutcome.INSTALLED
    no_bearing = make_dbus()
    no_bearing.submit(make_goal(k=1), 0)
    assert no_bearing.try_swap(swap_ctx(shield_summary=blocked)).outcome is SwapOutcome.INSTALLED
    unreported = make_dbus(bearing=ahead)
    unreported.submit(make_goal(k=1), 0)
    assert unreported.try_swap(swap_ctx(shield_summary=None)).outcome is SwapOutcome.INSTALLED


def test_dbus_unobserved_sector_policy_is_explicit() -> None:
    def to_the_side(packet: GoalPacket) -> float:
        return math.pi / 2

    narrow = make_summary(azimuth=(-math.pi / 4, math.pi / 4))
    permissive = make_dbus(bearing=to_the_side)
    permissive.submit(make_goal(k=1), 0)
    assert permissive.try_swap(swap_ctx(shield_summary=narrow)).outcome is SwapOutcome.INSTALLED
    strict_config = DBusConfig(
        kappa_stale=KAPPA,
        min_free_range_m=1.0,
        cortex_timeout_us=2_000_000,
        refuse_unobserved_sector=True,
    )
    strict = make_dbus(bearing=to_the_side, config=strict_config)
    strict.submit(make_goal(k=1), 0)
    nack = only_feedback(strict.try_swap(swap_ctx(shield_summary=narrow)))
    assert nack.reason is NackReason.SHIELD_INFEASIBLE and "outside the observed" in nack.detail


def test_dbus_refuses_packets_built_for_another_embodiment() -> None:
    bus = make_dbus()
    bus.submit(make_goal(k=1, mask=np.ones((8,), dtype=np.bool_)), 0)
    nack = only_feedback(bus.try_swap(swap_ctx()))
    assert nack.reason is NackReason.SPEC_MISMATCH and "mask shape" in nack.detail
    bus.submit(make_goal(k=2), 0)
    with pytest.raises(ValueError, match="z_now"):  # our own side is malformed: fail loudly
        bus.try_swap(swap_ctx(z_now=latent(d=128)))
    # The malformed call consumed nothing: the pending packet is still judged afterwards.
    assert bus.try_swap(swap_ctx(tick=2)).outcome is SwapOutcome.INSTALLED


def test_dbus_flooding_and_slow_polling_never_block() -> None:
    config = DBusConfig(
        kappa_stale=KAPPA,
        min_free_range_m=1.0,
        cortex_timeout_us=2_000_000,
        pending_capacity=4,
        feedback_capacity=2,
    )
    bus = make_dbus(config=config)
    statuses = [bus.submit(make_goal(k=k, ack=9), 0) for k in range(6)]
    assert statuses == [SubmitStatus.ENQUEUED] * 4 + [SubmitStatus.QUEUE_FULL] * 2
    result = bus.try_swap(swap_ctx())  # the cortex never polls its feedback
    assert result.outcome is SwapOutcome.REJECTED
    assert [f.k for f in result.feedback] == [0, 1, 2, 3]  # the fast loop still sees every verdict
    stats = bus.stats()
    assert stats.submit_rejected == 2 and stats.feedback_dropped == 2
    assert stats.refused[NackReason.EPOCH_MISMATCH] == 4
    assert bus.try_swap(swap_ctx(tick=2)).outcome is SwapOutcome.NO_PENDING


def test_dbus_cortical_link_timeout_boundary() -> None:
    bus = make_dbus()  # T_C^max = 2 s, created at t0 = 0
    assert bus.link_age_us(2_000_000) == 2_000_000
    assert not bus.link_expired(2_000_000)
    assert bus.link_expired(2_000_001)  # raise LINK; the fast loop never waits (G4)
    bus.keep_alive(1_500_000)
    assert not bus.link_expired(3_500_000)
    assert bus.link_expired(3_500_001)
    bus.submit(make_goal(k=1), 3_600_000)  # a reply counts as contact
    assert not bus.link_expired(5_600_000)
    assert bus.link_expired(5_600_001)


@pytest.mark.parametrize(
    "bad",
    [
        {"kappa_stale": 0.0},
        {"kappa_stale": math.nan},
        {"min_free_range_m": -0.1},
        {"cortex_timeout_us": 0},
        {"cortex_timeout_us": 2.0e6},
        {"pending_capacity": 0},
        {"feedback_capacity": 0},
    ],
)
def test_dbus_thresholds_are_validated(bad: dict[str, Any]) -> None:
    base: dict[str, Any] = {
        "kappa_stale": 0.5,
        "min_free_range_m": 1.0,
        "cortex_timeout_us": 2_000_000,
    }
    with pytest.raises((ValueError, TypeError)):
        DBusConfig(**{**base, **bad})


# ===========================================================================
# 7. Non-blocking behavior
# ===========================================================================
_BANNED_MODULES = {
    "asyncio",
    "concurrent",
    "multiprocessing",
    "queue",
    "select",
    "selectors",
    "socket",
    "subprocess",
}
_BANNED_NAMES = {
    "Barrier",
    "BoundedSemaphore",
    "Condition",
    "Event",
    "Lock",
    "RLock",
    "Semaphore",
    "acquire",
    "sleep",
    "wait",
}


def _blocking_constructs(source: str) -> list[str]:
    """Names in ``source`` that could make a caller wait."""
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found += [a.name for a in node.names if a.name.split(".")[0] in _BANNED_MODULES]
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in _BANNED_MODULES:
                found.append(node.module or "")
            found += [a.name for a in node.names if a.name in _BANNED_NAMES]
        elif isinstance(node, ast.Attribute):
            if node.attr in _BANNED_NAMES:
                found.append(node.attr)
            if (
                isinstance(node.value, ast.Name)
                and node.value.id == "threading"
                and node.attr != "get_ident"
            ):
                found.append(f"threading.{node.attr}")
        elif isinstance(node, ast.Name) and node.id in _BANNED_NAMES:
            found.append(node.id)
    return found


@pytest.mark.parametrize("module", ["clock.py", "packets.py", "buses.py"])
def test_contracts_layer_contains_no_blocking_primitive(module: str) -> None:
    assert _blocking_constructs((CONTRACTS_DIR / module).read_text(encoding="utf-8")) == []


def test_blocking_primitive_scan_detects_locks_and_sleeps_control() -> None:
    offending = (
        "import threading, time, queue\n"
        "lock = threading.Lock()\n"
        "def push(x):\n"
        "    with lock:\n"
        "        time.sleep(0.001)\n"
        "    lock.acquire()\n"
    )
    found = _blocking_constructs(offending)
    assert {"queue", "Lock", "threading.Lock", "sleep", "acquire"} <= set(found)


def test_fast_loop_runs_to_completion_while_every_consumer_is_stalled() -> None:
    """The cortex floods the D-bus once and then never reads anything; the hippocampus and
    the cortex bridge never drain the I-bus. The fast loop must finish all its ticks."""
    config = DBusConfig(
        kappa_stale=KAPPA,
        min_free_range_m=1.0,
        cortex_timeout_us=2_000_000,
        pending_capacity=4,
        feedback_capacity=2,
    )
    buses = make_busset(config=config)
    cortex = buses.i.subscribe("cortex", capacity=2)
    hippocampus = buses.i.subscribe("hippocampus", capacity=2)
    for k in range(6):  # cortex-side thread: flood, then stall forever
        buses.d.submit(make_goal(k=k, ack=99), 0)
    n_ticks = 5_000
    outcome: dict[str, Any] = {}

    def fast_loop() -> None:
        clock = ManualClock()
        ticker = MultiRateTicker(SCHEDULE)
        z_now = latent()
        holds = 0
        for _ in range(n_ticks):
            event = ticker.step()
            now = clock.set(event.t_nominal_us)
            holds += int(buses.x.read(now).hold)  # brainstem read, every tick
            if event.is_decision:
                buses.x.publish(make_chunk(now), now)
                buses.try_swap(tick=event.n, now_us=now, z_now=z_now, latent_scale=GAMMA_BAR)
                buses.i.raise_interrupt(**interrupt_fields(now))
        outcome["holds"] = holds
        outcome["done"] = True

    worker = threading.Thread(target=fast_loop, daemon=True)
    worker.start()
    worker.join(timeout=60)
    assert not worker.is_alive(), "the fast loop blocked on a stalled consumer"
    assert outcome["done"] is True
    assert outcome["holds"] == 1  # only the very first tick, before any chunk exists
    assert buses.x.stats().published == n_ticks // 2
    # Decisions every 20 ms, T_ref = 100 ms: every fifth attempt is raised.
    assert buses.i.epoch == 500
    assert buses.i.stats().suppressed == 2_000
    assert cortex.dropped == hippocampus.dropped == 498
    latest = buses.i.latest()
    assert latest is not None and latest.j == 500
    dstats = buses.d.stats()
    assert dstats.submit_rejected == 2 and dstats.feedback_dropped == 2
    assert dstats.refused[NackReason.EPOCH_MISMATCH] == 4 and dstats.installed == 0


def test_epoch_fencing_invariant_under_real_concurrency() -> None:
    """A cortex thread answers interrupts while the fast loop keeps raising new ones. For
    every interleaving, an installed packet must carry the epoch current at installation."""
    buses = make_busset(refractory_us=40_000)
    inbox = buses.i.subscribe("cortex", capacity=64)
    clock = ManualClock()
    stop = threading.Event()
    target_installs, max_ticks = 25, 400_000
    installs: list[tuple[int, int]] = []
    violations: list[tuple[int, int]] = []
    refusals: dict[NackReason, int] = {}
    errors: list[BaseException] = []

    def cortex() -> None:
        k = 0
        try:
            while not stop.is_set():
                interrupt = inbox.poll()
                if interrupt is not None:
                    k += 1
                    plan = make_goal(k=k, ack=interrupt.j, t_snap_us=interrupt.t_us, ttl_us=10**12)
                    buses.d.submit(plan, clock.now_us())
                buses.d.poll_feedback()
                time.sleep(0)
        except BaseException as exc:  # surfaced by the assertion below
            errors.append(exc)

    def fast_loop() -> None:
        z_now = latent()
        try:
            for n in range(max_ticks):
                now = clock.set(n * SCHEDULE.delta_b_us)
                if SCHEDULE.is_decision_tick(n):
                    if n % 6 == 0:
                        buses.i.raise_interrupt(**interrupt_fields(now))
                    result = buses.try_swap(tick=n, now_us=now, z_now=z_now, latent_scale=GAMMA_BAR)
                    for record in result.feedback:
                        if record.reason is not None:
                            refusals[record.reason] = refusals.get(record.reason, 0) + 1
                    if result.installed is not None:
                        pair = (result.installed.ack, buses.i.epoch)
                        installs.append(pair)
                        if pair[0] != pair[1]:
                            violations.append(pair)
                        if len(installs) >= target_installs:
                            return
                time.sleep(0)  # the harness yields the GIL; the buses never wait
        except BaseException as exc:
            errors.append(exc)
        finally:
            stop.set()

    old_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    try:
        threads = [threading.Thread(target=cortex), threading.Thread(target=fast_loop)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=120)
        assert not any(thread.is_alive() for thread in threads)
    finally:
        stop.set()
        sys.setswitchinterval(old_interval)
    assert errors == []
    assert violations == []
    assert len(installs) == target_installs  # the invariant was exercised, not vacuous
    assert set(refusals) <= {NackReason.EPOCH_MISMATCH}  # the only way a late answer fails here


# ===========================================================================
# 8. Bus-level scenarios
# ===========================================================================
def test_stale_plan_is_refused_then_a_fresh_interrupt_recovers() -> None:
    buses = make_busset()
    cortex = buses.i.subscribe("cortex")
    hippocampus = buses.i.subscribe("hippocampus")
    z_then = latent(0.0)
    assert buses.i.raise_interrupt(**interrupt_fields(0, z=z_then)).epoch == 1
    first = cortex.poll()
    assert first is not None
    # The cortex deliberates for 1.2 s on its snapshot. Meanwhile the world moves.
    z_moved = z_then.copy()
    z_moved[:200] = 1.0  # D_stale = 0.625 > kappa_stale = 0.5
    plan = make_goal(k=1, ack=first.j, t_snap_us=first.t_us, z_snap=first.z, ttl_us=5_000_000)
    buses.d.submit(plan, 1_200_000)
    refused = buses.try_swap(tick=120, now_us=1_200_000, z_now=z_moved, latent_scale=GAMMA_BAR)
    nack = only_feedback(refused)
    assert refused.outcome is SwapOutcome.REJECTED
    assert nack.reason is NackReason.LATENT_STALE
    assert math.isclose(nack.d_stale, 0.625, rel_tol=1e-12)
    assert refused.raise_fresh_interrupt and buses.d.active() is None
    assert buses.i.outstanding_epoch == 1  # still holding the safe primitive
    # J4: the subcortex raises a fresh interrupt with the current latent.
    assert buses.i.raise_interrupt(**interrupt_fields(1_200_000, z=z_moved)).epoch == 2
    second = cortex.poll()
    assert second is not None and second.j == 2 and float(second.z[0]) == 1.0
    late_answer = make_goal(k=2, ack=1, t_snap_us=1_200_000, z_snap=z_moved)
    fresh_answer = make_goal(k=3, ack=2, t_snap_us=second.t_us, z_snap=second.z)
    buses.d.submit(late_answer, 1_290_000)
    buses.d.submit(fresh_answer, 1_295_000)
    accepted = buses.try_swap(tick=130, now_us=1_300_000, z_now=z_moved, latent_scale=GAMMA_BAR)
    assert accepted.outcome is SwapOutcome.INSTALLED and accepted.installed is fresh_answer
    assert [(f.k, f.reason) for f in accepted.feedback] == [
        (2, NackReason.EPOCH_MISMATCH),
        (3, None),
    ]
    assert buses.d.active() is fresh_answer
    assert buses.i.outstanding_epoch is None  # resolved by a packet with ack == j
    assert [p.j for p in hippocampus.drain()] == [1, 2]  # both episodes reach the log


def _fuzz_bus_traffic(
    dbus_cls: type[DBus], stream: int
) -> tuple[list[str], int, dict[NackReason, int]]:
    """Lockstep fuzz: random interrupts, random cortical delays, random acks, a drifting
    world. Returns the violated install invariants, the installs and the refusals."""
    rng = rng_for(9, stream)
    ibus = IBus(SPEC, refractory_us=T_REF_US)
    dbus = make_dbus(cls=dbus_cls)
    z_now = latent()
    in_flight: list[tuple[int, GoalPacket]] = []
    violations: list[str] = []
    installs = 0
    k = 0
    for n in range(6_000):
        now = n * SCHEDULE.delta_b_us
        if SCHEDULE.is_decision_tick(n):
            z_now = (z_now.astype(np.float64) + rng.normal(0.0, 0.2, SPEC.d_latent)).astype(
                np.float16
            )
            if rng.random() < 0.08:
                ibus.raise_interrupt(**interrupt_fields(now, z=z_now))
            if rng.random() < 0.3:
                k += 1
                current = ibus.epoch
                ack = current if rng.random() < 0.7 else int(rng.integers(0, current + 2))
                ready = now + int(rng.integers(0, 60)) * SCHEDULE.delta_b_us
                ttl = int(rng.integers(5, 80)) * SCHEDULE.delta_b_us
                plan = make_goal(k=k, ack=ack, t_snap_us=now, z_snap=z_now, ttl_us=ttl)
                in_flight.append((ready, plan))
            due = sorted((p for p in in_flight if p[0] <= now), key=lambda p: p[0])
            in_flight = [p for p in in_flight if p[0] > now]
            for _, plan in due:
                dbus.submit(plan, now)
        result = dbus.try_swap(
            SwapContext(tick=n, now_us=now, epoch=ibus.epoch, z_now=z_now, latent_scale=GAMMA_BAR)
        )
        if not SCHEDULE.is_decision_tick(n) and result.outcome is not SwapOutcome.DEFERRED:
            violations.append("acted off a chunk boundary")
        installed = result.installed
        if installed is not None:
            installs += 1
            if installed.ack != ibus.epoch:
                violations.append("epoch")
            if now - installed.t_snap_us > installed.ttl_us:
                violations.append("ttl")
            if latent_staleness(z_now, installed.z_snap, GAMMA_BAR) > KAPPA * (1.0 + 1e-12):
                violations.append("stale")
            if dbus.active() is not installed:
                violations.append("active goal is not the installed packet")
        while dbus.poll_feedback() is not None:
            pass
    return violations, installs, dbus.stats().refused


@pytest.mark.parametrize("stream", [0, 1, 2])
def test_no_superseded_expired_or_stale_plan_is_ever_installed(stream: int) -> None:
    violations, installs, refused = _fuzz_bus_traffic(DBus, stream)
    assert violations == []
    assert installs >= 20  # the invariants were exercised on real installations
    for reason in (NackReason.EPOCH_MISMATCH, NackReason.TTL_EXPIRED, NackReason.LATENT_STALE):
        assert refused[reason] >= 1, reason  # and each refusal path was taken


@pytest.mark.parametrize("stream", [0, 1, 2])
def test_same_traffic_without_fencing_installs_superseded_plans_control(stream: int) -> None:
    violations, _, refused = _fuzz_bus_traffic(UnfencedDBus, stream)
    assert "epoch" in violations
    assert set(violations) == {"epoch"}  # TTL and staleness still hold: only the fence is gone
    assert refused[NackReason.EPOCH_MISMATCH] == 0
