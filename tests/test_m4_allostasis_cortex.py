# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 4 verification: hypothalamic allostasis and the local cortex bridge.

Gates: Proposition 1 (rows P1-a to P1-f), Proposition 3 (rows P3-a to P3-h), Proposition 4
(rows P4-a to P4-f), Eq. (25) by brute force, Eq. (26), the memory budgets of the two target
boards, and the cortex wired over the D-bus and the I-bus (in process and as a worker process).
"""

from __future__ import annotations

import functools
import http.server
import json
import math
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from conftest import rng_for

from brain_vpa.app.assembly import (
    Stack,
    attach_cortex,
    attach_governor,
    build_stack,
    cortex_service,
)
from brain_vpa.association.composer import GoalComposer
from brain_vpa.association.projectors import GoalProjector, LatentSupport
from brain_vpa.basal_ganglia.escalation import LadderConfig
from brain_vpa.brainstem.lc_ne import LcNeConfig, wake_threshold
from brain_vpa.config import BusConfig, StackConfig
from brain_vpa.contracts import (
    AllostaticEnvelope,
    EnergyThermalState,
    InterfaceSpec,
    InterruptCause,
    InterruptPacket,
    ShieldConstraintSummary,
    SpscRing,
    SystemMonotonicClock,
)
from brain_vpa.contracts.rules import (
    CorticalTrace,
    PlanRequest,
    rule_feature_dim,
    rule_feature_labels,
    rule_features,
)
from brain_vpa.contracts.world import ComputeConfig, Pose
from brain_vpa.cortex.backends import (
    BackendUnavailable,
    LlamaCppBackend,
    LlmPlanner,
    OpenAICompatBackend,
    ScriptedBackend,
    TokenBucket,
)
from brain_vpa.cortex.planner import MockCortex, PlanError
from brain_vpa.cortex.prompt import PlanDefaults, extract_json, parse_plan, render_request
from brain_vpa.cortex.text import ClipTextEncoder, HashTextEncoder, TextEncoderUnavailable
from brain_vpa.cortex.worker import plan_and_encode, resolve
from brain_vpa.diencephalon.hypothalamus.barriers import ThermalBarrier, energy_need, price_update
from brain_vpa.diencephalon.hypothalamus.governor import (
    ConfigProfile,
    Governor,
    GovernorConfig,
    GovernorInputs,
)
from brain_vpa.diencephalon.hypothalamus.profiles import planning_profiles
from brain_vpa.diencephalon.hypothalamus.speed import (
    C_B_CONSTANT,
    C_B_CUBIC,
    reaction_time_s,
    safe_speed,
    stopping_distance,
)
from brain_vpa.embodiments.quadrotor import MockQuadrotor
from brain_vpa.models import ModelConfig
from brain_vpa.numerics import KnnScore
from brain_vpa.platform.jetson import (
    ORIN_NANO_SUPER_8GB,
    ORIN_NX_16GB,
    CortexFootprint,
    consolidation_memory_plan,
    device_profile,
    online_memory_plan,
)
from brain_vpa.platform.resources import (
    ActuationPower,
    JetsonSysfsSensor,
    SimulatedPowerThermal,
    ThermalParams,
    energy_step,
    thermal_step,
)
from brain_vpa.platform.traffic import (
    GB,
    MB,
    bandwidth_load,
    cortical_pass_budget,
    roofline_latency_s,
    schedulable,
    weight_traffic_bytes,
)
from brain_vpa.runtime.cortex_link import ProcessCortexLink
from brain_vpa.runtime.governor_loop import free_range_along
from brain_vpa.runtime.lockstep import ThreadedRunner

TOL = 1e-9
VPA = {"encoder": 11.12e6, "selector": 0.79e6, "predictor": 2.79e6, "solver": 3.55e6}
FOREST = np.array([[4.0, 0.5], [6.0, -1.5], [3.0, -2.5], [7.5, 2.0], [-3.0, 3.0], [5.0, 4.0]])
ENVELOPE = AllostaticEnvelope(
    energy_budget_j=5e4, theta_max_c=85.0, v_ref_mps=2.0, time_budget_us=120_000_000
)


# ===========================================================================
# Proposition 1: bandwidth schedulability and the cortical pass budget
# ===========================================================================
def test_fast_loop_traffic_and_planner_caps_rows_P1_a_P1_b() -> None:
    traffic = weight_traffic_bytes(**VPA, euler_steps=2)
    assert f"{traffic / MB:.1f}" == "43.6"
    loop = 50.0 * traffic
    assert f"{loop / GB:.2f}" == "2.18" and f"{100 * loop / (68 * GB):.1f}" == "3.2"
    caps = [
        cortical_pass_budget(
            bandwidth_bytes_per_s=bw * GB,
            other_load_bytes_per_s=loop,
            cortex_params=n,
            cortex_bytes_per_param=2.0,
        )
        for bw, n in ((68, 3e9), (102, 3e9), (270, 7e9))
    ]
    assert (f"{caps[0]:.2f}", f"{caps[1]:.1f}", f"{caps[2]:.1f}") == ("10.97", "16.6", "19.1")
    assert (
        cortical_pass_budget(
            bandwidth_bytes_per_s=1 * GB,
            other_load_bytes_per_s=loop,
            cortex_params=3e9,
            cortex_bytes_per_param=2.0,
        )
        == 0.0
    )
    assert roofline_latency_s(traffic, 68 * GB, flop_s=0.004, overhead_s=0.001) == pytest.approx(
        0.005
    )
    assert roofline_latency_s(traffic, 68 * GB, flop_s=0.0, overhead_s=0.0) == pytest.approx(
        traffic / (68 * GB)
    )


def _fifo_bus(
    rates: np.ndarray, sizes: np.ndarray, bw: float, horizon: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    release = [np.arange(0.0, horizon, 1.0 / f) for f in rates]
    size = [np.full(r.size, b) for r, b in zip(release, sizes, strict=True)]
    rel, siz = np.concatenate(release), np.concatenate(size)
    order = np.argsort(rel, kind="stable")
    rel, siz = rel[order], siz[order]
    service = siz / bw
    done = np.cumsum(service)
    return rel, siz, done + np.maximum.accumulate(rel - (done - service))


def test_bus_schedulability_rows_P1_c_to_P1_f() -> None:
    rng = rng_for(1)
    horizon, worst_floor, worst_cap = 40.0, math.inf, 0.0
    stable, growth, backlog = [], [], []
    for _ in range(60):
        n = int(rng.integers(1, 6))
        rates, bw, raw = (
            rng.uniform(5.0, 200.0, n),
            rng.uniform(40 * GB, 300 * GB),
            rng.uniform(1 * MB, 100 * MB, n),
        )
        for load in (0.98, 1.02):
            sizes = raw * load * bw / float(rates @ raw)
            pairs = list(zip(rates.tolist(), sizes.tolist(), strict=True))
            assert bandwidth_load(pairs) == pytest.approx(load * bw)
            assert schedulable(bandwidth_load(pairs), bw) is (load < 1)
            rel, size, fin = _fifo_bus(rates, sizes, bw, horizon)
            response = fin - rel
            worst_floor = min(worst_floor, float(np.min(response / (size / bw))))
            ratio = float(response.max() / response[rel < horizon / 2].max())
            if load < 1:
                stable.append(ratio)
                used = bandwidth_load(pairs[1:])
                cap = cortical_pass_budget(
                    bandwidth_bytes_per_s=bw,
                    other_load_bytes_per_s=used,
                    cortex_params=sizes[0],
                    cortex_bytes_per_param=1.0,
                )
                assert cap >= rates[0]  # a rate that was just sustained is below the cap
                worst_cap = max(worst_cap, abs(used + cap * sizes[0] - bw) / bw)
            else:
                growth.append(ratio)
                backlog.append((fin[-1] - horizon) / ((load - 1) * horizon))
    assert worst_floor >= 1 - 1e-9  # (i) no transfer is faster than bytes / BW
    assert max(stable) <= 1 + 1e-9  # (ii) below BW the response time is bounded
    assert (
        min(growth) > 1.5 and min(backlog) >= 1 - 1e-9
    )  # above BW the backlog grows without bound
    assert worst_cap < 1e-12  # the planner cap turns Eq. (10) into an equality


def test_token_bucket_keeps_cortical_passes_under_the_budget() -> None:
    bucket, now, consumed = TokenBucket(12.5, burst=4.0), 0, 0
    for _ in range(200):
        wait = bucket.reserve(5, now)
        assert wait is not None
        now += wait + 1_000  # the caller waits before it decodes the slice
        consumed += 5
    assert consumed <= 12.5 * now / 1e6 + 4.0 + 1e-6  # passes <= rate * time + burst
    assert consumed / (now / 1e6) > 0.95 * 12.5  # and the budget is used, not wasted
    denied = TokenBucket(0.0)
    assert denied.reserve(1, 0) is None  # a zero budget forbids decoding
    denied.set_rate(10.0)
    assert denied.reserve(1, 1_000) == 0


# ===========================================================================
# Proposition 3: thermal forward invariance
# ===========================================================================
BASE = {"r_th_k_per_w": 2.0, "c_th_j_per_k": 30.0, "theta_amb_c": 35.0, "theta_max_c": 85.0}
THERMAL_CASES = [
    (1.0, 0.10, (7.0, 15.0, 25.0, 40.0)),
    (1.0, 1.0 / 60.0, (7.0, 15.0, 25.0, 40.0)),  # smallest admissible gain
    (60.0, 1.0, (0.0, 25.0, 40.0)),  # T_g = R C
    (60.0, 1.0, (25.0, 40.0)),  # P_min at its limit
]


def test_thermal_invariance_rows_P3_a_to_P3_e() -> None:
    rng = rng_for(2)
    params = ThermalParams(**BASE)
    over, under, slack, empty = -math.inf, math.inf, math.inf, 0
    for t_g, gamma, modes in THERMAL_CASES:
        barrier = ThermalBarrier(params, gamma, t_g)
        assert barrier.assumption_violations(min(modes)) == ()
        powers = np.array(modes)
        starts = [*np.linspace(35.0, 85.0, 11), *rng.uniform(35.0, 85.0, 20)]
        for policy in ("random", "largest", "at cap"):
            for theta0 in starts:
                theta, h0 = float(theta0), 85.0 - float(theta0)
                for t in range(1, 301):
                    cap = barrier.cap_w(theta)
                    admissible = powers[powers <= cap + TOL]
                    if admissible.size == 0:
                        empty += 1
                        break
                    heat = {
                        "random": rng.choice(admissible),
                        "largest": admissible.max(),
                        "at cap": cap,
                    }[policy]
                    theta = thermal_step(theta, float(heat), t_g, params)
                    over, under = max(over, theta - 85.0), min(under, theta - 35.0)
                    slack = min(slack, (85.0 - theta) - (1 - gamma) ** t * h0)
    assert over <= TOL and under >= -TOL  # P3-a, P3-b
    assert slack >= -TOL and empty == 0  # P3-c, P3-d
    barrier, theta, deviation = ThermalBarrier(params, 0.10, 1.0), 40.0, 0.0
    for _ in range(200):  # P3-e: heat held at the cap attains the geometric bound
        h = 85.0 - theta
        theta = thermal_step(theta, barrier.cap_w(theta), 1.0, params)
        deviation = max(deviation, abs((85.0 - theta) - 0.9 * h))
    assert deviation < TOL
    assert barrier.cap_w(60.0, theta_max_c=70.0) < barrier.cap_w(
        60.0
    )  # an envelope can only tighten
    assert barrier.cap_w(60.0, theta_max_c=95.0) == barrier.cap_w(60.0)


def test_thermal_controls_rows_P3_f_to_P3_h() -> None:
    params = ThermalParams(**BASE)
    theta = 60.0
    for _ in range(2_000):
        theta = thermal_step(theta, 40.0, 1.0, params)
    assert theta - 85.0 > 1.0  # P3-f: 40 W held with the cap ignored exceeds the limit
    weak = ThermalBarrier(params, 0.5 / 60.0, 1.0)
    assert weak.cap_w(35.0) < weak.sustainable_w  # P3-g: gain below its lower limit
    assert "gamma_Theta" in weak.assumption_violations(7.0)[0]
    slow = ThermalBarrier(params, 1.0, 90.0)
    assert thermal_step(60.0, 0.0, 90.0, params) < 35.0  # P3-h: T_g = 1.5 R C undershoots ambient
    assert slow.assumption_violations(7.0)[0] == "T_g exceeds R_th C_th"
    hot = ThermalBarrier(params, 0.1, 1.0).assumption_violations(30.0)
    assert hot == ("the lowest-power configuration is not sustainable",)
    with pytest.raises(ValueError, match="Proposition 3 does not apply"):
        _governor(barrier=weak)


# ===========================================================================
# Proposition 4: compute-aware safe speed
# ===========================================================================
def _simulate_stop(
    v0: float,
    t_age: float,
    t_dead: float,
    t_lag: float,
    a_max: float,
    cubic: bool,
    dt: float = 1e-3,
) -> float:
    if v0 == 0.0:
        return 0.0
    duration = (1.5 if cubic else 1.0) * v0 / a_max

    def command(s: float) -> float:
        if not cubic:
            return max(v0 - a_max * s, 0.0)
        q = min(max(s / duration, 0.0), 1.0)
        return v0 * (1.0 - 3.0 * q * q + 2.0 * q**3)

    steps = math.ceil((t_age + t_dead + duration + 40.0 * t_lag) / dt) + 1
    decay = math.exp(-dt / t_lag) if t_lag > 0 else 0.0
    x, v = 0.0, v0
    for i in range(steps):
        s = (i + 0.5) * dt - t_age - t_dead
        u = v0 if s <= 0 else command(s)
        x += u * dt + ((v - u) * t_lag * (1.0 - decay) if t_lag > 0 else 0.0)
        v = u + (v - u) * decay
        assert v >= -1e-12
    return x


def test_stopping_distance_against_integrated_delays_row_P4_a() -> None:
    delays = (
        (0.045, 0.24, 0.5),
        (0.2, 0.24, 0.5),
        (0.0, 0.0, 0.5),
        (0.045, 0.24, 0.0),
        (0.1, 0.05, 0.05),
        (0.0, 0.0, 0.0),
    )
    worst = 0.0
    for cubic, c_b in ((False, C_B_CONSTANT), (True, C_B_CUBIC)):
        for v0 in (0.0, 0.5, 2.0, 5.0):
            for t_age, t_dead, t_lag in delays:
                simulated = _simulate_stop(v0, t_age, t_dead, t_lag, 3.0, cubic)
                worst = max(
                    worst, abs(simulated - stopping_distance(v0, t_age + t_dead + t_lag, 3.0, c_b))
                )
    assert worst <= 1e-4


def test_speed_caps_rows_P4_b_to_P4_f() -> None:
    a_max, c_b, margin = 3.0, 0.75, 0.55
    t_r = reaction_time_s(45_000, 240_000, 500_000)
    assert t_r == pytest.approx(0.785)
    caps = [safe_speed(t_r, d - margin, a_max, c_b) for d in (3.5, 8.0)]
    for cap, d in zip(caps, (3.5, 8.0), strict=True):  # P4-b: the cap is the root of Eq. (23)
        assert stopping_distance(cap, t_r, a_max, c_b) == pytest.approx(d - margin, abs=1e-12)
        assert stopping_distance(cap * (1 + 1e-6), t_r, a_max, c_b) > d - margin
    assert _simulate_stop(caps[0], 0.045, 0.24, 0.5, a_max, True) == pytest.approx(
        2.95, abs=1e-4
    )  # P4-c
    assert _simulate_stop(caps[0] * 1.02, 0.045, 0.24, 0.5, a_max, True) > 2.95  # "only if"
    assert [f"{v:.2f}" for v in caps] == ["2.21", "4.11"]  # P4-d
    assert [f"{safe_speed(0.53, d - margin, a_max, c_b):.2f}" for d in (3.5, 8.0)] == [
        "2.53",
        "4.50",
    ]  # P4-e
    slow = reaction_time_s(200_000, 240_000, 500_000)
    assert [f"{safe_speed(slow, d - margin, a_max, c_b):.2f}" for d in (3.5, 8.0)] == [
        "2.04",
        "3.89",
    ]  # P4-f
    assert safe_speed(t_r, 0.0, a_max, c_b) == 0.0 and safe_speed(t_r, -1.0, a_max, c_b) == 0.0
    with pytest.raises(ValueError):
        reaction_time_s(-1, 0, 0)


# ===========================================================================
# The governor (Eqs. 25-26)
# ===========================================================================
def _profile(
    mode: str,
    power: float,
    *,
    q: float = 0.0,
    age_us: int = 45_000,
    l99_us: int = 12_000,
    k: int = 2,
    heads: int = 5,
    divider: int = 1,
    bw: float = 68 * GB,
    traffic: float = 43.4 * MB,
) -> ConfigProfile:
    return ConfigProfile(
        chi=ComputeConfig(power_mode=mode, euler_steps=k, ensemble_heads=heads, decision_divider=divider),
        power_w=power, quality_loss=q, t_age_us=age_us, l99_us=l99_us, bandwidth_bytes_per_s=bw, traffic_bytes=traffic,
    )  # fmt: skip


PROFILES = (
    _profile("7W", 4.0, q=0.25, age_us=200_000, l99_us=38_000, k=1, heads=3, divider=2),
    _profile("15W", 9.0, q=0.05, age_us=80_000, l99_us=18_000),
    _profile("25W", 15.0, q=0.0, age_us=45_000, l99_us=11_000, bw=102 * GB),
)


def _governor(
    *,
    profiles: tuple[ConfigProfile, ...] = PROFILES,
    barrier: ThermalBarrier | None = None,
    cfg: GovernorConfig | None = None,
    actuation: ActuationPower | None = None,
) -> Governor:
    return Governor(
        profiles,
        barrier or ThermalBarrier(ThermalParams(**BASE), 0.1, 0.5),
        actuation or ActuationPower(p0_w=150.0, k_w_s2_per_m2=4.0),
        cfg or GovernorConfig(),
        decision_period_us=20_000,
        wake_threshold=functools.partial(wake_threshold, LcNeConfig()),
    )


def _inputs(**overrides: Any) -> GovernorInputs:
    fields: dict[str, Any] = {"t_us": 0, "energy_j": 2e5, "theta_c": 45.0, "free_range_m": 2.95}
    fields.update(overrides)
    return GovernorInputs(**fields)


def test_governor_picks_the_argmin_of_eq25_by_brute_force() -> None:
    rng = rng_for(25)
    for _ in range(150):
        governor = _governor()
        governor.mu_e = float(rng.choice([0.0, 10 ** rng.uniform(-4, -1)]))
        mu = governor.mu_e
        inputs = _inputs(
            energy_j=float(rng.uniform(300.0, 3_000.0)),
            theta_c=float(rng.uniform(36.0, 84.9)),
            free_range_m=float(rng.uniform(0.0, 9.0)),
            cortex_awake=bool(rng.random() < 0.5),
            e_reserve_j=float(rng.uniform(0.0, 200.0)),
            e_need_j=0.0,
            v_ref_mps=float(rng.uniform(0.5, 3.0)),
        )
        step = governor.step(
            GovernorInputs(**{**_as_dict(inputs), "e_need_j": inputs.energy_j - inputs.e_reserve_j})
        )
        assert governor.mu_e == pytest.approx(mu)  # need == margin leaves the price where it was
        awake = inputs.cortex_awake and step.cortex_allowed
        best = math.inf
        for index in step.feasible:
            profile = PROFILES[index]
            bound = governor._best_speed(profile, inputs, awake)
            assert bound is not None
            heat = profile.power_w + (8.0 if awake else 0.0)
            assert heat <= governor._barrier.cap_w(inputs.theta_c) + TOL  # thermal barrier
            assert profile.l99_us <= 20_000 * profile.chi.decision_divider  # latency deadline
            spare = (inputs.energy_j - inputs.e_reserve_j) / 0.5 - heat
            v_hi = min(
                governor.speed_bound(profile, inputs.free_range_m),
                math.sqrt(max(spare - 150.0, 0.0) / 4.0),
            )
            for v in np.linspace(0.0, v_hi, 400):
                best = min(best, governor.objective(profile, float(v), inputs.v_ref_mps))
        if step.settings.budget_infeasible:
            assert step.feasible == () and step.settings.speed_cap_mps == 0.0
        else:
            assert step.objective <= best + 1e-9  # no grid point beats the closed form
            assert (
                step.settings.speed_cap_mps
                <= governor.speed_bound(step.profile, inputs.free_range_m) + TOL
            )


def _as_dict(inputs: GovernorInputs) -> dict[str, Any]:
    return {name: getattr(inputs, name) for name in inputs.__dataclass_fields__}


SMALL_SINK = {**BASE, "r_th_k_per_w": 8.0}  # sustains 6.25 W: only the 7 W configuration


def test_governor_couples_compute_age_to_the_speed_cap() -> None:
    governor = _governor(barrier=ThermalBarrier(ThermalParams(**SMALL_SINK), 0.1, 0.5))
    cool = governor.step(_inputs(theta_c=45.0))
    assert cool.profile.chi.power_mode == "25W"
    assert cool.settings.speed_cap_mps == pytest.approx(safe_speed(0.785, 2.95, 3.0, 0.75))
    # Close to the limit the thermal cap admits only the 7 W configuration: the decision age
    # grows to 0.2 s and the speed cap falls with it (2.21 -> 2.04 m/s, as in Proposition 4).
    hot = governor.step(_inputs(theta_c=84.9))
    assert hot.feasible == (0,) and hot.profile.chi.power_mode == "7W"
    assert hot.settings.chi.decision_divider == 2 and hot.settings.chi.euler_steps == 1
    assert hot.settings.speed_cap_mps == pytest.approx(safe_speed(0.94, 2.95, 3.0, 0.75))
    assert (f"{cool.settings.speed_cap_mps:.2f}", f"{hot.settings.speed_cap_mps:.2f}") == (
        "2.21",
        "2.04",
    )
    open_air = governor.step(_inputs(free_range_m=math.inf)).settings.speed_cap_mps
    assert open_air == pytest.approx(
        safe_speed(0.785, 7.45, 3.0, 0.75)
    )  # clipped to the sensing range
    assert governor.step(_inputs(free_range_m=0.0)).settings.speed_cap_mps == 0.0


def test_governor_caps_the_cortex_and_never_the_fast_loop() -> None:
    governor = _governor()
    step = governor.step(_inputs())
    load = governor.fast_load(step.profile)
    assert load == pytest.approx(50.0 * 43.4 * MB)
    passes = step.settings.cortical_passes_per_s
    assert load + passes * 3.0e9 * 0.5 == pytest.approx(0.8 * 102 * GB)  # Eq. (10) with margin eta
    # An awake cortex whose heat fits no configuration is denied compute; the fast loop keeps
    # the configuration it would have had with the cortex asleep.
    tight = _governor(barrier=ThermalBarrier(ThermalParams(**SMALL_SINK), 0.1, 0.5))
    warm = _inputs(theta_c=84.9)
    asleep = tight.step(warm)
    awake = tight.step(GovernorInputs(**{**_as_dict(warm), "cortex_awake": True}))
    assert asleep.cortex_allowed and not awake.cortex_allowed
    assert awake.settings.cortical_passes_per_s == 0.0 and not awake.settings.budget_infeasible
    assert awake.settings.chi == asleep.settings.chi and awake.heat_w == asleep.heat_w == 4.0
    starved = _governor(profiles=(_profile("7W", 4.0, traffic=2.0 * GB),))
    assert starved.step(_inputs()).settings.budget_infeasible  # the loop alone exceeds eta BW


def test_governor_holds_the_thermal_limit_in_closed_loop() -> None:
    params = ThermalParams(**SMALL_SINK)
    governor = _governor(barrier=ThermalBarrier(params, 0.1, 0.5))
    theta, energy, peak, denied = 80.0, 5e5, 0.0, 0
    for t in range(2_000):
        step = governor.step(
            _inputs(t_us=t * 500_000, theta_c=theta, energy_j=energy, cortex_awake=True)
        )
        assert step.heat_w <= step.thermal_cap_w + TOL and not step.settings.budget_infeasible
        denied += int(not step.cortex_allowed)
        theta = thermal_step(theta, step.heat_w, 0.5, params)
        peak = max(peak, theta)
    assert peak <= 85.0 + TOL and theta > 80.0  # it runs warm, and never above the limit
    assert 0 < denied < 2_000  # the cortex is duty-cycled by the barrier


def test_energy_price_rises_before_a_deficit_exists_eq26() -> None:
    assert price_update(0.0, eta_e=1e-6, e_need_j=9_000.0, e_margin_j=10_000.0) == 0.0
    assert price_update(0.0, eta_e=1e-6, e_need_j=12_000.0, e_margin_j=10_000.0) == pytest.approx(
        2e-3
    )
    need = energy_need(
        [(150.0, 15.0, 20.0), (170.0, 15.0, 10.0)],
        wake_rate_hz=0.05,
        t_remaining_s=30.0,
        e_wake_j=30.0,
    )
    assert need == pytest.approx(165.0 * 20 + 185.0 * 10 + 0.05 * 30 * 30)
    governor = _governor(cfg=GovernorConfig(eta_e=1e-6))
    prices, caps, thresholds = [], [], []
    for _ in range(6):  # the margin (20 kJ) is positive throughout: no deficit
        step = governor.step(
            _inputs(energy_j=30_000.0, e_reserve_j=10_000.0, e_need_j=24_000.0, free_range_m=7.45)
        )
        prices.append(step.settings.mu_e)
        caps.append(step.settings.speed_cap_mps)
        thresholds.append(step.settings.theta_w)
    assert prices == sorted(prices) and prices[0] == pytest.approx(4e-3)
    assert (
        caps == sorted(caps, reverse=True) and caps[-1] < caps[0]
    )  # slower before energy runs short
    assert thresholds == sorted(thresholds)
    assert thresholds[-1] == pytest.approx(2.0 + 1.0 * prices[-1] * 30.0)  # Eq. (27)
    governor.mu_e = 0.05  # at a high price the speed is the interior optimum of Eq. (25)
    priced = governor.step(
        _inputs(energy_j=30_000.0, e_reserve_j=10_000.0, e_need_j=20_000.0, free_range_m=7.45)
    )
    assert priced.settings.mu_e == pytest.approx(0.05)
    assert priced.settings.speed_cap_mps == pytest.approx(1.0 / (2 * 0.05 * 0.5 * 4.0 * 2.0))
    for _ in range(40):
        step = governor.step(_inputs(energy_j=30_000.0, e_reserve_j=10_000.0, e_need_j=0.0))
    assert (
        step.settings.mu_e == 0.0 and step.settings.theta_w == 2.0
    )  # [.]_+ keeps the price non-negative
    broke = governor.step(_inputs(energy_j=60.0, e_reserve_j=0.0))
    assert broke.settings.budget_infeasible and broke.settings.speed_cap_mps == 0.0


def test_sleep_pressure_schedules_consolidation_only_when_idle_and_cool() -> None:
    governor = _governor()
    assert not governor.step(_inputs(sleep_pressure=80.0, idle=False)).settings.consolidation_due
    assert not governor.step(_inputs(sleep_pressure=10.0, idle=True)).settings.consolidation_due
    assert not governor.step(
        _inputs(sleep_pressure=80.0, idle=True, theta_c=80.0)
    ).settings.consolidation_due
    assert governor.step(_inputs(sleep_pressure=80.0, idle=True)).settings.consolidation_due


def test_planning_profiles_and_resource_models() -> None:
    profiles = planning_profiles(
        ORIN_NANO_SUPER_8GB,
        encoder=11.17e6,
        selector=0.67e6,
        predictor=2.72e6,
        solver=3.57e6,
        n_ensemble=5,
    )
    assert len(profiles) == 3 * 2 * 2 * 2
    full = next(p for p in profiles if p.chi == ComputeConfig("25W", 2, 5, 1))
    assert (
        full.traffic_bytes == pytest.approx(43.4 * MB, rel=2e-3)
        and full.bandwidth_bytes_per_s == 102 * GB
    )
    assert full.l99_us <= 20_000 and full.t_age_us > full.l99_us and full.quality_loss == 0.0
    low = next(p for p in profiles if p.chi == ComputeConfig("7W", 1, 3, 2))
    assert (
        low.traffic_bytes < full.traffic_bytes
        and low.quality_loss > 0
        and low.power_w < full.power_w
    )
    assert energy_step(1_000.0, 150.0, 20.0, 0.5) == pytest.approx(915.0)  # Eq. (19)
    assert thermal_step(45.0, 15.0, 0.5, ThermalParams(**BASE)) == pytest.approx(
        45.0 + 0.5 / 30.0 * (15.0 - 5.0)
    )
    sim = SimulatedPowerThermal(
        ThermalParams(**BASE), ActuationPower(), energy_j=1_000.0, theta_c=45.0
    )
    sim.advance(0.5, speed_mps=1.0, heat_w=15.0)
    assert sim.read().energy_j == pytest.approx(1_000.0 - 0.5 * (154.0 + 15.0))
    assert (
        device_profile("jetson-orin-nx-16gb") is ORIN_NX_16GB
        and ORIN_NX_16GB.mode("40W").budget_w == 40.0
    )
    with pytest.raises(KeyError):
        ORIN_NANO_SUPER_8GB.mode("40W")


def test_memory_budgets_of_the_two_boards() -> None:
    fast, adapters = 18.13e6, 4 * 251_296
    int4 = online_memory_plan(
        ORIN_NANO_SUPER_8GB,
        fast_loop_params=fast,
        adapter_params=adapters,
        cortex=CortexFootprint(bits_per_param=4.0),
    )
    assert (
        int4.fits
        and int4.total_bytes <= 5.5 * GB
        and int4.items["cortical VLM weights"] == pytest.approx(1.65 * GB)
    )
    assert int4.items["fast loop weights (FP16)"] == pytest.approx(2 * (fast + adapters))
    fp16 = online_memory_plan(
        ORIN_NANO_SUPER_8GB, fast_loop_params=fast, cortex=CortexFootprint(bits_per_param=16.0)
    )
    assert not fp16.fits  # a 3B FP16 planner does not fit an 8 GB board: quantise the cortex only
    with pytest.raises(MemoryError, match=r"limit is 5\.50 GB"):
        fp16.require()
    for bits in (8.0, 16.0):
        assert online_memory_plan(
            ORIN_NX_16GB, fast_loop_params=fast, cortex=CortexFootprint(bits_per_param=bits)
        ).fits
    # Docked: the planner is unloaded, and what it occupied covers replay and adapter training.
    docked = consolidation_memory_plan(
        ORIN_NANO_SUPER_8GB,
        fast_loop_params=fast,
        adapter_params=251_296,
        replay_latents=180_000,
        record_bytes=512,
    )
    assert docked.fits and "cortical VLM weights" not in docked.items
    assert docked.total_bytes - int4.items["system and GPU runtime"] < CortexFootprint().total_bytes


def test_jetson_sysfs_sensor_reads_a_sysfs_tree(tmp_path: Path) -> None:
    for i, (kind, milli) in enumerate(
        (("cpu-thermal", 51_500), ("gpu-thermal", 63_250), ("pmic-die", 99_000))
    ):
        zone = tmp_path / f"thermal_zone{i}"
        zone.mkdir()
        (zone / "type").write_text(kind + "\n")
        (zone / "temp").write_text(f"{milli}\n")
    (tmp_path / "in1_input").write_text("5000\n")
    (tmp_path / "curr1_input").write_text("2400\n")
    sensor = JetsonSysfsSensor(
        lambda: 12_345.0,
        thermal_root=tmp_path,
        rails=[
            (tmp_path / "in1_input", tmp_path / "curr1_input"),
            (tmp_path / "missing", tmp_path / "missing"),
        ],
    )
    state = sensor.read()
    assert (
        state.theta_c == pytest.approx(63.25) and state.energy_j == 12_345.0
    )  # hottest selected zone
    assert sensor.power_w() == pytest.approx(12.0)
    with pytest.raises(RuntimeError, match="no readable thermal zone"):
        JetsonSysfsSensor(lambda: 0.0, thermal_root=tmp_path / "nowhere").read()


def test_free_range_follows_the_direction_of_travel(spec: InterfaceSpec) -> None:
    free = np.full(spec.n_sectors, 8.0, dtype=np.float32)
    ahead = spec.n_sectors // 2  # the sector that contains azimuth 0
    free[ahead] = 2.0
    free[0] = 0.4  # something close behind
    summary = ShieldConstraintSummary(
        np.zeros((0, 3), dtype=np.float32), free, -math.pi, math.pi, False
    )
    assert free_range_along(summary, np.array([1.0, 0.0, 0.0])) == pytest.approx(2.0)
    assert free_range_along(summary, np.array([0.0, 1.0, 0.0])) == pytest.approx(8.0)
    assert free_range_along(summary, np.array([0.0, 0.0, 0.0])) == pytest.approx(
        0.4
    )  # hovering: all sectors
    assert free_range_along(None, np.array([1.0, 0.0, 0.0])) == math.inf


# ===========================================================================
# Cortex: text codes, prompt, parsing, backends
# ===========================================================================
def test_hash_text_encoder_is_deterministic_and_unit_norm(tmp_path: Path) -> None:
    encoder = HashTextEncoder(512)
    a, b = encoder.encode("fly to waypoint 3"), encoder.encode("fly to waypoint 4")
    c = encoder.encode("land on the charging pad")
    assert (
        a.shape == (512,)
        and a.dtype == np.float32
        and np.linalg.norm(a) == pytest.approx(1.0, abs=1e-6)
    )
    assert np.array_equal(a, HashTextEncoder(512).encode("Fly to WAYPOINT 3"))
    assert float(a @ b) > float(a @ c)  # shared words give correlated codes
    assert not np.array_equal(a, HashTextEncoder(512, seed=1).encode("fly to waypoint 3"))
    assert np.linalg.norm(encoder.encode("")) == pytest.approx(1.0)
    with pytest.raises(TextEncoderUnavailable, match="weights not found"):
        ClipTextEncoder(tmp_path / "missing.pt")


def _interrupt(
    spec: InterfaceSpec,
    *,
    cause: InterruptCause = InterruptCause.BLOCKED,
    m: int = 2,
    free: np.ndarray | None = None,
) -> InterruptPacket:
    ranges = (
        np.full(spec.n_sectors, 3.0, dtype=np.float32) if free is None else free.astype(np.float32)
    )
    return InterruptPacket(
        j=4, cause=cause, t_us=1_000_000, z=np.full(spec.d_latent, 0.25, dtype=np.float16), m=m,
        sigma_bar_window=np.full(spec.sigma_window, 0.2, dtype=np.float32),
        b=ShieldConstraintSummary(np.zeros((0, 3), dtype=np.float32), ranges, -math.pi, math.pi, True),
        keyframes=(), energy_thermal=EnergyThermalState(energy_j=42_000.0, theta_c=61.0),
    )  # fmt: skip


def _request(spec: InterfaceSpec, *, interrupt: InterruptPacket | None = None) -> PlanRequest:
    z = np.full(spec.d_latent, 0.25, dtype=np.float16)
    pose = Pose(np.array([1.0, 2.0, 1.5]), 0.0)
    if interrupt is None:
        return PlanRequest("survey the orchard", 0, 0, z, pose=pose)
    return PlanRequest(
        "survey the orchard", interrupt.j, interrupt.t_us, interrupt.z, interrupt, pose
    )


GOOD_PLAN = {
    "milestones": [
        {
            "description": "sidestep left",
            "waypoint": [1.0, 3.5, 1.5, 0.0],
            "dwell_timeout_s": 8,
            "state_bands": {"altitude": [1.0, 2.0]},
        },
        {"description": "continue to the gate", "waypoint": [6.0, 3.5, 1.5, 0.0]},
    ],
    "enabled_primitives": [0, 2, 2],
    "shield_param_index": 1,
    "ttl_s": 4,
    "envelope": {"energy_budget_j": 9000, "theta_max_c": 80, "v_ref_mps": 1.5, "time_budget_s": 40},
    "rule": {
        "id": "sidestep-when-boxed",
        "guard": [[{"feature": "min_free_range_m", "max": 1.2}, {"feature": "m", "min": 1}]],
        "steps": [{"primitive": 2, "milestone": 0}],
        "priority": 3,
    },
}


def test_request_rendering_and_strict_plan_parsing(spec: InterfaceSpec) -> None:
    labels = rule_feature_labels(spec)
    assert len(labels) == rule_feature_dim(spec) and labels[spec.d_state : spec.d_state + 3] == (
        "m",
        "min_free_range_m",
        "retrace_available",
    )
    request = _request(spec, interrupt=_interrupt(spec))
    prompt = render_request(
        request, spec, ("hover", "forward", "sidestep", "climb", "descend", "yaw")
    )
    for needle in (
        "cause=BLOCKED",
        "epoch=4",
        "milestone 2",
        "2=sidestep",
        "42.0 kJ",
        "x=1.00 m",
        "JSON",
    ):
        assert needle in prompt
    assert "mission start" in render_request(_request(spec), spec)
    defaults = PlanDefaults(envelope=ENVELOPE)
    reply = 'Sure. {"note": "braces } in strings"} is not it... ' + json.dumps(GOOD_PLAN) + " Done."
    assert extract_json('x {"a": {"b": "}"}} y') == {"a": {"b": "}"}}
    with pytest.raises(PlanError, match="milestones"):
        parse_plan(reply, spec, request, defaults)  # the first object is not a plan
    plan = parse_plan(
        "```json\n" + json.dumps(GOOD_PLAN) + "\n```", spec, request, defaults, tokens=77
    )
    assert [m.description for m in plan.milestones] == ["sidestep left", "continue to the gate"]
    assert (
        plan.milestones[0].waypoint == (1.0, 3.5, 1.5, 0.0)
        and plan.milestones[0].dwell_timeout_us == 8_000_000
    )
    assert (
        plan.milestones[1].dwell_timeout_us == defaults.dwell_timeout_us
        and plan.milestones[1].precondition is None
    )
    band = plan.milestones[0].precondition
    state = np.zeros(spec.d_state, dtype=np.float32)
    assert band is not None and not band.holds(state)
    state[8] = 1.5
    assert band.holds(state)
    assert (
        plan.enabled_primitives == (0, 2)
        and plan.shield_param_index == 1
        and plan.ttl_us == 4_000_000
    )
    assert (
        plan.envelope.v_ref_mps == 1.5
        and plan.envelope.time_budget_us == 40_000_000
        and plan.tokens == 77
    )
    rule = plan.rule
    assert (
        rule is not None
        and rule.cause is InterruptCause.BLOCKED
        and rule.steps == ((2, 0),)
        and rule.priority == 3
    )
    summary = request.interrupt.b if request.interrupt else None
    assert summary is not None
    features = rule_features(state, 2, summary)
    assert not rule.guard.holds(features)  # min free range is 3.0 m
    features[spec.d_state + 1] = 1.0
    assert rule.guard.holds(features)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda p: p.update(milestones=[]), "non-empty list"),
        (lambda p: p["milestones"][0].pop("waypoint"), "waypoint is required"),
        (lambda p: p["milestones"][0].update(waypoint=[1, 2, 3]), "must have 4 numbers"),
        (lambda p: p["milestones"][0].update(waypoint=[1, 2, 3, float("nan")]), "finite number"),
        (
            lambda p: p["milestones"][0].update(state_bands={"warp_factor": [0, 1]}),
            "unknown state label",
        ),
        (lambda p: p.update(enabled_primitives=[0, 6]), "out of range"),
        (lambda p: p.update(shield_param_index=9), "out of range"),
        (lambda p: p["rule"]["steps"][0].update(milestone=2), "out of range"),
        (lambda p: p["rule"]["guard"][0][0].update(feature="vibes"), "unknown guard feature"),
        (lambda p: p["envelope"].update(v_ref_mps=-1), "invalid envelope"),
        (lambda p: p.update(milestones=[p["milestones"][0]] * 17), "at most 16"),
    ],
)
def test_malformed_plans_are_rejected(spec: InterfaceSpec, mutate: Any, message: str) -> None:
    plan = json.loads(json.dumps(GOOD_PLAN))
    mutate(plan)
    with pytest.raises(PlanError, match=message):
        parse_plan(
            json.dumps(plan),
            spec,
            _request(spec, interrupt=_interrupt(spec)),
            PlanDefaults(envelope=ENVELOPE),
        )


def test_plans_without_json_or_rules_without_interrupt_are_rejected(spec: InterfaceSpec) -> None:
    defaults = PlanDefaults(envelope=ENVELOPE)
    with pytest.raises(PlanError, match="no JSON object"):
        parse_plan("I would fly north.", spec, _request(spec), defaults)
    with pytest.raises(PlanError, match="only be proposed in answer to an interrupt"):
        parse_plan(json.dumps(GOOD_PLAN), spec, _request(spec), defaults)


def test_llm_planner_repairs_once_throttles_and_gives_up(spec: InterfaceSpec) -> None:
    defaults = PlanDefaults(envelope=ENVELOPE)
    request = _request(spec, interrupt=_interrupt(spec))
    good = json.dumps(GOOD_PLAN)
    backend = ScriptedBackend(["I think we should go left.", good])
    clock = [0]

    def sleep(seconds: float) -> None:
        clock[0] += round(seconds * 1e6)

    planner = LlmPlanner(
        backend,
        spec,
        defaults,
        pass_budget=lambda: 40.0,
        slice_tokens=16,
        clock_us=lambda: clock[0],
        sleep_s=sleep,
    )
    plan = planner.plan(request)
    assert len(plan.milestones) == 2 and plan.tokens > len(good) // 4
    assert "previous reply was rejected: the reply contains no JSON object" in backend.prompts[-1]
    passes = planner.bucket.passes
    assert plan.tokens <= passes <= 40.0 * clock[0] / 1e6 + 8.0 + 1e-6  # Proposition 1
    assert planner.waited_us > 0
    hopeless = LlmPlanner(ScriptedBackend(["no", "still no"]), spec, defaults, sleep_s=sleep)
    with pytest.raises(PlanError, match="no valid plan after 2 attempts"):
        hopeless.plan(request)
    assert hopeless.failures == 1
    denied = LlmPlanner(
        ScriptedBackend([good]), spec, defaults, pass_budget=lambda: 0.0, sleep_s=sleep
    )
    with pytest.raises(PlanError, match="denied cortical compute"):
        denied.plan(request)


class _CompletionHandler(http.server.BaseHTTPRequestHandler):
    """A stand-in for ``llama-server``: continues ``reply`` after the prompt ``base``."""

    reply = json.dumps(GOOD_PLAN)
    base = ""
    seen: list[dict[str, Any]] = []  # noqa: RUF012

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).seen.append({"path": self.path, **body})
        produced = body["prompt"][len(self.base) :]
        piece = self.reply[len(produced) : len(produced) + 4 * body["max_tokens"]]
        done = len(produced) + len(piece) >= len(self.reply)
        payload = {
            "choices": [{"text": piece, "finish_reason": "stop" if done else "length"}],
            "usage": {"completion_tokens": max(1, len(piece) // 4)},
        }
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: Any) -> None:
        return


def test_openai_compatible_loopback_backend(spec: InterfaceSpec) -> None:
    request = _request(spec, interrupt=_interrupt(spec))
    _CompletionHandler.base = render_request(request, spec)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _CompletionHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        backend = OpenAICompatBackend(f"http://127.0.0.1:{port}", model="planner-int4")
        first = backend.complete(_CompletionHandler.base, max_tokens=8)
        assert (
            first.text == _CompletionHandler.reply[:32] and first.tokens == 8 and not first.finished
        )
        seen = _CompletionHandler.seen[-1]
        assert seen["path"] == "/v1/completions" and seen["model"] == "planner-int4"
        assert seen["temperature"] == 0.0 and seen["max_tokens"] == 8
        planner = LlmPlanner(backend, spec, PlanDefaults(envelope=ENVELOPE), slice_tokens=32)
        plan = planner.plan(request)  # decoded in slices over HTTP, then parsed
        assert len(plan.milestones) == 2 and plan.rule is not None
        assert len(_CompletionHandler.seen) >= 1 + len(_CompletionHandler.reply) // (4 * 32)
    finally:
        server.shutdown()
        server.server_close()
    with pytest.raises(BackendUnavailable, match="failed"):
        OpenAICompatBackend(f"http://127.0.0.1:{port}", timeout_s=0.5).complete("x", max_tokens=1)
    for remote in ("http://192.168.1.20:8080", "https://api.example.com", "ftp://127.0.0.1"):
        with pytest.raises(BackendUnavailable):
            OpenAICompatBackend(remote)  # the cortex must run on the device
    assert OpenAICompatBackend("http://localhost:1") and OpenAICompatBackend("http://[::1]:1")
    with pytest.raises(BackendUnavailable, match="model file not found"):
        LlamaCppBackend("/nonexistent/planner-q4_k_m.gguf")


# ===========================================================================
# Mock cortex and goal composition
# ===========================================================================
def test_mock_cortex_plans_a_detour_towards_the_freest_sector(spec: InterfaceSpec) -> None:
    cortex = MockCortex(
        [(4.0, 0.0, 1.5, 0.0), (8.0, 0.0, 1.5, 0.0)],
        detour_primitive=2,
        n_rule_features=rule_feature_dim(spec),
        min_free_index=spec.d_state + 1,
    )
    first = cortex.plan(_request(spec))
    assert [m.waypoint[:3] for m in first.milestones if m.waypoint] == [
        (4.0, 0.0, 1.5),
        (8.0, 0.0, 1.5),
    ] and first.rule is None
    # Milestones as poses (Milestone 14): each waypoint faces along its leg, the first from
    # the pose (1, 2).
    assert [m.waypoint[3] for m in first.milestones if m.waypoint] == pytest.approx(
        [math.atan2(-2.0, 3.0), 0.0]
    )
    free = np.full(spec.n_sectors, 0.3)
    left = int(
        np.argmin(
            np.abs(
                -math.pi
                + (np.arange(spec.n_sectors) + 0.5) * 2 * math.pi / spec.n_sectors
                - math.pi / 2
            )
        )
    )
    free[left] = 5.0
    second = cortex.plan(_request(spec, interrupt=_interrupt(spec, m=2, free=free)))
    detour = second.milestones[0].waypoint
    assert (
        detour is not None and len(second.milestones) == 2
    )  # detour, then what was left (waypoint 2)
    assert (
        detour[1] > 2.0 + 1.0 and abs(detour[0] - 1.0) < 0.7
    )  # sidestep to the left of the pose (1, 2)
    after = second.milestones[1].waypoint
    assert after is not None and after[:3] == (8.0, 0.0, 1.5)
    assert after[3] == pytest.approx(math.atan2(-detour[1], 8.0 - detour[0]))  # from the sidestep
    assert (
        second.rule is not None
        and second.rule.steps == ((2, 0),)
        and second.rule.cause is InterruptCause.BLOCKED
    )
    budget = cortex.plan(
        _request(spec, interrupt=_interrupt(spec, cause=InterruptCause.BUDGET, m=1))
    )
    assert (
        budget.rule is None and budget.milestones[0].description == "sidestep around the obstacle"
    )
    assert cortex.calls == 3 and second.tokens == 16 + 24 * 2
    boxed = MockCortex([(4.0, 0.0, 1.5, 0.0)])
    boxed.plan(_request(spec))
    stuck = boxed.plan(
        _request(spec, interrupt=_interrupt(spec, m=1, free=np.zeros(spec.n_sectors)))
    )
    assert [m.waypoint[:3] for m in stuck.milestones if m.waypoint] == [
        (4.0, 0.0, 1.5)
    ]  # nowhere to go: keep the goal


def test_goal_composer_projects_checks_support_and_completes_rules(spec: InterfaceSpec) -> None:
    rng = rng_for(41)
    encoder = HashTextEncoder(spec.d_text)
    request = _request(spec, interrupt=_interrupt(spec))
    plan = plan_and_encode(
        MockCortex(
            [(4.0, 0.0, 1.5, 0.0)],
            detour_primitive=1,
            n_rule_features=rule_feature_dim(spec),
            min_free_index=spec.d_state + 1,
        ),
        encoder,
        _request(spec),
    )
    assert plan.h_milestones.shape == (1, spec.d_text) and plan.c_text.shape == (spec.d_text,)
    projector = GoalProjector(spec.d_text, spec.d_latent, hidden=32)
    composed = GoalComposer(spec, projector).compose(
        plan.response, _request(spec), k=1, h_milestones=plan.h_milestones, c_text=plan.c_text
    )
    packet = composed.packet
    assert packet.spec_violation(spec) is None and packet.k == 1 and packet.ack == 0
    assert np.array_equal(
        packet.z_goals[0], packet.z_snap
    )  # an untrained P_down proposes "stay here"
    assert packet.goal_features is not None and packet.goal_features[:, :3].tolist() == [
        [4.0, 0.0, 1.5]
    ]
    # (Milestone 14: the waypoint's yaw is the bearing of its leg from the pose (1, 2).)
    assert float(packet.goal_features[0, 3]) == pytest.approx(math.atan2(-2.0, 3.0), abs=1e-6)
    assert packet.mask.all() and composed.rule is None and composed.retrieved == ()
    # G1: a goal outside the latent support is replaced by the nearest stored latent.
    bank = 0.25 + 0.05 * rng.standard_normal((200, spec.d_latent))
    support = LatentSupport(KnnScore(bank, k=5))
    with torch.no_grad():
        projector.fc2.bias.fill_(30.0)
    mock = MockCortex(
        [(4.0, 0.0, 1.5, 0.0), (8.0, 0.0, 1.5, 0.0)],
        detour_primitive=1,
        n_rule_features=rule_feature_dim(spec),
        min_free_index=spec.d_state + 1,
        sidestep="always",  # b_t of _interrupt is open everywhere; this test is about drafts
    )
    mock.plan(_request(spec))
    recovery = plan_and_encode(mock, encoder, request)
    far = GoalComposer(spec, projector).compose(
        recovery.response, request, k=2, h_milestones=recovery.h_milestones, c_text=recovery.c_text
    )
    assert not support(far.packet)
    safe = GoalComposer(spec, projector, support).compose(
        recovery.response, request, k=2, h_milestones=recovery.h_milestones, c_text=recovery.c_text
    )
    assert safe.retrieved == (0, 1) and support(safe.packet) and safe.packet.ack == 4
    rule = safe.rule
    assert rule is not None and rule.cause is InterruptCause.BLOCKED and rule.steps[0].u == 1
    assert np.array_equal(
        rule.steps[0].z_goal, safe.packet.z_goals[0]
    )  # the draft now carries latents
    with pytest.raises(ValueError, match="expected codes of shape"):
        GoalComposer(spec, projector).compose(
            recovery.response,
            request,
            k=3,
            h_milestones=recovery.h_milestones[:1],
            c_text=recovery.c_text,
        )


# ===========================================================================
# Closed loop with governor and cortex (lockstep)
# ===========================================================================
MISSION = [(2.0, 0.0, 1.5, 0.0), (2.0, 2.0, 1.5, 0.0)]


def _stack(tiny_cfg: ModelConfig, **overrides: Any) -> Stack:
    fields: dict[str, Any] = {
        "model": tiny_cfg,
        "ladder": LadderConfig(
            t_det_us=200_000, n1=1, t1_us=200_000, n2=1, t2_us=200_000, n3=2, t3_us=4_000_000
        ),
        "bus": BusConfig(refractory_us=100_000, cortex_timeout_us=1_000_000),
    }
    fields.update(overrides)
    cfg = StackConfig(**fields)
    return build_stack(cfg, MockQuadrotor(cfg.spec(), FOREST))


def test_mission_start_plan_install_and_completion_with_governor(tiny_cfg: ModelConfig) -> None:
    stack = _stack(tiny_cfg)
    governor = attach_governor(stack)
    traces: SpscRing[CorticalTrace] = SpscRing(8, name="cortical traces")
    link = attach_cortex(
        stack, MockCortex(MISSION), instruction="survey the orchard", traces=traces
    )
    summary = stack.lockstep().run(300, keep_reports=True)
    assert (
        summary.installs == 1
        and summary.complete
        and not summary.terminal
        and summary.interrupts == 0
    )
    installed = stack.buses.d.active()
    assert installed is not None and installed.ack == 0 and installed.z_goals.shape == (2, 256)
    assert installed.goal_features is not None and installed.goal_features[:, :3].tolist() == [
        [2.0, 0.0, 1.5],
        [2.0, 2.0, 1.5],
    ]
    # (Milestone 14: each waypoint faces along its leg, the second from (2, 0) towards +y.)
    assert installed.goal_features[:, 3].tolist() == pytest.approx([0.0, math.pi / 2], abs=1e-6)
    stats = link.service.stats
    assert (stats.requests, stats.submitted, stats.acks, stats.nacks) == (1, 1, 1, 0)
    first_install = next(i for i, r in enumerate(summary.reports) if r.installed)
    # Deliberation time: base 100 ms plus tokens over the pass budget the governor published.
    settings = stack.ports.settings.read()
    assert settings.cortical_passes_per_s > 0 and governor.steps == 300 // 50
    assert (
        first_install * stack.schedule.t_d_us
        >= 100_000 + (16 + 24 * 2) / settings.cortical_passes_per_s * 1e6 - 40_000
    )
    trace = traces.try_pop()
    assert (
        trace is not None
        and trace.cause is None
        and trace.descriptions == ("fly to waypoint 1", "fly to waypoint 2")
    )
    assert math.isfinite(settings.speed_cap_mps) and settings.chi.power_mode == "25W"
    assert stack.ports.energy.read().theta_c <= 85.0 and governor.last is not None


def test_stall_wakes_the_cortex_which_answers_with_ack_and_a_rule(tiny_cfg: ModelConfig) -> None:
    stack = _stack(tiny_cfg)
    attach_governor(stack)
    projector = GoalProjector(stack.spec.d_text, stack.spec.d_latent, hidden=32)
    with torch.no_grad():
        projector.fc2.bias.fill_(50.0)  # milestones the untrained policy cannot reach
    traces: SpscRing[CorticalTrace] = SpscRing(8, name="cortical traces")
    cortex = MockCortex(
        MISSION,
        detour_primitive=1,
        n_rule_features=rule_feature_dim(stack.spec),
        min_free_index=stack.spec.d_state + 1,
        sidestep="always",  # the stall is an unreachable latent goal, not an obstacle
    )
    link = attach_cortex(
        stack, cortex, instruction="survey the orchard", projector=projector, traces=traces
    )
    summary = stack.lockstep().run(1_300, keep_reports=True)
    raised = [r.raised for r in summary.reports if r.raised is not None]
    assert raised == [
        InterruptCause.BLOCKED,
        InterruptCause.BLOCKED,
    ]  # one per L3 attempt (N_3 = 2)
    assert summary.installs == 3 and summary.terminal  # two replans were installed, then L4
    assert link.service.stats.acks == 3 and link.service.stats.nacks == 0
    issued = traces.drain()
    assert [t.epoch for t in issued] == [0, 1, 2] and [t.cause for t in issued[1:]] == [
        InterruptCause.BLOCKED
    ] * 2
    assert (
        issued[1].descriptions[0] == "sidestep around the obstacle" and issued[1].rule is not None
    )
    assert issued[1].rule.steps[0].u == 1 and issued[0].rule is None
    plant = stack.plant
    assert isinstance(plant, MockQuadrotor) and not plant.crashed


class _SettableSensor:
    def __init__(self, theta_c: float = 45.0, energy_j: float = 2e5) -> None:
        self.theta_c = theta_c
        self.energy_j = energy_j

    def read(self) -> EnergyThermalState:
        return EnergyThermalState(energy_j=self.energy_j, theta_c=self.theta_c)


def test_energy_shortfall_raises_budget_and_stops_the_vehicle(tiny_cfg: ModelConfig) -> None:
    stack = _stack(tiny_cfg, ladder=LadderConfig(t_det_us=600_000_000))
    sensor = _SettableSensor()
    attach_governor(stack, sensor=sensor, e_reserve_j=300.0)
    projector = GoalProjector(stack.spec.d_text, stack.spec.d_latent, hidden=32)
    with torch.no_grad():
        projector.fc2.bias.fill_(50.0)
    attach_cortex(stack, MockCortex(MISSION), instruction="survey", projector=projector)
    runner = stack.lockstep()
    runner.run(400, keep_reports=True)
    assert runner.summary.installs == 1 and runner.summary.interrupts == 0
    assert not stack.ports.settings.read().budget_infeasible
    sensor.energy_j = 350.0  # 50 J above the reserve: not even hovering fits the next period
    runner.run(300, keep_reports=True)
    settings = stack.ports.settings.read()
    assert settings.budget_infeasible and settings.speed_cap_mps == 0.0
    assert settings.cortical_passes_per_s == 0.0
    assert stack.stop_line.scale(stack.clock.now_us()) == 0.0  # the governor's stop is in force
    assert [r.raised for r in runner.summary.reports if r.raised] == [InterruptCause.BUDGET]
    plant = stack.plant
    assert isinstance(plant, MockQuadrotor) and float(np.linalg.norm(plant.velocity)) < 1e-2


def test_cortex_denied_compute_plans_once_the_governor_allows_it(tiny_cfg: ModelConfig) -> None:
    stack = _stack(tiny_cfg, bus=BusConfig(refractory_us=100_000, cortex_timeout_us=60_000_000))
    sensor = _SettableSensor(84.9)
    profiles = (_profile("7W", 24.9, l99_us=12_000), _profile("25W", 24.99, bw=102 * GB))
    attach_governor(stack, sensor=sensor, profiles=profiles)
    link = attach_cortex(stack, MockCortex(MISSION), instruction="survey")
    runner = stack.lockstep()
    runner.run(10)
    snapshot = stack.ports.latent.read()
    assert snapshot is not None
    stack.buses.i.raise_interrupt(  # an outstanding interrupt: the cortex is awake, and its heat does not fit
        cause=InterruptCause.LINK, t_us=stack.clock.now_us(), z=snapshot[1], m=0,
        sigma_bar_window=np.zeros(stack.spec.sigma_window, dtype=np.float32),
        b=ShieldConstraintSummary(np.zeros((0, 3), dtype=np.float32), np.zeros(stack.spec.n_sectors, dtype=np.float32), -math.pi, math.pi, False),
        keyframes=(), energy_thermal=sensor.read(),
    )  # fmt: skip
    runner.run(150)
    assert link.denied_ticks > 0 and stack.ports.settings.read().cortical_passes_per_s == 0.0
    assert (
        link.service.stats.submitted == 0 and runner.summary.decisions > 60
    )  # the fast loop kept deciding
    sensor.theta_c = 60.0  # thermal headroom returns
    runner.run(300)
    assert stack.ports.settings.read().cortical_passes_per_s > 0.0
    installed = stack.buses.d.active()
    assert installed is not None and installed.ack == 1 and link.service.stats.acks == 1


# ===========================================================================
# Cortex as a worker process: the fast loop never depends on it
# ===========================================================================
def test_worker_resolve() -> None:
    assert resolve("brain_vpa.cortex.planner:MockCortex") is MockCortex
    with pytest.raises(ValueError):
        resolve("brain_vpa.cortex.planner")


def test_cortex_worker_process_plans_and_its_death_never_blocks_the_fast_loop(
    tiny_cfg: ModelConfig,
) -> None:
    cfg = StackConfig(
        model=tiny_cfg,
        ladder=LadderConfig(t_det_us=600_000_000),
        bus=BusConfig(cortex_timeout_us=400_000, refractory_us=100_000),
    )
    clock = SystemMonotonicClock()
    stack = build_stack(cfg, MockQuadrotor(cfg.spec(), FOREST), clock=clock)
    projector = GoalProjector(stack.spec.d_text, stack.spec.d_latent, hidden=32)
    with torch.no_grad():
        projector.fc2.bias.fill_(50.0)  # keep the plan active: the gate never fires
    log = stack.buses.i.subscribe("hippocampus")
    service = cortex_service(stack, instruction="survey the orchard", projector=projector)
    link = ProcessCortexLink(
        service,
        clock.now_us,
        planner_path="brain_vpa.cortex.planner:MockCortex",
        planner_kwargs={"waypoints": MISSION},
        liveness_us=300_000,
    )
    link.start()
    runner = ThreadedRunner(
        schedule=stack.schedule,
        clock=clock,
        plant=stack.plant,
        reflex=stack.reflex,
        fast=stack.fast,
    )
    failures: list[BaseException] = []

    def fly() -> None:
        try:
            runner.run(30.0)
        except BaseException as exc:
            failures.append(exc)

    flight = threading.Thread(target=fly, daemon=True)
    flight.start()

    def wait_for(condition: Any, timeout_s: float) -> bool:
        deadline = clock.now_us() + round(timeout_s * 1e6)
        while clock.now_us() < deadline:
            if condition():
                return True
            threading.Event().wait(0.02)
        return bool(condition())

    try:
        assert wait_for(lambda: stack.buses.d.active() is not None, 20.0)
        installed = stack.buses.d.active()
        assert (
            installed is not None and installed.k == 1 and link.worker_alive() and link.errors == []
        )
        assert not stack.buses.d.link_expired(clock.now_us())
        link.kill_worker()  # the cortex dies mid-mission
        assert not link.worker_alive()
        before = runner.decisions
        assert wait_for(lambda: stack.buses.d.link_expired(clock.now_us()), 3.0)
        assert wait_for(lambda: runner.decisions - before >= 30, 3.0)  # decisions keep coming
        assert wait_for(lambda: stack.buses.i.epoch >= 1, 2.0)
        assert [p.cause for p in log.drain()] == [InterruptCause.LINK]
        assert not stack.fast.terminal  # the milestones already held are still being flown
    finally:
        runner.stop()
        flight.join(timeout=5.0)
        link.stop()
    assert failures == []
