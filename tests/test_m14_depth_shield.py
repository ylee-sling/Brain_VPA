# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 14, D3: the shield on the depth camera's points (``--shield-points depth``).

The points the shield reads (of the depth memory's points near the vehicle's height, the nearest
of each column), the camera receiver that publishes them, the shield that stops for an obstacle
in view and not for one it never saw (control: the known map's shield stops for both), the
options, the records and reports, and the A/B's pairing of two evaluations; on the fake
simulator, one evaluation per shield and their comparison. The shield's memory itself:
``test_m14_shield_memory.py``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from brain_vpa.amygdala.shield import BarrierShield
from brain_vpa.app import run_eval, run_px4_sitl
from brain_vpa.app.gazebo_plant import add_plant_arguments, apply_plant_options
from brain_vpa.config import StackConfig
from brain_vpa.contracts import InterfaceSpec
from brain_vpa.contracts.clock import SystemMonotonicClock
from brain_vpa.contracts.world import F64, Pose, ShieldObservation
from brain_vpa.drivers.gz_camera import DepthShadow, GazeboCameraReceiver, ShadowConfig
from brain_vpa.embodiments.gazebo import wire
from brain_vpa.embodiments.gazebo.camera import (
    PinholeCamera,
    nearest_columns,
    quaternion_matrix,
    synthetic_depth,
)
from brain_vpa.embodiments.px4.config import PerceptionConfig
from brain_vpa.embodiments.px4.perception import GazeboPerception
from brain_vpa.embodiments.rendering import GAZEBO_RENDERER
from brain_vpa.eval import shield_ab
from brain_vpa.eval.realtime import GazeboPlantConfig
from brain_vpa.eval.report import shield_tally, shield_text
from brain_vpa.runtime.interpreter import RealtimeSettings

CAMERA = PinholeCamera(160, 128, 1.5, 0.4, 8.0)
LEVEL_Q = np.array([1.0, 0.0, 0.0, 0.0])  # FLU along ENU: looking east (+x)
RADIUS = 0.3


# ===========================================================================
# The points the shield reads
# ===========================================================================
def test_the_shield_reads_one_point_per_column_nearest_first() -> None:
    """Of each column the point nearest the vehicle (in 3-D), then the nearest columns.
    Control: the plain nearest points let a near obstacle, seen over many rows, crowd out a
    farther one."""
    near = np.array([[1.05, 0.05, z] for z in np.arange(0.05, 3.0, 0.1)])  # one tall column
    far = np.array([[2.05, 1.05, 1.45], [2.15, 1.05, 1.55]])  # two columns of another obstacle
    held = np.vstack([near, far, [[np.nan, 0.0, 1.0]]])
    position = np.array([0.0, 0.0, 1.5])
    picked = nearest_columns(held, position, column_m=0.1, limit=3)
    assert picked.shape == (3, 3)
    assert np.allclose(picked[0], [1.05, 0.05, 1.45])  # the column's point at the vehicle's height
    assert {tuple(np.round(p[:2], 2)) for p in picked[1:]} == {(2.05, 1.05), (2.15, 1.05)}
    distance = np.linalg.norm(picked - position, axis=1)
    assert np.all(np.diff(distance) >= 0)  # nearest first
    finite = held[np.isfinite(held).all(axis=1)]
    plain = finite[np.argsort(np.linalg.norm(finite - position, axis=1))[:3]]
    assert np.allclose(plain[:, :2], [1.05, 0.05])  # control: all three from the near column
    assert nearest_columns(np.zeros((0, 3)), position, column_m=0.1, limit=3).shape == (0, 3)
    with pytest.raises(ValueError):
        nearest_columns(held, position, column_m=0.1, limit=0)


def test_the_shield_reads_depth_only_near_the_vehicles_height(spec: InterfaceSpec) -> None:
    """Returns 1.3 m below the vehicle and just ahead (the ground lifted by an attitude off at
    capture, as on the fake simulator before this rule) close the sector of the goal ahead in
    the shield's horizontal constraint summary, so the D-bus refuses every plan towards it
    (``SHIELD_INFEASIBLE``); the depth shield is handed only points within 1 m of its height.
    Control: without the band the same points close that sector."""
    cfg = StackConfig()
    pose = Pose(np.array([1.9, 0.0, 1.5]), 0.0)
    held = np.array([[2.05, 0.05, 0.15], [2.05, -0.05, 0.25], [5.05, 0.95, 1.45]])

    def ahead(shadow: DepthShadow) -> tuple[np.ndarray, float]:
        points = shadow.shield_selection(held, pose.position_m)
        summary = BarrierShield(spec, cfg.shield, tick_us=10_000).summary(
            ShieldObservation(pose, points), 0
        )
        sector = summary.sector_of(0.0)
        assert sector is not None
        return points, float(summary.free_range_m[sector])

    points, free = ahead(DepthShadow(CAMERA, lambda position: math.inf))
    assert np.allclose(points, [[5.05, 0.95, 1.45]]) and free > 2.0  # flight height only
    unbanded = DepthShadow(CAMERA, lambda p: math.inf, ShadowConfig(shield_band_m=math.inf))
    points, free = ahead(unbanded)
    assert points.shape[0] == 3 and free == 0.0  # control: the goal's sector is closed


def _frame_packets(depth: np.ndarray, *, sim_us: int, clock: SystemMonotonicClock) -> bytes:
    """CLOCK packets around ``sim_us`` and one FRAME of ``depth``, as the bridge sends them;
    simulation time runs at a real-time factor of 1 from 1 ms after the clock's origin, so the
    frame's capture time is ``sim_us + 1000`` on the stack's clock."""
    now = clock.origin_ns + 1_000_000 + sim_us * 1_000
    rgb = np.zeros((CAMERA.height, CAMERA.width, 3), dtype=np.uint8).tobytes()
    out = b"".join(
        wire.encode(wire.Kind.CLOCK, b"", seq=k, sim_us=sim_us + d, mono_ns=now + d * 1000)
        for k, d in enumerate(range(-8_000, 8_001, 4_000))
    )
    frame = wire.encode_frame(
        rgb,
        np.ascontiguousarray(depth, dtype="<f4").tobytes(),
        width=CAMERA.width,
        height=CAMERA.height,
        hfov_rad=CAMERA.hfov_rad,
        near_m=CAMERA.near_m,
        far_m=CAMERA.depth_range_m,
        seq=sim_us,
        sim_us=sim_us,
        mono_ns=now,
    )
    return out + frame


def _scene(
    spec: InterfaceSpec, obstacles: list[tuple[float, float]], shield: str
) -> tuple[GazeboPerception, GazeboCameraReceiver, SystemMonotonicClock]:
    perception = GazeboPerception(
        spec,
        PerceptionConfig(
            source="gazebo",
            renderer=GAZEBO_RENDERER,
            obstacles_xy=tuple(obstacles),
            obstacle_radius_m=RADIUS,
            shield_points=shield,
        ),
        enforce_ownership=False,
    )
    clock = SystemMonotonicClock()
    position = np.array([0.0, 0.0, 1.5])
    receiver = GazeboCameraReceiver(
        "unused.sock",
        perception,
        clock=clock,
        camera=CAMERA,
        n_views=spec.n_views,
        pose_at=lambda t: (position, LEVEL_Q),
        shadow=DepthShadow(CAMERA, perception.clearance_m),
    )
    return perception, receiver, clock


def _feed(
    receiver: GazeboCameraReceiver,
    obstacles: list[tuple[float, float]],
    sim_us: int,
    clock: SystemMonotonicClock,
) -> None:
    """One frame of the cylinders ``obstacles`` seen from (0, 0, 1.5) looking east, handled
    by the receiver in this thread (its packet handler, without a socket)."""
    centres = np.array(obstacles, dtype=np.float64).reshape(-1, 2)
    position = np.array([0.0, 0.0, 1.5])
    depth = synthetic_depth(CAMERA, position, quaternion_matrix(LEVEL_Q), centres, radius_m=RADIUS)
    for packet in wire.StreamDecoder().feed(_frame_packets(depth, sim_us=sim_us, clock=clock)):
        receiver._handle(packet, None)


def test_the_receiver_hands_the_shield_the_depth_memory_only_when_it_reads_depth(
    spec: InterfaceSpec,
) -> None:
    """With ``shield_points: depth`` each frame's selection is published for the shield: points
    on the seen cylinder's surface, within the shield's 256, one per column; a reset empties
    them. Control: with the known map the receiver publishes none and the shield reads the
    map."""
    ahead = [(3.0, 0.0)]
    perception, receiver, clock = _scene(spec, ahead, "depth")
    pose = Pose(np.array([0.0, 0.0, 1.5]), 0.0)
    assert perception.depth_shield and perception.obstacles(pose).shape == (0, 3)  # no frame yet
    _feed(receiver, ahead, 1_000_000, clock)
    assert receiver.counts["frames_published"] == 1
    points = perception.obstacles(pose)
    assert 0 < points.shape[0] <= ShadowConfig().shield_points
    axis = np.linalg.norm(points[:, :2] - np.array(ahead[0]), axis=1)
    assert np.all(np.abs(axis - RADIUS) <= 0.1)  # voxel centres on the surface
    columns = {tuple(np.floor(p[:2] / 0.1).astype(int)) for p in points}
    assert len(columns) == points.shape[0]  # one point per column
    summary = receiver.status()["shadow"]
    assert summary["shield_points_p50"] == summary["shield_points_max"] == points.shape[0]
    assert summary["frames"] == 1
    receiver.reset_shadow()
    _feed(receiver, [], 1_040_000, clock)  # the next world, still empty
    assert perception.obstacles(pose).shape == (0, 3)
    known, receiver_k, clock_k = _scene(spec, ahead, "known")
    _feed(receiver_k, ahead, 1_000_000, clock_k)
    assert not known.depth_shield and known.shield_points.read().shape == (0, 3)  # control
    assert np.allclose(known.obstacles(pose), [[3.0 - RADIUS, 0.0, 1.5]])


def _forward_speed(
    shield: BarrierShield, spec: InterfaceSpec, points: F64, vx: float
) -> tuple[float, bool]:
    command = np.zeros(spec.d_action)
    command[list(spec.speed_idx)] = (vx, 0.0, 0.0)
    out, altered = shield.project(
        ShieldObservation(Pose(np.array([0.0, 0.0, 1.5]), 0.0), points), command, 0
    )
    return float(out[spec.speed_idx[0]]), altered


def test_the_depth_shield_stops_for_an_obstacle_in_view_but_not_one_it_never_saw(
    spec: InterfaceSpec,
) -> None:
    """A cylinder 0.9 m ahead: the shield on depth slows a 2 m/s approach to the barrier's
    bound, as the known map's does. A cylinder 0.9 m behind, outside the camera's view: the
    known map's shield slows a reverse at it (control), the depth shield never saw it and lets
    the command through."""
    cfg = StackConfig()
    params = cfg.shield[0]
    ahead, behind = [(1.2, 0.0)], [(-1.2, 0.0)]
    bound = params.gamma * (0.9 - params.margin_m) / 0.01  # approach speed the barrier allows
    voxel = params.gamma * 0.1 / 0.01  # a voxel centre lies within 0.087 m of the surface
    for source in ("depth", "known"):
        perception, receiver, clock = _scene(spec, ahead + behind, source)
        _feed(receiver, ahead + behind, 1_000_000, clock)
        points = perception.obstacles(Pose(np.array([0.0, 0.0, 1.5]), 0.0))
        shield = BarrierShield(spec, cfg.shield, tick_us=10_000)
        speed, altered = _forward_speed(shield, spec, points, 2.0)
        slack = voxel if source == "depth" else 1e-9
        assert altered and speed <= bound + slack, (source, speed, bound)
        speed, altered = _forward_speed(
            BarrierShield(spec, cfg.shield, tick_us=10_000), spec, points, -2.0
        )
        if source == "depth":
            assert not altered and speed == pytest.approx(-2.0)  # never seen: invisible
        else:
            assert altered and -speed <= bound + 1e-9  # control: the known map has it


def test_points_leave_the_depth_shield_when_the_memory_forgets_them(spec: InterfaceSpec) -> None:
    """The depth memory keeps a voxel 2 s after it was last seen (``ttl_us``): a cylinder seen
    once, then out of view, is still handed to the shield 1.9 s later and gone at 2.1 s."""
    perception, receiver, clock = _scene(spec, [(2.0, 0.0)], "depth")
    pose = Pose(np.array([0.0, 0.0, 1.5]), 0.0)
    _feed(receiver, [(2.0, 0.0)], 1_000_000, clock)
    seen = perception.obstacles(pose).shape[0]
    _feed(receiver, [], 2_900_000, clock)  # nothing in view any more
    assert seen > 0 and perception.obstacles(pose).shape[0] == seen
    _feed(receiver, [], 3_100_000, clock)
    assert perception.obstacles(pose).shape == (0, 3)
    assert receiver.counts["frames_published"] == 3


# ===========================================================================
# Options, records and reports
# ===========================================================================
def test_the_shield_points_are_a_plant_option_that_needs_the_shadow() -> None:
    parser = argparse.ArgumentParser()
    add_plant_arguments(parser, plants=("mock", "px4_gazebo"))
    args = parser.parse_args(["--plant", "px4_gazebo", "--shield-points", "depth"])
    changes = apply_plant_options(args, "mock", GazeboPlantConfig(), 2)
    assert changes["gazebo"].shield_points == "depth"
    assert GazeboPlantConfig().shield_points == "depth"  # from Milestone 15 (J22); run 5: known
    off = parser.parse_args(
        ["--plant", "px4_gazebo", "--shield-points", "depth", "--shadow-every", "0"]
    )
    with pytest.raises(SystemExit, match="shadow"):
        apply_plant_options(off, "mock", GazeboPlantConfig(), 2)
    with pytest.raises(ValueError, match="shadow"):
        GazeboPlantConfig(shield_points="depth", realtime=RealtimeSettings(shadow_every=0))
    with pytest.raises(ValueError):
        GazeboPlantConfig(shield_points="lidar")
    with pytest.raises(ValueError, match="gazebo"):
        PerceptionConfig(shield_points="depth")  # the known_map source has no depth camera
    mock = parser.parse_args(["--shield-points", "depth"])
    with pytest.raises(SystemExit):  # the mock has no camera to read
        apply_plant_options(mock, "mock", GazeboPlantConfig(), 2)
    sitl = run_px4_sitl._parser().parse_args(["--shield-points", "depth", "--no-depth-shadow"])
    assert sitl.shield_points == "depth" and sitl.no_depth_shadow


def test_reports_say_what_each_arms_shield_read() -> None:
    depth = {
        "points": "depth",
        "shadow": {
            "frames": 900,
            "compared": 400,
            "unseen": 4,
            "farther_by_1m": 2,
            "clearance_error_p95_m": 0.06,
            "shield_points_p50": 256,
            "shield_points_min": 31,
        },
    }
    other = {**depth["shadow"], "clearance_error_p95_m": 0.1, "shield_points_min": 12}
    tally = shield_tally([depth, {"points": "depth", "shadow": other}, None])
    assert tally["points"] == {"depth": 2} and tally["unrecorded"] == 1
    assert tally["compared"] == 800 and tally["unseen"] == 8 and tally["farther_by_1m"] == 4
    assert tally["clearance_error_p95_m"] == {"median": 0.08, "max": 0.1}
    assert tally["shield_points"] == {"median": 256.0, "min": 12}
    text = shield_text(tally)
    assert "depth in 2 of 3 flights" in text and "8 unseen (1.0%)" in text and "12 fewest" in text
    known = shield_tally([{"points": "known", "shadow": None}])
    assert known["points"] == {"known": 1} and known["shadow_flights"] == 0  # control
    assert shield_text(known) == "known in 1 of 1 flights" and shield_text(shield_tally([])) == "-"


# ===========================================================================
# The A/B's pairing
# ===========================================================================
def _flight(
    seed: int, outcome: str, clearance: float, shield: str | None, **process: Any
) -> dict[str, Any]:
    """A flight of a report: ``shield`` None is run 5's (recorded before D3's option)."""
    settings: dict[str, Any] = {
        "gc": "flight",
        "switch_interval_us": None,
        "affinity_reserve": 1,
        "shadow_every": 1,
        "torch_threads": 1,
        "inference": {"device": "cuda:0", "dtype": "float32"},
    }
    settings.update(process)
    real_time: dict[str, Any] = {
        "timing_valid": True,
        "timing_reasons": [],
        "contact": outcome == "collision",
        "restarted": outcome == "collision",
        "timing": {"process": settings},
    }
    if shield is not None:
        real_time["shield"] = {"points": shield, "shadow": None}
    return {
        "arm": "A1.surprise",
        "seed": seed,
        "outcome": outcome,
        "success": outcome == "success",
        "collision": outcome == "collision",
        "min_clearance_m": clearance,
        "shield_fraction": 0.1,
        "real_time": real_time,
    }


def _report(flights: list[dict[str, Any]], policy: str = "expert") -> dict[str, Any]:
    return {
        "policy": policy,
        "seeds": [f["seed"] for f in flights],
        "stack_overrides": {},
        "runtime": {"goal": "projected"},
        "calibration": {"source": "it1/calibration/calibration.yaml", "overrides": {"x": 1}},
        "execution": {"inference": {"device": "cuda", "precision": "fp32"}},
        "episodes": flights,
    }


def test_the_ab_pairs_the_same_evaluation_world_by_world(tmp_path: Path) -> None:
    """Run 5's flights (no shield record: the known map) against depth's, world by world.
    Controls: another policy, other worlds, a depth arm that read the known map or flew with
    other interpreter settings are refused."""
    outcomes = ["success"] * 6 + ["collision", "timeout"]
    known = _report([_flight(s, o, 1.0, None) for s, o in enumerate(outcomes)])
    depth_outcomes = ["success"] * 5 + ["collision", "success", "collision"]
    depth = _report(
        [_flight(s, o, 0.6 if s == 5 else 1.0, "depth") for s, o in enumerate(depth_outcomes)]
    )
    result = shield_ab.compare(known, depth)
    assert result["mismatches"] == []
    assert result["success"] == {
        "depth": 6, "known": 6, "n": 8, "depth_only": 1, "known_only": 1, "p_exact": 1.0
    }  # fmt: skip
    assert result["collision"]["depth"] == 2 and result["collision"]["depth_only"] == 2
    assert result["collision"]["known_only"] == 1 and result["contacts"] == {"depth": 2, "known": 1}
    assert [x["seed"] for x in result["closer_than_known"]] == [5]
    assert [x["seed"] for x in result["outcomes_differ"]] == [5, 6, 7]
    text = shield_ab.render({"expert": result})
    assert "success: depth 6/8, known 6/8" in text and "5: success -> collision" in text
    for other in (
        _report(depth["episodes"], policy="learner"),
        _report(depth["episodes"][:-1]),
        _report([_flight(s, o, 1.0, "known") for s, o in enumerate(depth_outcomes)]),
        _report([_flight(s, o, 1.0, "depth", gc="default") for s, o in enumerate(depth_outcomes)]),
    ):
        refused = shield_ab.compare(known, other)
        assert refused["mismatches"] and "success" not in refused  # controls
    for name, report in (("known", known), ("depth", depth)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "report.json").write_text(json.dumps(report))
    pair = ["--pair", "expert", str(tmp_path / "known"), str(tmp_path / "depth")]
    assert shield_ab.main([*pair, "--json", str(tmp_path / "ab.json")]) == 0
    assert json.loads((tmp_path / "ab.json").read_text())["expert"]["worlds"] == 8
    assert shield_ab.main(["--pair", "x", str(tmp_path / "known"), str(tmp_path / "known")]) == 2


# ===========================================================================
# On the fake simulator: one evaluation per shield, compared
# ===========================================================================
@pytest.fixture(scope="module")
def evaluations(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """The expert on one development world with cylinders, on the fake simulator, once with
    the shield on the known map and once on depth (the same command but for the shield)."""
    root = tmp_path_factory.mktemp("d3")
    out: dict[str, Path] = {}
    for shield in ("known", "depth"):
        out[shield] = root / shield
        arguments = [
            "--tiny", "--episodes", "1", "--arms", "A1.surprise", "--policy", "expert",
            "--gate", "geometric", "--split", "dev", "--seed-base", "700000",
            "--plant", "px4_gazebo", "--simulator", "fake", "--worlds", str(root / "worlds"),
            "--threads", "1", "--shield-points", shield, "--out", str(out[shield]),
        ]  # fmt: skip
        assert run_eval.main(arguments) == 0
    return out


def test_the_expert_flies_with_the_depth_shield_and_the_ab_pairs_it(
    evaluations: dict[str, Path],
) -> None:
    depth = json.loads((evaluations["depth"] / "report.json").read_text())
    known = json.loads((evaluations["known"] / "report.json").read_text())
    (flight,) = depth["episodes"]
    assert flight["real_time"]["shield"]["points"] == "depth" and not flight["collision"]
    shadow = flight["real_time"]["shield"]["shadow"]
    # Cylinders came into view (the median frame may see none: the goal can lie in the open).
    assert shadow["frames"] > 100 and shadow["shield_points_max"] > 0
    arm = depth["arms"]["A1.surprise"]["real_time"]["shield"]
    assert arm["points"] == {"depth": 1}
    assert known["episodes"][0]["real_time"]["shield"]["points"] == "known"  # control
    markdown = (evaluations["depth"] / "report.md").read_text()
    assert "| A1.surprise | depth in 1 of 1 flights" in markdown
    result = shield_ab.compare(known, depth)
    assert result["mismatches"] == [] and result["worlds"] == 1
    assert math.isfinite(result["min_clearance_m"]["depth_mean"])
