# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 15, phase A: the camera study (``brain_vpa.eval.camera_study``).

Seeded tests with controls: the attitude conventions against phase 0's reading of ``S_t``, the
probe's placement against the oracle's, the encoder's input scale (recorded frames are divided by
255, which phase 0's script did not do), the perturbations, the statistics, each reading rule at
its boundary, the sensitivity and channel statistics on synthetic renderers whose answer is
known, and the whole study on the fake simulator: a probe that reproduces recorded frames passes
the sign check and the fidelity rule, and recorded attitudes mirrored against their frames stop
the replay (the negative control)."""

from __future__ import annotations

import itertools
import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from conftest import rng_for

from brain_vpa.contracts import InterfaceSpec
from brain_vpa.contracts.clock import SystemMonotonicClock
from brain_vpa.contracts.rules import MilestoneSpec
from brain_vpa.drivers.fake_gz_bridge import FakeGazeboBridge
from brain_vpa.drivers.gz_camera import ProbeFrame
from brain_vpa.embodiments.gazebo.camera import GROUND_Z_M, PinholeCamera, frame_views
from brain_vpa.embodiments.gazebo.world import GazeboCamera
from brain_vpa.embodiments.px4.fake import FakePx4Config, FakePx4Vehicle
from brain_vpa.eval import camera_study as cs
from brain_vpa.eval.realtime import gazebo_goal_oracle, gazebo_scene
from brain_vpa.eval.scenarios import Scenario, ScenarioConfig, make_scenario
from brain_vpa.models import ModelConfig, SubcorticalModels
from brain_vpa.runtime.placement import to_models
from brain_vpa.training.common import save_models


def _phase0_angles(q: np.ndarray) -> tuple[float, float]:
    """m15_check.py's reading of S_t's quaternion (w, x, y, z): nose-up pitch and roll [deg]."""
    w, x, y, z = q / np.linalg.norm(q)
    nose_up = math.degrees(math.asin(max(-1.0, min(1.0, 2.0 * (x * z - w * y)))))
    roll = math.degrees(math.atan2(2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)))
    return nose_up, roll


def _models(spec: InterfaceSpec, tiny_cfg: ModelConfig) -> SubcorticalModels:
    torch.manual_seed(7)
    return SubcorticalModels(spec, tiny_cfg).eval()


# -- attitude and placement -----------------------------------------------------------------------
def test_euler_angles_are_phase_0s_and_round_trip() -> None:
    """On random attitudes the module's nose-up pitch and roll are phase 0's formulas; the angles
    rebuild the quaternion (up to sign); a nose-up attitude raises the body's x axis; the mirror
    negates pitch and roll and keeps the heading."""
    rng = rng_for(1501)
    for _ in range(200):
        yaw = float(rng.uniform(-math.pi, math.pi))
        nose_up, roll = (float(v) for v in rng.uniform(-30.0, 30.0, size=2))
        q = cs.quat_from_euler(yaw, nose_up, roll)
        y2, p2, r2 = cs.euler_from_quat(q)
        assert (p2, r2) == pytest.approx(_phase0_angles(q), abs=1e-9)
        assert (p2, r2) == pytest.approx((nose_up, roll), abs=1e-9)
        assert math.cos(y2 - yaw) == pytest.approx(1.0, abs=1e-12)
        rebuilt = cs.quat_from_euler(y2, p2, r2)
        assert min(np.abs(rebuilt - q).max(), np.abs(rebuilt + q).max()) < 1e-12
        m_yaw, m_pitch, m_roll = cs.euler_from_quat(cs.mirror_quat(q))
        assert (m_pitch, m_roll) == pytest.approx((-nose_up, -roll), abs=1e-9)
        assert math.cos(m_yaw - yaw) == pytest.approx(1.0, abs=1e-12)
    up = cs.body_axes(cs.quat_from_euler(0.0, 5.0, 0.0))
    assert up[2, 0] == pytest.approx(math.sin(math.radians(5.0)))  # the nose points up
    down = cs.body_axes(cs.quat_from_euler(0.0, -5.0, 0.0))
    assert down[2, 0] == pytest.approx(-math.sin(math.radians(5.0)))  # control
    left_up = cs.body_axes(cs.quat_from_euler(0.0, 0.0, 5.0))
    assert left_up[2, 1] == pytest.approx(math.sin(math.radians(5.0)))  # roll: left side up
    level = cs.level_quat(1.2)
    assert cs.euler_from_quat(level)[1:] == pytest.approx((0.0, 0.0), abs=1e-12)


def test_the_probe_is_placed_as_the_oracle_places_it(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    """For a level view at a waypoint pose the study's request is the oracle's own; with an
    attitude only the orientation changes."""
    seen: list[dict[str, Any]] = []
    blank = np.zeros((spec.n_views, *spec.obs_shape), dtype=np.float32)

    class Receiver:
        def request(self, op: str, timeout_s: float = 5.0, **fields: Any) -> dict[str, Any]:
            seen.append({"op": op, **fields})
            frame = ProbeFrame(
                0, np.zeros((128, 160, 3), np.uint8), np.zeros((128, 160), np.float32), blank
            )
            return {"ok": True, "frame": frame}

    oracle = gazebo_goal_oracle(_models(spec, tiny_cfg), Receiver())  # type: ignore[arg-type]
    waypoint = (3.0, -1.0, 1.5, 0.7)
    oracle(None, MilestoneSpec(description="go", waypoint=waypoint, dwell_timeout_us=1_000_000))  # type: ignore[arg-type]
    request = seen[0]
    fields = cs.probe_fields(waypoint[:3], cs.level_quat(waypoint[3]))
    assert fields["position"] == pytest.approx(request["position"])
    assert fields["orientation"] == pytest.approx(request["orientation"])
    assert fields["position"][2] == pytest.approx(1.5 - GROUND_Z_M)
    tilted = cs.probe_fields(waypoint[:3], cs.quat_from_euler(0.7, 3.0, 0.0))
    assert (
        tilted["position"] == fields["position"] and tilted["orientation"] != fields["orientation"]
    )


def test_perturbations_move_the_recorded_pose_as_named() -> None:
    rng = rng_for(1502)
    for _ in range(20):
        q = cs.quat_from_euler(
            float(rng.uniform(-3, 3)), float(rng.uniform(-4, 4)), float(rng.uniform(-4, 4))
        )
        position = rng.normal(size=3)
        base = cs.euler_from_quat(q)
        for family, index, sign in (("nose_up", 1, 1.0), ("nose_down", 1, -1.0), ("roll", 2, 1.0)):
            p, qq = cs.perturbed(position, q, family, 2.0)
            assert np.array_equal(p, position)
            assert cs.euler_from_quat(qq)[index] == pytest.approx(
                base[index] + sign * 2.0, abs=1e-9
            )
        _, qy = cs.perturbed(position, q, "yaw", 5.0)
        assert math.cos(cs.euler_from_quat(qy)[0] - base[0] - math.radians(5.0)) == pytest.approx(
            1.0
        )
        for family, axis in (("forward", 0), ("left", 1), ("up", 2)):
            p, qq = cs.perturbed(position, q, family, 0.1)
            assert np.allclose(p - position, cs.body_axes(q)[:, axis] * 0.1)
            assert np.allclose(qq, q / np.linalg.norm(q))
    pitched = cs.quat_from_euler(0.0, 6.0, 0.0)
    p, _ = cs.perturbed(np.zeros(3), pitched, "forward", 1.0)
    assert p[2] == pytest.approx(math.sin(math.radians(6.0)))  # forward follows the tilted body
    p, _ = cs.perturbed(np.zeros(3), cs.level_quat(0.0), "forward", 1.0)
    assert p[2] == pytest.approx(0.0)  # control: a level body moves horizontally
    with pytest.raises(ValueError):
        cs.perturbed(position, q, "sideways", 1.0)


def test_sun_relative_azimuth_is_the_worlds_and_wraps() -> None:
    from brain_vpa.embodiments.rendering import world_look

    for seed in (3, 500001, 1000007):
        azimuth = math.degrees(world_look(seed).sun_azimuth)
        rel = cs.sun_relative_deg(seed, 0.0)
        assert -180.0 < rel <= 180.0
        assert math.cos(math.radians(rel - azimuth)) == pytest.approx(1.0)
        flipped = cs.sun_relative_deg(seed, math.pi)  # facing the other way
        assert abs(abs(rel - flipped) - 180.0) < 1e-6 or abs(abs(rel - flipped) - 180.0) > 179.0


# -- frames and the encoder's input -----------------------------------------------------------------
def test_recorded_frames_enter_the_encoder_divided_by_255(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    """``encode_views`` gives a recorded uint8 frame exactly the latent the fast loop gives the
    same frame as float32 in [0, 1]; feeding the uint8 values unscaled (phase 0's script, the
    control) gives another latent; float frames outside [0, 1] are refused."""
    models = _models(spec, tiny_cfg)
    rng = rng_for(1503)
    frames = rng.integers(0, 256, size=(5, spec.n_views, *spec.obs_shape), dtype=np.uint8)
    as_float = frames.astype(np.float32) / np.float32(255.0)
    with torch.no_grad():
        runtime, _ = models.encode(to_models(models, as_float))
        unscaled, _ = models.encode(to_models(models, frames))
    ours = cs.encode_views(models, frames, batch=5)  # the reference's batch: bit for bit
    assert np.array_equal(ours, runtime.numpy())
    assert np.array_equal(cs.encode_views(models, as_float, batch=5), runtime.numpy())
    split = cs.encode_views(models, frames, batch=2)  # another batching: rounding only
    assert np.allclose(split, runtime.numpy(), rtol=0.0, atol=1e-5)
    assert np.abs(unscaled.numpy() - runtime.numpy()).max() > 1e-3  # the bug this guards against
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        cs.encode_views(models, frames.astype(np.float32))


def test_quantize_hybrid_and_pixel_difference() -> None:
    rng = rng_for(1504)
    a = rng.uniform(0.0, 1.0, size=(1, 4, 16, 20)).astype(np.float32)
    q = cs.quantize(a)
    assert np.array_equal(np.rint(q * 255.0), np.rint(np.clip(a, 0, 1) * 255.0))
    assert np.abs(q - a).max() <= 0.5 / 255.0 + 1e-7
    b = q.copy()
    b[0, 3, 12:, :] += 0.2  # a change of range in the bottom quarter only
    same = cs.pixel_difference(q, q)
    assert all(v == 0.0 for v in same.values())
    d = cs.pixel_difference(q, b)
    assert d["colour_p99"] == 0.0 and d["range_p99_bottom"] == pytest.approx(0.2, abs=1e-6)
    assert d["range_p99"] == pytest.approx(0.2, abs=1e-6)
    h = cs.hybrid(q, b)  # colour of q, range of b
    assert np.array_equal(h[0, :3], q[0, :3]) and np.array_equal(h[0, 3], b[0, 3])
    png = cs.png_bytes(np.zeros((3, 4, 3), np.uint8))
    assert png.startswith(b"\x89PNG\r\n\x1a\n") and png.endswith(b"IEND\xaeB`\x82")


# -- statistics and the rules ---------------------------------------------------------------------------
def test_crossing_interpolates_in_log_magnitude() -> None:
    m = [0.1, 1.0, 10.0]
    assert cs.crossing(m, [0.0, 0.5, 1.5]) == pytest.approx(
        math.exp(math.log(1.0) + 0.5 * math.log(10.0))
    )
    assert cs.crossing(m, [1.2, 2.0, 3.0]) == 0.1
    assert cs.crossing(m, [0.1, 0.2, 0.3]) is None
    assert cs.crossing(m, [0.0, 1.0, 2.0]) == pytest.approx(1.0)


def _world(
    sun: str, colour: float, range_: float, latent: float, floor: float = 0.004
) -> dict[str, Any]:
    return {
        "seed": 1,
        "sun": sun,
        "pairs": {"colour_p99": colour, "range_p99": range_},
        "floor": {"colour": floor, "range": floor},
        "latent_max_tau": {"it0": latent, "it1": latent},
    }


def test_the_reading_rules_at_their_boundaries() -> None:
    # A1: twice the floor passes, a hair above fails; a latent distance of 0.25 tau fails.
    assert "stands" in cs.fidelity_verdict([_world("ahead", 0.008, 0.008, 0.2499)])["verdict"]
    assert "fix the probe" in cs.fidelity_verdict([_world("ahead", 0.0081, 0.0, 0.0)])["verdict"]
    assert "fix the probe" in cs.fidelity_verdict([_world("ahead", 0.0, 0.0, 0.25)])["verdict"]
    shadow = [_world("ahead", 0.0, 0.0, 0.0), _world("behind", 0.5, 0.5, 3.0)]
    assert "stands" in cs.fidelity_verdict(shadow)["verdict"]  # sun-behind worlds are apart
    assert "no verdict" in cs.fidelity_verdict([_world("behind", 0.0, 0.0, 0.0)])["verdict"]

    # A2, with the amendment (a level view with no power: the bar alone).
    def power(i0: float, ii0: float, i1: float, ii1: float) -> dict[str, dict[str, float | None]]:
        return {"it0": {"level": i0, "attitude": ii0}, "it1": {"level": i1, "attitude": ii1}}

    assert cs.attitude_verdict(power(0.10, 0.30, 0.0, 0.31)).startswith("confirmed")
    assert cs.attitude_verdict(power(0.11, 0.30, 0.0, 0.31)).startswith("partial")  # < 3 x 0.11
    assert cs.attitude_verdict(power(0.0, 0.30, 0.0, 0.30)).startswith("confirmed")
    assert cs.attitude_verdict(power(0.0, 0.29, 0.0, 0.40)).startswith("partial")
    assert cs.attitude_verdict(power(0.0, 0.149, 0.0, 0.10)).startswith("refuted")
    assert cs.attitude_verdict(power(0.0, 0.15, 0.0, 0.10)).startswith("partial")

    # A4: 0.25 tau and more than half of it in the range channel.
    def channels(full: float, depth: float) -> dict[str, dict[str, dict[str, float | None]]]:
        return {"it0": {"forward 1 mm": {"full_p95": full, "range_p95": depth}}}

    assert cs.flips_verdict(channels(0.25, 0.126)).startswith("silhouette flips matter")
    assert cs.flips_verdict(channels(0.25, 0.125)).startswith("silhouette flips do not")
    assert cs.flips_verdict(channels(0.249, 0.249)).startswith("silhouette flips do not")
    big = {"it0": {"nose up 1 deg": {"full_p95": 5.0, "range_p95": 5.0}}}
    assert cs.flips_verdict(big).startswith("silhouette flips do not")  # 1 degree is not small
    # The sign check.
    assert cs.sign_verdict([0.1] * 10, [0.2] * 10) == "pass"
    assert cs.sign_verdict([0.1] * 7 + [0.3] * 3, [0.2] * 10) == "fail"
    assert cs.sign_verdict([0.1] * 8 + [0.3] * 2, [0.2] * 10) == "pass"
    assert cs.sign_verdict([0.2] * 10, [0.2] * 10) == "level"
    assert cs.sign_verdict([0.1] * 3 + [0.2] * 7, [0.2] * 10) == "fail"  # 3 differing frames


def test_episode_segments_keep_phase_0s_runs() -> None:
    milestone = np.array([4] * 8 + [9] * 3 + [20] * 6 + [30] * 6)  # 9 lies in a 3-decision run
    waypoint = np.zeros((milestone.shape[0], 4))
    waypoint[20] = np.nan  # the frame of the third run's milestone (30 is outside it: dropped)
    assert cs.episode_segments(milestone, waypoint) == [(0, 8, 4)]
    waypoint[20] = 0.0
    milestone[17:] = 20
    assert cs.episode_segments(milestone, waypoint) == [(0, 8, 4), (11, 23, 20)]
    assert cs.episode_segments(np.zeros(0, int), np.zeros((0, 4))) == []


def test_sensitivity_and_channel_statistics_on_synthetic_renderers(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    """A body-fixed renderer (the scene shifts by the focal length per radian of pitch) moves the
    latent with pitch, a level renderer (the control) does not, and both move it with yaw. A
    change of range alone is carried by the range swap, a change of colour alone by the colour
    swap."""
    models = _models(spec, tiny_cfg)
    rng = rng_for(1505)
    _, h, w = spec.obs_shape
    rows_, cols_ = np.mgrid[0 : 3 * h, 0 : 3 * w].astype(np.float32)
    phase = rng.uniform(0.0, 2.0 * math.pi, size=4)
    scene = np.stack([0.5 + 0.4 * np.sin(rows_ / 23.0 + cols_ / 41.0 + p) for p in phase]).astype(
        np.float32
    )  # smooth: a larger shift is a larger change
    focal = GazeboCamera().focal_px

    def render(q: np.ndarray, body_fixed: bool) -> np.ndarray:
        yaw, nose_up, _ = cs.euler_from_quat(q)
        rows = round(focal * math.tan(math.radians(nose_up))) if body_fixed else 0
        cols = round(focal * math.tan(yaw))
        frame = scene[:, h + rows : 2 * h + rows, w - cols : 2 * w - cols]
        return cs.quantize(frame[None])

    base_q = cs.quat_from_euler(0.0, 2.0, 0.0)
    for body_fixed in (True, False):
        frames = [render(base_q, body_fixed)]
        for value in (0.5, 2.0, 6.0):
            frames.append(
                render(cs.perturbed(np.zeros(3), base_q, "nose_up", value)[1], body_fixed)
            )
        frames.append(render(cs.perturbed(np.zeros(3), base_q, "yaw", 5.0)[1], body_fixed))
        z = cs.encode_views(models, np.stack(frames))
        d = cs._distance(z, z[0][None, :])
        if body_fixed:
            assert d[1] > 0.0 and d[2] > 0.0 and d[3] > 0.0
        else:
            assert np.all(d[1:4] == 0.0)  # pitch is invisible to a level camera
        assert d[4] > 0.0  # yaw moves both
    base = render(base_q, True)
    flip = base.copy()
    flip[0, 3, 40:44, 70:74] = 1.0 - flip[0, 3, 40:44, 70:74]  # a silhouette's range flips
    stack = np.stack([base, flip, cs.hybrid(flip, base), cs.hybrid(base, flip)])
    z = cs.encode_views(models, stack)
    full, colour_only, range_only = (float(v) for v in cs._distance(z[1:], z[0][None, :]))
    assert colour_only == 0.0 and range_only == pytest.approx(full) and full > 0.0
    tint = base.copy()
    tint[0, :3, 10:20, 10:20] *= 0.5  # control: a change of colour alone
    z = cs.encode_views(
        models, np.stack([base, tint, cs.hybrid(tint, base), cs.hybrid(base, tint)])
    )
    full, colour_only, range_only = (float(v) for v in cs._distance(z[1:], z[0][None, :]))
    assert range_only == 0.0 and colour_only == pytest.approx(full) and full > 0.0


# -- the whole study on the fake simulator ----------------------------------------------------------
def _sun_ahead_seed(start: int) -> int:
    seed = start
    while abs(cs.sun_relative_deg(seed, 0.0)) > cs.SUN_AHEAD_DEG:
        seed += 1
    return seed


def _fake_episode(
    directory: Path, name: str, scenario: Scenario, spec: InterfaceSpec, *, mirror: bool = False
) -> None:
    """A held-out episode as brain-vpa-collect writes it, with frames rendered as the fake
    simulator renders them: an approach that brakes nose-up to the waypoint, then rests. With
    ``mirror`` the recorded attitudes are the mirror of those the frames were rendered with."""
    cam = GazeboCamera()
    pinhole = PinholeCamera(cam.width, cam.height, cam.hfov_rad, cam.near_m, cam.depth_far_m)
    bridge = FakeGazeboBridge(
        str(directory / f"{name}.sock"),
        FakePx4Vehicle(FakePx4Config()),
        SystemMonotonicClock(),
        spec=spec,
        scene=gazebo_scene(scenario).to_json(),
    )
    n = 120
    goal = np.asarray(scenario.goal)
    s = np.minimum(np.arange(n) / 90.0, 1.0)
    progress = 1.0 - (1.0 - s) ** 2  # decelerating
    x = goal[0] * progress
    pitch = np.where(s < 1.0, 3.5 * s, 0.0)  # nose up while braking
    pose = np.column_stack([x, np.zeros(n), np.full(n, goal[2]), np.zeros(n)])
    waypoint = np.tile(goal, (n, 1))
    state = np.zeros((n, 17), dtype=np.float32)
    views = np.zeros((n, spec.n_views, *spec.obs_shape), dtype=np.uint8)
    for i in range(n):
        q = cs.quat_from_euler(0.0, float(pitch[i]), 0.0)
        rgb, depth = bridge._render(pose[i, :3], q)
        frame = frame_views(
            pinhole,
            np.frombuffer(rgb, np.uint8).reshape(cam.height, cam.width, 3),
            np.frombuffer(depth, "<f4").reshape(cam.height, cam.width),
            spec.n_views,
        )
        views[i] = np.rint(np.clip(frame, 0.0, 1.0) * 255.0).astype(np.uint8)
        state[i, 4:8] = cs.mirror_quat(q) if mirror else q
    distance = np.hypot(*(pose[:, :2] - goal[None, :2]).T)
    milestone = np.full(n, int(np.argmin(distance)), dtype=np.int64)
    np.savez_compressed(
        directory / f"{name}.npz",
        views=views,
        state=state,
        pose=pose.astype(np.float32),
        waypoint=waypoint.astype(np.float32),
        milestone=milestone,
        x_t_cap_us=np.arange(n, dtype=np.int64) * 20_000,
    )
    (directory / f"{name}.json").write_text(
        json.dumps({"plant": "px4_gazebo", "scenario": scenario.to_json()}), encoding="utf-8"
    )


def _layout(
    root: Path, spec: InterfaceSpec, tiny_cfg: ModelConfig, *, mirror: bool = False
) -> Path:
    run5 = root / "run5"
    for name, seed in (("it0", 1), ("it1", 2)):
        torch.manual_seed(seed)
        models = SubcorticalModels(spec, tiny_cfg)
        target = run5 / "runs" / name / "stage2"
        target.mkdir(parents=True)
        save_models(models, target / "best.pt")
    cal = run5 / "data" / "cal"
    dagger = run5 / "data" / "dagger"
    cal.mkdir(parents=True)
    dagger.mkdir(parents=True)
    config = ScenarioConfig(renderer=3, goal_distance_m=3.0)
    first = _sun_ahead_seed(500000)
    for k, seed in enumerate((first, _sun_ahead_seed(first + 1))):
        scenario = make_scenario(seed, config)
        _fake_episode(cal, f"dagger-cal-{seed}", scenario, spec, mirror=mirror)
        if k == 0:
            _fake_episode(dagger, f"dagger-it0-{seed}", scenario, spec)
    return run5


def _study_args(root: Path, run5: Path, out: str, stages: str) -> list[str]:
    return [
        "--out", str(root / out), "--run5", str(run5), "--simulator", "fake",
        "--device", "cpu", "--threads", "2", "--stages", stages, "--worlds", str(root / "worlds"),
        "--fidelity-worlds", "1", "--fidelity-frames", "2", "--fidelity-repeats", "1",
        "--sign-frames", "4", "--per-class", "1", "--poses", "1", "--examples", "1",
        "--allow-level-colour",
    ]  # fmt: skip


@pytest.mark.parametrize("mirror", [False, True], ids=["recorded", "mirrored-control"])
def test_the_study_runs_on_the_fake_simulator(
    tmp_path: Path, spec: InterfaceSpec, tiny_cfg: ModelConfig, mirror: bool
) -> None:
    """With episodes recorded as the fake renders them the probe reproduces them: the sign check
    passes in depth (the fake's colour is level, which the dry run allows), A1 finds no
    difference, and view (iv) and render (a) lie on the recorded frames. With the recorded
    attitudes mirrored (the control) the sign check fails and nothing else is rendered."""
    run5 = _layout(tmp_path, spec, tiny_cfg, mirror=mirror)
    stages = "encode,fidelity,replay,sensitivity,channels,summary"
    status = cs.main(_study_args(tmp_path, run5, "study", stages))
    out = tmp_path / "study"
    check = json.loads((out / "replay" / "sign_check.json").read_text())
    assert check["verdict"]["colour"] == "level"
    if mirror:
        assert status == 2 and check["verdict"]["range"] == "fail"
        assert not list((out / "replay").glob("ep*.npz")) and not (out / "sensitivity").exists()
        return
    assert status == 0, (out / "study.log").read_text()
    assert check["verdict"]["range"] == "pass"
    summary = json.loads((out / "summary.json").read_text())
    fidelity = summary["fidelity"]
    assert fidelity["worlds"] and "stands" in fidelity["verdict"]
    for world in fidelity["worlds"]:
        assert world["pairs"]["colour_p99"] == 0.0 and world["pairs"]["range_p99"] == 0.0
        assert all(v == 0.0 for v in world["latent_max_tau"].values())
    for name in ("it0", "it1"):
        ab = summary["replay"]["ab"][name]
        assert ab["goal"]["attitude_median"] == pytest.approx(
            0.0, abs=1e-6
        )  # the probe = the frame
        assert ab["arrival"]["level_median"] is not None
        rungs = summary["replay"]["rungs"][name]
        assert set(rungs) == set(cs.RUNGS)
        assert summary["sensitivity"][name]["same pose_median"] == pytest.approx(0.0, abs=1e-9)
        nose = summary["sensitivity"][name]["nose_up"]["median_tau"]
        assert nose[-1] > 0.0  # the fake's depth follows the attitude
    assert (out / "summary.txt").read_text().startswith("M15 phase A")
    assert list((out / "fidelity").glob("world-*.png"))
    # A rerun keeps every finished unit and renders nothing new.
    again = cs.main(_study_args(tmp_path, run5, "study", stages))
    assert again == 0
    log = (out / "study.log").read_text()
    assert log.count("simulator fake instance 0 up") == 1  # the rerun never needed the simulator


def test_the_study_log_keeps_the_lines_of_a_stopped_start(tmp_path: Path) -> None:
    """Each line reaches ``study.log`` as it is said, so a start that the block stops mid-way (its
    process killed, no ``finally`` run) keeps its lines and the resume adds to them. Control: a
    log written when an invocation ends, as the first version did, would hold only the resume's
    line here."""
    args = cs._parser().parse_args(
        ["--out", str(tmp_path / "study"), "--run5", str(tmp_path), "--device", "cpu"]
    )
    stopped = cs.Study(args)
    stopped.say("encode: 3 held-out episodes, 2 kept segments")
    # Neither close() nor main()'s end: as if the process were killed here.
    resumed = cs.Study(args)
    resumed.say("encode: done")
    log = (tmp_path / "study" / "study.log").read_text(encoding="utf-8").splitlines()
    assert log == ["encode: 3 held-out episodes, 2 kept segments", "encode: done"]


# -- A5, supersampled depth -------------------------------------------------------------------------
def test_subpixel_grid_and_jitter_turn_the_camera_by_the_offsets() -> None:
    """The 4 x 4 grid holds the sample centres of one pixel, and a jitter turns the camera so
    that the image moves by the offset: yaw by atan(du / f), nose up by atan(dv / f)."""
    grid = cs.subpixel_offsets(4)
    assert grid.shape == (16, 2)
    assert sorted(set(grid[:, 0].tolist())) == [-0.375, -0.125, 0.125, 0.375]
    assert np.allclose(grid.mean(axis=0), 0.0)
    assert np.array_equal(cs.subpixel_offsets(1), np.zeros((1, 2)))
    with pytest.raises(ValueError):
        cs.subpixel_offsets(0)
    focal = GazeboCamera().focal_px
    q = cs.quat_from_euler(0.3, 2.0, 0.5)
    position = np.array([1.0, 2.0, 1.5])
    p, qq = cs.jittered(position, q, 0.375, -0.125, focal)
    yaw0, nose0, roll0 = cs.euler_from_quat(q)
    yaw1, nose1, roll1 = cs.euler_from_quat(qq)
    assert np.array_equal(p, position)
    assert yaw1 - yaw0 == pytest.approx(math.atan(0.375 / focal), abs=1e-12)
    assert nose1 - nose0 == pytest.approx(math.degrees(math.atan(-0.125 / focal)), abs=1e-9)
    assert roll1 == pytest.approx(roll0, abs=1e-9)


def test_supersampled_range_follows_a_silhouette_that_point_sampling_flips() -> None:
    """A synthetic camera sees a depth edge at a column set by its yaw. Point-sampled, the edge's
    pixel flips between near and far as the edge crosses the pixel's centre; supersampled, it
    follows the edge's coverage of the pixel (within one grid step), and the colour channels stay
    as rendered. Control: where the range does not depend on the pose, supersampling changes
    nothing."""
    focal = GazeboCamera().focal_px
    near, far = 0.2, 0.8
    columns = np.arange(16, dtype=np.float64) + 0.5  # pixel centres

    def edge_camera(position: np.ndarray, q: np.ndarray, *, quantized: bool) -> np.ndarray:
        yaw, _, _ = cs.euler_from_quat(q)
        edge = 8.0 + focal * math.tan(yaw)  # the scene moves right as the camera turns left
        views = np.zeros((1, 4, 4, 16), dtype=np.float32)
        views[0, :3] = 0.25 + 0.03 * np.arange(16, dtype=np.float32)  # colour: a fixed ramp
        views[0, 3] = np.where(columns < edge, near, far)[None, :]
        return cs.quantize(views) if quantized else views

    grid = cs.subpixel_offsets(4)
    point_values, smooth_values = [], []
    for shift in np.linspace(0.05, 0.95, 10):  # the edge at 8 + shift: inside pixel 8
        q = cs.quat_from_euler(math.atan(shift / focal), 0.0, 0.0)
        point, smooth = cs.supersample_range(edge_camera, np.zeros(3), q, grid, focal)
        assert np.array_equal(smooth[:, :3], point[:, :3])  # the colour as rendered
        point_values.append(float(point[0, 3, 0, 8]))
        smooth_values.append(float(smooth[0, 3, 0, 8]))
        coverage = shift  # the share of pixel 8 left of the edge (near)
        expected = near * coverage + far * (1.0 - coverage)
        assert smooth_values[-1] == pytest.approx(expected, abs=(far - near) / 4 + 1 / 255)
    assert set(np.round(point_values, 3)) <= {round(near, 3), round(far, 3)}
    assert len(set(np.round(point_values, 3))) == 2  # the point-sampled pixel flips once
    assert all(b <= a + 1e-6 for a, b in itertools.pairwise(smooth_values))  # monotonic
    assert smooth_values[0] - smooth_values[-1] > 0.5 * (far - near)

    def flat_camera(position: np.ndarray, q: np.ndarray, *, quantized: bool) -> np.ndarray:
        views = np.full((1, 4, 4, 16), 0.4, dtype=np.float32)
        return cs.quantize(views) if quantized else views

    point, smooth = cs.supersample_range(
        flat_camera, np.zeros(3), np.array([1.0, 0, 0, 0]), grid, focal
    )
    assert np.array_equal(point, smooth)


def test_supersample_rule_at_its_boundary() -> None:
    """D7: every small perturbation below 0.25 tau for every encoder; 1 degree is not small."""
    small = [label for label in cs.SMALL_CHANNEL]

    def table(
        value: float, override: dict[str, float] | None = None
    ) -> dict[str, dict[str, dict[str, float | None]]]:
        per: dict[str, dict[str, float | None]] = {
            label: {"full_p95": (override or {}).get(label, value)} for label in small
        }
        per["nose up 1 deg"] = {"full_p95": 9.0}
        return {"it0": per, "it1": {label: {"full_p95": value} for label in small}}

    assert cs.supersample_verdict(table(0.2499)).startswith("supersampled depth keeps")
    verdict = cs.supersample_verdict(table(0.2499, {"nose up 0.05 deg": 0.25}))
    assert verdict.startswith("G11 stands") and "it0 at nose up 0.05 deg" in verdict
    missing = table(0.1)
    del missing["it1"]["yaw 0.05 deg"]
    assert cs.supersample_verdict(missing).startswith("undecided")
    assert cs.supersample_verdict({}).startswith("undecided")


def test_a5_on_the_fake_simulator_repeats_a4_and_reads_d7(
    tmp_path: Path, spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    """A4 and A5 on the same poses: A5's as-rendered half repeats A4's numbers, its supersampled
    half is written beside it with D7's reading, and the summary prints only the stages that ran.
    With A4's pose files copied into a new directory (the block's way) A5 repeats them there too;
    A4's numbers 1 % off are not repeated (control)."""
    run5 = _layout(tmp_path, spec, tiny_cfg, mirror=False)
    args = _study_args(tmp_path, run5, "a5", "encode,channels,supersample,summary")
    assert cs.main([*args, "--supersample", "2"]) == 0
    out = tmp_path / "a5"
    assert len(list((out / "supersample").glob("pose-*.npz"))) == 1
    summary = json.loads((out / "summary.json").read_text())
    assert summary["supersample_repeats_a4"] is True
    assert summary["supersample_grid"] == 4
    for name in ("it0", "it1"):
        point = summary["supersample"][name]["point"]
        assert point.keys() == summary["channels"][name].keys()
    assert summary["supersample_verdict"].startswith(("G11 stands", "supersampled depth keeps"))
    text = (out / "summary.txt").read_text()
    assert "A5, supersampled depth (1 poses, 2x2" in text and "READING A5 (D7)" in text
    assert "repeats A4 on these poses: yes" in text
    assert "A1, fidelity" not in text and "A3, sensitivity" not in text  # not run here
    # A rerun keeps the finished pose and opens no simulator.
    assert cs.main([*args, "--supersample", "2"]) == 0
    assert (out / "study.log").read_text().count("simulator fake instance 0 up") == 1
    # The block's way: A4's pose files copied from phase A's directory into A5's own.
    copied = tmp_path / "a5-copied"
    (copied / "channels").mkdir(parents=True)
    for f in (out / "channels").glob("pose-*.npz"):
        shutil.copy(f, copied / "channels" / f.name)
    again = _study_args(tmp_path, run5, "a5-copied", "encode,supersample,summary")
    assert cs.main([*again, "--supersample", "2"]) == 0
    assert json.loads((copied / "summary.json").read_text())["supersample_repeats_a4"] is True
    # Control: A4's numbers 1 % off are not repeated (the summary alone, on the same files).
    shutil.copytree(copied, tmp_path / "a5-off")
    for f in (tmp_path / "a5-off" / "channels").glob("pose-*.npz"):
        with np.load(f) as z:
            arrays = {k: z[k] * 1.01 if k.endswith("/full") else z[k] for k in z.files}
        np.savez(f, **arrays)
    off = _study_args(tmp_path, run5, "a5-off", "summary")
    assert cs.main(off) == 0
    assert (
        json.loads((tmp_path / "a5-off" / "summary.json").read_text())["supersample_repeats_a4"]
        is False
    )
    assert "repeats A4 on these poses: NO" in (tmp_path / "a5-off" / "summary.txt").read_text()
