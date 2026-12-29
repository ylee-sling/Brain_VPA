# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 15, phase B: the next run's defaults (J22, J25) and the pairings on ``ell_max``.

Seeded tests with controls:

* J25: the stack's and Stage 2's ``ell_max`` are one value (60 ms) in the code and in their
  YAMLs, so Stage 2's ``T_tail`` starts at the stack's knot (3); Eq. (36) and Proposition 4 in
  integer microseconds at 60 ms (11 missed decisions tolerated, 3 required; 2.469 and 4.089 m/s),
  with run 5's 45 ms as the control (12; 2.488 and 4.110); the governor's decision age on Gazebo
  follows it; run 5's checkpoints fly on the new default with D9's note, and on
  ``configs/stack_run5_timing.yaml`` with none.
* The pairings refuse two evaluations flown at different ``ell_max``, which their
  ``stack_overrides`` do not show.
* J22: the shield reads depth by default on Gazebo, a run without the depth shadow must say
  ``known``, and the other sources keep ``known``.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from brain_vpa.app.gazebo_plant import add_plant_arguments, apply_plant_options
from brain_vpa.app.run_px4_sitl import load_sitl_config
from brain_vpa.config import ChunkConfig, StackConfig, load_yaml
from brain_vpa.contracts.clock import ChunkTiming, tail_start_knot
from brain_vpa.contracts.packets import InterfaceSpec
from brain_vpa.contracts.world import Pose
from brain_vpa.embodiments.px4.config import PerceptionConfig
from brain_vpa.embodiments.px4.perception import GazeboPerception
from brain_vpa.eval import repeat, shield_ab
from brain_vpa.eval.missions import mission_base_stack, mission_profiles, mock_plant, seeded_models
from brain_vpa.eval.realtime import GazeboPlantConfig
from brain_vpa.eval.registry import RuntimeOptions, plant_runtime
from brain_vpa.eval.scenarios import make_scenario
from brain_vpa.eval.timing_sweep import ell_max_check
from brain_vpa.models import ModelConfig, checkpoint_chunk_tail, require_chunk_tail
from brain_vpa.platform.jetson import ORIN_NANO_SUPER_8GB
from brain_vpa.runtime.interpreter import RealtimeSettings
from brain_vpa.training.common import Stage2Config
from brain_vpa.training.losses import tail_start_knot as stage2_tail_start

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _timing(spec: InterfaceSpec, ell_max_us: int) -> ChunkTiming:
    return ChunkConfig(ell_max_us=ell_max_us).build(spec)


# -- J25 -------------------------------------------------------------------------------------------
def test_the_stack_and_stage_2_share_ell_max_and_so_the_tail(spec: InterfaceSpec) -> None:
    """One ``ell_max`` (60 ms) and one ``w`` in the stack and in Stage 2, in the code and in
    their YAMLs, so that Stage 2's ``T_tail`` starts at the stack's knot, 3. Control: at run 5's
    45 ms both start at knot 2, and a Stage 2 left at 45 ms under the new stack would not match."""
    stack, stage2 = StackConfig().chunk, Stage2Config()
    assert stack.ell_max_us == stage2.ell_max_us == 60_000
    assert stack.fade_us == stage2.fade_us == 10_000
    files = (
        load_yaml(CONFIGS / "quadrotor_px4_sitl.yaml")["chunk"],
        load_yaml(CONFIGS / "train_stage2.yaml"),
    )
    assert {int(f["ell_max_us"]) for f in files} == {60_000}
    assert {int(f["fade_us"]) for f in files} == {10_000}
    timing = stack.build(spec)
    trained = stage2_tail_start(stage2.fade_us, spec.knot_spacing_us, stage2.ell_max_us)
    assert timing.tail_start_knot == trained == 3
    assert tail_start_knot(ell_max_us=45_000, fade_us=10_000, knot_spacing_us=20_000) == 2
    assert _timing(spec, 45_000).tail_start_knot == 2 != timing.tail_start_knot
    # The first knot moves where ell_max + w crosses a knot: 50 ms is the first value for knot 3.
    assert _timing(spec, 49_999).tail_start_knot == 2 and _timing(spec, 50_000).tail_start_knot == 3
    assert isinstance(timing.tail_start_knot, int)


def test_run_5s_timing_file_changes_ell_max_only(spec: InterfaceSpec) -> None:
    """``configs/stack_run5_timing.yaml`` (for replays of run 5's arms) is the defaults but for
    ``ell_max`` at 45 ms, where run 5's checkpoints fly with nothing to say; on the defaults
    they fly with the note (control)."""
    replay = StackConfig.from_yaml(CONFIGS / "stack_run5_timing.yaml")
    assert replay.chunk.ell_max_us == 45_000
    assert dataclasses.replace(replay, chunk=StackConfig().chunk) == StackConfig()
    legacy = checkpoint_chunk_tail({}, spec.knot_spacing_us)
    assert require_chunk_tail(legacy, replay.chunk.build(spec), source="run 5") is None
    assert require_chunk_tail(legacy, StackConfig().chunk.build(spec), source="run 5") is not None


def test_eq_36_and_proposition_4_hold_at_60_ms_in_integer_microseconds(
    spec: InterfaceSpec,
) -> None:
    """At 60 ms Eq. (36) tolerates 11 missed decisions (3 required), with ``H Delta - 4 T_d - w``
    = 230,000 us as its bound; Proposition 4 caps the speed at 2.469 m/s at 3.5 m and 4.089 at
    7.45 m with the configured delays. Control: run 5's 45 ms, 12 and 2.488 / 4.110."""
    cfg = StackConfig()
    timing = cfg.chunk.build(spec)
    period = cfg.schedule.build().t_d_us
    assert (timing.horizon_us, period, timing.fade_us) == (320_000, 20_000, 10_000)
    assert timing.missed_decision_tolerance(period) == 11
    assert timing.tolerates(period, cfg.chunk.n_miss_required) and cfg.chunk.n_miss_required == 3
    timing.require_tolerance(period, 3)
    assert not timing.tolerates(period, 12)  # control: one more than it tolerates
    bound = timing.horizon_us - (cfg.chunk.n_miss_required + 1) * period - timing.fade_us
    assert bound == 230_000 and isinstance(bound, int) and timing.ell_max_us <= bound
    now, before = ell_max_check(60_000), ell_max_check(45_000)
    assert now["n_miss_tolerated"] == 11 and before["n_miss_tolerated"] == 12
    assert now["eq36_holds"] and now["eq36_bound_us"] == 230_000
    assert now["v_max_mps"]["configured"] == {"3.5m": 2.469, "7.45m": 4.089}
    assert before["v_max_mps"]["configured"] == {"3.5m": 2.488, "7.45m": 4.11}
    assert now["configured_ell_max_us"] == 60_000


def test_the_governor_on_gazebo_assumes_the_new_ell_max(tiny_cfg: ModelConfig) -> None:
    """J13's floor follows the stack: every planning profile's decision age is raised to 60 ms
    on Gazebo (they all lie below it); the mock keeps the planning profiles (control)."""
    cfg = StackConfig()  # full-size parameter counts: the planning profiles' own ages
    spec = cfg.spec()
    models = seeded_models(spec, StackConfig(model=tiny_cfg))
    planning = dataclasses.replace(RuntimeOptions(), **plant_runtime("mock"))
    gazebo = dataclasses.replace(RuntimeOptions(), **plant_runtime("px4_gazebo"))
    stack = mission_base_stack(
        cfg, mock_plant(spec, make_scenario(1)), models=models, options=planning
    )
    assert mission_profiles(stack, ORIN_NANO_SUPER_8GB, planning) is None
    floored = mission_profiles(stack, ORIN_NANO_SUPER_8GB, gazebo)
    assert floored is not None and {p.t_age_us for p in floored} == {60_000}


# -- the pairings ----------------------------------------------------------------------------------
def _flight(seed: int, ell_max_us: int | None) -> dict[str, Any]:
    timing: dict[str, Any] = {"process": {"gc": "flight", "shadow_every": 1}}
    if ell_max_us is not None:
        timing["ell_max_us"] = ell_max_us
    return {
        "arm": "A1.surprise",
        "seed": seed,
        "success": True,
        "outcome": "success",
        "final_distance_m": 0.3,
        "duration_s": 9.0,
        "real_time": {"timing": timing, "shield": {"points": "known"}},
    }


def _report(ell: list[int | None]) -> dict[str, Any]:
    seeds = [1_000_000 + i for i in range(len(ell))]
    return {
        "policy": "learner",
        "seeds": seeds,
        "stack_overrides": {"ladder.t_det_us": 60_000_000},
        "runtime": {"preconditions": True},
        "calibration": {"source": "/run5/runs/it1/calibration", "overrides": {}},
        "execution": {"inference": {"cuda float32": len(ell)}},
        "episodes": [_flight(s, e) for s, e in zip(seeds, ell, strict=True)],
    }


def test_the_pairings_refuse_two_evaluations_flown_at_different_ell_max() -> None:
    """Both reports show the same ``stack_overrides``, but run 5 flew 45 ms and a replay at the
    new default 60 ms: refused by both pairings. The same ``ell_max`` pairs (control); a report
    flown at two values reads as mixed; flights without a timing record (the mock) agree."""
    run5, replay = _report([45_000] * 4), _report([60_000] * 4)
    assert shield_ab.evaluation_settings(run5)["ell_max_us"] == 45_000
    assert repeat.compare(run5, copy.deepcopy(run5))["mismatches"] == []
    mismatches = repeat.compare(run5, replay)["mismatches"]
    assert any(m.startswith("ell_max_us") for m in mismatches)
    assert any("ell_max_us" in m for m in shield_ab.compare(run5, replay)["mismatches"])
    mixed = shield_ab.evaluation_settings(_report([45_000, 60_000, 60_000, 45_000]))
    assert str(mixed["ell_max_us"]).startswith("mixed")
    mock = _report([None] * 4)
    assert shield_ab.evaluation_settings(mock)["ell_max_us"] is None
    assert repeat.compare(mock, copy.deepcopy(mock))["mismatches"] == []


# -- J22 -------------------------------------------------------------------------------------------
def test_the_shield_reads_depth_by_default_on_gazebo() -> None:
    """J22: ``depth`` by default on the Gazebo plant and on the adapter's Gazebo source; a run
    without the depth shadow is refused unless it says ``known``; the known map and an external
    bridge keep ``known`` (controls); the adapter's YAML states the defaults."""
    assert GazeboPlantConfig().shield_points == "depth"
    off = RealtimeSettings(shadow_every=0)
    with pytest.raises(ValueError, match="must say shield_points 'known'"):
        GazeboPlantConfig(realtime=off)
    assert GazeboPlantConfig(realtime=off, shield_points="known").shield_points == "known"
    parser = argparse.ArgumentParser()
    add_plant_arguments(parser, plants=("mock", "px4_gazebo"))
    refused = parser.parse_args(["--plant", "px4_gazebo", "--shadow-every", "0"])
    with pytest.raises(SystemExit, match="--shield-points known"):
        apply_plant_options(refused, "mock", GazeboPlantConfig(), 2)
    said = parser.parse_args(
        ["--plant", "px4_gazebo", "--shadow-every", "0", "--shield-points", "known"]
    )
    assert (
        apply_plant_options(said, "mock", GazeboPlantConfig(), 2)["gazebo"].shield_points == "known"
    )
    gazebo = PerceptionConfig(source="gazebo", renderer=3)
    assert gazebo.shield_points is None and gazebo.shield_reads == "depth"
    assert (
        PerceptionConfig(source="gazebo", renderer=3, shield_points="known").shield_reads == "known"
    )
    assert PerceptionConfig().shield_reads == "known"
    assert PerceptionConfig(source="external").shield_reads == "known"
    with pytest.raises(ValueError, match="gazebo"):
        PerceptionConfig(shield_points="depth")
    # replace() keeps an explicit choice and re-resolves the default (brain-vpa-sitl's path).
    world = dataclasses.replace(PerceptionConfig(), source="gazebo", renderer=3)
    assert world.shield_reads == "depth"
    pinned = dataclasses.replace(
        PerceptionConfig(shield_points="known"), source="gazebo", renderer=3
    )
    assert pinned.shield_reads == "known"
    sitl = load_sitl_config(CONFIGS / "sitl_px4.yaml")
    assert sitl.perception.shield_points is None
    raw = yaml.safe_load((CONFIGS / "sitl_px4.yaml").read_text())["perception"]
    assert raw["shield_points"] is None


def test_the_gazebo_perception_hands_the_shield_depth_by_default(spec: InterfaceSpec) -> None:
    """With the default the shield reads what the receiver publishes (nothing before a frame);
    said ``known``, it reads the map's points (control)."""
    obstacles = ((2.0, 0.0),)
    depth = GazeboPerception(
        spec, PerceptionConfig(source="gazebo", renderer=3, obstacles_xy=obstacles)
    )
    known = GazeboPerception(
        spec,
        PerceptionConfig(
            source="gazebo", renderer=3, obstacles_xy=obstacles, shield_points="known"
        ),
    )
    assert depth.depth_shield and not known.depth_shield
    pose = Pose(position_m=np.array([0.0, 0.0, 1.5]), yaw_rad=0.0)
    assert depth.obstacles(pose).shape == (0, 3)
    assert known.obstacles(pose).shape[0] > 0
