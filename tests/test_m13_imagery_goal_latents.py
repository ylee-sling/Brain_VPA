# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Imagery and goal latents (Milestone 13), phase 1.

* F1 Stop-then-snapshot is on by default in the quadrotor stack (2 s), and every settled
  interrupt reports how long it waited and whether the bound cut the wait.
* F2 The per-flight sustain of UNCERTAINTY: a split-conformal order statistic of the longest
  run of ``sigma_bar >= sigma_crit`` per held-out episode, reported by ``brain-vpa-calibrate``
  and applied only on request (``--apply-uncertainty-sustain``, or
  ``brain-vpa-eval --uncertainty-sustain calibrated``). ``sigma_crit`` stays per decision.
* F3 Renderer 2: a textured, place-dependent world whose frames move continuously with the
  pose (no flips), the same in every process and in both plants; checkpoints, calibrations
  and shards record the renderer of their frames, and a mismatch is refused.
* F4 Eq. (30) on pairs from each sample's own episode (near and far), encoded outside the
  VICReg batch, with the M3 stretch reported on held-out pairs.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from brain_vpa.app import collect_dagger, run_eval
from brain_vpa.app.calibration import (
    calibrated_uncertainty_sustain,
    calibration_renderer,
    load_calibration,
)
from brain_vpa.basal_ganglia.escalation import LadderConfig
from brain_vpa.config import StackConfig
from brain_vpa.contracts import InterfaceSpec
from brain_vpa.contracts.world import Pose
from brain_vpa.cortex.text import HashTextEncoder
from brain_vpa.embodiments.px4.config import PerceptionConfig
from brain_vpa.embodiments.px4.perception import KnownMapPerception
from brain_vpa.embodiments.quadrotor import MockQuadConfig, MockQuadrotor
from brain_vpa.embodiments.rendering import (
    LEGACY_RENDERER,
    RENDERER_VERSION,
    SceneRenderer,
    depth_columns,
    render_views,
    require_renderer,
)
from brain_vpa.eval.dagger import BOOTSTRAP_RUNTIME, BOOTSTRAP_STACK, DaggerConfig, collect
from brain_vpa.eval.expert import ExpertConfig, PrivilegedExpert
from brain_vpa.eval.missions import (
    MissionConfig,
    check_renderers,
    fly,
    mission_stack,
    mock_plant,
    seeded_models,
)
from brain_vpa.eval.probe import MixingConfig, PerturbationConfig
from brain_vpa.eval.recorder import RunRecorder
from brain_vpa.eval.registry import ARMS, RuntimeOptions, apply_overrides
from brain_vpa.eval.report import build_report, to_markdown
from brain_vpa.eval.runner import EvalConfig, EvalResult, _PairedFlights, episode_metrics
from brain_vpa.eval.scenarios import ScenarioConfig, make_scenario
from brain_vpa.models import ModelConfig, SubcorticalModels, checkpoint_renderer
from brain_vpa.training import train_stage1_jepa, train_stage2_flow
from brain_vpa.training.calibrate import (
    calibrate_from_episodes,
    calibrate_uncertainty_sustain,
    conformal_minimum,
    longest_run,
)
from brain_vpa.training.common import OptimConfig, Stage1Config
from brain_vpa.training.data import (
    EpisodeSet,
    PairSampling,
    dataset_renderer,
    shard_renderer,
    synthetic_episodes,
)
from brain_vpa.training.loader import MemorySource, StepBatches
from brain_vpa.training.losses import (
    bilipschitz_loss,
    bilipschitz_pair_loss,
    stretch_metrics,
)

REPO = Path(__file__).resolve().parents[1]
ARM = "A1.surprise"
#: No dispersion brake or UNCERTAINTY: the LC-NE score is then the dwell term alone, which
#: grows on a milestone and crosses a low theta_0 in mid-flight (as in the M12 tests).
NO_DISPERSION = {"attenuation.sigma_lo": 1.0e8, "attenuation.sigma_crit": 1.0e9}
CLEAR = 1_000_003


# ===========================================================================
# F1. Stop-then-snapshot by default, with its waits reported
# ===========================================================================
def _flight(tiny_cfg: ModelConfig, overrides: dict[str, Any]) -> Any:
    """One expert-driven test mission on tiny random weights, geometric gate, the stack's
    defaults (stop-then-snapshot on) unless ``overrides`` say otherwise."""
    cfg = apply_overrides(StackConfig(model=tiny_cfg), {**BOOTSTRAP_STACK, **overrides})
    spec = cfg.spec()
    scenario = make_scenario(CLEAR, ScenarioConfig())
    plant = mock_plant(spec, scenario, ScenarioConfig().altitude_m)
    stack = mission_stack(
        cfg,
        plant,
        scenario,
        models=seeded_models(spec, cfg),
        options=dataclasses.replace(RuntimeOptions(), **BOOTSTRAP_RUNTIME),
        text=HashTextEncoder(spec.d_text),
    )
    recorder = RunRecorder(spec, keep_views=False)
    recorder.attach(
        stack,
        expert=PrivilegedExpert(scenario.obstacles_xy, scenario.obstacle_radius_m, ExpertConfig()),
        mixing=MixingConfig(beta=1.0),
        perturbation=PerturbationConfig(),
    )
    result = fly(stack, plant, scenario, MissionConfig(duration_s=12.0))
    log = recorder.finish()
    metrics = episode_metrics(
        ARM, scenario, log, result, stack, min_clearance_m=plant.min_clearance_m, cfg=EvalConfig()
    )
    return log, metrics


def test_stop_then_snapshot_is_the_default_and_reports_every_wait(tiny_cfg: ModelConfig) -> None:
    assert StackConfig().ladder.t_settle_us == 2_000_000
    low = {**NO_DISPERSION, "lcne.theta0": 0.15}  # a dwell wake in mid-flight
    log, metrics = _flight(tiny_cfg, low)
    d = log.decisions
    dwell = next(i for i, o in enumerate(d.origin) if o == "gate:DWELL")
    assert 0 < d.settle_wait_us[dwell] <= 2_000_000 and not d.settle_capped[dwell]
    raised = [i for i, o in enumerate(d.origin) if o is not None]
    quiet = [i for i, o in enumerate(d.origin) if o is None]
    waits = d.settle_wait_us[raised]
    assert (waits >= 0).all() and (waits <= 2_000_000).all()  # every raise waited, within the bound
    assert (d.settle_wait_us[quiet] == -1).all()
    assert metrics.settle_waits_ms == tuple(float(w) / 1e3 for w in waits)
    assert metrics.settle_capped == int(d.settle_capped.sum())
    # A short bound cuts the wait while the vehicle still moves: the wait is the bound.
    log, short = _flight(tiny_cfg, {**low, "ladder.t_settle_us": 200_000})
    first = next(i for i, o in enumerate(log.decisions.origin) if o == "gate:DWELL")
    assert log.decisions.settle_wait_us[first] == 200_000 and log.decisions.settle_capped[first]
    assert short.settle_capped >= 1 and 200.0 in short.settle_waits_ms
    # Negative control: --settle-us 0 raises at once and reports no wait.
    log, off = _flight(tiny_cfg, {**low, "ladder.t_settle_us": 0})
    assert off.settle_waits_ms == () and off.settle_capped == 0
    assert (log.decisions.settle_wait_us == -1).all()
    # The report pools the waits per arm.
    result = EvalResult(
        config=EvalConfig(arms=(ARM,)),
        arms=(ARMS[ARM],),
        seeds=(1, 2),
        episodes={ARM: [metrics, short]},
        stack={ARM: {}},
    )
    report = build_report(result)
    settle = report["arms"][ARM]["settle"]
    assert settle["n"] == len(metrics.settle_waits_ms) + len(short.settle_waits_ms)
    assert settle["capped"] == short.settle_capped and settle["max_ms"] <= 2000.0
    assert "settle ms" in to_markdown(report)


def test_settle_us_zero_turns_it_off_from_the_command_line() -> None:
    args = run_eval._parser().parse_args(["--settle-us", "0", "--out", "x"])
    cfg = run_eval.apply_shared_options(EvalConfig(), args)
    assert cfg.stack_overrides["ladder.t_settle_us"] == 0
    stack = apply_overrides(StackConfig(), cfg.stack_overrides)
    assert stack.ladder.t_settle_us == 0 and LadderConfig().t_settle_us == 2_000_000


# ===========================================================================
# F2. Per-flight UNCERTAINTY sustain
# ===========================================================================
def test_longest_run_counts_consecutive_alarms() -> None:
    assert longest_run(np.array([], dtype=bool)) == 0
    assert longest_run(np.array([False, False])) == 0
    assert longest_run(np.array([True, False, True, True, True, False, True, True])) == 3
    assert longest_run(np.ones(7, dtype=bool)) == 7


def _runs_episode(rng: np.random.Generator, length: int = 200) -> np.ndarray:
    """A filtered dispersion trace whose excursions above 1.0 last a geometric number of
    decisions (mean 4)."""
    trace = np.zeros(length)
    t = 0
    while t < length:
        t += int(rng.integers(5, 40))
        run = int(rng.geometric(0.25))
        trace[t : t + run] = 1.5
        t += run
    return trace


def test_uncertainty_sustain_is_a_split_conformal_order_statistic() -> None:
    rng = np.random.default_rng(0)
    held_out = [_runs_episode(rng) for _ in range(39)]
    result = calibrate_uncertainty_sustain(held_out, 1.0, sustain=5, alpha=0.05)
    runs = np.array([longest_run(f >= 1.0) for f in held_out])
    rank = math.ceil(40 * 0.95)
    assert result.rank == rank == 38 and result.level == pytest.approx(1 - 38 / 40)
    assert result.conformal_sustain == int(np.sort(runs)[rank - 1]) + 1
    assert result.alarmed == int((runs >= 5).sum())
    # On fresh flights from the same distribution the share that raises UNCERTAINTY stays
    # near alpha; the stack's default sustain (5) alarms most of them (negative control).
    fresh = np.array([longest_run(_runs_episode(rng) >= 1.0) for _ in range(2000)])
    assert np.mean(fresh >= result.conformal_sustain) <= 0.05 + 0.03
    assert np.mean(fresh >= 5) > 0.5
    # Too few episodes: the largest run plus one, no level, a warning.
    few = calibrate_uncertainty_sustain(held_out[:10], 1.0, sustain=5, alpha=0.05)
    assert few.conformal_sustain == int(runs[:10].max()) + 1 and math.isnan(few.level)
    assert few.warnings and conformal_minimum(0.05) > 10
    with pytest.raises(ValueError):
        calibrate_uncertainty_sustain(held_out, 1.0, sustain=0)


def test_calibration_reports_the_sustain_and_applies_it_unless_opted_out(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    # Milestone 14 made applying the default; opting out reports it only (the control arm).
    torch.manual_seed(0)
    models = SubcorticalModels(spec, tiny_cfg).eval()
    data = EpisodeSet(synthetic_episodes(spec, n_episodes=6, length=40, seed=3), spec, nu=5)
    reported = calibrate_from_episodes(
        models, data, ood_bank_frames=64, apply_uncertainty_sustain=False
    )
    assert reported.uncertainty is not None and not reported.uncertainty_applied
    assert "sustain" not in reported.overrides.get("fast", {})
    block = reported.uncertainty.summary(applied=False)
    assert block["episodes"] == 6 and block["conformal_sustain"] >= 1 and not block["applied"]
    assert block["sigma_crit"] == reported.overrides["attenuation"]["sigma_crit"]
    applied = calibrate_from_episodes(models, data, ood_bank_frames=64)
    assert applied.uncertainty is not None and applied.uncertainty_applied
    assert applied.overrides["fast"]["sustain"] == applied.uncertainty.clamped_sustain


def test_eval_option_resolves_the_calibrated_sustain(tmp_path: Path) -> None:
    folder = tmp_path / "calibration"
    folder.mkdir()
    (folder / "calibration.yaml").write_text("attenuation: {sigma_crit: 0.2}\n")
    (folder / "summary.json").write_text(json.dumps({"uncertainty": {"conformal_sustain": 9}}))
    assert calibrated_uncertainty_sustain(folder) == 9
    assert calibrated_uncertainty_sustain(folder / "calibration.yaml") == 9

    def overrides(*argv: str) -> dict[str, Any]:
        args = run_eval._parser().parse_args([*argv, "--out", "x"])
        return dict(run_eval.apply_shared_options(EvalConfig(), args).stack_overrides)

    assert (
        overrides("--uncertainty-sustain", "calibrated", "--calibration", str(folder))[
            "fast.sustain"
        ]
        == 9
    )
    assert overrides("--uncertainty-sustain", "7")["fast.sustain"] == 7
    assert "fast.sustain" not in overrides("--calibration", str(folder))  # off by default
    for bad in (["--uncertainty-sustain", "0"], ["--uncertainty-sustain", "calibrated"]):
        with pytest.raises(SystemExit):
            overrides(*bad)
    (folder / "summary.json").write_text("{}")
    with pytest.raises(ValueError, match="UNCERTAINTY sustain"):
        calibrated_uncertainty_sustain(folder)


# ===========================================================================
# F3. Renderer 2 and the renderer record
# ===========================================================================
def _camera(spec: InterfaceSpec, seed: int, renderer: int = RENDERER_VERSION) -> SceneRenderer:
    scenario = make_scenario(seed)
    return SceneRenderer(
        spec,
        scenario.obstacles_xy,
        radius_m=scenario.obstacle_radius_m,
        fov_rad=1.5,
        depth_range_m=8.0,
        renderer=renderer,
        texture_seed=scenario.seed,
    )


def test_renderer2_frames_depend_on_the_place_and_nothing_else(spec: InterfaceSpec) -> None:
    open_world = SceneRenderer(
        spec, np.zeros((0, 2)), radius_m=0.3, fov_rad=1.5, depth_range_m=8.0, texture_seed=5
    )
    poses = [
        (np.array([x, y, 1.5]), yaw)
        for x in (0.0, 1.0, 2.0)
        for y in (0.0, 0.5)
        for yaw in (0.0, 0.4)
    ]
    frames = [open_world.render(p, yaw) for p, yaw in poses]
    for frame in frames:
        assert frame.shape == (spec.n_views, *spec.obs_shape) and frame.dtype == np.float32
        assert float(frame.min()) >= 0.0 and float(frame.max()) <= 1.0
    digests = {
        hashlib.sha256(np.rint(f * 255).astype(np.uint8).tobytes()).hexdigest() for f in frames
    }
    assert len(digests) == len(frames)  # no obstacle in view, yet every place looks different
    assert np.array_equal(open_world.render(*poses[0]), frames[0])  # a pure function
    lower = open_world.render(np.array([0.0, 0.0, 1.2]), 0.0)
    assert not np.array_equal(lower, frames[0])  # the altitude is visible
    # Negative control: renderer 1 draws one frame for every place without an obstacle.
    legacy = SceneRenderer(
        spec, np.zeros((0, 2)), radius_m=0.3, fov_rad=1.5, depth_range_m=8.0, renderer=1
    )
    assert all(np.array_equal(legacy.render(p, y), legacy.render(*poses[0])) for p, y in poses)
    # Each world has its own textures: the same pose in two worlds differs.
    other = SceneRenderer(
        spec, np.zeros((0, 2)), radius_m=0.3, fov_rad=1.5, depth_range_m=8.0, texture_seed=6
    )
    assert not np.array_equal(other.render(*poses[0]), frames[0])


def test_renderer2_moves_continuously_with_the_pose(spec: InterfaceSpec) -> None:
    """A millimetre or a twentieth of a degree moves no pixel by a quarter of its range:
    cylinder edges, cylinder bases and the skyline cover sub-pixels fractionally."""
    seed = 1_000_015  # a blocked world: cylinders in view
    position, yaw = np.array([0.5, 0.2, 1.5]), 0.05
    legacy = _camera(spec, seed, renderer=LEGACY_RENDERER)
    # Negative control: the column renderer flips whole columns under such a turn.
    turn = math.radians(0.05)
    flipped = None
    for k in range(400):
        heading = yaw + k * 1e-4
        change = np.abs(legacy.render(position, heading + turn) - legacy.render(position, heading))
        if change.max() > 0.25:
            flipped = heading
            break
    assert flipped is not None
    camera = _camera(spec, seed)
    rng = np.random.default_rng(1)
    for heading in (flipped, yaw, yaw + 0.3):
        base = camera.render(position, heading)
        turned = np.abs(camera.render(position, heading + turn) - base)
        step = rng.standard_normal(3)
        moved = np.abs(camera.render(position + 1e-3 * step / np.linalg.norm(step), heading) - base)
        assert turned.max() < 0.15 and moved.max() < 0.15
        assert turned.mean() < 2e-3 and moved.mean() < 2e-3


_SUBPROCESS_RENDER = """
import hashlib, sys
import numpy as np
from brain_vpa.contracts.packets import quadrotor_px4_sitl_spec
from brain_vpa.embodiments.rendering import SceneRenderer
from brain_vpa.eval.scenarios import make_scenario
sc = make_scenario(1_000_015)
camera = SceneRenderer(quadrotor_px4_sitl_spec(), sc.obstacles_xy, radius_m=0.3, fov_rad=1.5,
                       depth_range_m=8.0, texture_seed=sc.seed)
h = hashlib.sha256()
for x, yaw in ((0.5, 0.05), (1.7, -0.4), (3.1, 2.0)):
    h.update(camera.render(np.array([x, 0.2, 1.4]), yaw).tobytes())
print(h.hexdigest())
"""


def test_renderer2_is_bitwise_the_same_in_another_process(spec: InterfaceSpec) -> None:
    camera = _camera(spec, 1_000_015)
    h = hashlib.sha256()
    for x, yaw in ((0.5, 0.05), (1.7, -0.4), (3.1, 2.0)):
        h.update(camera.render(np.array([x, 0.2, 1.4]), yaw).tobytes())
    out = subprocess.run(
        [sys.executable, "-c", _SUBPROCESS_RENDER], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == h.hexdigest()


def test_mock_plant_and_known_map_perception_draw_the_same_frames(spec: InterfaceSpec) -> None:
    scenario = make_scenario(1_000_015)
    plant = mock_plant(spec, scenario)
    perception = KnownMapPerception(
        spec,
        PerceptionConfig(
            obstacles_xy=tuple((float(x), float(y)) for x, y in scenario.obstacles_xy),
            obstacle_radius_m=scenario.obstacle_radius_m,
            texture_seed=scenario.seed,
        ),
    )
    for position, yaw in ((np.array([0.0, 0.0, 1.5]), 0.0), (np.array([2.5, -0.6, 1.3]), 0.7)):
        plant.position, plant.yaw = position.copy(), yaw
        _, views = perception.views(Pose(position, yaw), 0)
        assert np.array_equal(plant.observe(0).views, views)
    with pytest.raises(ValueError, match="renderer"):
        PerceptionConfig(renderer=3)
    with pytest.raises(ValueError, match="renderer"):
        MockQuadConfig(renderer=0)


def test_renderer1_is_the_column_renderer_of_milestones_1_to_12(spec: InterfaceSpec) -> None:
    scenario = make_scenario(1_000_015, ScenarioConfig(renderer=LEGACY_RENDERER))
    plant = mock_plant(spec, scenario)
    plant.position, plant.yaw = np.array([0.7, 0.1, 1.5]), 0.2
    depth = depth_columns(
        plant.position,
        plant.yaw,
        scenario.obstacles_xy,
        radius_m=0.3,
        fov_rad=1.5,
        depth_range_m=8.0,
        width=spec.obs_shape[2],
    )
    assert np.array_equal(plant.observe(0).views, render_views(spec, depth / 8.0))


def test_worlds_record_their_renderer_and_milestone_frames_are_unique(
    tmp_path: Path, tiny_cfg: ModelConfig
) -> None:
    summary = collect(
        DaggerConfig(episodes=1, tag="r2", seed_base=7), StackConfig(model=tiny_cfg), tmp_path
    )
    (path,) = summary.written
    sidecar = json.loads(path.with_suffix(".json").read_text())
    assert sidecar["scenario"]["renderer"] == RENDERER_VERSION == shard_renderer(path)
    with np.load(path) as z:
        views, milestone, pose = z["views"], z["milestone"], z["pose"]
    for t, m in enumerate(milestone):
        if m != t and np.linalg.norm(pose[t, :3] - pose[m, :3]) > 1.0:
            assert not np.array_equal(views[t], views[m])  # renderer 1 aliased 30 % of these
    manifest = json.loads(summary.manifest.read_text())
    assert manifest["dagger"]["scenario"]["renderer"] == RENDERER_VERSION


def test_shards_name_one_renderer(tmp_path: Path) -> None:
    def shard(name: str, sidecar: dict[str, Any] | None) -> Path:
        path = tmp_path / f"{name}.npz"
        path.write_bytes(b"")
        if sidecar is not None:
            path.with_suffix(".json").write_text(json.dumps(sidecar))
        return path

    new = shard("new", {"scenario": {"seed": 1, "renderer": 2}})
    old = shard("old", {"scenario": {"seed": 1}})  # written before Milestone 13
    bare = shard("bare", None)  # synthetic or external data
    assert (shard_renderer(new), shard_renderer(old), shard_renderer(bare)) == (2, 1, None)
    assert dataset_renderer([new, bare]) == 2 and dataset_renderer([bare]) is None
    with pytest.raises(ValueError, match="different renderers"):
        dataset_renderer([new, old])


def test_checkpoints_record_their_renderer_and_old_ones_count_as_renderer_1(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    models = SubcorticalModels(spec, tiny_cfg)
    assert models.renderer is None and models.checkpoint()["renderer"] is None
    models.renderer = 2
    payload = models.checkpoint()
    assert checkpoint_renderer(payload) == 2
    restored = SubcorticalModels(spec, tiny_cfg)
    restored.load_checkpoint(payload)
    assert restored.renderer == 2
    legacy = {k: v for k, v in payload.items() if k != "renderer"}
    restored.load_checkpoint(legacy)
    assert restored.renderer == LEGACY_RENDERER == checkpoint_renderer(legacy)
    with pytest.raises(ValueError, match="unknown renderer"):
        checkpoint_renderer({"renderer": 7})
    require_renderer(None, 2, source="untrained weights")  # nothing recorded: passes
    with pytest.raises(ValueError, match="--renderer 1"):
        require_renderer(1, 2, source="the checkpoint")


def test_flights_refuse_checkpoints_and_calibrations_of_another_renderer(
    tmp_path: Path, spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    models = SubcorticalModels(spec, tiny_cfg)
    old = tmp_path / "old.pt"
    torch.save({k: v for k, v in models.checkpoint().items() if k != "renderer"}, old)
    check_renderers(LEGACY_RENDERER, checkpoints=[old])
    with pytest.raises(ValueError, match="renderer 1"):
        check_renderers(RENDERER_VERSION, checkpoints=[old])
    folder = tmp_path / "cal"
    folder.mkdir()
    (folder / "calibration.yaml").write_text("attenuation: {sigma_crit: 0.2}\n")
    assert load_calibration(folder).renderer is None  # no summary: nothing recorded
    (folder / "summary.json").write_text("{}")
    assert calibration_renderer(folder) == LEGACY_RENDERER  # a summary from before M13
    (folder / "summary.json").write_text(json.dumps({"renderer": 2}))
    assert load_calibration(folder).renderer == 2
    cfg = dataclasses.replace(
        EvalConfig(arms=(ARM,), episodes=1, allow_untrained=True), calibration=str(folder)
    )
    legacy_eval = dataclasses.replace(cfg, scenario=ScenarioConfig(renderer=LEGACY_RENDERER))
    _PairedFlights(cfg, StackConfig(model=tiny_cfg))  # renderer 2 everywhere
    with pytest.raises(ValueError, match="calibration"):
        _PairedFlights(legacy_eval, StackConfig(model=tiny_cfg))
    with pytest.raises(ValueError, match="checkpoint"):
        _PairedFlights(
            dataclasses.replace(cfg, checkpoints={"*": str(old)}), StackConfig(model=tiny_cfg)
        )
    # The command lines select the renderer.
    args = run_eval._parser().parse_args(["--renderer", "1", "--out", "x"])
    assert run_eval.apply_shared_options(EvalConfig(), args).scenario.renderer == 1
    parsed = collect_dagger._parser().parse_args(["--renderer", "1", "--out", "x"])
    assert parsed.renderer == 1


def test_training_records_the_renderer_of_its_data(tmp_path: Path, spec: InterfaceSpec) -> None:
    data = tmp_path / "data"
    data.mkdir()
    for i, episode in enumerate(synthetic_episodes(spec, n_episodes=3, length=24, seed=0)):
        path = data / f"e{i}.npz"
        episode.save(path)
        path.with_suffix(".json").write_text(json.dumps({"scenario": {"renderer": 2}}))
    stage1 = tmp_path / "stage1"
    common = ["--tiny", "--data", str(data), "--batch-size", "8", "--max-steps", "1"]
    assert train_stage1_jepa.main([*common, "--out", str(stage1)]) == 0
    payload = torch.load(stage1 / "models.pt", weights_only=True)
    assert checkpoint_renderer(payload) == 2
    # Stage 2 refuses a Stage 1 checkpoint trained on another renderer's frames.
    payload["renderer"] = 1
    torch.save(payload, stage1 / "renderer1.pt")
    with pytest.raises(SystemExit, match="renderer 1"):
        train_stage2_flow.main(
            [*common, "--stage1", str(stage1 / "renderer1.pt"), "--out", str(tmp_path / "s2")]
        )


def test_configurations_state_the_renderer(spec: InterfaceSpec) -> None:
    for name in ("dagger.yaml", "eval_ablations.yaml"):
        assert yaml.safe_load((REPO / "configs" / name).read_text())["scenario"]["renderer"] == 2
    sitl = yaml.safe_load((REPO / "configs" / "sitl_px4.yaml").read_text())["perception"]
    assert sitl["renderer"] == 2 and sitl["texture_seed"] == 0
    assert MockQuadrotor(spec, np.zeros((0, 2))).cfg.renderer == RENDERER_VERSION


# ===========================================================================
# F4. Eq. (30) on same-episode pairs
# ===========================================================================
def test_pair_sampling_stays_inside_each_episode() -> None:
    sampling = PairSampling(near_probability=0.5, near_steps=4)
    rng = np.random.default_rng(0)
    lengths = rng.integers(2, 30, size=5000)
    steps = rng.integers(0, lengths)
    partner, near = sampling.draw(lengths, steps, rng)
    assert ((partner >= 0) & (partner < lengths)).all() and (partner != steps).all()
    assert (np.abs(partner - steps)[near] <= 4).all()
    assert 0.45 < near.mean() < 0.55
    again = sampling.draw(lengths, steps, np.random.default_rng(1))
    assert np.array_equal(again[0], sampling.draw(lengths, steps, np.random.default_rng(1))[0])
    with pytest.raises(ValueError):
        PairSampling(near_steps=0)


def test_batches_carry_partners_from_the_same_episode_and_the_same_samples(
    spec: InterfaceSpec,
) -> None:
    episodes = synthetic_episodes(spec, n_episodes=3, length=30, seed=2)
    source = MemorySource(episodes, ["a", "b", "c"])
    options = {"nu": 5, "batch_size": 16, "seed": 3, "stream": 1}
    plain = StepBatches(source, spec, **options)
    paired = StepBatches(source, spec, pairs=PairSampling(), **options)
    a, b = plain[4], paired[4]
    assert a.views_pair is None and b.views_pair is not None and b.task_state_pair is not None
    assert torch.equal(a.views, b.views) and torch.equal(a.task_state, b.task_state)  # type: ignore[arg-type]
    for i in range(16):  # each partner's task state is a row of the sample's own episode
        row = b.task_state[i].numpy()  # type: ignore[index]
        owner = next(e for e in episodes if (e.task_state == row).all(axis=1).any())  # type: ignore[union-attr]
        assert (owner.task_state == b.task_state_pair[i].numpy()).all(axis=1).any()  # type: ignore[union-attr]
    assert torch.equal(b.views_pair, paired[4].views_pair)  # type: ignore[arg-type]


def test_pair_loss_is_eq30_and_the_batch_mode_keeps_its_permutation() -> None:
    generator = torch.Generator().manual_seed(0)
    z, y = torch.randn(32, 8, generator=generator), torch.randn(32, 5, generator=generator)
    z2, y2 = torch.randn(32, 8, generator=generator), torch.randn(32, 5, generator=generator)
    dz, dy = (z - z2).norm(dim=1) / 2.0, (y - y2).norm(dim=1)
    by_hand = (
        torch.relu(0.5 * dy / 3.0 - dz) ** 2 * (dy > 0.05) + torch.relu(dz - 4.0 * dy / 3.0) ** 2
    ).mean()
    value = bilipschitz_pair_loss(
        z, z2, y, y2, mu0=0.5, l0=4.0, nuisance_scale=0.05, z_scale=2.0, y_scale=3.0
    )
    assert torch.allclose(value, by_hand)
    seed = torch.Generator().manual_seed(9)
    partner = torch.randperm(32, generator=torch.Generator().manual_seed(9))
    batch_mode = bilipschitz_loss(z, y, mu0=0.5, l0=4.0, nuisance_scale=0.05, generator=seed)
    assert torch.equal(
        batch_mode,
        bilipschitz_pair_loss(z, z[partner], y, y[partner], mu0=0.5, l0=4.0, nuisance_scale=0.05),
    )
    with pytest.raises(ValueError):
        bilipschitz_pair_loss(z, z2, y, y2, mu0=5.0, l0=4.0, nuisance_scale=0.05)


def test_stretch_metrics_estimate_the_m3_constants() -> None:
    rng = np.random.default_rng(0)
    dy = rng.uniform(0.1, 2.0, size=4000)
    near = np.arange(4000) < 2000
    dz = np.where(near, 2.0 * dy, 0.7 * dy)
    dz[:50] = 3.0 * dy[:50]  # a few near pairs stretched more: the 99th percentile sees them
    out = stretch_metrics(dz, dy, dy, near, nuisance_scale=0.05)
    assert out["stretch_local"] == pytest.approx(3.0) and out["stretch_min"] == pytest.approx(0.7)
    assert out["stretch_ratio"] == pytest.approx(3.0 / 0.7) and math.isnan(out["hover_dstale"])
    hover = stretch_metrics(
        [0.01, 0.2], [0.001, 0.002], [0.001, 0.002], [True, True], nuisance_scale=0.05
    )
    assert hover["hover_dstale"] == pytest.approx(0.2, rel=0.02) and hover["pairs_hover"] == 2
    assert math.isnan(hover["stretch_local"]) and math.isnan(hover["stretch_min"])


def test_stage1_trains_on_episode_pairs_and_reports_the_stretch(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    data = EpisodeSet(synthetic_episodes(spec, n_episodes=3, length=40, seed=1), spec, nu=5)
    for mode in ("episode", "batch"):
        cfg = Stage1Config(
            model=tiny_cfg,
            optim=OptimConfig(batch_size=8, max_steps=2, warmup_steps=1),
            bilipschitz_pairs=mode,
        )
        assert (cfg.training_pairs() is not None) == (mode == "episode")
        assert cfg.validation_pairs() is not None  # both modes measure the stretch
        trainer = train_stage1_jepa.Stage1Trainer(spec, cfg, torch.device("cpu"))
        trainer.prepare_bilipschitz(data)
        rng = np.random.default_rng(0)
        batch = next(data.batches(8, rng, pairs=cfg.training_pairs()))
        terms = trainer.losses(batch)
        assert (terms.z_pair is not None) == (mode == "episode")
        if terms.z_pair is not None:
            assert terms.z_pair.requires_grad  # the partner trains the online encoder too
        assert math.isfinite(float(trainer.step(batch)["bilipschitz"]))
        validation = [
            data.batch(
                rng.integers(0, len(data), size=8), pairs=cfg.validation_pairs(), pair_rng=rng
            )
            for _ in range(4)
        ]
        scores = trainer.validate(validation)
        assert {"stretch_local", "stretch_min", "stretch_ratio"} <= set(scores)
        assert all(math.isfinite(scores[k]) for k in ("stretch_local", "stretch_min"))
        assert {"stretch_local", "hover_dstale"} <= trainer.validation_metrics(data)
    # Negative control: the episode mode refuses a batch without partners.
    cfg = Stage1Config(model=tiny_cfg, optim=OptimConfig(batch_size=8))
    trainer = train_stage1_jepa.Stage1Trainer(spec, cfg, torch.device("cpu"))
    with pytest.raises(ValueError, match="partners"):
        trainer.losses(next(data.batches(8, np.random.default_rng(0))))


def test_stage1_yaml_states_the_new_defaults() -> None:
    data = yaml.safe_load((REPO / "configs" / "train_stage1.yaml").read_text())
    assert data["bilipschitz_pairs"] == "episode" == Stage1Config().bilipschitz_pairs
    assert data["pairs"] == dataclasses.asdict(PairSampling())
    with pytest.raises(ValueError, match="bilipschitz_pairs"):
        Stage1Config(bilipschitz_pairs="world")
