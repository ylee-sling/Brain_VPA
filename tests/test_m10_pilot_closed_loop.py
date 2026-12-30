# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Fixes from the NCP pilot: a policy trained on expert demonstrations flies to its goals.

* Closed loop: Stage 2 trained on collected expert demonstrations reaches its goals with
  positive goal alignment; under K2 (negative control) the decode copies the previous command.
* Checkpoints record their routing switches (K1, K2) and a mismatched load is refused.
* ``sigma_lo`` / ``sigma_crit`` are quantiles of the filtered runtime statistic (Eq. 5).
* A non-positive conformal ``tau`` is left out of the calibration, with a warning.
* Lasting conditions (NOVEL, UNCERTAINTY) escalate once per contiguous episode.
* Eq. (30) in the units of M3 does not oppose the latent spread VICReg sets.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from conftest import SEED, rng_for

from brain_vpa.amygdala.attenuation import AttenuationConfig
from brain_vpa.app.assembly import build_stack, load_models
from brain_vpa.app.calibration import load_calibration
from brain_vpa.basal_ganglia.escalation import LadderConfig, Level
from brain_vpa.cerebellum.forward import DispersionFilter, filter_dispersion, filter_step
from brain_vpa.config import BusConfig, ChunkConfig, StackConfig
from brain_vpa.contracts import (
    AllostaticEnvelope,
    GoalPacket,
    InterfaceSpec,
    SymbolicPrecondition,
)
from brain_vpa.diencephalon.thalamus.ood import OodMonitor
from brain_vpa.embodiments.quadrotor import MockQuadrotor
from brain_vpa.eval.dagger import BOOTSTRAP_RUNTIME, BOOTSTRAP_STACK, DaggerConfig, collect
from brain_vpa.eval.missions import MissionConfig
from brain_vpa.eval.recorder import DecisionLog, ResourceLog, RunLog, TickLog
from brain_vpa.eval.registry import ARMS
from brain_vpa.eval.runner import EpisodeMetrics, EvalConfig, goal_alignment, run_paired
from brain_vpa.eval.scenarios import ScenarioConfig
from brain_vpa.models import LEGACY_ROUTING, ModelConfig, SubcorticalModels, checkpoint_routing
from brain_vpa.runtime.fast_loop import FastLoopConfig
from brain_vpa.training import calibrate
from brain_vpa.training.common import OptimConfig, Stage1Config, Stage2Config, save_models
from brain_vpa.training.data import Episode, EpisodeSet, load_episodes, synthetic_episodes
from brain_vpa.training.losses import bilipschitz_loss, copycat_swap_test, task_distance_scale
from brain_vpa.training.train_stage1_jepa import Stage1Trainer
from brain_vpa.training.train_stage2_flow import Stage2Trainer

#: Everything but the policy out of the way: no dispersion brake or UNCERTAINTY, no LC-NE wake
#: (and, without a calibration, no OOD bank, so no NOVEL).
QUIET = {"attenuation.sigma_lo": 1.0e8, "attenuation.sigma_crit": 1.0e9, "lcne.theta0": 1.0e9}
DEMOS, STEPS, BATCH = 6, 250, 32


# ===========================================================================
# Closed loop: Stage 2 on expert demonstrations flies to its goals
# ===========================================================================
@pytest.fixture(scope="module")
def demonstrations(
    tmp_path_factory: pytest.TempPathFactory, spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> EpisodeSet:
    """Expert demonstrations collected through the full stack (beta = 1, K3 perturbation),
    exactly as the pilot's first round collects them."""
    root = tmp_path_factory.mktemp("demonstrations")
    torch.manual_seed(SEED)
    summary = collect(DaggerConfig(episodes=DEMOS, tag="demo"), StackConfig(model=tiny_cfg), root)
    assert len(summary.written) == DEMOS and summary.outcomes == {"success": DEMOS}
    return EpisodeSet(load_episodes(root), spec, nu=tiny_cfg.nu)


def _train_policy(
    data: EpisodeSet, spec: InterfaceSpec, model: ModelConfig, path: Path
) -> SubcorticalModels:
    """Stage 2 on a frozen, untrained first stage (the solver reads the goal offset from
    ``S_t``), saved as the runtime loads it. The selector trains on every sampled decision, as
    Milestone 10 trained it (``selector_decisions: all``): these tests are about the routing,
    and a policy this small flies differently from one training seed to the next under either
    setting (J42)."""
    torch.manual_seed(SEED)
    optim = OptimConfig(batch_size=BATCH, lr=2e-3, warmup_steps=20, max_steps=STEPS, seed=0)
    cfg = Stage2Config(model=model, optim=optim, selector_decisions="all")
    trainer = Stage2Trainer(spec, cfg, torch.device("cpu"))
    trainer.calibrate_innovation_scale(data)
    for batch in itertools.islice(data.batches(BATCH, np.random.default_rng(0)), STEPS):
        trainer.step(batch)
    models = trainer.deployable().eval()
    save_models(models, path)
    return models


def _fly(path: Path, model: ModelConfig, missions: int = 3) -> list[EpisodeMetrics]:
    """The learner on test worlds without a blocker on the line, geometric gate."""
    cfg = dataclasses.replace(
        EvalConfig(),
        arms=("A2.both",),
        episodes=missions,
        policy="learner",
        checkpoints={"*": str(path)},
        stack_overrides={**BOOTSTRAP_STACK, **QUIET},
        runtime=dict(BOOTSTRAP_RUNTIME),
        scenario=ScenarioConfig(p_blocker=0.0),
        mission=MissionConfig(duration_s=10.0),
    )
    return run_paired(cfg, StackConfig(model=model), progress=lambda _: None).episodes["A2.both"]


def _swap(models: SubcorticalModels, data: EpisodeSet) -> tuple[dict[str, float], float]:
    """The swap test of Hypothesis 4 on 128 demonstration samples, and the mean change of the
    previous command over the same pairs."""
    batch = data.batch(rng_for(100).integers(0, len(data), size=128))
    with torch.no_grad():
        z, _ = models.encode(batch.views)
    partner = torch.randperm(128, generator=torch.Generator().manual_seed(7))
    out = copycat_swap_test(
        models,
        z=z,
        u=batch.u,
        a_bar=batch.a_bar,
        state=batch.state,
        c_text=batch.c_text,
        generator=torch.Generator().manual_seed(7),  # the same partners as above
    )
    return out, float((batch.a_bar[partner] - batch.a_bar).abs().mean())


def test_stage2_policy_trained_on_expert_demonstrations_flies_to_its_goals(
    demonstrations: EpisodeSet, spec: InterfaceSpec, tiny_cfg: ModelConfig, tmp_path: Path
) -> None:
    assert ModelConfig().k2 is False and tiny_cfg.k2 is False  # the default routing
    models = _train_policy(demonstrations, spec, tiny_cfg, tmp_path / "policy.pt")
    episodes = _fly(tmp_path / "policy.pt", tiny_cfg)
    alignment = [e.goal_alignment for e in episodes]
    assert all(e.success for e in episodes), [e.outcome for e in episodes]
    assert min(alignment) > 0.7, alignment  # heads for its milestone
    swap, _ = _swap(models, demonstrations)
    # Hypothesis 4: the output depends less on the previous command than on the image or goal.
    assert swap["swap_command"] < swap["swap_latent"], swap


def test_negative_control_under_k2_the_decode_copies_the_previous_command(
    demonstrations: EpisodeSet, spec: InterfaceSpec, tiny_cfg: ModelConfig, tmp_path: Path
) -> None:
    """Same data, same steps, K2 on: ``A = 1 a_bar^T + s_Delta Delta`` with ``a_bar`` hidden
    from the solver (K1) passes the previous command to the output one for one, so the closed
    loop integrates the predicted innovations instead of heading for the goal."""
    k2 = dataclasses.replace(tiny_cfg, k2=True)
    models = _train_policy(demonstrations, spec, k2, tmp_path / "policy.pt")
    episodes = _fly(tmp_path / "policy.pt", k2)
    assert not any(e.success for e in episodes), [e.outcome for e in episodes]
    assert float(np.mean([e.goal_alignment for e in episodes])) < 0.5
    swap, shift = _swap(models, demonstrations)
    assert swap["swap_command"] == pytest.approx(shift, rel=0.1)  # copied one for one
    assert swap["swap_command"] > 3.0 * swap["swap_latent"], swap


def _logs(pose: np.ndarray, waypoint: np.ndarray, commands: np.ndarray) -> RunLog:
    """A run with one decision per tick (enough for :func:`goal_alignment`)."""
    n = pose.shape[0]
    t = np.arange(n, dtype=np.int64) * 20_000
    zeros, flags = np.zeros(n), np.zeros(n, dtype=np.bool_)
    decisions = DecisionLog(
        t_cap_us=t, t_us=t, views=None, state=np.zeros((n, 17), dtype=np.float32),
        z=np.zeros((n, 4), dtype=np.float16), pose=pose, waypoint=waypoint,
        u=np.zeros(n, dtype=np.int64), m=np.ones(n, dtype=np.int64),
        level=np.zeros(n, dtype=np.int64), hold=flags, complete=flags, terminal=flags,
        advanced=flags, installed=flags, cause=(None,) * n, sigma_bar=zeros, ood=zeros,
        surprise=zeros, flags=np.zeros(n, dtype=np.int64), compute_ns=np.zeros(n, dtype=np.int64),
    )  # fmt: skip
    ticks = TickLog(
        t_us=t, a_exe=commands, candidate=commands, hold=flags, intervened=flags, backoff=flags,
        brake_hold=flags, alpha=np.ones(n), alpha_allo=np.ones(n), expert=flags, perturbed=flags,
        omega=np.zeros((n, 4)), geometry=np.zeros((n, 15), dtype=np.float32),
    )  # fmt: skip
    resources = ResourceLog(
        t_us=np.zeros(0, dtype=np.int64), energy_j=np.zeros(0), theta_c=np.zeros(0), power_mode=()
    )
    return RunLog(decisions, ticks, resources, 0, 0)


def test_goal_alignment_is_the_cosine_to_the_milestone_in_the_world_frame(
    spec: InterfaceSpec,
) -> None:
    # Facing +y (yaw pi/2), waypoint 5 m ahead along +y.
    pose = np.tile([0.0, 0.0, 1.5, math.pi / 2], (4, 1))
    waypoint = np.tile([0.0, 5.0, 1.5, 0.0], (4, 1))
    forward = np.tile([1.0, 0.0, 0.0, 0.0], (4, 1))  # body x = world +y: straight at it
    assert goal_alignment(_logs(pose, waypoint, forward), spec) == pytest.approx(1.0)
    left = np.tile([0.0, 1.0, 0.0, 0.0], (4, 1))  # body y = world -x: across
    assert goal_alignment(_logs(pose, waypoint, left), spec) == pytest.approx(0.0, abs=1e-12)
    assert goal_alignment(_logs(pose, waypoint, -forward), spec) == pytest.approx(-1.0)
    # Slow ticks, decisions without a milestone and arrival are left out; nothing left: NaN.
    mixed = forward.copy()
    mixed[0] = [0.05, 0.0, 0.0, 0.0]
    no_goal = waypoint.copy()
    no_goal[1] = np.nan
    assert goal_alignment(_logs(pose, no_goal, mixed), spec) == pytest.approx(1.0)
    still = np.zeros((4, 4))
    assert math.isnan(goal_alignment(_logs(pose, waypoint, still), spec))
    arm = dataclasses.replace(spec, action_frame="joint")
    assert math.isnan(goal_alignment(_logs(pose, waypoint, forward), arm))


# ===========================================================================
# Checkpoints carry their routing switches
# ===========================================================================
def test_checkpoints_record_their_routing_and_a_mismatched_load_is_refused(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    payload = SubcorticalModels(spec, tiny_cfg).checkpoint()
    assert payload["routing"] == {"k1": True, "k2": False} == checkpoint_routing(payload)
    SubcorticalModels(spec, tiny_cfg).load_checkpoint(payload)  # same switches: loads
    with pytest.raises(ValueError, match=r"model\.k2: false"):
        SubcorticalModels(spec, dataclasses.replace(tiny_cfg, k2=True)).load_checkpoint(payload)
    # A checkpoint written before the record was trained with the defaults of that time.
    legacy = {key: value for key, value in payload.items() if key != "routing"}
    assert checkpoint_routing(legacy) == LEGACY_ROUTING == {"k1": True, "k2": True}
    with pytest.raises(ValueError, match=r"model\.k2: true"):
        SubcorticalModels(spec, tiny_cfg).load_checkpoint(legacy)
    SubcorticalModels(spec, tiny_cfg.with_routing(LEGACY_ROUTING)).load_checkpoint(legacy)
    # K1 changes the conditioning width: refused before the shapes are compared.
    with pytest.raises(ValueError, match=r"model\.k1: true"):
        SubcorticalModels(spec, dataclasses.replace(tiny_cfg, k1=False)).load_checkpoint(payload)
    # Only a caller that retrains the solver skips the check.
    SubcorticalModels(spec, dataclasses.replace(tiny_cfg, k2=True)).load_checkpoint(
        payload, check_routing=False
    )


def test_trainers_runtime_and_calibration_respect_the_checkpoint_routing(
    spec: InterfaceSpec, tiny_cfg: ModelConfig, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    device = torch.device("cpu")
    k2 = dataclasses.replace(tiny_cfg, k2=True)
    # Stage 2 starts from a stage-1 checkpoint whatever its K2 switch (no solver trained yet).
    stage1 = Stage1Trainer(spec, Stage1Config(model=tiny_cfg), device)
    save_models(stage1.deployable(), tmp_path / "stage1.pt")
    stage2 = Stage2Trainer(spec, Stage2Config(model=k2), device, tmp_path / "stage1.pt")
    assert stage2.models.routing == {"k1": True, "k2": True}
    # A stage-2 continuation must keep the switches; a stage-1 one need not.
    state = stage2.training_state()
    with pytest.raises(ValueError, match=r"model\.k2: true"):
        Stage2Trainer(spec, Stage2Config(model=tiny_cfg), device).load_training_state(state)
    Stage1Trainer(spec, Stage1Config(model=k2), device).load_training_state(stage1.training_state())
    # The runtime refuses a checkpoint trained with other switches (the eval path).
    save_models(stage2.deployable(), tmp_path / "k2.pt")
    with pytest.raises(ValueError, match=r"model\.k2: true"):
        load_models(spec, StackConfig(model=tiny_cfg, checkpoint=str(tmp_path / "k2.pt")))
    assert load_models(spec, StackConfig(model=k2, checkpoint=str(tmp_path / "k2.pt"))).cfg.k2
    # brain-vpa-calibrate builds its models with the checkpoint's own switches.
    out = tmp_path / "calibration"
    assert (
        calibrate.main(
            ["--checkpoint", str(tmp_path / "k2.pt"), "--synthetic", "--tiny", "--out", str(out)]
        )
        == 0
    )
    capsys.readouterr()
    assert "attenuation" in load_calibration(out).overrides


def test_a7_arms_set_both_routing_switches_explicitly() -> None:
    base = StackConfig()
    expected = {
        "A7.none": (False, False),
        "A7.k1": (True, False),
        "A7.k2": (False, True),
        "A7.k3": (False, False),
        "A7.all": (True, True),
    }
    for arm_id, (k1, k2) in expected.items():
        model = ARMS[arm_id].stack_config(base).model
        assert (model.k1, model.k2) == (k1, k2), arm_id
        training = dict(ARMS[arm_id].training)
        assert (training["stage2.model.k1"], training["stage2.model.k2"]) == (k1, k2), arm_id
    # Negative control: the explicit switches do not depend on the defaults.
    flipped = StackConfig(model=ModelConfig(k1=False, k2=True))
    assert not ARMS["A7.k1"].stack_config(flipped).model.k2
    assert ARMS["A7.k1"].stack_config(flipped).model.k1


# ===========================================================================
# sigma_lo and sigma_crit on the filtered runtime statistic (Eq. 5)
# ===========================================================================
def test_dispersion_filter_is_one_function_for_runtime_and_calibration() -> None:
    sigmas = np.abs(rng_for(101).standard_normal(400)) * 0.1
    sigmas[100:104] = 0.9  # a burst
    replayed = filter_dispersion(sigmas, 0.05)
    reference = DispersionFilter(alpha_sigma=0.05)
    assert np.array_equal(replayed, [reference.update(float(s)) for s in sigmas])
    level, by_step = 0.0, []
    for sigma in sigmas:  # the fast loop's update
        level = filter_step(level, float(sigma), 0.05)
        by_step.append(level)
    assert np.array_equal(replayed, by_step)
    assert bool((replayed >= sigmas).all())  # attack fast
    assert replayed[110] >= 0.9 * 0.95**7 > sigmas[110]  # release slowly (7 steps after)
    with pytest.raises(ValueError):
        filter_dispersion(sigmas, 0.0)
    # Why the thresholds must be set on the filtered statistic: in flight the dispersion comes
    # in bursts, and the filter holds each burst for a while. A 99 % quantile of the raw values
    # is exceeded by the filtered statistic far more often than 1 % of the time; a 99 %
    # quantile of the filtered statistic is exceeded at the rate it was chosen for.
    rng = rng_for(103)
    bursty = np.full(2_000, 0.05) + np.abs(rng.standard_normal(2_000)) * 0.01
    bursty[100::200] = rng.uniform(0.15, 0.4, size=10)  # rare disagreements of the heads
    held = filter_dispersion(bursty, 0.05)
    raw_q, held_q = float(np.quantile(bursty, 0.99)), float(np.quantile(held, 0.99))
    assert float(np.mean(held >= raw_q)) > 0.05  # the raw calibration: brakes > 5x too often
    assert float(np.mean(held >= held_q)) <= 0.01 + 1.0 / held.size


def _episodes(spec: InterfaceSpec, *, constant_views: bool = False) -> list[Episode]:
    episodes = synthetic_episodes(spec, n_episodes=4, length=48, seed=3)
    if constant_views:
        episodes = [dataclasses.replace(e, views=np.full_like(e.views, 128)) for e in episodes]
    return episodes


def test_dispersion_thresholds_are_quantiles_of_the_filtered_runtime_statistic(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    models = SubcorticalModels(spec, tiny_cfg).eval()
    data = EpisodeSet(_episodes(spec), spec, nu=tiny_cfg.nu)
    result = calibrate.calibrate_from_episodes(models, data, alpha_sigma=0.05)
    attenuation = result.overrides["attenuation"]
    raw, filtered = result.arrays["sigma_raw"], result.arrays["sigma_bar"]
    assert raw.shape == filtered.shape == (4 * 48,)  # every decision of every episode
    # The filter restarts at zero for each episode, as at the start of a mission.
    replayed = np.concatenate([filter_dispersion(part, 0.05) for part in np.split(raw, 4)])
    assert np.array_equal(filtered, replayed)
    assert attenuation["sigma_lo"] == pytest.approx(float(np.quantile(filtered, 0.90)))
    assert attenuation["sigma_crit"] == pytest.approx(float(np.quantile(filtered, 0.99)))
    assert attenuation["alpha_sigma"] == 0.05  # the constant the thresholds were set for
    braked = float(np.mean(filtered >= attenuation["sigma_crit"]))
    assert braked <= 0.01 + 1.0 / filtered.size  # the runtime brakes at the rate chosen
    # The raw quantile (the old calibration) never lies above it: the filter holds peaks.
    old = float(np.quantile(raw, 0.99))
    assert old <= attenuation["sigma_crit"] and float(np.mean(filtered >= old)) >= braked
    # The stack applies the release rate with the thresholds.
    stack = StackConfig(attenuation=AttenuationConfig(**attenuation))
    assert stack.attenuation.alpha_sigma == 0.05


def test_non_positive_tau_is_left_out_with_a_warning(
    spec: InterfaceSpec, tiny_cfg: ModelConfig, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    models = SubcorticalModels(spec, tiny_cfg).eval()
    flat = EpisodeSet(_episodes(spec, constant_views=True), spec, nu=tiny_cfg.nu)
    result = calibrate.calibrate_from_episodes(models, flat)
    # (The fast block may still carry the per-flight UNCERTAINTY sustain, written by default
    # since Milestone 14; tau is what is left out.)
    assert "gate_threshold" not in result.overrides.get("fast", {})
    assert "attenuation" in result.overrides
    # (A few episodes also draw M11's warning that they cannot certify the NOVEL level.)
    taus = [w for w in result.warnings if "tau" in w]
    assert len(taus) == 1 and "tau = 0" in taus[0]
    # Negative control: distinguishable frames give a positive threshold and no warning.
    varied = EpisodeSet(_episodes(spec), spec, nu=tiny_cfg.nu)
    good = calibrate.calibrate_from_episodes(models, varied)
    assert good.overrides["fast"]["gate_threshold"] > 0.0
    assert not any("tau" in w for w in good.warnings)
    # The command line warns, records the warning, and writes a calibration the stack loads.
    data_dir = tmp_path / "flat"
    data_dir.mkdir()
    for i, episode in enumerate(_episodes(spec, constant_views=True)):
        episode.save(data_dir / f"episode-{i}.npz")
    out = tmp_path / "calibration"
    assert calibrate.main(["--data", str(data_dir), "--tiny", "--out", str(out)]) == 0
    assert "warning: conformal gate threshold tau = 0" in capsys.readouterr().err
    summary = json.loads((out / "summary.json").read_text())
    assert summary["warnings"] and "gate_threshold" not in summary["thresholds"].get("fast", {})
    applied = load_calibration(out)
    assert "gate_threshold" not in applied.overrides.get("fast", {})


# ===========================================================================
# Lasting conditions escalate once per episode
# ===========================================================================
class _Novelty:
    """A k-NN stand-in whose OOD score is 2 on the decisions in ``windows`` and 0 elsewhere."""

    def __init__(self, windows: tuple[tuple[int, int], ...]) -> None:
        self.windows, self.calls = windows, 0

    def score(self, token: Any) -> float:
        del token
        self.calls += 1
        return 2.0 if any(a <= self.calls < b for a, b in self.windows) else 0.0


def _always_advancing(spec: InterfaceSpec, tiny_cfg: ModelConfig, **overrides: Any) -> Any:
    """A stack whose eight milestones all gate open, so the FSM advances every ``n_dw = 5``
    decisions (about 40 decisions in all) and every advance is a progress event that returns
    the ladder to L0. No cortex answers; the ladder leaves L3 through progress alone."""
    fields: dict[str, Any] = {
        "model": tiny_cfg,
        "ladder": LadderConfig(t_det_us=600_000_000),  # no stall escalation
        "fast": FastLoopConfig(cortex_link_required=False, gate_threshold=1.0e9, n_dw=5),
        "bus": BusConfig(refractory_us=100_000),
        "chunk": ChunkConfig(latency_ticks=2),
    }
    ood = overrides.pop("ood", None)
    fields.update(overrides)
    cfg = StackConfig(**fields)
    stack = build_stack(cfg, MockQuadrotor(cfg.spec(), np.zeros((0, 2))), ood=ood)
    m = spec.max_milestones
    goal = GoalPacket(
        k=1,
        ack=0,
        t_snap_us=0,
        z_snap=np.zeros(spec.d_latent, dtype=np.float16),
        c_text=np.zeros(spec.d_text, dtype=np.float16),
        z_goals=np.zeros((m, spec.d_latent), dtype=np.float16),
        preconditions=tuple(SymbolicPrecondition.always(spec.d_state) for _ in range(m)),
        mask=np.ones(spec.n_primitives, dtype=np.bool_),
        dwell_timeouts_us=np.full(m, 60_000_000, dtype=np.int64),
        shield_param_index=0,
        envelope=AllostaticEnvelope(
            energy_budget_j=2e4, theta_max_c=85.0, v_ref_mps=2.0, time_budget_us=60_000_000
        ),
        ttl_us=600_000_000,
    )
    stack.buses.d.submit(goal, 0)
    return stack


def _escalations(reports: list[Any]) -> list[int]:
    """Decisions at which the ladder entered L3 from below (it starts at L0)."""
    levels = [Level.L0, *(r.level for r in reports)]
    return [
        i for i in range(len(reports)) if levels[i + 1] is Level.L3 and levels[i] is not Level.L3
    ]


def test_a_lasting_novelty_escalates_once_and_re_arms_when_it_clears(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    # Two novel stretches (decisions 2-20 and 25-38: the score of decision i is call i + 1);
    # between and after them the scene is familiar. Dispersion plays no part.
    novelty = _Novelty(((3, 22), (26, 40)))
    stack = _always_advancing(
        spec,
        tiny_cfg,
        ood=OodMonitor(novelty),  # type: ignore[arg-type]
        attenuation=AttenuationConfig(sigma_lo=1e8, sigma_crit=1e9),
    )
    reports = stack.lockstep().run(200, keep_reports=True).reports
    up = _escalations(reports)
    resets = [i for i, r in enumerate(reports) if r.progress and 3 <= i < 21]
    # The ladder came back to L0 several times inside the first stretch (progress events),
    # yet each stretch escalated once: neither the hard cause nor the LC-NE wake (o_t = 2
    # alone reaches theta_0) fires again until the score has dropped back to normal.
    assert len(resets) >= 2, resets
    assert len([i for i in up if i < 23]) == 1, up
    assert len([i for i in up if 23 <= i < 41]) == 1, up  # re-armed after the clear spell
    assert len(up) == 2, up


def test_a_lasting_uncertainty_escalates_once(spec: InterfaceSpec, tiny_cfg: ModelConfig) -> None:
    # sigma_bar is above a vanishing sigma_crit at every decision: one lasting condition.
    stack = _always_advancing(
        spec, tiny_cfg, attenuation=AttenuationConfig(sigma_lo=0.0, sigma_crit=1e-9)
    )
    reports = stack.lockstep().run(160, keep_reports=True).reports
    progress = [i for i, r in enumerate(reports) if r.progress]
    assert len(progress) >= 3  # the ladder went back to L0 several times
    assert len(_escalations(reports)) == 1, _escalations(reports)


# ===========================================================================
# Eq. (30) in the units of M3
# ===========================================================================
def test_m3_units_make_eq30_scale_free_and_compatible_with_the_vicreg_spread() -> None:
    generator = torch.Generator().manual_seed(SEED)
    d, gamma = 256, 1.0
    y = torch.randn(64, 5, generator=generator) * torch.tensor([2.0, 2.0, 0.1, 1.0, 1.0])
    r_y = task_distance_scale([y.numpy()])
    # sqrt(2 tr Cov(y)) is the root-mean-square distance of two independent draws.
    pairs = torch.cdist(y.double(), y.double()).pow(2).sum() / (64 * 63)
    assert r_y == pytest.approx(math.sqrt(float(pairs)), rel=0.05)
    # An embedding with the total spread VICReg asks for (E||z - z'||^2 = 2 d gamma^2) that is
    # bi-Lipschitz with one constant: z = lambda* Q y, lambda* = sqrt(2 d) gamma / r_y.
    q, _ = torch.linalg.qr(torch.randn(d, 5, generator=generator))
    unit = math.sqrt(2.0 * d) * gamma
    z = (unit / r_y) * y @ q.T

    def loss(z_: torch.Tensor, y_: torch.Tensor, **units: Any) -> float:
        return float(
            bilipschitz_loss(
                z_,
                y_,
                mu0=0.5,
                l0=4.0,
                nuisance_scale=0.0,
                generator=torch.Generator().manual_seed(1),
                **units,
            )
        )

    raw = loss(z, y)  # Eq. (30) in the units of z and y with L0 = 4 < lambda*
    scaled = loss(z, y, z_scale=unit, y_scale=r_y)
    assert raw > 10.0 and scaled == 0.0  # the conflict, and its removal
    # Scale-free: the same value for any latent scale and task-state unit.
    assert loss(3.0 * z, y, z_scale=3.0 * unit, y_scale=r_y) == pytest.approx(scaled)
    noisy = z + torch.randn(z.shape, generator=generator)
    base = loss(noisy, y, z_scale=unit, y_scale=r_y)
    assert loss(3.0 * noisy, y, z_scale=3.0 * unit, y_scale=r_y) == pytest.approx(base, rel=1e-4)
    assert loss(noisy, 2.0 * y, z_scale=unit, y_scale=2.0 * r_y) == pytest.approx(base, rel=1e-4)
    # Negative control: in raw units the value moves with the latent scale.
    assert loss(3.0 * noisy, y) != pytest.approx(loss(noisy, y))
    with pytest.raises(ValueError):
        loss(z, y, z_scale=0.0)


def test_stage1_measures_r_y_once_and_keeps_it_across_a_resume(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    device = torch.device("cpu")
    data = EpisodeSet(_episodes(spec), spec, nu=tiny_cfg.nu)
    trainer = Stage1Trainer(spec, Stage1Config(model=tiny_cfg), device)
    r_y = trainer.prepare_bilipschitz(data)
    states = [e.task_state for e in data.episodes]
    assert r_y is not None and r_y == pytest.approx(task_distance_scale(states))
    pairs = Stage1Config().training_pairs()
    batch = data.batch(
        rng_for(102).integers(0, len(data), size=16), pairs=pairs, pair_rng=rng_for(103)
    )
    trainer.step(batch)
    continued = Stage1Trainer(spec, Stage1Config(model=tiny_cfg), device)
    continued.load_training_state(trainer.training_state())
    assert continued.task_scale == r_y
    assert continued.prepare_bilipschitz(data) == r_y  # measured once
    raw = Stage1Trainer(spec, Stage1Config(model=tiny_cfg, bilipschitz_units="raw"), device)
    assert raw.prepare_bilipschitz(data) is None
    with pytest.raises(ValueError, match="bilipschitz_units"):
        Stage1Config(bilipschitz_units="metres")
