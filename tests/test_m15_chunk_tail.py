# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 15, phase B, D9: the chunk tail Stage 2 trained, recorded and checked before flying.

Seeded tests with controls, on stacks whose ``ell_max`` each test states (they do not depend on
the defaults): Stage 2 records its tail in its checkpoints, and a continuation keeps its own
configuration's; a checkpoint without a record reads as runs 1-5's (45 ms, knot 2); a stack
refuses models whose tail starts after its own (knots it executes beyond the cross-fade were not
held to K3), at every pair of settings, flies an earlier tail with a note (in the run's log, the
report and a collection's manifest) and checks nothing for untrained weights."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from brain_vpa.app.assembly import build_stack
from brain_vpa.config import ChunkConfig, StackConfig
from brain_vpa.contracts.clock import ChunkTiming
from brain_vpa.contracts.packets import InterfaceSpec
from brain_vpa.embodiments.quadrotor import MockQuadrotor
from brain_vpa.eval.dagger import BOOTSTRAP_RUNTIME, BOOTSTRAP_STACK, DaggerConfig, collect
from brain_vpa.eval.missions import MissionConfig, check_chunk_tails
from brain_vpa.eval.report import to_markdown, write_report
from brain_vpa.eval.runner import EvalConfig, run_paired
from brain_vpa.eval.scenarios import ScenarioConfig
from brain_vpa.models import (
    LEGACY_CHUNK_TAIL_US,
    ChunkTail,
    ModelConfig,
    SubcorticalModels,
    checkpoint_chunk_tail,
    require_chunk_tail,
)
from brain_vpa.training.common import OptimConfig, Stage2Config, save_models
from brain_vpa.training.train_stage2_flow import Stage2Trainer

QUIET = {"attenuation.sigma_lo": 1.0e8, "attenuation.sigma_crit": 1.0e9, "lcne.theta0": 1.0e9}


def _timing(spec: InterfaceSpec, ell_max_us: int) -> ChunkTiming:
    return ChunkConfig(ell_max_us=ell_max_us).build(spec)


def _tail(ell_max_us: int, *, lambda_swap: float = 0.1, spacing: int = 20_000) -> ChunkTail:
    return ChunkTail(
        ell_max_us=ell_max_us, fade_us=10_000, knot_spacing_us=spacing, lambda_swap=lambda_swap
    )


def _checkpoint(
    path: Path, spec: InterfaceSpec, cfg: ModelConfig, tail: ChunkTail | str | None
) -> Path:
    """Tiny models saved with ``tail`` as their record; ``"legacy"`` writes no record at all
    (a checkpoint of runs 1-5)."""
    torch.manual_seed(15)
    models = SubcorticalModels(spec, cfg)
    models.chunk_tail = None if tail == "legacy" else tail  # type: ignore[assignment]
    save_models(models, path)
    if tail == "legacy":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        payload.pop("chunk_tail")
        torch.save(payload, path)
    return path


# -- D9: the record --------------------------------------------------------------------------------
def test_stage_2_records_its_tail_and_a_continuation_keeps_its_own(
    spec: InterfaceSpec, tiny_cfg: ModelConfig, tmp_path: Path
) -> None:
    """Stage 2's models carry the tail of its configuration into the checkpoint, and loading
    restores it. A continuation trains this configuration's tail whatever the models it loads
    carried. Untrained models carry none (control)."""
    cfg = Stage2Config(
        model=tiny_cfg, optim=OptimConfig(batch_size=4, max_steps=1), ell_max_us=60_000
    )
    trainer = Stage2Trainer(spec, cfg, torch.device("cpu"))
    assert trainer.models.chunk_tail == _tail(60_000)
    assert trainer.models.chunk_tail.start_knot == trainer.tail_start == 3
    path = tmp_path / "stage2.pt"
    save_models(trainer.deployable(), path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload["chunk_tail"] == {
        "ell_max_us": 60_000,
        "fade_us": 10_000,
        "knot_spacing_us": 20_000,
        "lambda_swap": 0.1,
        "start_knot": 3,
    }
    loaded = SubcorticalModels(spec, tiny_cfg)
    loaded.load_checkpoint(payload)
    assert loaded.chunk_tail == _tail(60_000)
    state = trainer.training_state()
    state["models"]["chunk_tail"] = _tail(45_000).record()  # a state from another setting
    trainer.load_training_state(state)
    assert trainer.models.chunk_tail == _tail(60_000)
    old = Stage2Trainer(spec, dataclasses.replace(cfg, ell_max_us=45_000), torch.device("cpu"))
    assert old.models.chunk_tail is not None and old.models.chunk_tail.start_knot == 2
    assert SubcorticalModels(spec, tiny_cfg).chunk_tail is None  # control: never trained


def test_a_checkpoint_without_a_record_reads_as_runs_1_to_5(spec: InterfaceSpec) -> None:
    """No record: Stage 2's settings until Milestone 15 (45 ms and 10 ms, knot 2). A record of
    ``None``: nothing trained. A record is read as written."""
    assert LEGACY_CHUNK_TAIL_US == (45_000, 10_000)
    legacy = checkpoint_chunk_tail({}, spec.knot_spacing_us)
    assert legacy == _tail(45_000) and legacy.start_knot == 2
    assert checkpoint_chunk_tail({"chunk_tail": None}, spec.knot_spacing_us) is None
    written = _tail(60_000).record()
    assert checkpoint_chunk_tail({"chunk_tail": written}, spec.knot_spacing_us) == _tail(60_000)
    with pytest.raises(ValueError):
        ChunkTail(ell_max_us=-1, fade_us=0, knot_spacing_us=20_000, lambda_swap=0.1)
    with pytest.raises(ValueError):
        ChunkTail(ell_max_us=0, fade_us=0, knot_spacing_us=20_000, lambda_swap=-0.1)


def test_the_stack_refuses_a_later_tail_and_flies_an_earlier_one_with_a_note(
    spec: InterfaceSpec,
) -> None:
    """D9 at each case. Later than the stack's tail (a 60 ms checkpoint on a 45 ms stack):
    refused, naming the knots left without K3 and the least ``ell_max`` that covers them.
    Earlier (run 5's on the 60 ms stack): flown, with a note. Equal: nothing to say. No tail
    penalised: flown, with a note. Untrained: nothing checked. Another knot spacing: refused."""
    now, before = _timing(spec, 60_000), _timing(spec, 45_000)
    with pytest.raises(ValueError, match=r"knots 2-2 .* at least 50000 us"):
        require_chunk_tail(_tail(60_000), before, source="the checkpoint")
    note = require_chunk_tail(_tail(45_000), now, source="the checkpoint")
    assert note is not None and "knot 2" in note and "stricter than this stack needs" in note
    assert require_chunk_tail(_tail(60_000), now, source="the checkpoint") is None
    assert require_chunk_tail(_tail(45_000), before, source="the checkpoint") is None
    unpenalised = require_chunk_tail(_tail(60_000, lambda_swap=0.0), before, source="it")
    assert unpenalised is not None and "without L_swap" in unpenalised
    assert require_chunk_tail(None, before, source="untrained weights") is None
    with pytest.raises(ValueError, match="knots"):
        require_chunk_tail(_tail(45_000, spacing=10_000), now, source="the checkpoint")
    # Knot by knot: a tail of knot k flies on a stack of knot s exactly when k <= s.
    for trained_ms in range(0, 120, 5):
        for stack_ms in range(0, 120, 5):
            k = (trained_ms * 1000 + 10_000) // 20_000
            s = (stack_ms * 1000 + 10_000) // 20_000
            tail, timing = _tail(trained_ms * 1000), _timing(spec, stack_ms * 1000)
            if k > s:
                with pytest.raises(ValueError):
                    require_chunk_tail(tail, timing, source="c")
            else:
                assert (require_chunk_tail(tail, timing, source="c") is None) == (k == s)


def test_build_stack_refuses_the_risky_direction(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    """The stack itself refuses models whose tail starts after its own, whatever tool built
    it; run 5's tail on the 60 ms stack builds, and so do untrained weights (controls). Each
    stack gets its own vehicle (one writer per actuator, A1)."""
    old = StackConfig(model=tiny_cfg, chunk=ChunkConfig(ell_max_us=45_000))
    models = SubcorticalModels(spec, tiny_cfg)
    models.chunk_tail = _tail(60_000)
    with pytest.raises(ValueError, match="after this stack's tail"):
        build_stack(old, MockQuadrotor(spec, np.zeros((0, 2))), models=models)
    models.chunk_tail = _tail(45_000)
    assert build_stack(
        StackConfig(model=tiny_cfg, chunk=ChunkConfig(ell_max_us=60_000)),
        MockQuadrotor(spec, np.zeros((0, 2))),
        models=models,
    )
    models.chunk_tail = None
    assert build_stack(old, MockQuadrotor(spec, np.zeros((0, 2))), models=models)


# -- D9: the tools ---------------------------------------------------------------------------------
def _eval(tmp_path: Path, checkpoint: Path, episodes: int = 1) -> EvalConfig:
    return dataclasses.replace(
        EvalConfig(),
        arms=("A2.both",),
        episodes=episodes,
        policy="learner",
        checkpoints={"*": str(checkpoint)},
        stack_overrides={**BOOTSTRAP_STACK, **QUIET},
        runtime=dict(BOOTSTRAP_RUNTIME),
        scenario=ScenarioConfig(p_blocker=0.0),
        mission=MissionConfig(duration_s=1.0, tail_s=0.1),
    )


def test_an_evaluation_checks_every_arms_tail_before_it_flies(
    spec: InterfaceSpec, tiny_cfg: ModelConfig, tmp_path: Path
) -> None:
    """Run 5's checkpoint on the 60 ms stack flies, and its note reaches the run's log, the
    report's execution record and report.md. A checkpoint of the 60 ms tail on a 45 ms stack is
    refused before any flight. A checkpoint of this stack's own tail flies with nothing said
    (control)."""
    legacy = _checkpoint(tmp_path / "run5.pt", spec, tiny_cfg, "legacy")
    log: list[str] = []
    stack = StackConfig(model=tiny_cfg, chunk=ChunkConfig(ell_max_us=60_000))
    result = run_paired(_eval(tmp_path, legacy), stack, progress=log.append)
    assert len(result.episodes["A2.both"]) == 1
    note = result.execution["chunk_tail"]["A2.both"]
    assert "knot 2" in note and "stricter" in note and str(legacy) in note
    assert any(line == f"A2.both: {note}" for line in log)
    json_path, md_path = write_report(result, tmp_path / "report")
    assert json.loads(json_path.read_text())["execution"]["chunk_tail"] == {"A2.both": note}
    assert f"Chunk tail, A2.both: {note}." in md_path.read_text()
    later = _checkpoint(tmp_path / "run6.pt", spec, tiny_cfg, _tail(60_000))
    flown: list[str] = []
    with pytest.raises(ValueError, match="after this stack's tail"):
        run_paired(
            _eval(tmp_path, later),
            StackConfig(model=tiny_cfg, chunk=ChunkConfig(ell_max_us=45_000)),
            progress=flown.append,
        )
    assert not any(line.startswith("seed") for line in flown)
    same = run_paired(_eval(tmp_path, later), stack, progress=lambda _: None)
    assert "chunk_tail" not in same.execution
    assert "Chunk tail" not in to_markdown(_report_of(same, tmp_path))
    configs = {
        "A2.both": dataclasses.replace(stack, checkpoint=str(legacy)),
        "A1.surprise": stack,
    }
    assert set(check_chunk_tails(configs)) == {"A2.both"}  # an arm without a checkpoint: none


def _report_of(result: Any, tmp_path: Path) -> dict[str, Any]:
    json_path, _ = write_report(result, tmp_path / "report-same")
    report: dict[str, Any] = json.loads(json_path.read_text())
    return report


def test_a_collection_records_its_models_tail_note(
    spec: InterfaceSpec, tiny_cfg: ModelConfig, tmp_path: Path
) -> None:
    """The collecting models' note goes to the log and the manifest; the risky direction is
    refused before a flight; untrained weights record none (control)."""
    cfg = DaggerConfig(episodes=1, mission=MissionConfig(duration_s=1.0, tail_s=0.1))
    models = SubcorticalModels(spec, tiny_cfg)
    models.chunk_tail = _tail(45_000)
    log: list[str] = []
    stack = StackConfig(model=tiny_cfg, chunk=ChunkConfig(ell_max_us=60_000))
    summary = collect(cfg, stack, tmp_path / "run5", models=models, progress=log.append)
    manifest = json.loads(summary.manifest.read_text())
    assert "knot 2" in manifest["chunk_tail"] and manifest["chunk_tail"] in log
    models.chunk_tail = _tail(60_000)
    with pytest.raises(ValueError, match="after this stack's tail"):
        collect(
            cfg,
            StackConfig(model=tiny_cfg, chunk=ChunkConfig(ell_max_us=45_000)),
            tmp_path / "refused",
            models=models,
        )
    assert not list((tmp_path / "refused").glob("*.npz"))
    untrained = collect(cfg, stack, tmp_path / "expert")
    assert json.loads(untrained.manifest.read_text())["chunk_tail"] is None
