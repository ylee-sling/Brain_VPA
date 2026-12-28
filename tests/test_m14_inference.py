# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 14, E0: the fast loop's models on another device or precision.

No GPU here or in CI, so the device seam is tested three ways, each with a control:

* ``encode`` and ``act`` on fake tensors of a non-CPU device (``meta``, as the training test
  does): any tensor made on the CPU inside them raises, as it would on a GPU;
* the fast loop with models in float64: every tensor it hands its models has the models' type,
  or a model call would refuse it, and the decisions agree with float32's;
* the source scan: no ``.numpy()`` without ``.cpu()`` anywhere in the package.

Then the placement (validation, the default left untouched, a missing device refused, FP16 with
an FP32 latent scale, strict FP32 on CUDA), the governor's ``T_age`` floored at ``ell_max`` on
Gazebo, the command-line options, a thread that strays onto a reserved CPU, and the inference
check on CPU paths.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import itertools
import json
import math
import os
import shutil
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from brain_vpa.app import collect_dagger, run_eval, run_px4_sitl
from brain_vpa.app.realtime_options import add_inference_arguments, inference_placement
from brain_vpa.config import ChunkConfig, StackConfig
from brain_vpa.contracts import InterfaceSpec
from brain_vpa.diencephalon.hypothalamus.speed import reaction_time_s
from brain_vpa.eval import inference_check, realtime
from brain_vpa.eval.dagger import BOOTSTRAP_RUNTIME, BOOTSTRAP_STACK, DaggerConfig
from brain_vpa.eval.missions import (
    mission_base_stack,
    mission_profiles,
    mission_stack,
    mock_plant,
    seeded_models,
)
from brain_vpa.eval.registry import RuntimeOptions, apply_overrides, plant_runtime
from brain_vpa.eval.runner import EvalConfig
from brain_vpa.eval.scenarios import make_scenario
from brain_vpa.eval.timing_sweep import gpu_samples, render, summarize
from brain_vpa.models import ModelConfig, SubcorticalModels
from brain_vpa.platform.jetson import ORIN_NANO_SUPER_8GB
from brain_vpa.runtime import interpreter, placement
from brain_vpa.runtime.fast_loop import FastLoop
from brain_vpa.runtime.interpreter import RealtimeSettings
from brain_vpa.runtime.placement import (
    InferencePlacement,
    inference_record,
    place_models,
    prepare_cuda,
    strict_fp32_flags,
)
from brain_vpa.training.data import synthetic_episode
from brain_vpa.verification.source_scan import (
    DEVICE_PATH,
    host_reads_without_cpu,
    scan_device_path,
)


def _tiny_stack(tiny_cfg: ModelConfig) -> StackConfig:
    return dataclasses.replace(StackConfig(), model=tiny_cfg)


# ===========================================================================
# The device seam
# ===========================================================================
@contextlib.contextmanager
def _on_fake_device(models: SubcorticalModels) -> Iterator[Any]:
    """``models`` with every parameter and buffer a fake tensor on ``meta``; yields the mode
    and a maker of fake inputs. ``.item()`` of a fake tensor answers 1.0 (floating) or 0, so
    that ``act`` runs through its host reads."""
    fake_tensor = pytest.importorskip("torch._subclasses.fake_tensor")
    stateless = pytest.importorskip("torch.nn.utils.stateless")
    if not hasattr(stateless, "_reparametrize_module"):  # pragma: no cover
        pytest.skip("this torch has no module reparametrisation")
    mode = fake_tensor.FakeTensorMode()
    meta = torch.device("meta")

    def fake(t: torch.Tensor) -> Any:
        empty = torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, device="meta")
        return fake_tensor.FakeTensor(mode, empty, meta)

    def zeros(*shape: int, dtype: torch.dtype = torch.float32) -> Any:
        return fake(torch.zeros(*shape, dtype=dtype))

    original = fake_tensor.FakeTensor.item

    def item(self: Any) -> float | int:
        return 1.0 if self.is_floating_point() else 0

    fake_tensor.FakeTensor.item = item
    try:
        with contextlib.ExitStack() as stack:
            tensors = itertools.chain(models.named_parameters(), models.named_buffers())
            stack.enter_context(
                stateless._reparametrize_module(models, {n: fake(t) for n, t in tensors})
            )
            with mode:
                yield mode, zeros
    finally:
        fake_tensor.FakeTensor.item = original


def test_encode_and_act_stay_on_their_device_under_fake_tensors(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    """Every tensor ``encode`` and ``act`` make lives on the models' device (``meta`` here, a
    GPU on the box): the primitive's token, the mask (moved), the solver's time steps, the
    dispersion in FP32. A mask made on the CPU is moved; the control below shows that a CPU
    tensor the models do not move raises."""
    fake_mod = pytest.importorskip("torch._subclasses.fake_tensor")
    models = SubcorticalModels(spec, tiny_cfg).eval()
    models.add_primitive()  # a consolidated skill's adapters are on the path too
    with _on_fake_device(models) as (_, zeros), torch.no_grad():
        z, cls = models.encode(zeros(1, spec.n_views, *spec.obs_shape))
        assert z.device.type == cls.device.type == "meta"

        def act(noise: Any, *, forced: int | None = None) -> Any:
            return models.act(
                z,
                z,
                zeros(1, spec.d_text),
                zeros(1, spec.d_state),
                zeros(1, spec.d_action),
                noise,
                enabled=torch.ones(models.n_primitives, dtype=torch.bool),  # a CPU mask
                goal_feature=zeros(1, spec.d_goal_feature),
                euler_steps=2,
                n_active=spec.n_ensemble,
                forced_u=forced,
            )

        noise = zeros(1, spec.horizon_knots, spec.d_action)
        for forced in (None, spec.n_primitives):  # the selector, and the new skill forced
            out = act(noise, forced=forced)
            assert out.chunk.device.type == out.z_hat.device.type == out.logits.device.type
            assert out.chunk.device.type == "meta"
            assert out.chunk.shape == (spec.horizon_knots, spec.d_action)
        # Control: noise left on the CPU is caught, as CUDA would catch it.
        with pytest.raises(fake_mod.FakeTensorDeviceMismatchError):
            act(torch.zeros(1, spec.horizon_knots, spec.d_action))


class _TypeWatch:
    """Wraps ``encode`` and ``act`` of ``models``: every floating tensor they receive must have
    ``dtype`` and be on the models' device; counts the calls."""

    def __init__(self, models: SubcorticalModels, dtype: torch.dtype) -> None:
        self.calls = {"encode": 0, "act": 0}
        self.foreign: list[str] = []
        device = next(models.parameters()).device
        for name in ("encode", "act"):
            original = getattr(models, name)

            def wrapped(*args: Any, _f: Any = original, _n: str = name, **kwargs: Any) -> Any:
                self.calls[_n] += 1
                for value in (*args, *kwargs.values()):
                    if isinstance(value, torch.Tensor) and (
                        (value.is_floating_point() and value.dtype != dtype)
                        or value.device != device
                    ):
                        self.foreign.append(f"{_n}: {value.dtype} on {value.device}")
                return _f(*args, **kwargs)

            setattr(models, name, wrapped)


def _bootstrap_flight(
    tiny_cfg: ModelConfig, dtype: torch.dtype, decisions: int = 80
) -> tuple[_TypeWatch, list[tuple[int, float, float]], np.ndarray]:
    """A lockstep mission on the geometric gate (the stack acts) with models in ``dtype``:
    the watch, per decision ``(u, sigma_bar, ood)`` and the last latent."""
    cfg = apply_overrides(_tiny_stack(tiny_cfg), BOOTSTRAP_STACK)
    options = dataclasses.replace(RuntimeOptions(), **BOOTSTRAP_RUNTIME)
    models = seeded_models(cfg.spec(), cfg).to(dtype)
    watch = _TypeWatch(models, dtype)
    scenario = make_scenario(5)
    stack = mission_stack(cfg, mock_plant(models.spec, scenario), scenario, models=models,
                          options=options)  # fmt: skip
    reports: list[tuple[int, float, float]] = []
    decide = stack.fast.decide

    def recorded(*args: Any, **kwargs: Any) -> Any:
        report = decide(*args, **kwargs)
        reports.append((report.u, report.sigma_bar, report.ood))
        return report

    stack.fast.decide = recorded  # type: ignore[method-assign]
    stack.lockstep().run(decisions * stack.schedule.n_d)
    return watch, reports, np.asarray(stack.ports.latent.read()[1], dtype=np.float64)


def test_the_fast_loop_hands_its_models_their_own_type(tiny_cfg: ModelConfig) -> None:
    """Models in float64: the frame, goal latent, text code, state, efference copy, noise and
    goal feature reach them in float64, the mask on their device; and the decisions agree with
    float32's (same primitives; latents and dispersions within float32's rounding)."""
    watch, reports, z64 = _bootstrap_flight(tiny_cfg, torch.float64)
    assert watch.foreign == []
    assert watch.calls["encode"] >= 60 and watch.calls["act"] >= 20  # the stack acted
    _, reports32, z32 = _bootstrap_flight(tiny_cfg, torch.float32)
    assert [r[0] for r in reports] == [r[0] for r in reports32]
    assert np.allclose([r[1] for r in reports], [r[1] for r in reports32], rtol=1e-4, atol=1e-6)
    assert np.allclose(z64, z32, atol=2e-3)  # the latent port holds float16


def test_a_fast_loop_without_the_seam_hands_its_models_a_foreign_type_control(
    tiny_cfg: ModelConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Control: inputs left in float32 (no conversion) reach float64 models and are refused."""

    def unconverted(self: FastLoop, array: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.asarray(array, dtype=np.float32))

    monkeypatch.setattr(FastLoop, "_tensor", unconverted)
    with pytest.raises(RuntimeError):
        _bootstrap_flight(tiny_cfg, torch.float64, decisions=5)


def test_the_warm_up_reaches_every_shape_of_act(spec: InterfaceSpec, tiny_cfg: ModelConfig) -> None:
    """A GPU loads a kernel when it is first used, and the lockstep warm-up of random weights
    holds without calling ``act``; the warm-up calls it at every solver step count and number
    of heads, through the selector and forced, on the models' device. Control: the lockstep
    part alone makes no ``act`` call."""
    cfg = _tiny_stack(tiny_cfg)
    models = seeded_models(spec, cfg)
    shapes: list[tuple[int, int, bool]] = []
    act = models.act

    def watched(*args: Any, **kwargs: Any) -> Any:
        shapes.append((kwargs["euler_steps"], kwargs["n_active"], kwargs["forced_u"] is None))
        return act(*args, **kwargs)

    models.act = watched  # type: ignore[method-assign]
    scenario = make_scenario(0)
    stack = mission_stack(cfg, mock_plant(spec, scenario), scenario, models=models)
    stack.lockstep().run(10 * stack.schedule.n_d)
    assert shapes == []  # control: the lockstep warm-up alone never acts
    stack.executor.release_actuator()
    assert realtime.exercise_models(models) == 2 * spec.n_ensemble * 2
    assert set(shapes) == {
        (k, n, free)
        for k in (1, 2)
        for n in range(1, spec.n_ensemble + 1)
        for free in (True, False)
    }
    with _on_fake_device(models), torch.no_grad():
        assert realtime.exercise_models(models) == 2 * spec.n_ensemble * 2  # on the device


def test_the_package_reads_device_tensors_through_cpu() -> None:
    assert DEVICE_PATH == (".",)  # the whole package since E0
    assert scan_device_path() == {}


def test_the_source_scan_finds_a_host_read_anywhere_control(tmp_path: Path) -> None:
    """Control: a ``.numpy()`` without ``.cpu()`` in any module of a package is found."""
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime" / "loop.py").write_text("y = z[0].float().numpy()\n", encoding="utf-8")
    (tmp_path / "ok.py").write_text("y = z.detach().cpu().numpy()\n", encoding="utf-8")
    assert scan_device_path(tmp_path) == {"runtime/loop.py": [1]}
    assert host_reads_without_cpu("x = t.double().cpu().numpy()") == []


# ===========================================================================
# Placement
# ===========================================================================
def test_placements_are_validated() -> None:
    assert InferencePlacement().is_default
    assert InferencePlacement(device="cuda:1", precision="fp16").dtype == torch.float16
    for bad in ("gpu", "cuda:x", "cpu:0", "cuda:"):
        with pytest.raises(ValueError, match="device"):
            InferencePlacement(device=bad)
    with pytest.raises(ValueError, match="precision"):
        InferencePlacement(precision="bf16")


def test_the_default_placement_leaves_cpu_models_as_they_are(
    spec: InterfaceSpec, tiny_cfg: ModelConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CPU in FP32 moves nothing, copies nothing and sets no process flag."""
    models = SubcorticalModels(spec, tiny_cfg)
    pointers = [p.data_ptr() for p in models.parameters()]
    calls: list[str] = []
    monkeypatch.setattr(placement, "prepare_cuda", lambda: calls.append("prepare") or {})
    assert place_models(models, InferencePlacement()) is models
    assert [p.data_ptr() for p in models.parameters()] == pointers
    assert calls == [] and not models.training
    assert inference_record(models) == {"device": "cpu", "dtype": "float32"}


def test_cuda_is_refused_without_a_device_before_any_flag_is_set(
    spec: InterfaceSpec, tiny_cfg: ModelConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(placement, "prepare_cuda", lambda: calls.append("prepare") or {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="no CUDA device"):
        place_models(SubcorticalModels(spec, tiny_cfg), InferencePlacement(device="cuda"))
    assert calls == []


def test_fp16_keeps_the_latent_scale_in_fp32(spec: InterfaceSpec, tiny_cfg: ModelConfig) -> None:
    """The weights in FP16, ``gamma_bar*`` exact: it normalises Eq. (5) and sets the default
    ``tau``. Control: casting the whole module rounds it."""
    models = SubcorticalModels(spec, tiny_cfg)
    models.latent_scale.fill_(0.123456789)
    exact = float(models.latent_scale.item())
    place_models(models, InferencePlacement(precision="fp16"))
    assert next(models.parameters()).dtype == torch.float16
    assert models.latent_scale.dtype == torch.float32 and models.latent_scale.item() == exact
    assert inference_record(models)["dtype"] == "float16"
    rounded = SubcorticalModels(spec, tiny_cfg)
    rounded.latent_scale.fill_(0.123456789)
    assert float(rounded.half().latent_scale.item()) != exact


@pytest.fixture
def cuda_flags() -> Iterator[None]:
    """Restores the process's CUDA FP32 flags and cuBLAS's workspace after a test sets them."""
    backends = torch.backends
    conv, rnn = getattr(backends.cudnn, "conv", None), getattr(backends.cudnn, "rnn", None)
    new_api = hasattr(backends.cuda.matmul, "fp32_precision") and hasattr(conv, "fp32_precision")
    saved: dict[str, Any] = {
        "deterministic": backends.cudnn.deterministic,
        "benchmark": backends.cudnn.benchmark,
        "env": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
    if new_api:
        saved["new"] = (
            backends.cuda.matmul.fp32_precision,
            conv.fp32_precision,  # type: ignore[union-attr]
            getattr(rnn, "fp32_precision", None),
        )
    else:  # pragma: no cover - torch before 2.9
        saved["old"] = (backends.cuda.matmul.allow_tf32, backends.cudnn.allow_tf32)
    try:
        yield
    finally:
        backends.cudnn.deterministic, backends.cudnn.benchmark = (
            saved["deterministic"],
            saved["benchmark"],
        )
        if saved["env"] is None:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        else:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = saved["env"]
        if "new" in saved:
            matmul, conv_value, rnn_value = saved["new"]
            backends.cuda.matmul.fp32_precision = matmul
            if rnn_value is not None:
                rnn.fp32_precision = rnn_value  # type: ignore[union-attr]
            conv.fp32_precision = conv_value  # type: ignore[union-attr]
        else:  # pragma: no cover
            backends.cuda.matmul.allow_tf32, backends.cudnn.allow_tf32 = saved["old"]


def test_cuda_is_prepared_in_strict_fp32(cuda_flags: None) -> None:
    """TF32 off for matrix products and convolutions (torch leaves cuDNN's on by default),
    cuDNN deterministic without autotuning, cuBLAS's deterministic workspace; idempotent.
    Settable without a GPU, so tested here."""
    os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
    first = prepare_cuda()
    assert first["matmul"] == first["conv"] == "ieee"
    assert first["cudnn_deterministic"] and not first["cudnn_benchmark"]
    assert first["cublas_workspace_config"] == placement.CUBLAS_WORKSPACE
    assert prepare_cuda() == first
    assert strict_fp32_flags() == {"matmul": "ieee", "conv": "ieee"}


# ===========================================================================
# The governor's T_age on Gazebo
# ===========================================================================
def test_the_governor_assumes_at_least_ell_max_on_gazebo(tiny_cfg: ModelConfig) -> None:
    cfg = StackConfig()  # full-size parameter counts: the planning profiles' own ages
    spec = cfg.spec()
    models = seeded_models(spec, _tiny_stack(tiny_cfg))
    scenario = make_scenario(1)
    planning = dataclasses.replace(RuntimeOptions(), **plant_runtime("mock"))
    gazebo = dataclasses.replace(RuntimeOptions(), **plant_runtime("px4_gazebo"))
    assert planning.governor_t_age == "planning" and gazebo.governor_t_age == "ell_max"
    stack = mission_base_stack(cfg, mock_plant(spec, scenario), models=models, options=planning)
    assert mission_profiles(stack, ORIN_NANO_SUPER_8GB, planning) is None  # as before E0
    floored = mission_profiles(stack, ORIN_NANO_SUPER_8GB, gazebo)
    assert floored is not None
    assert {p.t_age_us for p in floored} == {cfg.chunk.ell_max_us}  # every planning age below
    # Control: a lower ell_max raises only the profiles below it; nothing else changes.
    low = dataclasses.replace(cfg, chunk=dataclasses.replace(cfg.chunk, ell_max_us=20_000))
    stack_low = mission_base_stack(low, mock_plant(spec, scenario), models=models, options=planning)
    plain = mission_profiles(
        stack_low, ORIN_NANO_SUPER_8GB, dataclasses.replace(planning, euler_steps=(2, 1))
    )
    raised = mission_profiles(stack_low, ORIN_NANO_SUPER_8GB, gazebo)
    assert plain is not None and raised is not None and len(plain) == len(raised)
    ages = sorted(p.t_age_us for p in plain)
    assert ages[0] < 20_000 < ages[-1]
    for before, after in zip(plain, raised, strict=True):
        assert after.t_age_us == max(before.t_age_us, 20_000)
        assert dataclasses.replace(after, t_age_us=before.t_age_us) == before
    # The safe speed then assumes the slower reaction (Proposition 4).
    assert reaction_time_s(45_000, 240_000, 500_000) > reaction_time_s(ages[0], 240_000, 500_000)


def test_the_plant_defaults_reach_both_configurations_and_yield_to_runtime() -> None:
    gazebo = {"plant": "px4_gazebo", "scenario": _gazebo_scenario()}
    assert EvalConfig(**gazebo).base_runtime().governor_t_age == "ell_max"
    assert EvalConfig().base_runtime().governor_t_age == "planning"
    assert DaggerConfig(**gazebo).runtime_options().governor_t_age == "ell_max"
    explicit = EvalConfig(**gazebo, runtime={"governor_t_age": "planning"})
    assert explicit.base_runtime().governor_t_age == "planning"
    with pytest.raises(ValueError, match="T_age"):
        RuntimeOptions(governor_t_age="measured")


def _gazebo_scenario() -> Any:
    from brain_vpa.embodiments.rendering import GAZEBO_RENDERER
    from brain_vpa.eval.scenarios import ScenarioConfig

    return ScenarioConfig(renderer=GAZEBO_RENDERER)


# ===========================================================================
# Options
# ===========================================================================
def test_the_device_options_reach_every_flying_tool() -> None:
    parser = argparse.ArgumentParser()
    add_inference_arguments(parser)
    base = InferencePlacement()
    assert inference_placement(parser.parse_args([]), base) is None
    got = inference_placement(parser.parse_args(["--device", "cuda", "--precision", "fp16"]), base)
    assert got == InferencePlacement(device="cuda", precision="fp16")
    with pytest.raises(SystemExit):
        inference_placement(parser.parse_args(["--device", "tpu"]), base)
    with pytest.raises(SystemExit):
        parser.parse_args(["--precision", "int8"])
    # brain-vpa-eval and -calibrate-wake share apply_shared_options.
    args = run_eval._parser().parse_args(["--device", "cuda:0", "--allow-untrained"])
    assert run_eval.apply_shared_options(EvalConfig(), args).inference.device == "cuda:0"
    plain = run_eval._parser().parse_args([])
    assert run_eval.apply_shared_options(EvalConfig(), plain).inference.is_default
    # brain-vpa-collect and brain-vpa-sitl --record parse them too.
    assert collect_dagger._parser().parse_args(["--out", "x", "--precision", "fp16"]).precision
    sitl = run_px4_sitl._parser().parse_args(["--device", "cuda", "--device-profile", "orin"])
    assert sitl.device == "cuda" and sitl.device_profile == "orin"


# ===========================================================================
# A thread on a reserved CPU
# ===========================================================================
CPUS = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []


@pytest.mark.skipif(len(CPUS) < 2 or not Path("/proc/self/task").is_dir(), reason="Linux, 2 CPUs")
def test_a_thread_on_a_reserved_cpu_is_a_stray_unless_it_writes() -> None:
    """Writers belong on the reserved CPU; anything else there (a library's thread started
    from a writer, say) is listed. Control: the same thread moved back is not."""
    tuning = interpreter.acquire(RealtimeSettings(affinity_reserve=1))
    try:
        assert tuning.layout is not None
        reserved = tuning.layout.reserved[0]
        assert tuning.strays() == []
        ready, done, moved_back = threading.Event(), threading.Event(), threading.Event()
        native: list[int] = []

        def writer() -> None:
            tuning.thread_started("reflex", 0)
            ready.set()
            done.wait(5.0)

        def stray() -> None:
            native.append(threading.get_native_id())
            os.sched_setaffinity(0, {reserved})
            ready.set()
            moved_back.wait(5.0)
            os.sched_setaffinity(0, set(tuning.layout.shared))  # type: ignore[union-attr]
            done.wait(5.0)

        w = threading.Thread(target=writer)
        w.start()
        assert ready.wait(5.0)
        assert tuning.strays() == []  # the writer is where it belongs
        ready.clear()
        s = threading.Thread(target=stray, name="stray")
        s.start()
        assert ready.wait(5.0)
        found = tuning.strays()
        assert [x["tid"] for x in found] == native and reserved in found[0]["cpus"]
        moved_back.set()
        for _ in range(100):
            if not tuning.strays():
                break
            threading.Event().wait(0.01)
        assert tuning.strays() == []  # control
        done.set()
        w.join(5.0)
        s.join(5.0)
    finally:
        interpreter.release(tuning)


# ===========================================================================
# The inference check
# ===========================================================================
def test_the_inference_check_compares_paths_on_the_cpu(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    stack = _tiny_stack(tiny_cfg)
    frames = inference_check.synthetic_frames(spec, 12, seed=3)
    models = seeded_models(spec, stack)
    result = inference_check.run_check(
        frames, models, paths=["cpu-fp16", "cuda-fp32"], stack=stack, timing_repeats=5
    )
    # On a GPU (the pilot's box runs the suite before run 5) CUDA's path is compared too.
    cuda = torch.cuda.is_available()
    assert set(result["paths"]) == {"cpu-fp32", "cpu-fp16"} | ({"cuda-fp32"} if cuda else set())
    assert result["skipped"] == ({} if cuda else {"cuda-fp32": "no CUDA device"})
    half = result["comparisons"]["cpu-fp16"]
    assert half["decisions"] == 12 and 0.0 < half["latent_rel"]["max"] < 1e-2
    assert half["chunk_abs"]["max"] < 0.1 and half["primitive_agreement"] is not None
    for name in ("cpu-fp32", "cpu-fp16"):
        timing = result["paths"][name]["timing"]
        assert timing["repeats"] == 5 and timing["decision"]["p50_us"] > 0.0
    assert "cpu-fp16 | cpu float16" in inference_check.render(result)
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA"):
            inference_check.run_check(
                frames, models, paths=["cuda-fp32"], stack=stack, timing_repeats=1, require=True
            )


def test_the_inference_check_sees_a_changed_model_control(
    spec: InterfaceSpec, tiny_cfg: ModelConfig
) -> None:
    """The reference against itself differs nowhere; against slightly changed weights it does."""
    stack = _tiny_stack(tiny_cfg)
    frames = inference_check.synthetic_frames(spec, 8, seed=4)
    models = seeded_models(spec, stack)
    noise = torch.randn((1, spec.horizon_knots, spec.d_action))
    ref = inference_check.run_path("ref", models, frames, noise=noise)
    same = inference_check.run_path("same", models, frames, noise=noise)
    kwargs = {"tau": 1.0, "sigma_crit": 0.3}
    zero = inference_check.compare(ref, same, **kwargs)
    assert zero["latent_rel"]["max"] == 0.0 and zero["chunk_abs"]["max"] == 0.0
    assert zero["primitive_flips"] == 0 and zero["primitive_agreement"] == 1.0
    with torch.no_grad():
        for parameter in models.encoder.parameters():
            parameter.mul_(1.01)
    changed = inference_check.compare(
        ref, inference_check.run_path("changed", models, frames, noise=noise), **kwargs
    )
    assert changed["latent_rel"]["max"] > 1e-4


def test_frames_load_from_shards_with_their_goals_and_efference(
    spec: InterfaceSpec, tmp_path: Path
) -> None:
    rng = np.random.default_rng(7)
    for k in range(3):
        synthetic_episode(spec, 40, rng).save(tmp_path / f"dagger-t-{k:07d}.npz")
    frames = inference_check.load_frames(tmp_path, spec, max_frames=12)
    assert len(frames) == 12 and frames.source == str(tmp_path)
    episode = synthetic_episode(spec, 40, np.random.default_rng(7))  # the first shard again
    rows = np.unique(np.linspace(0, 39, num=4).round().astype(np.int64))
    assert np.array_equal(frames.views[:4], episode.views[rows])
    assert np.array_equal(frames.goals[:4], episode.views[episode.milestone[rows]])
    assert np.array_equal(frames.a_bar[0], np.zeros(spec.d_action, dtype=np.float32))
    assert np.array_equal(frames.a_bar[1], episode.action[rows[1] - 1])
    assert frames.goal_feature.shape == (12, spec.d_goal_feature)


def test_the_inference_check_runs_from_the_command_line(tmp_path: Path) -> None:
    out = tmp_path / "check.json"
    args = ["--synthetic", "6", "--tiny", "--paths", "cpu-fp16", "--timing-repeats", "3"]
    assert inference_check.main([*args, "--json", str(out)]) == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["decisions"] == 6 and "cpu-fp16" in result["comparisons"]
    with pytest.raises(SystemExit):
        inference_check.main(["--tiny"])  # neither --data nor --synthetic


# ===========================================================================
# Block E0's reading of its sweep
# ===========================================================================
def _e0_cell(
    root: Path,
    name: str,
    ages_ms: list[float],
    *,
    sims: int,
    device: str = "cuda:0",
    dtype: str = "float32",
    link_fallback: bool = False,
    gpu_csv: str | None = None,
) -> None:
    """A cell of ``len(ages_ms)`` flights whose chunk-age p99 is ``ages_ms`` (the last flight
    falls back to HOVER with ``link_fallback``), with E0's process records."""
    from test_m14_timing import _record

    rng = np.random.default_rng(len(name) + sims)
    directory = root / "cells" / name
    directory.mkdir(parents=True)
    episodes = []
    for k, age in enumerate(ages_ms):
        record = _record(rng, gap_ms=12.0, age_ms=age - 2.0, seed=700_000 + k)["timing"]
        record["chunk_age_us"] = {"p99_us": round(age * 1e3)}
        record["process"] = {
            "inference": {"device": device, "dtype": dtype, "max_allocated_mb": 200.0 + k},
            "strays": [],
        }
        reasons: list[str] = []
        if link_fallback and k == len(ages_ms) - 1:
            record["link_events"] = [
                {"state": "active", "override": "HOVER", "t_s": 3.0, "reason": "lost"}
            ]
            reasons = ["link active/HOVER at 3.0 s: lost"]
        if age > 45.0:
            reasons.append(f"chunk age p99 {round(age * 1e3)} us above 45000 us")
        episodes.append(
            {
                "seed": 700_000 + k,
                "plant": "px4_gazebo",
                "outcome": "success",
                "timing_valid": not reasons,
                "real_time": {"timing": record, "timing_reasons": reasons},
            }
        )
    (directory / "report.json").write_text(json.dumps({"episodes": episodes}))
    (directory / "cell.env").write_text(
        f"name={name}\nsims={sims}\ntool=eval\nargs=\nstarted=100\nfinished=180\nexit=0\n"
    )
    if gpu_csv is not None:
        (directory / "gpu.csv").write_text(gpu_csv)


def test_the_e0_reading_picks_the_most_simulators_that_hold(tmp_path: Path) -> None:
    """Four flights per cell: 1 and 2 simulators hold with ``ell_max`` kept (worst age p99 at
    most 40 ms); 3 misses the margin (43 ms); 4 lost a flight to a link fallback. Controls:
    without its margin the 2-simulator cell no longer holds, and without any cell that holds
    ``ell_max`` is re-set from the widest cell's worst flight."""
    csv = "2026/12/23 10:00:00.000, 20, 900\n2026/12/23 10:00:01.000, 40, 1100\nnot a sample\n"
    _e0_cell(tmp_path, "cuda-1", [24.0, 25.0, 26.0, 27.0], sims=1)
    _e0_cell(tmp_path, "cuda-2", [30.0, 35.0, 38.0, 31.0], sims=2, gpu_csv=csv)
    _e0_cell(tmp_path, "cuda-3", [30.0, 43.0, 33.0, 32.0], sims=3)
    _e0_cell(tmp_path, "cuda-4", [30.0, 31.0, 32.0, 33.0], sims=4, link_fallback=True)
    _e0_cell(tmp_path, "cpu-2", [80.0, 90.0, 85.0, 88.0], sims=2, device="cpu")
    order = "cuda-2\ncuda-1\ncuda-3\ncuda-4\ncpu-2\n"
    (tmp_path / "cells.txt").write_text(order)
    tiny = StackConfig(
        model=ModelConfig(encoder_width=48, encoder_heads=4, encoder_depth=1),
        chunk=ChunkConfig(ell_max_us=45_000),  # E0 read at Milestone 14's 45 ms
    )
    e0 = summarize(tmp_path, stack=tiny)["e0"]
    holds = {
        c["cell"]: (c["holds"], [k for k, ok in c["checks"].items() if not ok]) for c in e0["cells"]
    }
    assert holds == {
        "cuda-1": (True, []),
        "cuda-2": (True, []),
        "cuda-3": (False, ["age_margin"]),
        "cuda-4": (False, ["valid", "link"]),
    }
    assert e0["sims"] == 2 and e0["ell_max"]["keep"] and e0["ell_max"]["from_cell"] == "cuda-2"
    assert e0["ell_max"]["ell_max_us"] == 45_000 and e0["ell_max"]["check"]["eq36_holds"]
    assert e0["beside"]["cpu-2"]["of"] == "cuda-2"
    assert e0["beside"]["cpu-2"]["inference"] == "cpu float32"
    rows = {r["cell"]: r for r in summarize(tmp_path, stack=tiny)["cells"]}
    assert rows["cuda-2"]["inference"] == "cuda float32" and rows["cuda-2"]["strays_max"] == 0
    assert rows["cuda-2"]["gpu_process_mb_max"] == 203.0
    assert rows["cuda-2"]["gpu"] == {
        "samples": 2,
        "util_mean_pct": 30.0,
        "util_max_pct": 40.0,
        "memory_used_mb_max": 1100.0,
    }
    text = render(summarize(tmp_path, stack=tiny))
    assert "simulators that hold: 2" in text and "keep 45 ms" in text and "M14 timing sweep" in text
    # Control 1: 2 simulators 1 ms over the margin; only 1 simulator holds.
    (tmp_path / "cells" / "cuda-2").rename(tmp_path / "cuda-2.kept")
    _e0_cell(tmp_path, "cuda-2", [30.0, 35.0, 41.0, 31.0], sims=2)
    assert summarize(tmp_path, stack=tiny)["e0"]["sims"] == 1
    # Control 2: no cell holds and the widest cell's worst flight is past the margin, so
    # ell_max is re-set from it (52 ms, rounded up to 55; Eq. 36 still holds).
    for name in ("cuda-1", "cuda-2", "cuda-4"):
        shutil.rmtree(tmp_path / "cells" / name)
    _e0_cell(tmp_path, "cuda-4", [30.0, 52.0, 32.0, 33.0], sims=4, link_fallback=True)
    (tmp_path / "cells.txt").write_text("cuda-3\ncuda-4\n")
    e0 = summarize(tmp_path, stack=tiny)["e0"]
    assert e0["sims"] is None and not e0["ell_max"]["keep"]
    assert e0["ell_max"]["from_cell"] == "cuda-4" and e0["ell_max"]["ell_max_us"] == 55_000
    assert e0["ell_max"]["check"]["eq36_holds"]
    assert "re-set to 55 ms" in render(summarize(tmp_path, stack=tiny))
    assert gpu_samples(tmp_path / "missing.csv") is None


# ===========================================================================
# Where flights' models ran, in reports (run 5)
# ===========================================================================
def _flight(seed: int, inference: dict[str, Any] | None) -> Any:
    from brain_vpa.eval.runner import EpisodeMetrics

    values: dict[str, Any] = {
        f.name: 0
        for f in dataclasses.fields(EpisodeMetrics)
        if f.name not in ("sigma_bar", "ood", "danger", "latents")
    }
    process = {} if inference is None else {"inference": inference}
    values.update(
        arm="A1.surprise", seed=seed, blocked=False, outcome="success", success=True,
        collision=False, timeout=False, terminal=False, completion_s=1.0, refusal_rate=math.nan,
        interrupts_by_cause={}, refusals_by_reason={}, interrupts_by_kind={},
        interrupts_by_origin={}, triggers={}, gate_peak=1.5, settle_waits_ms=(),
        level_histogram=(0, 0, 0, 0, 0), mode_time_s={}, firing_delays_ms=(),
        plant="px4_gazebo", timing_valid=True, timing_reasons=(),
        real_time={"timing": {"process": process}},
    )  # fmt: skip
    return EpisodeMetrics(
        **values,
        sigma_bar=np.zeros(3),
        ood=np.zeros(3),
        danger=np.zeros(3, dtype=np.bool_),
        latents=np.zeros((0, 4), dtype=np.float32),
    )


STRICT = {"matmul": "ieee", "conv": "ieee"}


def test_reports_say_where_each_flights_models_ran() -> None:
    """Every arm's real-time summary tallies the flights' placement and FP32 flags, and the
    report's markdown shows it. Controls: a flight with TF32 on is flagged, and a flight
    without a record is counted apart, not as one on the GPU."""
    from brain_vpa.eval.registry import ARMS
    from brain_vpa.eval.report import build_report, inference_tally, inference_text, to_markdown
    from brain_vpa.eval.runner import EvalResult

    cuda = {"device": "cuda:0", "dtype": "float32", "max_allocated_mb": 73.5, "fp32": STRICT}
    tally = inference_tally([cuda, dict(cuda, max_allocated_mb=80.0), None])
    assert tally == {
        "flights": 3,
        "unrecorded": 1,
        "placements": {"cuda float32": 2},
        "fp32": {"matmul ieee, conv ieee": 2},
        "strict_fp32": True,
        "gpu_mb_max": 80.0,
    }
    text = inference_text(tally)
    assert "cuda float32 in 2 of 3 flights" in text and "1 of 3 unrecorded" in text
    assert "TF32" not in text and "80.0 MB" in text
    tf32 = inference_tally([cuda, dict(cuda, fp32={"matmul": "ieee", "conv": "tf32"})])
    assert tf32["strict_fp32"] is False and "TF32 WAS ON" in inference_text(tf32)  # control
    cpu = inference_tally([{"device": "cpu", "dtype": "float32"}])
    assert cpu["strict_fp32"] is None and inference_text(cpu) == "cpu float32 in 1 of 1 flights"
    assert inference_text(inference_tally([])) == "-"
    flights = [_flight(0, cuda), _flight(1, cuda), _flight(2, None)]
    result = EvalResult(
        config=EvalConfig(arms=("A1.surprise",)),
        arms=(ARMS["A1.surprise"],),
        seeds=(0, 1, 2),
        episodes={"A1.surprise": flights},
        stack={},
        execution={"workers": 1, "torch_threads": 1, "cpus": 8, "start_method": "spawn"},
    )
    report = build_report(result)
    got = report["arms"]["A1.surprise"]["real_time"]["inference"]
    assert got["placements"] == {"cuda float32": 2} and got["unrecorded"] == 1
    assert "| A1.surprise | cuda float32 in 2 of 3 flights" in to_markdown(report)


def test_the_wake_block_says_where_its_flights_models_ran(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``brain-vpa-calibrate-wake`` sets theta_0 from its flights' numbers, so its block
    records where their models ran, as the evaluations do. Control: flights on the mock plant
    (no real-time record) add nothing."""
    from brain_vpa.eval import wake as wake_module
    from brain_vpa.eval.runner import EvalResult

    cuda = {"device": "cuda:0", "dtype": "float32", "max_allocated_mb": 73.5, "fp32": STRICT}

    def fake_paired(flights: list[Any]) -> Any:
        def run(cfg: EvalConfig, *args: Any, **kwargs: Any) -> EvalResult:
            return EvalResult(
                config=cfg,
                arms=(),
                seeds=tuple(range(len(flights))),
                episodes={wake_module.SHADOW_ARM: flights},
                stack={wake_module.SHADOW_ARM: {"lcne.theta0": 2.0}},
                execution={"workers": 1, "inference": {"device": "cuda", "precision": "fp32"}},
            )

        return run

    flights = [_flight(seed, cuda) for seed in range(4)]
    monkeypatch.setattr(wake_module, "run_paired", fake_paired(flights))
    wake = wake_module.calibrate_wake(EvalConfig(), StackConfig(), tau_eps=None, stale_alpha=None)
    flown = wake.summary()["execution"]["flights_inference"]
    assert flown["placements"] == {"cuda float32": 4} and flown["strict_fp32"] is True
    assert wake.execution["inference"] == {"device": "cuda", "precision": "fp32"}  # configured
    mock = [dataclasses.replace(f, plant="mock", real_time={}) for f in flights]  # control
    monkeypatch.setattr(wake_module, "run_paired", fake_paired(mock))
    wake = wake_module.calibrate_wake(EvalConfig(), StackConfig(), tau_eps=None, stale_alpha=None)
    assert "flights_inference" not in wake.execution
