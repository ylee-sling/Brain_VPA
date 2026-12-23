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
an FP32 latent scale, strict FP32 on CUDA), the warm-up's calls of ``act`` at every shape, and a
thread that strays onto a reserved CPU.
"""

from __future__ import annotations

import contextlib
import dataclasses
import itertools
import os
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from brain_vpa.config import StackConfig
from brain_vpa.contracts import InterfaceSpec
from brain_vpa.eval import realtime
from brain_vpa.eval.dagger import BOOTSTRAP_RUNTIME, BOOTSTRAP_STACK
from brain_vpa.eval.missions import (
    mission_stack,
    mock_plant,
    seeded_models,
)
from brain_vpa.eval.registry import RuntimeOptions, apply_overrides
from brain_vpa.eval.scenarios import make_scenario
from brain_vpa.models import ModelConfig, SubcorticalModels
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
