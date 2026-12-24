# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Where a flying process runs its fast-loop models: the device and the precision
(Milestone 14, E0).

The fast loop follows its models: :class:`~brain_vpa.runtime.fast_loop.FastLoop` reads the
device and the floating-point type of their parameters once, moves each decision's inputs there
and reads every result back through ``.cpu()``. :func:`place_models` moves a process's models
once, before its warm-up.

* ``cpu`` with ``fp32`` is what every tool did before E0, and stays bit-identical: placing
  models there changes nothing.
* ``cuda`` runs the models on the GPU. At one sample per decision the GPU is limited by the
  launch of its small operations, not by arithmetic, so a full-size decision takes a few
  milliseconds instead of about 37 ms on one CPU thread of the NCP's Xeon (Milestone 12, Q2),
  and the CPUs are left to the simulators. Before the first CUDA call the process is set to
  strict FP32 (:func:`prepare_cuda`): TF32 off for matrix products and convolutions, cuDNN
  deterministic and without autotuning, and cuBLAS's deterministic workspace, so that CUDA's
  results differ from the CPU's by the order of summation only.
* ``fp16`` halves the weights' precision (the Jetson's policy for the fast loop, where memory
  bandwidth is the limit). The latent scale ``gamma_bar*`` stays in FP32: it normalises the
  dispersion of Eq. (5) and sets the gate's default ``tau``, which a rounded scale would move.
  Run 5 flies FP32 (approved 2026-12-23); E0 measures FP16's agreement and speed.

Training is unchanged (FP32; :mod:`brain_vpa.training`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from torch import nn

__all__ = [
    "CUBLAS_WORKSPACE",
    "DEVICES",
    "PRECISIONS",
    "InferencePlacement",
    "inference_record",
    "model_device",
    "model_dtype",
    "place_models",
    "prepare_cuda",
    "strict_fp32_flags",
    "to_models",
]

#: Floating-point types of the placements.
PRECISIONS: dict[str, torch.dtype] = {"fp32": torch.float32, "fp16": torch.float16}
#: Device kinds of the placements (``cuda`` may name an index, ``cuda:1``).
DEVICES = ("cpu", "cuda")
#: cuBLAS's deterministic workspace (set before the first CUDA call when not already set).
CUBLAS_WORKSPACE = ":4096:8"


@dataclass(frozen=True, slots=True, kw_only=True)
class InferencePlacement:
    """The device and precision of a process's fast-loop models.

    Attributes:
        device: ``"cpu"``, ``"cuda"`` or ``"cuda:N"``.
        precision: ``"fp32"`` or ``"fp16"``.
    """

    device: str = "cpu"
    precision: str = "fp32"

    def __post_init__(self) -> None:
        kind, sep, index = self.device.partition(":")
        if kind not in DEVICES or (sep and (kind != "cuda" or not index.isdigit())):
            raise ValueError(f"device must be cpu, cuda or cuda:N, not {self.device!r}")
        if self.precision not in PRECISIONS:
            raise ValueError(
                f"precision must be one of {', '.join(PRECISIONS)}, not {self.precision!r}"
            )

    @property
    def torch_device(self) -> torch.device:
        return torch.device(self.device)

    @property
    def dtype(self) -> torch.dtype:
        return PRECISIONS[self.precision]

    @property
    def is_default(self) -> bool:
        """The CPU in FP32: what every tool flew before E0."""
        return self.device == "cpu" and self.precision == "fp32"

    def describe(self) -> dict[str, str]:
        return {"device": self.device, "precision": self.precision}


def model_device(models: nn.Module) -> torch.device:
    """The device of ``models``' parameters."""
    return next(models.parameters()).device


def model_dtype(models: nn.Module) -> torch.dtype:
    """The floating-point type of ``models``' parameters."""
    return next(models.parameters()).dtype


def to_models(models: nn.Module, array: npt.NDArray[Any]) -> torch.Tensor:
    """``array`` as a tensor on ``models``' device, in their floating-point type (frames
    encoded outside the fast loop: goal oracles, support banks)."""
    first = next(models.parameters())
    return torch.from_numpy(np.asarray(array)).to(device=first.device, dtype=first.dtype)


def strict_fp32_flags() -> dict[str, str]:
    """How CUDA computes in FP32 now: matrix products and cuDNN convolutions, ``"ieee"`` or
    ``"tf32"``, read with the API that :func:`prepare_cuda` sets (torch's per-backend
    ``fp32_precision`` where it has one, else ``allow_tf32``)."""
    backends = torch.backends
    conv = getattr(backends.cudnn, "conv", None)
    if hasattr(backends.cuda.matmul, "fp32_precision") and hasattr(conv, "fp32_precision"):
        return {
            "matmul": str(backends.cuda.matmul.fp32_precision),
            "conv": str(conv.fp32_precision),  # type: ignore[union-attr]
        }
    return {
        "matmul": "tf32" if backends.cuda.matmul.allow_tf32 else "ieee",
        "conv": "tf32" if backends.cudnn.allow_tf32 else "ieee",
    }


def prepare_cuda() -> dict[str, Any]:
    """Set this process to strict, deterministic FP32 on CUDA (see the module docstring); call
    it before the first CUDA call. Idempotent; returns what is in effect."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", CUBLAS_WORKSPACE)
    backends = torch.backends
    conv = getattr(backends.cudnn, "conv", None)
    if hasattr(backends.cuda.matmul, "fp32_precision") and hasattr(conv, "fp32_precision"):
        # The per-backend API (torch 2.9 and later). Mixing it with allow_tf32 raises, so the
        # legacy flags are not touched; cuDNN's RNN flag is set alike so that both agree.
        backends.cuda.matmul.fp32_precision = "ieee"
        conv.fp32_precision = "ieee"  # type: ignore[union-attr]
        rnn = getattr(backends.cudnn, "rnn", None)
        if hasattr(rnn, "fp32_precision"):
            rnn.fp32_precision = "ieee"  # type: ignore[union-attr]
    else:  # pragma: no cover - torch before 2.9
        backends.cuda.matmul.allow_tf32 = False
        backends.cudnn.allow_tf32 = False
    backends.cudnn.benchmark = False
    backends.cudnn.deterministic = True
    return {
        **strict_fp32_flags(),
        "cudnn_deterministic": bool(backends.cudnn.deterministic),
        "cudnn_benchmark": bool(backends.cudnn.benchmark),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def place_models(models: nn.Module, placement: InferencePlacement) -> Any:
    """Move ``models`` to ``placement`` (in place; returns them, in evaluation mode).

    Models already there are left as they are, so the default placement changes nothing on CPU
    models. On CUDA the process is first set to strict FP32 (:func:`prepare_cuda`); a machine
    without a CUDA device is refused with the reason. In FP16 the latent scale keeps FP32 (see
    the module docstring)."""
    target, dtype = placement.torch_device, placement.dtype
    if target.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"--device {placement.device}: no CUDA device (torch {torch.__version__}, "
                f"built for CUDA {torch.version.cuda})"
            )
        prepare_cuda()
    here, kind = model_device(models), model_dtype(models)
    same_device = here.type == target.type and (target.index is None or here.index == target.index)
    if not (same_device and kind == dtype):
        scale = getattr(models, "latent_scale", None)
        models.to(device=target, dtype=dtype)
        if isinstance(scale, torch.Tensor) and dtype != torch.float32:
            models.latent_scale = scale.detach().to(device=target, dtype=torch.float32)
    return models.eval()


def inference_record(models: nn.Module) -> dict[str, Any]:
    """Where ``models`` run, for a flight's record: device, type, and on CUDA the GPU, its
    memory held by this process [MB] and the FP32 flags in effect."""
    parameter = next(models.parameters())
    device = parameter.device
    out: dict[str, Any] = {
        "device": str(device),
        "dtype": str(parameter.dtype).removeprefix("torch."),
    }
    if device.type == "cuda" and torch.cuda.is_initialized():  # type: ignore[no-untyped-call]
        out.update(
            gpu=torch.cuda.get_device_name(device),
            max_allocated_mb=round(torch.cuda.max_memory_allocated(device) / 2**20, 1),
            reserved_mb=round(torch.cuda.memory_reserved(device) / 2**20, 1),
            fp32=strict_fp32_flags(),
        )
    return out
