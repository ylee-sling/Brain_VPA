# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Device profiles and memory budgets for the two target boards.

Bandwidth figures are the sustained DRAM bandwidths the paper computes with (68 GB/s, and
102 GB/s in Super mode). Which power mode reaches which bandwidth, the resident size of the
operating system and CUDA runtime, and the cortical key-value cache are board-specific:
the defaults below are planning values and must be replaced by measurements (a STREAM-type
bandwidth test and ``tegrastats``) before a Stage S1 claim.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .traffic import GB, MB

__all__ = [
    "ORIN_NANO_SUPER_8GB",
    "ORIN_NX_16GB",
    "CortexFootprint",
    "DeviceProfile",
    "MemoryPlan",
    "PowerMode",
    "consolidation_memory_plan",
    "device_profile",
    "online_memory_plan",
]


@dataclass(frozen=True, slots=True)
class PowerMode:
    """One power mode ``p``.

    Attributes:
        name: mode name as passed to ``nvpmodel``.
        budget_w: module power budget [W].
        bandwidth_bytes_per_s: sustained DRAM bandwidth ``BW(p)`` [bytes/s].
    """

    name: str
    budget_w: float
    bandwidth_bytes_per_s: float


@dataclass(frozen=True, slots=True)
class DeviceProfile:
    """A target board.

    Attributes:
        name: profile name.
        ram_bytes: unified memory [bytes].
        runtime_limit_bytes: peak resident memory the stack may use [bytes].
        modes: power modes from lowest to highest power.
    """

    name: str
    ram_bytes: float
    runtime_limit_bytes: float
    modes: tuple[PowerMode, ...]

    def mode(self, name: str) -> PowerMode:
        for mode in self.modes:
            if mode.name == name:
                return mode
        raise KeyError(f"{self.name} has no power mode {name!r}")


ORIN_NANO_SUPER_8GB = DeviceProfile(
    name="jetson-orin-nano-super-8gb",
    ram_bytes=8.0 * GB,
    runtime_limit_bytes=5.5 * GB,
    modes=(
        PowerMode("7W", 7.0, 68.0 * GB),
        PowerMode("15W", 15.0, 68.0 * GB),
        PowerMode("25W", 25.0, 102.0 * GB),
    ),
)

ORIN_NX_16GB = DeviceProfile(
    name="jetson-orin-nx-16gb",
    ram_bytes=16.0 * GB,
    runtime_limit_bytes=12.0 * GB,
    modes=(
        PowerMode("10W", 10.0, 102.0 * GB),
        PowerMode("15W", 15.0, 102.0 * GB),
        PowerMode("25W", 25.0, 102.0 * GB),
        PowerMode("40W", 40.0, 102.0 * GB),
    ),
)

_PROFILES = {p.name: p for p in (ORIN_NANO_SUPER_8GB, ORIN_NX_16GB)}


def device_profile(name: str) -> DeviceProfile:
    try:
        return _PROFILES[name]
    except KeyError:
        raise KeyError(f"unknown device {name!r}; known: {sorted(_PROFILES)}") from None


@dataclass(frozen=True, slots=True, kw_only=True)
class CortexFootprint:
    """Resident size of the local cortical VLM.

    Attributes:
        params: parameter count.
        bits_per_param: 4 for INT4, 8 for INT8, 16 for FP16.
        overhead_fraction: share of the weight bytes added by tensors kept at higher precision
            (embeddings, normalisation, quantisation tables).
        n_layers, d_model: decoder depth and width, for the key-value cache.
        context_tokens: context length the cache is sized for.
        kv_bytes_per_value: bytes per cached value (2 for FP16).
    """

    params: float = 3.0e9
    bits_per_param: float = 4.0
    overhead_fraction: float = 0.10
    n_layers: int = 28
    d_model: int = 2048
    context_tokens: int = 2048
    kv_bytes_per_value: float = 2.0

    @property
    def bytes_per_param(self) -> float:
        return self.bits_per_param / 8.0

    @property
    def weight_bytes(self) -> float:
        return self.params * self.bytes_per_param * (1.0 + self.overhead_fraction)

    @property
    def kv_cache_bytes(self) -> float:
        values = 2.0 * self.n_layers * self.context_tokens * self.d_model
        return values * self.kv_bytes_per_value

    @property
    def total_bytes(self) -> float:
        return self.weight_bytes + self.kv_cache_bytes


@dataclass(frozen=True, slots=True)
class MemoryPlan:
    """Itemised peak resident memory against a device limit."""

    device: str
    limit_bytes: float
    items: dict[str, float] = field(default_factory=dict)

    @property
    def total_bytes(self) -> float:
        return float(sum(self.items.values()))

    @property
    def headroom_bytes(self) -> float:
        return self.limit_bytes - self.total_bytes

    @property
    def fits(self) -> bool:
        return self.total_bytes <= self.limit_bytes

    def require(self) -> None:
        if not self.fits:
            lines = ", ".join(f"{k} {v / GB:.2f} GB" for k, v in self.items.items())
            raise MemoryError(
                f"{self.device}: plan needs {self.total_bytes / GB:.2f} GB, limit is "
                f"{self.limit_bytes / GB:.2f} GB ({lines})"
            )


def online_memory_plan(
    device: DeviceProfile,
    *,
    fast_loop_params: float,
    adapter_params: float = 0.0,
    cortex: CortexFootprint | None = None,
    system_reserved_bytes: float = 2.0 * GB,
    fast_workspace_bytes: float = 300.0 * MB,
    episodic_ring_bytes: float = 100.0 * MB,
) -> MemoryPlan:
    """Peak memory while flying: FP16 fast loop and adapters, the cortical VLM, the episodic
    write buffer, and the operating system with the GPU runtime."""
    items = {
        "system and GPU runtime": system_reserved_bytes,
        "fast loop weights (FP16)": 2.0 * (fast_loop_params + adapter_params),
        "fast loop workspace": fast_workspace_bytes,
        "episodic write buffer": episodic_ring_bytes,
    }
    if cortex is not None:
        items["cortical VLM weights"] = cortex.weight_bytes
        items["cortical key-value cache"] = cortex.kv_cache_bytes
    return MemoryPlan(device.name, device.runtime_limit_bytes, items)


def consolidation_memory_plan(
    device: DeviceProfile,
    *,
    fast_loop_params: float,
    adapter_params: float,
    replay_latents: int,
    record_bytes: float,
    system_reserved_bytes: float = 2.0 * GB,
    training_workspace_bytes: float = 1.0 * GB,
) -> MemoryPlan:
    """Peak memory while docked: the cortical VLM is unloaded; the freed memory holds the
    FP32 training copy of the fast loop, adapter gradients with two Adam moments, the replay
    set and the rule verifier."""
    items = {
        "system and GPU runtime": system_reserved_bytes,
        "fast loop weights (FP32 training copy)": 4.0 * fast_loop_params,
        "adapters, gradients and Adam moments (FP32)": 4.0 * 4.0 * adapter_params,
        "replay set": replay_latents * record_bytes,
        "training workspace and rule verifier": training_workspace_bytes,
    }
    return MemoryPlan(device.name, device.runtime_limit_bytes, items)
