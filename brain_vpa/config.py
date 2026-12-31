# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Stack configuration: dataclasses with defaults, loadable from YAML.

Every threshold that the paper leaves to calibration has a default here so that the stack
runs out of the box; those defaults are uncalibrated and ``training.calibrate`` writes the
calibrated values. ``configs/*.yaml`` override any subset of the fields.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar, cast

import yaml

from .amygdala.attenuation import AttenuationConfig
from .amygdala.shield import ShieldParams
from .basal_ganglia.escalation import LadderConfig
from .brainstem.lc_ne import LcNeConfig
from .contracts.buses import DBusConfig
from .contracts.clock import ChunkTiming, TierSchedule
from .contracts.packets import InterfaceSpec, quadrotor_px4_sitl_spec
from .models import ModelConfig
from .runtime.fast_loop import FastLoopConfig

__all__ = [
    "BusConfig",
    "ChunkConfig",
    "ScheduleConfig",
    "StackConfig",
    "default_shield_set",
    "from_mapping",
    "load_yaml",
    "to_mapping",
]

T = TypeVar("T")


def from_mapping(cls: type[T], data: Mapping[str, Any]) -> T:
    """Build a (nested) config dataclass from a mapping; unknown keys are an error."""
    fields = {f.name for f in dataclasses.fields(cast(Any, cls))}
    unknown = set(data) - fields
    if unknown:
        raise KeyError(f"{cls.__name__}: unknown configuration keys {sorted(unknown)}")
    hints = typing.get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for name, value in data.items():
        kwargs[name] = _convert(hints[name], value)
    return cls(**kwargs)


def _convert(annotation: Any, value: Any) -> Any:
    origin = typing.get_origin(annotation)
    if origin in (typing.Union, types.UnionType):
        if value is None:
            return None
        options = [a for a in typing.get_args(annotation) if a is not type(None)]
        return _convert(options[0], value)
    if dataclasses.is_dataclass(annotation) and isinstance(value, Mapping):
        return from_mapping(cast(type[Any], annotation), value)
    if origin is tuple and isinstance(value, (list, tuple)):
        args = typing.get_args(annotation)
        inner = args[0] if args else Any
        return tuple(_convert(inner, item) for item in value)
    return value


def to_mapping(config: Any) -> dict[str, Any]:
    """Plain nested dict of a config dataclass (tuples become lists), for YAML dumps."""
    out: dict[str, Any] = {}
    for f in dataclasses.fields(config):
        out[f.name] = _plain(getattr(config, f.name))
    return out


def _plain(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return to_mapping(value)
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Read a YAML mapping (an empty file is an empty mapping)."""
    loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"{path}: the top level of a config file must be a mapping")
    return loaded


@dataclass(frozen=True, slots=True, kw_only=True)
class ScheduleConfig:
    """Rates of the three tiers [Hz]; periods must be whole microseconds and nest."""

    f_b_hz: int = 100
    f_d_hz: int = 50
    f_g_hz: int = 2

    def build(self) -> TierSchedule:
        return TierSchedule.from_rates_hz(
            f_b_hz=self.f_b_hz, f_d_hz=self.f_d_hz, f_g_hz=self.f_g_hz
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ChunkConfig:
    """Chunk timing on the X-bus.

    Attributes:
        fade_us: cross-fade window ``w`` [us]. 10 ms at ``T_d = 20 ms`` satisfies
            ``w <= T_d - (ell_max - ell_min)`` for up to 10 ms of age jitter, so fades do not overlap.
        ell_max_us: largest chunk age the sender commits to [us]. 60 ms from Milestone 15
            (J25, D5: J14's rule on run 5's flights, whose worst chunk-age 99th percentile was
            53.2 ms); runs 1-5 flew 45 ms. Stage 2's ``ell_max_us`` places ``T_tail`` with the
            same value, and a stack refuses a checkpoint whose tail starts after its own
            (:func:`~brain_vpa.models.require_chunk_tail`, D9).
        n_miss_required: consecutive missed decisions Eq. (36) must tolerate.
        history_depth: chunks kept in the X-bus window.
        latency_ticks: decision latency emulated by the lockstep runner [ticks].
        capture_time_indexing: index chunks from their capture time (``False`` only for
            ablation A9).
    """

    fade_us: int = 10_000
    ell_max_us: int = 60_000
    n_miss_required: int = 3
    history_depth: int = 4
    latency_ticks: int = 2
    capture_time_indexing: bool = True

    def build(self, spec: InterfaceSpec) -> ChunkTiming:
        return ChunkTiming(
            horizon_knots=spec.horizon_knots,
            knot_spacing_us=spec.knot_spacing_us,
            fade_us=self.fade_us,
            ell_max_us=self.ell_max_us,
            capture_time_indexing=self.capture_time_indexing,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class BusConfig:
    """Bus thresholds (calibrated quantities; defaults are starting values).

    Attributes:
        kappa_stale: staleness threshold of Eq. (37).
        min_free_range_m: minimum free range of the first milestone's sector (A3) [m].
        cortex_timeout_us: ``T_C^max`` [us].
        refractory_us: ``T_ref`` [us].
        refuse_unobserved_sector: refuse goals outside the free-range histogram.
        fence_radius_m, altitude_band_m: the D-bus's own fence [m] and altitude band [m] for
            every waypoint (``DBusConfig``); None checks none (the default). Admission's are
            50 m and 0.3-10 m.
        max_milestones: ``M_max`` of Proposition 10's mission bound, enforced by the D-bus
            (``DBusConfig.max_milestones``); None leaves it to the cortex (the default).
    """

    kappa_stale: float = 0.5
    min_free_range_m: float = 1.0
    cortex_timeout_us: int = 15_000_000
    refractory_us: int = 500_000
    refuse_unobserved_sector: bool = False
    fence_radius_m: float | None = None
    altitude_band_m: tuple[float, float] | None = None
    max_milestones: int | None = None

    def build(self) -> DBusConfig:
        return DBusConfig(
            kappa_stale=self.kappa_stale,
            min_free_range_m=self.min_free_range_m,
            cortex_timeout_us=self.cortex_timeout_us,
            refuse_unobserved_sector=self.refuse_unobserved_sector,
            fence_radius_m=self.fence_radius_m,
            altitude_band_m=self.altitude_band_m,
            max_milestones=self.max_milestones,
        )


def default_shield_set() -> tuple[ShieldParams, ...]:
    """Default pre-verified set ``Xi``, ordered from nominal to most conservative.

    The margin 0.55 m is Aero-VPA's shield radius. ``gamma`` is about ``delta_b / T_r`` with the
    reaction time ``T_r = 0.785 s`` of Proposition 4, so that the allowed approach speed
    ``gamma h / delta_b ~ h / T_r`` leaves room for the dead time and lag of the vehicle.
    """
    return (
        ShieldParams(margin_m=0.55, gamma=0.012, v_cap_mps=2.0, sense_range_m=8.0),
        ShieldParams(margin_m=0.55, gamma=0.010, v_cap_mps=1.5, sense_range_m=8.0),
        ShieldParams(margin_m=0.80, gamma=0.008, v_cap_mps=1.0, sense_range_m=8.0),
        ShieldParams(margin_m=1.00, gamma=0.005, v_cap_mps=0.5, sense_range_m=8.0),
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class StackConfig:
    """Everything needed to assemble the online stack.

    Attributes:
        embodiment: ``"quadrotor_px4_sitl"`` (the only built-in preset).
        checkpoint: path of a fast-loop checkpoint, or ``None`` for random initialisation.
        seed: seed of all pseudo-random streams of a run.
    """

    embodiment: str = "quadrotor_px4_sitl"
    checkpoint: str | None = None
    seed: int = 20261210
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    chunk: ChunkConfig = field(default_factory=ChunkConfig)
    bus: BusConfig = field(default_factory=BusConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    fast: FastLoopConfig = field(default_factory=FastLoopConfig)
    attenuation: AttenuationConfig = field(default_factory=AttenuationConfig)
    ladder: LadderConfig = field(default_factory=LadderConfig)
    lcne: LcNeConfig = field(default_factory=LcNeConfig)
    shield: tuple[ShieldParams, ...] = field(default_factory=default_shield_set)

    def spec(self) -> InterfaceSpec:
        if self.embodiment != "quadrotor_px4_sitl":
            raise ValueError(
                f"unknown embodiment preset {self.embodiment!r}; build an InterfaceSpec with "
                "brain_vpa.contracts.manipulator_spec for other platforms"
            )
        return quadrotor_px4_sitl_spec(n_shield_param_sets=len(self.shield))

    @classmethod
    def from_yaml(cls, path: str | Path) -> StackConfig:
        return from_mapping(cls, load_yaml(path))
