# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Platform resource dynamics (Eqs. 19-20) and power/thermal sensing.

``ThermalParams`` and the two update maps are the first-order model the governor forecasts
with. ``SimulatedPowerThermal`` integrates the same model for Stage S0 dry runs.
``JetsonSysfsSensor`` reads the junction temperature and the module power rails from sysfs on
a Jetson; it has been exercised against a fake sysfs tree only, not on a board.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ..contracts.packets import EnergyThermalState

__all__ = [
    "ActuationPower",
    "JetsonSysfsSensor",
    "PowerThermalSensor",
    "SimulatedPowerThermal",
    "ThermalParams",
    "energy_step",
    "thermal_step",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class ThermalParams:
    """First-order thermal model of Eq. (20).

    Attributes:
        r_th_k_per_w: thermal resistance ``R_th`` [K/W].
        c_th_j_per_k: thermal capacitance ``C_th`` [J/K].
        theta_amb_c: ambient temperature [deg C].
        theta_max_c: junction limit ``Theta_max`` [deg C], already tightened by the identified
            one-step model error.
    """

    r_th_k_per_w: float = 2.0
    c_th_j_per_k: float = 30.0
    theta_amb_c: float = 35.0
    theta_max_c: float = 85.0

    def __post_init__(self) -> None:
        if self.r_th_k_per_w <= 0.0 or self.c_th_j_per_k <= 0.0:
            raise ValueError("R_th and C_th must be positive")
        if self.theta_max_c <= self.theta_amb_c:
            raise ValueError("Theta_max must lie above ambient")

    @property
    def time_constant_s(self) -> float:
        return self.r_th_k_per_w * self.c_th_j_per_k


def thermal_step(theta_c: float, heat_w: float, t_g_s: float, p: ThermalParams) -> float:
    """Eq. (20): ``Theta + T_g / C_th * (P_h - (Theta - Theta_amb) / R_th)`` [deg C]."""
    return theta_c + t_g_s / p.c_th_j_per_k * (heat_w - (theta_c - p.theta_amb_c) / p.r_th_k_per_w)


def energy_step(energy_j: float, actuation_w: float, heat_w: float, t_g_s: float) -> float:
    """Eq. (19): ``E - T_g * (P_act + P_h)`` [J]."""
    return energy_j - t_g_s * (actuation_w + heat_w)


@dataclass(frozen=True, slots=True, kw_only=True)
class ActuationPower:
    """Actuation power ``P_act(v) = p0 + k v^2`` [W]: hover power plus a speed-dependent term.

    Convex and increasing in ``v``, which is what the closed-form speed choice of the governor
    needs. Identify ``p0_w`` and ``k_w_s2_per_m2`` per vehicle.
    """

    p0_w: float = 150.0
    k_w_s2_per_m2: float = 4.0

    def __post_init__(self) -> None:
        if self.p0_w < 0.0 or self.k_w_s2_per_m2 < 0.0:
            raise ValueError("actuation power coefficients must be non-negative")

    def __call__(self, speed_mps: float) -> float:
        return self.p0_w + self.k_w_s2_per_m2 * speed_mps * speed_mps


class PowerThermalSensor(Protocol):
    """Source of ``(E_t, Theta_t)`` for the governor."""

    def read(self) -> EnergyThermalState: ...


class SimulatedPowerThermal:
    """Battery and junction temperature integrated with Eqs. (19)-(20).

    Args:
        thermal: model parameters of the simulated device (may differ from the governor's).
        actuation: actuation power of the simulated vehicle.
        energy_j: initial remaining energy [J].
        theta_c: initial junction temperature [deg C].
    """

    def __init__(
        self,
        thermal: ThermalParams,
        actuation: ActuationPower,
        *,
        energy_j: float = 2.0e5,
        theta_c: float = 45.0,
    ) -> None:
        self._thermal = thermal
        self._actuation = actuation
        self._energy = float(energy_j)
        self._theta = float(theta_c)

    def advance(self, dt_s: float, *, speed_mps: float, heat_w: float) -> None:
        """Advance by ``dt_s`` seconds at the given speed [m/s] and compute heat [W]."""
        if dt_s < 0.0 or heat_w < 0.0:
            raise ValueError("dt and heat must be non-negative")
        self._energy = energy_step(self._energy, self._actuation(speed_mps), heat_w, dt_s)
        self._theta = thermal_step(self._theta, heat_w, dt_s, self._thermal)

    def read(self) -> EnergyThermalState:
        return EnergyThermalState(energy_j=max(self._energy, 0.0), theta_c=self._theta)


class JetsonSysfsSensor:
    """Junction temperature and module power from Linux sysfs.

    Temperatures are read from ``<thermal_root>/thermal_zone*/temp`` in millidegrees Celsius;
    the hottest zone whose ``type`` is in ``zones`` is reported. Module power is the sum over
    INA3221 rails of ``in<i>_input`` [mV] times ``curr<i>_input`` [mA]. The remaining battery
    energy is not visible to the compute module: it comes from ``battery_energy_j`` (on a
    PX4 vehicle, the flight controller's battery estimate).

    Args:
        battery_energy_j: returns the remaining energy [J].
        thermal_root: directory with the ``thermal_zone*`` entries.
        zones: zone types to consider; empty means every readable zone.
        rails: ``(voltage_file, current_file)`` pairs of the power rails to sum.
    """

    def __init__(
        self,
        battery_energy_j: Callable[[], float],
        *,
        thermal_root: str | Path = "/sys/devices/virtual/thermal",
        zones: Sequence[str] = ("cpu-thermal", "gpu-thermal", "soc0-thermal", "tj-thermal"),
        rails: Sequence[tuple[str | Path, str | Path]] = (),
    ) -> None:
        self._battery = battery_energy_j
        self._root = Path(thermal_root)
        self._zones = tuple(zones)
        self._rails = tuple((Path(v), Path(c)) for v, c in rails)

    @staticmethod
    def _number(path: Path) -> float | None:
        try:
            return float(path.read_text(encoding="ascii").strip())
        except (OSError, ValueError):
            return None

    def temperature_c(self) -> float:
        """Hottest selected zone [deg C]; raises if no zone can be read."""
        best: float | None = None
        for zone in sorted(self._root.glob("thermal_zone*")):
            if self._zones:
                try:
                    kind = (zone / "type").read_text(encoding="ascii").strip()
                except OSError:
                    continue
                if kind not in self._zones:
                    continue
            value = self._number(zone / "temp")
            if value is not None:
                best = value / 1_000.0 if best is None else max(best, value / 1_000.0)
        if best is None:
            raise RuntimeError(f"no readable thermal zone under {self._root}")
        return best

    def power_w(self) -> float:
        """Sum of the configured rails [W]; rails that cannot be read count as zero."""
        total = 0.0
        for voltage, current in self._rails:
            millivolt, milliamp = self._number(voltage), self._number(current)
            if millivolt is not None and milliamp is not None:
                total += millivolt * milliamp * 1.0e-6
        return total

    def read(self) -> EnergyThermalState:
        return EnergyThermalState(
            energy_j=max(float(self._battery()), 0.0), theta_c=self.temperature_c()
        )
