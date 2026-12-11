
"""Energy consumption and electricity cost calculations.

This module calculates:
- HVAC electricity consumption.
- Lighting electricity consumption.
- Total household electricity consumption.
- Variable electricity cost in CAD.

It does not manage equipment operation, tariff schedules,
or RL reward calculations.
"""

from dataclasses import dataclass
from math import isfinite
from numbers import Real


@dataclass(frozen=True)
class EnergyConsumption:
    """Electricity consumption for a simulation interval."""

    hvac_kwh: float
    lighting_kwh: float

    def __post_init__(self) -> None:
        _validate_finite_number(self.hvac_kwh, "hvac_kwh")
        _validate_finite_number(self.lighting_kwh, "lighting_kwh")
        if self.hvac_kwh < 0:
            raise ValueError("hvac_kwh cannot be negative")

        if self.lighting_kwh < 0:
            raise ValueError("lighting_kwh cannot be negative")

    @property
    def total_kwh(self) -> float:
        """Return total electricity consumption."""
        return self.hvac_kwh + self.lighting_kwh


@dataclass(frozen=True)
class ElectricityTariff:
    """Variable electricity rate."""

    rate_cad_per_kwh: float

    def __post_init__(self) -> None:
        _validate_finite_number(
            self.rate_cad_per_kwh,
            "rate_cad_per_kwh",
        )
        if self.rate_cad_per_kwh < 0:
            raise ValueError("Electricity rate cannot be negative")


@dataclass(frozen=True)
class EnergyCost:
    """Electricity cost for a simulation interval."""

    consumption: EnergyConsumption
    variable_cost_cad: float

    def __post_init__(self) -> None:
        _validate_finite_number(
            self.variable_cost_cad,
            "variable_cost_cad",
        )
        if self.variable_cost_cad < 0:
            raise ValueError("variable_cost_cad cannot be negative")


def calculate_equipment_consumption(
    power_watts: float,
    duration_hours: float,
) -> float:
    """Calculate equipment electricity consumption in kWh."""

    power = _validate_finite_number(power_watts, "power_watts")
    duration = _validate_finite_number(duration_hours, "duration_hours")
    if power < 0:
        raise ValueError("power_watts cannot be negative")

    if duration < 0:
        raise ValueError("duration_hours cannot be negative")

    return (power * duration) / 1000


def calculate_variable_cost(
    consumption_kwh: float,
    tariff: ElectricityTariff,
) -> float:
    """Calculate variable electricity cost in CAD."""

    consumption = _validate_finite_number(
        consumption_kwh,
        "consumption_kwh",
    )
    if consumption < 0:
        raise ValueError("consumption_kwh cannot be negative")

    return consumption * tariff.rate_cad_per_kwh


def calculate_energy_cost(
    consumption: EnergyConsumption,
    tariff: ElectricityTariff,
) -> EnergyCost:
    """Calculate total variable electricity cost."""

    variable_cost = calculate_variable_cost(
        consumption_kwh=consumption.total_kwh,
        tariff=tariff,
    )

    return EnergyCost(
        consumption=consumption,
        variable_cost_cad=variable_cost,
    )


def _validate_finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be numeric")
    result = float(value)
    if not isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result
