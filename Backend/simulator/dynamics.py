
"""Physical dynamics for the smart-home simulator.

This module models indoor temperature changes caused by:
- Heat exchange with the outdoor environment.
- HVAC heating and cooling.
- Thermal inertia of each room.

It does not manage simulation time, occupancy schedules,
electricity costs, or RL rewards.
"""

from dataclasses import dataclass
from math import exp, isfinite, log
from numbers import Real
from typing import Literal


HVACMode = Literal["off", "heat", "cool", "auto"]
HVAC_DEADBAND_C = 0.5


@dataclass(frozen=True)
class RoomDynamicsConfig:
    """Physical parameters describing a room."""

    thermal_resistance: float
    thermal_capacitance: float
    heating_power: float
    cooling_power: float

    def __post_init__(self) -> None:
        thermal_resistance = _finite_number(
            self.thermal_resistance,
            "thermal_resistance",
        )
        thermal_capacitance = _finite_number(
            self.thermal_capacitance,
            "thermal_capacitance",
        )
        heating_power = _finite_number(
            self.heating_power,
            "heating_power",
        )
        cooling_power = _finite_number(
            self.cooling_power,
            "cooling_power",
        )
        if thermal_resistance <= 0:
            raise ValueError("thermal_resistance must be positive")

        if thermal_capacitance <= 0:
            raise ValueError("thermal_capacitance must be positive")

        if heating_power < 0:
            raise ValueError("heating_power cannot be negative")

        if cooling_power < 0:
            raise ValueError("cooling_power cannot be negative")


@dataclass(frozen=True)
class RoomThermalState:
    """Temperature-related state of a room."""

    indoor_temperature_c: float


def calculate_hvac_running(
    mode: HVACMode,
    indoor_temperature_c: float,
    target_temperature_c: float | None,
    deadband_c: float = HVAC_DEADBAND_C,
) -> bool:
    """Determine whether HVAC should operate."""

    if mode not in ("off", "heat", "cool", "auto"):
        raise ValueError(f"Unsupported HVAC mode: {mode}")

    deadband = _finite_number(deadband_c, "deadband_c")
    if deadband < 0:
        raise ValueError("deadband_c cannot be negative")

    if mode == "off":
        return False

    if target_temperature_c is None:
        raise ValueError("An active HVAC mode requires a target temperature")

    indoor_temperature = _finite_number(
        indoor_temperature_c,
        "indoor_temperature_c",
    )
    target_temperature = _finite_number(
        target_temperature_c,
        "target_temperature_c",
    )

    if mode == "heat":
        return indoor_temperature < target_temperature - deadband

    if mode == "cool":
        return indoor_temperature > target_temperature + deadband

    if mode == "auto":
        return abs(indoor_temperature - target_temperature) > deadband

    raise RuntimeError("Unreachable HVAC mode")


def calculate_hvac_running_with_hysteresis(
    mode: HVACMode,
    indoor_temperature_c: float,
    target_temperature_c: float | None,
    was_running: bool,
    deadband_c: float = HVAC_DEADBAND_C,
) -> bool:
    """Apply thermostat hysteresis for an interval-spanning HVAC command."""

    if not isinstance(was_running, bool):
        raise TypeError("was_running must be a boolean")
    if mode not in ("off", "heat", "cool", "auto"):
        raise ValueError(f"Unsupported HVAC mode: {mode}")
    if mode == "off":
        return False
    if target_temperature_c is None:
        raise ValueError("An active HVAC mode requires a target temperature")

    indoor_temperature = _finite_number(
        indoor_temperature_c, "indoor_temperature_c"
    )
    target_temperature = _finite_number(
        target_temperature_c, "target_temperature_c"
    )
    deadband = _finite_number(deadband_c, "deadband_c")
    if deadband < 0:
        raise ValueError("deadband_c cannot be negative")

    if mode == "heat":
        return (
            indoor_temperature < target_temperature
            if was_running
            else indoor_temperature < target_temperature - deadband
        )
    if mode == "cool":
        return (
            indoor_temperature > target_temperature
            if was_running
            else indoor_temperature > target_temperature + deadband
        )
    return (
        indoor_temperature != target_temperature
        if was_running
        else abs(indoor_temperature - target_temperature) > deadband
    )


def calculate_temperature_change(
    indoor_temperature_c: float,
    outdoor_temperature_c: float,
    config: RoomDynamicsConfig,
    hvac_mode: HVACMode,
    hvac_running: bool,
    duration_hours: float,
    target_temperature_c: float | None = None,
) -> float:
    """Calculate the next indoor temperature.

    Uses the analytical solution of a first-order RC thermal model:

        dT/dt = (Tout - Tin) / (R * C) + Q / C

    Where:
        T    = temperature in Celsius
        R    = thermal resistance
        C    = thermal capacitance
        Q    = HVAC thermal power in watts

    The closed-form update is stable for long simulation intervals.
    """

    if hvac_mode not in ("off", "heat", "cool", "auto"):
        raise ValueError(f"Unsupported HVAC mode: {hvac_mode}")
    if not isinstance(hvac_running, bool):
        raise TypeError("hvac_running must be a boolean")

    duration = _finite_number(duration_hours, "duration_hours")
    if duration <= 0:
        raise ValueError("duration_hours must be positive")

    indoor_temperature = _finite_number(
        indoor_temperature_c,
        "indoor_temperature_c",
    )
    outdoor_temperature = _finite_number(
        outdoor_temperature_c,
        "outdoor_temperature_c",
    )

    if hvac_running and hvac_mode == "off":
        raise ValueError("HVAC cannot run when its mode is off")

    if hvac_running and hvac_mode == "auto":
        if target_temperature_c is None:
            raise ValueError(
                "Running auto HVAC requires a target_temperature_c"
            )
        _finite_number(target_temperature_c, "target_temperature_c")
    elif hvac_running and hvac_mode not in ("heat", "cool"):
        raise ValueError("HVAC running requires heat, cool, or auto mode")

    equilibrium_temperature = _equilibrium_temperature(
        indoor_temperature,
        outdoor_temperature,
        config,
        hvac_mode,
        hvac_running,
        target_temperature_c,
    )
    time_constant_hours = (
        config.thermal_resistance
        * config.thermal_capacitance
        / 3600.0
    )
    decay = exp(-duration / time_constant_hours)
    return equilibrium_temperature + (
        indoor_temperature - equilibrium_temperature
    ) * decay


def calculate_time_to_temperature(
    indoor_temperature_c: float,
    outdoor_temperature_c: float,
    config: RoomDynamicsConfig,
    hvac_mode: HVACMode,
    hvac_running: bool,
    target_temperature_c: float | None,
    threshold_temperature_c: float,
    max_duration_hours: float,
) -> float | None:
    """Return the time to cross a temperature threshold, if it occurs."""

    indoor_temperature = _finite_number(
        indoor_temperature_c, "indoor_temperature_c"
    )
    outdoor_temperature = _finite_number(
        outdoor_temperature_c, "outdoor_temperature_c"
    )
    threshold = _finite_number(
        threshold_temperature_c, "threshold_temperature_c"
    )
    max_duration = _finite_number(max_duration_hours, "max_duration_hours")
    if max_duration <= 0:
        raise ValueError("max_duration_hours must be positive")
    if hvac_mode not in ("off", "heat", "cool", "auto"):
        raise ValueError(f"Unsupported HVAC mode: {hvac_mode}")
    if not isinstance(hvac_running, bool):
        raise TypeError("hvac_running must be a boolean")

    equilibrium_temperature = _equilibrium_temperature(
        indoor_temperature,
        outdoor_temperature,
        config,
        hvac_mode,
        hvac_running,
        target_temperature_c,
    )
    if indoor_temperature == threshold:
        return 0.0
    denominator = indoor_temperature - equilibrium_temperature
    if denominator == 0:
        return None
    ratio = (threshold - equilibrium_temperature) / denominator
    if not 0 < ratio < 1:
        return None
    time_constant_hours = (
        config.thermal_resistance
        * config.thermal_capacitance
        / 3600.0
    )
    crossing_hours = -time_constant_hours * log(ratio)
    if crossing_hours <= max_duration:
        return crossing_hours
    return None


def advance_room_temperature(
    state: RoomThermalState,
    outdoor_temperature_c: float,
    config: RoomDynamicsConfig,
    hvac_mode: HVACMode,
    hvac_running: bool,
    duration_hours: float,
    target_temperature_c: float | None = None,
) -> RoomThermalState:
    """Advance a room's thermal state by one simulation interval."""

    next_temperature = calculate_temperature_change(
        indoor_temperature_c=state.indoor_temperature_c,
        outdoor_temperature_c=outdoor_temperature_c,
        config=config,
        hvac_mode=hvac_mode,
        hvac_running=hvac_running,
        duration_hours=duration_hours,
        target_temperature_c=target_temperature_c,
    )

    return RoomThermalState(
        indoor_temperature_c=next_temperature
    )


def calculate_emergency_heating(
    indoor_temperature_c: float,
    config: RoomDynamicsConfig,
    electrical_power_watts: float,
    minimum_temperature_c: float = 15.0,
) -> tuple[float, float]:
    """Raise a room to the safety floor and return energy in kWh."""

    indoor_temperature = _finite_number(
        indoor_temperature_c,
        "indoor_temperature_c",
    )
    minimum_temperature = _finite_number(
        minimum_temperature_c,
        "minimum_temperature_c",
    )
    electrical_power = _finite_number(
        electrical_power_watts,
        "electrical_power_watts",
    )
    if minimum_temperature < 0:
        raise ValueError("minimum_temperature_c cannot be negative")
    if electrical_power <= 0:
        raise ValueError("electrical_power_watts must be positive")
    if indoor_temperature >= minimum_temperature:
        return indoor_temperature, 0.0
    if config.heating_power <= 0:
        raise ValueError(
            "Emergency heating requires positive heating_power"
        )

    temperature_increase = minimum_temperature - indoor_temperature
    thermal_energy_joules = (
        temperature_increase * config.thermal_capacitance
    )
    emergency_duration_hours = (
        thermal_energy_joules / config.heating_power / 3600.0
    )
    emergency_energy_kwh = (
        electrical_power * emergency_duration_hours / 1000.0
    )
    return minimum_temperature, emergency_energy_kwh


def _finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be numeric")
    result = float(value)
    if not isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _equilibrium_temperature(
    indoor_temperature_c: float,
    outdoor_temperature_c: float,
    config: RoomDynamicsConfig,
    hvac_mode: HVACMode,
    hvac_running: bool,
    target_temperature_c: float | None,
) -> float:
    """Return the steady-state temperature for one fixed HVAC mode."""

    hvac_thermal_power = 0.0
    if hvac_running:
        if hvac_mode == "heat":
            hvac_thermal_power = config.heating_power
        elif hvac_mode == "cool":
            hvac_thermal_power = -config.cooling_power
        elif hvac_mode == "auto":
            if target_temperature_c is None:
                raise ValueError(
                    "Running auto HVAC requires a target_temperature_c"
                )
            target_temperature = _finite_number(
                target_temperature_c, "target_temperature_c"
            )
            if indoor_temperature_c < target_temperature:
                hvac_thermal_power = config.heating_power
            elif indoor_temperature_c > target_temperature:
                hvac_thermal_power = -config.cooling_power
        else:
            raise ValueError("HVAC cannot run when its mode is off")
    return outdoor_temperature_c + (
        config.thermal_resistance * hvac_thermal_power
    )
