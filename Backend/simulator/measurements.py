
"""Measurement records produced by the smart-home simulator.

This module defines the interval-level data structures required
for simulator reporting and RL reward calculations.

It does not calculate rewards or modify simulator state.
"""

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from datetime import datetime


@dataclass(frozen=True)
class RoomMeasurement:
    """Room conditions during a portion of a simulation interval."""

    duration_hours: float
    occupied: bool
    asleep: bool
    indoor_temperature_c: float
    light_on: bool

    def __post_init__(self) -> None:
        _validate_finite_number(self.duration_hours, "duration_hours")
        if self.duration_hours <= 0:
            raise ValueError("duration_hours must be positive")

        if not isinstance(self.occupied, bool):
            raise TypeError("occupied must be a boolean")

        if not isinstance(self.asleep, bool):
            raise TypeError("asleep must be a boolean")

        if not isinstance(self.light_on, bool):
            raise TypeError("light_on must be a boolean")

        _validate_finite_number(
            self.indoor_temperature_c,
            "indoor_temperature_c",
        )


@dataclass(frozen=True)
class RoomIntervalMeasurements:
    """Measurements covering one room during a completed interval."""

    room_id: str
    measurements: tuple[RoomMeasurement, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.room_id, str):
            raise TypeError("room_id must be a string")
        if not self.room_id.strip():
            raise ValueError("room_id cannot be empty")

        if not isinstance(self.measurements, tuple):
            raise TypeError("measurements must be a tuple")
        if not self.measurements:
            raise ValueError("Room measurements cannot be empty")
        if not all(
            isinstance(measurement, RoomMeasurement)
            for measurement in self.measurements
        ):
            raise TypeError("measurements must contain RoomMeasurement objects")


@dataclass(frozen=True)
class HVACTransition:
    """A change in an HVAC unit's running state."""

    timestamp: datetime
    was_running: bool
    is_running: bool

    def __post_init__(self) -> None:
        if not isinstance(self.timestamp, datetime):
            raise TypeError("timestamp must be a datetime")
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise ValueError("HVAC transition timestamp must be timezone-aware")

        if not isinstance(self.was_running, bool):
            raise TypeError("was_running must be a boolean")

        if not isinstance(self.is_running, bool):
            raise TypeError("is_running must be a boolean")

        if self.was_running == self.is_running:
            raise ValueError("A transition must change the running state")


@dataclass(frozen=True)
class HVACUnitMeasurements:
    """Running-state transitions for a known HVAC unit."""

    unit_id: str
    transitions: tuple[HVACTransition, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.unit_id, str):
            raise TypeError("unit_id must be a string")
        if not self.unit_id.strip():
            raise ValueError("unit_id cannot be empty")

        if not isinstance(self.transitions, tuple):
            raise TypeError("transitions must be a tuple")
        if not all(
            isinstance(transition, HVACTransition)
            for transition in self.transitions
        ):
            raise TypeError(
                "transitions must contain HVACTransition objects"
            )

        previous: datetime | None = None
        for transition in self.transitions:
            if previous is not None and transition.timestamp <= previous:
                raise ValueError(
                    "HVAC transitions must be strictly chronological"
                )
            previous = transition.timestamp


@dataclass(frozen=True)
class RewardIntervalMeasurements:
    """Measurements needed to calculate reward for a completed interval."""

    interval_duration_hours: float
    rooms: tuple[RoomIntervalMeasurements, ...]
    variable_electricity_cost_cad: float
    hvac_units: tuple[HVACUnitMeasurements, ...]
    emergency_heating_kwh: float = 0.0

    def __post_init__(self) -> None:
        _validate_finite_number(
            self.interval_duration_hours,
            "interval_duration_hours",
        )
        if self.interval_duration_hours <= 0:
            raise ValueError("interval_duration_hours must be positive")

        if not isinstance(self.rooms, tuple):
            raise TypeError("rooms must be a tuple")
        if not self.rooms:
            raise ValueError("At least one room is required")

        if not isinstance(self.hvac_units, tuple):
            raise TypeError("hvac_units must be a tuple")
        if not self.hvac_units:
            raise ValueError("At least one HVAC unit is required")

        _validate_finite_number(
            self.variable_electricity_cost_cad,
            "variable_electricity_cost_cad",
        )
        if self.variable_electricity_cost_cad < 0:
            raise ValueError("Electricity cost cannot be negative")

        _validate_finite_number(
            self.emergency_heating_kwh,
            "emergency_heating_kwh",
        )
        if self.emergency_heating_kwh < 0:
            raise ValueError("Emergency heating energy cannot be negative")

        if not all(
            isinstance(room, RoomIntervalMeasurements)
            for room in self.rooms
        ):
            raise TypeError(
                "rooms must contain RoomIntervalMeasurements"
            )
        room_ids = [room.room_id for room in self.rooms]
        if len(room_ids) != len(set(room_ids)):
            raise ValueError("Room IDs must be unique")

        if not all(
            isinstance(unit, HVACUnitMeasurements)
            for unit in self.hvac_units
        ):
            raise TypeError(
                "hvac_units must contain HVACUnitMeasurements"
            )
        unit_ids = [unit.unit_id for unit in self.hvac_units]
        if len(unit_ids) != len(set(unit_ids)):
            raise ValueError("HVAC unit IDs must be unique")

        for room in self.rooms:
            total_duration = sum(
                measurement.duration_hours
                for measurement in room.measurements
            )

            if abs(total_duration - self.interval_duration_hours) > 1e-9:
                raise ValueError(
                    f"Measurements for room '{room.room_id}' must "
                    "cover the complete interval"
                )


def _validate_finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be numeric")
    result = float(value)
    if not isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result
