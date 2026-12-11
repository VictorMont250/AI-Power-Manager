"""Proposed reward-v1 raw component calculations.

These rules are development proposals, not confirmed MVP requirements.
Simulator/environment owners must approve the formulas and provide the
interval-level measurements. This module performs no simulator estimation,
tariff calculation, or defaulting.
"""

from dataclasses import dataclass
from datetime import datetime
from math import isclose, isfinite
from numbers import Real

from src.reward.reward import RewardComponentInputs


AWAKE_COMFORT_MIN_C = 20.0
AWAKE_COMFORT_MAX_C = 23.0
SLEEPING_COMFORT_MIN_C = 17.0
SLEEPING_COMFORT_MAX_C = 20.0


@dataclass(frozen=True)
class RoomIntervalMeasurement:
    """One condition segment within a completed simulator interval."""

    duration_hours: float
    occupied: bool
    asleep: bool
    indoor_temperature_c: float
    light_on: bool


@dataclass(frozen=True)
class RoomInterval:
    """Time-weighted measurements for one room over one interval."""

    room_id: str
    measurements: tuple[RoomIntervalMeasurement, ...]


@dataclass(frozen=True)
class DiscomfortInputs:
    interval_duration_hours: float
    rooms: tuple[RoomInterval, ...]


@dataclass(frozen=True)
class LightingInputs:
    interval_duration_hours: float
    rooms: tuple[RoomInterval, ...]


@dataclass(frozen=True)
class EnergyCostInputs:
    variable_electricity_cost_cad: float


@dataclass(frozen=True)
class HvacRunningTransition:
    """An explicit running-state transition for one HVAC unit."""

    timestamp: datetime
    was_running: bool
    is_running: bool


@dataclass(frozen=True)
class HvacUnitTransitions:
    """One HVAC unit's explicitly ordered running-state transition records.

    ``transitions`` is chronological in tuple order. The authoritative
    simulator contract must define how a unit with no starts is represented;
    this module rejects an empty transition tuple rather than interpreting it
    as a missing measurement or a zero-start result.
    """

    unit_id: str
    transitions: tuple[HvacRunningTransition, ...]


@dataclass(frozen=True)
class EquipmentSwitchingInputs:
    hvac_units: tuple[HvacUnitTransitions, ...]


@dataclass(frozen=True)
class RawRewardIntervalInputs:
    """All authoritative interval-level values needed for reward-v1."""

    interval_duration_hours: float
    rooms: tuple[RoomInterval, ...]
    variable_electricity_cost_cad: float
    hvac_units: tuple[HvacUnitTransitions, ...]


def _finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _positive_duration(value: object, name: str) -> float:
    duration = _finite_number(value, name)
    if duration <= 0.0:
        raise ValueError(f"{name} must be greater than 0")
    return duration


def _boolean(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def _validate_room_intervals(
    interval_duration_hours: object,
    rooms: object,
) -> tuple[float, tuple[RoomInterval, ...]]:
    duration = _positive_duration(
        interval_duration_hours,
        "interval_duration_hours",
    )
    if not isinstance(rooms, tuple):
        raise ValueError("rooms must be a tuple")
    if not rooms:
        raise ValueError("rooms must contain at least one room")

    room_ids: set[str] = set()
    validated_rooms: list[RoomInterval] = []
    for room_index, room in enumerate(rooms):
        if not isinstance(room, RoomInterval):
            raise ValueError(f"rooms[{room_index}] must be RoomInterval")
        room_id = room.room_id
        if not isinstance(room_id, str) or not room_id.strip():
            raise ValueError(f"rooms[{room_index}].room_id must not be empty")
        if room_id in room_ids:
            raise ValueError(f"Duplicate room_id: {room_id}")
        room_ids.add(room_id)
        if not isinstance(room.measurements, tuple) or not room.measurements:
            raise ValueError(
                f"rooms[{room_index}].measurements must be a non-empty tuple"
            )

        segment_duration = 0.0
        for segment_index, segment in enumerate(room.measurements):
            if not isinstance(segment, RoomIntervalMeasurement):
                raise ValueError(
                    f"rooms[{room_index}].measurements[{segment_index}] "
                    "must be RoomIntervalMeasurement"
                )
            segment_duration += _positive_duration(
                segment.duration_hours,
                f"rooms[{room_index}].measurements[{segment_index}]"
                ".duration_hours",
            )
            occupied = _boolean(
                segment.occupied,
                f"rooms[{room_index}].measurements[{segment_index}].occupied",
            )
            asleep = _boolean(
                segment.asleep,
                f"rooms[{room_index}].measurements[{segment_index}].asleep",
            )
            _boolean(
                segment.light_on,
                f"rooms[{room_index}].measurements[{segment_index}].light_on",
            )
            _finite_number(
                segment.indoor_temperature_c,
                f"rooms[{room_index}].measurements[{segment_index}]"
                ".indoor_temperature_c",
            )
        if not isclose(segment_duration, duration, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(
                f"Room {room_id} measurements must cover exactly "
                f"{duration} interval hours"
            )
        validated_rooms.append(room)

    return duration, tuple(validated_rooms)


def calculate_discomfort(inputs: DiscomfortInputs) -> float:
    """Calculate time-weighted °C·h deviation from the proposed comfort bands."""
    if not isinstance(inputs, DiscomfortInputs):
        raise TypeError("inputs must be DiscomfortInputs")
    _, rooms = _validate_room_intervals(
        inputs.interval_duration_hours,
        inputs.rooms,
    )

    discomfort_penalty = 0.0
    for room in rooms:
        for segment in room.measurements:
            if not segment.occupied:
                continue
            if segment.asleep:
                minimum = SLEEPING_COMFORT_MIN_C
                maximum = SLEEPING_COMFORT_MAX_C
            else:
                minimum = AWAKE_COMFORT_MIN_C
                maximum = AWAKE_COMFORT_MAX_C
            temperature = float(segment.indoor_temperature_c)
            deviation = max(minimum - temperature, temperature - maximum, 0.0)
            discomfort_penalty += deviation * float(segment.duration_hours)
    return discomfort_penalty


def calculate_lighting(inputs: LightingInputs) -> float:
    """Calculate the proposed proportion of room-time with light mismatch."""
    if not isinstance(inputs, LightingInputs):
        raise TypeError("inputs must be LightingInputs")
    interval_duration, rooms = _validate_room_intervals(
        inputs.interval_duration_hours,
        inputs.rooms,
    )

    mismatch_room_hours = 0.0
    total_room_hours = 0.0
    for room in rooms:
        for segment in room.measurements:
            duration = float(segment.duration_hours)
            total_room_hours += duration
            lighting_needed = segment.occupied and not segment.asleep
            if segment.light_on != lighting_needed:
                mismatch_room_hours += duration

    expected_room_hours = interval_duration * len(rooms)
    if not isclose(total_room_hours, expected_room_hours, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("Room-time totals do not match the interval")
    return mismatch_room_hours / total_room_hours


def calculate_energy_cost(inputs: EnergyCostInputs) -> float:
    """Return the authoritative variable electricity cost for one interval."""
    if not isinstance(inputs, EnergyCostInputs):
        raise TypeError("inputs must be EnergyCostInputs")
    cost = _finite_number(
        inputs.variable_electricity_cost_cad,
        "variable_electricity_cost_cad",
    )
    if cost < 0.0:
        raise ValueError("variable_electricity_cost_cad must be non-negative")
    return cost


def calculate_equipment_switching(inputs: EquipmentSwitchingInputs) -> float:
    """Count false-to-true HVAC running transitions across each unit."""
    if not isinstance(inputs, EquipmentSwitchingInputs):
        raise TypeError("inputs must be EquipmentSwitchingInputs")
    if not isinstance(inputs.hvac_units, tuple):
        raise ValueError("hvac_units must be a tuple")
    if not inputs.hvac_units:
        raise ValueError(
            "hvac_units must contain at least one explicitly measured HVAC unit"
        )

    unit_ids: set[str] = set()
    starts = 0
    for unit_index, unit in enumerate(inputs.hvac_units):
        if not isinstance(unit, HvacUnitTransitions):
            raise ValueError(
                f"hvac_units[{unit_index}] must be HvacUnitTransitions"
            )
        unit_id = unit.unit_id
        if not isinstance(unit_id, str) or not unit_id.strip():
            raise ValueError(f"hvac_units[{unit_index}].unit_id must not be empty")
        if unit_id in unit_ids:
            raise ValueError(f"Duplicate HVAC unit_id: {unit_id}")
        unit_ids.add(unit_id)
        if not isinstance(unit.transitions, tuple):
            raise ValueError(
                f"hvac_units[{unit_index}].transitions must be a tuple"
            )
        if not unit.transitions:
            raise ValueError(
                f"hvac_units[{unit_index}].transitions must contain at least "
                "one explicitly measured transition"
            )

        previous_running: bool | None = None
        previous_timestamp: datetime | None = None
        for transition_index, transition in enumerate(unit.transitions):
            if not isinstance(transition, HvacRunningTransition):
                raise ValueError(
                    f"hvac_units[{unit_index}].transitions[{transition_index}] "
                    "must be HvacRunningTransition"
                )
            timestamp = transition.timestamp
            if not isinstance(timestamp, datetime):
                raise ValueError(
                    f"hvac_units[{unit_index}].transitions[{transition_index}]"
                    ".timestamp must be a datetime"
                )
            if timestamp.tzinfo is None or timestamp.utcoffset() is None:
                raise ValueError(
                    f"hvac_units[{unit_index}].transitions[{transition_index}]"
                    ".timestamp must be timezone-aware"
                )
            if previous_timestamp is not None and timestamp <= previous_timestamp:
                raise ValueError(
                    f"HVAC unit {unit_id} transition timestamps must be "
                    "strictly chronological"
                )
            previous_timestamp = timestamp

            was_running = _boolean(
                transition.was_running,
                f"hvac_units[{unit_index}].transitions[{transition_index}]"
                ".was_running",
            )
            is_running = _boolean(
                transition.is_running,
                f"hvac_units[{unit_index}].transitions[{transition_index}]"
                ".is_running",
            )
            if previous_running is not None and was_running != previous_running:
                raise ValueError(
                    f"HVAC unit {unit_id} transition sequence is inconsistent"
                )
            previous_running = is_running
            if not was_running and is_running:
                starts += 1
    return float(starts)


def calculate_raw_reward_components(
    inputs: RawRewardIntervalInputs,
) -> RewardComponentInputs:
    """Calculate the four proposed raw values without applying reward weights."""
    if not isinstance(inputs, RawRewardIntervalInputs):
        raise TypeError("inputs must be RawRewardIntervalInputs")
    return RewardComponentInputs(
        discomfort_penalty=calculate_discomfort(
            DiscomfortInputs(
                interval_duration_hours=inputs.interval_duration_hours,
                rooms=inputs.rooms,
            )
        ),
        energy_cost=calculate_energy_cost(
            EnergyCostInputs(
                variable_electricity_cost_cad=(
                    inputs.variable_electricity_cost_cad
                )
            )
        ),
        lighting_penalty=calculate_lighting(
            LightingInputs(
                interval_duration_hours=inputs.interval_duration_hours,
                rooms=inputs.rooms,
            )
        ),
        equipment_switching_penalty=calculate_equipment_switching(
            EquipmentSwitchingInputs(hvac_units=inputs.hvac_units)
        ),
    )
