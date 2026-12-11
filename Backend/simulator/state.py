
"""State models for the smart-home simulator."""

from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from numbers import Real
from typing import Literal


HVACMode = Literal["off", "heat", "cool", "auto"]


@dataclass
class HVACState:
    """Current operating state of an HVAC unit."""

    unit_id: str
    mode: HVACMode = "off"
    target_temperature_c: float | None = None
    is_running: bool = False
    last_target_temperature_c: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.unit_id, str):
            raise TypeError("unit_id must be a string")
        if not self.unit_id.strip():
            raise ValueError("unit_id cannot be empty")

        if self.mode not in ("off", "heat", "cool", "auto"):
            raise ValueError(f"Unsupported HVAC mode: {self.mode}")

        if not isinstance(self.is_running, bool):
            raise TypeError("is_running must be a boolean")

        if self.mode == "off" and self.target_temperature_c is not None:
            raise ValueError("An HVAC unit in off mode cannot have a target")

        if self.mode != "off" and self.target_temperature_c is None:
            raise ValueError("An active HVAC mode requires a target")

        if self.is_running and self.mode == "off":
            raise ValueError("An HVAC unit cannot run in off mode")

        if self.target_temperature_c is not None:
            _validate_finite_number(
                self.target_temperature_c,
                "target_temperature_c",
            )
        if self.last_target_temperature_c is not None:
            _validate_finite_number(
                self.last_target_temperature_c,
                "last_target_temperature_c",
            )

        if self.mode != "off" and self.last_target_temperature_c is None:
            object.__setattr__(
                self,
                "last_target_temperature_c",
                self.target_temperature_c,
            )


@dataclass
class RoomState:
    """Current state of an individual room."""

    room_id: str
    indoor_temperature_c: float
    light_on: bool
    occupied: bool
    asleep: bool
    hvac: HVACState

    def __post_init__(self) -> None:
        if not isinstance(self.room_id, str):
            raise TypeError("room_id must be a string")
        if not self.room_id.strip():
            raise ValueError("room_id cannot be empty")

        if not isinstance(self.light_on, bool):
            raise TypeError("light_on must be a boolean")

        if not isinstance(self.occupied, bool):
            raise TypeError("occupied must be a boolean")

        if not isinstance(self.asleep, bool):
            raise TypeError("asleep must be a boolean")

        if self.asleep and not self.occupied:
            raise ValueError("An asleep person must occupy the room")

        _validate_finite_number(
            self.indoor_temperature_c,
            "indoor_temperature_c",
        )
        if not isinstance(self.hvac, HVACState):
            raise TypeError("hvac must be an HVACState")


@dataclass
class HouseState:
    """Complete current state of the smart home."""

    timestamp: datetime
    outdoor_temperature_c: float
    rooms: dict[str, RoomState]
    electricity_price_cad_per_kwh: float
    time_step_minutes: int
    time_zone: str
    step: int = 0
    currency: str = "CAD"

    def __post_init__(self) -> None:
        if not isinstance(self.timestamp, datetime):
            raise TypeError("timestamp must be a datetime")
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise ValueError("timestamp must be timezone-aware")

        _validate_finite_number(
            self.outdoor_temperature_c,
            "outdoor_temperature_c",
        )
        _validate_finite_number(
            self.electricity_price_cad_per_kwh,
            "electricity_price_cad_per_kwh",
        )
        if self.electricity_price_cad_per_kwh < 0:
            raise ValueError("electricity_price_cad_per_kwh cannot be negative")
        if not isinstance(self.time_step_minutes, int) or isinstance(
            self.time_step_minutes, bool
        ):
            raise TypeError("time_step_minutes must be an integer")
        if self.time_step_minutes <= 0:
            raise ValueError("time_step_minutes must be positive")
        if not isinstance(self.step, int) or isinstance(self.step, bool):
            raise TypeError("step must be an integer")
        if self.step < 0:
            raise ValueError("step cannot be negative")
        if not isinstance(self.time_zone, str) or not self.time_zone.strip():
            raise ValueError("time_zone cannot be empty")
        if self.currency != "CAD":
            raise ValueError("currency must be CAD")

        if not isinstance(self.rooms, dict):
            raise TypeError("rooms must be a dictionary")
        if not self.rooms:
            raise ValueError("House must contain at least one room")

        for room_id, room in self.rooms.items():
            if not isinstance(room_id, str):
                raise TypeError("room dictionary keys must be strings")
            if not isinstance(room, RoomState):
                raise TypeError("room values must be RoomState objects")
            if room_id != room.room_id:
                raise ValueError(
                    f"Room dictionary key '{room_id}' "
                    f"does not match room ID '{room.room_id}'"
                )

    def get_room(self, room_id: str) -> RoomState:
        """Retrieve a room by its identifier."""

        try:
            return self.rooms[room_id]
        except KeyError:
            raise ValueError(f"Unknown room: {room_id}") from None

    def get_all_rooms(self) -> tuple[RoomState, ...]:
        """Return all room states."""

        return tuple(self.rooms.values())

    def to_house_state_v1(self) -> dict[str, object]:
        """Return the current state in the RL/backend house-state-v1 shape."""

        rooms: dict[str, object] = {}
        for room_id, room in self.rooms.items():
            target = room.hvac.target_temperature_c
            if target is None:
                target = room.hvac.last_target_temperature_c
            rooms[room_id] = {
                "occupied": room.occupied,
                "indoorTempC": room.indoor_temperature_c,
                "lightOn": room.light_on,
                "hvac": {
                    "mode": room.hvac.mode,
                    "targetC": target,
                    "running": room.hvac.is_running,
                },
            }

        return {
            "schemaVersion": "house-state-v1",
            "simulation": {
                "step": self.step,
                "timestamp": self.timestamp.isoformat(),
                "timeZone": self.time_zone,
                "timeStepMinutes": self.time_step_minutes,
                "outdoorTempC": self.outdoor_temperature_c,
            },
            "electricity": {
                "pricePerKwh": self.electricity_price_cad_per_kwh,
                "currency": self.currency,
            },
            "household": {
                "anyoneHome": any(room.occupied for room in self.rooms.values())
            },
            "rooms": rooms,
        }


def _validate_finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be numeric")
    result = float(value)
    if not isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result
