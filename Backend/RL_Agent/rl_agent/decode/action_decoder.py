"""Decode the RL Agent's internal action-space-v1 actions."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Literal, TypedDict, cast

import numpy as np
from numpy.typing import NDArray


RoomId = Literal["living", "bedroom"]
HvacMode = Literal["off", "heat", "cool", "auto"]
RawAction = Sequence[object] | NDArray[np.generic]

ROOMS: tuple[RoomId, ...] = ("living", "bedroom")
HVAC_MODES: tuple[HvacMode, ...] = ("off", "heat", "cool", "auto")
HVAC_MODE_BY_NAME: dict[str, HvacMode] = {
    "off": "off",
    "heat": "heat",
    "cool": "cool",
    "auto": "auto",
}
ACTION_NVECS: tuple[int, ...] = (2, 4, 25, 2, 4, 25)
SETPOINT_MIN_C = 16.0
SETPOINT_INCREMENT_C = 0.5


class ActiveRequestedRoomState(TypedDict):
    lightOn: bool
    hvacMode: Literal["heat", "cool", "auto"]
    targetC: float


class OffRequestedRoomState(TypedDict):
    lightOn: bool
    hvacMode: Literal["off"]


RequestedRoomState = ActiveRequestedRoomState | OffRequestedRoomState


class RequestedState(TypedDict):
    living: RequestedRoomState
    bedroom: RequestedRoomState


class SetLightCommand(TypedDict):
    type: Literal["set_light"]
    room: RoomId
    on: bool


class ActiveSetHvacCommand(TypedDict):
    type: Literal["set_hvac"]
    room: RoomId
    mode: Literal["heat", "cool", "auto"]
    targetC: float


class OffSetHvacCommand(TypedDict):
    type: Literal["set_hvac"]
    room: RoomId
    mode: Literal["off"]


SetHvacCommand = ActiveSetHvacCommand | OffSetHvacCommand
Command = SetLightCommand | SetHvacCommand


@dataclass(frozen=True)
class DecodedAction:
    """Internal decoded result; it does not represent command execution."""

    raw_action: tuple[int, ...]
    requested_state: RequestedState
    commands: list[Command]


@dataclass(frozen=True)
class _CurrentRoomControls:
    light_on: bool
    hvac_mode: HvacMode
    target_c: float | None


def decode_action(
    raw_action: object,
    current_state: object,
) -> DecodedAction:
    """Decode one action-space-v1 action against a current house-state-v1 state.

    The returned ``requested_state`` and ``commands`` are recommendations only.
    No backend validation, simulator call, or state transition occurs here.
    """
    action_values = _validate_action(raw_action)
    current_controls = _read_current_controls(current_state)
    requested_rooms: dict[RoomId, RequestedRoomState] = {}
    commands: list[Command] = []

    for room_index, room in enumerate(ROOMS):
        action_offset = room_index * 3
        light_on = bool(action_values[action_offset])
        hvac_mode = HVAC_MODES[action_values[action_offset + 1]]
        setpoint_index = action_values[action_offset + 2]
        if hvac_mode == "off":
            requested_room: RequestedRoomState = {
                "lightOn": light_on,
                "hvacMode": "off",
            }
            target_c = None
        else:
            target_c = SETPOINT_MIN_C + SETPOINT_INCREMENT_C * setpoint_index
            requested_room = {
                "lightOn": light_on,
                "hvacMode": hvac_mode,
                "targetC": target_c,
            }
        requested_rooms[room] = requested_room

        current = current_controls[room]
        if light_on != current.light_on:
            commands.append(
                {"type": "set_light", "room": room, "on": light_on}
            )

        hvac_changed = hvac_mode != current.hvac_mode
        if hvac_mode != "off" and target_c != current.target_c:
            hvac_changed = True
        if hvac_changed:
            if hvac_mode == "off":
                command: SetHvacCommand = {
                    "type": "set_hvac",
                    "room": room,
                    "mode": "off",
                }
            else:
                command = {
                    "type": "set_hvac",
                    "room": room,
                    "mode": hvac_mode,
                    "targetC": target_c,
                }
            commands.append(command)

    return DecodedAction(
        raw_action=action_values,
        requested_state={
            "living": requested_rooms["living"],
            "bedroom": requested_rooms["bedroom"],
        },
        commands=commands,
    )


def _validate_action(raw_action: object) -> tuple[int, ...]:
    if isinstance(raw_action, np.ndarray):
        if raw_action.ndim != 1:
            raise ValueError("Action must be a one-dimensional six-component vector")
        values = cast(list[object], raw_action.tolist())
    elif isinstance(raw_action, Sequence) and not isinstance(
        raw_action, (str, bytes, bytearray)
    ):
        values = list(cast(Sequence[object], raw_action))
    else:
        raise ValueError("Action must be a six-component sequence")

    if len(values) != len(ACTION_NVECS):
        raise ValueError(
            f"Action must contain exactly {len(ACTION_NVECS)} components"
        )

    validated: list[int] = []
    for index, (value, cardinality) in enumerate(zip(values, ACTION_NVECS)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
            raise ValueError(f"Action component {index} must be an integer")
        integer_value = int(value)
        if not 0 <= integer_value < cardinality:
            raise ValueError(
                f"Action component {index} must be in "
                f"[0, {cardinality - 1}], received {integer_value}"
            )
        validated.append(integer_value)

    return tuple(validated)


def _read_string_mapping(value: object, path: str) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} must be a mapping")

    mapping = cast(Mapping[object, object], value)
    result: dict[str, object] = {}
    for key, item in mapping.items():
        if not isinstance(key, str):
            raise ValueError(f"{path} keys must be strings")
        result[key] = item
    return result


def _read_current_controls(
    current_state: object,
) -> dict[RoomId, _CurrentRoomControls]:
    current_state_mapping = _read_string_mapping(current_state, "Current state")
    rooms_value = _read_string_mapping(
        current_state_mapping.get("rooms"),
        "Current state rooms",
    )

    controls: dict[RoomId, _CurrentRoomControls] = {}
    for room in ROOMS:
        room_value = rooms_value.get(room)
        room_mapping = _read_string_mapping(
            room_value,
            f"Current state rooms.{room}",
        )

        light_on = room_mapping.get("lightOn")
        if not isinstance(light_on, bool):
            raise ValueError(f"Current state rooms.{room}.lightOn must be boolean")

        hvac_value = _read_string_mapping(
            room_mapping.get("hvac"),
            f"Current state rooms.{room}.hvac",
        )
        hvac_mode_value = hvac_value.get("mode")
        if not isinstance(hvac_mode_value, str):
            raise ValueError(
                f"Current state rooms.{room}.hvac.mode must be one of {HVAC_MODES}"
            )
        hvac_mode = HVAC_MODE_BY_NAME.get(hvac_mode_value)
        if hvac_mode is None:
            raise ValueError(
                f"Current state rooms.{room}.hvac.mode must be one of {HVAC_MODES}"
            )

        target_value = hvac_value.get("targetC")
        if hvac_mode == "off":
            target_c = None
        else:
            if isinstance(target_value, bool) or not isinstance(target_value, Real):
                raise ValueError(
                    f"Current state rooms.{room}.hvac.targetC must be finite "
                    "when HVAC is active"
                )
            try:
                target_c = float(target_value)
            except OverflowError as exc:
                raise ValueError(
                    f"Current state rooms.{room}.hvac.targetC must be finite "
                    "when HVAC is active"
                ) from exc
            if not math.isfinite(target_c):
                raise ValueError(
                    f"Current state rooms.{room}.hvac.targetC must be finite "
                    "when HVAC is active"
                )

        controls[room] = _CurrentRoomControls(
            light_on=light_on,
            hvac_mode=hvac_mode,
            target_c=target_c,
        )

    return controls
