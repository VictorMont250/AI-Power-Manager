"""Deterministic development mock; this is not the authoritative simulator.

The provisional ``step`` input is the RL decoder's ``DecodedAction``. The mock
applies only its changed-control commands and returns a candidate
``house-state-v1`` mapping plus Gymnasium-style lifecycle fields.

Provisional assumptions:
- The MVP example state shape is used. UTC timestamps and a 60-minute step are
  the configurable defaults; reset options are unsupported.
- Reset samples the start hour, indoor temperature (18-24 C), outdoor
  temperature (-5-25 C), electricity price (0.05-0.5 CAD/kWh), room occupancy,
  light states, HVAC modes, and setpoints from the seeded generator. Setpoints
  use the internal 16-28 C, 0.5 C action grid.
- Each step independently samples current room occupancy (living: 0.6,
  bedroom: 0.35); ``anyoneHome`` is derived from those current room values.
- Passive temperature drift is 0.02 of the outdoor/indoor difference per
  hour, occupancy adds 0.02 C per hour, and active HVAC approaches its target
  at up to 0.8 C per hour. ``auto`` uses a 0.25 C deadband.
- An ``off`` command retains the last numeric state target because the current
  observation mapper requires a numeric target even when HVAC is off.
- No energy, cost, comfort, safety, reward, or authoritative occupancy
  schedule is modeled. ``terminated`` is always false; episodes truncate at
  the configured step limit.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from datetime import datetime, timedelta
import math
from numbers import Integral, Real
from typing import Any, cast
from zoneinfo import ZoneInfo

import numpy as np

from rl_agent.decode.action_decoder import DecodedAction, HVAC_MODES


_ROOMS = ("living", "bedroom")
_SETPOINT_MIN_C = 16.0
_SETPOINT_MAX_C = 28.0
_SETPOINT_INCREMENT_C = 0.5
_BASE_TIMESTAMP = datetime(2026, 1, 15, tzinfo=ZoneInfo("UTC"))


class MockSimulator:
    """Seedable, replaceable ``AuthoritativeSimulator`` development double."""

    def __init__(
        self,
        *,
        seed: int | None = 0,
        time_step_minutes: int = 60,
        max_episode_steps: int = 168,
        time_zone: str = "UTC",
    ) -> None:
        self._validate_seed(seed)
        self._validate_positive_integer(time_step_minutes, "time_step_minutes")
        self._validate_positive_integer(max_episode_steps, "max_episode_steps")

        self.time_step_minutes = int(time_step_minutes)
        self.max_episode_steps = int(max_episode_steps)
        self.time_zone = time_zone
        self._zone = ZoneInfo(time_zone)
        self._rng = np.random.default_rng(seed)
        self._active_seed = seed
        self._state: dict[str, Any] | None = None
        self._episode_step = 0
        self._done = True

    def reset(
        self,
        *,
        seed: int | None = None,
        options: object | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        self._validate_seed(seed)
        if options is not None and not isinstance(options, Mapping):
            raise TypeError("Mock simulator reset options must be a mapping")
        if options:
            unknown_options = set(options) - {"max_episode_steps"}
            if unknown_options:
                raise ValueError(
                    "The provisional mock only supports max_episode_steps"
                )
            horizon = options["max_episode_steps"]
            self._validate_positive_integer(
                horizon,
                "max_episode_steps",
            )
            self.max_episode_steps = int(horizon)

        if seed is not None:
            self._rng = np.random.default_rng(int(seed))
            self._active_seed = int(seed)

        self._episode_step = 0
        self._done = False
        self._state = self._create_initial_state()
        info: dict[str, Any] = {
            "provisional_mock": True,
            "seed": self._active_seed,
            "episode_step": self._episode_step,
        }
        return deepcopy(self._state), info

    def step(self, command: Any) -> dict[str, Any]:
        """Apply a decoded request and return state/termination information.

        This intentionally provisional interface is ``step(DecodedAction)``;
        it is not a public backend command contract.
        """
        if self._state is None:
            raise RuntimeError("Call reset before stepping the mock simulator")
        if self._done:
            raise RuntimeError("Episode is complete; reset before stepping again")
        if not isinstance(command, DecodedAction):
            raise TypeError("Mock simulator step requires a DecodedAction")

        decoded_request = command
        commands = self._validate_commands(decoded_request)
        next_state = deepcopy(self._state)
        self._apply_commands(next_state, commands)
        self._advance_state(next_state)

        self._episode_step += 1
        truncated = self._episode_step >= self.max_episode_steps
        self._done = truncated
        self._state = next_state

        info: dict[str, Any] = {
            "provisional_mock": True,
            "episode_step": self._episode_step,
            "applied_commands": deepcopy(commands),
            "requested_state": deepcopy(decoded_request.requested_state),
            "raw_action": tuple(decoded_request.raw_action),
        }
        return {
            "state": deepcopy(next_state),
            "terminated": False,
            "truncated": truncated,
            "info": info,
        }

    def close(self) -> None:
        """The in-memory mock has no external resources to close."""

    def _create_initial_state(self) -> dict[str, Any]:
        start_hour = int(self._rng.integers(0, 24))
        outdoor_temperature = float(self._rng.uniform(-5.0, 25.0))
        electricity_price = float(self._rng.uniform(0.05, 0.5))
        rooms: dict[str, dict[str, Any]] = {}

        for room_name in _ROOMS:
            indoor_temperature = float(self._rng.uniform(18.0, 24.0))
            mode = str(self._rng.choice(HVAC_MODES))
            target = _SETPOINT_MIN_C + _SETPOINT_INCREMENT_C * int(
                self._rng.integers(0, 25)
            )
            rooms[room_name] = {
                "occupied": bool(self._rng.integers(0, 2)),
                "indoorTempC": indoor_temperature,
                "lightOn": bool(self._rng.integers(0, 2)),
                "hvac": {
                    "mode": mode,
                    "targetC": target,
                    "running": self._hvac_should_run(
                        mode, indoor_temperature, target
                    ),
                },
            }

        timestamp = _BASE_TIMESTAMP.replace(hour=start_hour).astimezone(self._zone)
        anyone_home = any(room["occupied"] for room in rooms.values())
        return {
            "schemaVersion": "house-state-v1",
            "simulation": {
                "step": 0,
                "timestamp": timestamp.isoformat(),
                "timeZone": self.time_zone,
                "timeStepMinutes": self.time_step_minutes,
                "outdoorTempC": outdoor_temperature,
            },
            "electricity": {
                "pricePerKwh": electricity_price,
                "currency": "CAD",
            },
            "household": {"anyoneHome": anyone_home},
            "rooms": rooms,
        }

    @staticmethod
    def _validate_commands(
        request: DecodedAction,
    ) -> list[dict[str, Any]]:
        commands: list[dict[str, Any]] = []
        seen_controls: set[tuple[str, str]] = set()

        for raw_command in _require_command_list(request.commands):
            if not isinstance(raw_command, Mapping):
                raise ValueError("Decoded commands must be mappings")
            raw_mapping = cast(Mapping[object, object], raw_command)
            command: dict[str, Any] = {}
            for key, value in raw_mapping.items():
                if not isinstance(key, str):
                    raise ValueError("Decoded command keys must be strings")
                command[key] = value
            command_type = command.get("type")
            room = command.get("room")
            if room not in _ROOMS:
                raise ValueError("Decoded command room must be living or bedroom")

            if command_type == "set_light":
                expected_keys = {"type", "room", "on"}
                control = "light"
                if set(command) != expected_keys or not isinstance(
                    command.get("on"), bool
                ):
                    raise ValueError("Invalid decoded set_light command")
            elif command_type == "set_hvac":
                mode = command.get("mode")
                if mode not in HVAC_MODES:
                    raise ValueError("Decoded HVAC mode is invalid")
                if mode == "off":
                    expected_keys = {"type", "room", "mode"}
                else:
                    expected_keys = {"type", "room", "mode", "targetC"}
                    target = command.get("targetC")
                    if isinstance(target, bool) or not isinstance(target, Real):
                        raise ValueError(
                            "Active decoded HVAC commands require a finite targetC"
                        )
                    try:
                        target_c = float(target)
                    except OverflowError as exc:
                        raise ValueError(
                            "Active decoded HVAC commands require a finite targetC"
                        ) from exc
                    if not math.isfinite(target_c):
                        raise ValueError(
                            "Active decoded HVAC commands require a finite targetC"
                        )
                    target_steps = (
                        target_c - _SETPOINT_MIN_C
                    ) / _SETPOINT_INCREMENT_C
                    if (
                        not _SETPOINT_MIN_C <= target_c <= _SETPOINT_MAX_C
                        or not math.isclose(
                            target_steps,
                            round(target_steps),
                            rel_tol=0.0,
                            abs_tol=1e-9,
                        )
                    ):
                        raise ValueError(
                            "Decoded HVAC targetC must be on the provisional "
                            "16-28 C, 0.5 C grid"
                        )
                if set(command) != expected_keys:
                    raise ValueError("Invalid decoded set_hvac command")
                control = "hvac"
            else:
                raise ValueError("Decoded command type must be set_light or set_hvac")

            control_key = (str(room), control)
            if control_key in seen_controls:
                raise ValueError("Decoded request contains duplicate control commands")
            seen_controls.add(control_key)
            commands.append(dict(command))

        return commands

    @staticmethod
    def _apply_commands(
        state: dict[str, Any],
        commands: list[dict[str, Any]],
    ) -> None:
        rooms = state["rooms"]
        for command in commands:
            room = rooms[command["room"]]
            if command["type"] == "set_light":
                room["lightOn"] = command["on"]
                continue

            hvac = room["hvac"]
            hvac["mode"] = command["mode"]
            if "targetC" in command:
                hvac["targetC"] = float(command["targetC"])

    def _advance_state(self, state: dict[str, Any]) -> None:
        simulation = state["simulation"]
        step_hours = self.time_step_minutes / 60.0
        simulation["step"] += 1
        timestamp = datetime.fromisoformat(simulation["timestamp"])
        simulation["timestamp"] = (
            timestamp + timedelta(minutes=self.time_step_minutes)
        ).isoformat()

        rooms = state["rooms"]
        for room_name in _ROOMS:
            room = rooms[room_name]
            occupied_probability = 0.6 if room_name == "living" else 0.35
            room["occupied"] = bool(
                self._rng.random() < occupied_probability
            )
            self._advance_room_temperature(
                room,
                float(simulation["outdoorTempC"]),
                step_hours,
            )

        state["household"]["anyoneHome"] = any(
            room["occupied"] for room in rooms.values()
        )

    @staticmethod
    def _advance_room_temperature(
        room: dict[str, Any],
        outdoor_temperature: float,
        step_hours: float,
    ) -> None:
        indoor_temperature = float(room["indoorTempC"])
        occupied = room["occupied"]
        hvac = room["hvac"]
        mode = hvac["mode"]
        target = float(hvac["targetC"])

        temperature_change = (
            0.02 * (outdoor_temperature - indoor_temperature) * step_hours
        )
        if occupied:
            temperature_change += 0.02 * step_hours

        hvac_change = 0.0
        temperature_error = target - indoor_temperature
        if mode == "heat" and temperature_error > 0.0:
            hvac_change = min(0.8 * step_hours, temperature_error)
        elif mode == "cool" and temperature_error < 0.0:
            hvac_change = -min(0.8 * step_hours, -temperature_error)
        elif mode == "auto" and temperature_error > 0.25:
            hvac_change = min(0.8 * step_hours, temperature_error)
        elif mode == "auto" and temperature_error < -0.25:
            hvac_change = -min(0.8 * step_hours, -temperature_error)

        room["indoorTempC"] = indoor_temperature + temperature_change + hvac_change
        hvac["running"] = hvac_change != 0.0

    @staticmethod
    def _hvac_should_run(mode: str, indoor_temperature: float, target: float) -> bool:
        temperature_error = target - indoor_temperature
        if mode == "heat":
            return temperature_error > 0.0
        if mode == "cool":
            return temperature_error < 0.0
        if mode == "auto":
            return abs(temperature_error) > 0.25
        return False

    @staticmethod
    def _validate_positive_integer(value: int, name: str) -> None:
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")

    @staticmethod
    def _validate_seed(seed: int | None) -> None:
        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, Integral)
        ):
            raise ValueError("seed must be an integer or None")


def _require_command_list(value: object) -> list[object]:
    if not isinstance(value, list):
        raise ValueError("Decoded request commands must be a list")
    return cast(list[object], value)
