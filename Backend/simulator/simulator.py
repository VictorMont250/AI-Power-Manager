"""Main smart-home simulator."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from math import isclose, isfinite
from numbers import Real
from typing import Any

from .dynamics import (
    HVAC_DEADBAND_C,
    RoomDynamicsConfig,
    RoomThermalState,
    calculate_temperature_change,
    calculate_time_to_temperature,
    calculate_emergency_heating,
    calculate_hvac_running_with_hysteresis,
)
from .energy import (
    ElectricityTariff,
    calculate_equipment_consumption,
    calculate_variable_cost,
)
from .measurements import (
    HVACTransition,
    HVACUnitMeasurements,
    RewardIntervalMeasurements,
    RoomIntervalMeasurements,
    RoomMeasurement,
)
from .schedules import HouseholdSchedule, RoomActivity
from .state import HVACMode, HVACState, HouseState, RoomState
from .reward import REWARD_VERSION, calculate_reward_v1

SETPOINT_MIN_C = 16.0
SETPOINT_MAX_C = 28.0
SETPOINT_INCREMENT_C = 0.5


@dataclass(frozen=True)
class _RoomCommand:
    light_on: bool | None = None
    hvac_mode: HVACMode | None = None
    target_temperature_c: float | None = None
    target_provided: bool = False


class SmartHomeSimulator:
    """Coordinates deterministic household state transitions."""

    def __init__(
        self,
        room_configs: dict[str, RoomDynamicsConfig],
        schedule: HouseholdSchedule,
        tariff: ElectricityTariff,
        initial_timestamp: datetime,
        initial_outdoor_temperature_c: float = 5.0,
        step_duration_minutes: int = 60,
        hvac_power_watts: float = 2000.0,
        lighting_power_watts: float = 10.0,
        initial_room_temperature_c: float = 20.0,
        initial_hvac_target_temperature_c: float = 20.0,
        max_episode_steps: int = 168,
    ) -> None:
        if not isinstance(room_configs, dict) or not room_configs:
            raise ValueError("At least one room configuration is required")
        if not isinstance(schedule, HouseholdSchedule):
            raise TypeError("schedule must be HouseholdSchedule")
        if not isinstance(tariff, ElectricityTariff):
            raise TypeError("tariff must be ElectricityTariff")
        if not isinstance(initial_timestamp, datetime):
            raise TypeError("initial_timestamp must be a datetime")
        if (
            initial_timestamp.tzinfo is None
            or initial_timestamp.utcoffset() is None
        ):
            raise ValueError("initial_timestamp must be timezone-aware")
        if (
            isinstance(step_duration_minutes, bool)
            or not isinstance(step_duration_minutes, int)
            or step_duration_minutes <= 0
        ):
            raise ValueError("step_duration_minutes must be a positive integer")
        for name, value in (
            ("initial_outdoor_temperature_c", initial_outdoor_temperature_c),
            ("hvac_power_watts", hvac_power_watts),
            ("lighting_power_watts", lighting_power_watts),
            ("initial_room_temperature_c", initial_room_temperature_c),
            (
                "initial_hvac_target_temperature_c",
                initial_hvac_target_temperature_c,
            ),
        ):
            _validate_finite_number(value, name)
        if hvac_power_watts < 0 or lighting_power_watts < 0:
            raise ValueError("Equipment power cannot be negative")
        if (
            isinstance(max_episode_steps, bool)
            or not isinstance(max_episode_steps, int)
            or max_episode_steps <= 0
        ):
            raise ValueError(
                "max_episode_steps must be a positive integer"
            )

        for room_id, config in room_configs.items():
            if not isinstance(room_id, str) or not room_id.strip():
                raise ValueError("room config IDs cannot be empty")
            if not isinstance(config, RoomDynamicsConfig):
                raise TypeError(
                    f"room_configs[{room_id!r}] must be RoomDynamicsConfig"
                )

        self.room_configs = dict(room_configs)
        self.schedule = schedule
        self.tariff = tariff
        self.initial_timestamp = initial_timestamp
        self.initial_outdoor_temperature_c = float(
            initial_outdoor_temperature_c
        )
        self.step_duration_minutes = step_duration_minutes
        self.hvac_power_watts = float(hvac_power_watts)
        self.lighting_power_watts = float(lighting_power_watts)
        self.initial_room_temperature_c = float(initial_room_temperature_c)
        self.initial_hvac_target_temperature_c = float(
            initial_hvac_target_temperature_c
        )
        self._configured_max_episode_steps = max_episode_steps
        self.max_episode_steps = max_episode_steps
        self._episode_steps = 0
        self.state: HouseState | None = None
        self.thermal_states: dict[str, RoomThermalState] = {}

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, object], dict[str, object]]:
        """Initialize the household and return house-state-v1 plus info."""

        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, int)
        ):
            raise TypeError("seed must be an integer or None")
        if options is not None and not isinstance(options, Mapping):
            raise TypeError("options must be a mapping or None")
        if options:
            unknown_options = set(options) - {"max_episode_steps"}
            if unknown_options:
                raise ValueError(
                    "Unsupported reset options: "
                    + ", ".join(sorted(unknown_options))
                )
            horizon = options["max_episode_steps"]
            if (
                isinstance(horizon, bool)
                or not isinstance(horizon, int)
                or horizon <= 0
            ):
                raise ValueError(
                    "max_episode_steps must be a positive integer"
                )
            self.max_episode_steps = horizon
        else:
            self.max_episode_steps = self._configured_max_episode_steps
        self._episode_steps = 0

        self.schedule = HouseholdSchedule(self.schedule.config, seed=seed)
        rooms: dict[str, RoomState] = {}
        thermal_states: dict[str, RoomThermalState] = {}

        for room_id in self.room_configs:
            activity = self.schedule.get_room_activity(
                room_id,
                self.initial_timestamp,
            )
            rooms[room_id] = RoomState(
                room_id=room_id,
                indoor_temperature_c=self.initial_room_temperature_c,
                light_on=False,
                occupied=activity.occupied,
                asleep=activity.asleep,
                hvac=HVACState(
                    unit_id=f"{room_id}_hvac",
                    last_target_temperature_c=(
                        self.initial_hvac_target_temperature_c
                    ),
                ),
            )
            thermal_states[room_id] = RoomThermalState(
                indoor_temperature_c=self.initial_room_temperature_c
            )

        self.thermal_states = thermal_states
        self.state = HouseState(
            timestamp=self.initial_timestamp,
            outdoor_temperature_c=self.initial_outdoor_temperature_c,
            rooms=rooms,
            electricity_price_cad_per_kwh=(
                self.tariff.rate_cad_per_kwh
            ),
            time_step_minutes=self.step_duration_minutes,
            time_zone=self.schedule.config.time_zone,
            step=0,
        )
        return (
            self.state.to_house_state_v1(),
            {
                "seed": seed,
                "profile": self.schedule.config.profile,
                "time_zone": self.schedule.config.time_zone,
            },
        )

    def step(
        self,
        commands: object,
    ) -> tuple[dict[str, object], float, bool, bool, dict[str, object]]:
        """Advance one interval atomically and return the authoritative result."""

        if self.state is None:
            raise RuntimeError("Call reset() before step")

        planned_commands = self._normalize_commands(commands)
        current_state = self.state
        duration_hours = self.step_duration_minutes / 60.0
        next_timestamp = current_state.timestamp + timedelta(
            minutes=self.step_duration_minutes
        )

        updated_rooms: dict[str, RoomState] = {}
        updated_thermal_states: dict[str, RoomThermalState] = {}
        room_measurements: list[RoomIntervalMeasurements] = []
        hvac_measurements: list[HVACUnitMeasurements] = []
        interval_energy_kwh = 0.0
        interval_cost_cad = 0.0
        emergency_heating_kwh = 0.0
        emergency_heating_interventions: list[dict[str, object]] = []

        for room_id, current_room in current_state.rooms.items():
            room_command = planned_commands.get(room_id)
            light_on = current_room.light_on
            hvac_mode = current_room.hvac.mode
            target = current_room.hvac.target_temperature_c
            if room_command is not None:
                if room_command.light_on is not None:
                    light_on = room_command.light_on
                if room_command.hvac_mode is not None:
                    hvac_mode = room_command.hvac_mode
                    if hvac_mode == "off":
                        target = None
                    elif room_command.target_provided:
                        target = room_command.target_temperature_c
                    elif target is None:
                        raise ValueError(
                            f"{room_id}: active HVAC mode requires a target"
                        )

            previous_hvac_running = current_room.hvac.is_running
            prior_mode_matches = hvac_mode == current_room.hvac.mode
            hvac_running = calculate_hvac_running_with_hysteresis(
                mode=hvac_mode,
                indoor_temperature_c=(
                    current_room.indoor_temperature_c
                ),
                target_temperature_c=target,
                was_running=(
                    previous_hvac_running if prior_mode_matches else False
                ),
            )

            thermal_state = self.thermal_states[room_id]
            measurements: list[RoomMeasurement] = []
            hvac_transitions: list[HVACTransition] = []
            if previous_hvac_running != hvac_running:
                _append_hvac_transition(
                    hvac_transitions,
                    current_state.timestamp,
                    previous_hvac_running,
                    hvac_running,
                )
            hvac_runtime_hours = 0.0
            for segment in self.schedule.get_room_activity_segments(
                room_id,
                current_state.timestamp,
                next_timestamp,
            ):
                (
                    thermal_state,
                    hvac_running,
                    segment_measurements,
                    segment_transitions,
                    segment_runtime_hours,
                ) = _advance_controlled_segment(
                    thermal_state=thermal_state,
                    outdoor_temperature_c=current_state.outdoor_temperature_c,
                    room_config=self.room_configs[room_id],
                    hvac_mode=hvac_mode,
                    target_temperature_c=target,
                    initially_running=hvac_running,
                    segment_start=segment.start,
                    duration_hours=segment.duration_hours,
                    activity=segment.activity,
                    light_on=light_on,
                )
                measurements.extend(segment_measurements)
                for transition in segment_transitions:
                    _append_hvac_transition(
                        hvac_transitions,
                        transition.timestamp,
                        transition.was_running,
                        transition.is_running,
                    )
                hvac_runtime_hours += segment_runtime_hours

            normal_temperature = thermal_state.indoor_temperature_c
            room_emergency_kwh = 0.0
            if normal_temperature < 15.0:
                prior_running = hvac_running
                safe_temperature, room_emergency_kwh = (
                    calculate_emergency_heating(
                        indoor_temperature_c=normal_temperature,
                        config=self.room_configs[room_id],
                        electrical_power_watts=self.hvac_power_watts,
                    )
                )
                thermal_state = RoomThermalState(
                    indoor_temperature_c=safe_temperature
                )
                emergency_heating_kwh += room_emergency_kwh
                emergency_heating_interventions.append(
                    {
                        "room_id": room_id,
                        "from_temperature_c": normal_temperature,
                        "to_temperature_c": safe_temperature,
                        "energy_kwh": room_emergency_kwh,
                    }
                )
                if measurements:
                    last_measurement = measurements[-1]
                    measurements[-1] = RoomMeasurement(
                        duration_hours=last_measurement.duration_hours,
                        occupied=last_measurement.occupied,
                        asleep=last_measurement.asleep,
                        indoor_temperature_c=safe_temperature,
                        light_on=last_measurement.light_on,
                    )
                hvac_running = calculate_hvac_running_with_hysteresis(
                    mode=hvac_mode,
                    indoor_temperature_c=safe_temperature,
                    target_temperature_c=target,
                    was_running=prior_running,
                )
                if prior_running != hvac_running:
                    _append_hvac_transition(
                        hvac_transitions,
                        next_timestamp,
                        prior_running,
                        hvac_running,
                    )

            activity = self.schedule.get_room_activity(
                room_id,
                next_timestamp,
            )
            last_target = current_room.hvac.last_target_temperature_c
            if hvac_mode != "off":
                if target is None:
                    raise ValueError(
                        f"{room_id}: active HVAC mode requires a target"
                    )
                last_target = target

            updated_rooms[room_id] = RoomState(
                room_id=room_id,
                indoor_temperature_c=thermal_state.indoor_temperature_c,
                light_on=light_on,
                occupied=activity.occupied,
                asleep=activity.asleep,
                hvac=HVACState(
                    unit_id=current_room.hvac.unit_id,
                    mode=hvac_mode,
                    target_temperature_c=target,
                    is_running=hvac_running,
                    last_target_temperature_c=last_target,
                ),
            )
            updated_thermal_states[room_id] = thermal_state
            room_measurements.append(
                RoomIntervalMeasurements(
                    room_id=room_id,
                    measurements=tuple(measurements),
                )
            )

            hvac_measurements.append(
                HVACUnitMeasurements(
                    unit_id=current_room.hvac.unit_id,
                    transitions=tuple(hvac_transitions),
                )
            )

            hvac_energy = calculate_equipment_consumption(
                self.hvac_power_watts,
                hvac_runtime_hours,
            )
            lighting_energy = (
                calculate_equipment_consumption(
                    self.lighting_power_watts,
                    duration_hours,
                )
                if light_on
                else 0.0
            )
            room_energy = (
                hvac_energy + lighting_energy + room_emergency_kwh
            )
            interval_energy_kwh += room_energy
            interval_cost_cad += calculate_variable_cost(
                room_energy,
                self.tariff,
            )

        reward_measurements = RewardIntervalMeasurements(
            interval_duration_hours=duration_hours,
            rooms=tuple(room_measurements),
            variable_electricity_cost_cad=interval_cost_cad,
            hvac_units=tuple(hvac_measurements),
            emergency_heating_kwh=emergency_heating_kwh,
        )
        reward_breakdown = calculate_reward_v1(reward_measurements)
        next_state = HouseState(
            timestamp=next_timestamp,
            outdoor_temperature_c=current_state.outdoor_temperature_c,
            rooms=updated_rooms,
            electricity_price_cad_per_kwh=(
                current_state.electricity_price_cad_per_kwh
            ),
            time_step_minutes=current_state.time_step_minutes,
            time_zone=current_state.time_zone,
            step=current_state.step + 1,
        )

        self._episode_steps += 1
        truncated = (
            self.max_episode_steps is not None
            and self._episode_steps >= self.max_episode_steps
        )
        self.state = next_state
        self.thermal_states = updated_thermal_states
        return (
            next_state.to_house_state_v1(),
            reward_breakdown.reward,
            False,
            truncated,
            {
                "interval_duration_hours": duration_hours,
                "energy_kwh": interval_energy_kwh,
                "variable_electricity_cost_cad": interval_cost_cad,
                "reward_version": REWARD_VERSION,
                "reward_measurements": reward_measurements,
                "reward_components": reward_breakdown.to_info(),
                "emergency_heating_kwh": emergency_heating_kwh,
                "emergency_heating_interventions": (
                    emergency_heating_interventions
                ),
            },
        )

    def get_state(self) -> HouseState:
        """Return the current internal household state."""

        if self.state is None:
            raise RuntimeError("Call reset() before requesting state")
        return self.state

    def get_house_state_v1(self) -> dict[str, object]:
        """Return a fresh house-state-v1 mapping."""

        return self.get_state().to_house_state_v1()

    def _normalize_commands(
        self,
        commands: object,
    ) -> dict[str, _RoomCommand]:
        raw_commands = getattr(commands, "commands", None)
        if raw_commands is not None:
            return self._parse_public_commands(raw_commands)

        if isinstance(commands, Mapping) and "commands" in commands:
            return self._parse_public_commands(commands["commands"])

        if isinstance(commands, (list, tuple)):
            return self._parse_public_commands(commands)

        if isinstance(commands, Mapping):
            return self._parse_legacy_commands(commands)

        raise TypeError(
            "commands must be a public command list, DecodedAction, "
            "or legacy room-command mapping"
        )

    def _parse_public_commands(
        self,
        raw_commands: object,
    ) -> dict[str, _RoomCommand]:
        if not isinstance(raw_commands, (list, tuple)):
            raise TypeError("public commands must be a list or tuple")

        parsed: dict[str, _RoomCommand] = {}
        seen_controls: set[tuple[str, str]] = set()
        for index, command in enumerate(raw_commands):
            if not isinstance(command, Mapping):
                raise TypeError(f"commands[{index}] must be a mapping")
            command_type = command.get("type")
            room_id = command.get("room")
            if not isinstance(room_id, str):
                raise TypeError(f"commands[{index}].room must be a string")
            if room_id not in self.room_configs:
                raise ValueError(f"Unknown room: {room_id}")

            current = parsed.get(str(room_id), _RoomCommand())
            if command_type == "set_light":
                if set(command) != {"type", "room", "on"}:
                    raise ValueError("Invalid set_light command fields")
                on = command.get("on")
                if not isinstance(on, bool):
                    raise TypeError("set_light.on must be boolean")
                control = "light"
                parsed[str(room_id)] = _RoomCommand(
                    light_on=on,
                    hvac_mode=current.hvac_mode,
                    target_temperature_c=current.target_temperature_c,
                    target_provided=current.target_provided,
                )
            elif command_type == "set_hvac":
                mode = command.get("mode")
                if mode not in ("off", "heat", "cool", "auto"):
                    raise ValueError(f"Invalid HVAC mode: {mode}")
                if mode == "off":
                    if set(command) != {"type", "room", "mode"}:
                        raise ValueError(
                            "off HVAC command must omit targetC"
                        )
                    target = None
                    target_provided = False
                else:
                    if set(command) != {
                        "type",
                        "room",
                        "mode",
                        "targetC",
                    }:
                        raise ValueError(
                            "Active HVAC command requires targetC"
                        )
                    target = _validate_finite_number(
                        command.get("targetC"),
                        "targetC",
                    )
                    if not SETPOINT_MIN_C <= target <= SETPOINT_MAX_C:
                        raise ValueError(
                            "targetC must be between 16 and 28 °C"
                        )
                    setpoint_index = (
                        target - SETPOINT_MIN_C
                    ) / SETPOINT_INCREMENT_C
                    if not isclose(
                        setpoint_index,
                        round(setpoint_index),
                        abs_tol=1e-9,
                    ):
                        raise ValueError(
                            "targetC must use 0.5 °C increments"
                        )
                    target_provided = True
                control = "hvac"
                parsed[str(room_id)] = _RoomCommand(
                    light_on=current.light_on,
                    hvac_mode=mode,
                    target_temperature_c=target,
                    target_provided=target_provided,
                )
            else:
                raise ValueError(f"Unsupported command type: {command_type}")

            control_key = (str(room_id), control)
            if control_key in seen_controls:
                raise ValueError(
                    f"Duplicate command for room/control: {control_key}"
                )
            seen_controls.add(control_key)

        return parsed

    def _parse_legacy_commands(
        self,
        commands: Mapping[object, object],
    ) -> dict[str, _RoomCommand]:
        parsed: dict[str, _RoomCommand] = {}
        for room_id, raw_command in commands.items():
            if not isinstance(room_id, str):
                raise TypeError("legacy room IDs must be strings")
            if room_id not in self.room_configs:
                raise ValueError(f"Unknown room: {room_id}")
            if not isinstance(raw_command, Mapping):
                raise TypeError(f"{room_id}: command must be a mapping")
            allowed = {
                "light_on",
                "hvac_mode",
                "target_temperature_c",
            }
            if set(raw_command) - allowed:
                raise ValueError(f"{room_id}: unsupported command fields")

            light_on = raw_command.get("light_on")
            if light_on is not None and not isinstance(light_on, bool):
                raise TypeError(f"{room_id}: light_on must be boolean")

            mode = raw_command.get("hvac_mode")
            if mode is not None and mode not in (
                "off",
                "heat",
                "cool",
                "auto",
            ):
                raise ValueError(f"{room_id}: invalid HVAC mode")

            target_value = raw_command.get("target_temperature_c")
            target_provided = "target_temperature_c" in raw_command
            if target_value is not None:
                target_value = _validate_finite_number(
                    target_value,
                    f"{room_id}: target_temperature_c",
                )
            if mode == "off" and target_provided:
                raise ValueError(
                    f"{room_id}: off mode cannot provide a target"
                )

            parsed[str(room_id)] = _RoomCommand(
                light_on=light_on,
                hvac_mode=mode,
                target_temperature_c=target_value,
                target_provided=target_provided,
            )
        return parsed


def _validate_finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be numeric")
    result = float(value)
    if not isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _advance_controlled_segment(
    *,
    thermal_state: RoomThermalState,
    outdoor_temperature_c: float,
    room_config: RoomDynamicsConfig,
    hvac_mode: HVACMode,
    target_temperature_c: float | None,
    initially_running: bool,
    segment_start: datetime,
    duration_hours: float,
    activity: RoomActivity,
    light_on: bool,
) -> tuple[
    RoomThermalState,
    bool,
    list[RoomMeasurement],
    list[HVACTransition],
    float,
]:
    """Integrate one schedule-constant interval and its thermostat cycles."""

    current_temperature = thermal_state.indoor_temperature_c
    hvac_running = initially_running
    elapsed_hours = 0.0
    remaining_hours = duration_hours
    runtime_hours = 0.0
    measurements: list[RoomMeasurement] = []
    transitions: list[HVACTransition] = []

    while remaining_hours > 1e-12:
        end_temperature = calculate_temperature_change(
            indoor_temperature_c=current_temperature,
            outdoor_temperature_c=outdoor_temperature_c,
            config=room_config,
            hvac_mode=hvac_mode,
            hvac_running=hvac_running,
            duration_hours=remaining_hours,
            target_temperature_c=target_temperature_c,
        )
        threshold = _hvac_switch_threshold(
            hvac_mode=hvac_mode,
            target_temperature_c=target_temperature_c,
            hvac_running=hvac_running,
            start_temperature_c=current_temperature,
            end_temperature_c=end_temperature,
        )
        crossing_hours = None
        if threshold is not None:
            crossing_hours = calculate_time_to_temperature(
                indoor_temperature_c=current_temperature,
                outdoor_temperature_c=outdoor_temperature_c,
                config=room_config,
                hvac_mode=hvac_mode,
                hvac_running=hvac_running,
                target_temperature_c=target_temperature_c,
                threshold_temperature_c=threshold,
                max_duration_hours=remaining_hours,
            )

        if crossing_hours is not None:
            if crossing_hours > 1e-12:
                threshold_temperature = calculate_temperature_change(
                    indoor_temperature_c=current_temperature,
                    outdoor_temperature_c=outdoor_temperature_c,
                    config=room_config,
                    hvac_mode=hvac_mode,
                    hvac_running=hvac_running,
                    duration_hours=crossing_hours,
                    target_temperature_c=target_temperature_c,
                )
                measurements.append(
                    RoomMeasurement(
                        duration_hours=crossing_hours,
                        occupied=activity.occupied,
                        asleep=activity.asleep,
                        indoor_temperature_c=(
                            current_temperature + threshold_temperature
                        )
                        / 2.0,
                        light_on=light_on,
                    )
                )
                if hvac_running:
                    runtime_hours += crossing_hours
                current_temperature = threshold_temperature
                elapsed_hours += crossing_hours
                remaining_hours -= crossing_hours

            _append_hvac_transition(
                transitions,
                segment_start + timedelta(hours=elapsed_hours),
                hvac_running,
                not hvac_running,
            )
            hvac_running = not hvac_running
            continue

        measurements.append(
            RoomMeasurement(
                duration_hours=remaining_hours,
                occupied=activity.occupied,
                asleep=activity.asleep,
                indoor_temperature_c=(current_temperature + end_temperature)
                / 2.0,
                light_on=light_on,
            )
        )
        if hvac_running:
            runtime_hours += remaining_hours
        current_temperature = end_temperature
        elapsed_hours += remaining_hours
        remaining_hours = 0.0

    return (
        RoomThermalState(indoor_temperature_c=current_temperature),
        hvac_running,
        measurements,
        transitions,
        runtime_hours,
    )


def _hvac_switch_threshold(
    *,
    hvac_mode: HVACMode,
    target_temperature_c: float | None,
    hvac_running: bool,
    start_temperature_c: float,
    end_temperature_c: float,
) -> float | None:
    if hvac_mode == "off" or target_temperature_c is None:
        return None
    target = target_temperature_c
    lower = target - HVAC_DEADBAND_C
    upper = target + HVAC_DEADBAND_C

    if hvac_mode == "heat":
        switch_temperature = target if hvac_running else lower
        if hvac_running and start_temperature_c < switch_temperature <= end_temperature_c:
            return switch_temperature
        if not hvac_running and start_temperature_c >= lower > end_temperature_c:
            return lower
    elif hvac_mode == "cool":
        switch_temperature = target if hvac_running else upper
        if hvac_running and start_temperature_c > switch_temperature >= end_temperature_c:
            return switch_temperature
        if not hvac_running and start_temperature_c <= upper < end_temperature_c:
            return upper
    elif hvac_mode == "auto":
        if hvac_running:
            if start_temperature_c < target and start_temperature_c < target <= end_temperature_c:
                return target
            if start_temperature_c > target and start_temperature_c > target >= end_temperature_c:
                return target
        else:
            if start_temperature_c >= lower > end_temperature_c:
                return lower
            if start_temperature_c <= upper < end_temperature_c:
                return upper
    return None


def _append_hvac_transition(
    transitions: list[HVACTransition],
    timestamp: datetime,
    was_running: bool,
    is_running: bool,
) -> None:
    if was_running == is_running:
        return
    if transitions and transitions[-1].timestamp == timestamp:
        first_state = transitions.pop().was_running
        if first_state != is_running:
            transitions.append(
                HVACTransition(
                    timestamp=timestamp,
                    was_running=first_state,
                    is_running=is_running,
                )
            )
        return
    transitions.append(
        HVACTransition(
            timestamp=timestamp,
            was_running=was_running,
            is_running=is_running,
        )
    )
