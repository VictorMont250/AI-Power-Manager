"""SmartHomeEnv reward callback adapters."""

from collections.abc import Callable, Mapping
from typing import Any

from Backend.simulator.measurements import RewardIntervalMeasurements

from rl_agent.reward.raw_components import (
    HvacRunningTransition,
    HvacUnitTransitions,
    RawRewardIntervalInputs,
    RoomInterval,
    RoomIntervalMeasurement,
)


RewardInputBuilder = Callable[[Any, Any, Any], RawRewardIntervalInputs]


class MissingRewardMeasurementsError(RuntimeError):
    """Raised when a simulator cannot supply the required reward-v1 inputs."""


def convert_simulator_reward_measurements(
    measurements: object,
) -> RawRewardIntervalInputs:
    """Convert authoritative simulator measurements to RL reward inputs."""

    if not isinstance(measurements, RewardIntervalMeasurements):
        raise TypeError(
            "measurements must be RewardIntervalMeasurements"
        )

    rooms = tuple(
        RoomInterval(
            room_id=room.room_id,
            measurements=tuple(
                RoomIntervalMeasurement(
                    duration_hours=measurement.duration_hours,
                    occupied=measurement.occupied,
                    asleep=measurement.asleep,
                    indoor_temperature_c=(
                        measurement.indoor_temperature_c
                    ),
                    light_on=measurement.light_on,
                )
                for measurement in room.measurements
            ),
        )
        for room in measurements.rooms
    )
    hvac_units = tuple(
        HvacUnitTransitions(
            unit_id=unit.unit_id,
            transitions=tuple(
                HvacRunningTransition(
                    timestamp=transition.timestamp,
                    was_running=transition.was_running,
                    is_running=transition.is_running,
                )
                for transition in unit.transitions
            ),
        )
        for unit in measurements.hvac_units
    )

    return RawRewardIntervalInputs(
        interval_duration_hours=measurements.interval_duration_hours,
        rooms=rooms,
        variable_electricity_cost_cad=(
            measurements.variable_electricity_cost_cad
        ),
        hvac_units=hvac_units,
    )


def simulator_reward_input_builder(
    next_state: Any,
    command: Any,
    step_result: Any,
) -> RawRewardIntervalInputs:
    """Build diagnostic reward inputs from a simulator step result."""

    del next_state, command
    if isinstance(step_result, tuple):
        if len(step_result) != 5:
            raise TypeError(
                "Simulator step tuple must contain exactly 5 values"
            )
        info = step_result[4]
    elif isinstance(step_result, Mapping):
        info = step_result.get("info")
    else:
        raise TypeError(
            "Simulator step result must be a five-result tuple or mapping"
        )
    if not isinstance(info, Mapping):
        raise MissingRewardMeasurementsError(
            "Simulator step result must contain an info mapping"
        )
    if "reward_measurements" not in info:
        raise MissingRewardMeasurementsError(
            "Simulator step info does not contain reward_measurements"
        )

    return convert_simulator_reward_measurements(
        info["reward_measurements"]
    )


def mock_reward_input_builder(
    next_state: Any,
    command: Any,
    step_result: Any,
) -> RawRewardIntervalInputs:
    """Fail explicitly because the development mock lacks reward-v1 inputs."""

    del next_state, command, step_result
    raise MissingRewardMeasurementsError(
        "The development mock cannot supply reward-v1 interval measurements: "
        "sleep/activity state, interval-level room segments, authoritative "
        "variable electricity cost, or HVAC running transition history"
    )
