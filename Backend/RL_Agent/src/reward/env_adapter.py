"""SmartHomeEnv reward callback adapters."""

from collections.abc import Callable
from typing import Any

from src.reward.raw_components import (
    RawRewardIntervalInputs,
    calculate_raw_reward_components,
)
from src.reward.reward import calculate_reward


RewardInputBuilder = Callable[[Any, Any, Any], RawRewardIntervalInputs]
RewardCalculator = Callable[[Any, Any, Any], float]


class MissingRewardMeasurementsError(RuntimeError):
    """Raised when a simulator cannot supply the required reward-v1 inputs."""


def create_reward_calculator(
    input_builder: RewardInputBuilder,
) -> RewardCalculator:
    """Create a SmartHomeEnv callback from an explicit interval-input builder."""

    def calculate(next_state: Any, command: Any, step_result: Any) -> float:
        inputs = input_builder(next_state, command, step_result)
        if not isinstance(inputs, RawRewardIntervalInputs):
            raise TypeError(
                "Reward input builder must return RawRewardIntervalInputs"
            )
        raw_components = calculate_raw_reward_components(inputs)
        return calculate_reward(raw_components).reward

    return calculate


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
