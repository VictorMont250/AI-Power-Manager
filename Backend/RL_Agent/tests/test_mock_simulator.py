from typing import Any

import numpy as np
import pytest
from gymnasium import spaces

from src.decode.action_decoder import ACTION_NVECS, HVAC_MODES, DecodedAction, decode_action
from src.env.mock_simulator import MockSimulator
from src.env.observation_mapper import CONTINUOUS_FEATURES, ObservationMapper
from src.env.smart_home_env import PROVISIONAL_NEUTRAL_REWARD, SmartHomeEnv
from src.reward import (
    MissingRewardMeasurementsError,
    create_reward_calculator,
    mock_reward_input_builder,
)


def _mapper() -> ObservationMapper:
    return ObservationMapper(
        normalization_means={name: 0.0 for name in CONTINUOUS_FEATURES},
        normalization_stds={name: 1.0 for name in CONTINUOUS_FEATURES},
    )


def _heat_action(state: dict[str, Any]):
    components: list[int] = []
    for room_name in ("living", "bedroom"):
        room = state["rooms"][room_name]
        hvac = room["hvac"]
        target_index = 24
        if hvac["mode"] == "heat" and hvac["targetC"] == 28.0:
            target_index = 23
        components.extend(
            [
                int(not room["lightOn"]),
                HVAC_MODES.index("heat"),
                target_index,
            ]
        )
    return decode_action(components, state)


def _no_op_action(state: dict[str, Any]):
    components: list[int] = []
    for room_name in ("living", "bedroom"):
        room = state["rooms"][room_name]
        hvac = room["hvac"]
        target_index = round((hvac["targetC"] - 16.0) / 0.5)
        components.extend(
            [
                int(room["lightOn"]),
                HVAC_MODES.index(hvac["mode"]),
                target_index,
            ]
        )
    return decode_action(components, state)


def test_reset_returns_mapper_compatible_two_room_state() -> None:
    simulator = MockSimulator(seed=12)

    state, info = simulator.reset()
    observation = _mapper()(state)

    assert state["schemaVersion"] == "house-state-v1"
    assert set(state["rooms"]) == {"living", "bedroom"}
    assert observation.shape == (23,)
    assert observation.dtype == np.float32
    assert np.isfinite(observation).all()
    assert info["provisional_mock"] is True
    assert info["seed"] == 12


def test_reset_and_step_are_reproducible_for_the_same_seed() -> None:
    first = MockSimulator()
    second = MockSimulator()

    first_state, _ = first.reset(seed=47)
    second_state, _ = second.reset(seed=47)
    assert first_state == second_state

    first_result = first.step(_heat_action(first_state))
    second_result = second.step(_heat_action(second_state))
    assert first_result == second_result


def test_step_applies_decoded_controls_and_advances_house_state() -> None:
    simulator = MockSimulator()
    current_state, _ = simulator.reset(seed=21)

    result = simulator.step(_heat_action(current_state))
    next_state = result["state"]

    assert result["terminated"] is False
    assert result["truncated"] is False
    assert next_state["simulation"]["step"] == 1
    assert next_state["simulation"]["timestamp"] != current_state["simulation"]["timestamp"]
    assert next_state["household"]["anyoneHome"] == any(
        room["occupied"] for room in next_state["rooms"].values()
    )
    for room_name in ("living", "bedroom"):
        previous_room = current_state["rooms"][room_name]
        next_room = next_state["rooms"][room_name]
        assert next_room["lightOn"] is not previous_room["lightOn"]
        assert next_room["hvac"]["mode"] == "heat"
        assert next_room["hvac"]["targetC"] in (27.5, 28.0)
        assert next_room["indoorTempC"] > previous_room["indoorTempC"]
        assert next_room["hvac"]["running"] is True

    assert result["info"]["raw_action"] == _heat_action(current_state).raw_action
    assert _mapper()(next_state).shape == (23,)


def test_episode_truncates_at_limit_and_requires_reset() -> None:
    simulator = MockSimulator(max_episode_steps=2)
    state, _ = simulator.reset(seed=3)

    first_result = simulator.step(_no_op_action(state))
    assert first_result["terminated"] is False
    assert first_result["truncated"] is False
    assert "reward" not in first_result

    second_result = simulator.step(_no_op_action(first_result["state"]))
    assert second_result["terminated"] is False
    assert second_result["truncated"] is True
    assert second_result["info"]["episode_step"] == 2

    with pytest.raises(RuntimeError, match="Episode is complete"):
        simulator.step(_no_op_action(second_result["state"]))

    reset_state, _ = simulator.reset(seed=3)
    assert reset_state == state
    assert simulator.step(_no_op_action(reset_state))["truncated"] is False


def test_step_rejects_non_decoded_requests() -> None:
    simulator = MockSimulator()
    simulator.reset(seed=1)

    with pytest.raises(TypeError, match="requires a DecodedAction"):
        simulator.step({"commands": []})


def test_mock_is_replaceable_through_the_gymnasium_simulator_interface() -> None:
    config: dict[str, Any] = {
        "environment": {
            "name": "SmartHomeEnv",
            "version": "mock-test",
            "observation_schema_version": "observation-v1",
            "action_schema_version": "action-space-v1",
            "reward_schema_version": "test-reward",
            "max_episode_steps": 2,
        },
        "observation": {"size": 23, "low": -1_000_000.0, "high": 1_000_000.0},
        "action": {"size": 1},
    }

    simulator = MockSimulator(max_episode_steps=2)
    env = SmartHomeEnv(
        config=config,
        simulator=simulator,
        observation_builder=_mapper(),
        action_translator=decode_action,
        action_space=spaces.MultiDiscrete(list(ACTION_NVECS)),
    )

    observation, reset_info = env.reset(seed=8)
    action = np.array([1, 1, 24, 0, 3, 0], dtype=np.int64)
    next_observation, reward, terminated, truncated, info = env.step(action)

    assert observation.shape == (23,)
    assert observation.dtype == np.float32
    assert next_observation.shape == (23,)
    assert reset_info["provisional_mock"] is True
    assert reward == PROVISIONAL_NEUTRAL_REWARD
    assert terminated is False
    assert truncated is False
    assert info["provisional_mock"] is True
    np.testing.assert_array_equal(info["raw_action"], action)
    decoded_action = info["translated_command"]
    assert isinstance(decoded_action, DecodedAction)
    assert decoded_action.raw_action == tuple(action.tolist())
    assert info["applied_commands"] == decoded_action.commands
    assert decoded_action.requested_state["living"]["hvacMode"] == "heat"

    final_observation, final_reward, terminated, truncated, final_info = env.step(
        action
    )
    assert final_observation.shape == (23,)
    assert final_reward == PROVISIONAL_NEUTRAL_REWARD
    assert terminated is False
    assert truncated is True
    assert final_info["episode_step"] == 2

    repeated_observation, repeated_reset_info = env.reset(seed=8)
    np.testing.assert_array_equal(repeated_observation, observation)
    assert repeated_reset_info["provisional_mock"] is True


def test_reward_calculator_remains_separate_from_mock_transition() -> None:
    config: dict[str, Any] = {
        "environment": {
            "name": "SmartHomeEnv",
            "version": "mock-test",
            "observation_schema_version": "observation-v1",
            "action_schema_version": "action-space-v1",
            "reward_schema_version": "test-reward",
            "max_episode_steps": 2,
        },
        "observation": {"size": 23, "low": -1_000_000.0, "high": 1_000_000.0},
        "action": {"size": 1},
    }
    reward_inputs: list[tuple[Any, Any, Any]] = []

    def calculate_reward(next_state: Any, decoded: Any, result: Any) -> float:
        reward_inputs.append((next_state, decoded, result))
        return 1.25

    env = SmartHomeEnv(
        config=config,
        simulator=MockSimulator(max_episode_steps=2),
        observation_builder=_mapper(),
        action_translator=decode_action,
        reward_calculator=calculate_reward,
        action_space=spaces.MultiDiscrete(list(ACTION_NVECS)),
    )
    env.reset(seed=9)

    _, reward, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0], dtype=np.int64))

    assert reward == 1.25
    assert len(reward_inputs) == 1
    assert "reward" not in reward_inputs[0][2]


def test_mock_reward_integration_fails_without_fabricating_inputs() -> None:
    config: dict[str, Any] = {
        "environment": {
            "name": "SmartHomeEnv",
            "version": "mock-test",
            "observation_schema_version": "observation-v1",
            "action_schema_version": "action-space-v1",
            "reward_schema_version": "reward-v1-pending",
            "max_episode_steps": 2,
        },
        "observation": {"size": 23, "low": -1_000_000.0, "high": 1_000_000.0},
        "action": {"size": 1},
    }
    env = SmartHomeEnv(
        config=config,
        simulator=MockSimulator(max_episode_steps=2),
        observation_builder=_mapper(),
        action_translator=decode_action,
        reward_calculator=create_reward_calculator(mock_reward_input_builder),
        action_space=spaces.MultiDiscrete(list(ACTION_NVECS)),
    )
    env.reset(seed=9)

    with pytest.raises(MissingRewardMeasurementsError, match="cannot supply"):
        env.step(np.array([0, 0, 0, 0, 0, 0], dtype=np.int64))
