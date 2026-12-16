import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from rl_agent.env import SmartHomeEnv
from rl_agent.env.config import EnvironmentConfig, load_environment_config


class FakeSimulator:
    def __init__(
        self,
        reset_state=None,
        step_state=None,
        terminated=False,
        truncated=False,
        reset_info=None,
        step_info=None,
        reward=1.25,
    ) -> None:
        self.reset_calls = []
        self.step_calls = []
        self.reset_state = reset_state
        self.step_state = step_state
        self.terminated = terminated
        self.truncated = truncated
        self.reset_info = reset_info or {}
        self.step_info = step_info or {}
        self.reward = reward

    def reset(self, *, seed=None, options=None):
        self.reset_calls.append((seed, options))
        info = {"seed": seed, **self.reset_info}
        if self.reset_state is not None:
            return np.asarray(self.reset_state, dtype=np.float32), info
        return np.array([20.0], dtype=np.float32), info

    def step(self, command):
        self.step_calls.append(command)
        if self.step_state is not None:
            return (
                np.asarray(self.step_state, dtype=np.float32),
                self.reward,
                self.terminated,
                self.truncated,
                {"command": command, **self.step_info},
            )
        return (
            np.array([21.0], dtype=np.float32),
            self.reward,
            self.terminated,
            self.truncated,
            {"command": command, **self.step_info},
        )

    def close(self) -> None:
        pass


def test_load_default_environment_config() -> None:
    config = load_environment_config()

    assert config.name == "SmartHomeEnv"
    assert config.observation_size == 1
    assert config.step_duration_minutes == 60
    assert config.max_episode_steps == 168
    assert config.action_space_type == "MultiDiscrete"
    assert config.action_nvec == (2, 4, 25, 2, 4, 25)
    assert config.action_size is None


def test_default_environment_uses_action_space_v1() -> None:
    env = SmartHomeEnv()

    assert isinstance(env.action_space, gym.spaces.MultiDiscrete)
    np.testing.assert_array_equal(env.action_space.nvec, [2, 4, 25, 2, 4, 25])


def test_multidiscrete_config_rejects_invalid_dimensions() -> None:
    data = {
        "environment": {
            "name": "SmartHomeEnv",
            "version": "test",
            "observation_schema_version": "test-observation",
            "action_schema_version": "action-space-v1",
            "reward_schema_version": "test-reward",
            "max_episode_steps": 1,
        },
        "observation": {"size": 1},
        "action": {"type": "MultiDiscrete", "nvec": [2, 0]},
    }

    with pytest.raises(ValueError, match="action.nvec values must be positive"):
        EnvironmentConfig.from_mapping(data)


def test_config_rejects_invalid_limits() -> None:
    data = {
        "environment": {
            "name": "SmartHomeEnv",
            "version": "test",
            "observation_schema_version": "test-observation",
            "action_schema_version": "test-action",
            "reward_schema_version": "test-reward",
            "max_episode_steps": 0,
        },
        "observation": {"size": 1},
        "action": {"size": 1},
    }

    with pytest.raises(ValueError, match="max_episode_steps"):
        EnvironmentConfig.from_mapping(data)


def test_config_rejects_nonpositive_simulation_step_duration() -> None:
    data = {
        "environment": {
            "name": "SmartHomeEnv",
            "version": "test",
            "observation_schema_version": "test-observation",
            "action_schema_version": "test-action",
            "reward_schema_version": "test-reward",
            "step_duration_minutes": 0,
            "max_episode_steps": 168,
        },
        "observation": {"size": 1},
        "action": {"size": 1},
    }

    with pytest.raises(ValueError, match="step_duration_minutes"):
        EnvironmentConfig.from_mapping(data)


def test_reset_and_step_lifecycle_with_authoritative_simulator_interface() -> None:
    simulator = FakeSimulator()
    env = SmartHomeEnv(simulator=simulator)

    observation, info = env.reset(seed=42, options={"scenario": "test"})
    assert observation.shape == (1,)
    assert observation[0] == pytest.approx(20.0)
    assert info["seed"] == 42
    assert simulator.reset_calls == [
        (
            42,
            {
                "scenario": "test",
                "max_episode_steps": 168,
            },
        )
    ]

    action = env.action_space.sample()
    next_observation, reward, terminated, truncated, step_info = env.step(action)
    assert next_observation.shape == (1,)
    assert next_observation[0] == pytest.approx(21.0)
    assert reward == 1.25
    assert terminated is False
    assert truncated is False
    np.testing.assert_array_equal(step_info["raw_action"], action)
    np.testing.assert_array_equal(step_info["translated_command"], action)
    np.testing.assert_array_equal(simulator.step_calls[0], action)

    env.close()


def test_reset_requires_simulator() -> None:
    env = SmartHomeEnv()

    with pytest.raises(RuntimeError, match="simulator instance"):
        env.reset()


def test_gymnasium_checker_with_fake_simulator() -> None:
    env = SmartHomeEnv(simulator=FakeSimulator())

    check_env(env, skip_render_check=True)


def test_dictionary_config_and_extension_interfaces() -> None:
    config = {
        "environment": {
            "name": "SmartHomeEnv",
            "version": "test",
            "observation_schema_version": "test-observation",
            "action_schema_version": "test-action",
            "reward_schema_version": "test-reward",
            "max_episode_steps": 5,
        },
        "observation": {"size": 2},
        "action": {"size": 3},
    }
    env = SmartHomeEnv(
        config=config,
        simulator=FakeSimulator(reset_state=[20.0, 21.0], step_state=[21.0, 22.0]),
        observation_builder=lambda state: np.asarray(state, dtype=np.float32),
        action_translator=lambda action, state: {"raw_action": action},
    )

    observation, _ = env.reset(seed=7)
    assert observation.shape == (2,)
    next_observation, reward, terminated, truncated, info = env.step(2)

    assert next_observation.shape == (2,)
    assert reward == 1.25
    assert terminated is False
    assert truncated is False
    assert info["translated_command"] == {"raw_action": 2}


def test_sampled_and_invalid_actions() -> None:
    simulator = FakeSimulator()
    env = SmartHomeEnv(simulator=simulator)
    env.reset(seed=9)

    sampled_action = env.action_space.sample()
    _, _, _, _, info = env.step(sampled_action)
    np.testing.assert_array_equal(simulator.step_calls[0], sampled_action)
    np.testing.assert_array_equal(info["raw_action"], sampled_action)

    with pytest.raises(ValueError, match="outside the temporary Gymnasium action"):
        env.step(1)
    assert len(simulator.step_calls) == 1


def test_observation_shape_dtype_finiteness_and_bounds() -> None:
    env = SmartHomeEnv(simulator=FakeSimulator())
    valid_observation, _ = env.reset()
    assert valid_observation.dtype == np.float32
    assert env.observation_space.contains(valid_observation)

    wrong_shape_env = SmartHomeEnv(
        simulator=FakeSimulator(reset_state=[1.0, 2.0])
    )
    with pytest.raises(ValueError, match="Observation shape"):
        wrong_shape_env.reset()

    non_finite_env = SmartHomeEnv(
        simulator=FakeSimulator(reset_state=[np.inf])
    )
    with pytest.raises(ValueError, match="finite"):
        non_finite_env.reset()

    out_of_bounds_env = SmartHomeEnv(
        simulator=FakeSimulator(reset_state=[1_000_001.0])
    )
    with pytest.raises(ValueError, match="outside the declared observation space"):
        out_of_bounds_env.reset()


def test_simulator_termination_and_episode_horizon() -> None:
    simulator_terminated = SmartHomeEnv(
        simulator=FakeSimulator(terminated=True)
    )
    simulator_terminated.reset()
    _, _, terminated, truncated, _ = simulator_terminated.step(
        simulator_terminated.action_space.sample()
    )
    assert terminated is True
    assert truncated is False

    horizon_env = SmartHomeEnv(
        config={
            "environment": {
                "name": "SmartHomeEnv",
                "version": "test",
                "observation_schema_version": "test-observation",
                "action_schema_version": "test-action",
                "reward_schema_version": "test-reward",
                "max_episode_steps": 2,
            },
            "observation": {"size": 1},
            "action": {"size": 1},
        },
        simulator=FakeSimulator(truncated=True),
    )
    horizon_env.reset(seed=1)
    assert horizon_env.step(0)[3] is True
    assert horizon_env.simulator.reset_calls[0][1]["max_episode_steps"] == 2


def test_seeded_resets_are_forwarded_and_repeatable_with_fake() -> None:
    simulator = FakeSimulator()
    env = SmartHomeEnv(simulator=simulator)

    observation_a, _ = env.reset(seed=123)
    observation_b, _ = env.reset(seed=123)

    np.testing.assert_array_equal(observation_a, observation_b)
    assert simulator.reset_calls == [
        (123, {"max_episode_steps": 168}),
        (123, {"max_episode_steps": 168}),
    ]


def test_observation_does_not_include_simulator_info_metadata() -> None:
    simulator = FakeSimulator(
        reset_info={"future_occupancy": [True], "evaluation_score": 99.0},
        step_info={"future_occupancy": [False], "final_bill": 123.0},
    )
    env = SmartHomeEnv(simulator=simulator)

    observation, reset_info = env.reset()
    next_observation, _, _, _, step_info = env.step(env.action_space.sample())

    np.testing.assert_array_equal(observation, np.array([20.0], dtype=np.float32))
    np.testing.assert_array_equal(
        next_observation, np.array([21.0], dtype=np.float32)
    )
    assert "future_occupancy" in reset_info
    assert "evaluation_score" in reset_info
    assert "future_occupancy" in step_info
    assert "final_bill" in step_info
