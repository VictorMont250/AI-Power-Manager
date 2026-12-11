"""Gymnasium foundation for the Smart Home RL environment."""

from collections.abc import Callable, Mapping
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.env.config import EnvironmentConfig, load_environment_config
from src.env.simulator import AuthoritativeSimulator


ObservationBuilder = Callable[[Any], np.ndarray]
ActionTranslator = Callable[[Any, Any], Any]
RewardCalculator = Callable[[Any, Any, Any], float]
PROVISIONAL_NEUTRAL_REWARD = 0.0


class SmartHomeEnv(gym.Env[np.ndarray, Any]):
    """Gymnasium adapter around an injected simulator interface."""

    metadata = {"render_modes": ["ansi", "human"], "render_fps": 1}

    def __init__(
        self,
        config: EnvironmentConfig | Mapping[str, Any] | str | None = None,
        simulator: AuthoritativeSimulator | None = None,
        observation_builder: ObservationBuilder | None = None,
        action_translator: ActionTranslator | None = None,
        reward_calculator: RewardCalculator | None = None,
        render_mode: str | None = None,
        action_space: spaces.Space[Any] | None = None,
    ) -> None:
        super().__init__()

        if isinstance(config, EnvironmentConfig):
            self.config = config
        else:
            self.config = load_environment_config(config)

        if render_mode not in (None, "ansi", "human"):
            raise ValueError(f"Unsupported render mode: {render_mode}")

        self.render_mode = render_mode
        self.simulator = simulator
        self.observation_builder = observation_builder
        self.action_translator = action_translator
        self.reward_calculator = reward_calculator

        self.observation_space = spaces.Box(
            low=np.float32(self.config.observation_low),
            high=np.float32(self.config.observation_high),
            shape=(self.config.observation_size,),
            dtype=np.float32,
        )
        if action_space is not None:
            self.action_space = action_space
        elif self.config.action_space_type == "MultiDiscrete":
            if self.config.action_nvec is None:
                raise ValueError("MultiDiscrete configuration requires action.nvec")
            self.action_space = spaces.MultiDiscrete(list(self.config.action_nvec))
        else:
            if self.config.action_size is None:
                raise ValueError("Discrete configuration requires action.size")
            self.action_space = spaces.Discrete(self.config.action_size)

        self._episode_steps = 0
        self._current_state: Any = None
        self._last_info: dict[str, Any] = {}

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        simulator = self._require_simulator()
        self._episode_steps = 0

        reset_result = simulator.reset(seed=seed, options=dict(options or {}))
        state = self._get_reset_state(reset_result)
        self._current_state = state

        observation = self._generate_observation(state)
        info = self._get_reset_info(reset_result)
        info.update(
            {
                "environment_version": self.config.version,
                "observation_schema_version": self.config.observation_schema_version,
                "action_schema_version": self.config.action_schema_version,
                "reward_schema_version": self.config.reward_schema_version,
            }
        )
        self._last_info = info
        return observation, info

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        simulator = self._require_simulator()
        if not self.action_space.contains(action):
            raise ValueError(
                f"Action {action!r} is outside the temporary Gymnasium action space"
            )

        command = self._translate_action(action, self._current_state)
        step_result = simulator.step(command)

        next_state, reward, terminated, truncated = self._normalize_step_result(
            step_result
        )
        observation = self._generate_observation(next_state)
        reward = self.calculate_reward(next_state, command, step_result)

        self._current_state = next_state
        self._episode_steps += 1
        terminated, truncated = self.check_episode_termination(
            next_state,
            terminated,
            truncated,
        )

        info = self._get_step_info(step_result)
        info.update(
            {
                "raw_action": action,
                "translated_command": command,
                "environment_version": self.config.version,
            }
        )
        self._last_info = info
        return observation, reward, bool(terminated), truncated, info

    def render(self) -> str | None:
        if self.render_mode is None:
            return None
        rendered = str(self._last_info)
        if self.render_mode == "human":
            print(rendered)
        return rendered

    def close(self) -> None:
        close = getattr(self.simulator, "close", None)
        if callable(close):
            close()

    def build_observation(self, state: Any) -> np.ndarray:
        """Convert a current simulator state to the configured RL observation."""
        return self._generate_observation(state)

    def translate_action(self, action: Any, current_state: Any) -> Any:
        """Translate a raw Gymnasium action into a simulator command."""
        return self._translate_action(action, current_state)

    def calculate_reward(
        self,
        next_state: Any,
        command: Any,
        step_result: Any,
    ) -> float:
        """Calculate reward separately from state transitions.

        A simulator response without a reward uses the documented neutral
        development fallback. This is not an approved training objective.
        """
        if self.reward_calculator is None:
            if isinstance(step_result, tuple):
                if len(step_result) >= 2:
                    return float(step_result[1])
            if isinstance(step_result, Mapping):
                return float(
                    step_result.get("reward", PROVISIONAL_NEUTRAL_REWARD)
                )
            return PROVISIONAL_NEUTRAL_REWARD
        return float(self.reward_calculator(next_state, command, step_result))

    def check_episode_termination(
        self,
        state: Any,
        terminated: bool,
        truncated: bool,
    ) -> tuple[bool, bool]:
        """Combine simulator termination signals with the configured horizon."""
        del state
        return (
            bool(terminated),
            bool(truncated or self._episode_steps >= self.config.max_episode_steps),
        )

    def _require_simulator(self) -> AuthoritativeSimulator:
        if self.simulator is None:
            raise RuntimeError(
                "A simulator instance is required to reset or step "
                "SmartHomeEnv"
            )
        return self.simulator

    def _generate_observation(self, state: Any) -> np.ndarray:
        if self.observation_builder is not None:
            observation = np.asarray(
                self.observation_builder(state), dtype=np.float32
            ).reshape(-1)
        elif isinstance(state, np.ndarray):
            observation = np.asarray(state, dtype=np.float32).reshape(-1)
        else:
            raise NotImplementedError(
                "The house-state to rl-observation-v1 mapper has not been approved "
                "or configured"
            )

        if observation.shape != self.observation_space.shape:
            raise ValueError(
                f"Observation shape {observation.shape} does not match "
                f"{self.observation_space.shape}"
            )
        if not np.isfinite(observation).all():
            raise ValueError("Observations must contain only finite values")
        if not self.observation_space.contains(observation):
            raise ValueError(
                "Observation is outside the declared observation space bounds"
            )
        return observation

    def _translate_action(self, action: Any, current_state: Any) -> Any:
        if self.action_translator is not None:
            return self.action_translator(action, current_state)
        return action

    @staticmethod
    def _get_reset_state(reset_result: Any) -> Any:
        if isinstance(reset_result, tuple):
            if len(reset_result) != 2:
                raise ValueError("Simulator reset tuple must contain state and info")
            return reset_result[0]
        if isinstance(reset_result, Mapping):
            if "state" in reset_result:
                return reset_result["state"]
            if "observation" in reset_result:
                return reset_result["observation"]
        return reset_result

    @staticmethod
    def _get_reset_info(reset_result: Any) -> dict[str, Any]:
        if isinstance(reset_result, tuple) and len(reset_result) == 2:
            info = reset_result[1]
        elif isinstance(reset_result, Mapping):
            info = reset_result.get("info", {})
        else:
            info = {}
        if not isinstance(info, Mapping):
            raise ValueError("Simulator reset info must be a mapping")
        return dict(info)

    @staticmethod
    def _normalize_step_result(
        step_result: Any,
    ) -> tuple[Any, float, bool, bool]:
        if isinstance(step_result, tuple):
            if len(step_result) == 5:
                state, reward, terminated, truncated, info = step_result
                return state, float(reward), bool(terminated), bool(truncated)
            if len(step_result) == 4:
                state, reward, terminated, truncated = step_result
                return state, float(reward), bool(terminated), bool(truncated)
            raise ValueError("Simulator step tuple must contain 4 or 5 values")
        if isinstance(step_result, Mapping):
            if "state" not in step_result:
                raise ValueError("Simulator step mapping must contain 'state'")
            return (
                step_result["state"],
                float(step_result.get("reward", PROVISIONAL_NEUTRAL_REWARD)),
                bool(step_result.get("terminated", False)),
                bool(step_result.get("truncated", False)),
            )
        raise ValueError(
            "Simulator step must return a Gymnasium-style tuple or a mapping"
        )

    @staticmethod
    def _get_step_info(step_result: Any) -> dict[str, Any]:
        if isinstance(step_result, tuple) and len(step_result) == 5:
            info = step_result[4]
        elif isinstance(step_result, Mapping):
            info = step_result.get("info", {})
        else:
            info = {}
        if not isinstance(info, Mapping):
            raise ValueError("Simulator step info must be a mapping")
        return dict(info)
