"""PPO model and training preparation without starting execution."""

from pathlib import Path
from typing import Any

from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from rl_agent.decode.action_decoder import ACTION_NVECS
from rl_agent.train.callbacks import (
    EpisodeMetricsCallback,
    MetricsLogger,
    create_checkpoint_callback,
)
from rl_agent.train.model_io import load_ppo_model, save_ppo_model
from rl_agent.train.ppo_config import PPOConfig


class TrainingBlockedError(RuntimeError):
    """Raised when an actual PPO run is attempted without required approvals."""


class PPOTrainingPipeline:
    """Prepare PPO configuration, callbacks, and model artifacts only."""

    def __init__(self, env: Any, config: PPOConfig) -> None:
        self.env = env
        self.config = config
        self.model: PPO | None = None

    def missing_training_approvals(self) -> tuple[str, ...]:
        gate = self.config.training_gate
        missing: list[str] = []
        if not gate.allow_training:
            missing.append("allow_training")
        if not gate.observation_approved:
            missing.append("observation_approved")
        if not gate.reward_approved:
            missing.append("reward_approved")
        if not gate.authoritative_simulator_approved:
            missing.append("authoritative_simulator_approved")
        # Public API command validation is deployment-only; direct simulator
        # training uses the approved internal DecodedAction interface.
        if not gate.episode_protocol_approved:
            missing.append("episode_protocol_approved")
        return tuple(missing)

    def validate_training_request(self) -> None:
        """Require all approvals and a finite training horizon."""

        missing = self.missing_training_approvals()
        if missing:
            raise TrainingBlockedError(
                "PPO training is blocked; unresolved approvals: "
                + ", ".join(missing)
            )
        if self.config.total_timesteps is None:
            raise TrainingBlockedError(
                "PPO training is blocked; ppo.total_timesteps is pending approval"
            )

    def validate_environment(self) -> None:
        action_space = getattr(self.env, "action_space", None)
        if not isinstance(action_space, spaces.MultiDiscrete):
            raise ValueError("PPO pipeline requires a Gymnasium MultiDiscrete action space")
        nvec = tuple(int(value) for value in action_space.nvec)
        if nvec != ACTION_NVECS:
            raise ValueError(
                f"Environment action space must be action-space-v1 {ACTION_NVECS}"
            )
        if tuple(int(value) for value in action_space.nvec) != tuple(
            self.config.action_nvec
        ):
            raise ValueError("Environment action space differs from PPO configuration")

    def prepare_model(self) -> PPO:
        self.validate_environment()
        if self.model is None:
            self.model = PPO(
                "MlpPolicy",
                self.env,
                **self.config.ppo_kwargs(),
            )
        return self.model

    def build_callbacks(
        self,
        *,
        metrics_logger: MetricsLogger | None = None,
    ) -> list[BaseCallback]:
        callbacks: list[BaseCallback] = [
            create_checkpoint_callback(self.config)
        ]
        if metrics_logger is not None:
            callbacks.append(EpisodeMetricsCallback(metrics_logger))
        return callbacks

    def save_model(self, path: str | Path) -> Path:
        if self.model is None:
            raise RuntimeError("Prepare the PPO model before saving")
        return save_ppo_model(self.model, path)

    def load_model(
        self,
        path: str | Path,
        *,
        device: str | None = None,
    ) -> PPO:
        self.model = load_ppo_model(
            path,
            env=self.env,
            device=device or self.config.device,
        )
        return self.model

    def train(
        self,
        *,
        callbacks: list[BaseCallback] | None = None,
    ) -> PPO:
        self.validate_training_request()
        model = self.prepare_model()
        return model.learn(
            total_timesteps=self.config.total_timesteps,
            callback=callbacks,
            tb_log_name="PPO",
            progress_bar=False,
        )
