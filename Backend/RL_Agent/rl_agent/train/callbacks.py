"""Stable-Baselines3 callbacks for checkpointing and experiment metrics."""

from collections.abc import Iterable, Mapping
from math import isfinite
from numbers import Real
from typing import Any, Protocol

from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

from rl_agent.train.ppo_config import PPOConfig


class MetricsLogger(Protocol):
    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        ...


class EpisodeMetricsCallback(BaseCallback):
    """Log PPO loss, simulator interval components, and episode metrics."""

    _REWARD_COMPONENT_METRICS = {
        "discomfort_penalty": "reward/comfort",
        "lighting_penalty": "reward/light",
        "energy_cost": "reward/cost",
        "equipment_switching_penalty": "reward/cycling",
    }

    def __init__(self, logger: MetricsLogger, verbose: int = 0) -> None:
        super().__init__(verbose=verbose)
        self._metrics_logger = logger
        self._sb3_logger: Any | None = None
        self._original_logger_record: Any | None = None

    def _on_training_start(self) -> None:
        """Forward SB3's actual recorded value loss to the metrics logger."""

        logger = self.model.logger
        original_record = logger.record
        self._sb3_logger = logger
        self._original_logger_record = original_record

        def record(key: str, value: Any, *args: Any, **kwargs: Any) -> None:
            original_record(key, value, *args, **kwargs)
            if key == "train/value_loss" and _finite_real(value):
                self._metrics_logger.log_metrics(
                    {"train/value_loss": float(value)},
                    step=self.num_timesteps,
                )

        logger.record = record

    def _on_training_end(self) -> None:
        if self._sb3_logger is not None and self._original_logger_record is not None:
            self._sb3_logger.record = self._original_logger_record
        self._sb3_logger = None
        self._original_logger_record = None

    def _on_step(self) -> bool:
        dones = self.locals.get("dones")
        infos = self.locals.get("infos")
        if not isinstance(infos, (list, tuple)):
            return True

        completed = 0
        done_values = dones if isinstance(dones, Iterable) else ()
        done_values = tuple(done_values)
        for index, info in enumerate(infos):
            if not isinstance(info, Mapping):
                continue
            self._log_reward_components(info)
            if index >= len(done_values) or not bool(done_values[index]):
                continue
            episode = info.get("episode")
            if not isinstance(episode, Mapping):
                continue
            reward = episode.get("r")
            length = episode.get("l")
            if isinstance(reward, (int, float)):
                self._metrics_logger.log_metrics(
                    {"episode/reward": float(reward)},
                    step=self.num_timesteps,
                )
                completed += 1
            if isinstance(length, (int, float)):
                self._metrics_logger.log_metrics(
                    {"episode/length": float(length)},
                    step=self.num_timesteps,
                )
        if self.verbose and completed:
            print(f"Logged {completed} completed episode(s)")
        return True

    def _log_reward_components(self, info: Mapping[str, Any]) -> None:
        components = info.get("reward_components")
        if not isinstance(components, Mapping):
            return
        metrics = {
            metric_name: float(components[component_name])
            for component_name, metric_name in self._REWARD_COMPONENT_METRICS.items()
            if _finite_real(components.get(component_name))
        }
        if metrics:
            # Values are individual completed simulator intervals, associated
            # with this callback's global training timestep.
            self._metrics_logger.log_metrics(metrics, step=self.num_timesteps)


def _finite_real(value: object) -> bool:
    return (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and isfinite(float(value))
    )


def create_checkpoint_callback(config: PPOConfig) -> CheckpointCallback:
    return CheckpointCallback(
        save_freq=config.checkpoint.save_frequency,
        save_path=config.checkpoint.save_path,
        name_prefix=config.checkpoint.name_prefix,
        save_replay_buffer=False,
        save_vecnormalize=False,
        verbose=config.verbose,
    )
