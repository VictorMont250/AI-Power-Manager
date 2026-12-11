"""Stable-Baselines3 callbacks for checkpointing and experiment metrics."""

from collections.abc import Iterable, Mapping
from typing import Any, Protocol

from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

from src.train.ppo_config import PPOConfig


class MetricsLogger(Protocol):
    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        ...


class EpisodeMetricsCallback(BaseCallback):
    """Log completed episode rewards and lengths to an injected metrics logger."""

    def __init__(self, logger: MetricsLogger, verbose: int = 0) -> None:
        super().__init__(verbose=verbose)
        self._metrics_logger = logger

    def _on_step(self) -> bool:
        dones = self.locals.get("dones")
        infos = self.locals.get("infos")
        if not isinstance(dones, Iterable):
            return True
        if not isinstance(infos, (list, tuple)):
            return True

        completed = 0
        for index, done in enumerate(dones):
            if not bool(done) or index >= len(infos):
                continue
            info = infos[index]
            if not isinstance(info, Mapping):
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


def create_checkpoint_callback(config: PPOConfig) -> CheckpointCallback:
    return CheckpointCallback(
        save_freq=config.checkpoint.save_frequency,
        save_path=config.checkpoint.save_path,
        name_prefix=config.checkpoint.name_prefix,
        save_replay_buffer=False,
        save_vecnormalize=False,
        verbose=config.verbose,
    )
