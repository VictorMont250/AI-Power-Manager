"""Environment configuration loading and validation."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml


@dataclass(frozen=True)
class EnvironmentConfig:
    name: str
    version: str
    observation_schema_version: str
    action_schema_version: str
    reward_schema_version: str
    max_episode_steps: int
    observation_size: int
    action_size: int
    observation_low: float
    observation_high: float

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "EnvironmentConfig":
        try:
            environment = data["environment"]
            observation = data["observation"]
            action = data["action"]
        except KeyError as exc:
            raise ValueError(f"Missing environment config section: {exc.args[0]}") from exc

        max_episode_steps = int(environment["max_episode_steps"])
        observation_size = int(observation["size"])
        action_size = int(action["size"])
        observation_low = float(observation.get("low", -1_000_000.0))
        observation_high = float(observation.get("high", 1_000_000.0))
        if max_episode_steps < 1:
            raise ValueError("environment.max_episode_steps must be at least 1")
        if observation_size < 1:
            raise ValueError("observation.size must be at least 1")
        if action_size < 1:
            raise ValueError("action.size must be at least 1")
        if observation_low >= observation_high:
            raise ValueError("observation.low must be less than observation.high")

        return cls(
            name=str(environment["name"]),
            version=str(environment["version"]),
            observation_schema_version=str(environment["observation_schema_version"]),
            action_schema_version=str(environment["action_schema_version"]),
            reward_schema_version=str(environment["reward_schema_version"]),
            max_episode_steps=max_episode_steps,
            observation_size=observation_size,
            action_size=action_size,
            observation_low=observation_low,
            observation_high=observation_high,
        )


def load_environment_config(
    config_path: str | Path | Mapping[str, Any] | None = None,
) -> EnvironmentConfig:
    if isinstance(config_path, Mapping):
        return EnvironmentConfig.from_mapping(config_path)

    if config_path is None:
        config_path = Path(__file__).resolve().parents[2] / "configs" / "smart_home.yaml"
    else:
        config_path = Path(config_path)

    if not config_path.is_file():
        raise FileNotFoundError(f"Environment config not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as config_file:
        data = yaml.safe_load(config_file)
    if not isinstance(data, Mapping):
        raise ValueError("Environment config must contain a YAML mapping")
    return EnvironmentConfig.from_mapping(data)
