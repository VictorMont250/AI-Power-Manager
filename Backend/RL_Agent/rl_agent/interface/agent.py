"""Reusable inference interface for the trained Smart Home PPO agent."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from stable_baselines3 import PPO

from rl_agent.env.observation_mapper import ObservationMapper
from rl_agent.decode.action_decoder import decode_action


class SmartHomeAgent:
    """Load a trained PPO model and generate smart-home commands."""

    def __init__(
        self,
        model_path: str | Path,
        observation_mapper: ObservationMapper,
    ) -> None:
        path = Path(model_path)

        if not path.is_file():
            raise FileNotFoundError(
                f"Trained model not found: {path.resolve()}"
            )

        self.observation_mapper = observation_mapper
        self.model: PPO = PPO.load(str(path))

    def predict(
        self,
        house_state: Mapping[str, Any],
        deterministic: bool = True,
    ) -> dict[str, Any]:
        """Generate an action from the current authoritative house state."""

        observation = self.observation_mapper(house_state)

        raw_action, _ = self.model.predict(
            observation,
            deterministic=deterministic,
        )

        decoded = decode_action(raw_action, house_state)

        return {
            "schemaVersion": "agent-command-v1",
            "rawAction": list(decoded.raw_action),
            "requestedState": dict(decoded.requested_state),
            "commands": decoded.commands,
        }