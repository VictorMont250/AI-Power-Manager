"""Integration test for the trained Smart Home PPO agent."""

from pathlib import Path

from rl_agent.interface import SmartHomeAgent
from rl_agent.env.observation_mapper import (
    CONTINUOUS_FEATURES,
    ObservationMapper,
)
from rl_agent.train.offline_environment import create_environment


MODEL_PATH = Path("reports/ppo_training.zip")


def test_trained_agent_inference() -> None:
    # 1. Create the same normalization mapper used during training.
    observation_mapper = ObservationMapper(
        normalization_means={
            name: 0.0 for name in CONTINUOUS_FEATURES
        },
        normalization_stds={
            name: 1.0 for name in CONTINUOUS_FEATURES
        },
    )

    # 2. Create the authoritative environment.
    env = create_environment()

    try:
        # Reset the environment and simulator.
        env.reset(seed=42)

        # Retrieve the authoritative house state.
        house_state = env.simulator.get_house_state_v1()

        # 3. Load the trained agent.
        agent = SmartHomeAgent(
            model_path=MODEL_PATH,
            observation_mapper=observation_mapper,
        )

        # 4. Run inference.
        result = agent.predict(house_state)

        # 5. Validate the result.
        assert result["schemaVersion"] == "agent-command-v1"

        raw_action = result["rawAction"]
        assert len(raw_action) == 6

        action_limits = [2, 4, 25, 2, 4, 25]

        for value, limit in zip(raw_action, action_limits):
            assert isinstance(value, int)
            assert 0 <= value < limit

        assert isinstance(result["requestedState"], dict)
        assert isinstance(result["commands"], list)

        # 6. Display inference results.
        print("\nTrained agent inference successful!")
        print(f"Raw action: {result['rawAction']}")
        print(f"Requested state: {result['requestedState']}")
        print(f"Commands: {result['commands']}")

    finally:
        env.close()