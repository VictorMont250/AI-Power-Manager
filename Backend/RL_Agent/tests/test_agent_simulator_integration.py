
"""Integration test for agent inference and simulator command execution."""

from pathlib import Path
from typing import Any

from rl_agent.interface import SmartHomeAgent
from rl_agent.env.observation_mapper import (
    CONTINUOUS_FEATURES,
    ObservationMapper,
)
from rl_agent.train.offline_environment import create_environment


MODEL_PATH = Path("reports/ppo_training.zip")


def test_agent_commands_update_simulator() -> None:
    assert MODEL_PATH.is_file(), f"Model not found: {MODEL_PATH}"

    mapper = ObservationMapper(
        normalization_means={
            name: 0.0 for name in CONTINUOUS_FEATURES
        },
        normalization_stds={
            name: 1.0 for name in CONTINUOUS_FEATURES
        },
    )

    env = create_environment()

    try:
        # 1. Reset the simulator and get its authoritative state.
        env.reset(seed=42)
        simulator = env.simulator
        assert simulator is not None

        current_state = simulator.get_house_state_v1()

        # 2. Generate commands using the trained agent.
        agent = SmartHomeAgent(MODEL_PATH, mapper)
        result = agent.predict(current_state)

        assert result["schemaVersion"] == "agent-command-v1"

        print("Agent commands:", result["commands"])

        # 3. Apply the commands directly to the simulator.
        next_state, reward, terminated, truncated, info = (
            simulator.step(result["commands"])
        )

        # 4. Validate the simulator response.
        assert isinstance(reward, (int, float))
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

        # 5. Verify the resulting state matches the requested controls.
        requested = result["requestedState"]

        for room in ("living", "bedroom"):
            actual_room = next_state["rooms"][room]
            requested_room = requested[room]

            assert actual_room["lightOn"] == requested_room["lightOn"]
            assert actual_room["hvac"]["mode"] == requested_room["hvacMode"]

            if requested_room["hvacMode"] == "off":
                assert requested_room["targetC"] is None
            else:
                assert (
                    actual_room["hvac"]["targetC"]
                    == requested_room["targetC"]
                )

        print("Simulator integration successful!")
        print("Updated living room:", next_state["rooms"]["living"])
        print("Updated bedroom:", next_state["rooms"]["bedroom"])
        print("Reward:", reward)

    finally:
        env.close()
