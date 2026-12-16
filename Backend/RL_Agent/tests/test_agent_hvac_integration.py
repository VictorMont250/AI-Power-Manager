
"""Integration test for HVAC commands and temperature targets."""

from rl_agent.train.offline_environment import create_environment


def test_simulator_applies_hvac_target() -> None:
    env = create_environment()

    try:
        # 1. Reset the simulator.
        env.reset(seed=42)

        simulator = env.simulator
        assert simulator is not None

        # 2. Get the initial authoritative state.
        current_state = simulator.get_house_state_v1()

        # 3. Confirm the living-room HVAC starts OFF.
        assert current_state["rooms"]["living"]["hvac"]["mode"] == "off"

        # 4. Request heating at 22°C.
        commands = [
            {
                "type": "set_hvac",
                "room": "living",
                "mode": "heat",
                "targetC": 22.0,
            }
        ]

        # 5. Apply the command.
        next_state, reward, terminated, truncated, info = (
            simulator.step(commands)
        )

        # 6. Verify the resulting state.
        living_hvac = next_state["rooms"]["living"]["hvac"]

        assert living_hvac["mode"] == "heat"
        assert living_hvac["targetC"] == 22.0

        # The bedroom should remain unchanged.
        bedroom_hvac = next_state["rooms"]["bedroom"]["hvac"]
        assert bedroom_hvac["mode"] == "off"

        assert isinstance(reward, (int, float))
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

        print("HVAC integration successful!")
        print("Living-room HVAC:", living_hvac)
        print("Reward:", reward)

    finally:
        env.close()
