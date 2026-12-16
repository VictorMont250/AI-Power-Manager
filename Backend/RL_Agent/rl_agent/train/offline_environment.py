"""Approved offline environment factory for direct simulator PPO training."""

from datetime import datetime, timezone
from pathlib import Path

from gymnasium import spaces

from Backend.simulator import (
    ElectricityTariff,
    HouseholdSchedule,
    HouseholdScheduleConfig,
    RoomDynamicsConfig,
    SmartHomeSimulator,
)
from rl_agent.decode.action_decoder import ACTION_NVECS, decode_action
from rl_agent.env.observation_mapper import (
    ObservationMapper,
    identity_normalization_statistics,
)
from rl_agent.env.config import load_environment_config
from rl_agent.env.smart_home_env import SmartHomeEnv


THERMAL_RESISTANCE = 2.0
THERMAL_CAPACITANCE = 100000.0
HEATING_POWER_WATTS = 2000.0
COOLING_POWER_WATTS = 2000.0
HVAC_ELECTRICAL_POWER_WATTS = 2000.0
LIGHTING_POWER_WATTS = 10.0
ELECTRICITY_PRICE_CAD_PER_KWH = 0.2
def create_environment(
    profile: str = "working_weekday",
    *,
    initial_timestamp: datetime | None = None,
    time_zone: str = "UTC",
) -> SmartHomeEnv:
    """Create the authoritative two-room offline training environment."""

    environment_config = load_environment_config(
        Path(__file__).resolve().parents[2]
        / "configs"
        / "training_environment.yaml"
    )
    room_dynamics = RoomDynamicsConfig(
        thermal_resistance=THERMAL_RESISTANCE,
        thermal_capacitance=THERMAL_CAPACITANCE,
        heating_power=HEATING_POWER_WATTS,
        cooling_power=COOLING_POWER_WATTS,
    )
    simulator = SmartHomeSimulator(
        room_configs={
            "living": room_dynamics,
            "bedroom": room_dynamics,
        },
        schedule=HouseholdSchedule(
            HouseholdScheduleConfig(profile, time_zone)
        ),
        tariff=ElectricityTariff(
            rate_cad_per_kwh=ELECTRICITY_PRICE_CAD_PER_KWH
        ),
        initial_timestamp=initial_timestamp
        or datetime(2026, 1, 15, 7, tzinfo=timezone.utc),
        initial_outdoor_temperature_c=5.0,
        step_duration_minutes=environment_config.step_duration_minutes,
        hvac_power_watts=HVAC_ELECTRICAL_POWER_WATTS,
        lighting_power_watts=LIGHTING_POWER_WATTS,
        initial_room_temperature_c=20.0,
        initial_hvac_target_temperature_c=20.0,
        max_episode_steps=environment_config.max_episode_steps,
    )
    normalization_means, normalization_stds = identity_normalization_statistics()
    observation_mapper = ObservationMapper(
        normalization_means=normalization_means,
        normalization_stds=normalization_stds,
    )
    return SmartHomeEnv(
        config=environment_config,
        simulator=simulator,
        observation_builder=observation_mapper,
        action_translator=decode_action,
        action_space=spaces.MultiDiscrete(list(ACTION_NVECS)),
    )
