"""Approved offline environment factory for direct simulator PPO training."""

from datetime import datetime, timezone

from gymnasium import spaces

from Backend.simulator import (
    ElectricityTariff,
    HouseholdSchedule,
    HouseholdScheduleConfig,
    RoomDynamicsConfig,
    SmartHomeSimulator,
)
from src.decode.action_decoder import ACTION_NVECS, decode_action
from src.env.observation_mapper import (
    CONTINUOUS_FEATURES,
    ObservationMapper,
)
from src.env.smart_home_env import SmartHomeEnv


THERMAL_RESISTANCE = 2.0
THERMAL_CAPACITANCE = 100000.0
HEATING_POWER_WATTS = 2000.0
COOLING_POWER_WATTS = 2000.0
HVAC_ELECTRICAL_POWER_WATTS = 2000.0
LIGHTING_POWER_WATTS = 10.0
ELECTRICITY_PRICE_CAD_PER_KWH = 0.2
STEP_DURATION_MINUTES = 15
MAX_EPISODE_STEPS = 100


def create_environment() -> SmartHomeEnv:
    """Create the authoritative two-room offline training environment."""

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
            HouseholdScheduleConfig("working_weekday", "UTC")
        ),
        tariff=ElectricityTariff(
            rate_cad_per_kwh=ELECTRICITY_PRICE_CAD_PER_KWH
        ),
        initial_timestamp=datetime(
            2026,
            1,
            15,
            7,
            tzinfo=timezone.utc,
        ),
        initial_outdoor_temperature_c=5.0,
        step_duration_minutes=STEP_DURATION_MINUTES,
        hvac_power_watts=HVAC_ELECTRICAL_POWER_WATTS,
        lighting_power_watts=LIGHTING_POWER_WATTS,
        initial_room_temperature_c=20.0,
        initial_hvac_target_temperature_c=20.0,
        max_episode_steps=MAX_EPISODE_STEPS,
    )
    observation_mapper = ObservationMapper(
        normalization_means={
            name: 0.0 for name in CONTINUOUS_FEATURES
        },
        normalization_stds={
            name: 1.0 for name in CONTINUOUS_FEATURES
        },
    )
    config = {
        "environment": {
            "name": "SmartHomeEnv",
            "version": "offline-authoritative-v1",
            "observation_schema_version": "observation-v1",
            "action_schema_version": "action-space-v1",
            "reward_schema_version": "reward-v1",
            "max_episode_steps": MAX_EPISODE_STEPS,
        },
        "observation": {
            "size": 23,
            "low": -1_000_000.0,
            "high": 1_000_000.0,
        },
        "action": {
            "type": "MultiDiscrete",
            "nvec": list(ACTION_NVECS),
        },
    }
    return SmartHomeEnv(
        config=config,
        simulator=simulator,
        observation_builder=observation_mapper,
        action_translator=decode_action,
        action_space=spaces.MultiDiscrete(list(ACTION_NVECS)),
    )
