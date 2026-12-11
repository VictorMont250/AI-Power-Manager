from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from Backend.RL_Agent.src.decode.action_decoder import DecodedAction
from Backend.simulator import (
    ElectricityTariff,
    HVACTransition,
    HouseholdSchedule,
    HouseholdScheduleConfig,
    RoomDynamicsConfig,
    SmartHomeSimulator,
)
from Backend.simulator.dynamics import (
    calculate_hvac_running,
    calculate_temperature_change,
)
from Backend.simulator.energy import (
    calculate_equipment_consumption,
    calculate_variable_cost,
)


BASE_TIME = datetime(2026, 1, 15, 7, tzinfo=timezone.utc)


def _config(
    *,
    resistance: float = 2.0,
    capacitance: float = 100000.0,
    heating_power: float = 2000.0,
    cooling_power: float = 2000.0,
) -> RoomDynamicsConfig:
    return RoomDynamicsConfig(
        thermal_resistance=resistance,
        thermal_capacitance=capacitance,
        heating_power=heating_power,
        cooling_power=cooling_power,
    )


def _simulator(
    *,
    profile: str = "working_weekday",
    step_minutes: int = 15,
    initial_timestamp: datetime = BASE_TIME,
    max_episode_steps: int = 100,
) -> SmartHomeSimulator:
    schedule = HouseholdSchedule(
        HouseholdScheduleConfig(profile, "UTC")
    )
    return SmartHomeSimulator(
        room_configs={
            "living": _config(),
            "bedroom": _config(),
        },
        schedule=schedule,
        tariff=ElectricityTariff(rate_cad_per_kwh=0.2),
        initial_timestamp=initial_timestamp,
        initial_outdoor_temperature_c=5.0,
        step_duration_minutes=step_minutes,
        hvac_power_watts=2000.0,
        lighting_power_watts=10.0,
        initial_room_temperature_c=20.0,
        initial_hvac_target_temperature_c=20.0,
        max_episode_steps=max_episode_steps,
    )


def test_reset_returns_house_state_v1_and_is_seed_reproducible() -> None:
    simulator = _simulator()

    first_state, first_info = simulator.reset(seed=7)
    second_state, second_info = simulator.reset(seed=7)

    assert first_state == second_state
    assert first_info == second_info
    assert first_state["schemaVersion"] == "house-state-v1"
    assert first_state["simulation"]["timeStepMinutes"] == 15
    assert first_state["rooms"]["living"]["hvac"]["targetC"] == 20.0


def test_house_state_v1_has_required_observation_mapper_fields() -> None:
    simulator = _simulator()
    state, _ = simulator.reset(seed=2)

    assert state["schemaVersion"] == "house-state-v1"
    assert state["simulation"]["timeZone"] == "UTC"
    assert state["electricity"]["currency"] == "CAD"
    assert set(state["rooms"]) == {"living", "bedroom"}
    for room in state["rooms"].values():
        assert room["hvac"]["targetC"] is not None


def test_working_weekday_schedule_and_sleep_state() -> None:
    schedule = HouseholdSchedule(
        HouseholdScheduleConfig("working_weekday", "UTC")
    )

    assert schedule.get_room_activity(
        "living",
        datetime(2026, 1, 15, 7, 30, tzinfo=timezone.utc),
    ).occupied is True
    assert schedule.get_room_activity(
        "living",
        datetime(2026, 1, 15, 7, 30, tzinfo=timezone.utc),
    ).asleep is False
    assert schedule.get_room_activity(
        "living",
        datetime(2026, 1, 15, 23, 30, tzinfo=timezone.utc),
    ).asleep is True
    assert schedule.get_room_activity(
        "living",
        datetime(2026, 1, 15, 8, 30, tzinfo=timezone.utc),
    ).occupied is False


def test_unoccupied_room_can_be_asleep_from_household_activity() -> None:
    simulator = _simulator(
        initial_timestamp=datetime(2026, 1, 15, 0, tzinfo=timezone.utc)
    )
    state, _ = simulator.reset(seed=10)

    assert state["rooms"]["living"]["occupied"] is False
    assert simulator.get_state().rooms["living"].asleep is True


def test_weekend_and_stay_at_home_profiles() -> None:
    weekend = HouseholdSchedule(
        HouseholdScheduleConfig("weekend", "UTC")
    )
    stay_at_home = HouseholdSchedule(
        HouseholdScheduleConfig("stay_at_home", "UTC")
    )

    assert weekend.get_room_activity(
        "living",
        datetime(2026, 1, 17, 10, tzinfo=timezone.utc),
    ).occupied is True
    assert stay_at_home.get_room_activity(
        "bedroom",
        datetime(2026, 1, 15, 13, tzinfo=timezone.utc),
    ).occupied is True


def test_schedule_segments_split_at_occupancy_boundary() -> None:
    schedule = HouseholdSchedule(
        HouseholdScheduleConfig("working_weekday", "UTC")
    )
    segments = schedule.get_room_activity_segments(
        "living",
        datetime(2026, 1, 15, 7, 30, tzinfo=timezone.utc),
        datetime(2026, 1, 15, 8, 30, tzinfo=timezone.utc),
    )

    assert tuple(segment.duration_hours for segment in segments) == (
        0.5,
        0.5,
    )
    assert tuple(segment.activity.occupied for segment in segments) == (
        True,
        False,
    )


def test_hvac_modes_and_auto_direction() -> None:
    assert calculate_hvac_running("heat", 20.0, 21.0) is True
    assert calculate_hvac_running("cool", 22.0, 21.0) is True
    assert calculate_hvac_running("auto", 20.0, 21.0) is True
    assert calculate_hvac_running("off", 20.0, None) is False

    heated = calculate_temperature_change(
        20.0,
        5.0,
        _config(),
        "auto",
        True,
        0.25,
        target_temperature_c=21.0,
    )
    cooled = calculate_temperature_change(
        22.0,
        30.0,
        _config(),
        "auto",
        True,
        0.25,
        target_temperature_c=21.0,
    )
    assert heated > 20.0
    assert cooled < 22.0


def test_energy_and_variable_cost_calculations() -> None:
    consumption = calculate_equipment_consumption(2000.0, 0.25)
    cost = calculate_variable_cost(
        consumption,
        ElectricityTariff(rate_cad_per_kwh=0.2),
    )

    assert consumption == pytest.approx(0.5)
    assert cost == pytest.approx(0.1)


def test_step_applies_decoded_action_and_records_measurements() -> None:
    simulator = _simulator()
    state, _ = simulator.reset(seed=3)
    decoded = DecodedAction(
        raw_action=(1, 1, 10, 0, 0, 0),
        requested_state={
            "living": {
                "lightOn": True,
                "hvacMode": "heat",
                "targetC": 21.0,
            },
            "bedroom": {
                "lightOn": False,
                "hvacMode": "off",
                "targetC": None,
            },
        },
        commands=[
            {"type": "set_light", "room": "living", "on": True},
            {
                "type": "set_hvac",
                "room": "living",
                "mode": "heat",
                "targetC": 21.0,
            },
        ],
    )

    next_state, reward, terminated, truncated, info = simulator.step(decoded)
    measurements = info["reward_measurements"]

    assert next_state["simulation"]["step"] == 1
    assert next_state["rooms"]["living"]["lightOn"] is True
    assert next_state["rooms"]["living"]["hvac"]["mode"] == "heat"
    assert reward < 0.0
    assert terminated is False
    assert truncated is False
    assert info["reward_version"] == "reward-v1"
    assert measurements.interval_duration_hours == 0.25
    assert measurements.variable_electricity_cost_cad >= 0.0
    assert {room.room_id for room in measurements.rooms} == {
        "living",
        "bedroom",
    }
    assert measurements.hvac_units[0].unit_id == "living_hvac"
    assert measurements.hvac_units[0].transitions == (
        HVACTransition(
            timestamp=BASE_TIME,
            was_running=False,
            is_running=True,
        ),
    )


def test_step_rejects_invalid_command_atomically() -> None:
    simulator = _simulator()
    simulator.reset(seed=4)
    before_state = simulator.get_state()
    before_thermal = dict(simulator.thermal_states)

    with pytest.raises(ValueError, match="invalid HVAC mode"):
        simulator.step(
            {
                "living": {"light_on": True},
                "bedroom": {"hvac_mode": "invalid"},
            }
        )

    assert simulator.get_state() == before_state
    assert simulator.thermal_states == before_thermal


def test_step_rejects_duplicate_public_control_atomically() -> None:
    simulator = _simulator()
    simulator.reset(seed=5)
    before_state = simulator.get_state()

    with pytest.raises(ValueError, match="Duplicate"):
        simulator.step(
            [
                {"type": "set_light", "room": "living", "on": True},
                {"type": "set_light", "room": "living", "on": False},
            ]
        )

    assert simulator.get_state() == before_state


def test_step_rejects_malformed_structural_command() -> None:
    simulator = _simulator()
    simulator.reset(seed=6)
    before_state = simulator.get_state()

    with pytest.raises(TypeError, match="commands"):
        simulator.step(SimpleNamespace(commands="not-a-list"))

    assert simulator.get_state() == before_state


def test_known_hvac_unit_with_no_start_is_explicit() -> None:
    simulator = _simulator()
    simulator.reset(seed=8)
    _, _, _, _, info = simulator.step({})
    measurements = info["reward_measurements"]

    assert all(
        unit.transitions == () for unit in measurements.hvac_units
    )


def test_step_returns_authoritative_five_result_and_reward_v1() -> None:
    simulator = _simulator()
    simulator.reset(seed=11)

    next_state, reward, terminated, truncated, info = simulator.step({})

    assert isinstance(next_state, dict)
    assert reward == pytest.approx(-0.1334375)
    assert terminated is False
    assert truncated is False
    assert info["reward_version"] == "reward-v1"
    assert info["reward_components"]["lighting_penalty"] == pytest.approx(
        0.25
    )
    assert info["reward_measurements"].emergency_heating_kwh == 0.0


def test_emergency_heating_prevents_temperature_below_safety_floor() -> None:
    config = RoomDynamicsConfig(
        thermal_resistance=2.0,
        thermal_capacitance=100000.0,
        heating_power=2000.0,
        cooling_power=2000.0,
    )
    schedule = HouseholdSchedule(
        HouseholdScheduleConfig("working_weekday", "UTC")
    )
    simulator = SmartHomeSimulator(
        room_configs={"living": config, "bedroom": config},
        schedule=schedule,
        tariff=ElectricityTariff(rate_cad_per_kwh=0.2),
        initial_timestamp=BASE_TIME,
        initial_outdoor_temperature_c=-50.0,
        step_duration_minutes=15,
        hvac_power_watts=2000.0,
        initial_room_temperature_c=15.0,
    )
    simulator.reset(seed=12)

    next_state, reward, _, _, info = simulator.step({})

    assert next_state["rooms"]["living"]["indoorTempC"] == pytest.approx(
        15.0
    )
    assert info["emergency_heating_kwh"] == pytest.approx(0.01625)
    assert info["energy_kwh"] == pytest.approx(0.01625)
    assert info["variable_electricity_cost_cad"] == pytest.approx(
        0.00325
    )
    assert info["reward_measurements"].emergency_heating_kwh == (
        pytest.approx(0.01625)
    )
    assert info["emergency_heating_interventions"][0]["room_id"] == (
        "living"
    )
    assert reward < 0.0


def test_episode_horizon_returns_truncated_on_reaching_limit() -> None:
    simulator = _simulator(max_episode_steps=5)
    assert simulator.max_episode_steps == 5

    simulator.reset(
        seed=13,
        options={"max_episode_steps": 2},
    )
    assert simulator.max_episode_steps == 2

    _, _, _, truncated, _ = simulator.step({})
    assert truncated is False
    _, _, terminated, truncated, _ = simulator.step({})
    assert terminated is False
    assert truncated is True


def test_default_episode_horizon_is_100() -> None:
    simulator = _simulator()

    simulator.reset(seed=14)

    assert simulator.max_episode_steps == 100


def test_reset_rejects_none_episode_horizon() -> None:
    simulator = _simulator()

    with pytest.raises(ValueError, match="positive integer"):
        simulator.reset(options={"max_episode_steps": None})


def test_invalid_measurement_values_are_rejected() -> None:
    simulator = _simulator()
    simulator.reset(seed=9)
    before_state = simulator.get_state()

    with pytest.raises(ValueError, match="finite"):
        simulator.step(
            {
                "living": {
                    "hvac_mode": "heat",
                    "target_temperature_c": float("inf"),
                }
            }
        )

    assert simulator.get_state() == before_state


def test_reset_rejects_unsupported_options() -> None:
    simulator = _simulator()

    with pytest.raises(ValueError, match="Unsupported reset options"):
        simulator.reset(options={"scenario": "test"})
