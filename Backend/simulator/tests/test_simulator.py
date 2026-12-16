from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from Backend.RL_Agent.rl_agent.decode.action_decoder import DecodedAction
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
    calculate_hvac_running_with_hysteresis,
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
    step_minutes: int = 60,
    initial_timestamp: datetime = BASE_TIME,
    max_episode_steps: int = 168,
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
    assert first_state["simulation"]["timeStepMinutes"] == 60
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


def test_hourly_schedule_segments_split_at_sleep_boundary() -> None:
    schedule = HouseholdSchedule(
        HouseholdScheduleConfig("working_weekday", "UTC")
    )
    segments = schedule.get_room_activity_segments(
        "bedroom",
        datetime(2026, 1, 15, 22, 30, tzinfo=timezone.utc),
        datetime(2026, 1, 15, 23, 30, tzinfo=timezone.utc),
    )

    assert tuple(segment.duration_hours for segment in segments) == (0.5, 0.5)
    assert tuple(segment.activity.asleep for segment in segments) == (
        False,
        True,
    )
    assert all(segment.activity.occupied for segment in segments)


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


def test_thermostat_hysteresis_prevents_hourly_switch_chatter() -> None:
    assert calculate_hvac_running_with_hysteresis(
        "heat", 19.4, 20.0, was_running=False
    ) is True
    assert calculate_hvac_running_with_hysteresis(
        "heat", 19.8, 20.0, was_running=True
    ) is True
    assert calculate_hvac_running_with_hysteresis(
        "heat", 20.0, 20.0, was_running=True
    ) is False
    assert calculate_hvac_running_with_hysteresis(
        "heat", 19.8, 20.0, was_running=False
    ) is False


def test_hourly_rc_update_is_stable_and_approaches_outdoor_temperature() -> None:
    next_temperature = calculate_temperature_change(
        20.0,
        5.0,
        _config(),
        "off",
        False,
        1.0,
    )

    assert 19.0 < next_temperature < 20.0


def test_energy_and_variable_cost_calculations() -> None:
    consumption = calculate_equipment_consumption(2000.0, 1.0)
    cost = calculate_variable_cost(
        consumption,
        ElectricityTariff(rate_cad_per_kwh=0.2),
    )

    assert consumption == pytest.approx(2.0)
    assert cost == pytest.approx(0.4)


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
    assert measurements.interval_duration_hours == 1.0
    assert measurements.variable_electricity_cost_cad >= 0.0
    assert {room.room_id for room in measurements.rooms} == {
        "living",
        "bedroom",
    }
    assert measurements.hvac_units[0].unit_id == "living_hvac"
    assert measurements.hvac_units[0].transitions[0] == HVACTransition(
        timestamp=BASE_TIME,
        was_running=False,
        is_running=True,
    )
    assert measurements.hvac_units[0].transitions[1].was_running is True
    assert measurements.hvac_units[0].transitions[1].is_running is False


def test_hourly_step_reports_elapsed_time_and_lighting_energy_cost() -> None:
    simulator = _simulator()
    simulator.reset(seed=30)

    next_state, _, terminated, truncated, info = simulator.step(
        {"living": {"light_on": True}}
    )

    assert next_state["simulation"]["timeStepMinutes"] == 60
    assert next_state["simulation"]["timestamp"] == "2026-01-15T08:00:00+00:00"
    assert terminated is False
    assert truncated is False
    assert info["interval_duration_hours"] == 1.0
    assert info["energy_kwh"] == pytest.approx(0.01)
    assert info["variable_electricity_cost_cad"] == pytest.approx(
        info["energy_kwh"] * 0.2
    )


def test_hourly_thermostat_cycles_and_accounts_for_runtime() -> None:
    simulator = _simulator()
    simulator.reset(seed=31)

    next_state, _, _, _, info = simulator.step(
        {"living": {"hvac_mode": "heat", "target_temperature_c": 21.0}}
    )

    living_temperature = next_state["rooms"]["living"]["indoorTempC"]
    assert 19.5 <= living_temperature <= 21.5
    assert 0.0 < info["energy_kwh"] < 2.0
    assert info["reward_measurements"].interval_duration_hours == 1.0
    transitions = info["reward_measurements"].hvac_units[0].transitions
    assert len(transitions) >= 2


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


@pytest.mark.parametrize(
    "command",
    (
        {"type": "set_hvac", "room": "living", "mode": "heat"},
        {"type": "set_hvac", "room": "living", "mode": "off", "targetC": 20.0},
        {"type": "set_hvac", "room": "living", "mode": "heat", "targetC": 20.25},
        {"type": "set_hvac", "room": "living", "mode": "heat", "targetC": 15.5},
        {"type": "set_hvac", "room": "living", "mode": "heat", "targetC": 28.5},
    ),
)
def test_step_rejects_invalid_public_hvac_target_atomically(
    command: dict[str, object],
) -> None:
    simulator = _simulator()
    simulator.reset(seed=6)
    before_state = simulator.get_state()

    with pytest.raises(ValueError, match="targetC"):
        simulator.step([command])

    assert simulator.get_state() == before_state


def test_step_accepts_off_without_target() -> None:
    simulator = _simulator()
    simulator.reset(seed=7)

    next_state, *_ = simulator.step(
        [{"type": "set_hvac", "room": "living", "mode": "off"}]
    )

    assert next_state["rooms"]["living"]["hvac"]["mode"] == "off"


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
    assert reward == pytest.approx(info["reward_components"]["reward"])
    assert terminated is False
    assert truncated is False
    assert info["reward_version"] == "reward-v1"
    assert info["reward_components"]["lighting_penalty"] == pytest.approx(
        1.0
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
        step_duration_minutes=60,
        hvac_power_watts=2000.0,
        initial_room_temperature_c=15.0,
    )
    simulator.reset(seed=12)

    next_state, reward, _, _, info = simulator.step({})

    assert next_state["rooms"]["living"]["indoorTempC"] == pytest.approx(
        15.0
    )
    assert info["emergency_heating_kwh"] > 0.0
    assert info["energy_kwh"] == pytest.approx(
        info["emergency_heating_kwh"]
    )
    assert info["variable_electricity_cost_cad"] == pytest.approx(
        info["energy_kwh"] * 0.2
    )
    assert info["reward_measurements"].emergency_heating_kwh == pytest.approx(
        info["emergency_heating_kwh"]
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


def test_default_episode_horizon_is_168() -> None:
    simulator = _simulator()

    simulator.reset(seed=14)

    assert simulator.max_episode_steps == 168


def test_default_episode_truncates_after_one_week() -> None:
    simulator = _simulator()
    simulator.reset(seed=15)

    for step_index in range(168):
        _, _, terminated, truncated, _ = simulator.step({})
        assert terminated is False
        assert truncated is (step_index == 167)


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
