from datetime import datetime, timedelta, timezone

import pytest

from Backend.simulator import (
    ElectricityTariff,
    HVACTransition,
    HVACUnitMeasurements,
    HouseholdSchedule,
    HouseholdScheduleConfig,
    RewardIntervalMeasurements,
    RoomDynamicsConfig,
    RoomIntervalMeasurements,
    RoomMeasurement,
    SmartHomeSimulator,
)
from rl_agent.reward import (
    DiscomfortInputs,
    EnergyCostInputs,
    EquipmentSwitchingInputs,
    HvacRunningTransition,
    HvacUnitTransitions,
    LightingInputs,
    RawRewardIntervalInputs,
    REWARD_VERSION,
    RoomInterval,
    RoomIntervalMeasurement,
    calculate_reward,
    calculate_discomfort,
    calculate_energy_cost,
    calculate_equipment_switching,
    calculate_lighting,
    calculate_raw_reward_components,
    convert_simulator_reward_measurements,
    simulator_reward_input_builder,
)


BASE_TIME = datetime(2026, 1, 15, tzinfo=timezone.utc)


def _room(
    *,
    room_id: str = "living",
    duration_hours: float = 1.0,
    occupied: bool = True,
    asleep: bool = False,
    temperature_c: float = 21.0,
    light_on: bool = True,
) -> RoomInterval:
    return RoomInterval(
        room_id=room_id,
        measurements=(
            RoomIntervalMeasurement(
                duration_hours=duration_hours,
                occupied=occupied,
                asleep=asleep,
                indoor_temperature_c=temperature_c,
                light_on=light_on,
            ),
        ),
    )


def test_discomfort_uses_awake_band_and_boundaries() -> None:
    rooms = (
        RoomInterval(
            room_id="living",
            measurements=(
                RoomIntervalMeasurement(0.5, True, False, 19.0, True),
                RoomIntervalMeasurement(0.5, True, False, 25.0, True),
            ),
        ),
    )

    assert calculate_discomfort(
        DiscomfortInputs(interval_duration_hours=1.0, rooms=rooms)
    ) == pytest.approx(1.5)


def test_discomfort_uses_sleeping_band_and_unoccupied_zero() -> None:
    rooms = (
        RoomInterval(
            room_id="living",
            measurements=(
                RoomIntervalMeasurement(0.5, True, True, 16.0, False),
                RoomIntervalMeasurement(0.5, False, False, 40.0, False),
            ),
        ),
    )

    assert calculate_discomfort(
        DiscomfortInputs(interval_duration_hours=1.0, rooms=rooms)
    ) == pytest.approx(0.5)


def test_discomfort_allows_asleep_unoccupied() -> None:
    rooms = (
        _room(
            occupied=False,
            asleep=True,
            temperature_c=21.0,
            light_on=False,
        ),
    )
    assert calculate_discomfort(
        DiscomfortInputs(interval_duration_hours=1.0, rooms=rooms)
    ) == 0.0


@pytest.mark.parametrize("temperature", (float("inf"), float("-inf"), float("nan")))
def test_discomfort_rejects_non_finite_temperatures(temperature: float) -> None:
    rooms = (_room(temperature_c=temperature),)

    with pytest.raises(ValueError, match="indoor_temperature_c"):
        calculate_discomfort(
            DiscomfortInputs(interval_duration_hours=1.0, rooms=rooms)
        )


def test_discomfort_boundaries_have_zero_deviation() -> None:
    rooms = (
        RoomInterval(
            room_id="living",
            measurements=(
                RoomIntervalMeasurement(0.25, True, False, 20.0, True),
                RoomIntervalMeasurement(0.25, True, False, 23.0, True),
                RoomIntervalMeasurement(0.25, True, True, 17.0, False),
                RoomIntervalMeasurement(0.25, True, True, 20.0, False),
            ),
        ),
    )

    assert calculate_discomfort(
        DiscomfortInputs(interval_duration_hours=1.0, rooms=rooms)
    ) == 0.0


def test_lighting_penalizes_missing_and_unnecessary_equally() -> None:
    rooms = (
        _room(room_id="living", duration_hours=0.5, light_on=False),
        _room(
            room_id="bedroom",
            duration_hours=0.5,
            occupied=False,
            light_on=True,
        ),
    )

    assert calculate_lighting(
        LightingInputs(interval_duration_hours=0.5, rooms=rooms)
    ) == pytest.approx(1.0)


def test_lighting_returns_mismatch_room_hours() -> None:
    rooms = (
        RoomInterval(
            room_id="living",
            measurements=(
                RoomIntervalMeasurement(0.5, True, False, 21.0, False),
                RoomIntervalMeasurement(0.5, True, False, 21.0, True),
            ),
        ),
        _room(
            room_id="bedroom",
            duration_hours=1.0,
            occupied=True,
            light_on=True,
        ),
    )

    assert calculate_lighting(
        LightingInputs(interval_duration_hours=1.0, rooms=rooms)
    ) == pytest.approx(0.5)


def test_lighting_uses_sleep_as_not_needing_light() -> None:
    rooms = (
        _room(
            room_id="living",
            occupied=True,
            asleep=True,
            light_on=True,
        ),
    )

    assert calculate_lighting(
        LightingInputs(interval_duration_hours=1.0, rooms=rooms)
    ) == 1.0


def test_energy_cost_returns_authoritative_variable_cost() -> None:
    assert calculate_energy_cost(
        EnergyCostInputs(variable_electricity_cost_cad=1.25)
    ) == 1.25


@pytest.mark.parametrize("cost", (-0.01, True, float("inf"), float("nan")))
def test_energy_cost_rejects_invalid_values(cost: object) -> None:
    with pytest.raises(ValueError, match="variable_electricity_cost_cad"):
        calculate_energy_cost(EnergyCostInputs(cost))  # type: ignore[arg-type]


def test_equipment_switching_counts_false_to_true_per_unit() -> None:
    inputs = EquipmentSwitchingInputs(
        hvac_units=(
            HvacUnitTransitions(
                unit_id="living",
                transitions=(
                    HvacRunningTransition(BASE_TIME, False, True),
                    HvacRunningTransition(
                        BASE_TIME + timedelta(minutes=5),
                        True,
                        True,
                    ),
                    HvacRunningTransition(
                        BASE_TIME + timedelta(minutes=10),
                        True,
                        False,
                    ),
                    HvacRunningTransition(
                        BASE_TIME + timedelta(minutes=15),
                        False,
                        True,
                    ),
                ),
            ),
            HvacUnitTransitions(
                unit_id="bedroom",
                transitions=(
                    HvacRunningTransition(BASE_TIME, False, True),
                ),
            ),
        )
    )

    assert calculate_equipment_switching(inputs) == 3.0


def test_equipment_switching_does_not_count_running_to_running() -> None:
    inputs = EquipmentSwitchingInputs(
        hvac_units=(
            HvacUnitTransitions(
                unit_id="living",
                transitions=(
                    HvacRunningTransition(BASE_TIME, True, True),
                ),
            ),
        )
    )

    assert calculate_equipment_switching(inputs) == 0.0


def test_raw_reward_components_composes_proposed_rules() -> None:
    inputs = RawRewardIntervalInputs(
        interval_duration_hours=1.0,
        rooms=(
            _room(
                room_id="living",
                temperature_c=24.0,
                light_on=False,
            ),
        ),
        variable_electricity_cost_cad=1.25,
        hvac_units=(
            HvacUnitTransitions(
                unit_id="living",
                transitions=(
                    HvacRunningTransition(BASE_TIME, False, True),
                ),
            ),
        ),
    )

    raw = calculate_raw_reward_components(inputs)

    assert raw.discomfort_penalty == 1.0
    assert raw.lighting_penalty == 1.0
    assert raw.energy_cost == 1.25
    assert raw.equipment_switching_penalty == 1.0


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("interval_duration_hours", 0.0),
        ("interval_duration_hours", float("inf")),
        ("rooms", []),
    ),
)
def test_discomfort_rejects_invalid_interval_inputs(
    field: str,
    value: object,
) -> None:
    values = {
        "interval_duration_hours": 1.0,
        "rooms": (_room(),),
    }
    values[field] = value

    with pytest.raises(ValueError):
        calculate_discomfort(DiscomfortInputs(**values))  # type: ignore[arg-type]


def test_discomfort_rejects_measurements_that_do_not_cover_interval() -> None:
    rooms = (
        RoomInterval(
            room_id="living",
            measurements=(
                RoomIntervalMeasurement(0.5, True, False, 21.0, True),
            ),
        ),
    )

    with pytest.raises(ValueError, match="cover exactly"):
        calculate_discomfort(
            DiscomfortInputs(interval_duration_hours=1.0, rooms=rooms)
        )


def test_discomfort_rejects_duplicate_room_ids() -> None:
    rooms = (_room(room_id="living"), _room(room_id="living"))

    with pytest.raises(ValueError, match="Duplicate room_id"):
        calculate_discomfort(
            DiscomfortInputs(interval_duration_hours=1.0, rooms=rooms)
        )


def test_equipment_switching_rejects_duplicate_unit_and_inconsistent_sequence() -> None:
    duplicate = EquipmentSwitchingInputs(
        hvac_units=(
            HvacUnitTransitions(
                "living",
                (HvacRunningTransition(BASE_TIME, False, True),),
            ),
            HvacUnitTransitions(
                "living",
                (HvacRunningTransition(BASE_TIME, False, True),),
            ),
        )
    )
    inconsistent = EquipmentSwitchingInputs(
        hvac_units=(
            HvacUnitTransitions(
                "living",
                (
                    HvacRunningTransition(BASE_TIME, False, True),
                    HvacRunningTransition(
                        BASE_TIME + timedelta(minutes=5),
                        False,
                        False,
                    ),
                ),
            ),
        )
    )

    with pytest.raises(ValueError, match="Duplicate"):
        calculate_equipment_switching(duplicate)
    with pytest.raises(ValueError, match="inconsistent"):
        calculate_equipment_switching(inconsistent)


def test_equipment_switching_rejects_empty_hvac_units() -> None:
    with pytest.raises(ValueError, match="at least one"):
        calculate_equipment_switching(
            EquipmentSwitchingInputs(hvac_units=())
        )


def test_equipment_switching_accepts_known_unit_with_no_transitions() -> None:
    inputs = EquipmentSwitchingInputs(
        hvac_units=(HvacUnitTransitions("living", ()),)
    )

    assert calculate_equipment_switching(inputs) == 0.0


@pytest.mark.parametrize(
    "transition",
    (
        "not-a-transition",
        HvacRunningTransition(BASE_TIME, True, "yes"),
        HvacRunningTransition("not-a-timestamp", False, True),
    ),
)
def test_equipment_switching_rejects_malformed_transition_records(
    transition: object,
) -> None:
    inputs = EquipmentSwitchingInputs(
        hvac_units=(HvacUnitTransitions("living", (transition,)),)
    )

    with pytest.raises(ValueError):
        calculate_equipment_switching(inputs)


@pytest.mark.parametrize(
    "timestamps",
    (
        (
            BASE_TIME + timedelta(minutes=5),
            BASE_TIME,
        ),
        (
            BASE_TIME,
            BASE_TIME,
        ),
    ),
)
def test_equipment_switching_rejects_non_chronological_records(
    timestamps: tuple[datetime, datetime],
) -> None:
    inputs = EquipmentSwitchingInputs(
        hvac_units=(
            HvacUnitTransitions(
                "living",
                (
                    HvacRunningTransition(
                        timestamps[0],
                        False,
                        True,
                    ),
                    HvacRunningTransition(timestamps[1], True, False),
                ),
            ),
        )
    )

    with pytest.raises(ValueError, match="chronological"):
        calculate_equipment_switching(inputs)


def test_equipment_switching_rejects_naive_timestamp() -> None:
    inputs = EquipmentSwitchingInputs(
        hvac_units=(
            HvacUnitTransitions(
                "living",
                (
                    HvacRunningTransition(
                        datetime(2026, 1, 15),
                        False,
                        True,
                    ),
                ),
            ),
        )
    )

    with pytest.raises(ValueError, match="timezone-aware"):
        calculate_equipment_switching(inputs)


def test_raw_inputs_are_immutable() -> None:
    inputs = RawRewardIntervalInputs(
        interval_duration_hours=1.0,
        rooms=(_room(),),
        variable_electricity_cost_cad=0.0,
        hvac_units=(),
    )

    with pytest.raises(AttributeError):
        inputs.variable_electricity_cost_cad = 1.0  # type: ignore[misc]


def test_reward_version_is_available() -> None:
    assert REWARD_VERSION == "reward-v1"


def test_raw_reward_components_are_compatible_with_aggregation() -> None:
    inputs = RawRewardIntervalInputs(
        interval_duration_hours=1.0,
        rooms=(_room(),),
        variable_electricity_cost_cad=0.5,
        hvac_units=(),
    )

    with pytest.raises(ValueError, match="at least one"):
        calculate_raw_reward_components(inputs)

    valid_inputs = RawRewardIntervalInputs(
        interval_duration_hours=1.0,
        rooms=(_room(),),
        variable_electricity_cost_cad=0.5,
        hvac_units=(
            HvacUnitTransitions(
                "living",
                (HvacRunningTransition(BASE_TIME, False, True),),
            ),
        ),
    )
    raw = calculate_raw_reward_components(valid_inputs)
    breakdown = calculate_reward(raw)

    assert breakdown.discomfort.raw_value == 0.0
    assert breakdown.lighting.raw_value == 0.0
    assert breakdown.energy_cost.raw_value == 0.5
    assert breakdown.equipment_switching.raw_value == 1.0


def test_diagnostic_reward_uses_explicit_reward_inputs() -> None:
    valid_inputs = RawRewardIntervalInputs(
        interval_duration_hours=1.0,
        rooms=(_room(),),
        variable_electricity_cost_cad=0.5,
        hvac_units=(
            HvacUnitTransitions(
                "living",
                (HvacRunningTransition(BASE_TIME, False, True),),
            ),
        ),
    )
    raw = calculate_raw_reward_components(valid_inputs)

    assert calculate_reward(raw).reward == pytest.approx(
        -(0.0 + 0.5 * 0.3 + 0.0 + 1.0 / 2.0 * 0.1)
    )


def test_diagnostic_reward_rejects_wrong_input_type() -> None:
    with pytest.raises(TypeError, match="RawRewardIntervalInputs"):
        calculate_raw_reward_components(object())  # type: ignore[arg-type]


def test_simulator_reward_measurements_convert_without_fabrication() -> None:
    transition = HVACTransition(
        timestamp=BASE_TIME,
        was_running=False,
        is_running=True,
    )
    measurements = RewardIntervalMeasurements(
        interval_duration_hours=1.0,
        rooms=(
            RoomIntervalMeasurements(
                room_id="living",
                measurements=(
                    RoomMeasurement(
                        duration_hours=1.0,
                        occupied=True,
                        asleep=False,
                        indoor_temperature_c=24.0,
                        light_on=False,
                    ),
                ),
            ),
        ),
        variable_electricity_cost_cad=0.5,
        hvac_units=(
            HVACUnitMeasurements(
                unit_id="living_hvac",
                transitions=(transition,),
            ),
        ),
    )

    inputs = convert_simulator_reward_measurements(measurements)

    assert inputs.interval_duration_hours == 1.0
    assert inputs.rooms[0].room_id == "living"
    assert inputs.rooms[0].measurements[0].duration_hours == 1.0
    assert inputs.rooms[0].measurements[0].occupied is True
    assert inputs.rooms[0].measurements[0].asleep is False
    assert inputs.rooms[0].measurements[0].indoor_temperature_c == 24.0
    assert inputs.rooms[0].measurements[0].light_on is False
    assert inputs.variable_electricity_cost_cad == 0.5
    assert inputs.hvac_units[0].unit_id == "living_hvac"
    assert inputs.hvac_units[0].transitions[0].timestamp is BASE_TIME


def test_simulator_reward_adapter_supports_empty_transition_tuple() -> None:
    measurements = RewardIntervalMeasurements(
        interval_duration_hours=1.0,
        rooms=(
            RoomIntervalMeasurements(
                room_id="living",
                measurements=(
                    RoomMeasurement(
                        duration_hours=1.0,
                        occupied=True,
                        asleep=False,
                        indoor_temperature_c=21.0,
                        light_on=True,
                    ),
                ),
            ),
        ),
        variable_electricity_cost_cad=0.0,
        hvac_units=(HVACUnitMeasurements("living_hvac", ()),),
    )

    inputs = convert_simulator_reward_measurements(measurements)

    assert inputs.hvac_units[0].transitions == ()
    assert calculate_equipment_switching(
        EquipmentSwitchingInputs(hvac_units=inputs.hvac_units)
    ) == 0.0


def test_simulator_reward_input_builder_uses_step_measurements() -> None:
    simulator = SmartHomeSimulator(
        room_configs={
            "living": RoomDynamicsConfig(2.0, 100000.0, 2000.0, 2000.0),
            "bedroom": RoomDynamicsConfig(2.0, 100000.0, 2000.0, 2000.0),
        },
        schedule=HouseholdSchedule(
            HouseholdScheduleConfig("working_weekday", "UTC")
        ),
        tariff=ElectricityTariff(rate_cad_per_kwh=0.2),
        initial_timestamp=BASE_TIME,
        initial_outdoor_temperature_c=5.0,
        step_duration_minutes=60,
    )
    simulator.reset(seed=1)
    step_result = simulator.step({})
    info = step_result[4]

    inputs = simulator_reward_input_builder(None, None, step_result)
    raw = calculate_raw_reward_components(inputs)
    reward = calculate_reward(raw).reward

    assert raw.energy_cost == pytest.approx(
        info["variable_electricity_cost_cad"]
    )
    assert raw.equipment_switching_penalty == 0.0
    assert reward == pytest.approx(info["reward_components"]["reward"])


@pytest.mark.parametrize(
    "step_result",
    (
        {},
        {"info": {}},
        {"info": {"reward_measurements": object()}},
    ),
)
def test_simulator_reward_input_builder_rejects_missing_or_invalid_data(
    step_result: object,
) -> None:
    with pytest.raises((TypeError, RuntimeError)):
        simulator_reward_input_builder(None, None, step_result)
