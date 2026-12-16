from collections.abc import Callable, Mapping
from copy import deepcopy
from math import cos, pi, sin
from typing import Any

import numpy as np
import pytest

from rl_agent.env.observation_mapper import (
    CONTINUOUS_FEATURES,
    FEATURE_ORDER,
    ObservationMapper,
)
from rl_agent.env.smart_home_env import SmartHomeEnv

State = dict[str, Any]
StateMutator = Callable[[State], None]


def make_state() -> State:
    return {
        "schemaVersion": "house-state-v1",
        "simulation": {
            "step": 42,
            "timestamp": "2026-01-15T07:00:00-04:00",
            "timeZone": "America/Halifax",
            "timeStepMinutes": 60,
            "outdoorTempC": -4.5,
        },
        "electricity": {"pricePerKwh": 0.19, "currency": "CAD"},
        "household": {"anyoneHome": True},
        "rooms": {
            "living": {
                "occupied": False,
                "indoorTempC": 18.7,
                "lightOn": False,
                "hvac": {"mode": "heat", "targetC": 20.0, "running": True},
            },
            "bedroom": {
                "occupied": True,
                "indoorTempC": 18.2,
                "lightOn": True,
                "hvac": {"mode": "off", "targetC": 19.5, "running": False},
            },
        },
    }


def make_mapper(
    means: dict[str, float] | None = None,
    standard_deviations: dict[str, float] | None = None,
) -> ObservationMapper:
    return ObservationMapper(
        normalization_means=(
            means if means is not None else {name: 0.0 for name in CONTINUOUS_FEATURES}
        ),
        normalization_stds=(
            standard_deviations
            if standard_deviations is not None
            else {name: 1.0 for name in CONTINUOUS_FEATURES}
        ),
    )


def test_maps_features_in_manifest_order_to_float32_vector() -> None:
    mapper = make_mapper()

    observation = mapper(make_state())

    expected = np.array(
        [
            sin(2 * pi * 7 / 24),
            cos(2 * pi * 7 / 24),
            1.0,
            -4.5,
            0.19,
            0.0,
            18.7,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            20.0,
            1.0,
            1.0,
            18.2,
            1.0,
            1.0,
            0.0,
            0.0,
            0.0,
            19.5,
            0.0,
        ],
        dtype=np.float32,
    )

    assert FEATURE_ORDER[0] == "hour_sin"
    assert FEATURE_ORDER[-1] == "bedroom_hvac_running"
    assert observation.shape == (23,)
    assert observation.dtype == np.float32
    np.testing.assert_allclose(observation, expected, rtol=1e-6, atol=1e-6)


def test_normalizes_continuous_features_and_handles_zero_variance() -> None:
    means = {name: 0.0 for name in CONTINUOUS_FEATURES}
    standard_deviations = {name: 1.0 for name in CONTINUOUS_FEATURES}
    means["outdoor_temp_c"] = -5.0
    standard_deviations["outdoor_temp_c"] = 2.0
    means["electricity_price_cad_per_kwh"] = 0.19
    standard_deviations["electricity_price_cad_per_kwh"] = 0.0

    observation = make_mapper(means, standard_deviations)(make_state())

    assert observation[3] == pytest.approx(0.25)
    assert observation[4] == pytest.approx(0.0)


def test_mapping_is_deterministic_and_ignores_excluded_fields() -> None:
    mapper = make_mapper()
    state = make_state()

    first = mapper(state)
    state["simulation"]["step"] = 900
    state["futureOccupancy"] = {"living": True}
    state["evaluation"] = {"comfortScore": 99.0, "finalBill": 123.0}
    second = mapper(state)

    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first, mapper(make_state()))


def change_schema_version(state: State) -> None:
    state["schemaVersion"] = "house-state-v2"


def remove_price(state: State) -> None:
    state["electricity"].pop("pricePerKwh")


def remove_time_step(state: State) -> None:
    state["simulation"].pop("timeStepMinutes")


def set_occupied_to_integer(state: State) -> None:
    state["rooms"]["living"]["occupied"] = 1


def set_invalid_hvac_mode(state: State) -> None:
    state["rooms"]["living"]["hvac"]["mode"] = "fan"


def set_indoor_temperature_out_of_range(state: State) -> None:
    state["rooms"]["bedroom"]["indoorTempC"] = 50.1


def set_target_off_increment_grid(state: State) -> None:
    state["rooms"]["living"]["hvac"]["targetC"] = 20.25


def set_price_out_of_range(state: State) -> None:
    state["electricity"]["pricePerKwh"] = 2.01


def remove_timestamp_offset(state: State) -> None:
    state["simulation"]["timestamp"] = "2026-01-15T07:00:00"


def set_unknown_time_zone(state: State) -> None:
    state["simulation"]["timeZone"] = "Not/A_Zone"


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (change_schema_version, "schemaVersion"),
        (remove_price, "pricePerKwh"),
        (remove_time_step, "timeStepMinutes"),
        (set_occupied_to_integer, "occupied"),
        (set_invalid_hvac_mode, "hvac.mode"),
        (set_indoor_temperature_out_of_range, "indoorTempC"),
        (set_target_off_increment_grid, "increment grid"),
        (set_price_out_of_range, "pricePerKwh"),
        (remove_timestamp_offset, "UTC offset"),
        (set_unknown_time_zone, "timeZone"),
    ],
)
def test_rejects_invalid_or_missing_source_values(
    mutate: StateMutator,
    message: str,
) -> None:
    state = make_state()
    mutate(state)

    with pytest.raises(ValueError, match=message):
        make_mapper()(state)


def test_rejects_missing_nested_room_and_unsupported_currency() -> None:
    missing_room = make_state()
    missing_room["rooms"].pop("bedroom")
    with pytest.raises(ValueError, match="rooms.bedroom"):
        make_mapper()(missing_room)

    unsupported_currency = make_state()
    unsupported_currency["electricity"]["currency"] = "USD"
    with pytest.raises(ValueError, match="currency"):
        make_mapper()(unsupported_currency)


def test_normalization_statistics_must_cover_exactly_continuous_features() -> None:
    means = {name: 0.0 for name in CONTINUOUS_FEATURES}
    means.pop("hour_sin")
    standard_deviations = {name: 1.0 for name in CONTINUOUS_FEATURES}

    with pytest.raises(ValueError, match="normalization means keys"):
        ObservationMapper(means, standard_deviations)


class DictStateSimulator:
    def __init__(self, state: State) -> None:
        self.state = deepcopy(state)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> tuple[State, dict[str, Any]]:
        del seed, options
        return self.state, {}

    def step(
        self, command: Any
    ) -> tuple[State, float, bool, bool, dict[str, Any]]:
        del command
        return self.state, 0.0, False, False, {}


def test_smart_home_env_uses_mapper_through_observation_builder() -> None:
    config: dict[str, Any] = {
        "environment": {
            "name": "SmartHomeEnv",
            "version": "test",
            "observation_schema_version": "observation-v1",
            "action_schema_version": "test-action",
            "reward_schema_version": "test-reward",
            "max_episode_steps": 10,
        },
        "observation": {"size": 23, "low": float("-inf"), "high": float("inf")},
        "action": {"size": 1},
    }
    env = SmartHomeEnv(
        config=config,
        simulator=DictStateSimulator(make_state()),
        observation_builder=make_mapper(),
    )

    observation, info = env.reset()
    next_observation, _, _, _, _ = env.step(0)

    assert observation.shape == (23,)
    assert observation.dtype == np.float32
    assert info["observation_schema_version"] == "observation-v1"
    np.testing.assert_array_equal(observation, next_observation)
