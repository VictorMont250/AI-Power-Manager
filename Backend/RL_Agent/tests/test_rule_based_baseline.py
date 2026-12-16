from collections.abc import Callable
from math import cos, pi, sin

import numpy as np
import pytest

from rl_agent.baseline import (
    ACTION_DIMS,
    ACTION_ORDER,
    NormalRoomTargets,
    RuleBasedBaseline,
    RuleBasedBaselineConfig,
)
from rl_agent.env.observation_mapper import CONTINUOUS_FEATURES, FEATURE_ORDER

ObservationMutation = Callable[[np.ndarray], np.ndarray]


def _normalization_statistics(
    means: dict[str, float] | None = None,
    standard_deviations: dict[str, float] | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    return (
        means if means is not None else {name: 0.0 for name in CONTINUOUS_FEATURES},
        (
            standard_deviations
            if standard_deviations is not None
            else {name: 1.0 for name in CONTINUOUS_FEATURES}
        ),
    )


def _make_observation(
    *,
    hour: float = 7.0,
    anyone_home: bool = True,
    living: tuple[bool, float, bool, str, bool] = (
        True,
        19.0,
        False,
        "off",
        False,
    ),
    bedroom: tuple[bool, float, bool, str, bool] = (
        False,
        20.0,
        True,
        "auto",
        True,
    ),
    means: dict[str, float] | None = None,
    standard_deviations: dict[str, float] | None = None,
) -> np.ndarray:
    normalization_means, normalization_stds = _normalization_statistics(
        means, standard_deviations
    )
    raw = np.zeros(len(FEATURE_ORDER), dtype=np.float64)
    raw[FEATURE_ORDER.index("hour_sin")] = sin(2 * pi * hour / 24)
    raw[FEATURE_ORDER.index("hour_cos")] = cos(2 * pi * hour / 24)
    raw[FEATURE_ORDER.index("anyone_home")] = float(anyone_home)
    raw[FEATURE_ORDER.index("outdoor_temp_c")] = -4.5
    raw[FEATURE_ORDER.index("electricity_price_cad_per_kwh")] = 0.19

    for room_id, room_values in (("living", living), ("bedroom", bedroom)):
        occupied, temperature, light_on, mode, running = room_values
        raw[FEATURE_ORDER.index(f"{room_id}_occupied")] = float(occupied)
        raw[FEATURE_ORDER.index(f"{room_id}_indoor_temp_c")] = temperature
        raw[FEATURE_ORDER.index(f"{room_id}_light_on")] = float(light_on)
        for mode_name in ("off", "heat", "cool", "auto"):
            raw[FEATURE_ORDER.index(f"{room_id}_hvac_mode_{mode_name}")] = float(
                mode == mode_name
            )
        raw[FEATURE_ORDER.index(f"{room_id}_hvac_target_c")] = 20.0
        raw[FEATURE_ORDER.index(f"{room_id}_hvac_running")] = float(running)

    normalized = raw.copy()
    for feature_name in CONTINUOUS_FEATURES:
        index = FEATURE_ORDER.index(feature_name)
        standard_deviation = normalization_stds[feature_name]
        divisor = standard_deviation if standard_deviation != 0.0 else 1.0
        normalized[index] = (
            raw[index] - normalization_means[feature_name]
        ) / divisor
    return normalized.astype(np.float32)


def _make_policy(
    config: RuleBasedBaselineConfig | None = None,
    means: dict[str, float] | None = None,
    standard_deviations: dict[str, float] | None = None,
) -> RuleBasedBaseline:
    normalization_means, normalization_stds = _normalization_statistics(
        means, standard_deviations
    )
    return RuleBasedBaseline(
        normalization_means=normalization_means,
        normalization_stds=normalization_stds,
        config=config,
    )


def test_default_policy_matches_api_rules_and_provisional_ppo_action_space() -> None:
    policy = _make_policy()
    observation = _make_observation()

    action, recurrent_state = policy.predict(observation, deterministic=True)

    assert recurrent_state is None
    assert tuple(policy.action_space.nvec) == ACTION_DIMS
    assert ACTION_ORDER == (
        "living_light",
        "living_hvac_mode",
        "living_setpoint",
        "bedroom_light",
        "bedroom_hvac_mode",
        "bedroom_setpoint",
    )
    assert policy.action_space.contains(action)
    # Living is occupied: 21 °C and light on. Bedroom is empty: 2 °C setback.
    np.testing.assert_array_equal(action, np.array([1, 1, 10, 0, 2, 4]))


def test_away_floor_and_hvac_deadband_preserve_running_mode() -> None:
    policy = _make_policy()
    observation = _make_observation(
        hour=3,
        anyone_home=False,
        living=(False, 16.4, False, "heat", True),
        bedroom=(False, 16.5, False, "auto", False),
    )

    action, _ = policy.predict(observation)

    # Both targets use the 16 °C away floor. At the deadband boundary, HVAC
    # stays off when it was not already running.
    np.testing.assert_array_equal(action, np.array([0, 1, 0, 0, 0, 0]))


def test_nighttime_targets_and_lighting_hours_match_api_defaults() -> None:
    policy = _make_policy()
    observation = _make_observation(
        hour=23,
        anyone_home=True,
        living=(True, 19.0, True, "off", False),
        bedroom=(True, 18.0, True, "off", False),
    )

    action, _ = policy.predict(observation)

    # Night targets are 19 C and 18 C; both rooms' configured lights are off.
    np.testing.assert_array_equal(action, np.array([0, 0, 6, 0, 0, 4]))


def test_custom_targets_setback_lighting_hours_and_deadband_are_applied() -> None:
    config = RuleBasedBaselineConfig(
        normal_targets_c={
            "living": NormalRoomTargets(day_c=22.0, night_c=20.0),
            "bedroom": NormalRoomTargets(day_c=24.0, night_c=22.0),
        },
        occupancy_setback_c=1.5,
        away_floor_c=16.0,
        lighting_hours={"living": frozenset({12}), "bedroom": frozenset()},
        hvac_deadband_c=1.0,
    )
    policy = _make_policy(config)
    observation = _make_observation(
        hour=12,
        anyone_home=True,
        living=(True, 21.2, False, "cool", True),
        bedroom=(False, 24.0, True, "off", False),
    )

    action, _ = policy.predict(observation)

    np.testing.assert_array_equal(action, np.array([1, 2, 12, 0, 2, 13]))


def test_policy_accepts_batches_and_uses_supplied_mapper_normalization() -> None:
    means = {name: 0.0 for name in CONTINUOUS_FEATURES}
    standard_deviations = {name: 2.0 for name in CONTINUOUS_FEATURES}
    means["living_indoor_temp_c"] = 10.0
    means["hour_sin"] = 0.25
    policy = _make_policy(
        means=means,
        standard_deviations=standard_deviations,
    )
    first = _make_observation(
        means=means,
        standard_deviations=standard_deviations,
    )
    second = _make_observation(
        hour=18,
        anyone_home=True,
        living=(False, 20.0, True, "heat", True),
        bedroom=(True, 17.0, False, "off", False),
        means=means,
        standard_deviations=standard_deviations,
    )

    actions, recurrent_state = policy.predict(np.stack((first, second)))

    assert recurrent_state is None
    assert actions.shape == (2, 6)
    assert actions.dtype == np.int64
    assert all(policy.action_space.contains(action) for action in actions)
    np.testing.assert_array_equal(actions[0], np.array([1, 1, 10, 0, 2, 4]))


def _truncate_observation(observation: np.ndarray) -> np.ndarray:
    return observation[:-1]


def _make_observation_non_finite(observation: np.ndarray) -> np.ndarray:
    return np.full_like(observation, np.nan)


def _make_mode_invalid(observation: np.ndarray) -> np.ndarray:
    return _set_features(observation, "living_hvac_mode_off", 0.5)


def _make_time_invalid(observation: np.ndarray) -> np.ndarray:
    return _set_features(observation, "hour_sin", 0.0, "hour_cos", 0.0)


def _set_features(
    observation: np.ndarray,
    first_name: str,
    first_value: float,
    second_name: str | None = None,
    second_value: float | None = None,
) -> np.ndarray:
    updated = observation.copy()
    updated[FEATURE_ORDER.index(first_name)] = first_value
    if second_name is not None and second_value is not None:
        updated[FEATURE_ORDER.index(second_name)] = second_value
    return updated


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (_truncate_observation, "23 features"),
        (_make_observation_non_finite, "finite values"),
        (_make_mode_invalid, "must be 0 or 1"),
        (_make_time_invalid, "valid time of day"),
    ],
)
def test_rejects_invalid_policy_observations(
    mutate: ObservationMutation,
    message: str,
) -> None:
    observation = mutate(_make_observation())

    with pytest.raises(ValueError, match=message):
        _make_policy().predict(observation)


def test_rejects_unrepresentable_configuration_values() -> None:
    with pytest.raises(ValueError, match="action grid"):
        RuleBasedBaselineConfig(
            normal_targets_c={
                "living": NormalRoomTargets(day_c=21.25, night_c=19.0),
                "bedroom": NormalRoomTargets(day_c=20.0, night_c=18.0),
            }
        )

    with pytest.raises(ValueError, match="lighting_hours"):
        RuleBasedBaselineConfig(
            lighting_hours={"living": frozenset({24}), "bedroom": frozenset()}
        )


def test_rejects_incompatible_normalization_statistics() -> None:
    means, standard_deviations = _normalization_statistics()
    means.pop("hour_sin")

    with pytest.raises(ValueError, match="exactly match continuous features"):
        RuleBasedBaseline(means, standard_deviations)
