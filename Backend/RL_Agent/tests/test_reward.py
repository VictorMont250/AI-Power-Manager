from dataclasses import FrozenInstanceError

import pytest

from rl_agent.reward import (
    DISCOMFORT_SCALE,
    DISCOMFORT_WEIGHT,
    ENERGY_COST_SCALE,
    ENERGY_COST_WEIGHT,
    EQUIPMENT_SWITCHING_SCALE,
    EQUIPMENT_SWITCHING_WEIGHT,
    LIGHTING_SCALE,
    LIGHTING_WEIGHT,
    RewardComponentInputs,
    calculate_reward,
)


def test_calculates_approved_weights_scales_and_aggregate() -> None:
    inputs = RewardComponentInputs(
        discomfort_penalty=4.0,
        energy_cost=2.0,
        lighting_penalty=3.0,
        equipment_switching_penalty=4.0,
    )

    breakdown = calculate_reward(inputs)

    assert breakdown.discomfort.raw_value == 4.0
    assert breakdown.discomfort.normalized_value == 4.0 / DISCOMFORT_SCALE
    assert breakdown.discomfort.weighted_value == (
        4.0 / DISCOMFORT_SCALE * DISCOMFORT_WEIGHT
    )
    assert breakdown.energy_cost.normalized_value == 2.0 / ENERGY_COST_SCALE
    assert breakdown.energy_cost.weighted_value == (
        2.0 / ENERGY_COST_SCALE * ENERGY_COST_WEIGHT
    )
    assert breakdown.lighting.normalized_value == 3.0 / LIGHTING_SCALE
    assert breakdown.lighting.weighted_value == (
        3.0 / LIGHTING_SCALE * LIGHTING_WEIGHT
    )
    assert breakdown.equipment_switching.normalized_value == (
        4.0 / EQUIPMENT_SWITCHING_SCALE
    )
    assert breakdown.equipment_switching.weighted_value == (
        4.0 / EQUIPMENT_SWITCHING_SCALE * EQUIPMENT_SWITCHING_WEIGHT
    )
    assert breakdown.reward == pytest.approx(
        -(
            4.0 / DISCOMFORT_SCALE * DISCOMFORT_WEIGHT
            + 2.0 / ENERGY_COST_SCALE * ENERGY_COST_WEIGHT
            + 3.0 / LIGHTING_SCALE * LIGHTING_WEIGHT
            + 4.0 / EQUIPMENT_SWITCHING_SCALE * EQUIPMENT_SWITCHING_WEIGHT
        )
    )


def test_does_not_clip_normalized_components() -> None:
    breakdown = calculate_reward(
        RewardComponentInputs(
            discomfort_penalty=10.0,
            energy_cost=5.0,
            lighting_penalty=4.0,
            equipment_switching_penalty=8.0,
        )
    )

    assert breakdown.discomfort.normalized_value == 5.0
    assert breakdown.energy_cost.normalized_value == 5.0
    assert breakdown.lighting.normalized_value == 4.0
    assert breakdown.equipment_switching.normalized_value == 4.0
    assert breakdown.reward == pytest.approx(-5.0 - 1.5 - 2.0 - 0.4)


def test_components_are_separate_and_inspectable() -> None:
    breakdown = calculate_reward(
        RewardComponentInputs(
            discomfort_penalty=2.0,
            energy_cost=1.0,
            lighting_penalty=0.5,
            equipment_switching_penalty=2.0,
        )
    )

    assert breakdown.discomfort.raw_value == 2.0
    assert breakdown.energy_cost.raw_value == 1.0
    assert breakdown.lighting.raw_value == 0.5
    assert breakdown.equipment_switching.raw_value == 2.0


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("discomfort_penalty", True),
        ("energy_cost", float("inf")),
        ("lighting_penalty", float("-inf")),
        ("equipment_switching_penalty", float("nan")),
    ),
)
def test_rejects_invalid_raw_component_values(field: str, value: object) -> None:
    values = {
        "discomfort_penalty": 0.0,
        "energy_cost": 0.0,
        "lighting_penalty": 0.0,
        "equipment_switching_penalty": 0.0,
    }
    values[field] = value

    with pytest.raises(ValueError, match=field):
        calculate_reward(RewardComponentInputs(**values))


def test_requires_all_raw_components() -> None:
    with pytest.raises(TypeError):
        RewardComponentInputs(discomfort_penalty=0.0)  # type: ignore[call-arg]


def test_inputs_are_immutable() -> None:
    inputs = RewardComponentInputs(0.0, 0.0, 0.0, 0.0)

    with pytest.raises(FrozenInstanceError):
        inputs.energy_cost = 1.0  # type: ignore[misc]
