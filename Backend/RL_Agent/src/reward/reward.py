"""Apply the MVP-approved reward aggregate to authoritative raw components.

The MVP approves the four component slots, weights, normalization scales, and
no-clipping rule. It does not approve formulas for calculating the raw
components. This module therefore accepts all four raw values explicitly and
does not provide mock, API, comfort-band, tariff, or equipment-event defaults.
"""

from dataclasses import dataclass
from math import isfinite
from numbers import Real


DISCOMFORT_WEIGHT = 1.0
ENERGY_COST_WEIGHT = 0.3
LIGHTING_WEIGHT = 0.5
EQUIPMENT_SWITCHING_WEIGHT = 0.1

REWARD_VERSION = "reward-v1"

DISCOMFORT_SCALE = 2.0
ENERGY_COST_SCALE = 1.0
LIGHTING_SCALE = 1.0
EQUIPMENT_SWITCHING_SCALE = 2.0


@dataclass(frozen=True)
class RewardComponentInputs:
    """Raw component values supplied by an approved simulator contract."""

    discomfort_penalty: float
    energy_cost: float
    lighting_penalty: float
    equipment_switching_penalty: float


@dataclass(frozen=True)
class RewardComponent:
    """One raw, normalized, and weighted reward component."""

    raw_value: float
    normalized_value: float
    weighted_value: float


@dataclass(frozen=True)
class RewardBreakdown:
    """Separately inspectable MVP reward components and scalar reward."""

    discomfort: RewardComponent
    energy_cost: RewardComponent
    lighting: RewardComponent
    equipment_switching: RewardComponent
    reward: float


def _finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _component(
    raw_value: object,
    *,
    name: str,
    scale: float,
    weight: float,
) -> RewardComponent:
    raw = _finite_number(raw_value, name)
    normalized = raw / scale
    return RewardComponent(
        raw_value=raw,
        normalized_value=normalized,
        weighted_value=weight * normalized,
    )


def calculate_reward(inputs: RewardComponentInputs) -> RewardBreakdown:
    """Calculate the approved aggregate without clipping or extra penalties.

    ``inputs`` must contain authoritative raw component values. The raw
    component formulas are intentionally outside this module and remain pending
    approval.
    """
    if not isinstance(inputs, RewardComponentInputs):
        raise TypeError("inputs must be RewardComponentInputs")

    discomfort = _component(
        inputs.discomfort_penalty,
        name="discomfort_penalty",
        scale=DISCOMFORT_SCALE,
        weight=DISCOMFORT_WEIGHT,
    )
    energy_cost = _component(
        inputs.energy_cost,
        name="energy_cost",
        scale=ENERGY_COST_SCALE,
        weight=ENERGY_COST_WEIGHT,
    )
    lighting = _component(
        inputs.lighting_penalty,
        name="lighting_penalty",
        scale=LIGHTING_SCALE,
        weight=LIGHTING_WEIGHT,
    )
    equipment_switching = _component(
        inputs.equipment_switching_penalty,
        name="equipment_switching_penalty",
        scale=EQUIPMENT_SWITCHING_SCALE,
        weight=EQUIPMENT_SWITCHING_WEIGHT,
    )

    reward = -(
        discomfort.weighted_value
        + energy_cost.weighted_value
        + lighting.weighted_value
        + equipment_switching.weighted_value
    )
    return RewardBreakdown(
        discomfort=discomfort,
        energy_cost=energy_cost,
        lighting=lighting,
        equipment_switching=equipment_switching,
        reward=reward,
    )
