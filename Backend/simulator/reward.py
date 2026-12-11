"""Approved reward-v1 calculation for simulator intervals."""

from dataclasses import dataclass

from .measurements import RewardIntervalMeasurements


REWARD_VERSION = "reward-v1"

DISCOMFORT_WEIGHT = 1.0
ENERGY_COST_WEIGHT = 0.3
LIGHTING_WEIGHT = 0.5
EQUIPMENT_SWITCHING_WEIGHT = 0.1

DISCOMFORT_SCALE = 2.0
ENERGY_COST_SCALE = 1.0
LIGHTING_SCALE = 1.0
EQUIPMENT_SWITCHING_SCALE = 2.0


@dataclass(frozen=True)
class RewardV1Breakdown:
    """Separately inspectable reward-v1 raw components and scalar reward."""

    discomfort_penalty: float
    energy_cost: float
    lighting_penalty: float
    equipment_switching_penalty: float
    reward: float

    def to_info(self) -> dict[str, float]:
        """Return a diagnostic mapping for simulator step info."""

        return {
            "discomfort_penalty": self.discomfort_penalty,
            "energy_cost": self.energy_cost,
            "lighting_penalty": self.lighting_penalty,
            "equipment_switching_penalty": (
                self.equipment_switching_penalty
            ),
            "reward": self.reward,
        }


def calculate_reward_v1(
    measurements: RewardIntervalMeasurements,
) -> RewardV1Breakdown:
    """Calculate the approved scalar reward from authoritative measurements."""

    if not isinstance(measurements, RewardIntervalMeasurements):
        raise TypeError("measurements must be RewardIntervalMeasurements")

    discomfort_penalty = 0.0
    lighting_penalty = 0.0
    for room in measurements.rooms:
        for measurement in room.measurements:
            if measurement.occupied:
                if measurement.asleep:
                    minimum = 17.0
                    maximum = 20.0
                else:
                    minimum = 20.0
                    maximum = 23.0
                temperature = measurement.indoor_temperature_c
                deviation = max(
                    minimum - temperature,
                    temperature - maximum,
                    0.0,
                )
                discomfort_penalty += (
                    deviation * measurement.duration_hours
                )

            lighting_needed = (
                measurement.occupied and not measurement.asleep
            )
            if measurement.light_on != lighting_needed:
                lighting_penalty += measurement.duration_hours

    equipment_switching_penalty = 0.0
    for unit in measurements.hvac_units:
        for transition in unit.transitions:
            if not transition.was_running and transition.is_running:
                equipment_switching_penalty += 1.0

    reward = -(
        DISCOMFORT_WEIGHT
        * discomfort_penalty
        / DISCOMFORT_SCALE
        + ENERGY_COST_WEIGHT
        * measurements.variable_electricity_cost_cad
        / ENERGY_COST_SCALE
        + LIGHTING_WEIGHT
        * lighting_penalty
        / LIGHTING_SCALE
        + EQUIPMENT_SWITCHING_WEIGHT
        * equipment_switching_penalty
        / EQUIPMENT_SWITCHING_SCALE
    )

    return RewardV1Breakdown(
        discomfort_penalty=discomfort_penalty,
        energy_cost=measurements.variable_electricity_cost_cad,
        lighting_penalty=lighting_penalty,
        equipment_switching_penalty=equipment_switching_penalty,
        reward=reward,
    )
