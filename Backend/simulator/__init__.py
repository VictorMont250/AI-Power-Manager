"""Reusable Smart Home Simulator package."""

from .dynamics import (
    RoomDynamicsConfig,
    RoomThermalState,
    advance_room_temperature,
    calculate_emergency_heating,
    calculate_hvac_running,
    calculate_temperature_change,
)
from .energy import (
    ElectricityTariff,
    EnergyConsumption,
    EnergyCost,
    calculate_energy_cost,
    calculate_equipment_consumption,
    calculate_variable_cost,
)
from .measurements import (
    HVACTransition,
    HVACUnitMeasurements,
    RewardIntervalMeasurements,
    RoomIntervalMeasurements,
    RoomMeasurement,
)
from .reward import (
    DISCOMFORT_SCALE,
    DISCOMFORT_WEIGHT,
    ENERGY_COST_SCALE,
    ENERGY_COST_WEIGHT,
    EQUIPMENT_SWITCHING_SCALE,
    EQUIPMENT_SWITCHING_WEIGHT,
    LIGHTING_SCALE,
    LIGHTING_WEIGHT,
    REWARD_VERSION,
    RewardV1Breakdown,
    calculate_reward_v1,
)
from .schedules import (
    HouseholdSchedule,
    HouseholdScheduleConfig,
    RoomActivity,
    RoomActivitySegment,
)
from .simulator import SmartHomeSimulator
from .state import HVACState, HouseState, RoomState

__all__ = [
    "ElectricityTariff",
    "DISCOMFORT_SCALE",
    "DISCOMFORT_WEIGHT",
    "EnergyConsumption",
    "EnergyCost",
    "ENERGY_COST_SCALE",
    "ENERGY_COST_WEIGHT",
    "HVACState",
    "HVACTransition",
    "HVACUnitMeasurements",
    "EQUIPMENT_SWITCHING_SCALE",
    "EQUIPMENT_SWITCHING_WEIGHT",
    "HouseState",
    "HouseholdSchedule",
    "HouseholdScheduleConfig",
    "LIGHTING_SCALE",
    "LIGHTING_WEIGHT",
    "RewardIntervalMeasurements",
    "RoomActivity",
    "RoomActivitySegment",
    "RoomDynamicsConfig",
    "RoomIntervalMeasurements",
    "RoomMeasurement",
    "RoomState",
    "RoomThermalState",
    "REWARD_VERSION",
    "RewardV1Breakdown",
    "SmartHomeSimulator",
    "advance_room_temperature",
    "calculate_energy_cost",
    "calculate_emergency_heating",
    "calculate_equipment_consumption",
    "calculate_hvac_running",
    "calculate_reward_v1",
    "calculate_temperature_change",
    "calculate_variable_cost",
]