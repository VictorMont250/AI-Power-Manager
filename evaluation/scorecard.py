"""Scorecard computation for AI Power Manager evaluation (scorecard-v1).

Turns a recorded trajectory into the metrics defined in ``scorecard.md``,
using the approved reward from ``evaluation/README.md`` and
``evaluation_manifest.yaml``:

- weights: discomfort 1.0, energy 0.3, lighting 0.5, switching 0.1
- normalization: discomfort 2 degC*h, energy 1 CAD, lighting 1 room-hour,
  switching 2 starts
- no clipping; invalid actions are rejected atomically by the simulator and
  are counted here, but are not a reward term
- comfort bands: occupied 20-23 degC, sleeping 17-20 degC,
  unoccupied/away minimum 15 degC (no maximum); absolute minimum 15 degC

Input contract
--------------
``compute_scorecard`` takes an iterable of step records (dicts), one per
simulator step, with these fields (see ``required_data.md``):

- ``dt_hours`` (float, optional, default 1.0): length of the step in hours.
- ``rooms`` (dict): room name -> dict with
    - ``temp_c`` (float): indoor temperature at the step.
    - ``occupancy`` (str): "occupied", "sleeping", or "unoccupied"
      ("away" is accepted as an alias for "unoccupied").
    - ``light_on`` (bool).
    - ``hvac_mode`` (str): "off", "heat", "cool", or "fan".
- ``energy_kwh`` (float): energy used during the step.
- ``electricity_price_cad_per_kwh`` (float): price during the step. Always
  recorded in evaluation data, even if the agent does not see it.
- ``energy_cost_cad`` (float, optional): if present, used as-is; otherwise
  computed as ``energy_kwh * electricity_price_cad_per_kwh``.
- ``invalid_action`` (bool, optional, default False): the policy's action
  was rejected at this step.

Discomfort is accumulated per room: degrees outside the comfort band for
that room's occupancy state, multiplied by ``dt_hours``. Lighting waste is
room-hours where a light is on in an unoccupied room. An HVAC switching
start is a room's HVAC mode changing from "off" to any other mode between
consecutive steps (the first step never counts as a start).

This module is pure standard library and has no simulator dependency, so a
recorded trajectory from any policy (learned or rule-based baseline) can be
scored identically.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

SCORECARD_VERSION = "scorecard-v1"

# Approved reward weights and normalization scales (evaluation/README.md).
REWARD_WEIGHTS = {
    "discomfort": 1.0,
    "energy": 0.3,
    "lighting": 0.5,
    "switching": 0.1,
}
REWARD_NORMALIZATION = {
    "discomfort_c_hours": 2.0,
    "energy_cad": 1.0,
    "lighting_room_hours": 1.0,
    "switching_starts": 2.0,
}

# Comfort bands by occupancy state: (minimum_c, maximum_c or None).
COMFORT_BANDS_C = {
    "occupied": (20.0, 23.0),
    "sleeping": (17.0, 20.0),
    "unoccupied": (15.0, None),
}
ABSOLUTE_MIN_C = 15.0

_OCCUPANCY_ALIASES = {"away": "unoccupied"}
_HVAC_MODES = {"off", "heat", "cool", "fan"}


@dataclass(frozen=True)
class Scorecard:
    """scorecard-v1 metrics for one trajectory (one scenario run)."""

    steps: int
    energy_kwh: float
    energy_cost_cad: float
    discomfort_below_c_hours: float
    discomfort_above_c_hours: float
    lighting_waste_room_hours: float
    hvac_switching_starts: int
    invalid_actions: int
    total_reward: float
    version: str = SCORECARD_VERSION

    @property
    def discomfort_total_c_hours(self) -> float:
        return self.discomfort_below_c_hours + self.discomfort_above_c_hours

    def as_dict(self) -> dict:
        return {
            "version": self.version,
            "steps": self.steps,
            "energy_kwh": self.energy_kwh,
            "energy_cost_cad": self.energy_cost_cad,
            "discomfort_below_c_hours": self.discomfort_below_c_hours,
            "discomfort_above_c_hours": self.discomfort_above_c_hours,
            "discomfort_total_c_hours": self.discomfort_total_c_hours,
            "lighting_waste_room_hours": self.lighting_waste_room_hours,
            "hvac_switching_starts": self.hvac_switching_starts,
            "invalid_actions": self.invalid_actions,
            "total_reward": self.total_reward,
        }


def _require(step: Mapping, field: str, index: int):
    if field not in step:
        raise ValueError(f"step {index}: missing required field {field!r}")
    return step[field]


def _room_discomfort(temp_c: float, occupancy: str) -> tuple[float, float]:
    """Degrees below / above the comfort band for one room at one step."""
    state = _OCCUPANCY_ALIASES.get(occupancy, occupancy)
    if state not in COMFORT_BANDS_C:
        raise ValueError(
            f"unknown occupancy {occupancy!r}; expected one of "
            f"{sorted(COMFORT_BANDS_C)} or 'away'"
        )
    band_min, band_max = COMFORT_BANDS_C[state]
    below = max(0.0, band_min - temp_c)
    above = 0.0 if band_max is None else max(0.0, temp_c - band_max)
    return below, above


def compute_reward(
    discomfort_c_hours: float,
    energy_cost_cad: float,
    lighting_waste_room_hours: float,
    hvac_switching_starts: int,
) -> float:
    """Approved reward: negative weighted sum of normalized terms, no clipping."""
    return -(
        REWARD_WEIGHTS["discomfort"]
        * discomfort_c_hours
        / REWARD_NORMALIZATION["discomfort_c_hours"]
        + REWARD_WEIGHTS["energy"]
        * energy_cost_cad
        / REWARD_NORMALIZATION["energy_cad"]
        + REWARD_WEIGHTS["lighting"]
        * lighting_waste_room_hours
        / REWARD_NORMALIZATION["lighting_room_hours"]
        + REWARD_WEIGHTS["switching"]
        * hvac_switching_starts
        / REWARD_NORMALIZATION["switching_starts"]
    )


def compute_scorecard(steps: Iterable[Mapping]) -> Scorecard:
    """Compute scorecard-v1 metrics for one recorded trajectory."""
    steps = list(steps)
    if not steps:
        raise ValueError("trajectory is empty; nothing to score")

    energy_kwh = 0.0
    energy_cost_cad = 0.0
    discomfort_below = 0.0
    discomfort_above = 0.0
    lighting_waste = 0.0
    switching_starts = 0
    invalid_actions = 0
    previous_hvac_mode: dict[str, str] = {}

    for index, step in enumerate(steps):
        dt_hours = float(step.get("dt_hours", 1.0))
        if dt_hours <= 0:
            raise ValueError(f"step {index}: dt_hours must be positive")

        step_kwh = float(_require(step, "energy_kwh", index))
        price = float(_require(step, "electricity_price_cad_per_kwh", index))
        if "energy_cost_cad" in step:
            step_cost = float(step["energy_cost_cad"])
        else:
            step_cost = step_kwh * price
        energy_kwh += step_kwh
        energy_cost_cad += step_cost

        if step.get("invalid_action", False):
            invalid_actions += 1

        rooms = _require(step, "rooms", index)
        if not rooms:
            raise ValueError(f"step {index}: rooms is empty")
        for room_name, room in rooms.items():
            temp_c = float(_require(room, "temp_c", index))
            occupancy = _require(room, "occupancy", index)
            below, above = _room_discomfort(temp_c, occupancy)
            discomfort_below += below * dt_hours
            discomfort_above += above * dt_hours

            state = _OCCUPANCY_ALIASES.get(occupancy, occupancy)
            if room.get("light_on", False) and state == "unoccupied":
                lighting_waste += dt_hours

            hvac_mode = _require(room, "hvac_mode", index)
            if hvac_mode not in _HVAC_MODES:
                raise ValueError(
                    f"step {index}: unknown hvac_mode {hvac_mode!r} "
                    f"for room {room_name!r}"
                )
            previous_mode = previous_hvac_mode.get(room_name)
            if previous_mode == "off" and hvac_mode != "off":
                switching_starts += 1
            previous_hvac_mode[room_name] = hvac_mode

    total_reward = compute_reward(
        discomfort_below + discomfort_above,
        energy_cost_cad,
        lighting_waste,
        switching_starts,
    )
    return Scorecard(
        steps=len(steps),
        energy_kwh=energy_kwh,
        energy_cost_cad=energy_cost_cad,
        discomfort_below_c_hours=discomfort_below,
        discomfort_above_c_hours=discomfort_above,
        lighting_waste_room_hours=lighting_waste,
        hvac_switching_starts=switching_starts,
        invalid_actions=invalid_actions,
        total_reward=total_reward,
    )


def aggregate_scorecards(scorecards: Iterable[Scorecard]) -> Scorecard:
    """Aggregate per-scenario scorecards (S1-S6) into one total.

    Every metric is summed; total reward is recomputed from the summed
    terms, which equals the sum of per-scenario rewards because the reward
    is linear in its terms.
    """
    scorecards = list(scorecards)
    if not scorecards:
        raise ValueError("no scorecards to aggregate")
    discomfort_below = sum(s.discomfort_below_c_hours for s in scorecards)
    discomfort_above = sum(s.discomfort_above_c_hours for s in scorecards)
    energy_cost_cad = sum(s.energy_cost_cad for s in scorecards)
    lighting_waste = sum(s.lighting_waste_room_hours for s in scorecards)
    switching_starts = sum(s.hvac_switching_starts for s in scorecards)
    return Scorecard(
        steps=sum(s.steps for s in scorecards),
        energy_kwh=sum(s.energy_kwh for s in scorecards),
        energy_cost_cad=energy_cost_cad,
        discomfort_below_c_hours=discomfort_below,
        discomfort_above_c_hours=discomfort_above,
        lighting_waste_room_hours=lighting_waste,
        hvac_switching_starts=switching_starts,
        invalid_actions=sum(s.invalid_actions for s in scorecards),
        total_reward=compute_reward(
            discomfort_below + discomfort_above,
            energy_cost_cad,
            lighting_waste,
            switching_starts,
        ),
    )
