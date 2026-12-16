"""Development-only rule baseline over the provisional PPO vector/action spaces.

The defaults mirror the current API demo policy, not approved comfort or
safety requirements. The policy consumes the normalized ``observation-v1``
vector and returns the proposed six-component MultiDiscrete action. Its
16–28 °C setpoint grid and action ordering remain provisional under MVP §4.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
import math
from numbers import Integral, Real
from types import MappingProxyType
from typing import Any, TypeGuard, cast

import numpy as np
from gymnasium import spaces

from rl_agent.env.observation_mapper import CONTINUOUS_FEATURES, FEATURE_ORDER


ROOM_IDS = ("living", "bedroom")
HVAC_MODES = ("off", "heat", "cool", "auto")
SETPOINT_MIN_C = 16.0
SETPOINT_MAX_C = 28.0
SETPOINT_INCREMENT_C = 0.5
ACTION_DIMS = (2, 4, 25, 2, 4, 25)
ACTION_ORDER = (
    "living_light",
    "living_hvac_mode",
    "living_setpoint",
    "bedroom_light",
    "bedroom_hvac_mode",
    "bedroom_setpoint",
)

_FEATURE_INDEX = {name: index for index, name in enumerate(FEATURE_ORDER)}


@dataclass(frozen=True)
class _RoomFeatureIndices:
    occupied: int
    indoor_temp: int
    mode: tuple[int, ...]
    running: int


_ROOM_FEATURES: dict[str, _RoomFeatureIndices] = {
    "living": _RoomFeatureIndices(
        occupied=_FEATURE_INDEX["living_occupied"],
        indoor_temp=_FEATURE_INDEX["living_indoor_temp_c"],
        mode=tuple(
            _FEATURE_INDEX[f"living_hvac_mode_{mode}"] for mode in HVAC_MODES
        ),
        running=_FEATURE_INDEX["living_hvac_running"],
    ),
    "bedroom": _RoomFeatureIndices(
        occupied=_FEATURE_INDEX["bedroom_occupied"],
        indoor_temp=_FEATURE_INDEX["bedroom_indoor_temp_c"],
        mode=tuple(
            _FEATURE_INDEX[f"bedroom_hvac_mode_{mode}"] for mode in HVAC_MODES
        ),
        running=_FEATURE_INDEX["bedroom_hvac_running"],
    ),
}
_BOOLEAN_FEATURE_INDICES = (
    _FEATURE_INDEX["anyone_home"],
    _FEATURE_INDEX["living_occupied"],
    _FEATURE_INDEX["living_light_on"],
    _FEATURE_INDEX["living_hvac_running"],
    _FEATURE_INDEX["bedroom_occupied"],
    _FEATURE_INDEX["bedroom_light_on"],
    _FEATURE_INDEX["bedroom_hvac_running"],
)


@dataclass(frozen=True)
class NormalRoomTargets:
    """Configured normal daytime and nighttime targets for one room."""

    day_c: float
    night_c: float


def _default_normal_targets() -> dict[str, NormalRoomTargets]:
    return {
        "living": NormalRoomTargets(day_c=21.0, night_c=19.0),
        "bedroom": NormalRoomTargets(day_c=20.0, night_c=18.0),
    }


def _default_lighting_hours() -> dict[str, frozenset[int]]:
    return {
        "living": frozenset((6, 7, 8, 17, 18, 19, 20, 21, 22)),
        "bedroom": frozenset((6, 7, 21, 22)),
    }


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _is_string_keyed_mapping(
    value: object,
) -> TypeGuard[Mapping[str, Any]]:
    if not isinstance(value, Mapping):
        return False
    keys = cast(Iterable[object], value.keys())
    return all(isinstance(key, str) for key in keys)


def _is_normal_room_targets(value: object) -> TypeGuard[NormalRoomTargets]:
    return isinstance(value, NormalRoomTargets)


def _is_valid_hour(value: object) -> TypeGuard[int]:
    return (
        not isinstance(value, bool)
        and isinstance(value, Integral)
        and 0 <= int(value) < 24
    )


def _setpoint_index(target_c: float, label: str) -> int:
    target = _finite_number(target_c, label)
    if not SETPOINT_MIN_C <= target <= SETPOINT_MAX_C:
        raise ValueError(
            f"{label} must be between {SETPOINT_MIN_C:g} and "
            f"{SETPOINT_MAX_C:g} °C"
        )
    index = round((target - SETPOINT_MIN_C) / SETPOINT_INCREMENT_C)
    represented_target = SETPOINT_MIN_C + index * SETPOINT_INCREMENT_C
    if not math.isclose(target, represented_target, rel_tol=0.0, abs_tol=1e-8):
        raise ValueError(
            f"{label} must lie on the {SETPOINT_INCREMENT_C:g} °C action grid"
        )
    return int(index)


@dataclass(frozen=True)
class RuleBasedBaselineConfig:
    """Configurable parameters for the provisional API-inspired rule policy."""

    normal_targets_c: Mapping[str, NormalRoomTargets] = field(
        default_factory=_default_normal_targets
    )
    occupancy_setback_c: float = 2.0
    away_floor_c: float = 16.0
    lighting_hours: Mapping[str, frozenset[int]] = field(
        default_factory=_default_lighting_hours
    )
    hvac_deadband_c: float = 0.5
    daytime_start_hour: int = 6
    nighttime_start_hour: int = 23

    def __post_init__(self) -> None:
        setback = _finite_number(self.occupancy_setback_c, "occupancy_setback_c")
        deadband = _finite_number(self.hvac_deadband_c, "hvac_deadband_c")
        if setback < 0:
            raise ValueError("occupancy_setback_c must not be negative")
        if deadband < 0:
            raise ValueError("hvac_deadband_c must not be negative")

        if (
            isinstance(self.daytime_start_hour, bool)
            or not isinstance(self.daytime_start_hour, Integral)
            or isinstance(self.nighttime_start_hour, bool)
            or not isinstance(self.nighttime_start_hour, Integral)
        ):
            raise ValueError(
                "daytime_start_hour and nighttime_start_hour must be valid "
                "hours with daytime_start_hour < nighttime_start_hour"
            )
        daytime_start_hour = int(self.daytime_start_hour)
        nighttime_start_hour = int(self.nighttime_start_hour)
        if not 0 <= daytime_start_hour < nighttime_start_hour < 24:
            raise ValueError(
                "daytime_start_hour and nighttime_start_hour must be valid "
                "hours with daytime_start_hour < nighttime_start_hour"
            )

        if not _is_string_keyed_mapping(self.normal_targets_c):
            raise ValueError("normal_targets_c must be a room-keyed mapping")
        if set(self.normal_targets_c) != set(ROOM_IDS):
            raise ValueError(
                f"normal_targets_c must contain exactly the rooms {ROOM_IDS}"
            )

        normalized_targets: dict[str, NormalRoomTargets] = {}
        for room_id in ROOM_IDS:
            targets = self.normal_targets_c[room_id]
            if not _is_normal_room_targets(targets):
                raise ValueError(
                    f"normal_targets_c[{room_id!r}] must be NormalRoomTargets"
                )
            day_target = _finite_number(
                targets.day_c, f"normal_targets_c[{room_id!r}].day_c"
            )
            night_target = _finite_number(
                targets.night_c, f"normal_targets_c[{room_id!r}].night_c"
            )
            _setpoint_index(day_target, f"{room_id} daytime normal target")
            _setpoint_index(night_target, f"{room_id} nighttime normal target")
            _setpoint_index(
                day_target - setback, f"{room_id} daytime setback target"
            )
            _setpoint_index(
                night_target - setback, f"{room_id} nighttime setback target"
            )
            normalized_targets[room_id] = NormalRoomTargets(
                day_c=day_target,
                night_c=night_target,
            )

        away_floor = _finite_number(self.away_floor_c, "away_floor_c")
        _setpoint_index(away_floor, "away_floor_c")

        if not _is_string_keyed_mapping(self.lighting_hours):
            raise ValueError("lighting_hours must be a room-keyed mapping")
        if set(self.lighting_hours) != set(ROOM_IDS):
            raise ValueError(f"lighting_hours must contain exactly the rooms {ROOM_IDS}")

        normalized_lighting_hours: dict[str, frozenset[int]] = {}
        for room_id in ROOM_IDS:
            try:
                hours = frozenset(self.lighting_hours[room_id])
            except TypeError as exc:
                raise ValueError(
                    f"lighting_hours[{room_id!r}] must be an iterable of hours"
                ) from exc
            if any(not _is_valid_hour(hour) for hour in hours):
                raise ValueError(
                    f"lighting_hours[{room_id!r}] values must be integer hours "
                    "from 0 through 23"
                )
            normalized_lighting_hours[room_id] = frozenset(int(h) for h in hours)

        object.__setattr__(self, "occupancy_setback_c", setback)
        object.__setattr__(self, "hvac_deadband_c", deadband)
        object.__setattr__(self, "away_floor_c", away_floor)
        object.__setattr__(self, "daytime_start_hour", daytime_start_hour)
        object.__setattr__(self, "nighttime_start_hour", nighttime_start_hour)
        object.__setattr__(
            self, "normal_targets_c", MappingProxyType(normalized_targets)
        )
        object.__setattr__(
            self, "lighting_hours", MappingProxyType(normalized_lighting_hours)
        )


class RuleBasedBaseline:
    """SB3-style deterministic baseline over ``observation-v1`` and PPO actions.

    Supply the exact normalization statistics used by ``ObservationMapper``.
    ``predict`` returns the same provisional six-element action used by PPO;
    it never reads simulator state outside the policy observation.
    """

    observation_schema_version = "observation-v1"
    policy_version = "rule-baseline-rl-dev-v1"

    def __init__(
        self,
        normalization_means: Mapping[str, float],
        normalization_stds: Mapping[str, float],
        config: RuleBasedBaselineConfig | None = None,
    ) -> None:
        self.config = config or RuleBasedBaselineConfig()
        self._means = self._validate_normalization_values(
            normalization_means, "normalization_means", nonnegative=False
        )
        self._stds = self._validate_normalization_values(
            normalization_stds, "normalization_stds", nonnegative=True
        )
        self.action_space = spaces.MultiDiscrete(list(ACTION_DIMS))
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(len(FEATURE_ORDER),),
            dtype=np.float32,
        )

    def predict(
        self,
        observation: np.ndarray,
        state: Any = None,
        episode_start: np.ndarray | None = None,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, None]:
        """Return SB3-compatible actions; this policy is always deterministic."""
        del state, episode_start, deterministic
        values = np.asarray(observation)
        if (
            not np.issubdtype(values.dtype, np.number)
            or np.issubdtype(values.dtype, np.complexfloating)
        ):
            raise ValueError("observation must contain real numeric values")

        single_observation = values.ndim == 1
        if single_observation:
            values = values.reshape(1, -1)
        elif values.ndim != 2:
            raise ValueError("observation must have shape (23,) or (batch, 23)")
        if values.shape[0] == 0:
            raise ValueError("observation batch must not be empty")
        if values.shape[1] != len(FEATURE_ORDER):
            raise ValueError(
                f"observation must have {len(FEATURE_ORDER)} features; "
                f"received {values.shape[1]}"
            )

        decoded = np.asarray(values, dtype=np.float64).copy()
        if not np.isfinite(decoded).all():
            raise ValueError("observation must contain only finite values")
        self._denormalize_continuous_features(decoded)
        actions = np.stack([self._predict_one(row) for row in decoded])
        if single_observation:
            actions = actions[0]
        return actions, None

    def _predict_one(self, observation: np.ndarray) -> np.ndarray:
        self._validate_categorical_features(observation)

        hour = self._local_hour(observation)
        daytime = (
            self.config.daytime_start_hour
            <= hour
            < self.config.nighttime_start_hour
        )
        anyone_home = bool(observation[_FEATURE_INDEX["anyone_home"]])
        action: list[int] = []

        for room_id in ROOM_IDS:
            features = _ROOM_FEATURES[room_id]
            occupied = bool(observation[features.occupied])
            indoor_temperature = float(observation[features.indoor_temp])
            current_mode_index = self._one_hot_mode_index(
                observation, features.mode, room_id
            )
            hvac_running = bool(observation[features.running])

            normal_targets = self.config.normal_targets_c[room_id]
            normal_target = normal_targets.day_c if daytime else normal_targets.night_c
            if occupied:
                target_c = normal_target
            elif anyone_home:
                target_c = normal_target - self.config.occupancy_setback_c
            else:
                target_c = self.config.away_floor_c

            if indoor_temperature < target_c - self.config.hvac_deadband_c:
                mode_index = 1
            elif indoor_temperature > target_c + self.config.hvac_deadband_c:
                mode_index = 2
            elif hvac_running:
                mode_index = current_mode_index
            else:
                mode_index = 0

            light_on = occupied and hour in self.config.lighting_hours[room_id]
            action.extend(
                (
                    int(light_on),
                    mode_index,
                    _setpoint_index(target_c, f"{room_id} target"),
                )
            )

        result = np.asarray(action, dtype=np.int64)
        if not self.action_space.contains(result):
            raise RuntimeError("baseline produced an action outside its action space")
        return result

    def _denormalize_continuous_features(self, observations: np.ndarray) -> None:
        for feature_name in CONTINUOUS_FEATURES:
            index = _FEATURE_INDEX[feature_name]
            standard_deviation = self._stds[feature_name]
            divisor = standard_deviation if standard_deviation != 0.0 else 1.0
            observations[:, index] = (
                observations[:, index] * divisor + self._means[feature_name]
            )

    @staticmethod
    def _validate_categorical_features(observation: np.ndarray) -> None:
        categorical_indices = _BOOLEAN_FEATURE_INDICES + tuple(
            index for room in _ROOM_FEATURES.values() for index in room.mode
        )
        for index in categorical_indices:
            if observation[index] not in (0.0, 1.0):
                raise ValueError(
                    f"categorical observation feature {FEATURE_ORDER[index]!r} "
                    "must be 0 or 1"
                )

        for room_id, features in _ROOM_FEATURES.items():
            active_modes = sum(observation[index] for index in features.mode)
            if active_modes != 1.0:
                raise ValueError(
                    f"{room_id} HVAC mode features must contain exactly one active mode"
                )

    @staticmethod
    def _one_hot_mode_index(
        observation: np.ndarray,
        mode_indices: tuple[int, ...],
        room_id: str,
    ) -> int:
        active = [
            index
            for index, feature_index in enumerate(mode_indices)
            if observation[feature_index] == 1.0
        ]
        if len(active) != 1:
            raise ValueError(
                f"{room_id} HVAC mode features must contain exactly one active mode"
            )
        return active[0]

    @staticmethod
    def _local_hour(observation: np.ndarray) -> int:
        sine = float(observation[_FEATURE_INDEX["hour_sin"]])
        cosine = float(observation[_FEATURE_INDEX["hour_cos"]])
        if not math.isclose(
            sine * sine + cosine * cosine,
            1.0,
            rel_tol=1e-4,
            abs_tol=1e-4,
        ):
            raise ValueError("hour_sin and hour_cos must encode a valid time of day")

        angle = math.atan2(sine, cosine) % (2.0 * math.pi)
        hour_value = angle * 24.0 / (2.0 * math.pi)
        nearest_hour = round(hour_value)
        if math.isclose(hour_value, nearest_hour, rel_tol=0.0, abs_tol=1e-5):
            return int(nearest_hour) % 24
        return min(23, int(hour_value))

    @staticmethod
    def _validate_normalization_values(
        values: Mapping[str, float],
        label: str,
        *,
        nonnegative: bool,
    ) -> dict[str, float]:
        if not _is_string_keyed_mapping(values):
            raise ValueError(f"{label} must be a mapping")
        if set(values) != set(CONTINUOUS_FEATURES):
            raise ValueError(
                f"{label} keys must exactly match continuous features"
            )

        normalized: dict[str, float] = {}
        for feature_name in CONTINUOUS_FEATURES:
            value = _finite_number(values[feature_name], f"{label}[{feature_name}]")
            if nonnegative and value < 0:
                raise ValueError(f"{label}[{feature_name}] must not be negative")
            normalized[feature_name] = value
        return normalized


__all__ = [
    "ACTION_DIMS",
    "ACTION_ORDER",
    "NormalRoomTargets",
    "RuleBasedBaseline",
    "RuleBasedBaselineConfig",
]
