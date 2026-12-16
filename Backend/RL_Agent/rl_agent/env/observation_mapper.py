"""Map authoritative house state to the versioned PPO observation."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
import math
from numbers import Real
from typing import Any, Iterable, TypeGuard, cast
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np


CONTINUOUS_FEATURES = (
    "hour_sin",
    "hour_cos",
    "outdoor_temp_c",
    "electricity_price_cad_per_kwh",
    "living_indoor_temp_c",
    "living_hvac_target_c",
    "bedroom_indoor_temp_c",
    "bedroom_hvac_target_c",
)

FEATURE_ORDER = (
    "hour_sin",
    "hour_cos",
    "anyone_home",
    "outdoor_temp_c",
    "electricity_price_cad_per_kwh",
    "living_occupied",
    "living_indoor_temp_c",
    "living_light_on",
    "living_hvac_mode_off",
    "living_hvac_mode_heat",
    "living_hvac_mode_cool",
    "living_hvac_mode_auto",
    "living_hvac_target_c",
    "living_hvac_running",
    "bedroom_occupied",
    "bedroom_indoor_temp_c",
    "bedroom_light_on",
    "bedroom_hvac_mode_off",
    "bedroom_hvac_mode_heat",
    "bedroom_hvac_mode_cool",
    "bedroom_hvac_mode_auto",
    "bedroom_hvac_target_c",
    "bedroom_hvac_running",
)

HVAC_MODES = ("off", "heat", "cool", "auto")


def identity_normalization_statistics() -> tuple[dict[str, float], dict[str, float]]:
    """Return the identity statistics used by the current training setup."""
    return (
        {name: 0.0 for name in CONTINUOUS_FEATURES},
        {name: 1.0 for name in CONTINUOUS_FEATURES},
    )


@dataclass(frozen=True)
class ObservationBounds:
    """Configurable development-time validation limits from observation-v1."""

    indoor_temperature_min_c: float = -10.0
    indoor_temperature_max_c: float = 50.0
    outdoor_temperature_min_c: float = -50.0
    outdoor_temperature_max_c: float = 50.0
    electricity_price_min_cad_per_kwh: float = 0.0
    electricity_price_max_cad_per_kwh: float = 2.0
    hvac_target_min_c: float = 15.0
    hvac_target_max_c: float = 30.0
    hvac_target_increment_c: float = 0.5

    def __post_init__(self) -> None:
        ranges = (
            (
                "indoor temperature",
                self.indoor_temperature_min_c,
                self.indoor_temperature_max_c,
            ),
            (
                "outdoor temperature",
                self.outdoor_temperature_min_c,
                self.outdoor_temperature_max_c,
            ),
            (
                "electricity price",
                self.electricity_price_min_cad_per_kwh,
                self.electricity_price_max_cad_per_kwh,
            ),
            ("HVAC target", self.hvac_target_min_c, self.hvac_target_max_c),
        )
        for name, minimum, maximum in ranges:
            if not math.isfinite(minimum) or not math.isfinite(maximum):
                raise ValueError(f"{name} validation limits must be finite")
            if minimum > maximum:
                raise ValueError(f"{name} minimum must not exceed its maximum")
        if (
            not math.isfinite(self.hvac_target_increment_c)
            or self.hvac_target_increment_c <= 0
        ):
            raise ValueError("HVAC target increment must be finite and positive")


class ObservationMapper:
    """Callable observation builder for ``house-state-v1`` states.

    Normalization statistics are keyed by continuous feature name and must be
    fitted on training data before constructing the mapper.
    """

    def __init__(
        self,
        normalization_means: Mapping[str, float],
        normalization_stds: Mapping[str, float],
        bounds: ObservationBounds | None = None,
    ) -> None:
        self.bounds = bounds or ObservationBounds()
        self._means = self._validate_statistics(
            normalization_means, "normalization means", nonnegative=False
        )
        self._stds = self._validate_statistics(
            normalization_stds,
            "normalization standard deviations",
            nonnegative=True,
        )

    def __call__(self, state: Any) -> np.ndarray:
        state_mapping = self._require_mapping(state, "state")
        schema_version = self._required(state_mapping, "schemaVersion", "state")
        if not isinstance(schema_version, str) or schema_version != "house-state-v1":
            raise ValueError(
                "state.schemaVersion must be 'house-state-v1'; "
                f"received {schema_version!r}"
            )

        simulation = self._mapping_field(state_mapping, "simulation", "state")
        timestamp = self._required(simulation, "timestamp", "state.simulation")
        time_zone = self._required(simulation, "timeZone", "state.simulation")
        self._required(simulation, "timeStepMinutes", "state.simulation")
        hour = self._local_hour(timestamp, time_zone)

        electricity = self._mapping_field(state_mapping, "electricity", "state")
        price_currency = self._required(electricity, "currency", "state.electricity")
        if not isinstance(price_currency, str) or price_currency != "CAD":
            raise ValueError(
                "state.electricity.currency must be 'CAD'; "
                f"received {price_currency!r}"
            )
        price = self._bounded_number(
            self._required(electricity, "pricePerKwh", "state.electricity"),
            "state.electricity.pricePerKwh",
            self.bounds.electricity_price_min_cad_per_kwh,
            self.bounds.electricity_price_max_cad_per_kwh,
        )

        household = self._mapping_field(state_mapping, "household", "state")
        anyone_home = self._boolean(
            self._required(household, "anyoneHome", "state.household"),
            "state.household.anyoneHome",
        )

        outdoor_temperature = self._bounded_number(
            self._required(simulation, "outdoorTempC", "state.simulation"),
            "state.simulation.outdoorTempC",
            self.bounds.outdoor_temperature_min_c,
            self.bounds.outdoor_temperature_max_c,
        )

        rooms = self._mapping_field(state_mapping, "rooms", "state")
        features: list[float] = [
            math.sin(2.0 * math.pi * hour / 24.0),
            math.cos(2.0 * math.pi * hour / 24.0),
            float(anyone_home),
            outdoor_temperature,
            price,
        ]

        for room_name in ("living", "bedroom"):
            room = self._mapping_field(rooms, room_name, "state.rooms")
            occupied = self._boolean(
                self._required(room, "occupied", f"state.rooms.{room_name}"),
                f"state.rooms.{room_name}.occupied",
            )
            indoor_temperature = self._bounded_number(
                self._required(room, "indoorTempC", f"state.rooms.{room_name}"),
                f"state.rooms.{room_name}.indoorTempC",
                self.bounds.indoor_temperature_min_c,
                self.bounds.indoor_temperature_max_c,
            )
            light_on = self._boolean(
                self._required(room, "lightOn", f"state.rooms.{room_name}"),
                f"state.rooms.{room_name}.lightOn",
            )
            hvac = self._mapping_field(
                room, "hvac", f"state.rooms.{room_name}"
            )
            mode = self._required(hvac, "mode", f"state.rooms.{room_name}.hvac")
            if not isinstance(mode, str) or mode not in HVAC_MODES:
                raise ValueError(
                    f"state.rooms.{room_name}.hvac.mode must be one of "
                    f"{HVAC_MODES}; received {mode!r}"
                )
            target = self._bounded_number(
                self._required(hvac, "targetC", f"state.rooms.{room_name}.hvac"),
                f"state.rooms.{room_name}.hvac.targetC",
                self.bounds.hvac_target_min_c,
                self.bounds.hvac_target_max_c,
            )
            target_steps = (
                target - self.bounds.hvac_target_min_c
            ) / self.bounds.hvac_target_increment_c
            if not math.isclose(
                target_steps,
                round(target_steps),
                rel_tol=0.0,
                abs_tol=1e-9,
            ):
                raise ValueError(
                    f"state.rooms.{room_name}.hvac.targetC must lie on the "
                    f"{self.bounds.hvac_target_increment_c:g} °C increment grid"
                )
            hvac_running = self._boolean(
                self._required(hvac, "running", f"state.rooms.{room_name}.hvac"),
                f"state.rooms.{room_name}.hvac.running",
            )

            features.extend(
                [
                    float(occupied),
                    indoor_temperature,
                    float(light_on),
                    *(float(mode == candidate) for candidate in HVAC_MODES),
                    target,
                    float(hvac_running),
                ]
            )

        if len(features) != len(FEATURE_ORDER):
            raise RuntimeError("Internal observation feature count does not match manifest")

        normalized_features: list[float] = []
        for name, value in zip(FEATURE_ORDER, features):
            if name in self._means:
                standard_deviation = self._stds[name]
                divisor = standard_deviation if standard_deviation != 0.0 else 1.0
                value = (value - self._means[name]) / divisor
            normalized_features.append(value)

        observation = np.asarray(normalized_features, dtype=np.float32)
        if observation.shape != (23,):
            raise RuntimeError("Internal observation shape does not match observation-v1")
        if not np.isfinite(observation).all():
            raise ValueError("Normalized observation must contain only finite values")
        return observation

    @staticmethod
    def _validate_statistics(
        values: Any,
        label: str,
        *,
        nonnegative: bool,
    ) -> dict[str, float]:
        if not ObservationMapper._is_string_keyed_mapping(values):
            raise TypeError(f"{label} must be a mapping keyed by feature name")
        missing = set(CONTINUOUS_FEATURES) - set(values)
        extra = set(values) - set(CONTINUOUS_FEATURES)
        if missing or extra:
            raise ValueError(
                f"{label} keys must exactly match continuous features; "
                f"missing={sorted(missing)}, extra={sorted(extra)}"
            )

        result: dict[str, float] = {}
        for name in CONTINUOUS_FEATURES:
            value = ObservationMapper._number(values[name], f"{label}[{name}]")
            if nonnegative and value < 0:
                raise ValueError(f"{label}[{name}] must not be negative")
            result[name] = value
        return result

    @staticmethod
    def _require_mapping(value: Any, path: str) -> Mapping[str, Any]:
        if not ObservationMapper._is_string_keyed_mapping(value):
            raise ValueError(f"{path} must be a mapping")
        return value

    @staticmethod
    def _is_string_keyed_mapping(
        value: Any,
    ) -> TypeGuard[Mapping[str, Any]]:
        if not isinstance(value, Mapping):
            return False
        keys = cast(Iterable[object], value.keys())
        return all(isinstance(key, str) for key in keys)

    @classmethod
    def _mapping_field(
        cls,
        parent: Mapping[str, Any],
        key: str,
        parent_path: str,
    ) -> Mapping[str, Any]:
        value = cls._required(parent, key, parent_path)
        return cls._require_mapping(value, f"{parent_path}.{key}")

    @staticmethod
    def _required(
        parent: Mapping[str, Any],
        key: str,
        parent_path: str,
    ) -> Any:
        if key not in parent:
            raise ValueError(f"Missing required field: {parent_path}.{key}")
        return parent[key]

    @staticmethod
    def _number(value: Any, path: str) -> float:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{path} must be a number")
        numeric_value = float(value)
        if not math.isfinite(numeric_value):
            raise ValueError(f"{path} must be finite")
        return numeric_value

    @classmethod
    def _bounded_number(
        cls,
        value: Any,
        path: str,
        minimum: float,
        maximum: float,
    ) -> float:
        numeric_value = cls._number(value, path)
        if not minimum <= numeric_value <= maximum:
            raise ValueError(
                f"{path} must be between {minimum:g} and {maximum:g}; "
                f"received {numeric_value:g}"
            )
        return numeric_value

    @staticmethod
    def _boolean(value: Any, path: str) -> bool:
        if not isinstance(value, bool):
            raise ValueError(f"{path} must be a boolean")
        return value

    @staticmethod
    def _local_hour(timestamp: Any, time_zone: Any) -> float:
        if not isinstance(timestamp, str):
            raise ValueError("state.simulation.timestamp must be an ISO 8601 string")
        if not isinstance(time_zone, str) or not time_zone:
            raise ValueError("state.simulation.timeZone must be a time-zone identifier")

        try:
            parsed_timestamp = datetime.fromisoformat(timestamp)
        except ValueError as exc:
            raise ValueError(
                "state.simulation.timestamp must be a valid ISO 8601 timestamp"
            ) from exc
        if (
            parsed_timestamp.tzinfo is None
            or parsed_timestamp.utcoffset() is None
        ):
            raise ValueError(
                "state.simulation.timestamp must include an explicit UTC offset"
            )

        try:
            local_timestamp = parsed_timestamp.astimezone(ZoneInfo(time_zone))
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(
                f"state.simulation.timeZone is not a supported time-zone "
                f"identifier: {time_zone!r}"
            ) from exc

        return (
            local_timestamp.hour
            + local_timestamp.minute / 60.0
            + local_timestamp.second / 3600.0
            + local_timestamp.microsecond / 3_600_000_000.0
        )
