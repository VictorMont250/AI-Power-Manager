"""Deterministic occupancy and activity schedules."""

from dataclasses import dataclass
from datetime import datetime, time, timedelta
from typing import Literal
from zoneinfo import ZoneInfo


ScheduleProfile = Literal["working_weekday", "weekend", "stay_at_home"]


@dataclass(frozen=True)
class HouseholdScheduleConfig:
    """Configured schedule profile and local time zone."""

    profile: ScheduleProfile
    time_zone: str

    def __post_init__(self) -> None:
        if self.profile not in (
            "working_weekday",
            "weekend",
            "stay_at_home",
        ):
            raise ValueError(f"Unsupported schedule profile: {self.profile}")
        if not isinstance(self.time_zone, str) or not self.time_zone.strip():
            raise ValueError("time_zone cannot be empty")
        ZoneInfo(self.time_zone)


@dataclass(frozen=True)
class RoomActivity:
    """Occupancy and awake/sleep state at a timestamp."""

    occupied: bool
    asleep: bool


@dataclass(frozen=True)
class RoomActivitySegment:
    """A room activity state covering a time interval."""

    start: datetime
    end: datetime
    duration_hours: float
    activity: RoomActivity


_WORKING_WEEKDAY_OCCUPANCY = (
    (0, 7, "bedroom"),
    (7, 8, "living"),
    (8, 9, None),
    (9, 12, None),
    (12, 14, None),
    (14, 15, None),
    (15, 17, None),
    (17, 22, "living"),
    (22, 24, "bedroom"),
)
_WEEKEND_OCCUPANCY = (
    (0, 7, "bedroom"),
    (7, 8, "bedroom"),
    (8, 9, "bedroom"),
    (9, 12, "living"),
    (12, 14, None),
    (14, 15, "living"),
    (15, 17, "living"),
    (17, 22, "living"),
    (22, 24, "living"),
)
_STAY_AT_HOME_OCCUPANCY = (
    (0, 7, "bedroom"),
    (7, 8, "living"),
    (8, 9, "living"),
    (9, 12, "living"),
    (12, 14, "bedroom"),
    (14, 15, "living"),
    (15, 17, "living"),
    (17, 22, "living"),
    (22, 24, "bedroom"),
)

_OCCUPANCY_BY_PROFILE = {
    "working_weekday": _WORKING_WEEKDAY_OCCUPANCY,
    "weekend": _WEEKEND_OCCUPANCY,
    "stay_at_home": _STAY_AT_HOME_OCCUPANCY,
}

_WAKE_SLEEP_BY_PROFILE = {
    "working_weekday": (7, 23),
    "weekend": (9, 0),
    "stay_at_home": (7, 22),
}


class HouseholdSchedule:
    """Resolve approved occupancy and activity schedules."""

    def __init__(
        self,
        config: HouseholdScheduleConfig,
        seed: int | None = None,
    ) -> None:
        if not isinstance(config, HouseholdScheduleConfig):
            raise TypeError("config must be HouseholdScheduleConfig")
        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, int)
        ):
            raise TypeError("seed must be an integer or None")
        self.config = config
        self.seed = seed
        self._zone = ZoneInfo(config.time_zone)

    def get_room_activity(
        self,
        room_id: str,
        timestamp: datetime,
    ) -> RoomActivity:
        """Return occupancy and awake/sleep state at a local timestamp."""

        if room_id not in ("living", "bedroom"):
            raise ValueError(f"Unsupported room ID: {room_id}")
        if not isinstance(timestamp, datetime):
            raise TypeError("timestamp must be a datetime")
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("timestamp must be timezone-aware")

        local = timestamp.astimezone(self._zone)
        hour = local.hour + local.minute / 60.0 + local.second / 3600.0
        occupied = self._room_is_occupied(room_id, hour)

        wake_hour, sleep_hour = _WAKE_SLEEP_BY_PROFILE[self.config.profile]
        if sleep_hour > wake_hour:
            awake = wake_hour <= hour < sleep_hour
        else:
            awake = hour >= wake_hour
        return RoomActivity(occupied=occupied, asleep=not awake)

    def get_room_activity_segments(
        self,
        room_id: str,
        start: datetime,
        end: datetime,
    ) -> tuple[RoomActivitySegment, ...]:
        """Split an interval at every schedule change boundary."""

        if not isinstance(start, datetime) or not isinstance(end, datetime):
            raise TypeError("start and end must be datetime objects")
        if start.tzinfo is None or start.utcoffset() is None:
            raise ValueError("start must be timezone-aware")
        if end.tzinfo is None or end.utcoffset() is None:
            raise ValueError("end must be timezone-aware")
        if end <= start:
            raise ValueError("end must be after start")

        start_local = start.astimezone(self._zone)
        end_local = end.astimezone(self._zone)
        change_hours = {
            hour
            for start_hour, end_hour, _ in _OCCUPANCY_BY_PROFILE[
                self.config.profile
            ]
            for hour in (start_hour, end_hour)
        }
        wake_hour, sleep_hour = _WAKE_SLEEP_BY_PROFILE[self.config.profile]
        change_hours.update((wake_hour, sleep_hour))

        boundaries = [start_local]
        first_day = start_local.date() - timedelta(days=1)
        last_day = end_local.date() + timedelta(days=1)
        day = first_day
        while day <= last_day:
            midnight = datetime.combine(day, time.min, tzinfo=self._zone)
            for hour in change_hours:
                if hour == 24:
                    candidate = midnight + timedelta(days=1)
                else:
                    candidate = midnight + timedelta(hours=hour)
                if start_local < candidate < end_local:
                    boundaries.append(candidate)
            day += timedelta(days=1)

        boundaries.append(end_local)
        boundaries = sorted(set(boundaries))
        segments: list[RoomActivitySegment] = []
        for segment_start, segment_end in zip(boundaries, boundaries[1:]):
            duration = (
                segment_end.astimezone(ZoneInfo("UTC"))
                - segment_start.astimezone(ZoneInfo("UTC"))
            ).total_seconds() / 3600.0
            segments.append(
                RoomActivitySegment(
                    start=segment_start,
                    end=segment_end,
                    duration_hours=duration,
                    activity=self.get_room_activity(room_id, segment_start),
                )
            )
        return tuple(segments)

    def _room_is_occupied(self, room_id: str, hour: float) -> bool:
        schedule = _OCCUPANCY_BY_PROFILE[self.config.profile]
        for start_hour, end_hour, occupant in schedule:
            if start_hour <= hour < end_hour:
                return occupant == room_id
        raise ValueError(f"No occupancy schedule covers hour {hour}")
