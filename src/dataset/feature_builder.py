from collections import defaultdict
from collections.abc import Sequence

import pandas as pd

from src.data.event import BehavioralEvent
from src.features.extractor import extract_event_features, is_missing_context_value, resolve_local_hour


FEATURE_COLUMNS = [
    "failed_login_ratio",
    "new_device",
    "unusual_hour",
    "location_anomaly",
    "sensitive_resource_access",
    "time_since_previous_event",
    "recent_event_count",
    "device_frequency",
    "location_frequency",
]


OUTPUT_COLUMNS = [
    "user_id",
    "event_type",
    "timestamp",
    "device_id",
    "location",
    "success",
    *FEATURE_COLUMNS,
    "is_anomalous",
]


def build_feature_dataset(
    events: Sequence[BehavioralEvent],
    labels: Sequence[bool | int],
    *,
    baseline_aware: bool = False,
    user_timezones: dict[str, str] | None = None,
    use_baseline_hours: bool = False,
    require_trusted_timezone: bool = False,
) -> pd.DataFrame:
    """
    Build an event-level ML dataset.

    Each event is converted into behavioral features using only
    the events that occurred previously for the same user.

    When `baseline_aware=True`, `known_devices`, `known_locations`, and
    (optionally) `usual_hours` are accumulated ONLY from prior normal
    (`label == 0`) events — matching production `BehaviorBaseline`
    enrollment semantics — while temporal/frequency features use all
    prior events (`timestamp < event.timestamp`), matching serving.
    """

    if len(events) != len(labels):
        raise ValueError(
            "events and labels must contain the same number of items."
        )

    if not events:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    # Pair each event with its label so sorting never separates them.
    paired = list(zip(events, labels))

    # Process events chronologically.
    paired.sort(
        key=lambda item: (
            item[0].timestamp,
            item[0].user_id,
        )
    )

    # Maintain independent behavioral history for every user.
    history_by_user: dict[str, list[BehavioralEvent]] = defaultdict(list)
    normal_devices_by_user: dict[str, set[str]] = defaultdict(set)
    normal_locations_by_user: dict[str, set[str]] = defaultdict(set)
    normal_hours_by_user: dict[str, set[int]] = defaultdict(set)

    rows: list[dict[str, object]] = []

    for event, label in paired:
        user_history = history_by_user[event.user_id]
        tz = user_timezones.get(event.user_id) if user_timezones else None

        if baseline_aware:
            known_devices: set[str] | None = normal_devices_by_user[event.user_id]
            known_locations: set[str] | None = normal_locations_by_user[event.user_id]
            usual_hours: set[int] | None = normal_hours_by_user[event.user_id] if use_baseline_hours else None
        else:
            known_devices = None
            known_locations = None
            usual_hours = None

        features = extract_event_features(
            event=event,
            history=user_history,
            known_devices=known_devices,
            known_locations=known_locations,
            user_timezone=tz,
            usual_hours=usual_hours,
            require_trusted_timezone=require_trusted_timezone,
        )

        is_anom = int(bool(label))
        row: dict[str, object] = {
            "user_id": event.user_id,
            "event_type": event.event_type,
            "timestamp": event.timestamp,
            "device_id": event.device_id,
            "location": event.location,
            "success": event.success,
            **features.as_dict(),
            "is_anomalous": is_anom,
        }

        rows.append(row)

        # Add the current event only after its features are calculated.
        # This is the critical step that prevents current/future leakage.
        user_history.append(event)
        if baseline_aware and is_anom == 0 and event.success:
            if not is_missing_context_value(event.device_id):
                normal_devices_by_user[event.user_id].add(event.device_id)
            if not is_missing_context_value(event.location):
                normal_locations_by_user[event.user_id].add(event.location)
            local_hour, _ = resolve_local_hour(event.timestamp, user_timezone=tz)
            if local_hour is not None:
                normal_hours_by_user[event.user_id].add(local_hour)

    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
