from collections import defaultdict
from collections.abc import Sequence

import pandas as pd

from src.data.event import BehavioralEvent
from src.features.extractor import extract_event_features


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
) -> pd.DataFrame:
    """
    Build an event-level ML dataset.

    Each event is converted into behavioral features using only
    the events that occurred previously for the same user.

    Parameters
    ----------
    events:
        Behavioral events.

    labels:
        Ground-truth anomaly labels corresponding to each event.

    Returns
    -------
    pandas.DataFrame
        Event-level feature dataset.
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

    rows: list[dict[str, object]] = []

    for event, label in paired:
        user_history = history_by_user[event.user_id]

        features = extract_event_features(
            event=event,
            history=user_history,
        )

        row: dict[str, object] = {
            "user_id": event.user_id,
            "event_type": event.event_type,
            "timestamp": event.timestamp,
            "device_id": event.device_id,
            "location": event.location,
            "success": event.success,
            **features.as_dict(),
            "is_anomalous": int(bool(label)),
        }

        rows.append(row)

        # Add the current event only after its features are calculated.
        # This is the critical step that prevents current/future leakage.
        user_history.append(event)

    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
