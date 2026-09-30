from collections import Counter
from collections.abc import Sequence

from src.data.event import BehavioralEvent
from src.features.behavioral_features import BehavioralFeatures


SENSITIVE_EVENT_TYPES = {
    "file_access",
    "password_change",
}


def extract_event_features(
    event: BehavioralEvent,
    history: Sequence[BehavioralEvent],
    known_devices: set[str] | None = None,
    known_locations: set[str] | None = None,
    recent_window_minutes: int = 30,
) -> BehavioralFeatures:
    """
    Extract behavioral features for one event using only the
    user's historical events before the current event.

    This prevents future-event information from leaking into
    the feature vector.
    """

    previous_events = [
        previous
        for previous in history
        if previous.user_id == event.user_id
        and previous.timestamp < event.timestamp
    ]

    known_devices = (
        set(known_devices)
        if known_devices is not None
        else {previous.device_id for previous in previous_events}
    )

    known_locations = (
        set(known_locations)
        if known_locations is not None
        else {previous.location for previous in previous_events}
    )

    # ---------------------------------------------------------
    # 1. Failed login ratio from historical login behavior
    # ---------------------------------------------------------
    login_events = [
        previous
        for previous in previous_events
        if previous.event_type.lower() == "login"
    ]

    failed_logins = [
        previous
        for previous in login_events
        if not previous.success
    ]

    failed_login_ratio = (
        len(failed_logins) / len(login_events)
        if login_events
        else 0.0
    )

    # ---------------------------------------------------------
    # 2. Device novelty
    # ---------------------------------------------------------
    new_device = int(
        bool(previous_events)
        and event.device_id not in known_devices
    )

    # ---------------------------------------------------------
    # 3. Unusual hour
    # ---------------------------------------------------------
    unusual_hour = int(
        event.timestamp.hour < 6
        or event.timestamp.hour >= 22
    )

    # ---------------------------------------------------------
    # 4. Location novelty
    # ---------------------------------------------------------
    location_anomaly = float(
        bool(previous_events)
        and event.location not in known_locations
    )

    # ---------------------------------------------------------
    # 5. Sensitive resource access
    # ---------------------------------------------------------
    sensitive_resource_access = int(
        event.event_type.lower() in SENSITIVE_EVENT_TYPES
    )

    # ---------------------------------------------------------
    # 6. Time since previous event
    # ---------------------------------------------------------
    previous_timestamps = [
        previous.timestamp
        for previous in previous_events
    ]

    if previous_timestamps:
        latest_previous = max(previous_timestamps)
        time_since_previous_event = (
            event.timestamp - latest_previous
        ).total_seconds() / 60.0
    else:
        time_since_previous_event = 0.0

    # ---------------------------------------------------------
    # 7. Recent event count
    # ---------------------------------------------------------
    recent_window_seconds = recent_window_minutes * 60

    recent_event_count = sum(
        1
        for previous in previous_events
        if (
            event.timestamp - previous.timestamp
        ).total_seconds()
        <= recent_window_seconds
    )

    # ---------------------------------------------------------
    # 8. Historical device frequency
    # ---------------------------------------------------------
    device_counts = Counter(
        previous.device_id
        for previous in previous_events
    )

    device_frequency = (
        device_counts[event.device_id] / len(previous_events)
        if previous_events
        else 0.0
    )

    # ---------------------------------------------------------
    # 9. Historical location frequency
    # ---------------------------------------------------------
    location_counts = Counter(
        previous.location
        for previous in previous_events
    )

    location_frequency = (
        location_counts[event.location] / len(previous_events)
        if previous_events
        else 0.0
    )

    return BehavioralFeatures(
        failed_login_ratio=failed_login_ratio,
        new_device=new_device,
        unusual_hour=unusual_hour,
        location_anomaly=location_anomaly,
        sensitive_resource_access=sensitive_resource_access,
        time_since_previous_event=time_since_previous_event,
        recent_event_count=recent_event_count,
        device_frequency=device_frequency,
        location_frequency=location_frequency,
    )


def extract_features(
    events: Sequence[BehavioralEvent],
    known_devices: set[str] | None = None,
    known_locations: set[str] | None = None,
) -> BehavioralFeatures:
    """
    Backward-compatible sequence-level feature extractor.

    This remains temporarily for the existing TRUSTRA pipeline.
    The ML feature pipeline will use extract_event_features().
    """

    if not events:
        return BehavioralFeatures()

    known_devices = known_devices or set()
    known_locations = known_locations or set()

    login_events = [
        event
        for event in events
        if event.event_type.lower() == "login"
    ]

    failed_logins = [
        event
        for event in login_events
        if not event.success
    ]

    failed_login_ratio = (
        len(failed_logins) / len(login_events)
        if login_events
        else 0.0
    )

    new_device = int(
        any(event.device_id not in known_devices for event in events)
    )

    unusual_hour = int(
        any(
            event.timestamp.hour < 6
            or event.timestamp.hour >= 22
            for event in events
        )
    )

    location_anomaly = float(
        any(event.location not in known_locations for event in events)
    )

    sensitive_resource_access = int(
        any(
            event.event_type.lower() in SENSITIVE_EVENT_TYPES
            for event in events
        )
    )

    return BehavioralFeatures(
        failed_login_ratio=failed_login_ratio,
        new_device=new_device,
        unusual_hour=unusual_hour,
        location_anomaly=location_anomaly,
        sensitive_resource_access=sensitive_resource_access,
    )