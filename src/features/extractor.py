from collections.abc import Sequence
from datetime import datetime

from src.data.event import BehavioralEvent
from src.features.behavioral_features import BehavioralFeatures


def extract_features(
    events: Sequence[BehavioralEvent],
    known_devices: set[str] | None = None,
    known_locations: set[str] | None = None,
) -> BehavioralFeatures:
    """
    Extract behavioral risk features from a collection of events.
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
            event.timestamp.hour < 6 or event.timestamp.hour >= 22
            for event in events
        )
    )

    location_anomaly = float(
        any(event.location not in known_locations for event in events)
    )

    sensitive_resources = {
        "admin",
        "financial",
        "credentials",
        "security",
        "database",
    }

    sensitive_resource_access = int(
        any(
            event.event_type.lower() in sensitive_resources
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