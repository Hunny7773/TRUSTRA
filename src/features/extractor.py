from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from zoneinfo import ZoneInfo

from src.data.event import BehavioralEvent
from src.features.behavioral_features import BehavioralFeatures


SENSITIVE_EVENT_TYPES = {
    "file_access",
    "password_change",
}

UNKNOWN_CONTEXT_VALUES = frozenset({"", "unknown", "-", "n/a", "none", "null"})


def is_missing_context_value(value: str | None) -> bool:
    """Return True when a device or location field is absent or an unknown sentinel."""
    if value is None:
        return True
    return str(value).strip().lower() in UNKNOWN_CONTEXT_VALUES


def resolve_local_hour(
    timestamp: datetime,
    user_timezone: str | None = None,
    *,
    require_trusted_timezone: bool = False,
) -> tuple[int | None, str]:
    """Resolve event hour using a trusted user IANA timezone when available."""
    if user_timezone:
        tz = ZoneInfo(user_timezone)
        if timestamp.tzinfo is not None and timestamp.utcoffset() is not None:
            return timestamp.astimezone(tz).hour, "trusted_iana_timezone"
        return timestamp.hour, "naive_timestamp_with_tz_label"
    if require_trusted_timezone:
        return None, "unknown_timezone_low_confidence"
    return timestamp.hour, "raw_timestamp_hour_fallback"


FEATURE_SOURCE_CONTRACT: dict[str, dict[str, object]] = {
    "failed_login_ratio": {
        "source_fields": ["event_type", "success", "timestamp"],
        "context_source": "all_prior_user_events",
        "suspicious_history_allowed": True,
        "missing_behavior": "0.0 when no prior login events exist",
        "production_equivalent": "Event rows with timestamp < current.timestamp",
        "available_at_inference": True,
    },
    "new_device": {
        "source_fields": ["device_id"],
        "context_source": "confirmed_baseline_known_devices",
        "suspicious_history_allowed": False,
        "missing_behavior": "0 when device_id is missing/unknown or no prior history",
        "production_equivalent": "BehaviorBaseline.known_devices (normal-only enrollment)",
        "available_at_inference": True,
    },
    "unusual_hour": {
        "source_fields": ["timestamp"],
        "context_source": "trusted_user_timezone_and_baseline_usual_hours",
        "suspicious_history_allowed": False,
        "missing_behavior": "0 when require_trusted_timezone=True and user timezone is absent",
        "production_equivalent": "BehaviorBaseline.usual_hours in user IANA timezone (fallback: UTC hour <6 or >=22)",
        "available_at_inference": True,
    },
    "location_anomaly": {
        "source_fields": ["city", "country"],
        "context_source": "confirmed_baseline_known_locations",
        "suspicious_history_allowed": False,
        "missing_behavior": "0.0 when location is missing/unknown or no prior history",
        "production_equivalent": "BehaviorBaseline.known_locations (normal-only enrollment)",
        "available_at_inference": True,
    },
    "sensitive_resource_access": {
        "source_fields": ["event_type"],
        "context_source": "event_type_proxy_or_explicit_sensitivity_flag",
        "suspicious_history_allowed": False,
        "missing_behavior": "0 when not in SENSITIVE_EVENT_TYPES and no sensitivity flag supplied",
        "production_equivalent": "Event-type proxy for file_access/password_change (does not inspect resource ACLs)",
        "available_at_inference": True,
    },
    "time_since_previous_event": {
        "source_fields": ["timestamp"],
        "context_source": "all_prior_user_events",
        "suspicious_history_allowed": True,
        "missing_behavior": "0.0 when no prior events exist",
        "production_equivalent": "Minutes since max(Event.timestamp) where timestamp < current.timestamp",
        "available_at_inference": True,
    },
    "recent_event_count": {
        "source_fields": ["timestamp"],
        "context_source": "all_prior_user_events",
        "suspicious_history_allowed": True,
        "missing_behavior": "0 when no prior events exist",
        "production_equivalent": "Count of prior events within recent_window_minutes (30m)",
        "available_at_inference": True,
    },
    "device_frequency": {
        "source_fields": ["device_id"],
        "context_source": "all_prior_user_events",
        "suspicious_history_allowed": True,
        "missing_behavior": "0.0 when device_id is missing/unknown or no prior events",
        "production_equivalent": "Empirical share of device_id in prior user events",
        "available_at_inference": True,
    },
    "location_frequency": {
        "source_fields": ["city", "country"],
        "context_source": "all_prior_user_events",
        "suspicious_history_allowed": True,
        "missing_behavior": "0.0 when location is missing/unknown or no prior events",
        "production_equivalent": "Empirical share of location in prior user events",
        "available_at_inference": True,
    },
    "current_event_failed": {
        "source_fields": ["success"],
        "context_source": "current_event_only",
        "suspicious_history_allowed": False,
        "missing_behavior": "Derived as int(not bool(success)); represents operation outcome, not always auth failure",
        "production_equivalent": "not Event.success",
        "available_at_inference": True,
    },
    "event_type": {
        "source_fields": ["event_type"],
        "context_source": "current_event_only",
        "suspicious_history_allowed": False,
        "missing_behavior": "OneHotEncoder(handle_unknown='ignore')",
        "production_equivalent": "Event.event_type",
        "available_at_inference": True,
    },
}


def extract_event_features(
    event: BehavioralEvent,
    history: Sequence[BehavioralEvent],
    known_devices: set[str] | None = None,
    known_locations: set[str] | None = None,
    recent_window_minutes: int = 30,
    *,
    user_timezone: str | None = None,
    usual_hours: set[int] | None = None,
    require_trusted_timezone: bool = False,
    resource_sensitivity: bool | None = None,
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
        {d for d in known_devices if not is_missing_context_value(d)}
        if known_devices is not None
        else {
            previous.device_id
            for previous in previous_events
            if not is_missing_context_value(previous.device_id)
        }
    )

    known_locations = (
        {loc for loc in known_locations if not is_missing_context_value(loc)}
        if known_locations is not None
        else {
            previous.location
            for previous in previous_events
            if not is_missing_context_value(previous.location)
        }
    )

    device_missing = is_missing_context_value(event.device_id)
    location_missing = is_missing_context_value(event.location)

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
    # 2. Device novelty (never flag missing/unknown as novel)
    # ---------------------------------------------------------
    new_device = int(
        not device_missing
        and bool(known_devices)
        and event.device_id not in known_devices
    )

    # ---------------------------------------------------------
    # 3. Unusual hour (trusted IANA timezone & baseline hours)
    # ---------------------------------------------------------
    local_hour, _tz_source = resolve_local_hour(
        event.timestamp,
        user_timezone=user_timezone,
        require_trusted_timezone=require_trusted_timezone,
    )
    if local_hour is None:
        unusual_hour = 0
    elif usual_hours:
        unusual_hour = int(local_hour not in usual_hours)
    else:
        unusual_hour = int(local_hour < 6 or local_hour >= 22)

    # ---------------------------------------------------------
    # 4. Location novelty (never flag missing/unknown as novel)
    # ---------------------------------------------------------
    location_anomaly = float(
        not location_missing
        and bool(known_locations)
        and event.location not in known_locations
    )

    # ---------------------------------------------------------
    # 5. Sensitive resource access (explicit flag or type proxy)
    # ---------------------------------------------------------
    if resource_sensitivity is not None:
        sensitive_resource_access = int(bool(resource_sensitivity))
    else:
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
        if not is_missing_context_value(previous.device_id)
    )

    device_frequency = (
        device_counts[event.device_id] / len(previous_events)
        if previous_events and not device_missing
        else 0.0
    )

    # ---------------------------------------------------------
    # 9. Historical location frequency
    # ---------------------------------------------------------
    location_counts = Counter(
        previous.location
        for previous in previous_events
        if not is_missing_context_value(previous.location)
    )

    location_frequency = (
        location_counts[event.location] / len(previous_events)
        if previous_events and not location_missing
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