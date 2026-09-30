from datetime import datetime

import pytest

from src.data.event import BehavioralEvent
from src.features.extractor import (
    extract_event_features,
    extract_features,
)


def make_event(
    user_id: str = "user_001",
    event_type: str = "login",
    timestamp: datetime | None = None,
    device_id: str = "device_001",
    location: str = "Ahmedabad",
    success: bool = True,
) -> BehavioralEvent:
    """Create a reusable test event."""

    return BehavioralEvent(
        user_id=user_id,
        event_type=event_type,
        timestamp=timestamp or datetime(2026, 8, 10, 10, 0),
        device_id=device_id,
        location=location,
        success=success,
    )


def test_feature_extraction():
    """Backward-compatible sequence-level extraction still works."""

    event = make_event(
        event_type="login",
        success=False,
    )

    features = extract_features([event])

    assert features is not None
    assert features.failed_login_ratio == 1.0
    assert features.unusual_hour == 0
    assert features.new_device == 1
    assert features.location_anomaly == 1.0
    assert features.sensitive_resource_access == 0


def test_empty_event_sequence_returns_default_features():
    """Empty input should return a safe default feature vector."""

    features = extract_features([])

    assert features.failed_login_ratio == 0.0
    assert features.new_device == 0
    assert features.unusual_hour == 0
    assert features.location_anomaly == 0.0
    assert features.sensitive_resource_access == 0
    assert features.time_since_previous_event == 0.0
    assert features.recent_event_count == 0
    assert features.device_frequency == 0.0
    assert features.location_frequency == 0.0


def test_first_event_has_no_historical_behavior():
    """First event should not be considered new against empty history."""

    current = make_event(
        timestamp=datetime(2026, 8, 10, 10, 0),
        device_id="device_new",
        location="London",
    )

    features = extract_event_features(
        current,
        [],
    )

    assert features.new_device == 0
    assert features.location_anomaly == 0.0
    assert features.failed_login_ratio == 0.0
    assert features.time_since_previous_event == 0.0
    assert features.recent_event_count == 0
    assert features.device_frequency == 0.0
    assert features.location_frequency == 0.0


def test_new_device_is_detected_from_user_history():
    """A device not previously used by the user should be flagged."""

    history = [
        make_event(
            timestamp=datetime(2026, 8, 10, 9, 0),
            device_id="device_001",
        )
    ]

    current = make_event(
        timestamp=datetime(2026, 8, 10, 10, 0),
        device_id="device_002",
    )

    features = extract_event_features(
        current,
        history,
    )

    assert features.new_device == 1


def test_known_device_is_not_new():
    """A previously observed device should not be flagged."""

    history = [
        make_event(
            timestamp=datetime(2026, 8, 10, 9, 0),
            device_id="device_001",
        )
    ]

    current = make_event(
        timestamp=datetime(2026, 8, 10, 10, 0),
        device_id="device_001",
    )

    features = extract_event_features(
        current,
        history,
    )

    assert features.new_device == 0


def test_custom_known_device_list_is_respected():
    """Explicit known_devices should override inferred device history."""

    history = [
        make_event(
            timestamp=datetime(2026, 8, 10, 9, 0),
            device_id="device_001",
        )
    ]

    current = make_event(
        timestamp=datetime(2026, 8, 10, 10, 0),
        device_id="device_999",
    )

    features = extract_event_features(
        current,
        history,
        known_devices={"device_999"},
    )

    assert features.new_device == 0


def test_new_location_is_detected():
    """A location not previously observed for the user should be flagged."""

    history = [
        make_event(
            timestamp=datetime(2026, 8, 10, 9, 0),
            location="Ahmedabad",
        )
    ]

    current = make_event(
        timestamp=datetime(2026, 8, 10, 10, 0),
        location="London",
    )

    features = extract_event_features(
        current,
        history,
    )

    assert features.location_anomaly == 1.0


def test_known_location_is_not_anomalous():
    """A previously observed location should not be flagged."""

    history = [
        make_event(
            timestamp=datetime(2026, 8, 10, 9, 0),
            location="Ahmedabad",
        )
    ]

    current = make_event(
        timestamp=datetime(2026, 8, 10, 10, 0),
        location="Ahmedabad",
    )

    features = extract_event_features(
        current,
        history,
    )

    assert features.location_anomaly == 0.0


def test_custom_known_location_list_is_respected():
    """Explicit known_locations should override inferred location history."""

    history = [
        make_event(
            timestamp=datetime(2026, 8, 10, 9, 0),
            location="Ahmedabad",
        )
    ]

    current = make_event(
        timestamp=datetime(2026, 8, 10, 10, 0),
        location="London",
    )

    features = extract_event_features(
        current,
        history,
        known_locations={"London"},
    )

    assert features.location_anomaly == 0.0


def test_unusual_hour_is_detected():
    """Late-night and early-morning activity should be flagged."""

    history = [
        make_event(
            timestamp=datetime(2026, 8, 10, 10, 0),
        )
    ]

    current = make_event(
        timestamp=datetime(2026, 8, 10, 23, 0),
    )

    features = extract_event_features(
        current,
        history,
    )

    assert features.unusual_hour == 1


def test_normal_hour_is_not_flagged():
    """Normal working-hour activity should not be marked unusual."""

    history = [
        make_event(
            timestamp=datetime(2026, 8, 10, 9, 0),
        )
    ]

    current = make_event(
        timestamp=datetime(2026, 8, 10, 14, 0),
    )

    features = extract_event_features(
        current,
        history,
    )

    assert features.unusual_hour == 0


def test_failed_login_ratio_uses_historical_logins():
    """Historical failed-login ratio should be calculated correctly."""

    history = [
        make_event(
            event_type="login",
            timestamp=datetime(2026, 8, 10, 8, 0),
            success=True,
        ),
        make_event(
            event_type="login",
            timestamp=datetime(2026, 8, 10, 9, 0),
            success=False,
        ),
        make_event(
            event_type="login",
            timestamp=datetime(2026, 8, 10, 9, 30),
            success=False,
        ),
    ]

    current = make_event(
        event_type="login",
        timestamp=datetime(2026, 8, 10, 10, 0),
    )

    features = extract_event_features(
        current,
        history,
    )

    assert features.failed_login_ratio == pytest.approx(2 / 3)


def test_current_failed_login_does_not_change_historical_ratio():
    """The current event must not be included in historical behavior."""

    history = [
        make_event(
            event_type="login",
            timestamp=datetime(2026, 8, 10, 9, 0),
            success=True,
        ),
    ]

    current = make_event(
        event_type="login",
        timestamp=datetime(2026, 8, 10, 10, 0),
        success=False,
    )

    features = extract_event_features(
        current,
        history,
    )

    assert features.failed_login_ratio == 0.0


def test_temporal_features_are_computed_from_history():
    """
    Time since the previous event and recent activity count
    should use the configured 30-minute window.
    """

    history = [
        make_event(
            timestamp=datetime(2026, 8, 10, 9, 40),
        ),
        make_event(
            timestamp=datetime(2026, 8, 10, 9, 50),
        ),
    ]

    current = make_event(
        timestamp=datetime(2026, 8, 10, 10, 0),
    )

    features = extract_event_features(
        current,
        history,
    )

    assert features.time_since_previous_event == 10.0
    assert features.recent_event_count == 2


def test_recent_event_count_excludes_events_outside_window():
    """Events older than 30 minutes should not count as recent."""

    history = [
        make_event(
            timestamp=datetime(2026, 8, 10, 9, 29),
        ),
        make_event(
            timestamp=datetime(2026, 8, 10, 9, 45),
        ),
        make_event(
            timestamp=datetime(2026, 8, 10, 9, 55),
        ),
    ]

    current = make_event(
        timestamp=datetime(2026, 8, 10, 10, 0),
    )

    features = extract_event_features(
        current,
        history,
    )

    assert features.recent_event_count == 2


def test_device_and_location_frequency_are_user_relative():
    """Device and location frequencies should be calculated from user history."""

    history = [
        make_event(
            timestamp=datetime(2026, 8, 10, 8, 0),
            device_id="device_001",
            location="Ahmedabad",
        ),
        make_event(
            timestamp=datetime(2026, 8, 10, 9, 0),
            device_id="device_001",
            location="Ahmedabad",
        ),
        make_event(
            timestamp=datetime(2026, 8, 10, 9, 30),
            device_id="device_002",
            location="London",
        ),
    ]

    current = make_event(
        timestamp=datetime(2026, 8, 10, 10, 0),
        device_id="device_001",
        location="Ahmedabad",
    )

    features = extract_event_features(
        current,
        history,
    )

    assert features.device_frequency == pytest.approx(2 / 3)
    assert features.location_frequency == pytest.approx(2 / 3)


def test_unknown_device_has_zero_historical_frequency():
    """A never-seen device should have zero historical frequency."""

    history = [
        make_event(
            timestamp=datetime(2026, 8, 10, 9, 0),
            device_id="device_001",
        )
    ]

    current = make_event(
        timestamp=datetime(2026, 8, 10, 10, 0),
        device_id="device_unknown",
    )

    features = extract_event_features(
        current,
        history,
    )

    assert features.device_frequency == 0.0
    assert features.new_device == 1


def test_unknown_location_has_zero_historical_frequency():
    """A never-seen location should have zero historical frequency."""

    history = [
        make_event(
            timestamp=datetime(2026, 8, 10, 9, 0),
            location="Ahmedabad",
        )
    ]

    current = make_event(
        timestamp=datetime(2026, 8, 10, 10, 0),
        location="London",
    )

    features = extract_event_features(
        current,
        history,
    )

    assert features.location_frequency == 0.0
    assert features.location_anomaly == 1.0


def test_sensitive_file_access_is_detected():
    """File access is treated as a sensitive TRUSTRA event."""

    history = [
        make_event(
            timestamp=datetime(2026, 8, 10, 9, 0),
        )
    ]

    current = make_event(
        event_type="file_access",
        timestamp=datetime(2026, 8, 10, 10, 0),
    )

    features = extract_event_features(
        current,
        history,
    )

    assert features.sensitive_resource_access == 1


def test_sensitive_password_change_is_detected():
    """Password changes are treated as sensitive TRUSTRA events."""

    history = [
        make_event(
            timestamp=datetime(2026, 8, 10, 9, 0),
        )
    ]

    current = make_event(
        event_type="password_change",
        timestamp=datetime(2026, 8, 10, 10, 0),
    )

    features = extract_event_features(
        current,
        history,
    )

    assert features.sensitive_resource_access == 1


def test_normal_event_is_not_sensitive():
    """Normal profile activity should not be classified as sensitive."""

    history = [
        make_event(
            timestamp=datetime(2026, 8, 10, 9, 0),
        )
    ]

    current = make_event(
        event_type="profile_update",
        timestamp=datetime(2026, 8, 10, 10, 0),
    )

    features = extract_event_features(
        current,
        history,
    )

    assert features.sensitive_resource_access == 0


def test_future_events_do_not_leak_into_features():
    """
    Events after the current event must never influence
    the current feature vector.
    """

    future_event = make_event(
        timestamp=datetime(2026, 8, 10, 11, 0),
        device_id="future_device",
        location="London",
        success=False,
    )

    current = make_event(
        timestamp=datetime(2026, 8, 10, 10, 0),
        device_id="current_device",
        location="Ahmedabad",
        success=True,
    )

    features = extract_event_features(
        current,
        [future_event],
    )

    assert features.new_device == 0
    assert features.location_anomaly == 0.0
    assert features.failed_login_ratio == 0.0
    assert features.time_since_previous_event == 0.0
    assert features.recent_event_count == 0
    assert features.device_frequency == 0.0
    assert features.location_frequency == 0.0


def test_other_users_are_not_used_for_behavioral_history():
    """
    Behavioral history must be isolated to the current user's identity.
    """

    other_user_event = make_event(
        user_id="user_002",
        timestamp=datetime(2026, 8, 10, 9, 0),
        device_id="device_other",
        location="London",
        success=False,
    )

    current = make_event(
        user_id="user_001",
        timestamp=datetime(2026, 8, 10, 10, 0),
        device_id="device_001",
        location="Ahmedabad",
    )

    features = extract_event_features(
        current,
        [other_user_event],
    )

    assert features.new_device == 0
    assert features.location_anomaly == 0.0
    assert features.failed_login_ratio == 0.0
    assert features.recent_event_count == 0
    assert features.time_since_previous_event == 0.0
    assert features.device_frequency == 0.0
    assert features.location_frequency == 0.0


def test_feature_vector_contains_all_ml_features():
    """The serialized feature vector should contain every ML feature."""

    history = [
        make_event(
            timestamp=datetime(2026, 8, 10, 9, 30),
        )
    ]

    current = make_event(
        timestamp=datetime(2026, 8, 10, 10, 0),
    )

    features = extract_event_features(
        current,
        history,
    )

    result = features.as_dict()

    expected_keys = {
        "failed_login_ratio",
        "new_device",
        "unusual_hour",
        "location_anomaly",
        "sensitive_resource_access",
        "time_since_previous_event",
        "recent_event_count",
        "device_frequency",
        "location_frequency",
    }

    assert set(result.keys()) == expected_keys