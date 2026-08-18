from datetime import datetime

from src.data.event import BehavioralEvent
from src.features.extractor import extract_features


def test_feature_extraction():
    events = [
        BehavioralEvent(
            user_id="user_001",
            event_type="login",
            timestamp=datetime(2026, 8, 19, 10, 0),
            device_id="device_known",
            location="Ahmedabad",
            success=True,
        ),
        BehavioralEvent(
            user_id="user_001",
            event_type="login",
            timestamp=datetime(2026, 8, 19, 23, 30),
            device_id="device_new",
            location="Mumbai",
            success=False,
        ),
    ]

    features = extract_features(
        events,
        known_devices={"device_known"},
        known_locations={"Ahmedabad"},
    )

    assert features.failed_login_ratio == 0.5
    assert features.new_device == 1
    assert features.unusual_hour == 1
    assert features.location_anomaly == 1.0