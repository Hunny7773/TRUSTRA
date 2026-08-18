from src.features.baseline import UserBehaviorBaseline
from src.features.behavioral_features import BehavioralFeatures


def test_baseline_learns_user_behavior():
    baseline = UserBehaviorBaseline(
        user_id="user_001"
    )

    features = BehavioralFeatures(
        failed_login_ratio=0.10,
        location_anomaly=0.0,
    )

    baseline.update(
        features,
        device_id="device_001",
        location="Ahmedabad",
        hour=10,
    )

    assert "device_001" in baseline.known_devices
    assert "Ahmedabad" in baseline.known_locations
    assert 10 in baseline.usual_hours


def test_baseline_detects_new_device():
    baseline = UserBehaviorBaseline(
        user_id="user_001"
    )

    features = BehavioralFeatures()

    baseline.update(
        features,
        device_id="device_001",
        location="Ahmedabad",
        hour=10,
    )

    score = baseline.deviation_score(
        features,
        device_id="device_NEW",
        location="Ahmedabad",
        hour=10,
    )

    assert score > 0.0