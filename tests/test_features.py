from src.features.behavioral_features import BehavioralFeatures


def test_behavioral_features():
    features = BehavioralFeatures(
        failed_login_ratio=0.25,
        new_device=1,
        unusual_hour=1,
        location_anomaly=0.80,
        sensitive_resource_access=1,
    )

    values = features.as_dict()

    assert values["failed_login_ratio"] == 0.25
    assert values["new_device"] == 1
    assert values["unusual_hour"] == 1
    assert values["location_anomaly"] == 0.80
    assert values["sensitive_resource_access"] == 1