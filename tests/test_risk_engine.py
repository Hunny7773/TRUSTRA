from src.features.behavioral_features import BehavioralFeatures
from src.models.risk_engine import RiskEngine


def test_low_risk_assessment():
    features = BehavioralFeatures()

    assessment = RiskEngine().assess(features)

    assert assessment.score == 0.0
    assert assessment.level == "LOW"
    assert len(assessment.reasons) == 1


def test_high_risk_assessment():
    features = BehavioralFeatures(
        failed_login_ratio=1.0,
        new_device=1,
        unusual_hour=1,
        location_anomaly=1.0,
        sensitive_resource_access=1,
    )

    assessment = RiskEngine().assess(
        features,
        deviation_score=1.0,
    )

    assert assessment.score == 1.0
    assert assessment.level == "CRITICAL"
    assert len(assessment.reasons) >= 5


def test_risk_score_is_bounded():
    features = BehavioralFeatures(
        failed_login_ratio=1.0,
        new_device=1,
        unusual_hour=1,
        location_anomaly=1.0,
        sensitive_resource_access=1,
    )

    assessment = RiskEngine().assess(
        features,
        deviation_score=10.0,
    )

    assert 0.0 <= assessment.score <= 1.0