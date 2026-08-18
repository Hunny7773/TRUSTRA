from src.explainability.explainer import explain_assessment
from src.features.behavioral_features import BehavioralFeatures
from src.models.risk_engine import RiskEngine


def test_risk_explanation():
    features = BehavioralFeatures(
        new_device=1,
        location_anomaly=1.0,
    )

    assessment = RiskEngine().assess(features)

    explanation = explain_assessment(assessment)

    assert "risk" in explanation.summary.lower()
    assert len(explanation.factors) >= 2