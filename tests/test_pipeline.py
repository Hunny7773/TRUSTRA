from datetime import datetime

from src.core.pipeline import TrustraPipeline
from src.data.event import BehavioralEvent
from src.features.baseline import UserBehaviorBaseline
from src.features.behavioral_features import BehavioralFeatures


def test_trustra_pipeline():
    baseline = UserBehaviorBaseline(
        user_id="user_001"
    )

    baseline.update(
        BehavioralFeatures(),
        device_id="device_known",
        location="Ahmedabad",
        hour=10,
    )

    events = [
        BehavioralEvent(
            user_id="user_001",
            event_type="login",
            timestamp=datetime(2026, 8, 19, 23, 30),
            device_id="device_new",
            location="Mumbai",
            success=False,
        )
    ]

    result = TrustraPipeline().analyze(
        events,
        baseline,
    )

    assert result.assessment.score > 0.0
    assert result.assessment.level in {
        "LOW",
        "MEDIUM",
        "HIGH",
        "CRITICAL",
    }

    assert result.explanation.summary
    assert len(result.explanation.factors) > 0