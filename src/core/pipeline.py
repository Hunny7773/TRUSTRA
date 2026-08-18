from collections.abc import Sequence
from dataclasses import dataclass

from src.data.event import BehavioralEvent
from src.explainability.explainer import RiskExplanation, explain_assessment
from src.features.baseline import UserBehaviorBaseline
from src.features.extractor import extract_features
from src.models.risk_engine import RiskAssessment, RiskEngine


@dataclass(frozen=True)
class TrustraResult:
    """Complete TRUSTRA decision."""

    assessment: RiskAssessment
    explanation: RiskExplanation


class TrustraPipeline:
    """End-to-end TRUSTRA behavioral risk pipeline."""

    def __init__(self) -> None:
        self.risk_engine = RiskEngine()

    def analyze(
        self,
        events: Sequence[BehavioralEvent],
        baseline: UserBehaviorBaseline,
    ) -> TrustraResult:
        """Analyze behavioral events and produce a risk decision."""

        if not events:
            raise ValueError("At least one behavioral event is required.")

        features = extract_features(
            events,
            known_devices=baseline.known_devices,
            known_locations=baseline.known_locations,
        )

        latest_event = events[-1]

        deviation = baseline.deviation_score(
            features,
            device_id=latest_event.device_id,
            location=latest_event.location,
            hour=latest_event.timestamp.hour,
        )

        assessment = self.risk_engine.assess(
            features,
            deviation_score=deviation,
        )

        explanation = explain_assessment(assessment)

        return TrustraResult(
            assessment=assessment,
            explanation=explanation,
        )