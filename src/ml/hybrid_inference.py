from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from src.data.event import BehavioralEvent
from src.features.baseline import UserBehaviorBaseline
from src.features.extractor import extract_event_features
from src.ml.inference import RandomForestInference
from src.ml.score_fusion import ScoreFusion
from src.models.risk_engine import RiskAssessment, RiskEngine


@dataclass(frozen=True)
class HybridRiskResult:
    """Complete TRUSTRA hybrid inference result for one event."""

    ml_anomaly_score: float
    ml_anomalous: bool

    behavioral_score: float
    behavioral_deviation: float
    behavioral_level: str
    behavioral_reasons: tuple[str, ...]

    fused_score: float
    threshold: float
    is_anomalous: bool

    reasons: tuple[str, ...]


class HybridRiskInference:
    """
    TRUSTRA hybrid event-level inference.

    Combines:
        1. Random Forest anomaly probability
        2. Existing transparent behavioral RiskEngine score

    The ScoreFusion instance must already contain:
        - validation-fitted normalizers
        - frozen validation-selected weights
        - frozen validation-selected threshold
    """

    def __init__(
        self,
        *,
        ml_inference: RandomForestInference,
        fusion: ScoreFusion,
        baselines: Mapping[str, UserBehaviorBaseline],
        risk_engine: RiskEngine | None = None,
    ) -> None:
        if not isinstance(
            ml_inference,
            RandomForestInference,
        ):
            raise TypeError(
                "ml_inference must be a RandomForestInference instance."
            )

        if not isinstance(
            fusion,
            ScoreFusion,
        ):
            raise TypeError(
                "fusion must be a ScoreFusion instance."
            )

        if not fusion.is_fitted:
            raise RuntimeError(
                "ScoreFusion normalizers must be fitted before inference."
            )

        if not fusion.is_configured:
            raise RuntimeError(
                "ScoreFusion configuration must be frozen before inference."
            )

        if not baselines:
            raise ValueError(
                "At least one user baseline is required."
            )

        self.ml_inference = ml_inference
        self.fusion = fusion
        self.baselines = dict(baselines)
        self.risk_engine = (
            risk_engine
            if risk_engine is not None
            else RiskEngine()
        )

    def predict_event(
        self,
        event: BehavioralEvent,
        history: Sequence[BehavioralEvent],
        *,
        known_devices: set[str] | None = None,
        known_locations: set[str] | None = None,
    ) -> HybridRiskResult:
        """Generate the complete TRUSTRA hybrid risk result."""

        if not isinstance(
            event,
            BehavioralEvent,
        ):
            raise TypeError(
                "event must be a BehavioralEvent instance."
            )

        if event.user_id not in self.baselines:
            raise RuntimeError(
                f"No baseline exists for user '{event.user_id}'."
            )

        baseline = self.baselines[event.user_id]

        effective_known_devices = (
            set(known_devices)
            if known_devices is not None
            else baseline.known_devices
        )

        effective_known_locations = (
            set(known_locations)
            if known_locations is not None
            else baseline.known_locations
        )

        features = extract_event_features(
            event,
            history,
            known_devices=effective_known_devices,
            known_locations=effective_known_locations,
        )

        deviation = baseline.deviation_score(
            features,
            device_id=event.device_id,
            location=event.location,
            hour=event.timestamp.hour,
            event_type=event.event_type,
        )

        behavioral_assessment: RiskAssessment = (
            self.risk_engine.assess(
                features,
                deviation_score=deviation,
            )
        )

        ml_result = self.ml_inference.predict_event(
            event,
            history,
            known_devices=effective_known_devices,
            known_locations=effective_known_locations,
        )

        fused_score = float(
            self.fusion.predict_scores(
                {
                    "random_forest": [ml_result.anomaly_score],
                    "behavioral_risk": [
                        behavioral_assessment.score
                    ],
                }
            )[0]
        )

        threshold = float(
            self.fusion.config.threshold
        )

        final_anomalous = (
            fused_score >= threshold
        )

        reasons = list(
            behavioral_assessment.reasons
        )

        baseline_event_rates = getattr(baseline, "event_type_rates", {})
        if baseline_event_rates and event.event_type not in baseline_event_rates:
            reasons.append("Event type is absent from the confirmed user baseline.")
        if baseline.usual_hours and event.timestamp.hour not in baseline.usual_hours:
            reasons.append("Activity hour is outside the user's confirmed usual hours.")

        if ml_result.is_anomalous:
            reasons.append(
                "Random Forest anomaly score reached "
                "its validation-selected operating threshold."
            )

        if final_anomalous:
            reasons.append(
                "Hybrid anomaly score reached "
                "the frozen TRUSTRA fusion threshold."
            )

        return HybridRiskResult(
            ml_anomaly_score=round(
                ml_result.anomaly_score,
                6,
            ),
            ml_anomalous=ml_result.is_anomalous,
            behavioral_score=round(
                behavioral_assessment.score,
                4,
            ),
            behavioral_deviation=round(
                deviation,
                4,
            ),
            behavioral_level=(
                behavioral_assessment.level
            ),
            behavioral_reasons=(
                behavioral_assessment.reasons
            ),
            fused_score=round(
                fused_score,
                6,
            ),
            threshold=round(
                threshold,
                6,
            ),
            is_anomalous=final_anomalous,
            reasons=tuple(reasons),
        )
