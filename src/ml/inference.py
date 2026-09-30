from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.data.event import BehavioralEvent
from src.features.behavioral_features import BehavioralFeatures
from src.features.extractor import extract_event_features
from src.ml.random_forest_baseline import RandomForestBaseline


@dataclass(frozen=True)
class MLInferenceResult:
    """ML inference result for one behavioral event."""

    anomaly_score: float
    is_anomalous: bool
    threshold: float


class RandomForestInference:
    """
    Event-level inference adapter for TRUSTRA's trained Random Forest.

    The supplied RandomForestBaseline must already be fitted and must
    contain the validation-selected operating threshold.
    """

    def __init__(self, model: RandomForestBaseline) -> None:
        if not isinstance(model, RandomForestBaseline):
            raise TypeError(
                "model must be a RandomForestBaseline instance."
            )

        if not getattr(model, "_is_fitted", False):
            raise RuntimeError(
                "RandomForestBaseline must be fitted before inference."
            )

        if model.threshold is None:
            raise RuntimeError(
                "Random Forest validation threshold must be selected "
                "before inference."
            )

        self.model = model

    @staticmethod
    def _build_model_row(
        event: BehavioralEvent,
        features: BehavioralFeatures,
    ) -> pd.DataFrame:
        """
        Convert one event + extracted features into the model's
        established dataframe schema.

        is_anomalous is a placeholder because the current model-data
        contract requires the column. The prediction path does not use
        its value.
        """

        return pd.DataFrame(
            [
                {
                    "event_type": event.event_type,
                    "success": event.success,
                    "failed_login_ratio": features.failed_login_ratio,
                    "new_device": features.new_device,
                    "unusual_hour": features.unusual_hour,
                    "location_anomaly": features.location_anomaly,
                    "sensitive_resource_access": (
                        features.sensitive_resource_access
                    ),
                    "time_since_previous_event": (
                        features.time_since_previous_event
                    ),
                    "recent_event_count": features.recent_event_count,
                    "device_frequency": features.device_frequency,
                    "location_frequency": features.location_frequency,
                    "is_anomalous": 0,
                    "user_id": event.user_id,
                    "device_id": event.device_id,
                    "location": event.location,
                    "timestamp": event.timestamp,
                }
            ]
        )

    def predict_event(
        self,
        event: BehavioralEvent,
        history: list[BehavioralEvent] | tuple[BehavioralEvent, ...],
        *,
        known_devices: set[str] | None = None,
        known_locations: set[str] | None = None,
    ) -> MLInferenceResult:
        """
        Generate a Random Forest anomaly prediction for one event.

        Features are extracted using historical events only.
        """

        if not isinstance(event, BehavioralEvent):
            raise TypeError(
                "event must be a BehavioralEvent instance."
            )

        features = extract_event_features(
            event,
            history,
            known_devices=known_devices,
            known_locations=known_locations,
        )

        row = self._build_model_row(
            event,
            features,
        )

        score = float(
            self.model.predict_scores(row)[0]
        )

        threshold = float(self.model.threshold)

        return MLInferenceResult(
            anomaly_score=round(score, 6),
            is_anomalous=bool(score >= threshold),
            threshold=threshold,
        )
