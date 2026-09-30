from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from src.data.event import BehavioralEvent
from src.features.baseline import UserBehaviorBaseline
from src.ml.hybrid_inference import (
    HybridRiskInference,
    HybridRiskResult,
)
from src.ml.inference import RandomForestInference
from src.ml.random_forest_baseline import RandomForestBaseline
from src.ml.score_fusion import ScoreFusion


def make_event(
    *,
    event_type: str = "login",
    minutes: int = 0,
    device_id: str = "device_001",
    location: str = "Ahmedabad",
    success: bool = True,
) -> BehavioralEvent:
    return BehavioralEvent(
        user_id="user_001",
        event_type=event_type,
        timestamp=(
            datetime(
                2026,
                8,
                10,
                10,
                0,
                tzinfo=timezone.utc,
            )
            + timedelta(minutes=minutes)
        ),
        device_id=device_id,
        location=location,
        success=success,
    )


def make_training_dataframe() -> pd.DataFrame:
    rows = []

    for i in range(30):
        rows.append(
            {
                "user_id": "user_001",
                "event_type": (
                    "login"
                    if i % 2 == 0
                    else "file_access"
                ),
                "timestamp": (
                    datetime(
                        2026,
                        8,
                        1,
                        10,
                        0,
                        tzinfo=timezone.utc,
                    )
                    + timedelta(hours=i)
                ),
                "device_id": "device_001",
                "location": "Ahmedabad",
                "success": True,
                "failed_login_ratio": 0.0,
                "new_device": 0,
                "unusual_hour": 0,
                "location_anomaly": 0.0,
                "sensitive_resource_access": (
                    1 if i % 2 else 0
                ),
                "time_since_previous_event": 60.0,
                "recent_event_count": 1,
                "device_frequency": 1.0,
                "location_frequency": 1.0,
                "is_anomalous": int(i >= 22),
            }
        )

    return pd.DataFrame(rows)


def make_components():
    model = RandomForestBaseline(
        n_estimators=20,
        max_depth=5,
        random_state=42,
        n_jobs=1,
    )

    model.fit(
        make_training_dataframe()
    )

    model.threshold = 0.43

    ml = RandomForestInference(
        model
    )

    fusion = ScoreFusion(
        model_names=[
            "random_forest",
            "behavioral_risk",
        ]
    )

    reference = np.linspace(
        0.0,
        1.0,
        50,
    )

    fusion.fit_normalizers(
        {
            "random_forest": reference,
            "behavioral_risk": reference,
        }
    )

    fusion.set_config(
        weights={
            "random_forest": 0.95,
            "behavioral_risk": 0.05,
        },
        threshold=0.90,
    )

    baseline = UserBehaviorBaseline(
        user_id="user_001",
        known_devices={"device_001"},
        known_locations={"Ahmedabad"},
        usual_hours={10},
    )

    return ml, fusion, {
        "user_001": baseline,
    }


def test_requires_fitted_fusion():
    model = RandomForestBaseline(
        n_estimators=5,
        random_state=42,
        n_jobs=1,
    )

    model.fit(
        make_training_dataframe()
    )
    model.threshold = 0.43

    ml = RandomForestInference(
        model
    )

    fusion = ScoreFusion(
        model_names=[
            "random_forest",
            "behavioral_risk",
        ]
    )

    baseline = {
        "user_001": UserBehaviorBaseline(
            user_id="user_001"
        )
    }

    with pytest.raises(RuntimeError):
        HybridRiskInference(
            ml_inference=ml,
            fusion=fusion,
            baselines=baseline,
        )


def test_requires_user_baseline():
    ml, fusion, _ = make_components()

    with pytest.raises(ValueError):
        HybridRiskInference(
            ml_inference=ml,
            fusion=fusion,
            baselines={},
        )


def test_unknown_user_is_rejected():
    ml, fusion, baselines = make_components()

    inference = HybridRiskInference(
        ml_inference=ml,
        fusion=fusion,
        baselines=baselines,
    )

    event = make_event()

    event = BehavioralEvent(
        user_id="unknown_user",
        event_type=event.event_type,
        timestamp=event.timestamp,
        device_id=event.device_id,
        location=event.location,
        success=event.success,
    )

    with pytest.raises(RuntimeError):
        inference.predict_event(
            event,
            [],
        )


def test_predict_event_returns_complete_hybrid_result():
    ml, fusion, baselines = make_components()

    inference = HybridRiskInference(
        ml_inference=ml,
        fusion=fusion,
        baselines=baselines,
    )

    history = [
        make_event(minutes=0),
        make_event(minutes=10),
        make_event(minutes=20),
    ]

    current = make_event(
        event_type="file_access",
        minutes=30,
    )

    result = inference.predict_event(
        current,
        history,
    )

    assert isinstance(
        result,
        HybridRiskResult,
    )

    assert 0.0 <= result.ml_anomaly_score <= 1.0
    assert 0.0 <= result.behavioral_score <= 1.0
    assert 0.0 <= result.behavioral_deviation <= 1.0
    assert 0.0 <= result.fused_score <= 1.0
    assert result.threshold == 0.90
    assert isinstance(
        result.is_anomalous,
        bool,
    )
    assert isinstance(
        result.reasons,
        tuple,
    )


def test_frozen_fusion_configuration_is_used():
    ml, fusion, baselines = make_components()

    inference = HybridRiskInference(
        ml_inference=ml,
        fusion=fusion,
        baselines=baselines,
    )

    assert inference.fusion.config.weights == {
        "random_forest": 0.95,
        "behavioral_risk": 0.05,
    }

    assert inference.fusion.config.threshold == 0.90