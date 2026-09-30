from datetime import datetime, timedelta, timezone

import pytest

from src.data.event import BehavioralEvent
from src.ml.inference import RandomForestInference, MLInferenceResult
from src.ml.random_forest_baseline import RandomForestBaseline


def make_event(
    *,
    user_id: str = "user_001",
    event_type: str = "login",
    minutes: int = 0,
    device_id: str = "device_001",
    location: str = "Ahmedabad",
    success: bool = True,
) -> BehavioralEvent:
    return BehavioralEvent(
        user_id=user_id,
        event_type=event_type,
        timestamp=datetime(
            2026,
            8,
            10,
            10,
            0,
            tzinfo=timezone.utc,
        ) + timedelta(minutes=minutes),
        device_id=device_id,
        location=location,
        success=success,
    )


def make_training_dataframe():
    rows = []

    for i in range(20):
        rows.append(
            {
                "user_id": "user_001",
                "event_type": (
                    "login" if i % 2 == 0 else "file_access"
                ),
                "timestamp": (
                    datetime(
                        2026,
                        8,
                        1,
                        10,
                        0,
                        tzinfo=timezone.utc,
                    ) + timedelta(hours=i)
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
                "is_anomalous": 1 if i >= 15 else 0,
            }
        )

    return rows


def test_inference_requires_fitted_model():
    model = RandomForestBaseline()

    with pytest.raises(RuntimeError):
        RandomForestInference(model)


def test_inference_requires_threshold():
    model = RandomForestBaseline()

    import pandas as pd

    training = pd.DataFrame(make_training_dataframe())

    model.fit(training)

    with pytest.raises(RuntimeError):
        RandomForestInference(model)


def test_predict_event_returns_valid_result():
    import pandas as pd

    training = pd.DataFrame(make_training_dataframe())

    model = RandomForestBaseline(
        n_estimators=20,
        max_depth=5,
        random_state=42,
        n_jobs=1,
    )

    model.fit(training)
    model.threshold = 0.43

    inference = RandomForestInference(model)

    history = [
        make_event(minutes=0),
        make_event(minutes=10),
        make_event(minutes=20),
    ]

    current = make_event(
        minutes=30,
        event_type="file_access",
    )

    result = inference.predict_event(
        current,
        history,
    )

    assert isinstance(result, MLInferenceResult)
    assert 0.0 <= result.anomaly_score <= 1.0
    assert result.threshold == 0.43
    assert isinstance(result.is_anomalous, bool)


def test_inference_uses_current_event_and_history():
    import pandas as pd

    training = pd.DataFrame(make_training_dataframe())

    model = RandomForestBaseline(
        n_estimators=20,
        max_depth=5,
        random_state=42,
        n_jobs=1,
    )

    model.fit(training)
    model.threshold = 0.43

    inference = RandomForestInference(model)

    current = make_event(
        minutes=30,
        event_type="login",
        success=False,
    )

    history = [
        make_event(minutes=0, success=True),
        make_event(minutes=10, success=False),
    ]

    result = inference.predict_event(
        current,
        history,
    )

    assert 0.0 <= result.anomaly_score <= 1.0
