from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from src.features.baseline import UserBehaviorBaseline
from src.ml.artifacts import (
    load_hybrid_inference,
    load_trustra_artifact,
    save_trustra_artifact,
)
from src.ml.inference import RandomForestInference
from src.ml.random_forest_baseline import RandomForestBaseline
from src.ml.score_fusion import ScoreFusion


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

    training = make_training_dataframe()

    model.fit(training)
    model.threshold = 0.43

    fusion = ScoreFusion(
        model_names=[
            "random_forest",
            "behavioral_risk",
        ]
    )

    fusion.fit_normalizers(
        {
            "random_forest": [
                i / 49
                for i in range(50)
            ],
            "behavioral_risk": [
                i / 49
                for i in range(50)
            ],
        }
    )

    fusion.set_config(
        weights={
            "random_forest": 0.95,
            "behavioral_risk": 0.05,
        },
        threshold=0.90,
    )

    baselines = {
        "user_001": UserBehaviorBaseline(
            user_id="user_001",
            known_devices={"device_001"},
            known_locations={"Ahmedabad"},
            usual_hours={10},
        )
    }

    return model, fusion, baselines


def test_save_and_load_artifact(tmp_path):
    model, fusion, baselines = make_components()

    path = (
        tmp_path
        / "trustra_model.joblib"
    )

    saved_path = save_trustra_artifact(
        path,
        random_forest=model,
        score_fusion=fusion,
        baselines=baselines,
    )

    assert saved_path.exists()

    artifact = load_trustra_artifact(
        saved_path
    )

    assert artifact["schema_version"] == "1.0"
    assert artifact["rf_threshold"] == 0.43
    assert (
        artifact["score_fusion"].config.weights[
            "random_forest"
        ]
        == 0.95
    )
    assert (
        artifact["score_fusion"].config.weights[
            "behavioral_risk"
        ]
        == 0.05
    )
    assert artifact["score_fusion"].config.threshold == 0.90
    assert set(
        artifact["baselines"]
    ) == {"user_001"}


def test_loaded_model_can_predict(tmp_path):
    model, fusion, baselines = make_components()

    path = (
        tmp_path
        / "trustra_model.joblib"
    )

    save_trustra_artifact(
        path,
        random_forest=model,
        score_fusion=fusion,
        baselines=baselines,
    )

    artifact = load_trustra_artifact(
        path
    )

    loaded_model = artifact[
        "random_forest"
    ]

    scores = loaded_model.predict_scores(
        make_training_dataframe()
    )

    assert len(scores) == 30
    assert all(
        0.0 <= score <= 1.0
        for score in scores
    )


def test_loaded_hybrid_components_are_ready(tmp_path):
    model, fusion, baselines = make_components()

    path = (
        tmp_path
        / "trustra_model.joblib"
    )

    save_trustra_artifact(
        path,
        random_forest=model,
        score_fusion=fusion,
        baselines=baselines,
    )

    ml_inference, loaded_fusion, loaded_baselines = (
        load_hybrid_inference(path)
    )

    assert isinstance(
        ml_inference,
        RandomForestInference,
    )
    assert isinstance(
        loaded_fusion,
        ScoreFusion,
    )
    assert loaded_fusion.is_fitted
    assert loaded_fusion.is_configured
    assert set(
        loaded_baselines
    ) == {"user_001"}


def test_save_requires_fitted_model(tmp_path):
    model = RandomForestBaseline()

    fusion = ScoreFusion(
        model_names=[
            "random_forest",
            "behavioral_risk",
        ]
    )

    baselines = {
        "user_001": UserBehaviorBaseline(
            user_id="user_001"
        )
    }

    with pytest.raises(RuntimeError):
        save_trustra_artifact(
            tmp_path
            / "trustra_model.joblib",
            random_forest=model,
            score_fusion=fusion,
            baselines=baselines,
        )

def test_loaded_artifact_performs_hybrid_inference(tmp_path):
    from datetime import datetime, timedelta, timezone

    from src.data.event import BehavioralEvent
    from src.ml.hybrid_inference import HybridRiskInference

    model, fusion, baselines = make_components()

    path = (
        tmp_path
        / "trustra_model.joblib"
    )

    save_trustra_artifact(
        path,
        random_forest=model,
        score_fusion=fusion,
        baselines=baselines,
    )

    ml_inference, loaded_fusion, loaded_baselines = (
        load_hybrid_inference(path)
    )

    inference = HybridRiskInference(
        ml_inference=ml_inference,
        fusion=loaded_fusion,
        baselines=loaded_baselines,
    )

    history = [
        BehavioralEvent(
            user_id="user_001",
            event_type="login",
            timestamp=datetime(
                2026,
                8,
                10,
                10,
                0,
                tzinfo=timezone.utc,
            ),
            device_id="device_001",
            location="Ahmedabad",
            success=True,
        ),
        BehavioralEvent(
            user_id="user_001",
            event_type="login",
            timestamp=datetime(
                2026,
                8,
                10,
                10,
                10,
                tzinfo=timezone.utc,
            ),
            device_id="device_001",
            location="Ahmedabad",
            success=True,
        ),
    ]

    current_event = BehavioralEvent(
        user_id="user_001",
        event_type="password_change",
        timestamp=datetime(
            2026,
            8,
            10,
            10,
            20,
            tzinfo=timezone.utc,
        ),
        device_id="device_001",
        location="Ahmedabad",
        success=True,
    )

    result = inference.predict_event(
        current_event,
        history,
    )

    assert 0.0 <= result.ml_anomaly_score <= 1.0
    assert 0.0 <= result.behavioral_score <= 1.0
    assert 0.0 <= result.fused_score <= 1.0
    assert 0.0 <= result.threshold <= 1.0
    assert isinstance(
        result.is_anomalous,
        bool,
    )
    assert result.reasons