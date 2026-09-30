from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from src.features.baseline import UserBehaviorBaseline
from src.ml.hybrid_training import (
    build_training_baselines,
    train_hybrid_model,
)


def make_dataframe(
    rows: int = 30,
) -> pd.DataFrame:
    """
    Create a small valid binary-class TRUSTRA dataset.

    Every fifth row is anomalous so that any reasonable split
    used by these tests contains both classes.
    """

    data = []

    for i in range(rows):
        data.append(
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
                    1
                    if i % 2
                    else 0
                ),
                "time_since_previous_event": 60.0,
                "recent_event_count": 1,
                "device_frequency": 1.0,
                "location_frequency": 1.0,
                "is_anomalous": int(
                    i % 5 == 0
                ),
            }
        )

    return pd.DataFrame(data)


def test_build_training_baselines_uses_normal_events_only():
    dataframe = make_dataframe()

    baselines = build_training_baselines(
        dataframe
    )

    assert set(
        baselines
    ) == {"user_001"}

    baseline = baselines[
        "user_001"
    ]

    assert isinstance(
        baseline,
        UserBehaviorBaseline,
    )

    assert (
        "device_001"
        in baseline.known_devices
    )

    assert (
        "Ahmedabad"
        in baseline.known_locations
    )


def test_hybrid_training_returns_fitted_components():
    dataframe = make_dataframe()

    training = dataframe.iloc[:20].copy()
    validation = dataframe.iloc[20:].copy()

    result = train_hybrid_model(
        training,
        validation,
        weight_step=0.10,
    )

    assert (
        result.random_forest._is_fitted
    )

    assert (
        result.random_forest.threshold
        is not None
    )

    assert (
        result.score_fusion.is_fitted
    )

    assert (
        result.score_fusion.is_configured
    )

    assert set(
        result.score_fusion.config.weights
    ) == {
        "random_forest",
        "behavioral_risk",
    }

    assert (
        abs(
            sum(
                result
                .score_fusion
                .config
                .weights
                .values()
            )
            - 1.0
        )
        < 1e-8
    )

    assert (
        0.0
        <= result.validation_f1
        <= 1.0
    )

    assert (
        0.0
        <= result.validation_precision
        <= 1.0
    )

    assert (
        0.0
        <= result.validation_recall
        <= 1.0
    )

    assert (
        0.0
        <= result.validation_roc_auc
        <= 1.0
    )

    assert (
        0.0
        <= result.validation_pr_auc
        <= 1.0
    )


def test_hybrid_training_does_not_require_test_data():
    dataframe = make_dataframe()

    training = dataframe.iloc[:20].copy()
    validation = dataframe.iloc[20:].copy()

    result = train_hybrid_model(
        training,
        validation,
        weight_step=0.20,
    )

    assert result.baselines
    assert "user_001" in result.baselines


def test_hybrid_training_rejects_single_class_training_data():
    dataframe = make_dataframe()

    training = dataframe.iloc[:20].copy()
    validation = dataframe.iloc[20:].copy()

    # Deliberately create the failure case that caused
    # the original IndexError.
    training["is_anomalous"] = 0

    with pytest.raises(
        ValueError,
        match="Training data must contain both classes 0 and 1",
    ):
        train_hybrid_model(
            training,
            validation,
            weight_step=0.10,
        )