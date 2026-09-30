from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from src.ml.isolation_forest_baseline import (
    IsolationForestBaseline,
    IsolationForestBaselineResult,
    run_isolation_forest_baseline,
)


def make_dataframe(
    rows: int = 30,
    anomaly_start: int = 15,
) -> pd.DataFrame:
    """Create deterministic behavioral data for testing."""

    event_types = [
        "login",
        "file_access",
        "password_change",
        "profile_update",
        "logout",
    ]

    records = []

    for index in range(rows):
        anomaly = int(
            index >= anomaly_start
        )

        records.append(
            {
                "user_id": f"user_{index % 5 + 1:03d}",
                "event_type": event_types[
                    index % len(event_types)
                ],
                "timestamp": (
                    datetime(2026, 8, 1, 8, 0)
                    + timedelta(minutes=index)
                ),
                "device_id": (
                    "device_normal"
                    if not anomaly
                    else f"device_anomaly_{index}"
                ),
                "location": (
                    "Ahmedabad"
                    if not anomaly
                    else "London"
                ),
                "success": not anomaly,
                "failed_login_ratio": (
                    0.05
                    if not anomaly
                    else 0.8
                ),
                "new_device": anomaly,
                "unusual_hour": anomaly,
                "location_anomaly": float(
                    anomaly
                ),
                "sensitive_resource_access": anomaly,
                "time_since_previous_event": (
                    60.0
                    if not anomaly
                    else 1.0
                ),
                "recent_event_count": (
                    0
                    if not anomaly
                    else 3
                ),
                "device_frequency": (
                    0.8
                    if not anomaly
                    else 0.05
                ),
                "location_frequency": (
                    0.9
                    if not anomaly
                    else 0.05
                ),
                "is_anomalous": anomaly,
            }
        )

    return pd.DataFrame(records)


def test_model_can_be_created():
    model = IsolationForestBaseline(
        n_estimators=30
    )

    assert isinstance(
        model,
        IsolationForestBaseline,
    )


def test_invalid_hyperparameters_are_rejected():
    with pytest.raises(
        ValueError,
        match="n_estimators",
    ):
        IsolationForestBaseline(
            n_estimators=0
        )

    with pytest.raises(
        ValueError,
        match="max_samples",
    ):
        IsolationForestBaseline(
            max_samples=0
        )

    with pytest.raises(
        ValueError,
        match="contamination",
    ):
        IsolationForestBaseline(
            contamination=0.0
        )

    with pytest.raises(
        ValueError,
        match="contamination",
    ):
        IsolationForestBaseline(
            contamination=0.9
        )

    with pytest.raises(
        ValueError,
        match="max_features",
    ):
        IsolationForestBaseline(
            max_features=0
        )


def test_model_fits_without_using_labels():
    dataframe = make_dataframe()

    model = IsolationForestBaseline(
        n_estimators=30
    )

    model.fit(
        dataframe
    )

    assert model._is_fitted is True
    assert len(model.feature_names) > 0


def test_prediction_scores_are_finite():
    dataframe = make_dataframe()

    model = IsolationForestBaseline(
        n_estimators=30
    )

    model.fit(
        dataframe
    )

    scores = model.predict_scores(
        dataframe
    )

    assert scores.shape == (
        len(dataframe),
    )

    assert np.isfinite(
        scores
    ).all()


def test_higher_score_means_more_anomalous():
    dataframe = make_dataframe()

    model = IsolationForestBaseline(
        n_estimators=100
    )

    model.fit(
        dataframe
    )

    scores = model.predict_scores(
        dataframe
    )

    normal_mean = scores[
        dataframe["is_anomalous"] == 0
    ].mean()

    anomaly_mean = scores[
        dataframe["is_anomalous"] == 1
    ].mean()

    assert anomaly_mean > normal_mean


def test_prediction_before_fit_is_rejected():
    model = IsolationForestBaseline(
        n_estimators=20
    )

    with pytest.raises(
        RuntimeError,
        match="must be fitted",
    ):
        model.predict_scores(
            make_dataframe()
        )


def test_validation_threshold_analysis_works():
    dataframe = make_dataframe()

    model = IsolationForestBaseline(
        n_estimators=30
    )

    model.fit(
        dataframe
    )

    analysis = (
        model.analyze_validation_thresholds(
            dataframe
        )
    )

    assert not analysis.empty
    assert "threshold" in analysis.columns
    assert "f1" in analysis.columns
    assert "precision" in analysis.columns
    assert "recall" in analysis.columns


def test_validation_threshold_is_selected():
    dataframe = make_dataframe()

    model = IsolationForestBaseline(
        n_estimators=30
    )

    model.fit(
        dataframe
    )

    threshold = (
        model.select_validation_threshold(
            dataframe
        )
    )

    assert np.isfinite(
        threshold
    )

    assert model.threshold == threshold


def test_validation_evaluation_selects_threshold():
    dataframe = make_dataframe()

    model = IsolationForestBaseline(
        n_estimators=30
    )

    model.fit(
        dataframe
    )

    metrics = (
        model.evaluate_validation(
            dataframe
        )
    )

    assert model.threshold is not None
    assert metrics.threshold == model.threshold
    assert 0.0 <= metrics.f1 <= 1.0


def test_test_evaluation_requires_frozen_threshold():
    dataframe = make_dataframe()

    model = IsolationForestBaseline(
        n_estimators=30
    )

    model.fit(
        dataframe
    )

    with pytest.raises(
        RuntimeError,
        match="Validation threshold",
    ):
        model.evaluate_test(
            dataframe
        )


def test_test_uses_validation_threshold():
    dataframe = make_dataframe()

    model = IsolationForestBaseline(
        n_estimators=30
    )

    model.fit(
        dataframe
    )

    model.select_validation_threshold(
        dataframe
    )

    threshold = model.threshold

    metrics = model.evaluate_test(
        dataframe
    )

    assert threshold is not None
    assert metrics.threshold == threshold


def test_model_parameters_are_exposed():
    model = IsolationForestBaseline(
        n_estimators=75,
        max_samples=100,
        contamination="auto",
        random_state=7,
    )

    parameters = (
        model.get_model_parameters()
    )

    assert parameters[
        "n_estimators"
    ] == 75

    assert parameters[
        "max_samples"
    ] == 100

    assert parameters[
        "contamination"
    ] == "auto"

    assert parameters[
        "random_state"
    ] == 7


def test_unsupervised_fit_is_independent_of_labels():
    dataframe = make_dataframe()

    altered = dataframe.copy(
        deep=True
    )

    altered["is_anomalous"] = (
        1 - altered["is_anomalous"]
    )

    first_model = IsolationForestBaseline(
        n_estimators=50
    )

    second_model = IsolationForestBaseline(
        n_estimators=50
    )

    first_model.fit(
        dataframe
    )

    second_model.fit(
        altered
    )

    first_scores = first_model.predict_scores(
        dataframe
    )

    second_scores = second_model.predict_scores(
        altered
    )

    np.testing.assert_array_equal(
        first_scores,
        second_scores,
    )


def test_model_does_not_modify_input():
    dataframe = make_dataframe()

    original = dataframe.copy(
        deep=True
    )

    model = IsolationForestBaseline(
        n_estimators=30
    )

    model.fit(
        dataframe
    )

    pd.testing.assert_frame_equal(
        dataframe,
        original,
    )


def test_complete_experiment_returns_result():
    dataframe = make_dataframe()

    result = run_isolation_forest_baseline(
        train_dataframe=dataframe,
        validation_dataframe=dataframe,
        test_dataframe=dataframe,
    )

    assert isinstance(
        result,
        IsolationForestBaselineResult,
    )

    assert np.isfinite(
        result.threshold
    )

    assert 0.0 <= (
        result.validation_metrics.f1
    ) <= 1.0

    assert 0.0 <= (
        result.test_metrics.f1
    ) <= 1.0