from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from src.ml.random_forest_baseline import (
    RandomForestBaseline,
    RandomForestBaselineResult,
    run_random_forest_baseline,
)


def make_dataframe(
    rows: int = 30,
) -> pd.DataFrame:
    """Create a deterministic binary classification dataset."""

    event_types = [
        "login",
        "file_access",
        "password_change",
        "profile_update",
        "logout",
    ]

    records = []

    for index in range(rows):
        anomaly = int(index >= rows // 2)

        records.append(
            {
                "user_id": f"user_{index % 4 + 1:03d}",
                "event_type": event_types[
                    index % len(event_types)
                ],
                "timestamp": (
                    datetime(2026, 8, 1, 8, 0)
                    + timedelta(minutes=index)
                ),
                "device_id": f"device_{index % 3 + 1:03d}",
                "location": "Ahmedabad",
                "success": not anomaly,
                "failed_login_ratio": (
                    0.05 if not anomaly else 0.75
                ),
                "new_device": anomaly,
                "unusual_hour": anomaly,
                "location_anomaly": float(anomaly),
                "sensitive_resource_access": anomaly,
                "time_since_previous_event": (
                    60.0 if not anomaly else 1.0
                ),
                "recent_event_count": (
                    0 if not anomaly else 3
                ),
                "device_frequency": (
                    0.8 if not anomaly else 0.1
                ),
                "location_frequency": (
                    0.9 if not anomaly else 0.1
                ),
                "is_anomalous": anomaly,
            }
        )

    return pd.DataFrame(records)


def test_model_can_be_created():
    model = RandomForestBaseline()

    assert isinstance(
        model,
        RandomForestBaseline,
    )


def test_invalid_hyperparameters_are_rejected():
    with pytest.raises(
        ValueError,
        match="n_estimators",
    ):
        RandomForestBaseline(
            n_estimators=0
        )

    with pytest.raises(
        ValueError,
        match="max_depth",
    ):
        RandomForestBaseline(
            max_depth=0
        )

    with pytest.raises(
        ValueError,
        match="min_samples_split",
    ):
        RandomForestBaseline(
            min_samples_split=1
        )

    with pytest.raises(
        ValueError,
        match="min_samples_leaf",
    ):
        RandomForestBaseline(
            min_samples_leaf=0
        )


def test_model_fits_successfully():
    dataframe = make_dataframe()

    model = RandomForestBaseline(
        n_estimators=50
    )

    model.fit(
        dataframe
    )

    assert model._is_fitted is True
    assert len(model.feature_names) > 0


def test_prediction_scores_are_valid():
    dataframe = make_dataframe()

    model = RandomForestBaseline(
        n_estimators=50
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

    assert np.isfinite(scores).all()
    assert np.all(scores >= 0.0)
    assert np.all(scores <= 1.0)


def test_prediction_before_fit_is_rejected():
    model = RandomForestBaseline(
        n_estimators=20
    )

    with pytest.raises(
        RuntimeError,
        match="must be fitted",
    ):
        model.predict_scores(
            make_dataframe()
        )


def test_validation_threshold_analysis_has_expected_columns():
    dataframe = make_dataframe()

    model = RandomForestBaseline(
        n_estimators=50
    )

    model.fit(
        dataframe
    )

    analysis = (
        model.analyze_validation_thresholds(
            dataframe,
            minimum_threshold=0.2,
            maximum_threshold=0.8,
            step=0.1,
        )
    )

    expected_columns = {
        "threshold",
        "precision",
        "recall",
        "f1",
        "specificity",
        "accuracy",
        "predicted_anomaly_rate",
        "actual_anomaly_rate",
        "true_negatives",
        "false_positives",
        "false_negatives",
        "true_positives",
    }

    assert set(
        analysis.columns
    ) == expected_columns


def test_validation_threshold_is_selected():
    dataframe = make_dataframe()

    model = RandomForestBaseline(
        n_estimators=50
    )

    model.fit(
        dataframe
    )

    threshold = (
        model.select_validation_threshold(
            dataframe
        )
    )

    assert 0.05 <= threshold <= 0.95
    assert model.threshold == threshold


def test_validation_evaluation_selects_threshold():
    dataframe = make_dataframe()

    model = RandomForestBaseline(
        n_estimators=50
    )

    model.fit(
        dataframe
    )

    metrics = model.evaluate_validation(
        dataframe
    )

    assert model.threshold is not None
    assert metrics.threshold == model.threshold


def test_test_evaluation_requires_validation_threshold():
    dataframe = make_dataframe()

    model = RandomForestBaseline(
        n_estimators=50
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


def test_test_uses_frozen_validation_threshold():
    dataframe = make_dataframe()

    model = RandomForestBaseline(
        n_estimators=50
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


def test_feature_importances_are_available():
    dataframe = make_dataframe()

    model = RandomForestBaseline(
        n_estimators=50
    )

    model.fit(
        dataframe
    )

    importances = (
        model.get_feature_importances()
    )

    assert not importances.empty

    assert list(
        importances.columns
    ) == [
        "feature",
        "importance",
    ]

    assert len(importances) == len(
        model.feature_names
    )

    assert np.isfinite(
        importances["importance"].to_numpy()
    ).all()

    assert np.all(
        importances["importance"].to_numpy()
        >= 0.0
    )


def test_feature_importances_sum_to_one():
    dataframe = make_dataframe()

    model = RandomForestBaseline(
        n_estimators=50
    )

    model.fit(
        dataframe
    )

    importances = (
        model.get_feature_importances()
    )

    assert importances[
        "importance"
    ].sum() == pytest.approx(
        1.0,
        abs=1e-10,
    )


def test_model_parameters_are_exposed():
    model = RandomForestBaseline(
        n_estimators=75,
        max_depth=8,
    )

    parameters = (
        model.get_model_parameters()
    )

    assert parameters[
        "n_estimators"
    ] == 75

    assert parameters[
        "max_depth"
    ] == 8

    assert (
        parameters["class_weight"]
        == "balanced_subsample"
    )


def test_complete_experiment_returns_result():
    dataframe = make_dataframe()

    result = run_random_forest_baseline(
        train_dataframe=dataframe,
        validation_dataframe=dataframe,
        test_dataframe=dataframe,
    )

    assert isinstance(
        result,
        RandomForestBaselineResult,
    )

    assert 0.0 <= (
        result.validation_metrics.f1
    ) <= 1.0

    assert 0.0 <= (
        result.test_metrics.f1
    ) <= 1.0

    assert 0.0 <= (
        result.validation_metrics.roc_auc
    ) <= 1.0

    assert 0.0 <= (
        result.test_metrics.roc_auc
    ) <= 1.0

    assert 0.05 <= result.threshold <= 0.95


def test_model_does_not_modify_training_dataframe():
    dataframe = make_dataframe()
    original = dataframe.copy(
        deep=True
    )

    model = RandomForestBaseline(
        n_estimators=50
    )

    model.fit(
        dataframe
    )

    pd.testing.assert_frame_equal(
        dataframe,
        original,
    )