from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from src.ml.logistic_baseline import (
    LogisticBaseline,
    LogisticBaselineResult,
    run_logistic_baseline,
)


def make_dataframe(
    rows: int = 20,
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
    model = LogisticBaseline()

    assert isinstance(
        model,
        LogisticBaseline,
    )


def test_model_fits_successfully():
    dataframe = make_dataframe()

    model = LogisticBaseline()

    model.fit(dataframe)

    assert model._is_fitted is True
    assert len(model.feature_names) > 0


def test_prediction_scores_are_valid():
    dataframe = make_dataframe()

    model = LogisticBaseline()
    model.fit(dataframe)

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
    model = LogisticBaseline()

    with pytest.raises(
        RuntimeError,
        match="must be fitted",
    ):
        model.predict_scores(
            make_dataframe()
        )


def test_validation_threshold_is_selected():
    dataframe = make_dataframe()

    model = LogisticBaseline()
    model.fit(dataframe)

    threshold = (
        model.select_validation_threshold(
            dataframe
        )
    )

    assert 0.05 <= threshold <= 0.95
    assert model.threshold == threshold


def test_validation_evaluation_requires_no_manual_threshold():
    dataframe = make_dataframe()

    model = LogisticBaseline()
    model.fit(dataframe)

    metrics = model.evaluate_validation(
        dataframe
    )

    assert metrics.threshold == model.threshold
    assert 0.0 <= metrics.f1 <= 1.0


def test_test_evaluation_requires_validation_threshold():
    dataframe = make_dataframe()

    model = LogisticBaseline()
    model.fit(dataframe)

    with pytest.raises(
        RuntimeError,
        match="Validation threshold",
    ):
        model.evaluate_test(
            dataframe
        )


def test_test_evaluation_uses_frozen_threshold():
    dataframe = make_dataframe()

    model = LogisticBaseline()
    model.fit(dataframe)

    validation_metrics = (
        model.evaluate_validation(
            dataframe
        )
    )

    threshold = model.threshold

    test_metrics = model.evaluate_test(
        dataframe
    )

    assert threshold is not None
    assert test_metrics.threshold == threshold
    assert validation_metrics.threshold == threshold


def test_coefficients_are_mapped_to_features():
    dataframe = make_dataframe()

    model = LogisticBaseline()
    model.fit(dataframe)

    coefficients = model.get_coefficients()

    assert not coefficients.empty
    assert list(
        coefficients.columns
    ) == [
        "feature",
        "coefficient",
        "abs_coefficient",
    ]

    assert len(coefficients) == len(
        model.feature_names
    )


def test_complete_baseline_experiment_returns_result():
    dataframe = make_dataframe()

    result = run_logistic_baseline(
        train_dataframe=dataframe,
        validation_dataframe=dataframe,
        test_dataframe=dataframe,
    )

    assert isinstance(
        result,
        LogisticBaselineResult,
    )

    assert 0.0 <= (
        result.validation_metrics.f1
    ) <= 1.0

    assert 0.0 <= (
        result.test_metrics.f1
    ) <= 1.0

    assert (
        result.threshold is not None
    )


def test_model_training_does_not_modify_input():
    dataframe = make_dataframe()
    original = dataframe.copy(
        deep=True
    )

    model = LogisticBaseline()

    model.fit(dataframe)

    pd.testing.assert_frame_equal(
        dataframe,
        original,
    )