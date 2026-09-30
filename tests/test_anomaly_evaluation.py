import numpy as np
import pandas as pd
import pytest

from src.ml.anomaly_evaluation import (
    AnomalyMetrics,
    analyze_anomaly_thresholds,
    evaluate_anomaly_scores,
    generate_score_thresholds,
    select_best_anomaly_threshold,
)


def test_evaluation_returns_anomaly_metrics():
    y_true = np.array(
        [0, 0, 1, 1]
    )

    scores = np.array(
        [0.1, 0.2, 0.8, 0.9]
    )

    metrics = evaluate_anomaly_scores(
        y_true,
        scores,
        threshold=0.5,
    )

    assert isinstance(
        metrics,
        AnomalyMetrics,
    )


def test_perfect_scores_have_perfect_metrics():
    y_true = np.array(
        [0, 0, 1, 1]
    )

    scores = np.array(
        [0.1, 0.2, 0.8, 0.9]
    )

    metrics = evaluate_anomaly_scores(
        y_true,
        scores,
        threshold=0.5,
    )

    assert metrics.accuracy == 1.0
    assert metrics.precision == 1.0
    assert metrics.recall == 1.0
    assert metrics.f1 == 1.0
    assert metrics.specificity == 1.0
    assert metrics.roc_auc == 1.0
    assert metrics.pr_auc == 1.0

    assert metrics.true_negatives == 2
    assert metrics.false_positives == 0
    assert metrics.false_negatives == 0
    assert metrics.true_positives == 2


def test_higher_score_means_more_anomalous():
    y_true = np.array(
        [0, 0, 1, 1]
    )

    scores = np.array(
        [0.1, 0.2, 0.8, 0.9]
    )

    low_threshold = evaluate_anomaly_scores(
        y_true,
        scores,
        threshold=0.2,
    )

    high_threshold = evaluate_anomaly_scores(
        y_true,
        scores,
        threshold=0.8,
    )

    assert (
        low_threshold.true_positives
        >= high_threshold.true_positives
    )


def test_specificity_is_correct():
    y_true = np.array(
        [0, 0, 0, 1]
    )

    scores = np.array(
        [0.1, 0.4, 0.8, 0.9]
    )

    metrics = evaluate_anomaly_scores(
        y_true,
        scores,
        threshold=0.75,
    )

    assert metrics.true_negatives == 2
    assert metrics.false_positives == 1
    assert metrics.false_negatives == 0
    assert metrics.true_positives == 1
    assert metrics.specificity == pytest.approx(
        2 / 3
    )


def test_empty_inputs_raise():
    with pytest.raises(
        ValueError,
        match="cannot be empty",
    ):
        evaluate_anomaly_scores(
            np.array([]),
            np.array([]),
            threshold=0.0,
        )


def test_mismatched_lengths_raise():
    with pytest.raises(
        ValueError,
        match="same length",
    ):
        evaluate_anomaly_scores(
            np.array([0, 1]),
            np.array([0.5]),
            threshold=0.0,
        )


def test_invalid_labels_raise():
    with pytest.raises(
        ValueError,
        match="only 0 and 1",
    ):
        evaluate_anomaly_scores(
            np.array([0, 2]),
            np.array([0.1, 0.9]),
            threshold=0.5,
        )


def test_non_finite_scores_raise():
    with pytest.raises(
        ValueError,
        match="non-finite",
    ):
        evaluate_anomaly_scores(
            np.array([0, 1]),
            np.array([0.1, np.nan]),
            threshold=0.5,
        )


def test_non_numeric_threshold_raises():
    with pytest.raises(
        ValueError,
        match="numeric",
    ):
        evaluate_anomaly_scores(
            np.array([0, 1]),
            np.array([0.1, 0.9]),
            threshold="bad",
        )


def test_non_finite_threshold_raises():
    with pytest.raises(
        ValueError,
        match="finite",
    ):
        evaluate_anomaly_scores(
            np.array([0, 1]),
            np.array([0.1, 0.9]),
            threshold=np.inf,
        )


def test_score_thresholds_are_unique_and_sorted():
    scores = np.array(
        [0.4, 0.1, 0.4, 0.9]
    )

    thresholds = generate_score_thresholds(
        scores
    )

    assert np.all(
        np.diff(thresholds) > 0
    )

    assert thresholds[0] == pytest.approx(
        0.1
    )

    assert thresholds[-1] > 0.9


def test_empty_score_thresholds_raise():
    with pytest.raises(
        ValueError,
        match="cannot be empty",
    ):
        generate_score_thresholds(
            np.array([])
        )


def test_threshold_analysis_returns_dataframe():
    y_true = np.array(
        [0, 0, 1, 1]
    )

    scores = np.array(
        [0.1, 0.2, 0.8, 0.9]
    )

    result = analyze_anomaly_thresholds(
        y_true,
        scores,
    )

    assert isinstance(
        result,
        pd.DataFrame,
    )

    assert not result.empty


def test_threshold_analysis_contains_expected_columns():
    result = analyze_anomaly_thresholds(
        np.array([0, 0, 1, 1]),
        np.array([0.1, 0.2, 0.8, 0.9]),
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
        result.columns
    ) == expected_columns


def test_best_threshold_by_f1():
    result = analyze_anomaly_thresholds(
        np.array([0, 0, 1, 1]),
        np.array([0.1, 0.2, 0.8, 0.9]),
    )

    threshold = select_best_anomaly_threshold(
        result,
        metric="f1",
    )

    assert threshold == pytest.approx(
        0.8
    )


def test_tie_selects_lower_threshold():
    analysis = pd.DataFrame(
        {
            "threshold": [0.3, 0.5],
            "f1": [0.8, 0.8],
        }
    )

    threshold = select_best_anomaly_threshold(
        analysis,
        metric="f1",
    )

    assert threshold == 0.3


def test_invalid_selection_metric_is_rejected_first():
    analysis = pd.DataFrame(
        {
            "threshold": [0.5],
            "f1": [0.8],
        }
    )

    with pytest.raises(
        ValueError,
        match="Unsupported anomaly threshold-selection metric",
    ):
        select_best_anomaly_threshold(
            analysis,
            metric="roc_auc",
        )


def test_missing_metric_column_raises():
    analysis = pd.DataFrame(
        {
            "threshold": [0.5],
            "precision": [0.8],
        }
    )

    with pytest.raises(
        ValueError,
        match="missing required",
    ):
        select_best_anomaly_threshold(
            analysis,
            metric="f1",
        )


def test_empty_analysis_raises():
    with pytest.raises(
        ValueError,
        match="cannot be empty",
    ):
        select_best_anomaly_threshold(
            pd.DataFrame(
                columns=[
                    "threshold",
                    "f1",
                ]
            )
        )


def test_invalid_analysis_values_raise():
    analysis = pd.DataFrame(
        {
            "threshold": [0.5],
            "f1": [np.nan],
        }
    )

    with pytest.raises(
        ValueError,
        match="invalid",
    ):
        select_best_anomaly_threshold(
            analysis,
            metric="f1",
        )


def test_single_class_target_has_nan_auc():
    metrics = evaluate_anomaly_scores(
        np.array([0, 0, 0]),
        np.array([0.1, 0.2, 0.3]),
        threshold=0.2,
    )

    assert np.isnan(
        metrics.roc_auc
    )

    assert np.isnan(
        metrics.pr_auc
    )