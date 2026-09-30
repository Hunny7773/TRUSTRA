import numpy as np
import pytest

from src.ml.evaluation import (
    ClassificationMetrics,
    evaluate_binary_classifier,
    select_threshold_by_f1,
)


def test_evaluation_returns_metrics_object():
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.2, 0.8, 0.9])

    metrics = evaluate_binary_classifier(
        y_true,
        y_score,
    )

    assert isinstance(
        metrics,
        ClassificationMetrics,
    )


def test_perfect_predictions_have_perfect_metrics():
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.0, 0.1, 0.9, 1.0])

    metrics = evaluate_binary_classifier(
        y_true,
        y_score,
        threshold=0.5,
    )

    assert metrics.accuracy == 1.0
    assert metrics.precision == 1.0
    assert metrics.recall == 1.0
    assert metrics.f1 == 1.0
    assert metrics.roc_auc == 1.0
    assert metrics.pr_auc == 1.0

    assert metrics.true_negatives == 2
    assert metrics.false_positives == 0
    assert metrics.false_negatives == 0
    assert metrics.true_positives == 2


def test_threshold_controls_predictions():
    y_true = np.array([0, 1, 1])
    y_score = np.array([0.4, 0.6, 0.8])

    metrics_low = evaluate_binary_classifier(
        y_true,
        y_score,
        threshold=0.3,
    )

    metrics_high = evaluate_binary_classifier(
        y_true,
        y_score,
        threshold=0.7,
    )

    assert (
        metrics_low.true_positives
        >= metrics_high.true_positives
    )


def test_confusion_matrix_counts_are_correct():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_score = np.array([0.1, 0.8, 0.2, 0.9, 0.3, 0.7])

    metrics = evaluate_binary_classifier(
        y_true,
        y_score,
        threshold=0.5,
    )

    assert metrics.true_negatives == 2
    assert metrics.false_positives == 1
    assert metrics.false_negatives == 1
    assert metrics.true_positives == 2


def test_imbalanced_data_is_supported():
    y_true = np.array(
        [0] * 9 + [1]
    )

    y_score = np.array(
        [0.1] * 9 + [0.9]
    )

    metrics = evaluate_binary_classifier(
        y_true,
        y_score,
    )

    assert metrics.precision == 1.0
    assert metrics.recall == 1.0
    assert metrics.f1 == 1.0
    assert metrics.roc_auc == 1.0


def test_threshold_selection_returns_valid_threshold():
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.3, 0.7, 0.9])

    threshold = select_threshold_by_f1(
        y_true,
        y_score,
    )

    assert 0.05 <= threshold <= 0.95


def test_threshold_selection_can_find_perfect_boundary():
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.2, 0.8, 0.9])

    threshold = select_threshold_by_f1(
        y_true,
        y_score,
    )

    assert threshold == pytest.approx(
        0.21,
        abs=0.011,
    )


def test_empty_inputs_raise():
    with pytest.raises(
        ValueError,
        match="cannot be empty",
    ):
        evaluate_binary_classifier(
            np.array([]),
            np.array([]),
        )


def test_mismatched_lengths_raise():
    with pytest.raises(
        ValueError,
        match="same length",
    ):
        evaluate_binary_classifier(
            np.array([0, 1]),
            np.array([0.5]),
        )


def test_invalid_labels_raise():
    with pytest.raises(
        ValueError,
        match="only 0 and 1",
    ):
        evaluate_binary_classifier(
            np.array([0, 2]),
            np.array([0.1, 0.9]),
        )


def test_non_finite_scores_raise():
    with pytest.raises(
        ValueError,
        match="non-finite",
    ):
        evaluate_binary_classifier(
            np.array([0, 1]),
            np.array([0.1, np.nan]),
        )


def test_invalid_threshold_raises():
    with pytest.raises(
        ValueError,
        match="between 0 and 1",
    ):
        evaluate_binary_classifier(
            np.array([0, 1]),
            np.array([0.1, 0.9]),
            threshold=1.5,
        )


def test_invalid_threshold_selection_range_raises():
    with pytest.raises(
        ValueError,
        match="greater than",
    ):
        select_threshold_by_f1(
            np.array([0, 1]),
            np.array([0.1, 0.9]),
            minimum_threshold=0.8,
            maximum_threshold=0.2,
        )


def test_invalid_threshold_selection_step_raises():
    with pytest.raises(
        ValueError,
        match="greater than zero",
    ):
        select_threshold_by_f1(
            np.array([0, 1]),
            np.array([0.1, 0.9]),
            step=0,
        )


def test_single_class_target_returns_nan_auc():
    y_true = np.array([0, 0, 0])
    y_score = np.array([0.1, 0.2, 0.3])

    metrics = evaluate_binary_classifier(
        y_true,
        y_score,
    )

    assert np.isnan(metrics.roc_auc)
    assert np.isnan(metrics.pr_auc)


def test_metrics_are_deterministic():
    y_true = np.array([0, 1, 0, 1])
    y_score = np.array([0.2, 0.8, 0.4, 0.7])

    first = evaluate_binary_classifier(
        y_true,
        y_score,
    )

    second = evaluate_binary_classifier(
        y_true,
        y_score,
    )

    assert first == second