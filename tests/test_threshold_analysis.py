import numpy as np
import pandas as pd
import pytest

from src.ml.threshold_analysis import (
    SUPPORTED_SELECTION_METRICS,
    analyze_thresholds,
    generate_thresholds,
    select_best_threshold,
)


def test_generate_thresholds_returns_expected_grid():
    thresholds = generate_thresholds(
        minimum_threshold=0.1,
        maximum_threshold=0.5,
        step=0.1,
    )

    np.testing.assert_array_equal(
        thresholds,
        np.array(
            [
                0.1,
                0.2,
                0.3,
                0.4,
                0.5,
            ]
        ),
    )


def test_generate_thresholds_normalizes_floating_point_artifacts():
    thresholds = generate_thresholds(
        minimum_threshold=0.1,
        maximum_threshold=0.3,
        step=0.1,
    )

    assert thresholds.tolist() == [
        0.1,
        0.2,
        0.3,
    ]


def test_single_threshold_is_supported():
    thresholds = generate_thresholds(
        minimum_threshold=0.75,
        maximum_threshold=0.75,
        step=0.1,
    )

    np.testing.assert_array_equal(
        thresholds,
        np.array([0.75]),
    )


def test_analyze_thresholds_returns_dataframe():
    y_true = np.array(
        [0, 0, 1, 1]
    )

    y_score = np.array(
        [0.1, 0.2, 0.8, 0.9]
    )

    result = analyze_thresholds(
        y_true,
        y_score,
        minimum_threshold=0.2,
        maximum_threshold=0.8,
        step=0.2,
    )

    assert isinstance(
        result,
        pd.DataFrame,
    )


def test_analyze_thresholds_contains_expected_columns():
    y_true = np.array(
        [0, 0, 1, 1]
    )

    y_score = np.array(
        [0.1, 0.2, 0.8, 0.9]
    )

    result = analyze_thresholds(
        y_true,
        y_score,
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


def test_each_threshold_produces_one_row():
    y_true = np.array(
        [0, 0, 1, 1]
    )

    y_score = np.array(
        [0.1, 0.2, 0.8, 0.9]
    )

    result = analyze_thresholds(
        y_true,
        y_score,
        minimum_threshold=0.2,
        maximum_threshold=0.8,
        step=0.2,
    )

    assert len(result) == 4


def test_thresholds_are_sorted():
    y_true = np.array(
        [0, 0, 1, 1]
    )

    y_score = np.array(
        [0.1, 0.2, 0.8, 0.9]
    )

    result = analyze_thresholds(
        y_true,
        y_score,
    )

    assert result[
        "threshold"
    ].tolist() == sorted(
        result["threshold"].tolist()
    )


def test_perfect_classifier_produces_perfect_metrics():
    y_true = np.array(
        [0, 0, 1, 1]
    )

    y_score = np.array(
        [0.1, 0.2, 0.8, 0.9]
    )

    result = analyze_thresholds(
        y_true,
        y_score,
        minimum_threshold=0.5,
        maximum_threshold=0.5,
        step=0.1,
    )

    row = result.iloc[0]

    assert row["precision"] == 1.0
    assert row["recall"] == 1.0
    assert row["f1"] == 1.0
    assert row["specificity"] == 1.0
    assert row["accuracy"] == 1.0

    assert row["true_negatives"] == 2
    assert row["false_positives"] == 0
    assert row["false_negatives"] == 0
    assert row["true_positives"] == 2


def test_specificity_is_computed_correctly():
    y_true = np.array(
        [0, 0, 0, 1]
    )

    y_score = np.array(
        [0.1, 0.7, 0.8, 0.9]
    )

    result = analyze_thresholds(
        y_true,
        y_score,
        minimum_threshold=0.75,
        maximum_threshold=0.75,
        step=0.1,
    )

    row = result.iloc[0]

    # Predictions at threshold 0.75:
    # [0, 0, 1, 1]
    assert row["true_negatives"] == 2
    assert row["false_positives"] == 1
    assert row["false_negatives"] == 0
    assert row["true_positives"] == 1

    assert row["specificity"] == pytest.approx(
        2 / 3
    )


def test_predicted_anomaly_rate_is_correct():
    y_true = np.array(
        [0, 0, 1, 1]
    )

    y_score = np.array(
        [0.1, 0.2, 0.8, 0.9]
    )

    result = analyze_thresholds(
        y_true,
        y_score,
        minimum_threshold=0.5,
        maximum_threshold=0.5,
        step=0.1,
    )

    assert result.iloc[0][
        "predicted_anomaly_rate"
    ] == pytest.approx(0.5)


def test_actual_anomaly_rate_is_correct():
    y_true = np.array(
        [0, 0, 1, 1]
    )

    y_score = np.array(
        [0.1, 0.2, 0.8, 0.9]
    )

    result = analyze_thresholds(
        y_true,
        y_score,
        minimum_threshold=0.5,
        maximum_threshold=0.5,
        step=0.1,
    )

    assert result.iloc[0][
        "actual_anomaly_rate"
    ] == pytest.approx(0.5)


def test_confusion_matrix_counts_change_with_threshold():
    y_true = np.array(
        [0, 0, 1, 1]
    )

    y_score = np.array(
        [0.1, 0.4, 0.6, 0.9]
    )

    low = analyze_thresholds(
        y_true,
        y_score,
        minimum_threshold=0.3,
        maximum_threshold=0.3,
        step=0.1,
    ).iloc[0]

    high = analyze_thresholds(
        y_true,
        y_score,
        minimum_threshold=0.8,
        maximum_threshold=0.8,
        step=0.1,
    ).iloc[0]

    assert low["true_positives"] >= high[
        "true_positives"
    ]

    assert low["false_positives"] >= high[
        "false_positives"
    ]


def test_best_threshold_by_f1():
    y_true = np.array(
        [0, 0, 1, 1]
    )

    y_score = np.array(
        [0.1, 0.2, 0.8, 0.9]
    )

    analysis = analyze_thresholds(
        y_true,
        y_score,
        minimum_threshold=0.1,
        maximum_threshold=0.9,
        step=0.1,
    )

    threshold = select_best_threshold(
        analysis,
        metric="f1",
    )

    assert threshold == pytest.approx(
        0.3
    )


def test_tie_selects_lower_threshold():
    analysis = pd.DataFrame(
        {
            "threshold": [
                0.3,
                0.5,
            ],
            "f1": [
                0.8,
                0.8,
            ],
        }
    )

    threshold = select_best_threshold(
        analysis,
        metric="f1",
    )

    assert threshold == 0.3


def test_all_supported_metrics_are_accepted():
    analysis = pd.DataFrame(
        {
            "threshold": [
                0.3,
                0.5,
            ],
            "precision": [
                0.8,
                0.9,
            ],
            "recall": [
                0.9,
                0.7,
            ],
            "f1": [
                0.85,
                0.78,
            ],
            "specificity": [
                0.7,
                0.9,
            ],
            "accuracy": [
                0.8,
                0.85,
            ],
        }
    )

    for metric in SUPPORTED_SELECTION_METRICS:
        threshold = select_best_threshold(
            analysis,
            metric=metric,
        )

        assert threshold in {
            0.3,
            0.5,
        }


def test_invalid_selection_metric_is_rejected_before_column_check():
    analysis = pd.DataFrame(
        {
            "threshold": [0.5],
            "f1": [0.8],
        }
    )

    with pytest.raises(
        ValueError,
        match="Unsupported threshold-selection metric",
    ):
        select_best_threshold(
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
        match="missing required columns",
    ):
        select_best_threshold(
            analysis,
            metric="f1",
        )


def test_empty_analysis_raises():
    with pytest.raises(
        ValueError,
        match="cannot be empty",
    ):
        select_best_threshold(
            pd.DataFrame(
                columns=[
                    "threshold",
                    "f1",
                ]
            )
        )


def test_analysis_requires_one_dimensional_labels():
    with pytest.raises(
        ValueError,
        match="1-dimensional",
    ):
        analyze_thresholds(
            np.array(
                [[0], [1]]
            ),
            np.array(
                [0.1, 0.9]
            ),
        )


def test_analysis_requires_one_dimensional_scores():
    with pytest.raises(
        ValueError,
        match="1-dimensional",
    ):
        analyze_thresholds(
            np.array(
                [0, 1]
            ),
            np.array(
                [[0.1], [0.9]]
            ),
        )


def test_mismatched_lengths_raise():
    with pytest.raises(
        ValueError,
        match="same length",
    ):
        analyze_thresholds(
            np.array([0, 1]),
            np.array([0.1]),
        )


def test_empty_inputs_raise():
    with pytest.raises(
        ValueError,
        match="cannot be empty",
    ):
        analyze_thresholds(
            np.array([]),
            np.array([]),
        )


def test_invalid_labels_raise():
    with pytest.raises(
        ValueError,
        match="only 0 and 1",
    ):
        analyze_thresholds(
            np.array([0, 2]),
            np.array([0.1, 0.9]),
        )


def test_probability_scores_above_one_raise():
    with pytest.raises(
        ValueError,
        match="between 0 and 1",
    ):
        analyze_thresholds(
            np.array([0, 1]),
            np.array([0.1, 1.5]),
        )


def test_probability_scores_below_zero_raise():
    with pytest.raises(
        ValueError,
        match="between 0 and 1",
    ):
        analyze_thresholds(
            np.array([0, 1]),
            np.array([-0.1, 0.9]),
        )


def test_non_finite_scores_raise():
    with pytest.raises(
        ValueError,
        match="non-finite",
    ):
        analyze_thresholds(
            np.array([0, 1]),
            np.array([0.1, np.nan]),
        )


def test_threshold_values_must_be_numeric():
    with pytest.raises(
        ValueError,
        match="must be numeric",
    ):
        generate_thresholds(
            minimum_threshold="low",
            maximum_threshold=0.9,
            step=0.1,
        )


def test_threshold_values_must_be_finite():
    with pytest.raises(
        ValueError,
        match="must be finite",
    ):
        generate_thresholds(
            minimum_threshold=np.nan,
            maximum_threshold=0.9,
            step=0.1,
        )


def test_invalid_threshold_range_raises():
    with pytest.raises(
        ValueError,
        match="between 0 and 1",
    ):
        generate_thresholds(
            minimum_threshold=-0.1,
            maximum_threshold=0.9,
            step=0.1,
        )


def test_invalid_threshold_order_raises():
    with pytest.raises(
        ValueError,
        match="greater than or equal",
    ):
        generate_thresholds(
            minimum_threshold=0.9,
            maximum_threshold=0.2,
            step=0.1,
        )


def test_invalid_step_raises():
    with pytest.raises(
        ValueError,
        match="greater than zero",
    ):
        generate_thresholds(
            minimum_threshold=0.1,
            maximum_threshold=0.9,
            step=0,
        )


def test_best_threshold_rejects_invalid_threshold_values():
    analysis = pd.DataFrame(
        {
            "threshold": [0.2, 1.2],
            "f1": [0.5, 0.9],
        }
    )

    with pytest.raises(
        ValueError,
        match="between 0 and 1",
    ):
        select_best_threshold(
            analysis,
            metric="f1",
        )


def test_best_threshold_rejects_non_finite_metric():
    analysis = pd.DataFrame(
        {
            "threshold": [0.2, 0.5],
            "f1": [np.nan, 0.9],
        }
    )

    with pytest.raises(
        ValueError,
        match="invalid",
    ):
        select_best_threshold(
            analysis,
            metric="f1",
        )