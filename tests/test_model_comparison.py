import numpy as np
import pandas as pd
import pytest

from src.ml.model_comparison import (
    ModelPredictionSet,
    build_prediction_set,
    compare_predictions,
    detection_overlap,
    detection_pattern_counts,
    model_score_correlation,
    pairwise_true_anomaly_overlap,
    predictions_from_scores,
    summarize_model_errors,
    summarize_true_anomaly_coverage,
    true_anomaly_detection_distribution,
    unique_detection_counts,
    unique_true_positive_counts,
)


def test_predictions_from_scores_uses_trustra_threshold_convention():
    scores = np.array([0.1, 0.5, 0.9])

    predictions = predictions_from_scores(
        scores,
        threshold=0.5,
    )

    np.testing.assert_array_equal(
        predictions,
        [0, 1, 1],
    )


def test_predictions_from_scores_includes_exact_threshold():
    scores = [0.49, 0.50, 0.51]

    predictions = predictions_from_scores(
        scores,
        threshold=0.50,
    )

    np.testing.assert_array_equal(
        predictions,
        [0, 1, 1],
    )


def test_predictions_from_scores_rejects_non_finite_threshold():
    with pytest.raises(
        ValueError,
        match="threshold must be finite",
    ):
        predictions_from_scores(
            [0.1, 0.2],
            threshold=np.inf,
        )


def test_predictions_from_scores_rejects_empty_scores():
    with pytest.raises(
        ValueError,
        match="scores must not be empty",
    ):
        predictions_from_scores(
            [],
            threshold=0.5,
        )


def test_build_prediction_set_creates_valid_model():
    model = build_prediction_set(
        "random_forest",
        [0.1, 0.5, 0.9],
        threshold=0.5,
    )

    assert isinstance(
        model,
        ModelPredictionSet,
    )

    assert model.name == "random_forest"
    assert model.threshold == pytest.approx(0.5)

    np.testing.assert_array_equal(
        model.predictions,
        [0, 1, 1],
    )


def test_model_prediction_set_rejects_empty_name():
    with pytest.raises(
        ValueError,
        match="Model name must be non-empty",
    ):
        build_prediction_set(
            "",
            [0.1, 0.2],
            threshold=0.5,
        )


def test_model_prediction_set_rejects_non_binary_predictions():
    with pytest.raises(
        ValueError,
        match="predictions must contain only 0 and 1",
    ):
        ModelPredictionSet(
            name="rf",
            scores=np.array([0.1, 0.2]),
            predictions=np.array([0, 2]),
            threshold=0.5,
        )


def test_compare_predictions_builds_expected_columns():
    y_true = [0, 1, 1, 0]

    models = {
        "rf": build_prediction_set(
            "rf",
            [0.1, 0.8, 0.7, 0.2],
            0.5,
        ),
        "if": build_prediction_set(
            "if",
            [0.2, 0.6, 0.3, 0.7],
            0.5,
        ),
    }

    comparison = compare_predictions(
        models,
        y_true,
    )

    expected_columns = {
        "y_true",
        "rf_score",
        "rf_prediction",
        "if_score",
        "if_prediction",
        "models_detecting",
        "all_models_agree",
        "correct_detection",
        "missed_by_all",
        "false_positive_by_any",
    }

    assert expected_columns.issubset(
        comparison.columns
    )

    assert len(comparison) == 4


def test_compare_predictions_calculates_detection_counts():
    y_true = [0, 1, 1, 0]

    models = {
        "rf": build_prediction_set(
            "rf",
            [0.1, 0.8, 0.7, 0.2],
            0.5,
        ),
        "if": build_prediction_set(
            "if",
            [0.2, 0.6, 0.3, 0.7],
            0.5,
        ),
    }

    comparison = compare_predictions(
        models,
        y_true,
    )

    assert comparison[
        "models_detecting"
    ].tolist() == [0, 2, 1, 1]

    assert comparison[
        "missed_by_all"
    ].tolist() == [
        False,
        False,
        False,
        False,
    ]


def test_compare_predictions_marks_false_positive_by_any():
    y_true = [0, 1, 0]

    models = {
        "rf": build_prediction_set(
            "rf",
            [0.9, 0.8, 0.1],
            0.5,
        ),
        "if": build_prediction_set(
            "if",
            [0.1, 0.1, 0.8],
            0.5,
        ),
    }

    comparison = compare_predictions(
        models,
        y_true,
    )

    assert comparison[
        "false_positive_by_any"
    ].tolist() == [
        True,
        False,
        True,
    ]


def test_compare_predictions_rejects_different_model_lengths():
    y_true = [0, 1, 0]

    models = {
        "rf": build_prediction_set(
            "rf",
            [0.1, 0.8, 0.2],
            0.5,
        ),
        "if": build_prediction_set(
            "if",
            [0.2, 0.6],
            0.5,
        ),
    }

    with pytest.raises(
        ValueError,
        match="same number of observations",
    ):
        compare_predictions(
            models,
            y_true,
        )


def test_compare_predictions_rejects_y_true_length_mismatch():
    y_true = [0, 1]

    models = {
        "rf": build_prediction_set(
            "rf",
            [0.1, 0.8, 0.2],
            0.5,
        ),
    }

    with pytest.raises(
        ValueError,
        match="same length as y_true",
    ):
        compare_predictions(
            models,
            y_true,
        )


def test_empty_model_mapping_is_rejected():
    with pytest.raises(
        ValueError,
        match="At least one model is required",
    ):
        detection_overlap({})


def test_detection_overlap_returns_model_detection_summary():
    models = {
        "rf": build_prediction_set(
            "rf",
            [0.1, 0.8, 0.7, 0.2],
            0.5,
        ),
        "if": build_prediction_set(
            "if",
            [0.2, 0.6, 0.3, 0.7],
            0.5,
        ),
    }

    result = detection_overlap(models)

    assert list(result["model"]) == [
        "rf",
        "if",
    ]

    assert list(result["detections"]) == [
        2,
        2,
    ]

    assert list(result["detection_rate"]) == [
        0.5,
        0.5,
    ]


def test_model_score_correlation_returns_square_matrix():
    models = {
        "rf": build_prediction_set(
            "rf",
            [0.1, 0.2, 0.3, 0.4],
            0.5,
        ),
        "if": build_prediction_set(
            "if",
            [0.2, 0.4, 0.6, 0.8],
            0.5,
        ),
    }

    correlation = model_score_correlation(
        models
    )

    assert correlation.shape == (
        2,
        2,
    )

    assert list(correlation.columns) == [
        "rf",
        "if",
    ]

    assert correlation.loc[
        "rf",
        "rf",
    ] == pytest.approx(1.0)

    assert correlation.loc[
        "if",
        "if",
    ] == pytest.approx(1.0)


def test_unique_detection_counts_identifies_model_specific_flags():
    y_true = [0, 1, 1, 0]

    models = {
        "rf": build_prediction_set(
            "rf",
            [0.1, 0.8, 0.3, 0.7],
            0.5,
        ),
        "if": build_prediction_set(
            "if",
            [0.2, 0.6, 0.7, 0.1],
            0.5,
        ),
    }

    comparison = compare_predictions(
        models,
        y_true,
    )

    result = unique_detection_counts(
        comparison,
        ["rf", "if"],
    )

    assert list(result["model"]) == [
        "rf",
        "if",
    ]

    assert list(
        result["unique_detections"]
    ) == [1, 1]


def test_unique_true_positive_counts_excludes_false_positives():
    y_true = [0, 1, 1, 0]

    models = {
        "rf": build_prediction_set(
            "rf",
            [0.1, 0.8, 0.7, 0.9],
            0.5,
        ),
        "if": build_prediction_set(
            "if",
            [0.2, 0.2, 0.7, 0.1],
            0.5,
        ),
    }

    comparison = compare_predictions(
        models,
        y_true,
    )

    result = unique_true_positive_counts(
        comparison,
        ["rf", "if"],
    )

    assert list(
        result["unique_true_positive_detections"]
    ) == [1, 0]


def test_true_anomaly_detection_distribution_counts_agreement():
    y_true = [0, 1, 1, 1]

    models = {
        "rf": build_prediction_set(
            "rf",
            [0.1, 0.8, 0.8, 0.1],
            0.5,
        ),
        "if": build_prediction_set(
            "if",
            [0.1, 0.1, 0.8, 0.1],
            0.5,
        ),
    }

    comparison = compare_predictions(
        models,
        y_true,
    )

    result = true_anomaly_detection_distribution(
        comparison,
        ["rf", "if"],
    )

    counts = dict(
        zip(
            result["models_detecting"],
            result["true_anomaly_count"],
        )
    )

    assert counts[0] == 1
    assert counts[1] == 1
    assert counts[2] == 1


def test_summarize_true_anomaly_coverage_calculates_union_recall():
    y_true = [0, 1, 1, 1]

    models = {
        "rf": build_prediction_set(
            "rf",
            [0.1, 0.8, 0.1, 0.1],
            0.5,
        ),
        "if": build_prediction_set(
            "if",
            [0.1, 0.1, 0.8, 0.1],
            0.5,
        ),
    }

    comparison = compare_predictions(
        models,
        y_true,
    )

    summary = summarize_true_anomaly_coverage(
        comparison,
        ["rf", "if"],
    )

    assert summary[
        "total_true_anomalies"
    ] == 3

    assert summary[
        "detected_by_any_model"
    ] == 2

    assert summary[
        "detected_by_all_models"
    ] == 0

    assert summary[
        "missed_by_all_models"
    ] == 1

    assert summary[
        "union_recall"
    ] == pytest.approx(
        2 / 3
    )


def test_pairwise_true_anomaly_overlap_ignores_normal_events():
    y_true = [0, 1, 1, 0]

    models = {
        "rf": build_prediction_set(
            "rf",
            [0.9, 0.8, 0.1, 0.1],
            0.5,
        ),
        "if": build_prediction_set(
            "if",
            [0.1, 0.8, 0.9, 0.1],
            0.5,
        ),
    }

    comparison = compare_predictions(
        models,
        y_true,
    )

    result = pairwise_true_anomaly_overlap(
        comparison,
        ["rf", "if"],
    )

    row = result.iloc[0]

    assert row[
        "model_a_true_positives"
    ] == 1

    assert row[
        "model_b_true_positives"
    ] == 2

    assert row[
        "shared_true_positive_detections"
    ] == 1

    assert row[
        "union_true_positive_detections"
    ] == 2

    assert row[
        "jaccard_overlap"
    ] == pytest.approx(0.5)


def test_summarize_model_errors_calculates_confusion_counts():
    y_true = [0, 1, 1, 0]

    models = {
        "rf": build_prediction_set(
            "rf",
            [0.1, 0.8, 0.3, 0.7],
            0.5,
        ),
        "if": build_prediction_set(
            "if",
            [0.2, 0.6, 0.7, 0.1],
            0.5,
        ),
    }

    comparison = compare_predictions(
        models,
        y_true,
    )

    result = summarize_model_errors(
        comparison,
        ["rf", "if"],
    )

    rf = result[
        result["model"] == "rf"
    ].iloc[0]

    assert rf["true_positives"] == 1
    assert rf["false_positives"] == 1
    assert rf["false_negatives"] == 1
    assert rf["true_negatives"] == 1


def test_detection_pattern_counts_counts_every_event_once():
    y_true = [0, 1, 1, 0]

    models = {
        "rf": build_prediction_set(
            "rf",
            [0.1, 0.8, 0.3, 0.7],
            0.5,
        ),
        "if": build_prediction_set(
            "if",
            [0.2, 0.6, 0.7, 0.1],
            0.5,
        ),
    }

    comparison = compare_predictions(
        models,
        y_true,
    )

    result = detection_pattern_counts(
        comparison,
        ["rf", "if"],
    )

    assert set(result.columns) == {
        "rf_prediction",
        "if_prediction",
        "count",
    }

    assert int(
        result["count"].sum()
    ) == 4


def test_detection_pattern_counts_supports_three_models():
    y_true = [0, 1, 1, 0, 1]

    models = {
        "logistic": build_prediction_set(
            "logistic",
            [0.1, 0.8, 0.1, 0.1, 0.8],
            0.5,
        ),
        "random_forest": build_prediction_set(
            "random_forest",
            [0.1, 0.8, 0.8, 0.1, 0.1],
            0.5,
        ),
        "isolation_forest": build_prediction_set(
            "isolation_forest",
            [0.1, 0.1, 0.8, 0.8, 0.1],
            0.5,
        ),
    }

    comparison = compare_predictions(
        models,
        y_true,
    )

    result = detection_pattern_counts(
        comparison,
        [
            "logistic",
            "random_forest",
            "isolation_forest",
        ],
    )

    assert set(
        result.columns
    ) == {
        "logistic_prediction",
        "random_forest_prediction",
        "isolation_forest_prediction",
        "count",
    }

    assert int(
        result["count"].sum()
    ) == 5


def test_pairwise_true_anomaly_overlap_requires_two_models():
    y_true = [0, 1]

    models = {
        "rf": build_prediction_set(
            "rf",
            [0.1, 0.8],
            0.5,
        ),
    }

    comparison = compare_predictions(
        models,
        y_true,
    )

    with pytest.raises(
        ValueError,
        match="At least two models are required",
    ):
        pairwise_true_anomaly_overlap(
            comparison,
            ["rf"],
        )


def test_unique_true_positive_counts_rejects_missing_prediction_column():
    comparison = pd.DataFrame(
        {
            "y_true": [0, 1],
            "rf_prediction": [0, 1],
        }
    )

    with pytest.raises(
        ValueError,
        match="missing column",
    ):
        unique_true_positive_counts(
            comparison,
            ["rf", "if"],
        )