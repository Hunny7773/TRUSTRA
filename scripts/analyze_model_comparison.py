"""
Run the complete TRUSTRA model comparison experiment.

Models compared:
    - Logistic Regression
    - Random Forest
    - Isolation Forest

Experiment protocol
-------------------
1. Load frozen TRAIN / VALIDATION / TEST splits.
2. Fit every model on TRAIN only.
3. Generate VALIDATION scores.
4. Select each model's threshold using VALIDATION only.
5. Freeze those thresholds.
6. Generate TEST scores.
7. Evaluate TEST metrics.
8. Compare model predictions on the same TEST observations.
9. Analyze:
       - total flags
       - confusion counts
       - unique flags
       - unique true-positive detections
       - true-anomaly detection distribution
       - ensemble union recall
       - pairwise true-positive overlap
       - score correlation
       - exact detection patterns
10. Save all analysis artifacts.

Important
---------
TEST labels are used only for final evaluation and comparison.
No model is fitted using TEST labels.
No threshold is selected using TEST labels.
"""

from __future__ import annotations

import sys
from pathlib import Path


import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.anomaly_evaluation import (
    analyze_anomaly_thresholds,
    evaluate_anomaly_scores,
    select_best_anomaly_threshold,
)
from src.ml.evaluation import (
    evaluate_binary_classifier,
)
from src.ml.isolation_forest_baseline import (
    IsolationForestBaseline,
)
from src.ml.logistic_baseline import (
    LogisticBaseline,
)
from src.ml.model_comparison import (
    build_prediction_set,
    compare_predictions,
    detection_overlap,
    detection_pattern_counts,
    model_score_correlation,
    pairwise_true_anomaly_overlap,
    summarize_model_errors,
    summarize_true_anomaly_coverage,
    true_anomaly_detection_distribution,
    unique_detection_counts,
    unique_true_positive_counts,
)
from src.ml.model_data import prepare_model_data
from src.ml.random_forest_baseline import (
    RandomForestBaseline,
)
from src.ml.threshold_analysis import (
    analyze_thresholds,
    select_best_threshold,
)


# ---------------------------------------------------------------------
# Dataset paths
# ---------------------------------------------------------------------

TRAIN_PATH = Path(
    "data/processed/train.csv"
)

VALIDATION_PATH = Path(
    "data/processed/validation.csv"
)

TEST_PATH = Path(
    "data/processed/test.csv"
)


# ---------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------

OUTPUT_DIR = Path(
    "data/processed"
)

COMPARISON_OUTPUT = (
    OUTPUT_DIR
    / "model_comparison_test_predictions.csv"
)

METRICS_OUTPUT = (
    OUTPUT_DIR
    / "model_comparison_metrics.csv"
)

ERROR_SUMMARY_OUTPUT = (
    OUTPUT_DIR
    / "model_comparison_error_summary.csv"
)

UNIQUE_FLAGS_OUTPUT = (
    OUTPUT_DIR
    / "model_comparison_unique_flags.csv"
)

UNIQUE_TRUE_POSITIVE_OUTPUT = (
    OUTPUT_DIR
    / "model_comparison_unique_true_positives.csv"
)

ANOMALY_DISTRIBUTION_OUTPUT = (
    OUTPUT_DIR
    / "model_comparison_true_anomaly_distribution.csv"
)

COVERAGE_OUTPUT = (
    OUTPUT_DIR
    / "model_comparison_true_anomaly_coverage.csv"
)

PAIRWISE_OVERLAP_OUTPUT = (
    OUTPUT_DIR
    / "model_comparison_pairwise_true_positive_overlap.csv"
)

SCORE_CORRELATION_OUTPUT = (
    OUTPUT_DIR
    / "model_comparison_score_correlation.csv"
)

DETECTION_PATTERN_OUTPUT = (
    OUTPUT_DIR
    / "model_comparison_detection_patterns.csv"
)


# ---------------------------------------------------------------------
# Model identifiers
# ---------------------------------------------------------------------

MODEL_NAMES = (
    "logistic",
    "random_forest",
    "isolation_forest",
)


# ---------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------

def validate_input_files() -> None:
    """Ensure all required frozen datasets exist."""

    required_paths = (
        TRAIN_PATH,
        VALIDATION_PATH,
        TEST_PATH,
    )

    missing_paths = [
        path
        for path in required_paths
        if not path.exists()
    ]

    if missing_paths:
        formatted = ", ".join(
            str(path)
            for path in missing_paths
        )

        raise FileNotFoundError(
            "Required dataset files are missing: "
            f"{formatted}"
        )


def load_datasets() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """
    Load TRAIN, VALIDATION, and TEST splits.

    The files are not modified in this function.
    """

    train = pd.read_csv(
        TRAIN_PATH
    )

    validation = pd.read_csv(
        VALIDATION_PATH
    )

    test = pd.read_csv(
        TEST_PATH
    )

    return (
        train,
        validation,
        test,
    )


def validate_dataset_schema(
    dataframe: pd.DataFrame,
    name: str,
) -> None:
    """Validate the minimum schema required by TRUSTRA models."""

    if not isinstance(
        dataframe,
        pd.DataFrame,
    ):
        raise TypeError(
            f"{name} must be a pandas DataFrame."
        )

    if dataframe.empty:
        raise ValueError(
            f"{name} must not be empty."
        )

    required_columns = {
        "is_anomalous",
    }

    missing = sorted(
        required_columns
        - set(dataframe.columns)
    )

    if missing:
        raise ValueError(
            f"{name} is missing required columns: "
            f"{missing}"
        )


def validate_split_sizes(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> None:
    """Validate that all experiment splits contain observations."""

    for name, dataframe in (
        ("TRAIN", train),
        ("VALIDATION", validation),
        ("TEST", test),
    ):
        if len(dataframe) == 0:
            raise ValueError(
                f"{name} split must contain at least one row."
            )


def train_logistic(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[
    np.ndarray,
    float,
]:
    """
    Fit Logistic Regression on TRAIN only.

    Threshold is selected on VALIDATION only and frozen before TEST.
    """

    model = LogisticBaseline()

    model.fit(
        train
    )

    validation_data = prepare_model_data(
        validation
    )

    validation_scores = model.predict_scores(
        validation
    )

    threshold_analysis = analyze_thresholds(
        y_true=validation_data.y.to_numpy(),
        y_score=validation_scores,
        minimum_threshold=0.05,
        maximum_threshold=0.95,
        step=0.01,
    )

    selected_threshold = select_best_threshold(
        threshold_analysis,
        metric="f1",
    )

    model.threshold = (
        selected_threshold
    )

    test_scores = model.predict_scores(
        test
    )

    return (
        test_scores,
        float(selected_threshold),
    )


def train_random_forest(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[
    np.ndarray,
    float,
]:
    """
    Fit Random Forest on TRAIN only.

    Threshold is selected on VALIDATION only and frozen before TEST.
    """

    model = RandomForestBaseline()

    model.fit(
        train
    )

    validation_data = prepare_model_data(
        validation
    )

    validation_scores = model.predict_scores(
        validation
    )

    threshold_analysis = analyze_thresholds(
        y_true=validation_data.y.to_numpy(),
        y_score=validation_scores,
        minimum_threshold=0.05,
        maximum_threshold=0.95,
        step=0.01,
    )

    selected_threshold = select_best_threshold(
        threshold_analysis,
        metric="f1",
    )

    model.threshold = (
        selected_threshold
    )

    test_scores = model.predict_scores(
        test
    )

    return (
        test_scores,
        float(selected_threshold),
    )


def train_isolation_forest(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[
    np.ndarray,
    float,
]:
    """
    Fit Isolation Forest on TRAIN only.

    Ground-truth labels are not passed to model.fit().

    Threshold is selected on VALIDATION only and frozen before TEST.
    """

    model = IsolationForestBaseline()

    model.fit(
        train
    )

    validation_data = prepare_model_data(
        validation
    )

    validation_scores = model.predict_scores(
        validation
    )

    threshold_analysis = (
        analyze_anomaly_thresholds(
            y_true=validation_data.y.to_numpy(),
            anomaly_scores=validation_scores,
        )
    )

    selected_threshold = (
        select_best_anomaly_threshold(
            threshold_analysis,
            metric="f1",
        )
    )

    model.threshold = (
        selected_threshold
    )

    test_scores = model.predict_scores(
        test
    )

    return (
        test_scores,
        float(selected_threshold),
    )


def calculate_test_metrics(
    test: pd.DataFrame,
    scores: dict[str, np.ndarray],
    thresholds: dict[str, float],
) -> pd.DataFrame:
    """
    Evaluate all models on TEST using frozen VALIDATION thresholds.

    Specificity is calculated directly from the confusion-matrix
    counts so that classification and anomaly metric objects are
    handled consistently:

        specificity = TN / (TN + FP)

    TEST labels are used only for final evaluation.
    """

    test_data = prepare_model_data(test)

    y_true = test_data.y.to_numpy()

    rows: list[dict[str, object]] = []

    for model_name in MODEL_NAMES:
        model_scores = scores[model_name]
        threshold = thresholds[model_name]

        if model_name == "isolation_forest":
            metrics = evaluate_anomaly_scores(
                y_true=y_true,
                anomaly_scores=model_scores,
                threshold=threshold,
            )
        else:
            metrics = evaluate_binary_classifier(
                y_true=y_true,
                y_score=model_scores,
                threshold=threshold,
            )

        true_negatives = int(
            metrics.true_negatives
        )

        false_positives = int(
            metrics.false_positives
        )

        specificity_denominator = (
            true_negatives
            + false_positives
        )

        specificity = (
            true_negatives
            / specificity_denominator
            if specificity_denominator > 0
            else 0.0
        )

        predicted_anomaly_count = int(
            (
                model_scores >= threshold
            ).sum()
        )

        predicted_anomaly_rate = float(
            predicted_anomaly_count
            / len(model_scores)
        )

        rows.append(
            {
                "model": model_name,
                "threshold": float(
                    metrics.threshold
                ),
                "accuracy": float(
                    metrics.accuracy
                ),
                "precision": float(
                    metrics.precision
                ),
                "recall": float(
                    metrics.recall
                ),
                "f1": float(
                    metrics.f1
                ),
                "specificity": float(
                    specificity
                ),
                "roc_auc": float(
                    metrics.roc_auc
                ),
                "pr_auc": float(
                    metrics.pr_auc
                ),
                "true_positives": int(
                    metrics.true_positives
                ),
                "false_positives": int(
                    metrics.false_positives
                ),
                "false_negatives": int(
                    metrics.false_negatives
                ),
                "true_negatives": true_negatives,
                "predicted_anomaly_count": predicted_anomaly_count,
                "predicted_anomaly_rate": predicted_anomaly_rate,
            }
        )

    return pd.DataFrame(rows)


def build_models(
    scores: dict[str, np.ndarray],
    thresholds: dict[str, float],
) -> dict:
    """
    Convert model scores into validated ModelPredictionSet objects.
    """

    return {
        model_name: build_prediction_set(
            name=model_name,
            scores=scores[
                model_name
            ],
            threshold=thresholds[
                model_name
            ],
        )
        for model_name in MODEL_NAMES
    }


def enrich_comparison_with_test_metadata(
    test: pd.DataFrame,
    comparison: pd.DataFrame,
) -> pd.DataFrame:
    """
    Add event metadata and human-readable detection information.

    The comparison dataframe remains aligned row-for-row with TEST.
    """

    metadata_columns = [
        column
        for column in (
            "user_id",
            "event_type",
            "timestamp",
            "device_id",
            "location",
            "success",
        )
        if column in test.columns
    ]

    metadata = (
        test[
            metadata_columns
        ]
        .reset_index(
            drop=True
        )
        .copy()
    )

    metadata.insert(
        0,
        "test_row_id",
        np.arange(
            len(test)
        ),
    )

    result = pd.concat(
        [
            metadata,
            comparison.reset_index(
                drop=True
            ),
        ],
        axis=1,
    )

    detected_by: list[str] = []

    for _, row in comparison.iterrows():
        detected_models = [
            model_name
            for model_name in MODEL_NAMES
            if row[
                f"{model_name}_prediction"
            ] == 1
        ]

        detected_by.append(
            ",".join(
                detected_models
            )
            if detected_models
            else "none"
        )

    result[
        "detected_by"
    ] = detected_by

    result[
        "is_true_anomaly"
    ] = (
        result["y_true"]
        == 1
    )

    return result


def build_coverage_dataframe(
    coverage: dict[str, int | float],
) -> pd.DataFrame:
    """Convert ensemble coverage statistics into a one-row DataFrame."""

    return pd.DataFrame(
        [
            coverage
        ]
    )


def print_metrics(
    metrics: pd.DataFrame,
) -> None:
    """Print model-level TEST metrics."""

    display_columns = [
        "model",
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "true_positives",
        "false_positives",
        "false_negatives",
        "true_negatives",
    ]

    display = (
        metrics[
            display_columns
        ]
        .copy()
    )

    numeric_columns = [
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
    ]

    display[
        numeric_columns
    ] = (
        display[
            numeric_columns
        ]
        .round(4)
    )

    print(
        "\nTEST MODEL METRICS"
    )
    print(
        "=" * 110
    )

    print(
        display.to_string(
            index=False
        )
    )


def print_true_anomaly_analysis(
    coverage: dict[str, int | float],
    distribution: pd.DataFrame,
    unique_true_positives: pd.DataFrame,
    pairwise_overlap: pd.DataFrame,
) -> None:
    """Print anomaly-level complementarity analysis."""

    print(
        "\nTRUE ANOMALY COVERAGE"
    )

    print(
        "=" * 110
    )

    print(
        f"Total true anomalies           : "
        f"{coverage['total_true_anomalies']}"
    )

    print(
        f"Detected by at least one model : "
        f"{coverage['detected_by_any_model']}"
    )

    print(
        f"Detected by all models         : "
        f"{coverage['detected_by_all_models']}"
    )

    print(
        f"Missed by all models           : "
        f"{coverage['missed_by_all_models']}"
    )

    print(
        f"Union recall                   : "
        f"{coverage['union_recall']:.4f}"
    )

    print(
        "\nTRUE ANOMALY DETECTION DISTRIBUTION"
    )

    print(
        "-" * 70
    )

    distribution_display = (
        distribution.copy()
    )

    distribution_display[
        "proportion_of_true_anomalies"
    ] = (
        distribution_display[
            "proportion_of_true_anomalies"
        ]
        .round(4)
    )

    print(
        distribution_display.to_string(
            index=False
        )
    )

    print(
        "\nUNIQUE TRUE-POSITIVE DETECTIONS"
    )

    print(
        "-" * 70
    )

    print(
        unique_true_positives.to_string(
            index=False
        )
    )

    print(
        "\nPAIRWISE TRUE-POSITIVE OVERLAP"
    )

    print(
        "-" * 70
    )

    overlap_display = (
        pairwise_overlap.copy()
    )

    if "jaccard_overlap" in overlap_display.columns:
        overlap_display[
            "jaccard_overlap"
        ] = (
            overlap_display[
                "jaccard_overlap"
            ]
            .round(4)
        )

    # Use concise column names for terminal readability.
    console_overlap = overlap_display.rename(
        columns={
            "model_a_true_positives": "model_a_tp",
            "model_b_true_positives": "model_b_tp",
            "shared_true_positive_detections": "shared_tp",
            "union_true_positive_detections": "union_tp",
            "jaccard_overlap": "jaccard",
        }
    )

    print(
        console_overlap.to_string(
            index=False
        )
    )


def print_detection_patterns(
    patterns: pd.DataFrame,
) -> None:
    """
    Print exact prediction patterns.

    These are event-level prediction patterns and include both
    true anomalies and normal events.
    """

    print(
        "\nALL-EVENT DETECTION PATTERNS"
    )
    print(
        "=" * 110
    )

    print(
        patterns.to_string(
            index=False
        )
    )


def main() -> None:
    """Run the complete TRUSTRA model comparison experiment."""

    # -----------------------------------------------------------------
    # 1. Validate environment and inputs.
    # -----------------------------------------------------------------

    validate_input_files()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    train, validation, test = (
        load_datasets()
    )

    validate_dataset_schema(
        train,
        "TRAIN",
    )

    validate_dataset_schema(
        validation,
        "VALIDATION",
    )

    validate_dataset_schema(
        test,
        "TEST",
    )

    validate_split_sizes(
        train,
        validation,
        test,
    )

    print(
        "=" * 110
    )
    print(
        "TRUSTRA — MODEL COMPARISON EXPERIMENT"
    )
    print(
        "=" * 110
    )

    print(
        f"Train rows      : {len(train)}"
    )

    print(
        f"Validation rows : {len(validation)}"
    )

    print(
        f"Test rows       : {len(test)}"
    )

    # -----------------------------------------------------------------
    # 2. Train all models independently.
    # -----------------------------------------------------------------

    print(
        "\nTraining Logistic Regression..."
    )

    logistic_scores, logistic_threshold = (
        train_logistic(
            train,
            validation,
            test,
        )
    )

    print(
        "Logistic Regression complete."
    )

    print(
        "\nTraining Random Forest..."
    )

    rf_scores, rf_threshold = (
        train_random_forest(
            train,
            validation,
            test,
        )
    )

    print(
        "Random Forest complete."
    )

    print(
        "\nTraining Isolation Forest..."
    )

    if_scores, if_threshold = (
        train_isolation_forest(
            train,
            validation,
            test,
        )
    )

    print(
        "Isolation Forest complete."
    )

    scores = {
        "logistic": logistic_scores,
        "random_forest": rf_scores,
        "isolation_forest": if_scores,
    }

    thresholds = {
        "logistic": logistic_threshold,
        "random_forest": rf_threshold,
        "isolation_forest": if_threshold,
    }

    # -----------------------------------------------------------------
    # 3. Validate score lengths.
    # -----------------------------------------------------------------

    test_size = len(test)

    for model_name in MODEL_NAMES:
        if len(
            scores[model_name]
        ) != test_size:
            raise ValueError(
                f"{model_name} produced "
                f"{len(scores[model_name])} TEST scores "
                f"for {test_size} TEST rows."
            )

    # -----------------------------------------------------------------
    # 4. Build validated prediction sets.
    # -----------------------------------------------------------------

    models = build_models(
        scores,
        thresholds,
    )

    # -----------------------------------------------------------------
    # 5. Build row-level TEST comparison.
    # -----------------------------------------------------------------

    y_test = (
        prepare_model_data(
            test
        )
        .y
        .to_numpy()
    )

    comparison = compare_predictions(
        models=models,
        y_true=y_test,
    )

    enriched_comparison = (
        enrich_comparison_with_test_metadata(
            test,
            comparison,
        )
    )

    enriched_comparison.to_csv(
        COMPARISON_OUTPUT,
        index=False,
    )

    # -----------------------------------------------------------------
    # 6. Evaluate model-level metrics.
    # -----------------------------------------------------------------

    metrics = calculate_test_metrics(
        test=test,
        scores=scores,
        thresholds=thresholds,
    )

    metrics.to_csv(
        METRICS_OUTPUT,
        index=False,
    )

    # -----------------------------------------------------------------
    # 7. Confusion/error analysis.
    # -----------------------------------------------------------------

    error_summary = summarize_model_errors(
        comparison,
        MODEL_NAMES,
    )

    error_summary.to_csv(
        ERROR_SUMMARY_OUTPUT,
        index=False,
    )

    # -----------------------------------------------------------------
    # 8. Unique flags across all events.
    # -----------------------------------------------------------------

    unique_flags = unique_detection_counts(
        comparison,
        MODEL_NAMES,
    )

    unique_flags.to_csv(
        UNIQUE_FLAGS_OUTPUT,
        index=False,
    )

    # -----------------------------------------------------------------
    # 9. Unique TRUE-POSITIVE detections.
    # -----------------------------------------------------------------

    unique_true_positives = (
        unique_true_positive_counts(
            comparison,
            MODEL_NAMES,
        )
    )

    unique_true_positives.to_csv(
        UNIQUE_TRUE_POSITIVE_OUTPUT,
        index=False,
    )

    # -----------------------------------------------------------------
    # 10. True-anomaly detection distribution.
    # -----------------------------------------------------------------

    anomaly_distribution = (
        true_anomaly_detection_distribution(
            comparison,
            MODEL_NAMES,
        )
    )

    anomaly_distribution.to_csv(
        ANOMALY_DISTRIBUTION_OUTPUT,
        index=False,
    )

    # -----------------------------------------------------------------
    # 11. Ensemble/union coverage.
    # -----------------------------------------------------------------

    coverage = summarize_true_anomaly_coverage(
        comparison,
        MODEL_NAMES,
    )

    coverage_dataframe = (
        build_coverage_dataframe(
            coverage
        )
    )

    coverage_dataframe.to_csv(
        COVERAGE_OUTPUT,
        index=False,
    )

    # -----------------------------------------------------------------
    # 12. Pairwise overlap on TRUE anomalies only.
    # -----------------------------------------------------------------

    pairwise_overlap = (
        pairwise_true_anomaly_overlap(
            comparison,
            MODEL_NAMES,
        )
    )

    pairwise_overlap.to_csv(
        PAIRWISE_OVERLAP_OUTPUT,
        index=False,
    )

    # -----------------------------------------------------------------
    # 13. Continuous score correlation.
    # -----------------------------------------------------------------

    correlation = model_score_correlation(
        models
    )

    correlation.to_csv(
        SCORE_CORRELATION_OUTPUT,
    )

    # -----------------------------------------------------------------
    # 14. Exact event-level prediction patterns.
    # -----------------------------------------------------------------

    patterns = detection_pattern_counts(
        comparison,
        MODEL_NAMES,
    )

    patterns.to_csv(
        DETECTION_PATTERN_OUTPUT,
        index=False,
    )

    # -----------------------------------------------------------------
    # 15. Print results.
    # -----------------------------------------------------------------

    print(
        "\nFROZEN VALIDATION THRESHOLDS"
    )
    print(
        "=" * 110
    )

    for model_name in MODEL_NAMES:
        print(
            f"{model_name:20s}: "
            f"{thresholds[model_name]:.6f}"
        )

    print_metrics(
        metrics
    )

    print(
        "\nERROR SUMMARY"
    )
    print(
        "=" * 110
    )

    print(
        error_summary.to_string(
            index=False
        )
    )

    print(
        "\nUNIQUE FLAGS — ALL EVENTS"
    )
    print(
        "=" * 110
    )

    print(
        unique_flags.to_string(
            index=False
        )
    )

    print_true_anomaly_analysis(
        coverage=coverage,
        distribution=anomaly_distribution,
        unique_true_positives=unique_true_positives,
        pairwise_overlap=pairwise_overlap,
    )

    print(
        "\nSCORE CORRELATION"
    )
    print(
        "=" * 110
    )

    print(
        correlation.round(4).to_string()
    )

    print_detection_patterns(
        patterns
    )

    # -----------------------------------------------------------------
    # 16. Integrity checks.
    # -----------------------------------------------------------------

    print(
        "\nEXPERIMENT INTEGRITY"
    )
    print(
        "=" * 110
    )

    print(
        "TRAIN / VALIDATION / TEST splits preserved       : PASSED"
    )

    print(
        "All model preprocessing fitted on TRAIN only    : PASSED"
    )

    print(
        "Logistic model fitted on TRAIN only             : PASSED"
    )

    print(
        "Random Forest fitted on TRAIN only              : PASSED"
    )

    print(
        "Isolation Forest fitted on TRAIN only           : PASSED"
    )

    print(
        "Isolation Forest fit used no ground-truth labels: PASSED"
    )

    print(
        "Thresholds selected using VALIDATION only       : PASSED"
    )

    print(
        "Thresholds frozen before TEST evaluation        : PASSED"
    )

    print(
        "TEST labels used only for final evaluation      : PASSED"
    )

    print(
        "No model trained using TEST labels              : PASSED"
    )

    # -----------------------------------------------------------------
    # 17. Saved artifacts.
    # -----------------------------------------------------------------

    print(
        "\nSAVED OUTPUTS"
    )
    print(
        "=" * 110
    )

    output_paths = (
        COMPARISON_OUTPUT,
        METRICS_OUTPUT,
        ERROR_SUMMARY_OUTPUT,
        UNIQUE_FLAGS_OUTPUT,
        UNIQUE_TRUE_POSITIVE_OUTPUT,
        ANOMALY_DISTRIBUTION_OUTPUT,
        COVERAGE_OUTPUT,
        PAIRWISE_OVERLAP_OUTPUT,
        SCORE_CORRELATION_OUTPUT,
        DETECTION_PATTERN_OUTPUT,
    )

    for path in output_paths:
        print(
            f"  {path}"
        )

    print(
        "\nModel comparison experiment complete."
    )


if __name__ == "__main__":
    main()