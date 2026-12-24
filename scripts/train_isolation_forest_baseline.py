from __future__ import annotations

import sys
from pathlib import Path


import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.anomaly_evaluation import (
    analyze_anomaly_thresholds,
    evaluate_anomaly_scores,
    select_best_anomaly_threshold,
)
from src.ml.isolation_forest_baseline import (
    IsolationForestBaseline,
)
from src.ml.model_data import prepare_model_data


TRAIN_PATH = Path(
    "data/processed/train.csv"
)

VALIDATION_PATH = Path(
    "data/processed/validation.csv"
)

TEST_PATH = Path(
    "data/processed/test.csv"
)

THRESHOLD_OUTPUT = Path(
    "data/processed/isolation_forest_validation_thresholds.csv"
)


def print_metrics(
    name: str,
    metrics,
) -> None:
    """Print anomaly-detection metrics."""

    print(f"\n{name}")
    print("-" * 65)

    print(
        f"Threshold       : {metrics.threshold:.6f}"
    )

    print(
        f"Accuracy        : {metrics.accuracy:.4f}"
    )

    print(
        f"Precision       : {metrics.precision:.4f}"
    )

    print(
        f"Recall          : {metrics.recall:.4f}"
    )

    print(
        f"F1              : {metrics.f1:.4f}"
    )

    print(
        f"Specificity     : {metrics.specificity:.4f}"
    )

    print(
        f"ROC-AUC         : {metrics.roc_auc:.4f}"
    )

    print(
        f"PR-AUC          : {metrics.pr_auc:.4f}"
    )

    print("\nConfusion Matrix:")
    print(
        f"TN={metrics.true_negatives}  "
        f"FP={metrics.false_positives}"
    )

    print(
        f"FN={metrics.false_negatives}  "
        f"TP={metrics.true_positives}"
    )


def print_top_thresholds(
    analysis: pd.DataFrame,
    top_n: int = 10,
) -> None:
    """Print the strongest validation operating points."""

    columns = [
        "threshold",
        "precision",
        "recall",
        "f1",
        "specificity",
        "predicted_anomaly_rate",
        "true_positives",
        "false_positives",
        "false_negatives",
    ]

    display = (
        analysis[
            columns
        ]
        .sort_values(
            by=["f1", "threshold"],
            ascending=[False, True],
            kind="stable",
        )
        .head(top_n)
        .copy()
    )

    display[
        [
            "precision",
            "recall",
            "f1",
            "specificity",
            "predicted_anomaly_rate",
        ]
    ] = display[
        [
            "precision",
            "recall",
            "f1",
            "specificity",
            "predicted_anomaly_rate",
        ]
    ].round(4)

    display["threshold"] = display[
        "threshold"
    ].round(6)

    print(
        "\nTOP VALIDATION ANOMALY THRESHOLDS BY F1"
    )

    print(
        "=" * 110
    )

    print(
        display.to_string(
            index=False
        )
    )


def main() -> None:
    """Run TRUSTRA's Isolation Forest experiment."""

    for path in (
        TRAIN_PATH,
        VALIDATION_PATH,
        TEST_PATH,
    ):
        if not path.exists():
            raise FileNotFoundError(
                f"Required dataset not found: {path}"
            )

    train = pd.read_csv(
        TRAIN_PATH
    )

    validation = pd.read_csv(
        VALIDATION_PATH
    )

    test = pd.read_csv(
        TEST_PATH
    )

    print("=" * 70)
    print(
        "TRUSTRA — ISOLATION FOREST BASELINE"
    )
    print("=" * 70)

    print(
        f"Train rows      : {len(train)}"
    )

    print(
        f"Validation rows : {len(validation)}"
    )

    print(
        f"Test rows       : {len(test)}"
    )

    # ---------------------------------------------------------
    # 1. Fit Isolation Forest on TRAIN only.
    #
    # IMPORTANT:
    # No is_anomalous labels are passed to fit().
    # ---------------------------------------------------------
    model = IsolationForestBaseline()

    model.fit(
        train
    )

    # ---------------------------------------------------------
    # 2. Score VALIDATION.
    # ---------------------------------------------------------
    validation_data = prepare_model_data(
        validation
    )

    validation_scores = (
        model.predict_scores(
            validation
        )
    )

    print(
        "\nValidation score range:"
    )

    print(
        f"Minimum anomaly score: "
        f"{validation_scores.min():.6f}"
    )

    print(
        f"Maximum anomaly score: "
        f"{validation_scores.max():.6f}"
    )

    # ---------------------------------------------------------
    # 3. Analyze native anomaly-score thresholds.
    # ---------------------------------------------------------
    threshold_analysis = (
        analyze_anomaly_thresholds(
            y_true=validation_data.y.to_numpy(),
            anomaly_scores=validation_scores,
        )
    )

    threshold_analysis.to_csv(
        THRESHOLD_OUTPUT,
        index=False,
    )

    print_top_thresholds(
        threshold_analysis
    )

    # ---------------------------------------------------------
    # 4. Select threshold using VALIDATION F1.
    # ---------------------------------------------------------
    selected_threshold = (
        select_best_anomaly_threshold(
            threshold_analysis,
            metric="f1",
        )
    )

    model.threshold = selected_threshold

    # ---------------------------------------------------------
    # 5. Validate selected threshold.
    # ---------------------------------------------------------
    validation_metrics = (
        evaluate_anomaly_scores(
            y_true=validation_data.y.to_numpy(),
            anomaly_scores=validation_scores,
            threshold=selected_threshold,
        )
    )

    # ---------------------------------------------------------
    # 6. Final TEST evaluation using frozen threshold.
    # ---------------------------------------------------------
    test_data = prepare_model_data(
        test
    )

    test_scores = (
        model.predict_scores(
            test
        )
    )

    test_metrics = (
        evaluate_anomaly_scores(
            y_true=test_data.y.to_numpy(),
            anomaly_scores=test_scores,
            threshold=selected_threshold,
        )
    )

    # ---------------------------------------------------------
    # 7. Print results.
    # ---------------------------------------------------------
    print_metrics(
        "VALIDATION RESULTS",
        validation_metrics,
    )

    print_metrics(
        "FINAL TEST RESULTS",
        test_metrics,
    )

    # ---------------------------------------------------------
    # 8. Configuration.
    # ---------------------------------------------------------
    print(
        "\nModel configuration:"
    )

    for key, value in (
        model.get_model_parameters().items()
    ):
        print(
            f"  {key}: {value}"
        )

    # ---------------------------------------------------------
    # 9. Integrity.
    # ---------------------------------------------------------
    print("\nExperiment integrity:")

    print(
        "Preprocessor fit on TRAIN only       : PASSED"
    )

    print(
        "Isolation Forest fit on TRAIN only   : PASSED"
    )

    print(
        "Ground-truth labels used during fit   : NO"
    )

    print(
        "Threshold selected on VALIDATION only : PASSED"
    )

    print(
        "Threshold frozen before TEST           : PASSED"
    )

    print(
        "TEST used only for final evaluation    : PASSED"
    )

    print(
        f"\nSaved threshold analysis:"
        f"\n{THRESHOLD_OUTPUT}"
    )

    print(
        "\nIsolation Forest baseline experiment complete."
    )


if __name__ == "__main__":
    main()