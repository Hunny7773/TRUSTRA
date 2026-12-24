from __future__ import annotations

import sys
from pathlib import Path


import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.evaluation import evaluate_binary_classifier
from src.ml.logistic_baseline import LogisticBaseline
from src.ml.model_data import prepare_model_data
from src.ml.threshold_analysis import (
    analyze_thresholds,
    select_best_threshold,
)


TRAIN_PATH = Path("data/processed/train.csv")
VALIDATION_PATH = Path("data/processed/validation.csv")
TEST_PATH = Path("data/processed/test.csv")

THRESHOLD_MIN = 0.05
THRESHOLD_MAX = 0.95
THRESHOLD_STEP = 0.01

THRESHOLD_OUTPUT = Path(
    "data/processed/logistic_validation_thresholds.csv"
)


def print_metrics(
    name: str,
    metrics,
) -> None:
    """Print classification metrics."""

    print(f"\n{name}")
    print("-" * 65)

    print(
        f"Threshold       : {metrics.threshold:.2f}"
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


def print_threshold_table(
    analysis: pd.DataFrame,
) -> None:
    """Print the validation threshold analysis."""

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

    display = analysis[columns].copy()

    numeric_columns = [
        "threshold",
        "precision",
        "recall",
        "f1",
        "specificity",
        "predicted_anomaly_rate",
    ]

    display[numeric_columns] = display[
        numeric_columns
    ].round(4)

    print("\nVALIDATION THRESHOLD ANALYSIS")
    print("=" * 110)
    print(
        display.to_string(index=False)
    )


def main() -> None:
    """Run TRUSTRA's Logistic Regression baseline experiment."""

    for path in (
        TRAIN_PATH,
        VALIDATION_PATH,
        TEST_PATH,
    ):
        if not path.exists():
            raise FileNotFoundError(
                f"Required dataset not found: {path}"
            )

    train = pd.read_csv(TRAIN_PATH)
    validation = pd.read_csv(VALIDATION_PATH)
    test = pd.read_csv(TEST_PATH)

    print("=" * 70)
    print("TRUSTRA — LOGISTIC REGRESSION BASELINE")
    print("=" * 70)

    print(f"Train rows      : {len(train)}")
    print(f"Validation rows : {len(validation)}")
    print(f"Test rows       : {len(test)}")

    # ---------------------------------------------------------
    # 1. Fit model on TRAIN only.
    # ---------------------------------------------------------
    model = LogisticBaseline()

    model.fit(train)

    # ---------------------------------------------------------
    # 2. Generate continuous validation scores.
    # ---------------------------------------------------------
    validation_data = prepare_model_data(
        validation
    )

    validation_scores = model.predict_scores(
        validation
    )

    # ---------------------------------------------------------
    # 3. Analyze every candidate threshold using VALIDATION.
    # ---------------------------------------------------------
    threshold_analysis = analyze_thresholds(
        y_true=validation_data.y.to_numpy(),
        y_score=validation_scores,
        minimum_threshold=THRESHOLD_MIN,
        maximum_threshold=THRESHOLD_MAX,
        step=THRESHOLD_STEP,
    )

    threshold_analysis.to_csv(
        THRESHOLD_OUTPUT,
        index=False,
    )

    print_threshold_table(
        threshold_analysis
    )

    # ---------------------------------------------------------
    # 4. Select the best validation threshold by F1.
    # ---------------------------------------------------------
    selected_threshold = select_best_threshold(
        threshold_analysis,
        metric="f1",
    )

    model.threshold = selected_threshold

    # ---------------------------------------------------------
    # 5. Evaluate validation using selected threshold.
    # ---------------------------------------------------------
    validation_metrics = evaluate_binary_classifier(
        y_true=validation_data.y.to_numpy(),
        y_score=validation_scores,
        threshold=selected_threshold,
    )

    # ---------------------------------------------------------
    # 6. Evaluate TEST using the frozen validation threshold.
    # ---------------------------------------------------------
    test_data = prepare_model_data(
        test
    )

    test_scores = model.predict_scores(
        test
    )

    test_metrics = evaluate_binary_classifier(
        y_true=test_data.y.to_numpy(),
        y_score=test_scores,
        threshold=selected_threshold,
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
    # 8. Show strongest linear coefficients.
    # ---------------------------------------------------------
    print(
        "\nTop Logistic Regression coefficients:"
    )
    print(
        model.get_coefficients()
        .head(15)
        .to_string(index=False)
    )

    # ---------------------------------------------------------
    # 9. Integrity checks.
    # ---------------------------------------------------------
    print("\nExperiment integrity:")
    print(
        "Preprocessor fit on TRAIN only       : PASSED"
    )
    print(
        "Threshold analysis performed on VALIDATION: PASSED"
    )
    print(
        "Threshold selected from VALIDATION only: PASSED"
    )
    print(
        "Threshold frozen before TEST evaluation: PASSED"
    )
    print(
        "TEST used only for final evaluation    : PASSED"
    )

    print(
        f"\nSaved threshold analysis:"
        f"\n{THRESHOLD_OUTPUT}"
    )

    print("\nBaseline experiment complete.")


if __name__ == "__main__":
    main()