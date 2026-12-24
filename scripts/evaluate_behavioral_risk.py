from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_behavioral_risk import (
    TRAIN_PATH,
    VALIDATION_PATH,
    TEST_PATH,
    build_training_baselines,
    calculate_behavioral_scores,
)
from src.models.risk_engine import RiskEngine


def threshold_report(
    results: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    y_true = results["is_anomalous"].to_numpy()
    scores = results["behavioral_score"].to_numpy()

    for threshold in [
        0.05,
        0.10,
        0.15,
        0.20,
        0.25,
        0.30,
        0.35,
        0.40,
        0.45,
        0.50,
        0.55,
        0.60,
    ]:
        predicted = (scores >= threshold).astype(int)

        tp = int(((predicted == 1) & (y_true == 1)).sum())
        fp = int(((predicted == 1) & (y_true == 0)).sum())
        fn = int(((predicted == 0) & (y_true == 1)).sum())

        precision = (
            tp / (tp + fp)
            if (tp + fp) > 0
            else 0.0
        )

        recall = (
            tp / (tp + fn)
            if (tp + fn) > 0
            else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        rows.append(
            {
                "threshold": threshold,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    training = pd.read_csv(TRAIN_PATH)
    validation = pd.read_csv(VALIDATION_PATH)
    test = pd.read_csv(TEST_PATH)

    baselines = build_training_baselines(training)
    risk_engine = RiskEngine()

    validation_results = calculate_behavioral_scores(
        validation,
        baselines,
        risk_engine,
    )

    test_results = calculate_behavioral_scores(
        test,
        baselines,
        risk_engine,
    )

    validation_y = validation_results["is_anomalous"].to_numpy()
    validation_scores = (
        validation_results["behavioral_score"].to_numpy()
    )

    test_y = test_results["is_anomalous"].to_numpy()
    test_scores = test_results["behavioral_score"].to_numpy()

    print("=" * 90)
    print("BEHAVIORAL RISK — VALIDATION")
    print("=" * 90)

    print(
        f"ROC-AUC: "
        f"{roc_auc_score(validation_y, validation_scores):.4f}"
    )

    print(
        f"PR-AUC:  "
        f"{average_precision_score(validation_y, validation_scores):.4f}"
    )

    print("\nThreshold analysis:")
    print(
        threshold_report(validation_results)
        .to_string(index=False)
    )

    print("\n" + "=" * 90)
    print("BEHAVIORAL RISK — TEST (OBSERVATIONAL)")
    print("=" * 90)

    print(
        f"ROC-AUC: "
        f"{roc_auc_score(test_y, test_scores):.4f}"
    )

    print(
        f"PR-AUC:  "
        f"{average_precision_score(test_y, test_scores):.4f}"
    )


if __name__ == "__main__":
    main()