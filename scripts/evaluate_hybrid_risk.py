from __future__ import annotations

import hashlib
import sys
from pathlib import Path


import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.hybrid_training import (
    calculate_behavioral_scores,
    train_hybrid_model,
)


TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"

VALIDATION_PATH = PROJECT_ROOT / "data" / "processed" / "validation.csv"

TEST_PATH = PROJECT_ROOT / "data" / "processed" / "test.csv"


def classification_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Calculate threshold-based binary classification metrics."""

    if len(y_true) != len(scores):
        raise ValueError(
            "y_true and scores must have the same length."
        )

    predictions = (
        scores >= threshold
    ).astype(int)

    tp = int(
        (
            (predictions == 1)
            & (y_true == 1)
        ).sum()
    )

    tn = int(
        (
            (predictions == 0)
            & (y_true == 0)
        ).sum()
    )

    fp = int(
        (
            (predictions == 1)
            & (y_true == 0)
        ).sum()
    )

    fn = int(
        (
            (predictions == 0)
            & (y_true == 1)
        ).sum()
    )

    precision = (
        tp / (tp + fp)
        if tp + fp > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0
        else 0.0
    )

    f1 = (
        2.0 * precision * recall
        / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    specificity = (
        tn / (tn + fp)
        if tn + fp > 0
        else 0.0
    )

    return {
        "threshold": float(threshold),
        "accuracy": (
            (tp + tn) / len(y_true)
        ),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "tp": float(tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
    }


def print_metrics(
    title: str,
    metrics: dict[str, float],
) -> None:
    """Print a compact metrics report."""

    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)

    for key in (
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "specificity",
    ):
        print(
            f"{key:12s}: "
            f"{metrics[key]:.4f}"
        )

    print(
        f"TP={int(metrics['tp'])}  "
        f"TN={int(metrics['tn'])}  "
        f"FP={int(metrics['fp'])}  "
        f"FN={int(metrics['fn'])}"
    )


def main() -> None:
    print("=" * 90)
    print("TRUSTRA HYBRID MODEL EVALUATION")
    print("=" * 90)

    # ---------------------------------------------------------
    # 1. Load all three splits for evaluation.
    #
    # IMPORTANT:
    # The TEST set is loaded only after the model and all
    # configuration choices have already been frozen by
    # train_hybrid_model().
    # ---------------------------------------------------------
    training = pd.read_csv(
        TRAIN_PATH
    )

    validation = pd.read_csv(
        VALIDATION_PATH
    )

    test = pd.read_csv(
        TEST_PATH
    )

    print("\nDataset sizes:")
    print(
        f"TRAIN      : {len(training)} rows"
    )
    print(
        f"VALIDATION : {len(validation)} rows"
    )
    print(
        f"TEST       : {len(test)} rows"
    )

    # ---------------------------------------------------------
    # 2. SINGLE SOURCE OF TRUTH
    #
    # This function performs:
    #   TRAIN:
    #       RF fitting
    #       behavioral baseline construction
    #
    #   VALIDATION:
    #       RF threshold selection
    #       score normalization
    #       fusion weight selection
    #       fusion threshold selection
    #
    # TEST is not passed to training/configuration selection.
    # ---------------------------------------------------------
    result = train_hybrid_model(
        training,
        validation,
        weight_step=0.05,
    )

    # ---------------------------------------------------------
    # 3. Frozen configuration
    # ---------------------------------------------------------
    rf_threshold = float(
        result.random_forest.threshold
    )

    fusion_config = (
        result.score_fusion.config
    )

    print("\n" + "=" * 90)
    print("FROZEN CONFIGURATION")
    print("=" * 90)

    print(
        f"RF threshold      : "
        f"{rf_threshold:.2f}"
    )

    print(
        "Fusion weights     : "
        f"{dict(fusion_config.weights)}"
    )

    print(
        f"Fusion threshold   : "
        f"{fusion_config.threshold:.2f}"
    )

    print(
        f"User baselines     : "
        f"{len(result.baselines)}"
    )

    # ---------------------------------------------------------
    # 4. Validation metrics
    # ---------------------------------------------------------
    print("\n" + "=" * 90)
    print("VALIDATION")
    print("=" * 90)

    print(
        f"Hybrid F1          : "
        f"{result.validation_f1:.4f}"
    )

    print(
        f"Hybrid Precision   : "
        f"{result.validation_precision:.4f}"
    )

    print(
        f"Hybrid Recall      : "
        f"{result.validation_recall:.4f}"
    )

    print(
        f"Hybrid ROC-AUC     : "
        f"{result.validation_roc_auc:.4f}"
    )

    print(
        f"Hybrid PR-AUC      : "
        f"{result.validation_pr_auc:.4f}"
    )

    # ---------------------------------------------------------
    # 5. Generate TEST scores using frozen components
    # ---------------------------------------------------------
    rf_test_scores = (
        result.random_forest.predict_scores(
            test
        )
    )

    behavioral_test_scores = (
        calculate_behavioral_scores(
            test,
            result.baselines,
        )
    )

    fused_test_scores = (
        result.score_fusion.predict_scores(
            {
                "random_forest": rf_test_scores,
                "behavioral_risk": behavioral_test_scores,
            }
        )
    )

    test_y = (
        test["is_anomalous"]
        .astype(int)
        .to_numpy()
    )

    # ---------------------------------------------------------
    # 6. RF TEST — frozen RF threshold
    # ---------------------------------------------------------
    rf_test_metrics = classification_metrics(
        test_y,
        rf_test_scores,
        rf_threshold,
    )

    print_metrics(
        "RANDOM FOREST — TEST",
        rf_test_metrics,
    )

    # ---------------------------------------------------------
    # 7. HYBRID TEST — frozen fusion configuration
    # ---------------------------------------------------------
    hybrid_test_metrics = classification_metrics(
        test_y,
        fused_test_scores,
        fusion_config.threshold,
    )

    print_metrics(
        "HYBRID — TEST",
        hybrid_test_metrics,
    )

    # ---------------------------------------------------------
    # 8. Ranking metrics
    # ---------------------------------------------------------
    from sklearn.metrics import (
        average_precision_score,
        roc_auc_score,
    )

    rf_roc_auc = float(
        roc_auc_score(
            test_y,
            rf_test_scores,
        )
    )

    rf_pr_auc = float(
        average_precision_score(
            test_y,
            rf_test_scores,
        )
    )

    hybrid_roc_auc = float(
        roc_auc_score(
            test_y,
            fused_test_scores,
        )
    )

    hybrid_pr_auc = float(
        average_precision_score(
            test_y,
            fused_test_scores,
        )
    )

    print("\n" + "=" * 90)
    print("TEST RANKING METRICS")
    print("=" * 90)

    print(
        f"RF ROC-AUC         : "
        f"{rf_roc_auc:.4f}"
    )

    print(
        f"RF PR-AUC          : "
        f"{rf_pr_auc:.4f}"
    )

    print(
        f"Hybrid ROC-AUC     : "
        f"{hybrid_roc_auc:.4f}"
    )

    print(
        f"Hybrid PR-AUC      : "
        f"{hybrid_pr_auc:.4f}"
    )

    # ---------------------------------------------------------
    # 9. Leakage/architecture statement
    # ---------------------------------------------------------
    print("\n" + "=" * 90)
    print("EVALUATION INTEGRITY")
    print("=" * 90)

    print(
        "Training/configuration source : "
        "TRAIN + VALIDATION only"
    )

    print(
        "Test used for selection       : NO"
    )

    print(
        "Test used for final observation: YES"
    )

    # ---------------------------------------------------------
    # 10. Chronological, unseen-user & artifact checks
    # ---------------------------------------------------------
    print("\n" + "=" * 90)
    print("CHRONOLOGICAL, UNSEEN-USER & ARTIFACT INTEGRITY")
    print("=" * 90)
    for name, frame in (("TRAIN", training), ("VALIDATION", validation), ("TEST", test)):
        ts = pd.to_datetime(frame["timestamp"], utc=True)
        print(f"{name:12s}: {ts.min().isoformat()} -> {ts.max().isoformat()} ({frame['user_id'].nunique()} users)")

    train_max = pd.to_datetime(training["timestamp"], utc=True).max()
    val_min = pd.to_datetime(validation["timestamp"], utc=True).min()
    val_max = pd.to_datetime(validation["timestamp"], utc=True).max()
    test_min = pd.to_datetime(test["timestamp"], utc=True).min()
    print(f"Chronological order (train<=val<=test): {train_max <= val_min and val_max <= test_min}")

    unseen_users = sorted(set(test["user_id"]) - set(training["user_id"]))
    print(f"Unseen test users (not in TRAIN)   : {len(unseen_users)}")

    artifact_path = PROJECT_ROOT / "artifacts" / "trustra_model.joblib"
    if artifact_path.exists():
        print(f"Saved artifact SHA-256             : {hashlib.sha256(artifact_path.read_bytes()).hexdigest()}")

    # ---------------------------------------------------------
    # 11. Threshold comparison on TEST
    # ---------------------------------------------------------
    print("\n" + "=" * 90)
    print("THRESHOLD COMPARISON — HYBRID TEST")
    print("=" * 90)
    for candidate in sorted({0.80, 0.85, float(fusion_config.threshold), 0.95}):
        m = classification_metrics(test_y, fused_test_scores, candidate)
        marker = " [frozen]" if abs(candidate - float(fusion_config.threshold)) < 1e-9 else ""
        print(
            f"t={candidate:.2f}{marker:9s} | P={m['precision']:.4f} R={m['recall']:.4f} "
            f"F1={m['f1']:.4f} | TP={int(m['tp'])} FP={int(m['fp'])} FN={int(m['fn'])}"
        )

    # ---------------------------------------------------------
    # 12. Per-user TEST breakdown & FP/FN summary
    # ---------------------------------------------------------
    print("\n" + "=" * 90)
    print("PER-USER PERFORMANCE — HYBRID TEST")
    print("=" * 90)
    test_eval = test.copy()
    test_eval["_pred"] = (fused_test_scores >= fusion_config.threshold).astype(int)
    for uid, group in test_eval.groupby("user_id"):
        y_u = group["is_anomalous"].astype(int).to_numpy()
        p_u = group["_pred"].to_numpy()
        tp = int(((p_u == 1) & (y_u == 1)).sum())
        fp = int(((p_u == 1) & (y_u == 0)).sum())
        fn = int(((p_u == 0) & (y_u == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1_u = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        print(f"{uid:10s} | n={len(group):3d} pos={int(y_u.sum()):2d} | TP={tp:2d} FP={fp:2d} FN={fn:2d} | P={prec:.2f} R={rec:.2f} F1={f1_u:.2f}")

    fp_rows = test_eval[(test_eval["_pred"] == 1) & (test_eval["is_anomalous"] == 0)]
    fn_rows = test_eval[(test_eval["_pred"] == 0) & (test_eval["is_anomalous"] == 1)]
    print("\nError breakdown:")
    print(f"False positives ({len(fp_rows)}): event_types={dict(fp_rows['event_type'].value_counts())}")
    print(f"False negatives ({len(fn_rows)}): event_types={dict(fn_rows['event_type'].value_counts())}")

    print(
        "\nEvaluation completed using "
        "src.ml.hybrid_training as the "
        "single training/configuration source."
    )


if __name__ == "__main__":
    main()
