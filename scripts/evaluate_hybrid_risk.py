from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

from src.ml.artifacts import save_trustra_artifact

ARTIFACT_PATH = Path(
    "artifacts/trustra_model.joblib"
)

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)



from src.ml.random_forest_baseline import RandomForestBaseline
from src.ml.score_fusion import ScoreFusion

from scripts.analyze_behavioral_risk import (
    TEST_PATH,
    TRAIN_PATH,
    VALIDATION_PATH,
    build_training_baselines,
    calculate_behavioral_scores,
)


WEIGHT_STEP = 0.05
THRESHOLD_MIN = 0.05
THRESHOLD_MAX = 0.95
THRESHOLD_STEP = 0.01


def classification_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    predictions = (
        scores >= threshold
    ).astype(int)

    tp = int(
        ((predictions == 1) & (y_true == 1)).sum()
    )
    tn = int(
        ((predictions == 0) & (y_true == 0)).sum()
    )
    fp = int(
        ((predictions == 1) & (y_true == 0)).sum()
    )
    fn = int(
        ((predictions == 0) & (y_true == 1)).sum()
    )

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
        2 * precision * recall
        / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    return {
        "threshold": threshold,
        "accuracy": (tp + tn) / len(y_true),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "roc_auc": roc_auc_score(
            y_true,
            scores,
        ),
        "pr_auc": average_precision_score(
            y_true,
            scores,
        ),
    }


def select_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
) -> dict[str, float]:
    best: dict[str, float] | None = None

    thresholds = np.arange(
        THRESHOLD_MIN,
        THRESHOLD_MAX + THRESHOLD_STEP / 2,
        THRESHOLD_STEP,
    )

    for threshold in thresholds:
        metrics = classification_metrics(
            y_true,
            scores,
            float(round(threshold, 2)),
        )

        if best is None:
            best = metrics
            continue

        if metrics["f1"] > best["f1"]:
            best = metrics
            continue

        if (
            np.isclose(
                metrics["f1"],
                best["f1"],
            )
            and metrics["threshold"] < best["threshold"]
        ):
            best = metrics

    if best is None:
        raise RuntimeError(
            "Unable to select a validation threshold."
        )

    return best


def print_metrics(
    title: str,
    metrics: dict[str, float],
) -> None:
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
        "roc_auc",
        "pr_auc",
    ):
        print(
            f"{key:12s}: {metrics[key]:.4f}"
        )

    print(
        f"TP={int(metrics['tp'])}  "
        f"TN={int(metrics['tn'])}  "
        f"FP={int(metrics['fp'])}  "
        f"FN={int(metrics['fn'])}"
    )


def main() -> None:
    print("=" * 90)
    print("TRUSTRA HYBRID RISK EXPERIMENT")
    print("=" * 90)

    train = pd.read_csv(TRAIN_PATH)
    validation = pd.read_csv(
        VALIDATION_PATH
    )
    test = pd.read_csv(TEST_PATH)

    # ---------------------------------------------------------
    # 1. TRAIN RANDOM FOREST ONLY ON TRAIN
    # ---------------------------------------------------------
    rf = RandomForestBaseline(
        n_estimators=400,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )

    rf.fit(train)

    # Keep the already established RF validation threshold.
    rf_threshold = rf.select_validation_threshold(
        validation,
        metric="f1",
    )

    rf_validation_scores = rf.predict_scores(
        validation
    )

    rf_test_scores = rf.predict_scores(
        test
    )

    rf_validation_metrics = classification_metrics(
        validation["is_anomalous"].to_numpy(),
        rf_validation_scores,
        rf_threshold,
    )

    print_metrics(
        "RANDOM FOREST — VALIDATION BASELINE",
        rf_validation_metrics,
    )

    # ---------------------------------------------------------
    # 2. BUILD USER BASELINES USING TRAIN ONLY
    # ---------------------------------------------------------
    baselines = build_training_baselines(
        train
    )

    behavioral_validation = (
        calculate_behavioral_scores(
            validation,
            baselines,
            risk_engine=__import__(
                "src.models.risk_engine",
                fromlist=["RiskEngine"],
            ).RiskEngine(),
        )
    )

    behavioral_test = (
        calculate_behavioral_scores(
            test,
            baselines,
            risk_engine=__import__(
                "src.models.risk_engine",
                fromlist=["RiskEngine"],
            ).RiskEngine(),
        )
    )

    behavioral_validation_scores = (
        behavioral_validation[
            "behavioral_score"
        ].to_numpy()
    )

    behavioral_test_scores = (
        behavioral_test[
            "behavioral_score"
        ].to_numpy()
    )

    validation_y = validation[
        "is_anomalous"
    ].to_numpy()

    test_y = test[
        "is_anomalous"
    ].to_numpy()

    # ---------------------------------------------------------
    # 3. FIT SCORE NORMALIZERS ON VALIDATION ONLY
    # ---------------------------------------------------------
    fusion = ScoreFusion(
        model_names=[
            "random_forest",
            "behavioral_risk",
        ]
    )

    fusion.fit_normalizers(
        {
            "random_forest": rf_validation_scores,
            "behavioral_risk": behavioral_validation_scores,
        }
    )

    validation_scores = {
        "random_forest": rf_validation_scores,
        "behavioral_risk": behavioral_validation_scores,
    }

    # ---------------------------------------------------------
    # 4. GRID SEARCH WEIGHT ON VALIDATION ONLY
    # ---------------------------------------------------------
    candidates: list[dict[str, float]] = []

    weight_values = np.arange(
        0.0,
        1.0 + WEIGHT_STEP / 2,
        WEIGHT_STEP,
    )

    for behavioral_weight in weight_values:
        behavioral_weight = float(
            round(behavioral_weight, 2)
        )

        rf_weight = float(
            round(1.0 - behavioral_weight, 2)
        )

        weights = {
            "random_forest": rf_weight,
            "behavioral_risk": behavioral_weight,
        }

        fused_validation = fusion.fuse(
            validation_scores,
            weights=weights,
        )

        threshold_metrics = select_threshold(
            validation_y,
            fused_validation,
        )

        candidates.append(
            {
                "random_forest_weight": rf_weight,
                "behavioral_weight": behavioral_weight,
                "threshold": threshold_metrics[
                    "threshold"
                ],
                "accuracy": threshold_metrics[
                    "accuracy"
                ],
                "precision": threshold_metrics[
                    "precision"
                ],
                "recall": threshold_metrics[
                    "recall"
                ],
                "f1": threshold_metrics[
                    "f1"
                ],
                "specificity": threshold_metrics[
                    "specificity"
                ],
                "roc_auc": threshold_metrics[
                    "roc_auc"
                ],
                "pr_auc": threshold_metrics[
                    "pr_auc"
                ],
            }
        )

    candidates_df = pd.DataFrame(
        candidates
    )

    candidates_df = candidates_df.sort_values(
        by=[
            "f1",
            "pr_auc",
            "specificity",
            "threshold",
        ],
        ascending=[
            False,
            False,
            False,
            True,
        ],
        kind="mergesort",
    ).reset_index(drop=True)

    best = candidates_df.iloc[0]

    selected_weights = {
        "random_forest": float(
            best["random_forest_weight"]
        ),
        "behavioral_risk": float(
            best["behavioral_weight"]
        ),
    }

    selected_threshold = float(
        best["threshold"]
    )

    fusion.set_config(
        weights=selected_weights,
        threshold=selected_threshold,
    )
        # ---------------------------------------------------------
    # FREEZE + SAVE EXACT VALIDATED TRUSTRA ARTIFACT
    # ---------------------------------------------------------
    artifact_path = save_trustra_artifact(
        ARTIFACT_PATH,
        random_forest=rf,
        score_fusion=fusion,
        baselines=baselines,
    )

    print("\n" + "=" * 90)
    print("TRUSTRA ARTIFACT SAVED")
    print("=" * 90)
    print(f"Path: {artifact_path}")
    print(
        f"RF threshold: "
        f"{rf.threshold:.2f}"
    )
    print(
        "Fusion weights: "
        f"{dict(fusion.config.weights)}"
    )
    print(
        f"Fusion threshold: "
        f"{fusion.config.threshold:.2f}"
    )

    print("\n" + "=" * 90)
    print("SELECTED HYBRID CONFIGURATION")
    print("=" * 90)

    print(
        f"Random Forest weight : "
        f"{selected_weights['random_forest']:.2f}"
    )
    print(
        f"Behavioral weight   : "
        f"{selected_weights['behavioral_risk']:.2f}"
    )
    print(
        f"Fusion threshold     : "
        f"{selected_threshold:.2f}"
    )

    selected_validation_scores = (
        fusion.predict_scores(
            validation_scores
        )
    )

    selected_validation_metrics = (
        classification_metrics(
            validation_y,
            selected_validation_scores,
            selected_threshold,
        )
    )

    print_metrics(
        "HYBRID — VALIDATION",
        selected_validation_metrics,
    )

    # ---------------------------------------------------------
    # 5. FREEZE CONFIGURATION → TEST
    # ---------------------------------------------------------
    test_scores = {
        "random_forest": rf_test_scores,
        "behavioral_risk": behavioral_test_scores,
    }

    fused_test_scores = fusion.predict_scores(
        test_scores
    )

    test_metrics = classification_metrics(
        test_y,
        fused_test_scores,
        selected_threshold,
    )

    print_metrics(
        "HYBRID — TEST (SECOND-STAGE OBSERVATION)",
        test_metrics,
    )

    # ---------------------------------------------------------
    # 6. PRINT TOP VALIDATION CANDIDATES
    # ---------------------------------------------------------
    print("\n" + "=" * 90)
    print("TOP VALIDATION CONFIGURATIONS")
    print("=" * 90)

    print(
        candidates_df[
            [
                "random_forest_weight",
                "behavioral_weight",
                "threshold",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "pr_auc",
            ]
        ]
        .head(10)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()