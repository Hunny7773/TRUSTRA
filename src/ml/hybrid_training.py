from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)

from src.features.baseline import UserBehaviorBaseline
from src.features.behavioral_features import BehavioralFeatures
from src.ml.model_data import prepare_model_data
from src.ml.random_forest_baseline import RandomForestBaseline
from src.ml.score_fusion import ScoreFusion
from src.models.risk_engine import RiskEngine


@dataclass(frozen=True)
class HybridTrainingResult:
    """
    Immutable result produced by TRUSTRA hybrid training.

    The returned components are already fitted/configured and can
    subsequently be persisted as a TRUSTRA artifact.
    """

    random_forest: RandomForestBaseline
    score_fusion: ScoreFusion
    baselines: Mapping[str, UserBehaviorBaseline]

    validation_f1: float
    validation_precision: float
    validation_recall: float
    validation_roc_auc: float
    validation_pr_auc: float


def _validate_timestamp_column(
    dataframe: pd.DataFrame,
    *,
    dataframe_name: str,
) -> None:
    """Validate that timestamp exists and can be parsed."""

    if "timestamp" not in dataframe.columns:
        raise ValueError(
            f"{dataframe_name} must contain a 'timestamp' column."
        )

    try:
        parsed = pd.to_datetime(
            dataframe["timestamp"],
            errors="raise",
        )
    except Exception as exc:
        raise ValueError(
            f"{dataframe_name} contains invalid timestamps."
        ) from exc

    if parsed.isna().any():
        raise ValueError(
            f"{dataframe_name} contains missing timestamps."
        )


def _validate_binary_target(
    dataframe: pd.DataFrame,
    *,
    dataframe_name: str,
) -> np.ndarray:
    """
    Validate the supervised anomaly label.

    Hybrid training requires both classes because the Random Forest
    must learn a binary classification problem.
    """

    target_column = "is_anomalous"

    if target_column not in dataframe.columns:
        raise ValueError(
            f"{dataframe_name} must contain '{target_column}'."
        )

    if dataframe[target_column].isna().any():
        raise ValueError(
            f"{dataframe_name} contains missing anomaly labels."
        )

    try:
        labels = (
            dataframe[target_column]
            .astype(int)
            .to_numpy()
        )
    except Exception as exc:
        raise ValueError(
            f"{dataframe_name} contains invalid anomaly labels."
        ) from exc

    unique_labels = set(
        np.unique(labels).tolist()
    )

    if not unique_labels.issubset({0, 1}):
        raise ValueError(
            f"{dataframe_name} must contain only labels 0 and 1. "
            f"Found: {sorted(unique_labels)}."
        )

    if unique_labels != {0, 1}:
        raise ValueError(
            f"{dataframe_name} must contain both classes 0 and 1 "
            f"in 'is_anomalous'. "
            f"Found: {sorted(unique_labels)}."
        )

    return labels


def _row_to_features(
    row: pd.Series,
) -> BehavioralFeatures:
    """Convert one processed dataframe row into behavioral features."""

    return BehavioralFeatures(
        failed_login_ratio=float(
            row["failed_login_ratio"]
        ),
        new_device=int(
            row["new_device"]
        ),
        unusual_hour=int(
            row["unusual_hour"]
        ),
        location_anomaly=float(
            row["location_anomaly"]
        ),
        sensitive_resource_access=int(
            row["sensitive_resource_access"]
        ),
        time_since_previous_event=float(
            row["time_since_previous_event"]
        ),
        recent_event_count=int(
            row["recent_event_count"]
        ),
        device_frequency=float(
            row["device_frequency"]
        ),
        location_frequency=float(
            row["location_frequency"]
        ),
    )


def build_training_baselines(
    training: pd.DataFrame,
    *,
    include_event_type_rates: bool = False,
) -> dict[str, UserBehaviorBaseline]:
    """
    Build one behavioral baseline per user from TRAINING data only.

    Only normal training events are allowed to update a baseline.
    """

    if not isinstance(
        training,
        pd.DataFrame,
    ):
        raise TypeError(
            "training must be a pandas DataFrame."
        )

    if training.empty:
        raise ValueError(
            "training cannot be empty."
        )

    # Reuse TRUSTRA's existing model-data validation contract.
    prepare_model_data(training)

    _validate_timestamp_column(
        training,
        dataframe_name="Training data",
    )

    required_behavior_columns = {
        "user_id",
        "device_id",
        "location",
        "failed_login_ratio",
        "new_device",
        "unusual_hour",
        "location_anomaly",
        "sensitive_resource_access",
        "time_since_previous_event",
        "recent_event_count",
        "device_frequency",
        "location_frequency",
    }

    missing = (
        required_behavior_columns
        - set(training.columns)
    )

    if missing:
        raise ValueError(
            "Training data is missing required behavioral columns: "
            + ", ".join(sorted(missing))
        )

    data = training.copy()

    data["timestamp"] = pd.to_datetime(
        data["timestamp"],
        errors="raise",
    )

    data = data.sort_values(
        by="timestamp",
        kind="mergesort",
    )

    baselines: dict[
        str,
        UserBehaviorBaseline,
    ] = {}

    for _, row in data.iterrows():
        user_id = str(
            row["user_id"]
        )

        baseline = baselines.setdefault(
            user_id,
            UserBehaviorBaseline(
                user_id=user_id
            ),
        )

        # Anomalous training events must never define
        # the user's learned normal behavior.
        if int(row["is_anomalous"]) != 0:
            continue

        features = _row_to_features(
            row
        )

        timestamp = pd.Timestamp(
            row["timestamp"]
        )

        baseline.update(
            features,
            device_id=str(
                row["device_id"]
            ),
            location=str(
                row["location"]
            ),
            hour=timestamp.hour,
        )

    if not baselines:
        raise ValueError(
            "No user baselines could be created from training data."
        )

    if include_event_type_rates:
        normal_df = data[data["is_anomalous"].astype(int) == 0]
        for user_id, group in normal_df.groupby("user_id"):
            uid = str(user_id)
            if uid in baselines and len(group) > 0:
                counts = group["event_type"].astype(str).value_counts()
                total = float(len(group))
                baselines[uid].event_type_rates = {
                    str(k): float(v) / total for k, v in counts.items()
                }

    return baselines


def calculate_behavioral_scores(
    dataframe: pd.DataFrame,
    baselines: Mapping[
        str,
        UserBehaviorBaseline,
    ],
) -> np.ndarray:
    """
    Calculate behavioral TRUSTRA scores using frozen baselines.

    Baselines are never updated while scoring validation data.
    """

    if not isinstance(
        dataframe,
        pd.DataFrame,
    ):
        raise TypeError(
            "dataframe must be a pandas DataFrame."
        )

    if dataframe.empty:
        raise ValueError(
            "dataframe cannot be empty."
        )

    if not baselines:
        raise ValueError(
            "At least one user baseline is required."
        )

    prepare_model_data(dataframe)

    _validate_timestamp_column(
        dataframe,
        dataframe_name="Scoring data",
    )

    required_columns = {
        "user_id",
        "device_id",
        "location",
        "failed_login_ratio",
        "new_device",
        "unusual_hour",
        "location_anomaly",
        "sensitive_resource_access",
        "time_since_previous_event",
        "recent_event_count",
        "device_frequency",
        "location_frequency",
    }

    missing = (
        required_columns
        - set(dataframe.columns)
    )

    if missing:
        raise ValueError(
            "Scoring data is missing required behavioral columns: "
            + ", ".join(sorted(missing))
        )

    risk_engine = RiskEngine()

    data = dataframe.copy()

    data["timestamp"] = pd.to_datetime(
        data["timestamp"],
        errors="raise",
    )

    scores: list[float] = []

    for _, row in data.iterrows():
        user_id = str(
            row["user_id"]
        )

        if user_id not in baselines:
            raise RuntimeError(
                f"No training baseline exists for user '{user_id}'."
            )

        baseline = baselines[user_id]

        features = _row_to_features(
            row
        )

        timestamp = pd.Timestamp(
            row["timestamp"]
        )

        deviation = baseline.deviation_score(
            features,
            device_id=str(
                row["device_id"]
            ),
            location=str(
                row["location"]
            ),
            hour=timestamp.hour,
        )

        assessment = risk_engine.assess(
            features,
            deviation_score=deviation,
        )

        score = float(
            assessment.score
        )

        if not 0.0 <= score <= 1.0:
            raise RuntimeError(
                "Behavioral RiskEngine produced "
                "an invalid score outside [0, 1]."
            )

        scores.append(score)

    result = np.asarray(
        scores,
        dtype=float,
    )

    if not np.isfinite(result).all():
        raise RuntimeError(
            "Behavioral scoring produced non-finite values."
        )

    return result


def _classification_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Calculate threshold-dependent validation metrics."""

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
        if (tp + fp) > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    f1 = (
        2.0 * precision * recall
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
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "tp": float(tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
    }


def _select_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
) -> dict[str, float]:
    """
    Select the operating threshold on validation data only.

    Primary objective:
        F1

    Tie-breakers:
        PR-AUC is handled at fusion-candidate level.
        Lower threshold wins when F1 is tied.
    """

    thresholds = np.arange(
        0.05,
        0.95 + 0.005,
        0.01,
    )

    best: dict[str, float] | None = None

    for threshold in thresholds:
        current = _classification_metrics(
            y_true,
            scores,
            float(round(threshold, 2)),
        )

        if best is None:
            best = current
            continue

        if current["f1"] > best["f1"]:
            best = current
            continue

        if (
            np.isclose(
                current["f1"],
                best["f1"],
            )
            and current["threshold"]
            < best["threshold"]
        ):
            best = current

    if best is None:
        raise RuntimeError(
            "Unable to select a validation threshold."
        )

    return best


def _ranking_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
) -> tuple[float, float]:
    """Calculate validation ROC-AUC and PR-AUC."""

    if len(y_true) != len(scores):
        raise ValueError(
            "y_true and scores must have the same length."
        )

    if set(
        np.unique(y_true).tolist()
    ) != {0, 1}:
        raise ValueError(
            "AUC calculation requires both classes."
        )

    if not np.isfinite(scores).all():
        raise ValueError(
            "Scores must contain only finite values."
        )

    roc_auc = float(
        roc_auc_score(
            y_true,
            scores,
        )
    )

    pr_auc = float(
        average_precision_score(
            y_true,
            scores,
        )
    )

    return roc_auc, pr_auc


def train_hybrid_model(
    training_dataframe: pd.DataFrame,
    validation_dataframe: pd.DataFrame,
    *,
    weight_step: float = 0.05,
) -> HybridTrainingResult:
    """
    Train and configure the TRUSTRA hybrid model.

    TRAINING is used for:
        - Random Forest fitting
        - user behavioral baseline construction

    VALIDATION is used for:
        - Random Forest threshold selection
        - score normalization
        - fusion-weight selection
        - fusion-threshold selection

    TEST data is intentionally not accepted.

    This prevents test labels from influencing model or
    configuration selection.
    """

    if not isinstance(
        training_dataframe,
        pd.DataFrame,
    ):
        raise TypeError(
            "training_dataframe must be a pandas DataFrame."
        )

    if not isinstance(
        validation_dataframe,
        pd.DataFrame,
    ):
        raise TypeError(
            "validation_dataframe must be a pandas DataFrame."
        )

    if training_dataframe.empty:
        raise ValueError(
            "Training dataframe cannot be empty."
        )

    if validation_dataframe.empty:
        raise ValueError(
            "Validation dataframe cannot be empty."
        )

    if not (
        0.0 < weight_step <= 1.0
    ):
        raise ValueError(
            "weight_step must be in (0, 1]."
        )

    # ---------------------------------------------------------
    # 1. Validate the existing TRUSTRA model-data contract
    # ---------------------------------------------------------
    prepare_model_data(
        training_dataframe
    )

    prepare_model_data(
        validation_dataframe
    )

    _validate_timestamp_column(
        training_dataframe,
        dataframe_name="Training data",
    )

    _validate_timestamp_column(
        validation_dataframe,
        dataframe_name="Validation data",
    )

    _validate_binary_target(
        training_dataframe,
        dataframe_name="Training data",
    )

    validation_y = _validate_binary_target(
        validation_dataframe,
        dataframe_name="Validation data",
    )

    # ---------------------------------------------------------
    # 2. Train Random Forest on TRAIN only
    # ---------------------------------------------------------
    random_forest = RandomForestBaseline(
        n_estimators=400,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )

    random_forest.fit(
        training_dataframe
    )

    # Validation-only operating threshold.
    random_forest.select_validation_threshold(
        validation_dataframe,
        metric="f1",
    )

    rf_validation_scores = (
        random_forest.predict_scores(
            validation_dataframe
        )
    )

    # ---------------------------------------------------------
    # 3. Build frozen behavioral baselines from TRAIN only
    # ---------------------------------------------------------
    baselines = build_training_baselines(
        training_dataframe
    )

    behavioral_validation_scores = (
        calculate_behavioral_scores(
            validation_dataframe,
            baselines,
        )
    )

    # ---------------------------------------------------------
    # 4. Fit score normalizers on VALIDATION only
    # ---------------------------------------------------------
    fusion = ScoreFusion(
        model_names=[
            "random_forest",
            "behavioral_risk",
        ]
    )

    validation_scores = {
        "random_forest": rf_validation_scores,
        "behavioral_risk": behavioral_validation_scores,
    }

    fusion.fit_normalizers(
        validation_scores
    )

    # ---------------------------------------------------------
    # 5. Search fusion weights on VALIDATION only
    # ---------------------------------------------------------
    candidates: list[dict[str, float]] = []

    behavioral_weights = np.arange(
        0.0,
        1.0 + weight_step / 2.0,
        weight_step,
    )

    for behavioral_weight in behavioral_weights:
        behavioral_weight = float(
            round(
                behavioral_weight,
                4,
            )
        )

        rf_weight = float(
            round(
                1.0 - behavioral_weight,
                4,
            )
        )

        weights = {
            "random_forest": rf_weight,
            "behavioral_risk": behavioral_weight,
        }

        fused_validation_scores = fusion.fuse(
            validation_scores,
            weights=weights,
        )

        threshold_metrics = _select_threshold(
            validation_y,
            fused_validation_scores,
        )

        roc_auc, pr_auc = _ranking_metrics(
            validation_y,
            fused_validation_scores,
        )

        candidates.append(
            {
                "random_forest_weight": rf_weight,
                "behavioral_weight": behavioral_weight,
                "threshold": threshold_metrics[
                    "threshold"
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
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
            }
        )

    if not candidates:
        raise RuntimeError(
            "No valid hybrid fusion candidates were generated."
        )

    # Validation selection policy:
    #   1. highest F1
    #   2. highest PR-AUC
    #   3. highest specificity
    #   4. lowest threshold
    #
    # This is configuration selection on VALIDATION only.
    candidates.sort(
        key=lambda candidate: (
            -candidate["f1"],
            -candidate["pr_auc"],
            -candidate["specificity"],
            candidate["threshold"],
        )
    )

    selected = candidates[0]

    selected_weights = {
        "random_forest": selected[
            "random_forest_weight"
        ],
        "behavioral_risk": selected[
            "behavioral_weight"
        ],
    }

    selected_threshold = float(
        selected["threshold"]
    )

    # ---------------------------------------------------------
    # 6. Freeze selected configuration
    # ---------------------------------------------------------
    fusion.set_config(
        weights=selected_weights,
        threshold=selected_threshold,
    )

    return HybridTrainingResult(
        random_forest=random_forest,
        score_fusion=fusion,
        baselines=baselines,
        validation_f1=float(
            selected["f1"]
        ),
        validation_precision=float(
            selected["precision"]
        ),
        validation_recall=float(
            selected["recall"]
        ),
        validation_roc_auc=float(
            selected["roc_auc"]
        ),
        validation_pr_auc=float(
            selected["pr_auc"]
        ),
    )