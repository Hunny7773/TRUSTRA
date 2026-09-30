from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


SelectionMetric = Literal[
    "precision",
    "recall",
    "f1",
    "specificity",
    "accuracy",
]


SUPPORTED_SELECTION_METRICS: frozenset[str] = frozenset(
    {
        "precision",
        "recall",
        "f1",
        "specificity",
        "accuracy",
    }
)


@dataclass(frozen=True)
class AnomalyMetrics:
    """
    Evaluation results for continuous anomaly scores.

    Score convention:
        Higher score = more anomalous.

    The threshold is expressed in the model's native anomaly-score
    space and is therefore not assumed to represent a probability.
    """

    threshold: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    specificity: float
    roc_auc: float
    pr_auc: float
    true_negatives: int
    false_positives: int
    false_negatives: int
    true_positives: int


def _validate_labels_and_scores(
    y_true: np.ndarray,
    anomaly_scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Validate and normalize anomaly-detection evaluation inputs.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Integer binary labels and finite floating-point scores.
    """

    labels = np.asarray(y_true)
    scores = np.asarray(
        anomaly_scores,
        dtype=np.float64,
    )

    if labels.ndim != 1:
        raise ValueError(
            "y_true must be a 1-dimensional array."
        )

    if scores.ndim != 1:
        raise ValueError(
            "anomaly_scores must be a 1-dimensional array."
        )

    if labels.size == 0 or scores.size == 0:
        raise ValueError(
            "y_true and anomaly_scores cannot be empty."
        )

    if labels.size != scores.size:
        raise ValueError(
            "y_true and anomaly_scores must have the same length."
        )

    if not np.isfinite(scores).all():
        raise ValueError(
            "anomaly_scores contains non-finite values."
        )

    unique_labels = np.unique(labels)

    if not set(unique_labels.tolist()).issubset(
        {0, 1}
    ):
        raise ValueError(
            "y_true must contain only 0 and 1."
        )

    normalized_labels = labels.astype(
        np.int8,
        copy=False,
    )

    return normalized_labels, scores


def _validate_threshold(
    threshold: float,
) -> float:
    """Validate a native anomaly-score threshold."""

    try:
        value = float(threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "threshold must be numeric."
        ) from exc

    if not np.isfinite(value):
        raise ValueError(
            "threshold must be finite."
        )

    return value


def evaluate_anomaly_scores(
    y_true: np.ndarray,
    anomaly_scores: np.ndarray,
    threshold: float,
) -> AnomalyMetrics:
    """
    Evaluate continuous anomaly scores.

    Any sample satisfying:

        anomaly_score >= threshold

    is classified as anomalous.

    Parameters
    ----------
    y_true:
        Ground-truth binary anomaly labels.

    anomaly_scores:
        Continuous scores where larger values represent greater
        anomaly likelihood.

    threshold:
        Decision boundary in the model's native score space.

    Returns
    -------
    AnomalyMetrics
        Complete threshold-dependent and threshold-independent metrics.
    """

    labels, scores = _validate_labels_and_scores(
        y_true,
        anomaly_scores,
    )

    threshold_value = _validate_threshold(
        threshold
    )

    predictions = (
        scores >= threshold_value
    ).astype(
        np.int8
    )

    true_negatives, false_positives, false_negatives, true_positives = (
        confusion_matrix(
            labels,
            predictions,
            labels=[0, 1],
        ).ravel()
    )

    negative_samples = (
        true_negatives
        + false_positives
    )

    specificity = (
        true_negatives / negative_samples
        if negative_samples > 0
        else 0.0
    )

    if np.unique(labels).size == 2:
        roc_auc = float(
            roc_auc_score(
                labels,
                scores,
            )
        )

        pr_auc = float(
            average_precision_score(
                labels,
                scores,
            )
        )
    else:
        roc_auc = float("nan")
        pr_auc = float("nan")

    return AnomalyMetrics(
        threshold=threshold_value,
        accuracy=float(
            accuracy_score(
                labels,
                predictions,
            )
        ),
        precision=float(
            precision_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),
        recall=float(
            recall_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),
        f1=float(
            f1_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),
        specificity=float(
            specificity
        ),
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        true_negatives=int(
            true_negatives
        ),
        false_positives=int(
            false_positives
        ),
        false_negatives=int(
            false_negatives
        ),
        true_positives=int(
            true_positives
        ),
    )


def generate_score_thresholds(
    anomaly_scores: np.ndarray,
) -> np.ndarray:
    """
    Generate all meaningful native-score decision thresholds.

    Each unique observed score is a valid threshold candidate because
    changing the threshold at an observed score can change the predicted
    class for at least one observation.

    One additional threshold just above the maximum score represents the
    operating point where no sample is classified as anomalous.

    Returns
    -------
    np.ndarray
        Strictly increasing finite thresholds.
    """

    scores = np.asarray(
        anomaly_scores,
        dtype=np.float64,
    )

    if scores.ndim != 1:
        raise ValueError(
            "anomaly_scores must be a 1-dimensional array."
        )

    if scores.size == 0:
        raise ValueError(
            "anomaly_scores cannot be empty."
        )

    if not np.isfinite(scores).all():
        raise ValueError(
            "anomaly_scores contains non-finite values."
        )

    unique_scores = np.unique(
        scores
    )

    maximum_score = float(
        unique_scores[-1]
    )

    # Use a scale-aware margin while ensuring the value remains
    # strictly larger than the maximum observed score.
    margin = max(
        np.finfo(np.float64).eps
        * max(
            1.0,
            abs(maximum_score),
        ),
        1e-12,
    )

    upper_threshold = (
        maximum_score + margin
    )

    thresholds = np.concatenate(
        (
            unique_scores,
            np.array(
                [upper_threshold],
                dtype=np.float64,
            ),
        )
    )

    thresholds = np.unique(
        thresholds
    )

    if thresholds.size == 0:
        raise RuntimeError(
            "Failed to generate anomaly-score thresholds."
        )

    return thresholds


def analyze_anomaly_thresholds(
    y_true: np.ndarray,
    anomaly_scores: np.ndarray,
) -> pd.DataFrame:
    """
    Evaluate an anomaly detector over all meaningful score thresholds.

    This function is intended for validation-set operating-point
    analysis. Ground-truth labels are used for evaluation only.

    Returns
    -------
    pandas.DataFrame
        One row per threshold containing classification metrics
        and confusion-matrix counts.
    """

    labels, scores = _validate_labels_and_scores(
        y_true,
        anomaly_scores,
    )

    thresholds = generate_score_thresholds(
        scores
    )

    total_samples = len(labels)

    rows: list[dict[str, float | int]] = []

    for threshold in thresholds:
        metrics = evaluate_anomaly_scores(
            y_true=labels,
            anomaly_scores=scores,
            threshold=float(threshold),
        )

        predicted_anomalies = (
            metrics.false_positives
            + metrics.true_positives
        )

        actual_anomalies = (
            metrics.false_negatives
            + metrics.true_positives
        )

        rows.append(
            {
                "threshold": metrics.threshold,
                "precision": metrics.precision,
                "recall": metrics.recall,
                "f1": metrics.f1,
                "specificity": metrics.specificity,
                "accuracy": metrics.accuracy,
                "predicted_anomaly_rate": (
                    predicted_anomalies
                    / total_samples
                ),
                "actual_anomaly_rate": (
                    actual_anomalies
                    / total_samples
                ),
                "true_negatives": (
                    metrics.true_negatives
                ),
                "false_positives": (
                    metrics.false_positives
                ),
                "false_negatives": (
                    metrics.false_negatives
                ),
                "true_positives": (
                    metrics.true_positives
                ),
            }
        )

    return pd.DataFrame(
        rows,
        columns=[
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
        ],
    )


def select_best_anomaly_threshold(
    analysis: pd.DataFrame,
    metric: SelectionMetric = "f1",
) -> float:
    """
    Select the best anomaly-score threshold from threshold analysis.

    Supported metrics:
        precision
        recall
        f1
        specificity
        accuracy

    Selection rule:
        maximize the requested metric.

    Tie-breaking rule:
        choose the lower threshold.

    Recommended usage:
        Use validation data for selecting the threshold, then freeze
        that threshold before evaluating the final test set.
    """

    if metric not in SUPPORTED_SELECTION_METRICS:
        raise ValueError(
            "Unsupported anomaly threshold-selection metric: "
            f"{metric}. Supported metrics: "
            + ", ".join(
                sorted(
                    SUPPORTED_SELECTION_METRICS
                )
            )
        )

    if not isinstance(
        analysis,
        pd.DataFrame,
    ):
        raise TypeError(
            "analysis must be a pandas DataFrame."
        )

    if analysis.empty:
        raise ValueError(
            "Anomaly threshold analysis cannot be empty."
        )

    required_columns = {
        "threshold",
        metric,
    }

    missing_columns = (
        required_columns
        - set(analysis.columns)
    )

    if missing_columns:
        raise ValueError(
            "Anomaly threshold analysis is missing required "
            "columns: "
            + ", ".join(
                sorted(missing_columns)
            )
        )

    working = analysis[
        [
            "threshold",
            metric,
        ]
    ].copy()

    working["threshold"] = pd.to_numeric(
        working["threshold"],
        errors="coerce",
    )

    working[metric] = pd.to_numeric(
        working[metric],
        errors="coerce",
    )

    if working.isna().any().any():
        raise ValueError(
            "Anomaly threshold analysis contains invalid values."
        )

    numeric_values = working.to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(
        numeric_values
    ).all():
        raise ValueError(
            "Anomaly threshold analysis contains non-finite values."
        )

    ranked = working.sort_values(
        by=[
            metric,
            "threshold",
        ],
        ascending=[
            False,
            True,
        ],
        kind="stable",
    )

    return float(
        ranked.iloc[0]["threshold"]
    )