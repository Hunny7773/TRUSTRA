from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd

from src.ml.evaluation import evaluate_binary_classifier


DEFAULT_MIN_THRESHOLD: Final[float] = 0.05
DEFAULT_MAX_THRESHOLD: Final[float] = 0.95
DEFAULT_STEP: Final[float] = 0.05

SUPPORTED_SELECTION_METRICS: Final[frozenset[str]] = frozenset(
    {
        "precision",
        "recall",
        "f1",
        "specificity",
        "accuracy",
    }
)


def _validate_inputs(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Validate and normalize binary labels and probability scores.
    """

    labels = np.asarray(y_true)
    scores = np.asarray(y_score, dtype=float)

    if labels.ndim != 1:
        raise ValueError(
            "y_true must be a 1-dimensional array."
        )

    if scores.ndim != 1:
        raise ValueError(
            "y_score must be a 1-dimensional array."
        )

    if len(labels) != len(scores):
        raise ValueError(
            "y_true and y_score must have the same length."
        )

    if len(labels) == 0:
        raise ValueError(
            "y_true and y_score cannot be empty."
        )

    if not np.isfinite(scores).all():
        raise ValueError(
            "y_score contains non-finite values."
        )

    unique_labels = set(
        np.unique(labels).tolist()
    )

    if not unique_labels.issubset({0, 1}):
        raise ValueError(
            "y_true must contain only 0 and 1."
        )

    if np.any(scores < 0.0) or np.any(scores > 1.0):
        raise ValueError(
            "y_score must contain values between 0 and 1 "
            "for probability threshold analysis."
        )

    return (
        labels.astype(int),
        scores,
    )


def _validate_threshold_range(
    minimum_threshold: float,
    maximum_threshold: float,
    step: float,
) -> tuple[float, float, float]:
    """Validate threshold sweep configuration."""

    try:
        minimum = float(minimum_threshold)
        maximum = float(maximum_threshold)
        increment = float(step)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Threshold values must be numeric."
        ) from exc

    if not np.isfinite(
        [minimum, maximum, increment]
    ).all():
        raise ValueError(
            "Threshold values must be finite."
        )

    if not 0.0 <= minimum <= 1.0:
        raise ValueError(
            "minimum_threshold must be between 0 and 1."
        )

    if not 0.0 <= maximum <= 1.0:
        raise ValueError(
            "maximum_threshold must be between 0 and 1."
        )

    if maximum < minimum:
        raise ValueError(
            "maximum_threshold must be greater than or equal "
            "to minimum_threshold."
        )

    if increment <= 0.0:
        raise ValueError(
            "step must be greater than zero."
        )

    return minimum, maximum, increment


def generate_thresholds(
    minimum_threshold: float = DEFAULT_MIN_THRESHOLD,
    maximum_threshold: float = DEFAULT_MAX_THRESHOLD,
    step: float = DEFAULT_STEP,
) -> np.ndarray:
    """
    Generate a deterministic threshold grid.

    The maximum value is included when it lies on the requested grid.
    Floating-point artifacts are normalized before returning.
    """

    minimum, maximum, increment = _validate_threshold_range(
        minimum_threshold,
        maximum_threshold,
        step,
    )

    if minimum == maximum:
        return np.array(
            [minimum],
            dtype=float,
        )

    thresholds = np.arange(
        minimum,
        maximum + (increment / 2.0),
        increment,
        dtype=float,
    )

    thresholds = np.clip(
        thresholds,
        0.0,
        1.0,
    )

    thresholds = np.round(
        thresholds,
        decimals=10,
    )

    # Protect against any floating-point artifact producing
    # a value outside the requested interval.
    thresholds = thresholds[
        (thresholds >= minimum)
        & (thresholds <= maximum)
    ]

    if len(thresholds) == 0:
        raise RuntimeError(
            "Failed to generate a valid threshold grid."
        )

    return np.unique(
        thresholds
    )


def analyze_thresholds(
    y_true: np.ndarray,
    y_score: np.ndarray,
    minimum_threshold: float = DEFAULT_MIN_THRESHOLD,
    maximum_threshold: float = DEFAULT_MAX_THRESHOLD,
    step: float = DEFAULT_STEP,
) -> pd.DataFrame:
    """
    Evaluate a binary probability classifier across thresholds.

    This function is intended primarily for the validation set.

    Returns one row per threshold with:
        precision
        recall
        f1
        specificity
        accuracy
        predicted anomaly rate
        actual anomaly rate
        confusion-matrix counts
    """

    y_true, y_score = _validate_inputs(
        y_true,
        y_score,
    )

    thresholds = generate_thresholds(
        minimum_threshold=minimum_threshold,
        maximum_threshold=maximum_threshold,
        step=step,
    )

    total_samples = len(y_true)

    rows: list[dict[str, float | int]] = []

    for threshold in thresholds:
        metrics = evaluate_binary_classifier(
            y_true=y_true,
            y_score=y_score,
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

        actual_negatives = (
            metrics.true_negatives
            + metrics.false_positives
        )

        specificity = (
            metrics.true_negatives / actual_negatives
            if actual_negatives > 0
            else 0.0
        )

        rows.append(
            {
                "threshold": float(threshold),
                "precision": metrics.precision,
                "recall": metrics.recall,
                "f1": metrics.f1,
                "specificity": specificity,
                "accuracy": metrics.accuracy,
                "predicted_anomaly_rate": (
                    predicted_anomalies / total_samples
                ),
                "actual_anomaly_rate": (
                    actual_anomalies / total_samples
                ),
                "true_negatives": metrics.true_negatives,
                "false_positives": metrics.false_positives,
                "false_negatives": metrics.false_negatives,
                "true_positives": metrics.true_positives,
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


def select_best_threshold(
    analysis: pd.DataFrame,
    metric: str = "f1",
) -> float:
    """
    Select the threshold with the highest requested metric.

    Supported metrics:
        precision
        recall
        f1
        specificity
        accuracy

    Tie-breaking:
        Lower threshold wins.

    This function should be applied to VALIDATION results.
    The selected threshold should then be frozen before
    evaluating the final TEST set.
    """

    if metric not in SUPPORTED_SELECTION_METRICS:
        raise ValueError(
            "Unsupported threshold-selection metric: "
            f"{metric}. Supported metrics are: "
            + ", ".join(
                sorted(SUPPORTED_SELECTION_METRICS)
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
            "Threshold analysis cannot be empty."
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
            "Threshold analysis is missing required columns: "
            + ", ".join(
                sorted(missing_columns)
            )
        )

    working = analysis[
        ["threshold", metric]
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
            "Threshold analysis contains invalid "
            "threshold or metric values."
        )

    if not np.isfinite(
        working.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Threshold analysis contains non-finite values."
        )

    if (
        (working["threshold"] < 0.0)
        | (working["threshold"] > 1.0)
    ).any():
        raise ValueError(
            "Threshold values must be between 0 and 1."
        )

    ranked = working.sort_values(
        by=[metric, "threshold"],
        ascending=[False, True],
        kind="stable",
    )

    return float(
        ranked.iloc[0]["threshold"]
    )