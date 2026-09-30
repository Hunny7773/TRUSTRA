from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass(frozen=True)
class ClassificationMetrics:
    """
    Binary classification evaluation results.

    `scores` are continuous model scores/probabilities, while
    `threshold` determines the final binary classification.
    """

    threshold: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    pr_auc: float
    true_negatives: int
    false_positives: int
    false_negatives: int
    true_positives: int


def _validate_inputs(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and normalize evaluation inputs."""

    true_values = np.asarray(y_true)
    score_values = np.asarray(y_score, dtype=float)

    if true_values.ndim != 1:
        raise ValueError(
            "y_true must be a 1-dimensional array."
        )

    if score_values.ndim != 1:
        raise ValueError(
            "y_score must be a 1-dimensional array."
        )

    if len(true_values) != len(score_values):
        raise ValueError(
            "y_true and y_score must have the same length."
        )

    if len(true_values) == 0:
        raise ValueError(
            "y_true and y_score cannot be empty."
        )

    if not np.isfinite(score_values).all():
        raise ValueError(
            "y_score contains non-finite values."
        )

    unique_labels = set(
        np.unique(true_values).tolist()
    )

    if not unique_labels.issubset({0, 1}):
        raise ValueError(
            "y_true must contain only 0 and 1."
        )

    return (
        true_values.astype(int),
        score_values,
    )


def _validate_threshold(
    threshold: float,
) -> float:
    """Validate a probability/score threshold."""

    try:
        value = float(threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "threshold must be numeric."
        ) from exc

    if not 0.0 <= value <= 1.0:
        raise ValueError(
            "threshold must be between 0 and 1."
        )

    return value


def evaluate_binary_classifier(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
) -> ClassificationMetrics:
    """
    Evaluate a binary classifier.

    Parameters
    ----------
    y_true:
        Ground-truth binary labels.

    y_score:
        Continuous anomaly probability/score for class 1.

    threshold:
        Decision threshold used to convert scores into predictions.

    Returns
    -------
    ClassificationMetrics
        Threshold-dependent and threshold-independent metrics.
    """

    y_true, y_score = _validate_inputs(
        y_true,
        y_score,
    )

    threshold = _validate_threshold(
        threshold
    )

    y_pred = (
        y_score >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    # ROC-AUC and PR-AUC require both target classes.
    if len(np.unique(y_true)) == 2:
        roc_auc = float(
            roc_auc_score(
                y_true,
                y_score,
            )
        )

        pr_auc = float(
            average_precision_score(
                y_true,
                y_score,
            )
        )
    else:
        roc_auc = float("nan")
        pr_auc = float("nan")

    return ClassificationMetrics(
        threshold=threshold,
        accuracy=float(
            accuracy_score(
                y_true,
                y_pred,
            )
        ),
        precision=float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        recall=float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        f1=float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        true_negatives=int(tn),
        false_positives=int(fp),
        false_negatives=int(fn),
        true_positives=int(tp),
    )


def select_threshold_by_f1(
    y_true: np.ndarray,
    y_score: np.ndarray,
    minimum_threshold: float = 0.05,
    maximum_threshold: float = 0.95,
    step: float = 0.01,
) -> float:
    """
    Select a decision threshold using validation-set F1.

    This function is intended for VALIDATION data only.

    The selected threshold must subsequently be frozen before
    evaluating the final TEST set.
    """

    y_true, y_score = _validate_inputs(
        y_true,
        y_score,
    )

    minimum_threshold = _validate_threshold(
        minimum_threshold
    )

    maximum_threshold = _validate_threshold(
        maximum_threshold
    )

    if maximum_threshold <= minimum_threshold:
        raise ValueError(
            "maximum_threshold must be greater than "
            "minimum_threshold."
        )

    if step <= 0:
        raise ValueError(
            "step must be greater than zero."
        )

    thresholds = np.arange(
        minimum_threshold,
        maximum_threshold + (step / 2),
        step,
    )

    best_threshold = minimum_threshold
    best_f1 = -1.0

    for threshold in thresholds:
        y_pred = (
            y_score >= threshold
        ).astype(int)

        current_f1 = f1_score(
            y_true,
            y_pred,
            zero_division=0,
        )

        # Use the first threshold in a tie.
        if current_f1 > best_f1:
            best_f1 = float(current_f1)
            best_threshold = float(threshold)

    return best_threshold