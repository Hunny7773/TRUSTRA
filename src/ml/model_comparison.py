"""
TRUSTRA model comparison and anomaly complementarity analysis.

This module provides reusable, model-agnostic utilities for comparing
multiple anomaly/classification models on the same evaluation split.

TRUSTRA score convention
------------------------
All input scores are assumed to follow this convention:

    higher score = more anomalous

This convention is especially important because models such as
Isolation Forest expose their native score in the opposite direction.
The Isolation Forest baseline is responsible for converting its native
score into TRUSTRA's common convention before the score reaches this
module.

Design principles
-----------------
1. Model-agnostic:
   No sklearn model classes are required here.

2. Evaluation-only:
   This module does not fit or retrain models.

3. Threshold-transparent:
   Predictions are generated from explicitly supplied frozen thresholds.

4. Ground-truth-aware analysis:
   Detection overlap can distinguish:
       - all flagged events
       - true-positive detections
       - false-positive disagreement
       - anomalies missed by every model

5. Strict validation:
   Invalid dimensions, lengths, values, labels, model names, and
   prediction arrays are rejected early.

6. Deterministic outputs:
   Results preserve supplied model order wherever ordering matters.

Typical workflow
----------------
scores -> build_prediction_set(...) -> compare_predictions(...)

Then:
    summarize_model_errors(...)
    unique_detection_counts(...)
    unique_true_positive_counts(...)
    true_anomaly_detection_distribution(...)
    summarize_true_anomaly_coverage(...)
    pairwise_true_anomaly_overlap(...)
    model_score_correlation(...)
    detection_pattern_counts(...)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd


__all__ = [
    "ModelPredictionSet",
    "validate_binary_labels",
    "validate_binary_predictions",
    "validate_anomaly_scores",
    "predictions_from_scores",
    "build_prediction_set",
    "compare_predictions",
    "detection_overlap",
    "model_score_correlation",
    "unique_detection_counts",
    "unique_true_positive_counts",
    "true_anomaly_detection_distribution",
    "summarize_true_anomaly_coverage",
    "pairwise_true_anomaly_overlap",
    "summarize_model_errors",
    "detection_pattern_counts",
]


@dataclass(frozen=True)
class ModelPredictionSet:
    """
    Validated scores and thresholded predictions for one model.

    Parameters
    ----------
    name:
        Human-readable model identifier.

    scores:
        One-dimensional anomaly scores. Higher means more anomalous.

    predictions:
        One-dimensional binary predictions:
            0 = normal
            1 = anomaly

    threshold:
        Frozen threshold used to generate `predictions`.
    """

    name: str
    scores: np.ndarray
    predictions: np.ndarray
    threshold: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("Model name must be a string.")

        if not self.name.strip():
            raise ValueError("Model name must be non-empty.")

        scores = validate_anomaly_scores(self.scores)
        predictions = validate_binary_predictions(self.predictions)

        if len(scores) != len(predictions):
            raise ValueError(
                "scores and predictions must have the same length."
            )

        if not np.isfinite(self.threshold):
            raise ValueError("threshold must be finite.")

        object.__setattr__(self, "scores", scores)
        object.__setattr__(self, "predictions", predictions)
        object.__setattr__(
            self,
            "threshold",
            float(self.threshold),
        )


def _as_numpy_array(
    values: Sequence[object] | np.ndarray | pd.Series,
    *,
    dtype: type | None = None,
) -> np.ndarray:
    """
    Convert an input sequence/Series/array into a NumPy array.

    This small helper keeps validation behavior consistent throughout
    the module.
    """

    try:
        return np.asarray(values, dtype=dtype)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Input could not be converted to a NumPy array."
        ) from exc


def validate_binary_labels(
    y_true: Sequence[int] | np.ndarray | pd.Series,
) -> np.ndarray:
    """
    Validate binary ground-truth labels.

    Accepted values:
        0 = normal
        1 = anomaly
    """

    labels = _as_numpy_array(
        y_true,
        dtype=int,
    )

    if labels.ndim != 1:
        raise ValueError(
            "y_true must be one-dimensional."
        )

    if len(labels) == 0:
        raise ValueError(
            "y_true must not be empty."
        )

    if not np.isin(
        labels,
        [0, 1],
    ).all():
        raise ValueError(
            "y_true must contain only 0 and 1."
        )

    return labels


def validate_binary_predictions(
    predictions: Sequence[int] | np.ndarray | pd.Series,
) -> np.ndarray:
    """
    Validate binary model predictions.

    Accepted values:
        0 = normal
        1 = anomaly
    """

    values = _as_numpy_array(
        predictions,
        dtype=int,
    )

    if values.ndim != 1:
        raise ValueError(
            "predictions must be one-dimensional."
        )

    if len(values) == 0:
        raise ValueError(
            "predictions must not be empty."
        )

    if not np.isin(
        values,
        [0, 1],
    ).all():
        raise ValueError(
            "predictions must contain only 0 and 1."
        )

    return values


def validate_anomaly_scores(
    scores: Sequence[float] | np.ndarray | pd.Series,
) -> np.ndarray:
    """
    Validate continuous anomaly scores.

    Scores must:
        - be one-dimensional
        - be non-empty
        - contain only finite numeric values
    """

    values = _as_numpy_array(
        scores,
        dtype=float,
    )

    if values.ndim != 1:
        raise ValueError(
            "scores must be one-dimensional."
        )

    if len(values) == 0:
        raise ValueError(
            "scores must not be empty."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            "scores must contain only finite values."
        )

    return values


def predictions_from_scores(
    scores: Sequence[float] | np.ndarray | pd.Series,
    threshold: float,
) -> np.ndarray:
    """
    Convert continuous anomaly scores into binary predictions.

    TRUSTRA convention:

        score >= threshold -> anomaly (1)
        score < threshold  -> normal  (0)
    """

    values = validate_anomaly_scores(scores)

    if not np.isfinite(threshold):
        raise ValueError(
            "threshold must be finite."
        )

    return (
        values >= float(threshold)
    ).astype(int)


def build_prediction_set(
    name: str,
    scores: Sequence[float] | np.ndarray | pd.Series,
    threshold: float,
) -> ModelPredictionSet:
    """
    Build a validated ModelPredictionSet from continuous scores.
    """

    values = validate_anomaly_scores(scores)

    predictions = predictions_from_scores(
        values,
        threshold,
    )

    return ModelPredictionSet(
        name=name,
        scores=values,
        predictions=predictions,
        threshold=float(threshold),
    )


def _validate_model_mapping(
    models: Mapping[str, ModelPredictionSet],
) -> None:
    """Validate a model mapping before multi-model analysis."""

    if not isinstance(models, Mapping):
        raise TypeError(
            "models must be a mapping of model names to ModelPredictionSet."
        )

    if not models:
        raise ValueError(
            "At least one model is required."
        )

    for name, model in models.items():
        if not isinstance(name, str):
            raise TypeError(
                "Model mapping keys must be strings."
            )

        if not name.strip():
            raise ValueError(
                "Model names must be non-empty."
            )

        if not isinstance(
            model,
            ModelPredictionSet,
        ):
            raise TypeError(
                "Every model value must be a ModelPredictionSet."
            )


def _validate_common_model_length(
    models: Mapping[str, ModelPredictionSet],
) -> int:
    """
    Validate that all models contain the same number of observations.

    Returns
    -------
    int
        Common observation count.
    """

    _validate_model_mapping(models)

    lengths = {
        len(model.predictions)
        for model in models.values()
    }

    if len(lengths) != 1:
        raise ValueError(
            "All models must contain the same number of observations."
        )

    return next(iter(lengths))


def compare_predictions(
    models: Mapping[str, ModelPredictionSet],
    y_true: Sequence[int] | np.ndarray | pd.Series,
) -> pd.DataFrame:
    """
    Build a row-level comparison table for multiple models.

    Output columns include, for every model:
        <model>_score
        <model>_prediction

    Additional columns:
        y_true
        models_detecting
        all_models_agree
        correct_detection
        missed_by_all
        false_positive_by_any

    Notes
    -----
    `correct_detection` means the event is a true anomaly and at least
    one model detected it.

    `false_positive_by_any` means the event is normal according to
    ground truth but at least one model flagged it.
    """

    labels = validate_binary_labels(y_true)

    observation_count = (
        _validate_common_model_length(models)
    )

    if observation_count != len(labels):
        raise ValueError(
            "All model predictions must have the same length as y_true."
        )

    result = pd.DataFrame(
        {
            "y_true": labels,
        }
    )

    prediction_columns: list[str] = []

    for name, model in models.items():
        score_column = f"{name}_score"
        prediction_column = f"{name}_prediction"

        if score_column in result.columns:
            raise ValueError(
                f"Duplicate model column name generated: {score_column}"
            )

        result[score_column] = model.scores
        result[prediction_column] = model.predictions

        prediction_columns.append(
            prediction_column
        )

    result["models_detecting"] = (
        result[prediction_columns]
        .sum(axis=1)
        .astype(int)
    )

    result["all_models_agree"] = (
        result[prediction_columns]
        .nunique(axis=1)
        .eq(1)
    )

    result["correct_detection"] = (
        (result["y_true"] == 1)
        & (result["models_detecting"] > 0)
    )

    result["missed_by_all"] = (
        (result["y_true"] == 1)
        & (result["models_detecting"] == 0)
    )

    result["false_positive_by_any"] = (
        (result["y_true"] == 0)
        & (result["models_detecting"] > 0)
    )

    return result


def detection_overlap(
    models: Mapping[str, ModelPredictionSet],
) -> pd.DataFrame:
    """
    Summarize how many total events each model flags.

    Important:
        These counts include both true positives and false positives.

    Use `unique_true_positive_counts()` when the analysis is specifically
    about uniquely detected true anomalies.
    """

    _validate_common_model_length(models)

    rows: list[dict[str, int | float | str]] = []

    for name, model in models.items():
        detections = int(
            model.predictions.sum()
        )

        detection_rate = (
            detections / len(model.predictions)
        )

        rows.append(
            {
                "model": name,
                "detections": detections,
                "detection_rate": float(detection_rate),
            }
        )

    return pd.DataFrame(rows)


def model_score_correlation(
    models: Mapping[str, ModelPredictionSet],
) -> pd.DataFrame:
    """
    Calculate Pearson correlation between continuous model scores.

    Correlation is calculated across the same observations and uses
    continuous scores, not binary predictions.
    """

    _validate_common_model_length(models)

    score_data = {
        name: model.scores
        for name, model in models.items()
    }

    return pd.DataFrame(
        score_data
    ).corr(
        method="pearson"
    )


def unique_detection_counts(
    comparison: pd.DataFrame,
    model_names: Sequence[str],
) -> pd.DataFrame:
    """
    Count events flagged exclusively by each model.

    IMPORTANT:
        This metric does NOT check ground truth.

    Therefore these are "unique detections" / "unique flags",
    not unique true-positive detections.
    """

    if not model_names:
        raise ValueError(
            "model_names must not be empty."
        )

    prediction_columns = [
        f"{name}_prediction"
        for name in model_names
    ]

    for column in prediction_columns:
        if column not in comparison.columns:
            raise ValueError(
                f"Comparison DataFrame is missing column: {column}"
            )

    rows: list[dict[str, int | str]] = []

    for name, column in zip(
        model_names,
        prediction_columns,
    ):
        other_columns = [
            other_column
            for other_column in prediction_columns
            if other_column != column
        ]

        if other_columns:
            mask = (
                (comparison[column] == 1)
                & (
                    comparison[other_columns]
                    .sum(axis=1)
                    .eq(0)
                )
            )
        else:
            mask = (
                comparison[column] == 1
            )

        rows.append(
            {
                "model": name,
                "unique_detections": int(
                    mask.sum()
                ),
            }
        )

    return pd.DataFrame(rows)


def unique_true_positive_counts(
    comparison: pd.DataFrame,
    model_names: Sequence[str],
) -> pd.DataFrame:
    """
    Count true anomalies detected exclusively by each model.

    A unique true-positive detection requires:

        y_true == 1
        current model prediction == 1
        every other model prediction == 0

    This excludes false positives by construction.
    """

    if not model_names:
        raise ValueError(
            "model_names must not be empty."
        )

    labels = validate_binary_labels(
        comparison["y_true"].to_numpy()
    )

    prediction_columns = [
        f"{name}_prediction"
        for name in model_names
    ]

    for column in prediction_columns:
        if column not in comparison.columns:
            raise ValueError(
                f"Comparison DataFrame is missing column: {column}"
            )

    detection_count = (
        comparison[prediction_columns]
        .sum(axis=1)
        .to_numpy()
    )

    anomaly_mask = labels == 1

    rows: list[dict[str, int | str]] = []

    for name, column in zip(
        model_names,
        prediction_columns,
    ):
        unique_tp_mask = (
            anomaly_mask
            & (comparison[column].to_numpy() == 1)
            & (detection_count == 1)
        )

        rows.append(
            {
                "model": name,
                "unique_true_positive_detections": int(
                    unique_tp_mask.sum()
                ),
            }
        )

    return pd.DataFrame(rows)


def true_anomaly_detection_distribution(
    comparison: pd.DataFrame,
    model_names: Sequence[str],
) -> pd.DataFrame:
    """
    Show how many true anomalies were detected by exactly
    0, 1, 2, ..., N models.

    Example:

        models_detecting = 0
        models_detecting = 1
        models_detecting = 2
        models_detecting = 3
    """

    if not model_names:
        raise ValueError(
            "model_names must not be empty."
        )

    prediction_columns = [
        f"{name}_prediction"
        for name in model_names
    ]

    for column in prediction_columns:
        if column not in comparison.columns:
            raise ValueError(
                f"Comparison DataFrame is missing column: {column}"
            )

    labels = validate_binary_labels(
        comparison["y_true"].to_numpy()
    )

    anomaly_comparison = comparison.loc[
        labels == 1
    ].copy()

    total_anomalies = len(
        anomaly_comparison
    )

    model_count = len(model_names)

    counts = (
        anomaly_comparison["models_detecting"]
        .value_counts()
        .reindex(
            range(model_count + 1),
            fill_value=0,
        )
        .sort_index()
    )

    rows: list[dict[str, int | float]] = []

    for number_of_models, count in counts.items():
        proportion = (
            float(count / total_anomalies)
            if total_anomalies
            else 0.0
        )

        rows.append(
            {
                "models_detecting": int(
                    number_of_models
                ),
                "true_anomaly_count": int(count),
                "proportion_of_true_anomalies": proportion,
            }
        )

    return pd.DataFrame(rows)


def summarize_true_anomaly_coverage(
    comparison: pd.DataFrame,
    model_names: Sequence[str],
) -> dict[str, int | float]:
    """
    Summarize true-anomaly coverage of the complete model set.

    Metrics:
        total_true_anomalies
        detected_by_any_model
        detected_by_all_models
        missed_by_all_models
        union_recall

    `union_recall` is:

        anomalies detected by at least one model
        --------------------------------------
             total true anomalies
    """

    if not model_names:
        raise ValueError(
            "model_names must not be empty."
        )

    prediction_columns = [
        f"{name}_prediction"
        for name in model_names
    ]

    for column in prediction_columns:
        if column not in comparison.columns:
            raise ValueError(
                f"Comparison DataFrame is missing column: {column}"
            )

    labels = validate_binary_labels(
        comparison["y_true"].to_numpy()
    )

    anomaly_mask = labels == 1

    detection_count = (
        comparison[prediction_columns]
        .sum(axis=1)
        .to_numpy()
    )

    total_anomalies = int(
        anomaly_mask.sum()
    )

    detected_by_any = int(
        (
            anomaly_mask
            & (detection_count >= 1)
        ).sum()
    )

    detected_by_all = int(
        (
            anomaly_mask
            & (detection_count == len(model_names))
        ).sum()
    )

    missed_by_all = int(
        (
            anomaly_mask
            & (detection_count == 0)
        ).sum()
    )

    union_recall = (
        detected_by_any / total_anomalies
        if total_anomalies
        else 0.0
    )

    return {
        "total_true_anomalies": total_anomalies,
        "detected_by_any_model": detected_by_any,
        "detected_by_all_models": detected_by_all,
        "missed_by_all_models": missed_by_all,
        "union_recall": float(union_recall),
    }


def pairwise_true_anomaly_overlap(
    comparison: pd.DataFrame,
    model_names: Sequence[str],
) -> pd.DataFrame:
    """
    Calculate pairwise overlap between models on TRUE anomalies only.

    For each model pair:

        intersection:
            true anomalies detected by both models

        union:
            true anomalies detected by either model

        Jaccard overlap:
            intersection / union

    Normal events and false-positive-only detections are excluded.
    """

    if len(model_names) < 2:
        raise ValueError(
            "At least two models are required."
        )

    labels = validate_binary_labels(
        comparison["y_true"].to_numpy()
    )

    anomaly_mask = labels == 1

    rows: list[dict[str, int | float | str]] = []

    for model_a, model_b in combinations(
        model_names,
        2,
    ):
        column_a = (
            f"{model_a}_prediction"
        )
        column_b = (
            f"{model_b}_prediction"
        )

        if column_a not in comparison.columns:
            raise ValueError(
                f"Comparison DataFrame is missing column: {column_a}"
            )

        if column_b not in comparison.columns:
            raise ValueError(
                f"Comparison DataFrame is missing column: {column_b}"
            )

        detected_a = (
            anomaly_mask
            & (
                comparison[column_a]
                .to_numpy()
                == 1
            )
        )

        detected_b = (
            anomaly_mask
            & (
                comparison[column_b]
                .to_numpy()
                == 1
            )
        )

        intersection = int(
            (detected_a & detected_b).sum()
        )

        union = int(
            (detected_a | detected_b).sum()
        )

        model_a_tp = int(
            detected_a.sum()
        )

        model_b_tp = int(
            detected_b.sum()
        )

        jaccard = (
            intersection / union
            if union
            else 0.0
        )

        rows.append(
            {
                "model_a": model_a,
                "model_b": model_b,
                "model_a_true_positives": model_a_tp,
                "model_b_true_positives": model_b_tp,
                "shared_true_positive_detections": intersection,
                "union_true_positive_detections": union,
                "jaccard_overlap": float(jaccard),
            }
        )

    return pd.DataFrame(rows)


def summarize_model_errors(
    comparison: pd.DataFrame,
    model_names: Sequence[str],
) -> pd.DataFrame:
    """
    Produce confusion-matrix counts for each model.

    Returned columns:
        true_positives
        false_positives
        false_negatives
        true_negatives
    """

    if not model_names:
        raise ValueError(
            "model_names must not be empty."
        )

    labels = validate_binary_labels(
        comparison["y_true"].to_numpy()
    )

    rows: list[dict[str, int | str]] = []

    for name in model_names:
        column = (
            f"{name}_prediction"
        )

        if column not in comparison.columns:
            raise ValueError(
                f"Comparison DataFrame is missing column: {column}"
            )

        predictions = validate_binary_predictions(
            comparison[column].to_numpy()
        )

        if len(predictions) != len(labels):
            raise ValueError(
                f"{column} must have the same length as y_true."
            )

        true_positives = int(
            (
                (labels == 1)
                & (predictions == 1)
            ).sum()
        )

        true_negatives = int(
            (
                (labels == 0)
                & (predictions == 0)
            ).sum()
        )

        false_positives = int(
            (
                (labels == 0)
                & (predictions == 1)
            ).sum()
        )

        false_negatives = int(
            (
                (labels == 1)
                & (predictions == 0)
            ).sum()
        )

        rows.append(
            {
                "model": name,
                "true_positives": true_positives,
                "false_positives": false_positives,
                "false_negatives": false_negatives,
                "true_negatives": true_negatives,
            }
        )

    return pd.DataFrame(rows)


def detection_pattern_counts(
    comparison: pd.DataFrame,
    model_names: Sequence[str],
) -> pd.DataFrame:
    """
    Count every exact model-detection pattern.

    Example for three models:

        logistic=0, random_forest=1, isolation_forest=0

    This describes flags across ALL events. It does not imply that
    a pattern consists of true anomalies.
    """

    if not model_names:
        raise ValueError(
            "model_names must not be empty."
        )

    prediction_columns = [
        f"{name}_prediction"
        for name in model_names
    ]

    for column in prediction_columns:
        if column not in comparison.columns:
            raise ValueError(
                f"Comparison DataFrame is missing column: {column}"
            )

    pattern_frame = (
        comparison[prediction_columns]
        .copy()
        .astype(int)
    )

    patterns = (
        pattern_frame
        .value_counts()
        .rename("count")
        .reset_index()
    )

    return patterns