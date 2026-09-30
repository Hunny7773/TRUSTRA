"""
TRUSTRA score normalization and weighted anomaly-score fusion.

Purpose
-------
Combine anomaly scores produced by multiple TRUSTRA models whose
raw score spaces are not directly comparable.

Current models:
    - Logistic Regression
    - Random Forest
    - Isolation Forest

TRUSTRA score convention
------------------------
Every input score must follow:

    higher score = more anomalous

Isolation Forest must therefore expose its TRUSTRA-compatible score
before reaching this module.

Normalization strategy
-----------------------
Each model gets an independent empirical percentile normalizer.

For each model:

    raw score
        ↓
    reference distribution fitted on VALIDATION
        ↓
    percentile score in [0, 1]

Interpretation:

    0.00 → relatively low anomaly score
    1.00 → relatively high anomaly score

The reference distribution is fitted once and then reused for
subsequent data, including TEST.

Fusion strategy
---------------
Given normalized model scores s1, s2, ..., sn and weights w1, w2, ..., wn:

    fused_score = Σ wi * si

Constraints:

    wi >= 0
    Σ wi = 1

The fusion threshold is applied after normalization/fusion:

    fused_score >= threshold → anomaly
    fused_score < threshold  → normal

Leakage protection
------------------
This module does not fit ML models.

The intended experiment is:

    TRAIN
        ↓
    train individual models
        ↓
    VALIDATION
        ↓
    fit score normalizers
    choose fusion weights
    choose fusion threshold
        ↓
    FREEZE normalizers + weights + threshold
        ↓
    TEST

Never fit a normalizer using TEST scores and never select fusion
weights/thresholds using TEST labels.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


__all__ = [
    "EmpiricalPercentileNormalizer",
    "ScoreFusionConfig",
    "ScoreFusion",
    "validate_score_mapping",
    "validate_weights",
    "normalize_scores",
    "weighted_fusion",
    "predictions_from_fused_scores",
]


def _to_1d_float_array(
    values: Sequence[float] | np.ndarray,
    *,
    field_name: str,
) -> np.ndarray:
    """Convert input values into a validated 1D finite float array."""

    try:
        array = np.asarray(
            values,
            dtype=float,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{field_name} must contain numeric values."
        ) from exc

    if array.ndim != 1:
        raise ValueError(
            f"{field_name} must be one-dimensional."
        )

    if len(array) == 0:
        raise ValueError(
            f"{field_name} must not be empty."
        )

    if not np.isfinite(array).all():
        raise ValueError(
            f"{field_name} must contain only finite values."
        )

    return array


def validate_score_mapping(
    scores: Mapping[str, Sequence[float] | np.ndarray],
) -> dict[str, np.ndarray]:
    """
    Validate a mapping of model names to score arrays.

    Requirements
    ------------
    - mapping must not be empty
    - model names must be non-empty strings
    - every score array must be 1D, non-empty, and finite
    - every model must contain the same number of observations
    """

    if not isinstance(
        scores,
        Mapping,
    ):
        raise TypeError(
            "scores must be a mapping of model names to score arrays."
        )

    if not scores:
        raise ValueError(
            "At least one model score array is required."
        )

    validated: dict[str, np.ndarray] = {}

    expected_length: int | None = None

    for name, values in scores.items():
        if not isinstance(
            name,
            str,
        ):
            raise TypeError(
                "Model score mapping keys must be strings."
            )

        if not name.strip():
            raise ValueError(
                "Model names must be non-empty."
            )

        array = _to_1d_float_array(
            values,
            field_name=f"{name} scores",
        )

        if expected_length is None:
            expected_length = len(array)
        elif len(array) != expected_length:
            raise ValueError(
                "All model score arrays must have the same length."
            )

        validated[name] = array

    return validated


def validate_weights(
    weights: Mapping[str, float],
    model_names: Sequence[str],
    *,
    tolerance: float = 1e-8,
) -> dict[str, float]:
    """
    Validate fusion weights.

    Requirements
    ------------
    - all requested model names must have exactly one weight
    - weights must be finite
    - weights must be non-negative
    - weights must sum to 1 within tolerance
    """

    if not isinstance(
        weights,
        Mapping,
    ):
        raise TypeError(
            "weights must be a mapping of model names to numeric weights."
        )

    names = list(model_names)

    if not names:
        raise ValueError(
            "At least one model name is required."
        )

    if len(set(names)) != len(names):
        raise ValueError(
            "model_names must not contain duplicates."
        )

    if set(weights) != set(names):
        raise ValueError(
            "weights must contain exactly the same model names as model_names."
        )

    validated: dict[str, float] = {}

    for name in names:
        try:
            value = float(weights[name])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Weight for model '{name}' must be numeric."
            ) from exc

        if not np.isfinite(value):
            raise ValueError(
                f"Weight for model '{name}' must be finite."
            )

        if value < 0:
            raise ValueError(
                f"Weight for model '{name}' must be non-negative."
            )

        validated[name] = value

    total = float(
        sum(validated.values())
    )

    if not np.isclose(
        total,
        1.0,
        atol=tolerance,
        rtol=0.0,
    ):
        raise ValueError(
            f"Fusion weights must sum to 1.0; received {total:.12f}."
        )

    return validated


class EmpiricalPercentileNormalizer:
    """
    Fit an empirical percentile mapping for one model's score space.

    The fitted reference distribution is immutable from the user's
    perspective after fitting and can be reused for VALIDATION/TEST
    transformation.

    Example
    -------
    normalizer = EmpiricalPercentileNormalizer()
    normalizer.fit(validation_scores)

    validation_percentiles = normalizer.transform(validation_scores)
    test_percentiles = normalizer.transform(test_scores)
    """

    def __init__(self) -> None:
        self._reference_scores: np.ndarray | None = None
        self._sorted_reference_scores: np.ndarray | None = None

    @property
    def is_fitted(self) -> bool:
        """Return whether the normalizer has been fitted."""

        return (
            self._sorted_reference_scores
            is not None
        )

    @property
    def reference_count(self) -> int:
        """Return the number of reference observations."""

        if self._sorted_reference_scores is None:
            return 0

        return len(
            self._sorted_reference_scores
        )

    def fit(
        self,
        reference_scores: Sequence[float] | np.ndarray,
    ) -> EmpiricalPercentileNormalizer:
        """
        Fit the percentile normalizer on a reference distribution.

        In TRUSTRA, this should be the VALIDATION score distribution
        when preparing the ensemble experiment.
        """

        values = _to_1d_float_array(
            reference_scores,
            field_name="reference_scores",
        )

        # Copy so later mutation of the caller's array cannot alter
        # the fitted normalization reference.
        self._reference_scores = values.copy()

        self._sorted_reference_scores = np.sort(
            values.copy()
        )

        return self

    def _check_fitted(self) -> np.ndarray:
        """Return fitted sorted reference scores or raise."""

        if self._sorted_reference_scores is None:
            raise RuntimeError(
                "EmpiricalPercentileNormalizer is not fitted. "
                "Call fit() before transform()."
            )

        return self._sorted_reference_scores

    def transform(
        self,
        scores: Sequence[float] | np.ndarray,
    ) -> np.ndarray:
        """
        Transform scores into empirical percentile space [0, 1].

        For each score x:

            percentile =
                number of reference scores <= x
                --------------------------------
                number of reference scores

        This makes the mapping monotonic while preserving the model's
        relative ordering.

        Values below the reference minimum map near 0.
        Values at or above the reference maximum can map to 1.
        """

        reference = self._check_fitted()

        values = _to_1d_float_array(
            scores,
            field_name="scores",
        )

        right_indices = np.searchsorted(
            reference,
            values,
            side="right",
        )

        percentiles = (
            right_indices
            / len(reference)
        )

        return np.clip(
            percentiles.astype(float),
            0.0,
            1.0,
        )

    def fit_transform(
        self,
        reference_scores: Sequence[float] | np.ndarray,
    ) -> np.ndarray:
        """Fit on the reference scores and transform them."""

        self.fit(
            reference_scores
        )

        return self.transform(
            reference_scores
        )


def normalize_scores(
    scores: Mapping[str, Sequence[float] | np.ndarray],
    *,
    normalizers: Mapping[
        str,
        EmpiricalPercentileNormalizer,
    ] | None = None,
) -> dict[str, np.ndarray]:
    """
    Normalize multiple model score arrays into percentile space.

    Parameters
    ----------
    scores:
        Model scores to transform.

    normalizers:
        Already-fitted normalizers.

    Notes
    -----
    When `normalizers` is omitted, each normalizer is fitted on the
    supplied scores.

    In the real TRUSTRA experiment, this convenience behavior should
    be used ONLY when the supplied scores are the VALIDATION scores.
    """

    validated_scores = validate_score_mapping(
        scores
    )

    if normalizers is None:
        normalizers = {
            name: EmpiricalPercentileNormalizer()
            .fit(values)
            for name, values in validated_scores.items()
        }
    else:
        if set(normalizers) != set(
            validated_scores
        ):
            raise ValueError(
                "normalizers must contain exactly the same model names "
                "as scores."
            )

        for name, normalizer in normalizers.items():
            if not isinstance(
                normalizer,
                EmpiricalPercentileNormalizer,
            ):
                raise TypeError(
                    f"Normalizer for model '{name}' has invalid type."
                )

    normalized: dict[str, np.ndarray] = {}

    for name, values in validated_scores.items():
        normalized[name] = normalizers[
            name
        ].transform(
            values
        )

    return normalized


def weighted_fusion(
    normalized_scores: Mapping[
        str,
        Sequence[float] | np.ndarray,
    ],
    weights: Mapping[str, float],
) -> np.ndarray:
    """
    Compute a weighted anomaly score from normalized model scores.

    Every input score should already be in [0, 1].

    Result:

        fused_score = Σ(weight_i * normalized_score_i)

    With valid non-negative weights summing to 1, the fused score
    also remains in [0, 1].
    """

    scores = validate_score_mapping(
        normalized_scores
    )

    model_names = list(
        scores.keys()
    )

    validated_weights = validate_weights(
        weights,
        model_names,
    )

    fused = np.zeros(
        len(
            next(iter(scores.values()))
        ),
        dtype=float,
    )

    for name in model_names:
        values = scores[name]

        if (
            values.min() < 0.0
            or values.max() > 1.0
        ):
            raise ValueError(
                f"Normalized scores for '{name}' must be within [0, 1]."
            )

        fused += (
            validated_weights[name]
            * values
        )

    return np.clip(
        fused,
        0.0,
        1.0,
    )


def predictions_from_fused_scores(
    fused_scores: Sequence[float] | np.ndarray,
    threshold: float,
) -> np.ndarray:
    """
    Convert fused anomaly scores into binary predictions.

    Convention:

        fused_score >= threshold -> anomaly (1)
        fused_score < threshold  -> normal  (0)
    """

    scores = _to_1d_float_array(
        fused_scores,
        field_name="fused_scores",
    )

    try:
        threshold_value = float(
            threshold
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "threshold must be numeric."
        ) from exc

    if not np.isfinite(
        threshold_value
    ):
        raise ValueError(
            "threshold must be finite."
        )

    if not (
        0.0
        <= threshold_value
        <= 1.0
    ):
        raise ValueError(
            "Fused-score threshold must be within [0, 1]."
        )

    return (
        scores >= threshold_value
    ).astype(int)


@dataclass(frozen=True)
class ScoreFusionConfig:
    """
    Immutable configuration for a TRUSTRA score-fusion experiment.

    Parameters
    ----------
    weights:
        Model weights summing to 1.

    threshold:
        Final fused-score threshold in [0, 1].
    """

    weights: Mapping[str, float]
    threshold: float

    def __post_init__(self) -> None:
        model_names = list(
            self.weights.keys()
        )

        validated_weights = validate_weights(
            self.weights,
            model_names,
        )

        try:
            threshold = float(
                self.threshold
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "threshold must be numeric."
            ) from exc

        if not np.isfinite(
            threshold
        ):
            raise ValueError(
                "threshold must be finite."
            )

        if not (
            0.0
            <= threshold
            <= 1.0
        ):
            raise ValueError(
                "threshold must be within [0, 1]."
            )

        object.__setattr__(
            self,
            "weights",
            validated_weights,
        )

        object.__setattr__(
            self,
            "threshold",
            threshold,
        )


class ScoreFusion:
    """
    Stateful score-fusion engine.

    Workflow
    --------
        fusion = ScoreFusion(
            model_names=["logistic", "random_forest", "isolation_forest"]
        )

        fusion.fit_normalizers(validation_scores)

        validation_normalized = fusion.transform(
            validation_scores
        )

        validation_fused = fusion.fuse(
            validation_scores,
            weights,
        )

        fusion.set_config(
            weights=weights,
            threshold=threshold,
        )

        test_fused = fusion.predict_scores(
            test_scores
        )

        test_predictions = fusion.predict(
            test_scores
        )

    The normalizers are fitted only once on the reference data.
    """

    def __init__(
        self,
        model_names: Sequence[str],
    ) -> None:
        names = list(
            model_names
        )

        if not names:
            raise ValueError(
                "At least one model name is required."
            )

        if any(
            not isinstance(name, str)
            for name in names
        ):
            raise TypeError(
                "All model names must be strings."
            )

        if any(
            not name.strip()
            for name in names
        ):
            raise ValueError(
                "Model names must be non-empty."
            )

        if len(set(names)) != len(names):
            raise ValueError(
                "Model names must be unique."
            )

        self._model_names = tuple(
            names
        )

        self._normalizers: dict[
            str,
            EmpiricalPercentileNormalizer,
        ] | None = None

        self._config: ScoreFusionConfig | None = None

    @property
    def model_names(self) -> tuple[str, ...]:
        """Return the configured model names."""

        return self._model_names

    @property
    def is_fitted(self) -> bool:
        """Return whether score normalizers have been fitted."""

        return self._normalizers is not None

    @property
    def is_configured(self) -> bool:
        """Return whether weights and threshold are configured."""

        return self._config is not None

    @property
    def config(self) -> ScoreFusionConfig:
        """Return frozen fusion configuration."""

        if self._config is None:
            raise RuntimeError(
                "ScoreFusion configuration has not been set."
            )

        return self._config

    def fit_normalizers(
        self,
        reference_scores: Mapping[
            str,
            Sequence[float] | np.ndarray,
        ],
    ) -> ScoreFusion:
        """
        Fit one percentile normalizer per model.

        Intended reference data:
            VALIDATION scores

        This method must NOT be called with TEST scores during the
        final experiment.
        """

        validated = validate_score_mapping(
            reference_scores
        )

        if set(
            validated
        ) != set(
            self._model_names
        ):
            raise ValueError(
                "reference_scores must contain exactly the configured "
                "model names."
            )

        self._normalizers = {
            name: EmpiricalPercentileNormalizer().fit(
                validated[name]
            )
            for name in self._model_names
        }

        return self

    def _check_fitted(
        self,
    ) -> dict[
        str,
        EmpiricalPercentileNormalizer,
    ]:
        """Return fitted normalizers or raise."""

        if self._normalizers is None:
            raise RuntimeError(
                "ScoreFusion normalizers are not fitted. "
                "Call fit_normalizers() first."
            )

        return self._normalizers

    def transform(
        self,
        scores: Mapping[
            str,
            Sequence[float] | np.ndarray,
        ],
    ) -> dict[str, np.ndarray]:
        """
        Transform model scores using frozen reference normalizers.
        """

        normalizers = self._check_fitted()

        validated = validate_score_mapping(
            scores
        )

        if set(
            validated
        ) != set(
            self._model_names
        ):
            raise ValueError(
                "scores must contain exactly the configured model names."
            )

        return normalize_scores(
            validated,
            normalizers=normalizers,
        )

    def fuse(
        self,
        scores: Mapping[
            str,
            Sequence[float] | np.ndarray,
        ],
        weights: Mapping[str, float] | None = None,
    ) -> np.ndarray:
        """
        Normalize scores using frozen normalizers and fuse them.

        If `weights` is omitted, configured weights are used.
        """

        if weights is None:
            weights = self.config.weights

        normalized = self.transform(
            scores
        )

        return weighted_fusion(
            normalized,
            weights,
        )

    def set_config(
        self,
        *,
        weights: Mapping[str, float],
        threshold: float,
    ) -> ScoreFusion:
        """
        Freeze fusion weights and threshold.

        This should be selected using VALIDATION only.
        """

        if set(
            weights
        ) != set(
            self._model_names
        ):
            raise ValueError(
                "weights must contain exactly the configured model names."
            )

        self._config = ScoreFusionConfig(
            weights=dict(
                weights
            ),
            threshold=threshold,
        )

        return self

    def predict_scores(
        self,
        scores: Mapping[
            str,
            Sequence[float] | np.ndarray,
        ],
    ) -> np.ndarray:
        """
        Generate fused anomaly scores using frozen configuration.
        """

        if self._config is None:
            raise RuntimeError(
                "ScoreFusion configuration has not been set. "
                "Call set_config() first."
            )

        return self.fuse(
            scores,
            weights=self._config.weights,
        )

    def predict(
        self,
        scores: Mapping[
            str,
            Sequence[float] | np.ndarray,
        ],
    ) -> np.ndarray:
        """
        Generate binary anomaly predictions using frozen configuration.
        """

        fused_scores = self.predict_scores(
            scores
        )

        return predictions_from_fused_scores(
            fused_scores,
            self._config.threshold,
        )

    def get_normalizers(
        self,
    ) -> dict[
        str,
        EmpiricalPercentileNormalizer,
    ]:
        """
        Return the fitted normalizers.

        A shallow dictionary copy is returned so callers cannot replace
        the internal mapping itself.
        """

        normalizers = self._check_fitted()

        return dict(
            normalizers
        )

    def get_config(self) -> ScoreFusionConfig:
        """Return the current frozen configuration."""

        return self.config