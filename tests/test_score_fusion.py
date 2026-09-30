"""
Tests for TRUSTRA score normalization and fusion.

The tests intentionally cover:
- input validation
- empirical percentile normalization
- frozen reference distributions
- weight validation
- weighted fusion mathematics
- threshold behavior
- ScoreFusion lifecycle
- configuration validation
- deterministic behavior
- protection against incompatible score lengths
"""

import numpy as np
import pytest

from src.ml.score_fusion import (
    EmpiricalPercentileNormalizer,
    ScoreFusion,
    ScoreFusionConfig,
    normalize_scores,
    predictions_from_fused_scores,
    validate_score_mapping,
    validate_weights,
    weighted_fusion,
)


# ---------------------------------------------------------------------
# Helper fixtures
# ---------------------------------------------------------------------


@pytest.fixture
def validation_scores():
    """Small deterministic validation score set."""

    return {
        "logistic": np.array(
            [0.10, 0.20, 0.30, 0.40]
        ),
        "random_forest": np.array(
            [0.05, 0.15, 0.25, 0.35]
        ),
        "isolation_forest": np.array(
            [-0.10, -0.05, 0.00, 0.05]
        ),
    }


@pytest.fixture
def test_scores():
    """Small deterministic test score set."""

    return {
        "logistic": np.array(
            [0.15, 0.35, 0.50, 0.90]
        ),
        "random_forest": np.array(
            [0.10, 0.20, 0.40, 0.80]
        ),
        "isolation_forest": np.array(
            [-0.08, -0.01, 0.02, 0.08]
        ),
    }


@pytest.fixture
def model_names():
    """TRUSTRA model names used throughout the tests."""

    return [
        "logistic",
        "random_forest",
        "isolation_forest",
    ]


# ---------------------------------------------------------------------
# EmpiricalPercentileNormalizer
# ---------------------------------------------------------------------


def test_percentile_normalizer_starts_unfitted():
    normalizer = EmpiricalPercentileNormalizer()

    assert normalizer.is_fitted is False
    assert normalizer.reference_count == 0


def test_percentile_normalizer_requires_fit_before_transform():
    normalizer = EmpiricalPercentileNormalizer()

    with pytest.raises(
        RuntimeError,
        match="not fitted",
    ):
        normalizer.transform(
            [0.1, 0.2]
        )


def test_percentile_normalizer_fit_returns_self():
    normalizer = EmpiricalPercentileNormalizer()

    result = normalizer.fit(
        [0.0, 1.0, 2.0, 3.0]
    )

    assert result is normalizer
    assert normalizer.is_fitted is True
    assert normalizer.reference_count == 4


def test_percentile_normalizer_produces_expected_percentiles():
    normalizer = (
        EmpiricalPercentileNormalizer()
        .fit(
            [0.0, 1.0, 2.0, 3.0]
        )
    )

    transformed = normalizer.transform(
        [0.0, 1.0, 1.5, 3.0]
    )

    np.testing.assert_allclose(
        transformed,
        [0.25, 0.50, 0.50, 1.00],
    )


def test_percentile_normalizer_handles_duplicate_reference_scores():
    normalizer = (
        EmpiricalPercentileNormalizer()
        .fit(
            [1.0, 2.0, 2.0, 4.0]
        )
    )

    transformed = normalizer.transform(
        [1.0, 2.0, 3.0, 4.0]
    )

    np.testing.assert_allclose(
        transformed,
        [0.25, 0.75, 0.75, 1.00],
    )


def test_percentile_normalizer_clamps_below_reference_to_zero():
    normalizer = (
        EmpiricalPercentileNormalizer()
        .fit(
            [1.0, 2.0, 3.0]
        )
    )

    transformed = normalizer.transform(
        [0.0]
    )

    assert transformed[0] == pytest.approx(
        0.0
    )


def test_percentile_normalizer_clamps_above_reference_to_one():
    normalizer = (
        EmpiricalPercentileNormalizer()
        .fit(
            [1.0, 2.0, 3.0]
        )
    )

    transformed = normalizer.transform(
        [100.0]
    )

    assert transformed[0] == pytest.approx(
        1.0
    )


def test_percentile_normalizer_fit_transform_returns_expected_values():
    normalizer = EmpiricalPercentileNormalizer()

    transformed = normalizer.fit_transform(
        [10.0, 20.0, 30.0, 40.0]
    )

    np.testing.assert_allclose(
        transformed,
        [0.25, 0.50, 0.75, 1.00],
    )


def test_percentile_normalizer_rejects_empty_reference():
    normalizer = EmpiricalPercentileNormalizer()

    with pytest.raises(
        ValueError,
        match="reference_scores must not be empty",
    ):
        normalizer.fit([])


def test_percentile_normalizer_rejects_non_finite_reference():
    normalizer = EmpiricalPercentileNormalizer()

    with pytest.raises(
        ValueError,
        match="reference_scores must contain only finite values",
    ):
        normalizer.fit(
            [0.1, np.nan, 0.3]
        )


def test_percentile_normalizer_rejects_non_1d_reference():
    normalizer = EmpiricalPercentileNormalizer()

    with pytest.raises(
        ValueError,
        match="reference_scores must be one-dimensional",
    ):
        normalizer.fit(
            [[0.1, 0.2]]
        )


def test_percentile_normalizer_does_not_change_reference_after_input_mutation():
    reference = np.array(
        [0.0, 1.0, 2.0]
    )

    normalizer = (
        EmpiricalPercentileNormalizer()
        .fit(reference)
    )

    reference[:] = 100.0

    transformed = normalizer.transform(
        [1.0]
    )

    assert transformed[0] == pytest.approx(
        2 / 3
    )


# ---------------------------------------------------------------------
# Score mapping validation
# ---------------------------------------------------------------------


def test_validate_score_mapping_accepts_valid_mapping(
    validation_scores,
):
    validated = validate_score_mapping(
        validation_scores
    )

    assert set(validated) == {
        "logistic",
        "random_forest",
        "isolation_forest",
    }

    for name, scores in validated.items():
        assert isinstance(
            scores,
            np.ndarray,
        )
        assert scores.ndim == 1


def test_validate_score_mapping_rejects_empty_mapping():
    with pytest.raises(
        ValueError,
        match="At least one model score array",
    ):
        validate_score_mapping({})


def test_validate_score_mapping_rejects_non_mapping():
    with pytest.raises(
        TypeError,
        match="mapping of model names",
    ):
        validate_score_mapping(
            [0.1, 0.2]
        )


def test_validate_score_mapping_rejects_empty_model_name():
    with pytest.raises(
        ValueError,
        match="Model names must be non-empty",
    ):
        validate_score_mapping(
            {
                "": [0.1, 0.2]
            }
        )


def test_validate_score_mapping_rejects_different_lengths():
    with pytest.raises(
        ValueError,
        match="same length",
    ):
        validate_score_mapping(
            {
                "rf": [0.1, 0.2],
                "if": [0.1, 0.2, 0.3],
            }
        )


def test_validate_score_mapping_rejects_non_finite_scores():
    with pytest.raises(
        ValueError,
        match="only finite values",
    ):
        validate_score_mapping(
            {
                "rf": [0.1, np.inf]
            }
        )


# ---------------------------------------------------------------------
# Weight validation
# ---------------------------------------------------------------------


def test_validate_weights_accepts_valid_weights():
    weights = validate_weights(
        {
            "rf": 0.6,
            "if": 0.4,
        },
        [
            "rf",
            "if",
        ],
    )

    assert weights == {
        "rf": 0.6,
        "if": 0.4,
    }


def test_validate_weights_accepts_single_model():
    weights = validate_weights(
        {
            "rf": 1.0,
        },
        [
            "rf",
        ],
    )

    assert weights == {
        "rf": 1.0,
    }


def test_validate_weights_rejects_empty_model_names():
    with pytest.raises(
        ValueError,
        match="At least one model name",
    ):
        validate_weights(
            {},
            [],
        )


def test_validate_weights_rejects_duplicate_model_names():
    with pytest.raises(
        ValueError,
        match="must not contain duplicates",
    ):
        validate_weights(
            {
                "rf": 0.5,
                "if": 0.5,
            },
            [
                "rf",
                "rf",
            ],
        )


def test_validate_weights_rejects_missing_weight():
    with pytest.raises(
        ValueError,
        match="exactly the same model names",
    ):
        validate_weights(
            {
                "rf": 1.0,
            },
            [
                "rf",
                "if",
            ],
        )


def test_validate_weights_rejects_extra_weight():
    with pytest.raises(
        ValueError,
        match="exactly the same model names",
    ):
        validate_weights(
            {
                "rf": 0.5,
                "if": 0.25,
                "logistic": 0.25,
            },
            [
                "rf",
                "if",
            ],
        )


def test_validate_weights_rejects_negative_weight():
    with pytest.raises(
        ValueError,
        match="non-negative",
    ):
        validate_weights(
            {
                "rf": 1.2,
                "if": -0.2,
            },
            [
                "rf",
                "if",
            ],
        )


def test_validate_weights_rejects_weights_not_summing_to_one():
    with pytest.raises(
        ValueError,
        match="must sum to 1.0",
    ):
        validate_weights(
            {
                "rf": 0.6,
                "if": 0.6,
            },
            [
                "rf",
                "if",
            ],
        )


def test_validate_weights_rejects_non_finite_weight():
    with pytest.raises(
        ValueError,
        match="must be finite",
    ):
        validate_weights(
            {
                "rf": np.inf,
                "if": 0.0,
            },
            [
                "rf",
                "if",
            ],
        )


# ---------------------------------------------------------------------
# Weighted fusion
# ---------------------------------------------------------------------


def test_weighted_fusion_calculates_expected_values():
    normalized_scores = {
        "rf": np.array(
            [0.0, 0.5, 1.0]
        ),
        "if": np.array(
            [0.2, 0.4, 0.8]
        ),
    }

    fused = weighted_fusion(
        normalized_scores,
        {
            "rf": 0.25,
            "if": 0.75,
        },
    )

    expected = np.array(
        [
            0.15,
            0.425,
            0.85,
        ]
    )

    np.testing.assert_allclose(
        fused,
        expected,
    )


def test_weighted_fusion_is_commutative_with_matching_weights():
    scores_a = {
        "rf": np.array(
            [0.1, 0.4, 0.8]
        ),
        "if": np.array(
            [0.3, 0.2, 0.9]
        ),
    }

    scores_b = {
        "if": scores_a["if"],
        "rf": scores_a["rf"],
    }

    weights_a = {
        "rf": 0.7,
        "if": 0.3,
    }

    weights_b = {
        "if": 0.3,
        "rf": 0.7,
    }

    fused_a = weighted_fusion(
        scores_a,
        weights_a,
    )

    fused_b = weighted_fusion(
        scores_b,
        weights_b,
    )

    np.testing.assert_allclose(
        fused_a,
        fused_b,
    )


def test_weighted_fusion_requires_scores_in_zero_one():
    with pytest.raises(
        ValueError,
        match="within \\[0, 1\\]",
    ):
        weighted_fusion(
            {
                "rf": np.array(
                    [0.1, 1.2]
                ),
            },
            {
                "rf": 1.0,
            },
        )


def test_weighted_fusion_rejects_different_score_lengths():
    with pytest.raises(
        ValueError,
        match="same length",
    ):
        weighted_fusion(
            {
                "rf": [0.1, 0.2],
                "if": [0.1, 0.2, 0.3],
            },
            {
                "rf": 0.5,
                "if": 0.5,
            },
        )


def test_weighted_fusion_result_stays_in_zero_one(
    validation_scores,
):
    fusion = {
        "logistic": np.array(
            [0.0, 0.5, 1.0]
        ),
        "random_forest": np.array(
            [0.1, 0.6, 0.9]
        ),
        "isolation_forest": np.array(
            [0.2, 0.4, 0.8]
        ),
    }

    fused = weighted_fusion(
        fusion,
        {
            "logistic": 0.2,
            "random_forest": 0.5,
            "isolation_forest": 0.3,
        },
    )

    assert np.all(
        fused >= 0.0
    )

    assert np.all(
        fused <= 1.0
    )


# ---------------------------------------------------------------------
# Fused-score thresholding
# ---------------------------------------------------------------------


def test_predictions_from_fused_scores_uses_ge_threshold():
    predictions = predictions_from_fused_scores(
        [0.2, 0.5, 0.8],
        threshold=0.5,
    )

    np.testing.assert_array_equal(
        predictions,
        [0, 1, 1],
    )


def test_predictions_from_fused_scores_rejects_threshold_below_zero():
    with pytest.raises(
        ValueError,
        match="within \\[0, 1\\]",
    ):
        predictions_from_fused_scores(
            [0.1, 0.2],
            threshold=-0.1,
        )


def test_predictions_from_fused_scores_rejects_threshold_above_one():
    with pytest.raises(
        ValueError,
        match="within \\[0, 1\\]",
    ):
        predictions_from_fused_scores(
            [0.1, 0.2],
            threshold=1.1,
        )


def test_predictions_from_fused_scores_rejects_non_finite_threshold():
    with pytest.raises(
        ValueError,
        match="threshold must be finite",
    ):
        predictions_from_fused_scores(
            [0.1, 0.2],
            threshold=np.nan,
        )


def test_predictions_from_fused_scores_rejects_empty_scores():
    with pytest.raises(
        ValueError,
        match="fused_scores must not be empty",
    ):
        predictions_from_fused_scores(
            [],
            threshold=0.5,
        )


# ---------------------------------------------------------------------
# ScoreFusionConfig
# ---------------------------------------------------------------------


def test_score_fusion_config_accepts_valid_configuration():
    config = ScoreFusionConfig(
        weights={
            "rf": 0.7,
            "if": 0.3,
        },
        threshold=0.65,
    )

    assert config.weights == {
        "rf": 0.7,
        "if": 0.3,
    }

    assert config.threshold == pytest.approx(
        0.65
    )


def test_score_fusion_config_rejects_invalid_weights():
    with pytest.raises(
        ValueError,
        match="must sum to 1.0",
    ):
        ScoreFusionConfig(
            weights={
                "rf": 0.6,
                "if": 0.6,
            },
            threshold=0.5,
        )


def test_score_fusion_config_rejects_invalid_threshold():
    with pytest.raises(
        ValueError,
        match="within \\[0, 1\\]",
    ):
        ScoreFusionConfig(
            weights={
                "rf": 1.0,
            },
            threshold=1.5,
        )


# ---------------------------------------------------------------------
# ScoreFusion lifecycle
# ---------------------------------------------------------------------


def test_score_fusion_requires_at_least_one_model():
    with pytest.raises(
        ValueError,
        match="At least one model name",
    ):
        ScoreFusion([])


def test_score_fusion_rejects_duplicate_model_names():
    with pytest.raises(
        ValueError,
        match="must be unique",
    ):
        ScoreFusion(
            [
                "rf",
                "rf",
            ]
        )


def test_score_fusion_rejects_empty_model_name():
    with pytest.raises(
        ValueError,
        match="must be non-empty",
    ):
        ScoreFusion(
            [
                "rf",
                "",
            ]
        )


def test_score_fusion_starts_unfitted(
    model_names,
):
    fusion = ScoreFusion(
        model_names
    )

    assert fusion.is_fitted is False
    assert fusion.is_configured is False

    assert fusion.model_names == tuple(
        model_names
    )


def test_score_fusion_requires_fit_before_transform(
    model_names,
    validation_scores,
):
    fusion = ScoreFusion(
        model_names
    )

    with pytest.raises(
        RuntimeError,
        match="not fitted",
    ):
        fusion.transform(
            validation_scores
        )


def test_score_fusion_fit_normalizers(
    model_names,
    validation_scores,
):
    fusion = ScoreFusion(
        model_names
    )

    result = fusion.fit_normalizers(
        validation_scores
    )

    assert result is fusion
    assert fusion.is_fitted is True

    normalizers = fusion.get_normalizers()

    assert set(
        normalizers
    ) == set(
        model_names
    )

    for normalizer in normalizers.values():
        assert normalizer.is_fitted is True
        assert normalizer.reference_count == 4


def test_score_fusion_rejects_wrong_reference_model_names(
    model_names,
):
    fusion = ScoreFusion(
        model_names
    )

    with pytest.raises(
        ValueError,
        match="exactly the configured model names",
    ):
        fusion.fit_normalizers(
            {
                "rf": [0.1, 0.2],
                "if": [0.1, 0.2],
            }
        )


def test_score_fusion_transform_uses_frozen_normalizers(
    model_names,
    validation_scores,
    test_scores,
):
    fusion = ScoreFusion(
        model_names
    )

    fusion.fit_normalizers(
        validation_scores
    )

    normalizers = fusion.get_normalizers()

    reference_counts_before = {
        name: normalizer.reference_count
        for name, normalizer
        in normalizers.items()
    }

    transformed = fusion.transform(
        test_scores
    )

    reference_counts_after = {
        name: normalizer.reference_count
        for name, normalizer
        in normalizers.items()
    }

    assert reference_counts_before == (
        reference_counts_after
    )

    for name, values in transformed.items():
        assert len(values) == len(
            test_scores[name]
        )
        assert np.all(
            values >= 0.0
        )
        assert np.all(
            values <= 1.0
        )


def test_score_fusion_rejects_wrong_transform_model_names(
    model_names,
    validation_scores,
):
    fusion = ScoreFusion(
        model_names
    )

    fusion.fit_normalizers(
        validation_scores
    )

    with pytest.raises(
        ValueError,
        match="exactly the configured model names",
    ):
        fusion.transform(
            {
                "rf": [0.1, 0.2, 0.3],
                "if": [0.1, 0.2, 0.3],
            }
        )


def test_score_fusion_set_config_requires_matching_model_names(
    model_names,
):
    fusion = ScoreFusion(
        model_names
    )

    with pytest.raises(
        ValueError,
        match="exactly the configured model names",
    ):
        fusion.set_config(
            weights={
                "rf": 1.0,
            },
            threshold=0.5,
        )


def test_score_fusion_set_config_returns_self(
    model_names,
):
    fusion = ScoreFusion(
        model_names
    )

    result = fusion.set_config(
        weights={
            "logistic": 0.2,
            "random_forest": 0.5,
            "isolation_forest": 0.3,
        },
        threshold=0.6,
    )

    assert result is fusion
    assert fusion.is_configured is True

    config = fusion.get_config()

    assert config.threshold == pytest.approx(
        0.6
    )


def test_score_fusion_requires_config_before_predict_scores(
    model_names,
    validation_scores,
):
    fusion = ScoreFusion(
        model_names
    )

    fusion.fit_normalizers(
        validation_scores
    )

    with pytest.raises(
        RuntimeError,
        match="configuration has not been set",
    ):
        fusion.predict_scores(
            validation_scores
        )


def test_score_fusion_requires_config_before_predict(
    model_names,
    validation_scores,
):
    fusion = ScoreFusion(
        model_names
    )

    fusion.fit_normalizers(
        validation_scores
    )

    with pytest.raises(
        RuntimeError,
        match="configuration has not been set",
    ):
        fusion.predict(
            validation_scores
        )


def test_score_fusion_fuse_with_explicit_weights(
    model_names,
    validation_scores,
):
    fusion = ScoreFusion(
        model_names
    )

    fusion.fit_normalizers(
        validation_scores
    )

    fused = fusion.fuse(
        validation_scores,
        weights={
            "logistic": 0.2,
            "random_forest": 0.5,
            "isolation_forest": 0.3,
        },
    )

    assert len(fused) == 4

    assert np.all(
        fused >= 0.0
    )

    assert np.all(
        fused <= 1.0
    )


def test_score_fusion_predict_scores_uses_configured_weights(
    model_names,
    validation_scores,
):
    fusion = ScoreFusion(
        model_names
    )

    weights = {
        "logistic": 0.2,
        "random_forest": 0.5,
        "isolation_forest": 0.3,
    }

    fusion.fit_normalizers(
        validation_scores
    )

    fusion.set_config(
        weights=weights,
        threshold=0.6,
    )

    fused_from_method = (
        fusion.predict_scores(
            validation_scores
        )
    )

    fused_explicit = fusion.fuse(
        validation_scores,
        weights=weights,
    )

    np.testing.assert_allclose(
        fused_from_method,
        fused_explicit,
    )


def test_score_fusion_predict_returns_binary_predictions(
    model_names,
    validation_scores,
):
    fusion = ScoreFusion(
        model_names
    )

    fusion.fit_normalizers(
        validation_scores
    )

    fusion.set_config(
        weights={
            "logistic": 0.2,
            "random_forest": 0.5,
            "isolation_forest": 0.3,
        },
        threshold=0.5,
    )

    predictions = fusion.predict(
        validation_scores
    )

    assert predictions.dtype == int

    assert len(predictions) == 4

    assert np.isin(
        predictions,
        [0, 1],
    ).all()


def test_score_fusion_config_is_immutable(
    model_names,
):
    fusion = ScoreFusion(
        model_names
    )

    fusion.set_config(
        weights={
            "logistic": 0.2,
            "random_forest": 0.5,
            "isolation_forest": 0.3,
        },
        threshold=0.5,
    )

    config = fusion.get_config()

    with pytest.raises(
        AttributeError,
    ):
        config.threshold = 0.7


def test_score_fusion_is_deterministic(
    model_names,
    validation_scores,
):
    weights = {
        "logistic": 0.2,
        "random_forest": 0.5,
        "isolation_forest": 0.3,
    }

    fusion_a = ScoreFusion(
        model_names
    )

    fusion_b = ScoreFusion(
        model_names
    )

    fusion_a.fit_normalizers(
        validation_scores
    )

    fusion_b.fit_normalizers(
        validation_scores
    )

    fused_a = fusion_a.fuse(
        validation_scores,
        weights=weights,
    )

    fused_b = fusion_b.fuse(
        validation_scores,
        weights=weights,
    )

    np.testing.assert_allclose(
        fused_a,
        fused_b,
    )


# ---------------------------------------------------------------------
# End-to-end score-fusion behavior
# ---------------------------------------------------------------------


def test_score_fusion_end_to_end(
    model_names,
    validation_scores,
    test_scores,
):
    fusion = ScoreFusion(
        model_names
    )

    fusion.fit_normalizers(
        validation_scores
    )

    fusion.set_config(
        weights={
            "logistic": 0.2,
            "random_forest": 0.5,
            "isolation_forest": 0.3,
        },
        threshold=0.65,
    )

    fused_scores = fusion.predict_scores(
        test_scores
    )

    predictions = fusion.predict(
        test_scores
    )

    assert len(fused_scores) == 4
    assert len(predictions) == 4

    assert np.all(
        fused_scores >= 0.0
    )

    assert np.all(
        fused_scores <= 1.0
    )

    assert np.isin(
        predictions,
        [0, 1],
    ).all()


# ---------------------------------------------------------------------
# Basic consistency checks
# ---------------------------------------------------------------------


def test_equal_model_weights_are_equivalent_to_simple_mean():
    scores = {
        "model_a": np.array(
            [0.0, 0.5, 1.0]
        ),
        "model_b": np.array(
            [0.2, 0.4, 0.8]
        ),
    }

    fused = weighted_fusion(
        scores,
        {
            "model_a": 0.5,
            "model_b": 0.5,
        },
    )

    expected = (
        scores["model_a"]
        + scores["model_b"]
    ) / 2

    np.testing.assert_allclose(
        fused,
        expected,
    )


def test_single_model_weight_is_identity():
    scores = {
        "rf": np.array(
            [0.1, 0.4, 0.9]
        ),
    }

    fused = weighted_fusion(
        scores,
        {
            "rf": 1.0,
        },
    )

    np.testing.assert_allclose(
        fused,
        scores["rf"],
    )