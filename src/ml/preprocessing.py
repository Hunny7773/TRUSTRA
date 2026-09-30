from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.ml.model_data import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    PreparedModelData,
)


@dataclass(frozen=True)
class PreprocessedData:
    """
    Numeric matrix produced by a fitted preprocessing pipeline.

    Attributes
    ----------
    X:
        Transformed feature matrix.
    y:
        Original target labels.
    feature_names:
        Names corresponding to columns in X.
    """

    X: np.ndarray
    y: pd.Series
    feature_names: tuple[str, ...]

    @property
    def row_count(self) -> int:
        """Number of samples."""
        return self.X.shape[0]

    @property
    def feature_count(self) -> int:
        """Number of transformed features."""
        return self.X.shape[1]


def build_preprocessor() -> ColumnTransformer:
    """
    Create TRUSTRA's feature preprocessing transformer.

    Numeric behavioral features are standardized.

    Event type is one-hot encoded and configured to safely ignore
    categories that were not observed during fitting.
    """

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                list(NUMERIC_FEATURES),
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=np.float64,
                ),
                list(CATEGORICAL_FEATURES),
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def fit_preprocessor(
    training_data: PreparedModelData,
) -> ColumnTransformer:
    """
    Fit preprocessing using TRAINING data only.

    Validation and test data must never be passed to this function.
    """

    if not isinstance(
        training_data,
        PreparedModelData,
    ):
        raise TypeError(
            "training_data must be PreparedModelData."
        )

    if training_data.row_count == 0:
        raise ValueError(
            "Training data cannot be empty."
        )

    preprocessor = build_preprocessor()

    preprocessor.fit(
        training_data.X
    )

    return preprocessor


def transform_model_data(
    data: PreparedModelData,
    preprocessor: ColumnTransformer,
) -> PreprocessedData:
    """
    Transform prepared model data using an already-fitted preprocessor.

    The transformer must have been fitted on training data.
    """

    if not isinstance(
        data,
        PreparedModelData,
    ):
        raise TypeError(
            "data must be PreparedModelData."
        )

    if not isinstance(
        preprocessor,
        ColumnTransformer,
    ):
        raise TypeError(
            "preprocessor must be a ColumnTransformer."
        )

    try:
        transformed = preprocessor.transform(
            data.X
        )
    except Exception as exc:
        raise ValueError(
            "Preprocessor must be fitted before transforming data."
        ) from exc

    transformed = np.asarray(
        transformed,
        dtype=np.float64,
    )

    if transformed.ndim != 2:
        raise ValueError(
            "Transformed feature matrix must be 2-dimensional."
        )

    if not np.isfinite(transformed).all():
        raise ValueError(
            "Transformed feature matrix contains "
            "non-finite values."
        )

    feature_names = tuple(
        str(name)
        for name in preprocessor.get_feature_names_out()
    )

    if transformed.shape[1] != len(feature_names):
        raise RuntimeError(
            "Feature-name count does not match transformed "
            "feature count."
        )

    return PreprocessedData(
        X=transformed,
        y=data.y.reset_index(drop=True).copy(),
        feature_names=feature_names,
    )


def fit_transform_training_data(
    training_data: PreparedModelData,
) -> tuple[
    ColumnTransformer,
    PreprocessedData,
]:
    """
    Fit preprocessing on training data and transform it.

    This convenience function performs both operations while
    preserving the train-only fitting rule.
    """

    preprocessor = fit_preprocessor(
        training_data
    )

    transformed = transform_model_data(
        training_data,
        preprocessor,
    )

    return preprocessor, transformed