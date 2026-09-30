from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer

from src.ml.model_data import (
    prepare_model_data,
)
from src.ml.preprocessing import (
    PreprocessedData,
    build_preprocessor,
    fit_preprocessor,
    fit_transform_training_data,
    transform_model_data,
)


def make_dataframe(
    event_types: list[str] | None = None,
) -> pd.DataFrame:
    """Create a deterministic model dataset."""

    event_types = event_types or [
        "login",
        "file_access",
        "password_change",
        "logout",
    ]

    rows = []

    for index, event_type in enumerate(event_types):
        rows.append(
            {
                "user_id": f"user_{index + 1:03d}",
                "event_type": event_type,
                "timestamp": datetime(
                    2026,
                    8,
                    1,
                    10 + index,
                    0,
                ),
                "device_id": f"device_{index + 1:03d}",
                "location": "Ahmedabad",
                "success": index % 2 == 0,
                "failed_login_ratio": 0.1 * index,
                "new_device": int(index % 2),
                "unusual_hour": 0,
                "location_anomaly": 0.0,
                "sensitive_resource_access": int(
                    event_type in {
                        "file_access",
                        "password_change",
                    }
                ),
                "time_since_previous_event": float(
                    index * 10
                ),
                "recent_event_count": index,
                "device_frequency": 1.0 / (index + 1),
                "location_frequency": 1.0 / (index + 1),
                "is_anomalous": int(index == len(event_types) - 1),
            }
        )

    return pd.DataFrame(rows)


def test_build_preprocessor_returns_column_transformer():
    preprocessor = build_preprocessor()

    assert isinstance(
        preprocessor,
        ColumnTransformer,
    )


def test_fit_preprocessor_accepts_training_data():
    model_data = prepare_model_data(
        make_dataframe()
    )

    preprocessor = fit_preprocessor(
        model_data
    )

    assert isinstance(
        preprocessor,
        ColumnTransformer,
    )


def test_transformation_returns_expected_type():
    model_data = prepare_model_data(
        make_dataframe()
    )

    preprocessor = fit_preprocessor(
        model_data
    )

    result = transform_model_data(
        model_data,
        preprocessor,
    )

    assert isinstance(
        result,
        PreprocessedData,
    )


def test_transformed_matrix_is_two_dimensional_and_finite():
    model_data = prepare_model_data(
        make_dataframe()
    )

    preprocessor = fit_preprocessor(
        model_data
    )

    result = transform_model_data(
        model_data,
        preprocessor,
    )

    assert result.X.ndim == 2
    assert result.X.shape[0] == len(model_data.X)
    assert np.isfinite(result.X).all()


def test_event_types_are_one_hot_encoded():
    model_data = prepare_model_data(
        make_dataframe(
            [
                "login",
                "file_access",
                "password_change",
            ]
        )
    )

    preprocessor = fit_preprocessor(
        model_data
    )

    result = transform_model_data(
        model_data,
        preprocessor,
    )

    assert "event_type_login" in result.feature_names
    assert "event_type_file_access" in result.feature_names
    assert "event_type_password_change" in result.feature_names


def test_numeric_features_are_scaled():
    model_data = prepare_model_data(
        make_dataframe()
    )

    preprocessor = fit_preprocessor(
        model_data
    )

    result = transform_model_data(
        model_data,
        preprocessor,
    )

    numeric_count = len(
        model_data.numeric_features
    )

    numeric_matrix = result.X[
        :, :numeric_count
    ]

    means = numeric_matrix.mean(axis=0)
    standard_deviations = numeric_matrix.std(axis=0)

    assert np.allclose(
        means,
        0.0,
        atol=1e-10,
    )

    # Columns with zero variance naturally have std=0
    # after StandardScaler. Non-constant columns should
    # have unit variance.
    variable_columns = standard_deviations > 1e-12

    assert np.allclose(
        standard_deviations[variable_columns],
        1.0,
        atol=1e-10,
    )


def test_target_is_preserved_separately():
    model_data = prepare_model_data(
        make_dataframe()
    )

    preprocessor = fit_preprocessor(
        model_data
    )

    result = transform_model_data(
        model_data,
        preprocessor,
    )

    assert result.y.tolist() == model_data.y.tolist()


def test_feature_count_matches_feature_names():
    model_data = prepare_model_data(
        make_dataframe()
    )

    preprocessor = fit_preprocessor(
        model_data
    )

    result = transform_model_data(
        model_data,
        preprocessor,
    )

    assert result.feature_count == len(
        result.feature_names
    )


def test_unknown_event_type_is_ignored_safely():
    train_data = prepare_model_data(
        make_dataframe(
            [
                "login",
                "file_access",
            ]
        )
    )

    validation_data = prepare_model_data(
        make_dataframe(
            [
                "password_change",
            ]
        )
    )

    preprocessor = fit_preprocessor(
        train_data
    )

    result = transform_model_data(
        validation_data,
        preprocessor,
    )

    assert result.X.shape[1] == (
        len(
            preprocessor.get_feature_names_out()
        )
    )

    assert np.isfinite(result.X).all()


def test_validation_data_does_not_change_fitted_scaler():
    training = prepare_model_data(
        make_dataframe(
            [
                "login",
                "file_access",
            ]
        )
    )

    validation = prepare_model_data(
        make_dataframe(
            [
                "password_change",
                "logout",
            ]
        )
    )

    preprocessor = fit_preprocessor(
        training
    )

    before = transform_model_data(
        training,
        preprocessor,
    ).X.copy()

    transform_model_data(
        validation,
        preprocessor,
    )

    after = transform_model_data(
        training,
        preprocessor,
    ).X

    np.testing.assert_array_equal(
        before,
        after,
    )


def test_training_convenience_function():
    model_data = prepare_model_data(
        make_dataframe()
    )

    preprocessor, result = (
        fit_transform_training_data(
            model_data
        )
    )

    assert isinstance(
        preprocessor,
        ColumnTransformer,
    )

    assert isinstance(
        result,
        PreprocessedData,
    )

    assert result.row_count == len(
        model_data.X
    )


def test_empty_training_data_is_rejected():
    dataframe = make_dataframe().iloc[0:0]

    # prepare_model_data itself rejects empty input.
    with pytest.raises(
        ValueError,
        match="cannot be empty",
    ):
        prepare_model_data(dataframe)


def test_unfitted_preprocessor_is_rejected():
    model_data = prepare_model_data(
        make_dataframe()
    )

    preprocessor = build_preprocessor()

    with pytest.raises(
        ValueError,
        match="must be fitted",
    ):
        transform_model_data(
            model_data,
            preprocessor,
        )