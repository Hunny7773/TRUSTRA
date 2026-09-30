import pandas as pd
import pytest

from src.dataset.feature_builder import FEATURE_COLUMNS
from src.ml.model_data import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    PreparedModelData,
    prepare_model_data,
)


def make_dataframe() -> pd.DataFrame:
    """Create a small valid TRUSTRA ML dataset."""

    return pd.DataFrame(
        {
            "user_id": [
                "user_001",
                "user_002",
            ],
            "event_type": [
                "login",
                "file_access",
            ],
            "timestamp": [
                "2026-08-10 10:00:00",
                "2026-08-10 11:00:00",
            ],
            "device_id": [
                "device_001",
                "device_002",
            ],
            "location": [
                "Ahmedabad",
                "London",
            ],
            "success": [
                True,
                False,
            ],
            "failed_login_ratio": [
                0.0,
                0.5,
            ],
            "new_device": [
                0,
                1,
            ],
            "unusual_hour": [
                0,
                1,
            ],
            "location_anomaly": [
                0.0,
                1.0,
            ],
            "sensitive_resource_access": [
                0,
                1,
            ],
            "time_since_previous_event": [
                0.0,
                15.0,
            ],
            "recent_event_count": [
                0,
                2,
            ],
            "device_frequency": [
                1.0,
                0.0,
            ],
            "location_frequency": [
                1.0,
                0.0,
            ],
            "is_anomalous": [
                0,
                1,
            ],
        }
    )


def test_returns_prepared_model_data():
    result = prepare_model_data(
        make_dataframe()
    )

    assert isinstance(
        result,
        PreparedModelData,
    )

    assert result.row_count == 2


def test_numeric_features_are_present():
    result = prepare_model_data(
        make_dataframe()
    )

    for feature in FEATURE_COLUMNS:
        assert feature in result.X.columns

    assert "current_event_failed" in result.X.columns


def test_event_type_is_preserved_as_categorical_feature():
    result = prepare_model_data(
        make_dataframe()
    )

    assert "event_type" in result.X.columns
    assert result.X["event_type"].tolist() == [
        "login",
        "file_access",
    ]


def test_current_event_failed_is_derived_from_success():
    result = prepare_model_data(
        make_dataframe()
    )

    assert result.X[
        "current_event_failed"
    ].tolist() == [0, 1]


def test_target_is_separated_from_features():
    result = prepare_model_data(
        make_dataframe()
    )

    assert "is_anomalous" not in result.X.columns
    assert result.y.tolist() == [0, 1]


def test_identifiers_are_excluded():
    result = prepare_model_data(
        make_dataframe()
    )

    for column in (
        "user_id",
        "device_id",
        "location",
        "timestamp",
    ):
        assert column not in result.X.columns


def test_numeric_features_are_numeric():
    result = prepare_model_data(
        make_dataframe()
    )

    for column in NUMERIC_FEATURES:
        assert pd.api.types.is_numeric_dtype(
            result.X[column]
        )


def test_feature_metadata_is_correct():
    result = prepare_model_data(
        make_dataframe()
    )

    assert result.numeric_features == NUMERIC_FEATURES
    assert (
        result.categorical_features
        == CATEGORICAL_FEATURES
    )


def test_missing_required_column_raises():
    dataframe = make_dataframe().drop(
        columns=["location_frequency"]
    )

    with pytest.raises(
        ValueError,
        match="Missing required columns",
    ):
        prepare_model_data(dataframe)


def test_invalid_target_values_raise():
    dataframe = make_dataframe()

    dataframe.loc[0, "is_anomalous"] = 2

    with pytest.raises(
        ValueError,
        match="only 0 and 1",
    ):
        prepare_model_data(dataframe)


def test_missing_target_values_raise():
    dataframe = make_dataframe()

    dataframe.loc[0, "is_anomalous"] = None

    with pytest.raises(
        ValueError,
        match="Target column contains",
    ):
        prepare_model_data(dataframe)


def test_empty_dataframe_raises():
    dataframe = make_dataframe().iloc[0:0]

    with pytest.raises(
        ValueError,
        match="cannot be empty",
    ):
        prepare_model_data(dataframe)

def test_invalid_numeric_feature_raises():
    dataframe = make_dataframe()

    # Convert the column to object first so pandas allows an
    # intentionally invalid non-numeric test value.
    dataframe["recent_event_count"] = (
        dataframe["recent_event_count"].astype(object)
    )

    dataframe.loc[
        0,
        "recent_event_count",
    ] = "invalid"

    with pytest.raises(
        ValueError,
        match="Non-numeric or invalid values",
    ):
        prepare_model_data(dataframe)