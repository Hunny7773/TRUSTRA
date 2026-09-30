from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.dataset.feature_builder import FEATURE_COLUMNS


TARGET_COLUMN = "is_anomalous"
EVENT_TYPE_COLUMN = "event_type"
SUCCESS_COLUMN = "success"

IDENTIFIER_COLUMNS = {
    "user_id",
    "device_id",
    "location",
    "timestamp",
}

REQUIRED_COLUMNS = (
    set(FEATURE_COLUMNS)
    | {
        TARGET_COLUMN,
        EVENT_TYPE_COLUMN,
        SUCCESS_COLUMN,
    }
)


@dataclass(frozen=True)
class PreparedModelData:
    """
    Validated raw modeling data before preprocessing.

    X contains only model-eligible columns.
    y contains the supervised anomaly label.
    """

    X: pd.DataFrame
    y: pd.Series
    numeric_features: tuple[str, ...]
    categorical_features: tuple[str, ...]

    @property
    def row_count(self) -> int:
        """Number of samples."""
        return len(self.X)


NUMERIC_FEATURES = tuple(
    [*FEATURE_COLUMNS, "current_event_failed"]
)

CATEGORICAL_FEATURES = (
    EVENT_TYPE_COLUMN,
)


def _validate_dataframe(dataframe: pd.DataFrame) -> None:
    """Validate a source ML split before model preparation."""

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError(
            "dataframe must be a pandas DataFrame."
        )

    if dataframe.empty:
        raise ValueError(
            "Model dataset cannot be empty."
        )

    missing_columns = REQUIRED_COLUMNS - set(
        dataframe.columns
    )

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    if dataframe[TARGET_COLUMN].isna().any():
        raise ValueError(
            "Target column contains missing values."
        )

    labels = set(
        dataframe[TARGET_COLUMN].unique()
    )

    if not labels.issubset({0, 1}):
        raise ValueError(
            "Target column must contain only 0 and 1."
        )

    if dataframe[EVENT_TYPE_COLUMN].isna().any():
        raise ValueError(
            "event_type contains missing values."
        )

    if dataframe[SUCCESS_COLUMN].isna().any():
        raise ValueError(
            "success contains missing values."
        )


def prepare_model_data(
    dataframe: pd.DataFrame,
) -> PreparedModelData:
    """
    Convert a validated TRUSTRA split into model-ready raw features.

    Important:
        - user_id is excluded
        - device_id is excluded
        - location is excluded
        - timestamp is excluded
        - current success is converted into current_event_failed
        - event_type remains categorical and will be encoded by the
          preprocessing pipeline
    """

    _validate_dataframe(dataframe)

    result = dataframe.copy(deep=True)

    # Current event failure is a direct behavioral signal.
    result["current_event_failed"] = (
        ~result[SUCCESS_COLUMN].astype(bool)
    ).astype(int)

    # Select only columns intended for modeling.
    selected_columns = [
        *NUMERIC_FEATURES,
        *CATEGORICAL_FEATURES,
    ]

    X = result[selected_columns].copy()

    y = (
        result[TARGET_COLUMN]
        .astype(int)
        .rename(TARGET_COLUMN)
        .copy()
    )

    # Validate all numerical features.
    numeric_frame = X[
        list(NUMERIC_FEATURES)
    ].apply(
        pd.to_numeric,
        errors="coerce",
    )

    if numeric_frame.isna().any().any():
        bad_columns = numeric_frame.columns[
            numeric_frame.isna().any()
        ].tolist()

        raise ValueError(
            "Non-numeric or invalid values found in: "
            + ", ".join(bad_columns)
        )

    values = numeric_frame.to_numpy(
        dtype=float
    )

    if not np.isfinite(values).all():
        raise ValueError(
            "Numerical feature matrix contains "
            "non-finite values."
        )

    X[list(NUMERIC_FEATURES)] = numeric_frame

    return PreparedModelData(
        X=X,
        y=y,
        numeric_features=NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
    )


def load_model_data(
    path: str | Path,
) -> PreparedModelData:
    """Load and prepare one TRUSTRA CSV split."""

    file_path = Path(path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    dataframe = pd.read_csv(
        file_path
    )

    return prepare_model_data(
        dataframe
    )