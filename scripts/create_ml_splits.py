import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.dataset_split import chronological_split


INPUT_PATH = Path("data/processed/training_features.csv")
OUTPUT_DIR = Path("data/processed")

TRAIN_OUTPUT = OUTPUT_DIR / "train.csv"
VALIDATION_OUTPUT = OUTPUT_DIR / "validation.csv"
TEST_OUTPUT = OUTPUT_DIR / "test.csv"

TIMESTAMP_COLUMN = "timestamp"
TARGET_COLUMN = "is_anomalous"

TRAIN_END = "2026-08-22 00:00:00"
VALIDATION_END = "2026-08-27 00:00:00"

SOURCE_ROW_ID = "_source_row_id"


REQUIRED_COLUMNS = {
    "user_id",
    "event_type",
    "timestamp",
    "device_id",
    "location",
    "success",
    "is_anomalous",
    "failed_login_ratio",
    "new_device",
    "unusual_hour",
    "location_anomaly",
    "sensitive_resource_access",
    "time_since_previous_event",
    "recent_event_count",
    "device_frequency",
    "location_frequency",
}


def validate_source_dataset(dataframe: pd.DataFrame) -> None:
    """Validate the source ML feature dataset before splitting."""

    if dataframe.empty:
        raise ValueError(
            "Source ML dataset is empty."
        )

    missing_columns = REQUIRED_COLUMNS - set(dataframe.columns)

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    if dataframe[TARGET_COLUMN].isna().any():
        raise ValueError(
            "Target column contains missing values."
        )

    if dataframe.duplicated().any():
        raise ValueError(
            "Source ML dataset contains duplicate rows."
        )

    timestamps = pd.to_datetime(
        dataframe[TIMESTAMP_COLUMN],
        errors="coerce",
    )

    if timestamps.isna().any():
        raise ValueError(
            "Source ML dataset contains invalid timestamps."
        )

    labels = set(
        dataframe[TARGET_COLUMN].unique()
    )

    if not labels.issubset({0, 1}):
        raise ValueError(
            "Target column must contain only 0 and 1."
        )


def print_split_summary(
    name: str,
    dataframe: pd.DataFrame,
) -> None:
    """Print detailed statistics for one split."""

    timestamps = pd.to_datetime(
        dataframe[TIMESTAMP_COLUMN]
    )

    anomaly_count = int(
        dataframe[TARGET_COLUMN].sum()
    )

    normal_count = int(
        (dataframe[TARGET_COLUMN] == 0).sum()
    )

    anomaly_rate = (
        dataframe[TARGET_COLUMN].mean()
    )

    print(f"\n{name}")
    print("-" * 60)
    print(f"Rows: {len(dataframe)}")
    print(f"Normal: {normal_count}")
    print(f"Anomalous: {anomaly_count}")
    print(f"Anomaly rate: {anomaly_rate:.2%}")
    print(
        f"Users: {dataframe['user_id'].nunique()}"
    )
    print(
        f"Event types: {dataframe['event_type'].nunique()}"
    )
    print(
        f"Date range: {timestamps.min()} → {timestamps.max()}"
    )


def validate_split_integrity(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    source_row_count: int,
) -> None:
    """
    Verify that splitting preserved every source row exactly once.

    A stable source-row identifier is used because the chronological
    splitter resets DataFrame indexes independently for each partition.
    """

    split_frames = {
        "train": train,
        "validation": validation,
        "test": test,
    }

    for name, dataframe in split_frames.items():
        if dataframe.empty:
            raise RuntimeError(
                f"{name.capitalize()} split is empty."
            )

        if SOURCE_ROW_ID not in dataframe.columns:
            raise RuntimeError(
                f"{SOURCE_ROW_ID} is missing from {name} split."
            )

    total_rows = sum(
        len(dataframe)
        for dataframe in split_frames.values()
    )

    if total_rows != source_row_count:
        raise RuntimeError(
            "Split row counts do not match source dataset."
        )

    train_ids = set(
        train[SOURCE_ROW_ID]
    )

    validation_ids = set(
        validation[SOURCE_ROW_ID]
    )

    test_ids = set(
        test[SOURCE_ROW_ID]
    )

    if train_ids & validation_ids:
        raise RuntimeError(
            "Train and validation splits overlap."
        )

    if train_ids & test_ids:
        raise RuntimeError(
            "Train and test splits overlap."
        )

    if validation_ids & test_ids:
        raise RuntimeError(
            "Validation and test splits overlap."
        )

    combined_ids = (
        train_ids
        | validation_ids
        | test_ids
    )

    expected_ids = set(
        range(source_row_count)
    )

    if combined_ids != expected_ids:
        raise RuntimeError(
            "Split source-row IDs do not exactly match "
            "the original dataset."
        )


def validate_temporal_boundaries(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> None:
    """Verify strict chronological ordering between partitions."""

    train_max = pd.to_datetime(
        train[TIMESTAMP_COLUMN]
    ).max()

    validation_min = pd.to_datetime(
        validation[TIMESTAMP_COLUMN]
    ).min()

    validation_max = pd.to_datetime(
        validation[TIMESTAMP_COLUMN]
    ).max()

    test_min = pd.to_datetime(
        test[TIMESTAMP_COLUMN]
    ).min()

    if train_max >= validation_min:
        raise RuntimeError(
            "Training and validation periods overlap."
        )

    if validation_max >= test_min:
        raise RuntimeError(
            "Validation and test periods overlap."
        )


def remove_internal_columns(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """Remove internal bookkeeping columns before saving."""

    return dataframe.drop(
        columns=[SOURCE_ROW_ID],
        errors="ignore",
    )


def main() -> None:
    """Create TRUSTRA's official chronological ML partitions."""

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_PATH}"
        )

    dataframe = pd.read_csv(
        INPUT_PATH
    )

    validate_source_dataset(
        dataframe
    )

    # Stable identifier used only for integrity validation.
    # It is removed before the final CSV files are written.
    dataframe = dataframe.copy()
    dataframe[SOURCE_ROW_ID] = range(
        len(dataframe)
    )

    splits = chronological_split(
        dataframe=dataframe,
        train_end=TRAIN_END,
        validation_end=VALIDATION_END,
        timestamp_column=TIMESTAMP_COLUMN,
    )

    train = splits.train
    validation = splits.validation
    test = splits.test

    validate_split_integrity(
        train=train,
        validation=validation,
        test=test,
        source_row_count=len(dataframe),
    )

    validate_temporal_boundaries(
        train=train,
        validation=validation,
        test=test,
    )

    train = remove_internal_columns(train)
    validation = remove_internal_columns(validation)
    test = remove_internal_columns(test)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    train.to_csv(
        TRAIN_OUTPUT,
        index=False,
    )

    validation.to_csv(
        VALIDATION_OUTPUT,
        index=False,
    )

    test.to_csv(
        TEST_OUTPUT,
        index=False,
    )

    print("=" * 70)
    print("TRUSTRA CHRONOLOGICAL ML SPLIT")
    print("=" * 70)

    print(f"Source rows: {len(dataframe)}")
    print(f"Train end: {TRAIN_END}")
    print(
        f"Validation end: {VALIDATION_END}"
    )

    print_split_summary(
        "TRAIN",
        train,
    )

    print_split_summary(
        "VALIDATION",
        validation,
    )

    print_split_summary(
        "TEST",
        test,
    )

    print("\nOutput files:")
    print(f"  {TRAIN_OUTPUT}")
    print(f"  {VALIDATION_OUTPUT}")
    print(f"  {TEST_OUTPUT}")

    print("\nIntegrity checks: PASSED")
    print("Temporal ordering: PASSED")
    print("Chronological ML split complete.")


if __name__ == "__main__":
    main()