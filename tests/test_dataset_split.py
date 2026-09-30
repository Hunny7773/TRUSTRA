from datetime import datetime

import pandas as pd
import pytest

from src.ml.dataset_split import DatasetSplits, chronological_split


def make_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": [
                datetime(2026, 8, 10, 10, 0),
                datetime(2026, 8, 25, 10, 0),
                datetime(2026, 8, 30, 10, 0),
                datetime(2026, 8, 15, 10, 0),
                datetime(2026, 8, 28, 10, 0),
                datetime(2026, 8, 22, 10, 0),
            ],
            "user_id": [
                "user_001",
                "user_002",
                "user_003",
                "user_004",
                "user_005",
                "user_006",
            ],
            "is_anomalous": [0, 1, 0, 0, 1, 0],
        }
    )


def test_returns_dataset_splits():
    splits = chronological_split(
        make_dataframe(),
        "2026-08-22",
        "2026-08-27",
    )

    assert isinstance(splits, DatasetSplits)
    assert isinstance(splits.train, pd.DataFrame)
    assert isinstance(splits.validation, pd.DataFrame)
    assert isinstance(splits.test, pd.DataFrame)


def test_split_boundaries_are_correct():
    splits = chronological_split(
        make_dataframe(),
        "2026-08-22",
        "2026-08-27",
    )

    assert len(splits.train) == 2
    assert len(splits.validation) == 2
    assert len(splits.test) == 2


def test_boundary_timestamp_belongs_to_validation():
    dataframe = pd.DataFrame(
        {
            "timestamp": [
                "2026-08-21 23:59:59",
                "2026-08-22 00:00:00",
                "2026-08-27 00:00:00",
            ]
        }
    )

    splits = chronological_split(
        dataframe,
        "2026-08-22",
        "2026-08-27",
    )

    assert len(splits.train) == 1
    assert len(splits.validation) == 1
    assert len(splits.test) == 1


def test_split_order_is_chronological():
    splits = chronological_split(
        make_dataframe(),
        "2026-08-22",
        "2026-08-27",
    )

    for split in (splits.train, splits.validation, splits.test):
        timestamps = pd.to_datetime(split["timestamp"]).tolist()
        assert timestamps == sorted(timestamps)


def test_split_ranges_do_not_overlap():
    splits = chronological_split(
        make_dataframe(),
        "2026-08-22",
        "2026-08-27",
    )

    assert splits.train["timestamp"].max() < splits.validation["timestamp"].min()
    assert splits.validation["timestamp"].max() < splits.test["timestamp"].min()


def test_all_rows_are_preserved():
    splits = chronological_split(
        make_dataframe(),
        "2026-08-22",
        "2026-08-27",
    )

    assert splits.total_rows == 6


def test_input_dataframe_is_not_mutated():
    dataframe = make_dataframe()
    original = dataframe.copy(deep=True)

    chronological_split(
        dataframe,
        "2026-08-22",
        "2026-08-27",
    )

    pd.testing.assert_frame_equal(dataframe, original)


def test_missing_timestamp_column_raises():
    dataframe = pd.DataFrame({"value": [1, 2, 3]})

    with pytest.raises(ValueError, match="Missing timestamp column"):
        chronological_split(
            dataframe,
            "2026-08-22",
            "2026-08-27",
        )


def test_empty_dataframe_raises():
    dataframe = pd.DataFrame(columns=["timestamp"])

    with pytest.raises(ValueError, match="dataframe cannot be empty"):
        chronological_split(
            dataframe,
            "2026-08-22",
            "2026-08-27",
        )


def test_invalid_split_boundaries_raise():
    with pytest.raises(ValueError, match="later than train_end"):
        chronological_split(
            make_dataframe(),
            "2026-08-27",
            "2026-08-22",
        )


def test_empty_training_split_raises():
    with pytest.raises(ValueError, match="Training split is empty"):
        chronological_split(
            make_dataframe(),
            "2026-08-01",
            "2026-08-27",
        )


def test_empty_validation_split_raises():
    with pytest.raises(ValueError, match="Validation split is empty"):
        chronological_split(
            make_dataframe(),
            "2026-08-21",
            "2026-08-21 12:00:00",
        )


def test_empty_test_split_raises():
    with pytest.raises(ValueError, match="Test split is empty"):
        chronological_split(
            make_dataframe(),
            "2026-08-22",
            "2026-08-31",
        )


def test_missing_timestamps_raise():
    dataframe = pd.DataFrame(
        {
            "timestamp": [
                "2026-08-10 10:00:00",
                None,
                "2026-08-30 10:00:00",
            ]
        }
    )

    with pytest.raises(ValueError, match="missing value"):
        chronological_split(
            dataframe,
            "2026-08-22",
            "2026-08-27",
        )


def test_invalid_timestamp_values_raise():
    dataframe = pd.DataFrame(
        {
            "timestamp": [
                "2026-08-10 10:00:00",
                "not-a-timestamp",
                "2026-08-30 10:00:00",
            ]
        }
    )

    with pytest.raises(ValueError, match="missing value"):
        chronological_split(
            dataframe,
            "2026-08-22",
            "2026-08-27",
        )


def test_custom_timestamp_column_is_supported():
    dataframe = pd.DataFrame(
        {
            "event_time": [
                "2026-08-10 10:00:00",
                "2026-08-25 10:00:00",
                "2026-08-30 10:00:00",
            ],
            "value": [1, 2, 3],
        }
    )

    splits = chronological_split(
        dataframe,
        "2026-08-22",
        "2026-08-27",
        timestamp_column="event_time",
    )

    assert len(splits.train) == 1
    assert len(splits.validation) == 1
    assert len(splits.test) == 1


def test_duplicate_timestamps_are_preserved():
    dataframe = pd.DataFrame(
        {
            "timestamp": [
                "2026-08-10 10:00:00",
                "2026-08-10 10:00:00",
                "2026-08-25 10:00:00",
                "2026-08-30 10:00:00",
            ],
            "row_id": [1, 2, 3, 4],
        }
    )

    splits = chronological_split(
        dataframe,
        "2026-08-22",
        "2026-08-27",
    )

    assert len(splits.train) == 2
    assert splits.train["row_id"].tolist() == [1, 2]


def test_total_rows_property():
    splits = chronological_split(
        make_dataframe(),
        "2026-08-22",
        "2026-08-27",
    )

    assert splits.total_rows == 6


def test_timezone_mismatch_is_rejected():
    dataframe = pd.DataFrame(
        {
            "timestamp": [
                "2026-08-10T10:00:00+05:30",
                "2026-08-25T10:00:00+05:30",
                "2026-08-30T10:00:00+05:30",
            ]
        }
    )

    with pytest.raises(ValueError, match="timezone"):
        chronological_split(
            dataframe,
            "2026-08-22",
            "2026-08-27",
        )