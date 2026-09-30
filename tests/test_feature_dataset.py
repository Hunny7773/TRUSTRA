from datetime import datetime

import pandas as pd
import pytest

from src.data.event import BehavioralEvent
from src.dataset.feature_builder import (
    FEATURE_COLUMNS,
    OUTPUT_COLUMNS,
    build_feature_dataset,
)


def make_event(
    user_id: str,
    timestamp: datetime,
    device_id: str = "device_001",
    location: str = "Ahmedabad",
    event_type: str = "login",
    success: bool = True,
) -> BehavioralEvent:
    """Create a test behavioral event."""

    return BehavioralEvent(
        user_id=user_id,
        event_type=event_type,
        timestamp=timestamp,
        device_id=device_id,
        location=location,
        success=success,
    )


def test_empty_dataset_returns_expected_columns():
    dataframe = build_feature_dataset([], [])

    assert isinstance(dataframe, pd.DataFrame)
    assert dataframe.empty
    assert list(dataframe.columns) == OUTPUT_COLUMNS


def test_events_and_labels_must_have_same_length():
    event = make_event(
        user_id="user_001",
        timestamp=datetime(2026, 8, 1, 10, 0),
    )

    with pytest.raises(ValueError, match="same number"):
        build_feature_dataset(
            [event],
            [],
        )


def test_output_contains_all_expected_columns():
    event = make_event(
        user_id="user_001",
        timestamp=datetime(2026, 8, 1, 10, 0),
    )

    dataframe = build_feature_dataset(
        [event],
        [False],
    )

    assert list(dataframe.columns) == OUTPUT_COLUMNS

    for column in FEATURE_COLUMNS:
        assert column in dataframe.columns


def test_labels_are_preserved():
    events = [
        make_event(
            user_id="user_001",
            timestamp=datetime(2026, 8, 1, 10, 0),
        ),
        make_event(
            user_id="user_001",
            timestamp=datetime(2026, 8, 1, 11, 0),
        ),
    ]

    dataframe = build_feature_dataset(
        events,
        [False, True],
    )

    assert dataframe["is_anomalous"].tolist() == [0, 1]


def test_events_are_processed_chronologically():
    events = [
        make_event(
            user_id="user_001",
            timestamp=datetime(2026, 8, 1, 12, 0),
        ),
        make_event(
            user_id="user_001",
            timestamp=datetime(2026, 8, 1, 10, 0),
        ),
        make_event(
            user_id="user_001",
            timestamp=datetime(2026, 8, 1, 11, 0),
        ),
    ]

    dataframe = build_feature_dataset(
        events,
        [True, False, False],
    )

    timestamps = pd.to_datetime(dataframe["timestamp"]).tolist()

    assert timestamps == sorted(timestamps)


def test_new_device_uses_only_previous_user_history():
    events = [
        make_event(
            user_id="user_001",
            timestamp=datetime(2026, 8, 1, 10, 0),
            device_id="device_001",
        ),
        make_event(
            user_id="user_001",
            timestamp=datetime(2026, 8, 1, 11, 0),
            device_id="device_999",
        ),
    ]

    dataframe = build_feature_dataset(
        events,
        [False, True],
    )

    assert dataframe.iloc[0]["new_device"] == 0
    assert dataframe.iloc[1]["new_device"] == 1


def test_user_histories_are_isolated():
    events = [
        make_event(
            user_id="user_001",
            timestamp=datetime(2026, 8, 1, 10, 0),
            device_id="device_001",
            location="Ahmedabad",
        ),
        make_event(
            user_id="user_002",
            timestamp=datetime(2026, 8, 1, 11, 0),
            device_id="device_999",
            location="London",
        ),
    ]

    dataframe = build_feature_dataset(
        events,
        [False, True],
    )

    second_row = dataframe.iloc[1]

    assert second_row["new_device"] == 0
    assert second_row["location_anomaly"] == 0.0
    assert second_row["device_frequency"] == 0.0
    assert second_row["location_frequency"] == 0.0


def test_current_event_is_not_added_before_feature_extraction():
    events = [
        make_event(
            user_id="user_001",
            timestamp=datetime(2026, 8, 1, 10, 0),
            device_id="device_001",
        ),
        make_event(
            user_id="user_001",
            timestamp=datetime(2026, 8, 1, 10, 30),
            device_id="device_001",
        ),
    ]

    dataframe = build_feature_dataset(
        events,
        [False, False],
    )

    second_row = dataframe.iloc[1]

    assert second_row["new_device"] == 0
    assert second_row["device_frequency"] == 1.0
    assert second_row["time_since_previous_event"] == 30.0


def test_future_event_cannot_influence_previous_event():
    events = [
        make_event(
            user_id="user_001",
            timestamp=datetime(2026, 8, 1, 10, 0),
            device_id="device_001",
            location="Ahmedabad",
            success=True,
        ),
        make_event(
            user_id="user_001",
            timestamp=datetime(2026, 8, 1, 11, 0),
            device_id="device_999",
            location="London",
            success=False,
        ),
    ]

    dataframe = build_feature_dataset(
        events,
        [False, True],
    )

    first_row = dataframe.iloc[0]

    assert first_row["new_device"] == 0
    assert first_row["location_anomaly"] == 0.0
    assert first_row["failed_login_ratio"] == 0.0
    assert first_row["device_frequency"] == 0.0
    assert first_row["location_frequency"] == 0.0