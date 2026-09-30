from datetime import datetime

from src.dataset.generator import (
    generate_events,
    save_events,
)


def test_generate_events():
    events = generate_events(
        user_id="user_001",
        count=100,
        anomalous_ratio=0.20,
        seed=42,
    )

    assert len(events) == 100

    required_fields = {
        "user_id",
        "event_type",
        "timestamp",
        "device_id",
        "location",
        "success",
        "is_anomalous",
    }

    for event in events:
        assert required_fields.issubset(event.keys())
        assert event["user_id"] == "user_001"
        assert isinstance(event["timestamp"], str)
        assert isinstance(event["success"], bool)
        assert isinstance(event["is_anomalous"], bool)


def test_generate_events_respects_requested_count():
    for count in [1, 10, 100, 500]:
        events = generate_events(
            user_id="user_001",
            count=count,
            seed=42,
        )

        assert len(events) == count


def test_generate_events_contains_both_classes():
    events = generate_events(
        user_id="user_001",
        count=500,
        anomalous_ratio=0.20,
        seed=42,
    )

    labels = {
        event["is_anomalous"]
        for event in events
    }

    assert labels == {True, False}


def test_anomalous_behavior_has_multiple_patterns():
    events = generate_events(
        user_id="user_001",
        count=2000,
        anomalous_ratio=0.20,
        seed=42,
    )

    anomalous_events = [
        event
        for event in events
        if event["is_anomalous"]
    ]

    assert len(anomalous_events) > 0

    unusual_hour_count = sum(
        datetime.fromisoformat(
            event["timestamp"]
        ).hour
        in {0, 1, 2, 3, 4, 5, 22, 23}
        for event in anomalous_events
    )

    unfamiliar_device_count = sum(
        event["device_id"].endswith(
            tuple(
                f"00{i}"
                for i in range(4, 9)
            )
        )
        for event in anomalous_events
    )

    failed_event_count = sum(
        not event["success"]
        for event in anomalous_events
    )

    assert unusual_hour_count > 0
    assert unfamiliar_device_count > 0
    assert failed_event_count > 0


def test_normal_behavior_has_variation():
    events = generate_events(
        user_id="user_001",
        count=2000,
        anomalous_ratio=0.20,
        seed=42,
    )

    normal_events = [
        event
        for event in events
        if not event["is_anomalous"]
    ]

    normal_hours = {
        datetime.fromisoformat(
            event["timestamp"]
        ).hour
        for event in normal_events
    }

    normal_locations = {
        event["location"]
        for event in normal_events
    }

    normal_devices = {
        event["device_id"]
        for event in normal_events
    }

    normal_failures = [
        event
        for event in normal_events
        if not event["success"]
    ]

    normal_unusual_hours = [
        event
        for event in normal_events
        if datetime.fromisoformat(
            event["timestamp"]
        ).hour
        in {0, 1, 2, 3, 4, 5, 22, 23}
    ]

    assert len(normal_hours) > 3
    assert len(normal_locations) >= 2
    assert len(normal_devices) >= 2

    assert len(normal_failures) > 0
    assert len(normal_unusual_hours) > 0


def test_single_signals_are_not_perfect_labels():
    events = generate_events(
        user_id="user_001",
        count=5000,
        anomalous_ratio=0.10,
        seed=42,
    )

    unfamiliar_devices = [
        event
        for event in events
        if event["device_id"].endswith(
            tuple(
                f"00{i}"
                for i in range(3, 9)
            )
        )
    ]

    failed_events = [
        event
        for event in events
        if not event["success"]
    ]

    unusual_hour_events = [
        event
        for event in events
        if datetime.fromisoformat(
            event["timestamp"]
        ).hour
        in {0, 1, 2, 3, 4, 5, 22, 23}
    ]

    assert any(
        event["is_anomalous"]
        for event in unfamiliar_devices
    )

    assert any(
        not event["is_anomalous"]
        for event in unfamiliar_devices
    )

    assert any(
        event["is_anomalous"]
        for event in failed_events
    )

    assert any(
        not event["is_anomalous"]
        for event in failed_events
    )

    assert any(
        event["is_anomalous"]
        for event in unusual_hour_events
    )

    assert any(
        not event["is_anomalous"]
        for event in unusual_hour_events
    )


def test_generate_events_has_temporal_bursts():
    events = generate_events(
        user_id="user_001",
        count=3000,
        anomalous_ratio=0.20,
        seed=42,
    )

    timestamps = [
        datetime.fromisoformat(
            event["timestamp"]
        )
        for event in events
    ]

    timestamps.sort()

    short_gaps = [
        (later - earlier).total_seconds()
        for earlier, later in zip(
            timestamps,
            timestamps[1:],
        )
        if 0 < (later - earlier).total_seconds() <= 90
    ]

    assert len(short_gaps) > 0


def test_generated_events_are_unique():
    events = generate_events(
        user_id="user_001",
        count=2000,
        anomalous_ratio=0.10,
        seed=42,
    )

    event_keys = [
        (
            event["user_id"],
            event["event_type"],
            event["timestamp"],
            event["device_id"],
            event["location"],
            event["success"],
            event["is_anomalous"],
        )
        for event in events
    ]

    assert len(event_keys) == len(set(event_keys))


def test_generate_events_is_reproducible():
    first = generate_events(
        user_id="user_001",
        count=100,
        seed=42,
    )

    second = generate_events(
        user_id="user_001",
        count=100,
        seed=42,
    )

    assert first == second


def test_events_are_chronologically_sorted():
    events = generate_events(
        user_id="user_001",
        count=500,
        seed=42,
    )

    timestamps = [
        datetime.fromisoformat(
            event["timestamp"]
        )
        for event in events
    ]

    assert timestamps == sorted(timestamps)


def test_save_events(tmp_path):
    events = generate_events(
        user_id="user_001",
        count=10,
        seed=42,
    )

    output_path = tmp_path / "events.json"

    save_events(
        events,
        output_path,
    )

    assert output_path.exists()
    assert output_path.stat().st_size > 0