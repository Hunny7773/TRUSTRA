from src.dataset.generator import generate_events, save_events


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
        assert isinstance(event["success"], bool)
        assert isinstance(event["is_anomalous"], bool)


def test_generate_events_contains_normal_and_anomalous_behavior():
    events = generate_events(
        user_id="user_001",
        count=100,
        anomalous_ratio=0.20,
        seed=42,
    )

    normal_events = [
        event for event in events
        if not event["is_anomalous"]
    ]

    anomalous_events = [
        event for event in events
        if event["is_anomalous"]
    ]

    assert len(normal_events) > 0
    assert len(anomalous_events) > 0

    # Anomalies should contain behavioral diversity rather
    # than one identical pattern.
    assert len({
        event["device_id"]
        for event in anomalous_events
    }) >= 2

    assert len({
        event["location"]
        for event in anomalous_events
    }) >= 2


def test_generate_events_is_reproducible():
    first = generate_events(
        user_id="user_001",
        count=20,
        seed=42,
    )

    second = generate_events(
        user_id="user_001",
        count=20,
        seed=42,
    )

    assert first == second


def test_save_events(tmp_path):
    events = generate_events(
        user_id="user_001",
        count=5,
        seed=42,
    )

    output_path = tmp_path / "events.json"

    save_events(events, output_path)

    assert output_path.exists()
    assert output_path.stat().st_size > 0