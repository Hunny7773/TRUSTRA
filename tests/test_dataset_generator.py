from src.dataset.generator import generate_events, save_events


def test_generate_events():
    events = generate_events(
        user_id="user_001",
        count=20,
        anomalous_ratio=0.20,
        seed=42,
    )

    assert len(events) == 20

    for event in events:
        assert event["user_id"] == "user_001"
        assert "event_type" in event
        assert "timestamp" in event
        assert "device_id" in event
        assert "location" in event
        assert isinstance(event["success"], bool)
        assert isinstance(event["is_anomalous"], bool)


def test_generate_events_is_reproducible():
    first = generate_events(
        user_id="user_001",
        count=10,
        seed=42,
    )

    second = generate_events(
        user_id="user_001",
        count=10,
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