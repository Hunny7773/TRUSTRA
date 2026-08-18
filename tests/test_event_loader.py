import json
from datetime import datetime

from src.ingestion.event_loader import load_events


def test_load_events(tmp_path):
    event_data = [
        {
            "user_id": "user_001",
            "event_type": "login",
            "timestamp": "2026-08-19T10:30:00",
            "device_id": "device_001",
            "location": "Ahmedabad",
            "success": True,
        }
    ]

    file_path = tmp_path / "events.json"

    with file_path.open("w", encoding="utf-8") as file:
        json.dump(event_data, file)

    events = load_events(file_path)

    assert len(events) == 1

    event = events[0]

    assert event.user_id == "user_001"
    assert event.event_type == "login"
    assert event.device_id == "device_001"
    assert event.location == "Ahmedabad"
    assert event.success is True
    assert event.timestamp == datetime(2026, 8, 19, 10, 30)