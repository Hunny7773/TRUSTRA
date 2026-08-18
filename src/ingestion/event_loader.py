import json
from datetime import datetime
from pathlib import Path

from src.data.event import BehavioralEvent


def load_events(path: str | Path) -> list[BehavioralEvent]:
    """
    Load behavioral events from a JSON file.
    """

    file_path = Path(path)

    with file_path.open("r", encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list):
        raise ValueError("Event data must contain a JSON list.")

    events: list[BehavioralEvent] = []

    for record in records:
        events.append(
            BehavioralEvent(
                user_id=record["user_id"],
                event_type=record["event_type"],
                timestamp=datetime.fromisoformat(record["timestamp"]),
                device_id=record["device_id"],
                location=record["location"],
                success=record["success"],
            )
        )

    return events