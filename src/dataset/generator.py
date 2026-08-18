import random
from datetime import datetime, timedelta
from pathlib import Path
import json


EVENT_TYPES = [
    "login",
    "logout",
    "file_access",
    "profile_update",
    "password_change",
]


LOCATIONS = [
    "Ahmedabad",
    "Mumbai",
    "Delhi",
    "Bangalore",
]


def generate_events(
    user_id: str,
    count: int = 100,
    anomalous_ratio: float = 0.10,
    seed: int | None = None,
) -> list[dict]:
    """
    Generate synthetic behavioral events for a user.

    A small percentage of events intentionally contain
    anomalous behavioral patterns.
    """

    if count <= 0:
        raise ValueError("count must be greater than zero")

    if not 0 <= anomalous_ratio <= 1:
        raise ValueError("anomalous_ratio must be between 0 and 1")

    rng = random.Random(seed)

    events: list[dict] = []

    known_device = f"{user_id}_device_001"

    base_time = datetime(2026, 8, 1, 9, 0)

    for _ in range(count):
        is_anomalous = rng.random() < anomalous_ratio

        if is_anomalous:
            event_type = rng.choice(
                ["login", "password_change", "file_access"]
            )

            hour = rng.choice(
                [0, 1, 2, 3, 23]
            )

            device_id = f"{user_id}_unknown_device"

            location = rng.choice(
                ["London", "New York", "Singapore"]
            )

            success = rng.choice([False, False, True])

        else:
            event_type = rng.choice(EVENT_TYPES)

            hour = rng.randint(9, 18)

            device_id = known_device

            location = "Ahmedabad"

            success = True

        timestamp = base_time + timedelta(
            days=rng.randint(0, 30),
            hours=hour - 9,
            minutes=rng.randint(0, 59),
        )

        events.append(
            {
                "user_id": user_id,
                "event_type": event_type,
                "timestamp": timestamp.isoformat(),
                "device_id": device_id,
                "location": location,
                "success": success,
                "is_anomalous": is_anomalous,
            }
        )

    return events


def save_events(
    events: list[dict],
    path: str | Path,
) -> None:
    """Save generated events as JSON."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(events, file, indent=2)