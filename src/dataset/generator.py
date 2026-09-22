import json
import random
from datetime import datetime, timedelta
from pathlib import Path


EVENT_TYPES = [
    "login",
    "logout",
    "file_access",
    "profile_update",
    "password_change",
]

CITIES = [
    "Ahmedabad",
    "Mumbai",
    "Delhi",
    "Bangalore",
    "London",
    "New York",
    "Singapore",
]

ANOMALOUS_HOURS = [0, 1, 2, 3, 4, 23]
NORMAL_HOURS = list(range(8, 19))


def generate_events(
    user_id: str,
    count: int = 100,
    anomalous_ratio: float = 0.10,
    seed: int | None = None,
) -> list[dict]:
    """
    Generate synthetic behavioral events for a user.

    Normal behavior contains realistic variation.
    Anomalous behavior is generated using multiple patterns
    so that anomalies are not defined by one single feature.
    """

    if count <= 0:
        raise ValueError("count must be greater than zero")

    if not 0 <= anomalous_ratio <= 1:
        raise ValueError("anomalous_ratio must be between 0 and 1")

    rng = random.Random(seed)

    primary_device = f"{user_id}_device_001"
    secondary_device = f"{user_id}_device_002"
    unknown_device = f"{user_id}_unknown_device"

    # Each user has a primary location and a known secondary location.
    primary_location = "Ahmedabad"

    secondary_candidates = [
        city for city in CITIES
        if city not in {primary_location, "London", "New York", "Singapore"}
    ]

    secondary_location = rng.choice(secondary_candidates)

    known_devices = [
        primary_device,
        secondary_device,
    ]

    known_locations = [
        primary_location,
        secondary_location,
    ]

    base_time = datetime(2026, 8, 1, 9, 0)

    events: list[dict] = []

    for _ in range(count):
        is_anomalous = rng.random() < anomalous_ratio

        event_type = rng.choice(EVENT_TYPES)

        if is_anomalous:
            # Different anomaly types prevent the model from relying
            # on one obvious shortcut.
            anomaly_type = rng.choice(
                [
                    "new_device",
                    "unusual_hour",
                    "new_location",
                    "failed_authentication",
                    "combined",
                ]
            )

            device_id = rng.choice(known_devices)
            location = rng.choice(known_locations)
            hour = rng.choice(NORMAL_HOURS)
            success = True

            if anomaly_type in {"new_device", "combined"}:
                device_id = unknown_device

            if anomaly_type in {"new_location", "combined"}:
                location_choices = [
                    city
                    for city in CITIES
                    if city not in known_locations
                ]
                location = rng.choice(location_choices)

            if anomaly_type in {"unusual_hour", "combined"}:
                hour = rng.choice(ANOMALOUS_HOURS)

            if anomaly_type in {
                "failed_authentication",
                "combined",
            }:
                event_type = "login"
                success = False

        else:
            # Normal users still have some natural variation.
            device_id = rng.choices(
                known_devices,
                weights=[0.85, 0.15],
                k=1,
            )[0]

            location = rng.choices(
                known_locations,
                weights=[0.85, 0.15],
                k=1,
            )[0]

            hour = rng.choice(NORMAL_HOURS)

            # A small amount of legitimate authentication failure.
            success = True

            if event_type == "login":
                success = rng.random() >= 0.05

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