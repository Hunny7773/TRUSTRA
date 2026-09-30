"""
TRUSTRA - Synthetic Behavioral Dataset Generator

Generates reproducible synthetic behavioral events for TRUSTRA.

The generator intentionally creates overlap between normal and anomalous
behavior so that individual fields do not perfectly reveal the label.
"""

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

LOCATIONS = [
    "Ahmedabad",
    "Mumbai",
    "Bangalore",
    "Delhi",
    "London",
    "New York",
    "Singapore",
]

NORMAL_HOURS = list(range(7, 21))
UNUSUAL_HOURS = [0, 1, 2, 3, 4, 5, 22, 23]


def _choose_normal_hour(rng: random.Random) -> int:
    """
    Choose a normal activity hour.

    A small percentage of legitimate activity is allowed to occur
    outside the typical daytime window.
    """

    if rng.random() < 0.08:
        return rng.choice(UNUSUAL_HOURS)

    return rng.choice(NORMAL_HOURS)


def _choose_normal_device(
    user_id: str,
    rng: random.Random,
) -> str:
    """
    Choose a device for normal behavior.

    Most activity comes from established devices, but legitimate
    device changes can occasionally occur.
    """

    established_devices = [
        f"{user_id}_device_001",
        f"{user_id}_device_002",
    ]

    # Small probability of a legitimate new device.
    if rng.random() < 0.03:
        return f"{user_id}_device_003"

    return rng.choices(
        established_devices,
        weights=[0.85, 0.15],
        k=1,
    )[0]


def _choose_normal_location(
    known_locations: list[str],
    rng: random.Random,
) -> str:
    """
    Choose a location for normal behavior.

    Users usually operate from known locations, but occasional
    legitimate travel is included.
    """

    if rng.random() < 0.10:
        return rng.choice(LOCATIONS)

    return rng.choices(
        known_locations,
        weights=[0.80, 0.20],
        k=1,
    )[0]


def _choose_normal_success(
    event_type: str,
    rng: random.Random,
) -> bool:
    """
    Generate normal success/failure behavior.

    Login failures occur occasionally even during normal activity.
    """

    if event_type == "login":
        return rng.random() >= 0.07

    # Non-authentication events are overwhelmingly successful.
    return rng.random() >= 0.02


def _choose_anomaly_type(
    rng: random.Random,
) -> str:
    """
    Choose the behavioral anomaly pattern.

    Different patterns prevent the label from being tied to one field.
    """

    return rng.choices(
        [
            "new_device",
            "unusual_hour",
            "new_location",
            "failed_authentication",
            "activity_burst",
            "combined",
        ],
        weights=[
            18,
            18,
            14,
            14,
            12,
            24,
        ],
        k=1,
    )[0]


def generate_events(
    user_id: str,
    count: int = 100,
    anomalous_ratio: float = 0.10,
    seed: int | None = None,
) -> list[dict]:
    """
    Generate synthetic behavioral events for one user.

    Parameters
    ----------
    user_id:
        Identifier of the simulated user.

    count:
        Number of events to generate.

    anomalous_ratio:
        Approximate proportion of events carrying the anomaly label.

    seed:
        Seed used for reproducible generation.

    Returns
    -------
    list[dict]
        Synthetic behavioral event records.

    Notes
    -----
    The generated `is_anomalous` field is synthetic ground truth.
    It is used later for controlled experimentation and evaluation.
    """

    if not user_id:
        raise ValueError("user_id cannot be empty")

    if count <= 0:
        raise ValueError("count must be greater than zero")

    if not 0 <= anomalous_ratio <= 1:
        raise ValueError("anomalous_ratio must be between 0 and 1")

    rng = random.Random(seed)

    primary_location = "Ahmedabad"

    secondary_location_candidates = [
        location
        for location in LOCATIONS
        if location != primary_location
    ]

    secondary_location = rng.choice(
        secondary_location_candidates
    )

    known_locations = [
        primary_location,
        secondary_location,
    ]

    base_time = datetime(
        2026,
        8,
        1,
        9,
        0,
    )

    events: list[dict] = []

    # Used to guarantee unique event records.
    seen_events: set[tuple] = set()

    # Recent timestamps are used to create genuine temporal clusters.
    recent_timestamps: list[datetime] = []

    while len(events) < count:
        is_anomalous = rng.random() < anomalous_ratio

        event_type = rng.choice(EVENT_TYPES)

        # Start every event from a realistic normal-behavior state.
        device_id = _choose_normal_device(
            user_id,
            rng,
        )

        location = _choose_normal_location(
            known_locations,
            rng,
        )

        hour = _choose_normal_hour(rng)

        success = _choose_normal_success(
            event_type,
            rng,
        )

        anomaly_type: str | None = None

        if is_anomalous:
            anomaly_type = _choose_anomaly_type(rng)

            if anomaly_type == "new_device":
                # New devices are frequent in anomalies but are not
                # exclusive to them because legitimate new devices exist.
                device_id = f"{user_id}_device_00{rng.randint(4, 8)}"

                # Keep the rest of the event relatively normal.
                hour = _choose_normal_hour(rng)

            elif anomaly_type == "unusual_hour":
                hour = rng.choice(UNUSUAL_HOURS)

            elif anomaly_type == "new_location":
                unfamiliar_locations = [
                    location_name
                    for location_name in LOCATIONS
                    if location_name not in known_locations
                ]

                location = rng.choice(
                    unfamiliar_locations
                )

            elif anomaly_type == "failed_authentication":
                event_type = "login"

                # Anomalous authentication failures are common,
                # but not every anomalous event is a failure.
                success = False

            elif anomaly_type == "activity_burst":
                event_type = rng.choice(
                    [
                        "login",
                        "file_access",
                        "password_change",
                    ]
                )

                # Activity bursts are created near a previous event.
                if recent_timestamps:
                    previous = rng.choice(
                        recent_timestamps[-20:]
                    )

                    timestamp = previous + timedelta(
                        seconds=rng.randint(10, 90)
                    )
                else:
                    timestamp = base_time + timedelta(
                        days=rng.randint(0, 30),
                        hours=rng.choice(NORMAL_HOURS) - 9,
                        minutes=rng.randint(0, 59),
                    )

            elif anomaly_type == "combined":
                # Combined anomalies contain multiple moderate signals.
                components = rng.sample(
                    [
                        "device",
                        "location",
                        "hour",
                        "failure",
                    ],
                    k=rng.randint(2, 3),
                )

                if "device" in components:
                    device_id = (
                        f"{user_id}_device_"
                        f"00{rng.randint(4, 8)}"
                    )

                if "location" in components:
                    unfamiliar_locations = [
                        location_name
                        for location_name in LOCATIONS
                        if location_name not in known_locations
                    ]

                    location = rng.choice(
                        unfamiliar_locations
                    )

                if "hour" in components:
                    hour = rng.choice(
                        UNUSUAL_HOURS
                    )

                if "failure" in components:
                    event_type = "login"
                    success = False

        # Normal events can occasionally contain the same individual
        # signals seen in anomalies. This is intentional.
        elif rng.random() < 0.08:
            hour = rng.choice(UNUSUAL_HOURS)

        if not is_anomalous and rng.random() < 0.03:
            device_id = f"{user_id}_device_00{rng.randint(3, 5)}"

        if not is_anomalous and rng.random() < 0.05:
            location = rng.choice(LOCATIONS)

        # If an activity-burst timestamp was not already created,
        # generate a standard timestamp.
        if (
            not is_anomalous
            or anomaly_type != "activity_burst"
            or not recent_timestamps
        ):
            day_offset = rng.randint(
                0,
                30,
            )

            minute = rng.randint(
                0,
                59,
            )

            timestamp = base_time + timedelta(
                days=day_offset,
                hours=hour - 9,
                minutes=minute,
            )

        event = {
            "user_id": user_id,
            "event_type": event_type,
            "timestamp": timestamp.isoformat(),
            "device_id": device_id,
            "location": location,
            "success": success,
            "is_anomalous": is_anomalous,
        }

        event_key = (
            event["user_id"],
            event["event_type"],
            event["timestamp"],
            event["device_id"],
            event["location"],
            event["success"],
            event["is_anomalous"],
        )

        if event_key in seen_events:
            continue

        seen_events.add(event_key)

        events.append(event)

        recent_timestamps.append(timestamp)

        if len(recent_timestamps) > 50:
            recent_timestamps.pop(0)

    # The final dataset is chronological for each user.
    events.sort(
        key=lambda event: (
            event["user_id"],
            event["timestamp"],
        )
    )

    return events


def save_events(
    events: list[dict],
    path: str | Path,
) -> None:
    """
    Save generated events as JSON.
    """

    output_path = Path(path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            events,
            file,
            indent=2,
        )