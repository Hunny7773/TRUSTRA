import sys
from pathlib import Path
import json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset.generator import generate_events


def main() -> None:
    output_path = Path("data/raw/behavioral_events.json")

    all_events = []

    users = [
        "user_001",
        "user_002",
        "user_003",
        "user_004",
        "user_005",
        "user_006",
        "user_007",
        "user_008",
        "user_009",
        "user_010",
    ]

    for index, user_id in enumerate(users):
        events = generate_events(
            user_id=user_id,
            count=200,
            anomalous_ratio=0.10,
            seed=100 + index,
        )

        all_events.extend(events)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(all_events, file, indent=2)

    print(f"Generated {len(all_events)} events.")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()