import sys
from pathlib import Path
import json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset.feature_builder import (
    FEATURE_COLUMNS,
    build_feature_dataset,
)
from src.ingestion.event_loader import load_events


INPUT_PATH = Path("data/raw/behavioral_events.json")
OUTPUT_PATH = Path("data/processed/training_features.csv")


def main() -> None:
    """Build and save TRUSTRA's ML feature dataset."""

    with INPUT_PATH.open("r", encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list):
        raise ValueError("Raw behavioral data must contain a JSON list.")

    labels = [
        record["is_anomalous"]
        for record in records
    ]

    events = load_events(INPUT_PATH)

    dataframe = build_feature_dataset(
        events=events,
        labels=labels,
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataframe.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print("=" * 70)
    print("TRUSTRA ML FEATURE DATASET")
    print("=" * 70)

    print(f"Rows: {len(dataframe)}")
    print(f"Columns: {len(dataframe.columns)}")

    print("\nFeature columns:")
    for column in FEATURE_COLUMNS:
        print(f"  - {column}")

    print("\nLabel distribution:")
    print(
        dataframe["is_anomalous"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nOutput:")
    print(OUTPUT_PATH)

    print("\nFirst 5 rows:")
    print(dataframe.head().to_string(index=False))

    print("\nDataset build complete.")


if __name__ == "__main__":
    main()