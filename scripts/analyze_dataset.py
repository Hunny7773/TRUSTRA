from pathlib import Path

import pandas as pd


DATA_PATH = Path("data/raw/behavioral_events.json")


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_json(
        DATA_PATH,
        orient="records",
    )

    required_columns = {
        "user_id",
        "event_type",
        "timestamp",
        "device_id",
        "location",
        "success",
        "is_anomalous",
    }

    missing_columns = required_columns - set(df.columns)

    print("=" * 60)
    print("TRUSTRA DATASET QUALITY REPORT")
    print("=" * 60)

    print(f"\nDataset shape: {df.shape}")
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")

    print("\nColumns:")
    for column in df.columns:
        print(f"  - {column}")

    print("\nMissing required columns:")
    print(
        "  None"
        if not missing_columns
        else f"  {sorted(missing_columns)}"
    )

    print("\nMissing values:")
    print(df.isna().sum().to_string())

    print(f"\nDuplicate rows: {df.duplicated().sum()}")

    print("\nUnique users:")
    print(df["user_id"].nunique())

    print("\nEvents per user:")
    print(df["user_id"].value_counts().sort_index().to_string())

    print("\nEvent types:")
    print(df["event_type"].value_counts().to_string())

    print("\nLocations:")
    print(df["location"].value_counts().to_string())

    print("\nSuccess distribution:")
    print(df["success"].value_counts().to_string())

    print("\nAnomaly label distribution:")
    print(df["is_anomalous"].value_counts().to_string())

    anomaly_rate = df["is_anomalous"].mean()

    print(
        f"\nAnomaly rate: {anomaly_rate:.2%}"
    )

    print("\nTimestamp range:")
    timestamps = pd.to_datetime(df["timestamp"])

    print(f"  Earliest: {timestamps.min()}")
    print(f"  Latest:   {timestamps.max()}")

    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))

    print("\n" + "=" * 60)
    print("DATASET CHECK COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()