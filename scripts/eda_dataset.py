from pathlib import Path

import pandas as pd


DATA_PATH = Path("data/raw/behavioral_events.json")


def load_dataset() -> pd.DataFrame:
    df = pd.read_json(DATA_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    df["hour"] = df["timestamp"].dt.hour
    df["day"] = df["timestamp"].dt.day
    df["weekday"] = df["timestamp"].dt.day_name()

    df["unusual_hour"] = df["hour"].isin([0, 1, 2, 3, 4, 5, 22, 23])
    df["unfamiliar_device"] = ~df["device_id"].str.endswith(
        ("_device_001", "_device_002")
    )

    return df


def print_section(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def main() -> None:
    df = load_dataset()

    print_section("TRUSTRA EXPLORATORY DATA ANALYSIS")

    print(f"Dataset shape: {df.shape}")
    print(f"Users: {df['user_id'].nunique()}")
    print(f"Event types: {df['event_type'].nunique()}")
    print(f"Locations: {df['location'].nunique()}")
    print(f"Devices: {df['device_id'].nunique()}")

    print_section("1. ANOMALY DISTRIBUTION")
    print(df["is_anomalous"].value_counts().to_string())
    print(f"\nOverall anomaly rate: {df['is_anomalous'].mean():.2%}")

    print_section("2. ANOMALY RATE BY USER")
    user_stats = (
        df.groupby("user_id")["is_anomalous"]
        .agg(["count", "sum", "mean"])
        .rename(columns={"sum": "anomalies", "mean": "anomaly_rate"})
        .sort_values("anomaly_rate", ascending=False)
    )
    print(user_stats.to_string())

    print_section("3. ANOMALY RATE BY EVENT TYPE")
    event_stats = (
        df.groupby("event_type")["is_anomalous"]
        .agg(["count", "mean"])
        .rename(columns={"mean": "anomaly_rate"})
        .sort_values("anomaly_rate", ascending=False)
    )
    print(event_stats.to_string())

    print_section("4. ANOMALY RATE BY LOCATION")
    location_stats = (
        df.groupby("location")["is_anomalous"]
        .agg(["count", "mean"])
        .rename(columns={"mean": "anomaly_rate"})
        .sort_values("anomaly_rate", ascending=False)
    )
    print(location_stats.to_string())

    print_section("5. ANOMALY RATE BY HOUR")
    hour_stats = (
        df.groupby("hour")["is_anomalous"]
        .agg(["count", "mean"])
        .rename(columns={"mean": "anomaly_rate"})
    )
    print(hour_stats.to_string())

    print_section("6. ANOMALY RATE BY SUCCESS")
    success_stats = (
        df.groupby("success")["is_anomalous"]
        .agg(["count", "mean"])
        .rename(columns={"mean": "anomaly_rate"})
    )
    print(success_stats.to_string())

    print_section("7. ANOMALY RATE BY UNUSUAL HOUR")
    print(
        df.groupby("unusual_hour")["is_anomalous"]
        .mean()
        .rename("anomaly_rate")
        .to_string()
    )

    print_section("8. ANOMALY RATE BY FAMILIARITY OF DEVICE")
    print(
        df.groupby("unfamiliar_device")["is_anomalous"]
        .mean()
        .rename("anomaly_rate")
        .to_string()
    )

    print_section("9. DAILY EVENT VOLUME")
    daily = df.groupby(df["timestamp"].dt.date).size()
    print(daily.to_string())

    print_section("10. DAILY ANOMALY VOLUME")
    daily_anomalies = df.groupby(df["timestamp"].dt.date)["is_anomalous"].sum()
    print(daily_anomalies.to_string())

    print_section("11. COMBINED BEHAVIORAL SIGNALS")

    signal_stats = (
        df.groupby(
            ["unusual_hour", "unfamiliar_device", "success"]
        )["is_anomalous"]
        .agg(["count", "mean"])
        .rename(columns={"mean": "anomaly_rate"})
        .sort_values("anomaly_rate", ascending=False)
    )

    print(signal_stats.to_string())

    print_section("EDA COMPLETE")


if __name__ == "__main__":
    main()