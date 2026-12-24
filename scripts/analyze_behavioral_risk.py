from __future__ import annotations

import sys
from pathlib import Path

from collections import defaultdict

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.features.baseline import UserBehaviorBaseline
from src.features.behavioral_features import BehavioralFeatures
from src.models.risk_engine import RiskEngine


TRAIN_PATH = "data/processed/train.csv"
VALIDATION_PATH = "data/processed/validation.csv"
TEST_PATH = "data/processed/test.csv"


FEATURE_COLUMNS = [
    "failed_login_ratio",
    "new_device",
    "unusual_hour",
    "location_anomaly",
    "sensitive_resource_access",
    "time_since_previous_event",
    "recent_event_count",
    "device_frequency",
    "location_frequency",
]


def row_to_features(row: pd.Series) -> BehavioralFeatures:
    return BehavioralFeatures(
        failed_login_ratio=float(row["failed_login_ratio"]),
        new_device=int(row["new_device"]),
        unusual_hour=int(row["unusual_hour"]),
        location_anomaly=float(row["location_anomaly"]),
        sensitive_resource_access=int(
            row["sensitive_resource_access"]
        ),
        time_since_previous_event=float(
            row["time_since_previous_event"]
        ),
        recent_event_count=int(row["recent_event_count"]),
        device_frequency=float(row["device_frequency"]),
        location_frequency=float(row["location_frequency"]),
    )


def build_training_baselines(
    training: pd.DataFrame,
) -> dict[str, UserBehaviorBaseline]:
    """
    Build one baseline per user using TRAINING data only.

    Only normal training events are allowed to update the baseline.
    """

    baselines: dict[str, UserBehaviorBaseline] = {}

    training = training.sort_values(
        by="timestamp",
        kind="mergesort",
    )

    for _, row in training.iterrows():
        user_id = str(row["user_id"])

        baseline = baselines.setdefault(
            user_id,
            UserBehaviorBaseline(user_id=user_id),
        )

        if int(row["is_anomalous"]) != 0:
            continue

        features = row_to_features(row)

        baseline.update(
            features,
            device_id=str(row["device_id"]),
            location=str(row["location"]),
            hour=pd.Timestamp(row["timestamp"]).hour,
        )

    return baselines


def calculate_behavioral_scores(
    dataframe: pd.DataFrame,
    baselines: dict[str, UserBehaviorBaseline],
    risk_engine: RiskEngine,
) -> pd.DataFrame:
    """
    Calculate behavioral TRUSTRA risk for each row.

    Baselines remain frozen after TRAIN construction.
    """

    results = []

    for _, row in dataframe.iterrows():
        user_id = str(row["user_id"])

        if user_id not in baselines:
            raise RuntimeError(
                f"No training baseline exists for user: {user_id}"
            )

        baseline = baselines[user_id]
        features = row_to_features(row)

        timestamp = pd.Timestamp(row["timestamp"])

        deviation = baseline.deviation_score(
            features,
            device_id=str(row["device_id"]),
            location=str(row["location"]),
            hour=timestamp.hour,
        )

        assessment = risk_engine.assess(
            features,
            deviation_score=deviation,
        )

        results.append(
            {
                "user_id": user_id,
                "timestamp": timestamp,
                "behavioral_score": assessment.score,
                "behavioral_level": assessment.level,
                "is_anomalous": int(row["is_anomalous"]),
            }
        )

    return pd.DataFrame(results)


def print_report(
    name: str,
    results: pd.DataFrame,
) -> None:
    print("\n" + "=" * 90)
    print(name)
    print("=" * 90)

    print(f"Rows: {len(results)}")
    print(
        f"Anomalies: "
        f"{int(results['is_anomalous'].sum())}"
    )

    print(
        f"Score min: "
        f"{results['behavioral_score'].min():.4f}"
    )
    print(
        f"Score max: "
        f"{results['behavioral_score'].max():.4f}"
    )
    print(
        f"Score mean: "
        f"{results['behavioral_score'].mean():.4f}"
    )
    print(
        f"Score median: "
        f"{results['behavioral_score'].median():.4f}"
    )

    print("\nRisk levels:")
    print(
        results["behavioral_level"]
        .value_counts()
        .sort_index()
        .to_string()
    )


def main() -> None:
    training = pd.read_csv(TRAIN_PATH)
    validation = pd.read_csv(VALIDATION_PATH)
    test = pd.read_csv(TEST_PATH)

    baselines = build_training_baselines(training)

    print("=" * 90)
    print("TRAINING BASELINES")
    print("=" * 90)
    print(f"Users with baselines: {len(baselines)}")

    for user_id, baseline in sorted(baselines.items()):
        print(
            f"{user_id}: "
            f"devices={len(baseline.known_devices)}, "
            f"locations={len(baseline.known_locations)}, "
            f"usual_hours={sorted(baseline.usual_hours)}"
        )

    risk_engine = RiskEngine()

    validation_results = calculate_behavioral_scores(
        validation,
        baselines,
        risk_engine,
    )

    test_results = calculate_behavioral_scores(
        test,
        baselines,
        risk_engine,
    )

    print_report(
        "VALIDATION BEHAVIORAL RISK",
        validation_results,
    )

    print_report(
        "TEST BEHAVIORAL RISK",
        test_results,
    )


if __name__ == "__main__":
    main()