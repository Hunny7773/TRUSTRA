from __future__ import annotations

import sys
from pathlib import Path


import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.event import BehavioralEvent
from src.ml.artifacts import load_hybrid_inference
from src.ml.hybrid_inference import HybridRiskInference


ARTIFACT_PATH = Path(
    "artifacts/trustra_model.joblib"
)

TRAIN_PATH = "data/processed/train.csv"
TEST_PATH = "data/processed/test.csv"


def dataframe_to_event(row: pd.Series) -> BehavioralEvent:
    return BehavioralEvent(
        user_id=str(row["user_id"]),
        event_type=str(row["event_type"]),
        timestamp=pd.Timestamp(
            row["timestamp"]
        ).to_pydatetime(),
        device_id=str(row["device_id"]),
        location=str(row["location"]),
        success=bool(row["success"]),
    )


def main() -> None:
    print("=" * 90)
    print("TRUSTRA SAVED-ARTIFACT INFERENCE")
    print("=" * 90)

    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError(
            f"Artifact not found: {ARTIFACT_PATH}"
        )

    # ---------------------------------------------------------
    # 1. LOAD — NO TRAINING
    # ---------------------------------------------------------
    ml_inference, fusion, baselines = (
        load_hybrid_inference(
            ARTIFACT_PATH
        )
    )

    print("\nArtifact loaded successfully.")
    print(
        f"RF threshold: "
        f"{ml_inference.model.threshold:.2f}"
    )
    print(
        f"Fusion weights: "
        f"{dict(fusion.config.weights)}"
    )
    print(
        f"Fusion threshold: "
        f"{fusion.config.threshold:.2f}"
    )
    print(
        f"Loaded user baselines: "
        f"{len(baselines)}"
    )

    # ---------------------------------------------------------
    # 2. BUILD A HYBRID INFERENCE ENGINE
    # ---------------------------------------------------------
    inference = HybridRiskInference(
        ml_inference=ml_inference,
        fusion=fusion,
        baselines=baselines,
    )

    # ---------------------------------------------------------
    # 3. LOAD HISTORICAL EVENTS
    # ---------------------------------------------------------
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    train["timestamp"] = pd.to_datetime(
        train["timestamp"]
    )
    test["timestamp"] = pd.to_datetime(
        test["timestamp"]
    )

    all_data = pd.concat(
        [train, test],
        ignore_index=True,
    ).sort_values(
        "timestamp",
        kind="mergesort",
    ).reset_index(
        drop=True
    )

    # Pick the latest test event.
    test_sorted = test.sort_values(
        "timestamp",
        kind="mergesort",
    )

    current_row = test_sorted.iloc[-1]

    current_event = dataframe_to_event(
        current_row
    )

    # Only events before the current event
    # belonging to the same user are history.
    history_rows = all_data[
        (all_data["user_id"] == current_row["user_id"])
        & (
            all_data["timestamp"]
            < current_row["timestamp"]
        )
    ]

    history = [
        dataframe_to_event(row)
        for _, row in history_rows.iterrows()
    ]

    # ---------------------------------------------------------
    # 4. INFERENCE
    # ---------------------------------------------------------
    result = inference.predict_event(
        current_event,
        history,
    )

    print("\n" + "=" * 90)
    print("INFERENCE RESULT")
    print("=" * 90)

    print(
        f"User:                {current_event.user_id}"
    )
    print(
        f"Event:               {current_event.event_type}"
    )
    print(
        f"Timestamp:           {current_event.timestamp}"
    )
    print(
        f"ML anomaly score:    {result.ml_anomaly_score:.6f}"
    )
    print(
        f"ML anomaly decision: {result.ml_anomalous}"
    )
    print(
        f"Behavioral score:    {result.behavioral_score:.4f}"
    )
    print(
        f"Baseline deviation:  {result.behavioral_deviation:.4f}"
    )
    print(
        f"Behavioral level:    {result.behavioral_level}"
    )
    print(
        f"Hybrid score:        {result.fused_score:.6f}"
    )
    print(
        f"Hybrid threshold:    {result.threshold:.6f}"
    )
    print(
        f"Final anomaly:       {result.is_anomalous}"
    )

    print("\nReasons:")
    for reason in result.reasons:
        print(f"  - {reason}")

    print("\n" + "=" * 90)
    print("SUCCESS — NO RETRAINING WAS PERFORMED")
    print("=" * 90)


if __name__ == "__main__":
    main()