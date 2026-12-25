"""Generate the versioned TRUSTRA v2 synthetic experimental dataset without touching v1 data."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.event import BehavioralEvent
from src.dataset.feature_builder import build_feature_dataset
from src.dataset.generator_v2 import GENERATOR_VERSION, generate_dataset_v2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--users", type=int, default=60)
    parser.add_argument("--events-per-user", type=int, default=180)
    parser.add_argument("--days", type=int, default=60)
    parser.add_argument("--enrollment-days", type=int, default=21)
    parser.add_argument("--anomalous-ratio", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "data" / "experiments" / "v2_synthetic")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    records, personas = generate_dataset_v2(
        num_users=args.users,
        events_per_user=args.events_per_user,
        days=args.days,
        enrollment_days=args.enrollment_days,
        anomalous_ratio=args.anomalous_ratio,
        seed=args.seed,
    )

    raw_path = out_dir / "behavioral_events_v2.json"
    raw_path.write_text(json.dumps(records, indent=2), encoding="utf-8")

    # Convert to BehavioralEvent list preserving exact order & metadata separately
    events = [
        BehavioralEvent(
            user_id=str(r["user_id"]),
            event_type=str(r["event_type"]),
            timestamp=datetime.fromisoformat(str(r["timestamp"])).astimezone(timezone.utc),
            device_id=str(r["device_id"]),
            location=str(r["location"]),
            success=bool(r["success"]),
        )
        for r in records
    ]
    labels = [bool(r["is_anomalous"]) for r in records]
    user_tz_map = {p.user_id: p.timezone_name for p in personas}

    # Baseline-aware features matching production serving semantics (normal-only known_devices/locations)
    feat_df = build_feature_dataset(
        events,
        labels,
        baseline_aware=True,
        user_timezones=user_tz_map,
        use_baseline_hours=True,
    )

    # Attach provenance metadata (strictly excluded from model feature matrix by model_data.py)
    sorted_records = sorted(records, key=lambda r: (datetime.fromisoformat(str(r["timestamp"])).astimezone(timezone.utc), str(r["user_id"])))
    feat_df["event_id"] = [str(r["event_id"]) for r in sorted_records]
    feat_df["scenario"] = [str(r["scenario"]) for r in sorted_records]
    feat_df["user_timezone"] = [str(r["user_timezone"]) for r in sorted_records]
    feat_df["role"] = [str(r["role"]) for r in sorted_records]
    feat_df["generator_version"] = GENERATOR_VERSION

    feat_path = out_dir / "features_v2_baseline_aware.csv"
    feat_df.to_csv(feat_path, index=False)

    manifest = {
        "generator_version": GENERATOR_VERSION,
        "seed": args.seed,
        "num_users": args.users,
        "events_per_user": args.events_per_user,
        "total_events": len(records),
        "days": args.days,
        "enrollment_days": args.enrollment_days,
        "anomalous_ratio_config": args.anomalous_ratio,
        "anomalous_count": int(feat_df["is_anomalous"].sum()),
        "normal_count": int((feat_df["is_anomalous"] == 0).sum()),
        "positive_prevalence": float(feat_df["is_anomalous"].mean()),
        "raw_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        "features_sha256": hashlib.sha256(feat_path.read_bytes()).hexdigest(),
        "note": "SYNTHETIC DATA ONLY. Enrollment relies on synthetic normal labels as proxy for analyst approval.",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
