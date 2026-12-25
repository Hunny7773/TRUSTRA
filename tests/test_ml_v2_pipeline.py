"""Tests for v2 synthetic generator reproducibility and multi-track evaluation integrity."""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from src.data.event import BehavioralEvent
from src.dataset.feature_builder import build_feature_dataset
from src.dataset.generator_v2 import generate_dataset_v2
from src.ml.evaluation_tracks import build_user_disjoint_folds, compute_detailed_metrics


def test_generator_v2_reproducible_and_diverse():
    r1, p1 = generate_dataset_v2(num_users=15, events_per_user=60, days=30, enrollment_days=10, seed=77)
    r2, p2 = generate_dataset_v2(num_users=15, events_per_user=60, days=30, enrollment_days=10, seed=77)

    assert r1 == r2
    assert len(p1) == 15
    assert len(r1) == 900
    assert len({p.primary_location for p in p1}) >= 5
    assert len({p.timezone_name for p in p1}) >= 4
    assert len({str(r["scenario"]) for r in r1 if r["is_anomalous"]}) >= 5
    assert len({str(r["event_id"]) for r in r1}) == len(r1)


def test_user_disjoint_folds_have_zero_overlap_and_strict_enrollment_boundary():
    records, personas = generate_dataset_v2(num_users=15, events_per_user=50, days=30, enrollment_days=10, seed=99)
    tz_map = {p.user_id: p.timezone_name for p in personas}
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
    df = build_feature_dataset(events, [bool(r["is_anomalous"]) for r in records], baseline_aware=True, user_timezones=tz_map)
    folds = build_user_disjoint_folds(df, n_folds=5, enrollment_cutoff="2026-07-11T00:00:00Z", seed=42)

    assert len(folds) == 5
    for fold in folds:
        tu, vu, eu = set(fold.train_users), set(fold.val_users), set(fold.test_users)
        assert not (tu & vu)
        assert not (tu & eu)
        assert not (vu & eu)
        if not fold.test_enroll_df.empty and not fold.test_eval_df.empty:
            assert fold.test_enroll_df["timestamp"].max() < fold.test_eval_df["timestamp"].min()


def test_detailed_metrics_includes_f2_and_alert_rate():
    m = compute_detailed_metrics(
        y_true=[0, 0, 1, 1],
        scores=[0.1, 0.8, 0.4, 0.9],
        threshold=0.5,
    )
    assert m["tp"] == 1 and m["fp"] == 1 and m["fn"] == 1 and m["tn"] == 1
    assert m["precision"] == 0.5
    assert m["recall"] == 0.5
    assert m["f1"] == 0.5
    assert m["f2"] == 0.5
    assert m["alert_rate"] == 0.5
