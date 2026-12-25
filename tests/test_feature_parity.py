"""Parity and semantic tests between training feature building and production serving."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from src.data.event import BehavioralEvent
from src.dataset.feature_builder import build_feature_dataset
from src.features.baseline import UserBehaviorBaseline
from src.features.extractor import FEATURE_SOURCE_CONTRACT, extract_event_features
from src.ml.model_data import prepare_model_data


def _ev(
    uid: str,
    event_type: str,
    ts: datetime,
    device_id: str,
    location: str,
    success: bool = True,
) -> BehavioralEvent:
    return BehavioralEvent(
        user_id=uid,
        event_type=event_type,
        timestamp=ts,
        device_id=device_id,
        location=location,
        success=success,
    )


def test_anomalous_device_and_location_do_not_enter_baseline_aware_context():
    events = [
        _ev("u1", "login", datetime(2026, 7, 1, 9, 0, tzinfo=timezone.utc), "dev-good", "London", True),
        _ev("u1", "login", datetime(2026, 7, 1, 10, 0, tzinfo=timezone.utc), "dev-evil", "Moscow", True),
        _ev("u1", "file_access", datetime(2026, 7, 1, 11, 0, tzinfo=timezone.utc), "dev-evil", "Moscow", True),
    ]
    labels = [0, 1, 1]

    # Legacy (all-history) incorrectly learns dev-evil & Moscow as "known"
    legacy_df = build_feature_dataset(events, labels, baseline_aware=False)
    assert legacy_df.iloc[2]["new_device"] == 0
    assert legacy_df.iloc[2]["location_anomaly"] == 0.0

    # Baseline-aware (normal-only) matches production BehaviorBaseline semantics
    parity_df = build_feature_dataset(events, labels, baseline_aware=True)
    assert parity_df.iloc[2]["new_device"] == 1
    assert parity_df.iloc[2]["location_anomaly"] == 1.0


def test_training_and_serving_produce_identical_feature_vectors():
    e1 = _ev("u1", "login", datetime(2026, 7, 1, 9, 0, tzinfo=timezone.utc), "dev-1", "Berlin", True)
    e2 = _ev("u1", "login", datetime(2026, 7, 1, 9, 15, tzinfo=timezone.utc), "dev-evil", "Tokyo", False)
    e3 = _ev("u1", "file_access", datetime(2026, 7, 1, 9, 25, tzinfo=timezone.utc), "dev-evil", "Tokyo", True)
    e4_future = _ev("u1", "login", datetime(2026, 7, 1, 12, 0, tzinfo=timezone.utc), "dev-future", "Sydney", True)

    train_df = build_feature_dataset(
        [e1, e2, e3, e4_future],
        [0, 1, 1, 0],
        baseline_aware=True,
        user_timezones={"u1": "Europe/Berlin"},
        use_baseline_hours=True,
    )
    train_row = train_df.iloc[2]

    # Production serving equivalent: baseline from normal-only e1, history from all prior events (e1, e2)
    serving_feat = extract_event_features(
        e3,
        [e1, e2, e4_future],  # includes future event to verify it cannot leak
        known_devices={"dev-1"},
        known_locations={"Berlin"},
        user_timezone="Europe/Berlin",
        usual_hours={11},  # 09:00 UTC in Berlin (CEST, UTC+2) is hour 11
    )

    for col, value in serving_feat.as_dict().items():
        assert train_row[col] == pytest.approx(value), f"Parity mismatch on {col}: {train_row[col]} != {value}"


def test_missing_device_and_location_do_not_create_artificial_novelty():
    hist = [_ev("u1", "login", datetime(2026, 7, 1, 9, 0, tzinfo=timezone.utc), "dev-1", "Mumbai", True)]
    missing = _ev("u1", "login", datetime(2026, 7, 1, 10, 0, tzinfo=timezone.utc), "unknown", "unknown", True)

    feat = extract_event_features(missing, hist, known_devices={"dev-1"}, known_locations={"Mumbai"})
    assert feat.new_device == 0
    assert feat.location_anomaly == 0.0
    assert feat.device_frequency == 0.0
    assert feat.location_frequency == 0.0

    baseline = UserBehaviorBaseline(
        user_id="u1",
        known_devices={"dev-1"},
        known_locations={"Mumbai"},
        usual_hours={10},
    )
    assert baseline.deviation_score(feat, device_id="unknown", location="unknown", hour=10) == 0.0


def test_trusted_timezone_dst_and_unknown_timezone_handling():
    # July (EDT = UTC-4): 02:00 UTC == 22:00 local previous day (unusual hour)
    summer = _ev("u1", "login", datetime(2026, 7, 1, 2, 0, tzinfo=timezone.utc), "dev-1", "New York", True)
    # January (EST = UTC-5): 02:00 UTC == 21:00 local previous day (not <6 and not >=22)
    winter = _ev("u1", "login", datetime(2026, 1, 15, 2, 0, tzinfo=timezone.utc), "dev-1", "New York", True)

    assert extract_event_features(summer, [], user_timezone="America/New_York").unusual_hour == 1
    assert extract_event_features(winter, [], user_timezone="America/New_York").unusual_hour == 0
    # When trusted timezone is required and missing, do NOT silently fall back to UTC hour
    assert extract_event_features(summer, [], user_timezone=None, require_trusted_timezone=True).unusual_hour == 0


def test_feature_source_contract_and_model_matrix_exclusion():
    assert "new_device" in FEATURE_SOURCE_CONTRACT
    assert FEATURE_SOURCE_CONTRACT["new_device"]["suspicious_history_allowed"] is False
    assert FEATURE_SOURCE_CONTRACT["failed_login_ratio"]["suspicious_history_allowed"] is True

    events = [_ev("u1", "login", datetime(2026, 7, 1, 9, 0, tzinfo=timezone.utc), "dev-1", "London", True)]
    df = build_feature_dataset(events, [0], baseline_aware=True)
    df["scenario"] = "normal_routine"
    df["event_id"] = "evt-1"
    df["user_timezone"] = "Europe/London"
    prepared = prepare_model_data(df)
    for forbidden in ("scenario", "event_id", "user_timezone", "user_id", "device_id", "location", "timestamp", "is_anomalous"):
        assert forbidden not in prepared.X.columns
