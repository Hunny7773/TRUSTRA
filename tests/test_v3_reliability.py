"""V3 reliability regression tests: baseline poisoning, out-of-order/equal timestamps,
late arrivals, and candidate artifact schema compatibility."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from apps.api.main import app
from src.data.event import BehavioralEvent
from src.db.database import SessionLocal
from src.db.models.analysis_job import EventAnalysisJob
from src.db.models.event import Event
from src.db.models.user import User
from src.db.services.baseline_service import BaselineEnrollmentError, BaselineService
from src.features.extractor import extract_event_features
from src.ml.artifacts import load_trustra_artifact
from tests.test_database_api import authenticate_admin, cleanup_user


def test_equal_timestamp_and_out_of_order_events_are_strictly_earlier_only():
    t0 = datetime(2026, 7, 15, 10, 0, tzinfo=timezone.utc)
    cur = BehavioralEvent("u1", "login", t0, "dev-1", "London", True)
    same_ts = BehavioralEvent("u1", "login", t0, "dev-evil", "Tokyo", False)
    later = BehavioralEvent("u1", "login", t0 + timedelta(seconds=1), "dev-future", "Paris", False)
    earlier = BehavioralEvent("u1", "login", t0 - timedelta(minutes=5), "dev-1", "London", True)

    feat = extract_event_features(cur, [later, same_ts, earlier])
    assert feat.failed_login_ratio == 0.0
    assert feat.recent_event_count == 1
    assert feat.device_frequency == 1.0


def test_baseline_poisoning_and_historical_event_boundary():
    uid = f"v3-poison-{uuid4().hex[:8]}"
    with TestClient(app) as client:
        authenticate_admin(client)
        try:
            assert client.post("/users", json={"external_id": uid, "name": "Poison Guard"}).status_code == 201
            base = datetime(2026, 7, 1, 9, 0, tzinfo=timezone.utc)
            normal_ids = []
            for i in range(20):
                ev = client.post(
                    "/events",
                    json={
                        "user_external_id": uid,
                        "event_type": "login",
                        "timestamp": (base + timedelta(minutes=i)).isoformat(),
                        "device_id": "corp-laptop-1",
                        "city": "London",
                        "success": True,
                    },
                )
                assert ev.status_code == 201
                normal_ids.append(ev.json()["id"])

            failed_ev = client.post(
                "/events",
                json={
                    "user_external_id": uid,
                    "event_type": "login",
                    "timestamp": (base + timedelta(minutes=25)).isoformat(),
                    "device_id": "evil-laptop",
                    "city": "UnknownCity",
                    "success": False,
                },
            )
            assert failed_ev.status_code == 201

            # Unreviewed enrollment must be rejected
            unreviewed = client.post(
                f"/users/{uid}/baseline/enroll",
                json={"confirmed_event_ids": normal_ids, "reason": "No review", "reviewed_as_normal": False},
            )
            assert unreviewed.status_code == 422

            # Failed event cannot poison baseline
            with SessionLocal() as db:
                user = db.query(User).filter_by(external_id=uid).one()
                with pytest.raises(BaselineEnrollmentError):
                    BaselineService(db).enroll(
                        user,
                        [e for e in normal_ids] + [failed_ev.json()["id"]],
                        "Attempt poisoning",
                        reviewed_as_normal=True,
                    )

            # Enroll clean baseline
            ok = client.post(
                f"/users/{uid}/baseline/enroll",
                json={"confirmed_event_ids": normal_ids, "reason": "Clean verified baseline", "reviewed_as_normal": True},
            )
            assert ok.status_code == 200 and ok.json()["status"] == "mature"

            # Late-arriving event at or before baseline source boundary is excluded
            late = client.post(
                "/events",
                json={
                    "user_external_id": uid,
                    "event_type": "login",
                    "timestamp": (base + timedelta(minutes=5)).isoformat(),
                    "device_id": "corp-laptop-1",
                    "city": "London",
                    "success": True,
                },
            )
            assert late.status_code == 201
            assert late.json()["analysis_status"] == "excluded"

            # Event after baseline boundary is queued for analysis
            after = client.post(
                "/events",
                json={
                    "user_external_id": uid,
                    "event_type": "login",
                    "timestamp": (base + timedelta(hours=2)).isoformat(),
                    "device_id": "corp-laptop-1",
                    "city": "London",
                    "success": True,
                },
            )
            assert after.status_code == 201
            assert after.json()["analysis_status"] == "queued"
        finally:
            cleanup_user(uid)


def test_active_and_candidate_artifact_schema_compatibility():
    active = load_trustra_artifact(Path("artifacts/trustra_model.joblib"))
    assert active["schema_version"] == "1.0"
    assert active["random_forest"].threshold == 0.43

    cand_path = Path("artifacts/experiments/trustra_model_v2_candidate.joblib")
    if cand_path.exists():
        cand = load_trustra_artifact(cand_path)
        assert cand["schema_version"] == "1.0"
        assert cand["score_fusion"].is_fitted
        assert cand["score_fusion"].is_configured
