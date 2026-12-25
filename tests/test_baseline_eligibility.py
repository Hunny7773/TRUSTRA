"""Feature-specific baseline eligibility, insufficient-evidence, and poisoning tests."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from apps.api.main import app
from src.db.database import SessionLocal
from src.db.models.baseline import BehaviorBaselineVersion
from src.db.models.risk import RiskAssessment
from src.db.models.user import User
from src.db.services.baseline_service import BaselineEnrollmentError, BaselineService
from tests.test_database_api import authenticate_admin, cleanup_user


def test_feature_specific_baseline_eligibility_and_insufficient_evidence():
    uid = f"elig-{uuid4().hex[:8]}"
    with TestClient(app) as client:
        authenticate_admin(client)
        try:
            assert client.post("/users", json={"external_id": uid, "name": "Eligibility User"}).status_code == 201
            base = datetime(2026, 7, 5, 9, 0, tzinfo=timezone.utc)

            # 1. File access only (no login attempts) -> status = no_login_attempts
            file_ids = []
            for i in range(20):
                ev = client.post(
                    "/events",
                    json={
                        "user_external_id": uid,
                        "event_type": "file_access",
                        "timestamp": (base + timedelta(minutes=i)).isoformat(),
                        "device_id": "corp-lap-1",
                        "city": "London",
                        "success": True,
                    },
                )
                assert ev.status_code == 201
                file_ids.append(ev.json()["id"])

            b1 = client.post(
                f"/users/{uid}/baseline/enroll",
                json={"confirmed_event_ids": file_ids, "reason": "Confirmed file operations", "reviewed_as_normal": True},
            )
            assert b1.status_code == 200
            assert b1.json()["failure_rate_status"] == "no_login_attempts"
            assert b1.json()["profile"]["login_failure_stats"]["measured_rate"] is None

            # 2. Failed file operation (confirmed benign failure) must NOT become a failed login
            failed_file = client.post(
                "/events",
                json={
                    "user_external_id": uid,
                    "event_type": "file_access",
                    "timestamp": (base + timedelta(minutes=21)).isoformat(),
                    "device_id": "corp-lap-fail",
                    "city": "Paris",
                    "success": False,
                },
            ).json()["id"]

            # 3. 2 successful logins -> insufficient_observations (< 5 login attempts)
            login_ok_ids = []
            for i in range(2):
                ev = client.post(
                    "/events",
                    json={
                        "user_external_id": uid,
                        "event_type": "login",
                        "timestamp": (base + timedelta(minutes=25 + i)).isoformat(),
                        "device_id": "corp-lap-1",
                        "city": "London",
                        "success": True,
                    },
                )
                login_ok_ids.append(ev.json()["id"])

            b2 = client.post(
                f"/users/{uid}/baseline/enroll",
                json={
                    "confirmed_event_ids": file_ids + login_ok_ids,
                    "confirmed_benign_failure_ids": [failed_file],
                    "reason": "Two logins plus benign file error",
                    "reviewed_as_normal": True,
                },
            )
            assert b2.status_code == 200
            prof2 = b2.json()["profile"]
            assert b2.json()["failure_rate_status"] == "insufficient_observations"
            assert prof2["login_failure_stats"]["failed_logins"] == 0
            assert prof2["operation_failure_stats"]["failed_operations"] == 1
            assert "corp-lap-fail" not in prof2["device_counts"]
            assert "Paris" not in prof2["location_counts"]

            # 4. 3 more logins including 1 confirmed benign login typo -> total 5 logins => measured rate 0.2
            more_ok = []
            for i in range(2):
                more_ok.append(
                    client.post(
                        "/events",
                        json={
                            "user_external_id": uid,
                            "event_type": "login",
                            "timestamp": (base + timedelta(minutes=30 + i)).isoformat(),
                            "device_id": "corp-lap-1",
                            "city": "London",
                            "success": True,
                        },
                    ).json()["id"]
                )
            typo_fail = client.post(
                "/events",
                json={
                    "user_external_id": uid,
                    "event_type": "login",
                    "timestamp": (base + timedelta(minutes=35)).isoformat(),
                    "device_id": "typo-untrusted-dev",
                    "city": "Berlin",
                    "success": False,
                },
            ).json()["id"]

            b3 = client.post(
                f"/users/{uid}/baseline/enroll",
                json={
                    "confirmed_event_ids": file_ids + login_ok_ids + more_ok,
                    "confirmed_benign_failure_ids": [typo_fail],
                    "reason": "Five logins with one benign typo",
                    "reviewed_as_normal": True,
                },
            )
            assert b3.status_code == 200
            prof3 = b3.json()["profile"]
            assert b3.json()["failure_rate_status"] == "measured"
            assert prof3["login_failure_stats"]["login_attempts"] == 5
            assert prof3["login_failure_stats"]["failed_logins"] == 1
            assert prof3["login_failure_stats"]["measured_rate"] == 0.2
            # Confirmed benign failed login must NOT add its device or location to trusted baseline
            assert "typo-untrusted-dev" not in prof3["device_counts"]
            assert "Berlin" not in prof3["location_counts"]
            # Hours must include the confirmed benign typo hour
            assert prof3["total_reviewed_events"] == 25
            assert prof3["event_count"] == 24

            # 5. Suspicious/anomalous event cannot enter even via confirmed_benign_failure_ids
            suspicious_fail = client.post(
                "/events",
                json={
                    "user_external_id": uid,
                    "event_type": "login",
                    "timestamp": (base + timedelta(minutes=40)).isoformat(),
                    "device_id": "evil-dev",
                    "city": "Moscow",
                    "success": False,
                },
            ).json()["id"]
            with SessionLocal() as db:
                user_row = db.query(User).filter_by(external_id=uid).one()
                db.add(
                    RiskAssessment(
                        event_id=UUID(suspicious_fail),
                        user_id=user_row.id,
                        ml_score=0.95,
                        behavioral_score=0.8,
                        behavioral_deviation=1.0,
                        hybrid_score=0.95,
                        threshold=0.9,
                        risk_level="HIGH",
                        is_anomalous=True,
                        decision="ANOMALOUS",
                    )
                )
                db.commit()

            rejected = client.post(
                f"/users/{uid}/baseline/enroll",
                json={
                    "confirmed_event_ids": file_ids,
                    "confirmed_benign_failure_ids": [suspicious_fail],
                    "reason": "Must reject anomalous failure",
                    "reviewed_as_normal": True,
                },
            )
            assert rejected.status_code == 422

            # 6. Provenance preserved in BehaviorBaselineVersion
            with SessionLocal() as db:
                versions = db.query(BehaviorBaselineVersion).order_by(BehaviorBaselineVersion.version.desc()).all()
                assert versions[0].version == 3
                assert typo_fail in versions[0].source_event_ids
        finally:
            cleanup_user(uid)
