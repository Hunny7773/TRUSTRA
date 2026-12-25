from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from uuid import uuid4
import pytest

from fastapi.testclient import TestClient

from apps.api.main import app
from src.db.database import SessionLocal
from src.db.models.alert import Alert
from src.db.models.audit_log import AuditLog
from src.db.models.event import Event
from src.db.models.risk import RiskAssessment
from src.db.models.user import User
from src.db.services.baseline_service import BaselineService
from src.db.models.user_account import UserAccount
from src.db.models.analysis_job import EventAnalysisJob
from src.security.auth import hash_password
from src.worker.analysis_worker import AnalysisWorker

BASELINE_HEADERS = {"X-TRUSTRA-Baseline-Approval": "test-baseline-token"}


def authenticate_admin(client: TestClient) -> None:
    email = "database-api-test@example.com"
    with SessionLocal() as db:
        account = db.query(UserAccount).filter_by(email=email).first()
        if account is None:
            account = UserAccount(email=email, password_hash=hash_password("database-test-password-123"), role="admin")
            db.add(account)
            db.commit()
    token = client.post("/auth/login", json={"email": email, "password": "database-test-password-123"}).json()["access_token"]
    client.headers.update({
        "Authorization": f"Bearer {token}",
        "X-TRUSTRA-Ingestion-Key": "test-ingestion-key",
    })


@pytest.fixture(autouse=True)
def clean_test_admin():
    yield
    with SessionLocal() as db:
        db.query(UserAccount).filter_by(email="database-api-test@example.com").delete()
        db.commit()


def cleanup_user(external_id: str) -> None:
    with SessionLocal() as db:
        user_ids = db.query(User.id).filter(User.external_id == external_id)
        db.query(Event).filter(Event.user_id.in_(user_ids)).delete(synchronize_session=False)
        db.query(User).filter(User.external_id == external_id).delete(synchronize_session=False)
        db.commit()


def test_user_and_event_flow():
    external_id = f"test-{uuid4().hex}"
    with TestClient(app) as client:
        authenticate_admin(client)
        try:
            user = client.post("/users", json={"external_id": external_id, "name": "TRUSTRA Test User"})
            assert user.status_code == 201
            assert client.post("/users", json={"external_id": external_id, "name": "Duplicate User"}).status_code == 409
            update = client.patch(f"/users/{external_id}", json={"name": "TRUSTRA Updated User"})
            assert update.status_code == 200
            with SessionLocal() as db:
                assert db.query(AuditLog).filter_by(action="create_monitored_user", resource_id=user.json()["id"]).count() == 1
                assert db.query(AuditLog).filter_by(action="update_monitored_user", resource_id=user.json()["id"]).count() == 1
            event_payload = {"user_external_id": external_id, "external_event_id": uuid4().hex,
                "source": "test", "event_type": "login", "timestamp": datetime.now(timezone.utc).isoformat(),
                "device_id": "test-device", "city": "Ahmedabad", "success": True}
            naive_event = {**event_payload, "external_event_id": uuid4().hex, "timestamp": "2026-12-24T00:00:00"}
            assert client.post("/events", json=naive_event).status_code == 422
            event = client.post("/events", json=event_payload)
            assert event.status_code == 201
            assert event.json()["analysis_status"] == "pending_baseline"
            assert "analyst-approved baseline" in event.json()["analysis_detail"]
            with SessionLocal() as db:
                job_id = db.query(EventAnalysisJob.id).filter_by(event_id=event.json()["id"]).scalar()
            worker = AnalysisWorker(client.app.state.hybrid_inference, worker_id=f"cold-start-{uuid4().hex}")
            assert worker.process_one(job_id) is False
            with SessionLocal() as db:
                job = db.get(EventAnalysisJob, job_id)
                assert job.status == "pending_baseline" and job.attempts == 0
            assert client.post("/events", json=event_payload).status_code == 409
            assert event.json()["user_external_id"] == external_id
            related = client.get("/events", params={"event_id": event.json()["id"]})
            assert related.status_code == 200 and [row["id"] for row in related.json()["items"]] == [event.json()["id"]]
            history = client.get(f"/users/{external_id}/events")
            assert history.status_code == 200 and history.json()["total"] == 1
        finally:
            cleanup_user(external_id)


def test_analysis_baseline_errors_idempotency_and_alert_review():
    user_id = "user_001"
    other_user = f"no-baseline-{uuid4().hex}"
    with TestClient(app) as client:
        authenticate_admin(client)
        try:
            cleanup_user(user_id)
            assert client.post("/users", json={"external_id": user_id, "name": "Analysis Test"}).status_code == 201
            now = datetime.now(timezone.utc).replace(microsecond=0)
            confirmed_ids = []
            for offset in range(20, 0, -1):
                confirmed = client.post("/events", json={"user_external_id": user_id, "event_type": "login",
                    "timestamp": (now - timedelta(minutes=offset)).isoformat(), "device_id": "device_001", "city": "Ahmedabad", "success": True})
                assert confirmed.status_code == 201
                confirmed_ids.append(confirmed.json()["id"])
            enrolled = client.post(f"/users/{user_id}/baseline/enroll", json={"reviewed_as_normal": True, "confirmed_event_ids": confirmed_ids, "reason": "Verified test enrollment baseline"})
            assert enrolled.status_code == 200 and enrolled.json()["status"] == "mature"
            earlier = client.post("/events", json={"user_external_id": user_id, "event_type": "login",
                "timestamp": (now - timedelta(minutes=5)).isoformat(), "device_id": "device_001", "city": "Ahmedabad", "success": True})
            target = client.post("/events", json={"user_external_id": user_id, "event_type": "password_change",
                "timestamp": now.isoformat(), "device_id": "new-device", "city": "New York", "success": False})
            later = client.post("/events", json={"user_external_id": user_id, "event_type": "file_access",
                "timestamp": (now + timedelta(minutes=5)).isoformat(), "device_id": "future-device", "city": "London", "success": False})
            assert all(response.status_code == 201 for response in (earlier, target, later))

            analyze_path = f"/events/{target.json()['id']}/analyze"
            with ThreadPoolExecutor(max_workers=2) as pool:
                responses = list(pool.map(lambda _: client.post(analyze_path), range(2)))
            assert all(response.status_code == 200 for response in responses), [response.text for response in responses]
            first = next(response for response in responses if not response.json()["reused"])
            repeat = next(response for response in responses if response.json()["reused"])
            assert repeat.json()["assessment_id"] == first.json()["assessment_id"]
            with SessionLocal() as db:
                assert db.query(RiskAssessment).filter_by(event_id=target.json()["id"]).count() == 1
                alert = db.query(Alert).filter_by(assessment_id=first.json()["assessment_id"]).first()
                if alert is None:
                    account = db.query(User).filter_by(external_id=user_id).one()
                    alert = Alert(assessment_id=first.json()["assessment_id"], user_id=account.id,
                                  title="Test review", description="Test alert", severity="HIGH", status="open")
                    db.add(alert)
                    db.commit()
                    db.refresh(alert)
                alert_id = str(alert.id)
            assessed_events = client.get("/events", params={"assessed": "true"})
            assert assessed_events.status_code == 200
            assessed_ids = {row["id"] for row in assessed_events.json()["items"]}
            assert target.json()["id"] in assessed_ids
            assert earlier.json()["id"] not in assessed_ids
            assert client.post(f"/events/{uuid4()}/analyze").status_code == 404

            assert client.post("/users", json={"external_id": other_user, "name": "No Baseline"}).status_code == 201
            no_baseline_event = client.post("/events", json={"user_external_id": other_user, "event_type": "login",
                "timestamp": now.isoformat(), "device_id": "d", "city": "Somewhere", "success": True})
            assert client.post(f"/events/{no_baseline_event.json()['id']}/analyze").status_code == 422
            with SessionLocal() as db:
                job_id = db.query(EventAnalysisJob.id).filter_by(event_id=no_baseline_event.json()["id"]).scalar()
            assert not AnalysisWorker(client.app.state.hybrid_inference, worker_id=f"test-worker-{uuid4().hex}").process_one(job_id)
            with SessionLocal() as db:
                waiting_job = db.get(EventAnalysisJob, job_id)
                assert waiting_job.status == "pending_baseline" and waiting_job.attempts == 0

            alerts = client.get("/alerts")
            assert alerts.status_code == 200 and any(item["id"] == alert_id for item in alerts.json())
            related_alert = next(item for item in alerts.json() if item["id"] == alert_id)
            assert related_alert["event_id"] == target.json()["id"]
            ack = client.patch(f"/alerts/{alert_id}", json={"status": "acknowledged"})
            assert ack.status_code == 200 and ack.json()["status"] == "acknowledged"
            resolved = client.patch(f"/alerts/{alert_id}", json={"status": "resolved"})
            assert resolved.status_code == 200 and resolved.json()["status"] == "resolved"
        finally:
            cleanup_user(user_id)
            cleanup_user(other_user)


def test_confirmed_baseline_enrollment_versions_drift_and_poisoning():
    user_id = f"baseline-{uuid4().hex}"
    with TestClient(app) as client:
        authenticate_admin(client)
        try:
            assert client.post("/users", json={"external_id": user_id, "name": "Baseline Test"}).status_code == 201
            assert client.get(f"/users/{user_id}/baseline").json()["status"] == "onboarding"
            start = datetime.now(timezone.utc).replace(microsecond=0)
            def add_batch(device: str, city: str, event_type: str = "login") -> list[str]:
                event_ids = []
                for index in range(20):
                    response = client.post("/events", json={"user_external_id": user_id, "source": "baseline-test",
                        "event_type": event_type if index % 2 == 0 else "file_access",
                        "timestamp": (start + timedelta(days=1 if device == "new-device" else 0, minutes=index)).isoformat(),
                        "device_id": device, "city": city, "success": True})
                    assert response.status_code == 201
                    event_ids.append(response.json()["id"])
                return event_ids
            first_ids = add_batch("known-device", "Ahmedabad")
            unconfirmed = client.post(
                f"/users/{user_id}/baseline/enroll",
                json={"confirmed_event_ids": first_ids, "reason": "Missing normal review confirmation"},
                headers=BASELINE_HEADERS,
            )
            assert unconfirmed.status_code == 422
            later_event = client.post("/events", json={"user_external_id": user_id, "source": "baseline-test",
                "event_type": "login", "timestamp": (start + timedelta(days=1)).isoformat(),
                "device_id": "known-device", "city": "Ahmedabad", "success": True})
            assert later_event.status_code == 201 and later_event.json()["analysis_status"] == "pending_baseline"
            partial = client.post(f"/users/{user_id}/baseline/enroll", json={"reviewed_as_normal": True, "confirmed_event_ids": first_ids[:5], "reason": "Initial small sample"}, headers=BASELINE_HEADERS)
            assert partial.status_code == 200 and partial.json()["status"] == "insufficient_history"
            with SessionLocal() as db:
                waiting = db.query(EventAnalysisJob).filter(EventAnalysisJob.event_id.in_(first_ids)).all()
                assert len(waiting) == 20 and all(job.status == "pending_baseline" for job in waiting)
            enrolled = client.post(f"/users/{user_id}/baseline/enroll", json={"reviewed_as_normal": True, "confirmed_event_ids": first_ids, "reason": "Initial confirmed activity"}, headers=BASELINE_HEADERS)
            assert enrolled.status_code == 200 and enrolled.json()["status"] == "mature"
            with SessionLocal() as db:
                source_jobs = db.query(EventAnalysisJob).filter(EventAnalysisJob.event_id.in_(first_ids)).all()
                assert all(job.status == "excluded" for job in source_jobs)
                assert all("at or before" in job.status_reason for job in source_jobs)
                later_job = db.query(EventAnalysisJob).filter_by(event_id=later_event.json()["id"]).one()
                assert later_job.status == "queued" and later_job.status_reason is None
            assert enrolled.json()["version"] == 2
            assert client.get(f"/users/{user_id}/baseline/versions").json()[0]["version"] == 2
            next_ids = add_batch("new-device", "Mumbai")
            with SessionLocal() as db:
                queued = db.query(EventAnalysisJob).filter(EventAnalysisJob.event_id.in_(next_ids)).all()
                assert all(job.status == "queued" for job in queued)
            updated = client.post(f"/users/{user_id}/baseline/enroll", json={"reviewed_as_normal": True, "confirmed_event_ids": next_ids, "reason": "Approved drift update"}, headers=BASELINE_HEADERS)
            assert updated.status_code == 200 and updated.json()["version"] == 3
            assert updated.json()["drift_detected"] is True
            with SessionLocal() as db:
                source_jobs = db.query(EventAnalysisJob).filter(EventAnalysisJob.event_id.in_(next_ids)).all()
                assert all(job.status == "excluded" for job in source_jobs)
                later_job = db.query(EventAnalysisJob).filter_by(event_id=later_event.json()["id"]).one()
                assert later_job.status == "excluded"
            historical = client.post(f"/events/{first_ids[-1]}/analyze")
            assert historical.status_code == 422
            next_event = client.post("/events", json={"user_external_id": user_id, "source": "baseline-test", "event_type": "login",
                "timestamp": (start + timedelta(days=2)).isoformat(), "device_id": "new-device", "city": "Mumbai", "success": True})
            assert next_event.status_code == 201
            scored = client.post(f"/events/{next_event.json()['id']}/analyze")
            assert scored.status_code == 200 and scored.json()["baseline_version"] == 3
            bad = client.post("/events", json={"user_external_id": user_id, "source": "baseline-test", "event_type": "login",
                "timestamp": (start + timedelta(days=2)).isoformat(), "device_id": "attacker", "city": "Unknown", "success": False})
            flagged = client.post("/events", json={"user_external_id": user_id, "source": "baseline-test", "event_type": "file_access",
                "timestamp": (start + timedelta(days=2, minutes=1)).isoformat(), "device_id": "known-device", "city": "Ahmedabad", "success": True})
            with SessionLocal() as db:
                account = db.query(User).filter_by(external_id=user_id).one()
                db.add(RiskAssessment(event_id=flagged.json()["id"], user_id=account.id, ml_score=0.99,
                    behavioral_score=0.9, behavioral_deviation=0.8, hybrid_score=0.95, threshold=0.9,
                    risk_level="HIGH", is_anomalous=True, decision="ANOMALOUS"))
                db.commit()
            rejected = client.post(f"/users/{user_id}/baseline/enroll", json={"reviewed_as_normal": True, "confirmed_event_ids": next_ids + [bad.json()["id"], flagged.json()["id"]], "reason": "Reject suspicious activity"}, headers=BASELINE_HEADERS)
            assert rejected.status_code == 422
            assert client.get(f"/users/{user_id}/baseline").json()["version"] == 3
        finally:
            cleanup_user(user_id)


def test_analysis_worker_completes_job_and_records_model_fingerprint():
    user_id = f"worker-{uuid4().hex}"
    with TestClient(app) as client:
        authenticate_admin(client)
        try:
            assert client.post("/users", json={"external_id": user_id, "name": "Worker Test"}).status_code == 201
            now = datetime.now(timezone.utc).replace(microsecond=0)
            event_ids = []
            for offset in range(20, 0, -1):
                event = client.post("/events", json={"user_external_id": user_id, "event_type": "login",
                    "timestamp": (now - timedelta(minutes=offset)).isoformat(), "device_id": "known-device", "city": "Ahmedabad", "success": True})
                assert event.status_code == 201
                event_ids.append(event.json()["id"])
            enrolled = client.post(f"/users/{user_id}/baseline/enroll", json={"reviewed_as_normal": True, "confirmed_event_ids": event_ids, "reason": "Confirmed worker test events"})
            assert enrolled.status_code == 200 and enrolled.json()["status"] == "mature"
            target = client.post("/events", json={"user_external_id": user_id, "event_type": "password_change",
                "timestamp": (now + timedelta(days=1)).replace(hour=2).isoformat(), "device_id": "new-device", "city": "Singapore", "success": False})
            assert target.status_code == 201
            with SessionLocal() as db:
                job_id = db.query(EventAnalysisJob.id).filter_by(event_id=target.json()["id"]).scalar()
            worker = AnalysisWorker(client.app.state.hybrid_inference, worker_id=f"test-worker-{uuid4().hex}")
            worker.heartbeat()
            assert worker.process_one(job_id)
            with SessionLocal() as db:
                job = db.get(EventAnalysisJob, job_id)
                assessment = db.query(RiskAssessment).filter_by(event_id=target.json()["id"]).one()
                assert job.status == "completed" and job.attempts == 1
                assert assessment.model_fingerprint == client.app.state.hybrid_inference.artifact_fingerprint
                assert assessment.is_anomalous is True
                assert db.query(Alert).filter_by(assessment_id=assessment.id).count() == 1
                baseline_version = assessment.baseline_version
            listed_event = client.get("/events", params={"event_id": target.json()["id"]}).json()["items"][0]
            assert listed_event["assessment"]["model_fingerprint"] == client.app.state.hybrid_inference.artifact_fingerprint
            assert listed_event["assessment"]["baseline_version"] == baseline_version
            operations = client.get("/operations/analysis")
            assert operations.status_code == 200
            assert operations.json()["jobs"]["completed"] >= 1
            assert len(operations.json()["active_workers"]) >= 1
        finally:
            cleanup_user(user_id)


def test_concurrent_baseline_updates_are_serialized_and_versioned():
    user_id = f"baseline-race-{uuid4().hex}"
    with TestClient(app) as client:
        authenticate_admin(client)
        try:
            assert client.post("/users", json={"external_id": user_id, "name": "Concurrent Baseline"}).status_code == 201
            start = datetime.now(timezone.utc).replace(microsecond=0)
            event_ids = []
            for index in range(20):
                response = client.post("/events", json={"user_external_id": user_id, "event_type": "login",
                    "timestamp": (start + timedelta(minutes=index)).isoformat(), "device_id": "stable-device", "city": "Ahmedabad", "success": True})
                assert response.status_code == 201
                event_ids.append(response.json()["id"])

            def update(reason: str) -> int:
                with SessionLocal() as db:
                    user = db.query(User).filter_by(external_id=user_id).one()
                    baseline, _ = BaselineService(db).enroll(user, event_ids, reason, reviewed_as_normal=True)
                    db.commit()
                    return baseline.baseline_version

            with ThreadPoolExecutor(max_workers=2) as pool:
                versions = list(pool.map(update, ["Concurrent approved update A", "Concurrent approved update B"]))
            assert sorted(versions) == [1, 2]
            history = client.get(f"/users/{user_id}/baseline/versions")
            assert sorted(row["version"] for row in history.json()) == [1, 2]
        finally:
            cleanup_user(user_id)


def test_server_side_user_search_filter_and_sort():
    token = uuid4().hex[:8]
    ids = [f"search-{token}-a", f"search-{token}-b", f"search-{token}-c"]
    with TestClient(app) as client:
        authenticate_admin(client)
        try:
            assert client.post("/users", json={"external_id": ids[0], "name": f"Alpha {token}", "email": f"alpha-{token}@example.com"}).status_code == 201
            assert client.post("/users", json={"external_id": ids[1], "name": f"Beta {token}", "email": f"beta-{token}@example.com"}).status_code == 201
            assert client.post("/users", json={"external_id": ids[2], "name": f"Gamma {token}", "email": f"gamma-{token}@example.com"}).status_code == 201
            assert client.post(f"/users/{ids[2]}/deactivate").status_code == 200

            page_one = client.get("/users", params={"search": token, "page": 1, "page_size": 2, "sort_by": "name", "sort_dir": "asc"})
            assert page_one.status_code == 200
            assert page_one.json()["total"] == 3
            assert [row["external_id"] for row in page_one.json()["items"]] == [ids[0], ids[1]]

            page_two = client.get("/users", params={"search": token, "page": 2, "page_size": 2, "sort_by": "name", "sort_dir": "asc"})
            assert page_two.status_code == 200
            assert page_two.json()["total"] == 3
            assert [row["external_id"] for row in page_two.json()["items"]] == [ids[2]]

            by_email = client.get("/users", params={"search": f"beta-{token}@example.com"})
            assert by_email.status_code == 200
            assert by_email.json()["total"] == 1
            assert by_email.json()["items"][0]["external_id"] == ids[1]

            active_only = client.get("/users", params={"search": token, "status": "active"})
            assert active_only.status_code == 200
            assert active_only.json()["total"] == 2
            assert {row["external_id"] for row in active_only.json()["items"]} == {ids[0], ids[1]}
        finally:
            for external_id in ids:
                cleanup_user(external_id)
