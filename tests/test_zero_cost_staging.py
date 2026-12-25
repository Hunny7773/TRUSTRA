"""Tests for zero-cost Vercel staging features: one-time bootstrap, 503 DB handling, auth distinction, and request-triggered analysis."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker

from apps.api.main import DATABASE_UNAVAILABLE_MESSAGE, app
from scripts.configure_neon_staging import REQUIRED_TABLES, StagingTargetError, validate_staging_dsn
from scripts.provision_admin import BootstrapError, bootstrap_initial_admin, load_neon_link
from src.core.config import settings
from src.db.database import Base, DATABASE_URL, SessionLocal
from src.db.models.alert import Alert
from src.db.models.analysis_job import EventAnalysisJob
from src.db.models.audit_log import AuditLog
from src.db.models.risk import RiskAssessment
from src.db.models.sequence_evidence import EventSequenceEvidence
from src.db.models.user import User
from src.db.models.user_account import AnalystSession, UserAccount
from src.security.auth import hash_password, token_digest
from tests.test_database_api import authenticate_admin, cleanup_user


def test_initial_admin_bootstrap_is_one_time_and_concurrent_safe():
    schema_name = f"bootstrap_test_{uuid4().hex[:10]}"
    schema_engine = create_engine(
        DATABASE_URL,
        execution_options={"schema_translate_map": {None: schema_name}},
    )
    try:
        with schema_engine.begin() as conn:
            conn.execute(text(f'CREATE SCHEMA "{schema_name}"'))
            Base.metadata.create_all(conn, tables=[User.__table__, UserAccount.__table__, AnalystSession.__table__, AuditLog.__table__])

        ScopedSession = sessionmaker(bind=schema_engine, autoflush=False, autocommit=False, expire_on_commit=False)

        def try_bootstrap(email: str) -> str:
            try:
                with ScopedSession.begin() as db:
                    acc = bootstrap_initial_admin(db, email, "strong-bootstrap-pass-123")
                    return f"ok:{acc.email}"
            except BootstrapError as exc:
                return f"blocked:{exc}"

        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(
                pool.map(
                    try_bootstrap,
                    ["first-admin@example.com", "second-admin@example.com"],
                )
            )
        assert sum(1 for item in outcomes if item.startswith("ok:")) == 1
        assert sum(1 for item in outcomes if item.startswith("blocked:")) == 1

        with ScopedSession() as db:
            admins = db.query(UserAccount).filter_by(role="admin").all()
            assert len(admins) == 1
            assert admins[0].status == "active"
            assert admins[0].password_hash.startswith("$argon2id$")
            assert db.query(AuditLog).filter_by(action="provision_initial_admin").count() == 1

        second = try_bootstrap("another@example.com")
        assert second.startswith("blocked:Initial bootstrap is disabled")
    finally:
        with schema_engine.begin() as conn:
            conn.execute(text(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE'))
        schema_engine.dispose()


def test_database_unavailable_returns_503_with_cors_and_no_secrets(monkeypatch):
    def broken_get_db():
        raise OperationalError("SELECT 1", {}, Exception("connection refused postgresql://secret_user:secret_pw@host/db"))

    from src.db import database as db_mod
    app.dependency_overrides[db_mod.get_db] = broken_get_db
    try:
        with TestClient(app) as client:
            origin = "http://localhost:5173"
            res_login = client.post(
                "/auth/login",
                headers={"Origin": origin},
                json={"email": "admin@example.com", "password": "some-password-123"},
            )
            assert res_login.status_code == 503
            assert res_login.json() == {"detail": DATABASE_UNAVAILABLE_MESSAGE}
            assert res_login.headers.get("access-control-allow-origin") == origin
            assert "secret_pw" not in res_login.text

            res_me = client.get(
                "/auth/me",
                headers={"Origin": origin, "Authorization": "Bearer deadbeef"},
            )
            assert res_me.status_code == 503
            assert res_me.json() == {"detail": DATABASE_UNAVAILABLE_MESSAGE}
            assert res_me.headers.get("access-control-allow-origin") == origin
    finally:
        app.dependency_overrides.pop(db_mod.get_db, None)


def test_auth_distinguishes_wrong_password_disabled_revoked_and_expired():
    suffix = uuid4().hex[:8]
    active_email = f"active-{suffix}@example.com"
    disabled_email = f"disabled-{suffix}@example.com"
    revoked_token = f"revoked-{suffix}"
    expired_token = f"expired-{suffix}"

    with SessionLocal() as db:
        active_acc = UserAccount(email=active_email, password_hash=hash_password("valid-password-1234"), role="analyst", status="active")
        disabled_acc = UserAccount(email=disabled_email, password_hash=hash_password("disabled-password-123"), role="viewer", status="inactive")
        db.add_all([active_acc, disabled_acc])
        db.flush()
        active_id, disabled_id = active_acc.id, disabled_acc.id
        now = datetime.now(timezone.utc)
        db.add_all([
            AnalystSession(account_id=active_id, token_hash=token_digest(revoked_token), expires_at=now + timedelta(hours=1), revoked_at=now),
            AnalystSession(account_id=active_id, token_hash=token_digest(expired_token), expires_at=now - timedelta(minutes=1)),
        ])
        db.commit()

    try:
        with TestClient(app) as client:
            assert client.post("/auth/login", json={"email": active_email, "password": "wrong-password"}).status_code == 401
            # Wrong password on disabled account still gives 401 to prevent status enumeration
            assert client.post("/auth/login", json={"email": disabled_email, "password": "wrong-password"}).status_code == 401
            # Valid password on disabled account distinguishes 403 disabled
            disabled_resp = client.post("/auth/login", json={"email": disabled_email, "password": "disabled-password-123"})
            assert disabled_resp.status_code == 403
            assert "disabled" in disabled_resp.json()["detail"].lower()

            revoked_me = client.get("/auth/me", headers={"Authorization": f"Bearer {revoked_token}"})
            assert revoked_me.status_code == 401
            assert "revoked" in revoked_me.json()["detail"].lower()

            expired_me = client.get("/auth/me", headers={"Authorization": f"Bearer {expired_token}"})
            assert expired_me.status_code == 401
            assert "expired" in expired_me.json()["detail"].lower()

            # Sign in -> logout -> sign in again cleanly
            first_login = client.post("/auth/login", json={"email": active_email, "password": "valid-password-1234"})
            assert first_login.status_code == 200
            token_one = first_login.json()["access_token"]
            assert client.post("/auth/logout", headers={"Authorization": f"Bearer {token_one}"}).status_code == 204
            assert client.get("/auth/me", headers={"Authorization": f"Bearer {token_one}"}).status_code == 401

            second_login = client.post("/auth/login", json={"email": active_email, "password": "valid-password-1234"})
            assert second_login.status_code == 200
            assert client.get("/auth/me", headers={"Authorization": f"Bearer {second_login.json()['access_token']}"}).status_code == 200
    finally:
        with SessionLocal() as db:
            db.query(UserAccount).filter(UserAccount.id.in_([active_id, disabled_id])).delete(synchronize_session=False)
            db.commit()


def test_request_triggered_analysis_and_admin_retry_end_to_end(monkeypatch):
    user_id = f"req-trig-{uuid4().hex[:8]}"
    analyst_email = f"analyst-retry-{uuid4().hex[:6]}@example.com"
    monkeypatch.setattr(settings, "analysis_mode", "request_triggered")
    monkeypatch.setattr(settings, "ingestion_api_key", SecretStr("staging-smoke-key"))

    with SessionLocal() as db:
        analyst = UserAccount(email=analyst_email, password_hash=hash_password("analyst-pass-1234"), role="analyst", status="active")
        db.add(analyst)
        db.commit()
        analyst_id = analyst.id

    with TestClient(app) as client:
        authenticate_admin(client)
        try:
            health = client.get("/health")
            assert health.status_code == 200 and health.json()["analysis_mode"] == "request_triggered"

            assert client.post("/users", json={"external_id": user_id, "name": "Zero Cost Staging User"}).status_code == 201
            now = datetime.now(timezone.utc).replace(microsecond=0)

            # Event before mature baseline MUST remain pending_baseline (never forced!)
            baseline_ids: list[str] = []
            for idx in range(20):
                ev = client.post(
                    "/events",
                    headers={"X-TRUSTRA-Ingestion-Key": "staging-smoke-key"},
                    json={
                        "user_external_id": user_id,
                        "external_event_id": f"{user_id}-base-{idx}",
                        "event_type": "login",
                        "timestamp": (now - timedelta(minutes=30 - idx)).isoformat(),
                        "device_id": "corp-laptop",
                        "city": "Ahmedabad",
                        "success": True,
                    },
                )
                assert ev.status_code == 201
                assert ev.json()["analysis_status"] == "pending_baseline"
                assert ev.json()["assessment"] is None
                baseline_ids.append(ev.json()["id"])

            # Duplicate external_event_id and invalid ingestion key checks
            dup = client.post(
                "/events",
                headers={"X-TRUSTRA-Ingestion-Key": "staging-smoke-key"},
                json={
                    "user_external_id": user_id,
                    "external_event_id": f"{user_id}-base-0",
                    "event_type": "login",
                    "timestamp": now.isoformat(),
                    "device_id": "corp-laptop",
                    "city": "Ahmedabad",
                    "success": True,
                },
            )
            assert dup.status_code == 409
            bad_key = client.post(
                "/events",
                headers={"X-TRUSTRA-Ingestion-Key": "wrong-key"},
                json={
                    "user_external_id": user_id,
                    "event_type": "login",
                    "timestamp": now.isoformat(),
                    "success": True,
                },
            )
            assert bad_key.status_code == 401

            # Enroll mature baseline
            enrolled = client.post(
                f"/users/{user_id}/baseline/enroll",
                json={"confirmed_event_ids": baseline_ids, "reason": "Confirmed normal staging baseline", "reviewed_as_normal": True},
            )
            assert enrolled.status_code == 200 and enrolled.json()["status"] == "mature"

            # Subsequent suspicious event AFTER baseline runs bounded inline analysis
            suspicious_ts = (now + timedelta(days=1)).replace(hour=2, minute=0, second=0)
            suspicious = client.post(
                "/events",
                headers={"X-TRUSTRA-Ingestion-Key": "staging-smoke-key"},
                json={
                    "user_external_id": user_id,
                    "external_event_id": f"{user_id}-anom-1",
                    "event_type": "password_change",
                    "timestamp": suspicious_ts.isoformat(),
                    "device_id": "unknown-device-99",
                    "city": "Singapore",
                    "success": False,
                },
            )
            assert suspicious.status_code == 201
            body = suspicious.json()
            assert body["analysis_status"] == "completed"
            assert body["assessment"] is not None
            assert body["assessment"]["decision"] == "ANOMALOUS"
            assert body["assessment"]["model_fingerprint"] == client.app.state.hybrid_inference.artifact_fingerprint
            assert body["assessment"]["sequence_evidence"] is not None

            with SessionLocal() as db:
                assert db.query(RiskAssessment).filter_by(event_id=body["id"]).count() == 1
                assert db.query(Alert).filter(Alert.assessment.has(event_id=body["id"])).count() == 1
                assert db.query(EventSequenceEvidence).filter_by(event_id=body["id"]).count() == 1

            ops = client.get("/operations/analysis")
            assert ops.status_code == 200
            assert ops.json()["analysis_mode"] == "request_triggered"
            assert ops.json()["jobs"]["completed"] >= 1

            # Simulate a failed job and a queued job, then verify Admin retry & non-Admin 403
            monkeypatch.setattr(settings, "analysis_mode", "worker")
            queued_ev = client.post(
                "/events",
                headers={"X-TRUSTRA-Ingestion-Key": "staging-smoke-key"},
                json={
                    "user_external_id": user_id,
                    "external_event_id": f"{user_id}-queued-1",
                    "event_type": "login",
                    "timestamp": (suspicious_ts + timedelta(minutes=10)).isoformat(),
                    "device_id": "corp-laptop",
                    "city": "Ahmedabad",
                    "success": True,
                },
            )
            assert queued_ev.status_code == 201 and queued_ev.json()["analysis_status"] == "queued"

            failed_ev = client.post(
                "/events",
                headers={"X-TRUSTRA-Ingestion-Key": "staging-smoke-key"},
                json={
                    "user_external_id": user_id,
                    "external_event_id": f"{user_id}-failed-1",
                    "event_type": "login",
                    "timestamp": (suspicious_ts + timedelta(minutes=15)).isoformat(),
                    "device_id": "corp-laptop",
                    "city": "Ahmedabad",
                    "success": True,
                },
            )
            assert failed_ev.status_code == 201
            with SessionLocal.begin() as db:
                fjob = db.query(EventAnalysisJob).filter_by(event_id=failed_ev.json()["id"]).one()
                fjob.status = "failed"
                fjob.attempts = 5
                fjob.last_error = "Simulated transient failure"

            analyst_token = client.post("/auth/login", json={"email": analyst_email, "password": "analyst-pass-1234"}).json()["access_token"]
            forbidden_retry = client.post(
                "/operations/analysis/retry",
                headers={"Authorization": f"Bearer {analyst_token}"},
                json={"max_jobs": 5, "include_failed": True, "user_external_id": user_id},
            )
            assert forbidden_retry.status_code == 403

            retried = client.post(
                "/operations/analysis/retry",
                json={"max_jobs": 5, "include_failed": True, "user_external_id": user_id},
            )
            assert retried.status_code == 200
            rjson = retried.json()
            assert rjson["reset_failed"] == 1
            assert rjson["attempted"] == 2
            assert rjson["completed"] == 2
        finally:
            cleanup_user(user_id)
            with SessionLocal() as db:
                db.query(UserAccount).filter_by(id=analyst_id).delete()
                db.commit()


def test_validate_staging_dsn_blocks_local_and_protected_dbs():
    import pytest

    for bad_dsn in (
        "",
        "postgresql://user:pass@localhost:5432/trustra_staging",
        "postgresql://user:pass@127.0.0.1:5432/trustra_staging",
        "postgresql://user:pass@ep-demo.aws.neon.tech/trustra",
        "postgresql://user:pass@ep-demo.aws.neon.tech/trustra_test",
    ):
        with pytest.raises(StagingTargetError):
            validate_staging_dsn(bad_dsn)

    parsed = validate_staging_dsn("postgres://user:pass@ep-demo.ap-southeast-1.aws.neon.tech/trustra_staging")
    assert parsed.drivername == "postgresql+psycopg"
    assert parsed.database == "trustra_staging"
    assert parsed.query.get("sslmode") == "require"
    assert len(REQUIRED_TABLES) == 13


def test_load_neon_link_reads_org_project_branch(tmp_path):
    (tmp_path / ".neon").write_text(
        '{"orgId": "org-demo-1", "projectId": "proj-demo-2", "branch": "production"}',
        encoding="utf-8",
    )
    assert load_neon_link(tmp_path) == ("org-demo-1", "proj-demo-2", "production")
