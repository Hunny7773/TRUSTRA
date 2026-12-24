from datetime import datetime, timedelta, timezone
from uuid import uuid4

from fastapi.testclient import TestClient
from pydantic import SecretStr

from apps.api.main import app
from src.core.config import settings
from src.db.database import SessionLocal
from src.db.models.audit_log import AuditLog
from src.db.models.user_account import AnalystSession, UserAccount
from src.db.models.user import User
from src.security.auth import hash_password, token_digest


def test_argon2_login_role_enforcement_and_revocable_session():
    email = f"auth-{uuid4().hex}@example.com"
    monitored_id = f"ingestion-{uuid4().hex}"
    with SessionLocal() as db:
        account = UserAccount(email=email, password_hash=hash_password("correct-horse-battery"), role="viewer")
        db.add(User(external_id=monitored_id, name="Ingestion Test"))
        db.add(account)
        db.commit()
        account_id = account.id
    try:
        with TestClient(app) as client:
            assert client.get("/users").status_code == 401
            assert client.post("/auth/login", json={"email": email, "password": "incorrect-password"}).status_code == 401
            logged_in = client.post("/auth/login", json={"email": email, "password": "correct-horse-battery"})
            assert logged_in.status_code == 200
            token = logged_in.json()["access_token"]
            with SessionLocal() as db:
                assert "$argon2id$" in db.get(UserAccount, account_id).password_hash
            headers = {"Authorization": f"Bearer {token}"}
            assert client.get("/auth/me", headers=headers).json()["role"] == "viewer"
            assert client.post("/users", headers=headers, json={"external_id": "forbidden", "name": "Forbidden"}).status_code == 403
            event_payload = {"user_external_id": monitored_id, "source": "test", "external_event_id": uuid4().hex,
                "event_type": "login", "timestamp": "2026-12-24T00:00:00Z", "device_id": "device", "city": "Ahmedabad", "success": True}
            assert client.post("/events", json=event_payload).status_code == 401
            assert client.post("/events", headers={"X-TRUSTRA-Ingestion-Key": "wrong"}, json=event_payload).status_code == 401
            assert client.post("/events", headers={"X-TRUSTRA-Ingestion-Key": "test-ingestion-key"}, json=event_payload).status_code == 201
            assert client.post("/auth/logout", headers=headers).status_code == 204
            assert client.get("/auth/me", headers=headers).status_code == 401
        with SessionLocal() as db:
            assert db.query(AnalystSession).filter_by(account_id=account_id, revoked_at=None).count() == 0
            assert db.query(AuditLog).filter_by(actor_account_id=account_id, action="login").count() == 1
    finally:
        with SessionLocal() as db:
            db.query(User).filter_by(external_id=monitored_id).delete()
            db.query(UserAccount).filter_by(id=account_id).delete()
            db.commit()


def test_admin_can_provision_individual_role_accounts():
    admin_email = f"admin-{uuid4().hex}@example.com"
    analyst_email = f"analyst-{uuid4().hex}@example.com"
    with SessionLocal() as db:
        admin = UserAccount(email=admin_email, password_hash=hash_password("admin-password-12345"), role="admin")
        db.add(admin)
        db.commit()
        admin_id = admin.id
    analyst_id = None
    try:
        with TestClient(app) as client:
            token = client.post("/auth/login", json={"email": admin_email, "password": "admin-password-12345"}).json()["access_token"]
            response = client.post("/auth/accounts", headers={"Authorization": f"Bearer {token}"}, json={"email": analyst_email, "password": "analyst-password-12345", "role": "analyst"})
            assert response.status_code == 201
            assert response.json()["role"] == "analyst"
            assert client.post("/auth/login", json={"email": analyst_email, "password": "analyst-password-12345"}).status_code == 200
            with SessionLocal() as db:
                analyst = db.query(UserAccount).filter_by(email=analyst_email).one()
                analyst_id = analyst.id
                assert analyst.password_hash.startswith("$argon2id$")
                assert db.query(AuditLog).filter_by(actor_account_id=admin_id, action="provision_account", resource_id=str(analyst_id)).count() == 1
    finally:
        with SessionLocal() as db:
            if analyst_id is not None:
                db.query(UserAccount).filter_by(id=analyst_id).delete()
            db.query(UserAccount).filter_by(id=admin_id).delete()
            db.commit()


def test_admin_analyst_viewer_permission_matrix():
    suffix = uuid4().hex
    accounts = {
        role: UserAccount(
            email=f"{role}-{suffix}@example.com",
            password_hash=hash_password("role-matrix-password-123"),
            role=role,
        )
        for role in ("admin", "analyst", "viewer")
    }
    external_id = f"role-matrix-{suffix}"
    with SessionLocal() as db:
        db.add_all(accounts.values())
        db.commit()
        account_ids = [account.id for account in accounts.values()]

    try:
        with TestClient(app) as client:
            for role, account in accounts.items():
                response = client.post(
                    "/auth/login",
                    json={"email": account.email, "password": "role-matrix-password-123"},
                )
                assert response.status_code == 200
                headers = {"Authorization": f"Bearer {response.json()['access_token']}"}
                assert client.get("/users", headers=headers).status_code == 200

                create_user = client.post(
                    "/users",
                    headers=headers,
                    json={"external_id": external_id, "name": "Role Matrix Test"},
                )
                provision_account = client.post(
                    "/auth/accounts",
                    headers=headers,
                    json={
                        "email": f"new-{role}-{suffix}@example.com",
                        "password": "provision-password-123",
                        "role": "viewer",
                    },
                )
                if role == "admin":
                    assert create_user.status_code == 201
                    assert provision_account.status_code == 201
                else:
                    assert create_user.status_code == 403
                    assert provision_account.status_code == 403
    finally:
        with SessionLocal() as db:
            db.query(User).filter_by(external_id=external_id).delete()
            db.query(UserAccount).filter(UserAccount.id.in_(account_ids)).delete(synchronize_session=False)
            db.query(UserAccount).filter(UserAccount.email.like(f"new-%-{suffix}@example.com")).delete(synchronize_session=False)
            db.commit()


def test_admin_can_manage_accounts_sessions_and_audit():
    suffix = uuid4().hex
    admin = UserAccount(email=f"manager-{suffix}@example.com", password_hash=hash_password("manager-password-123"), role="admin")
    analyst = UserAccount(email=f"managed-{suffix}@example.com", password_hash=hash_password("managed-password-123"), role="analyst")
    viewer = UserAccount(email=f"reader-{suffix}@example.com", password_hash=hash_password("reader-password-123"), role="viewer")
    with SessionLocal() as db:
        db.add_all([admin, analyst, viewer])
        db.commit()
        admin_id, analyst_id, viewer_id = admin.id, analyst.id, viewer.id

    try:
        with TestClient(app) as client:
            def sign_in(account: UserAccount, password: str) -> dict[str, str]:
                result = client.post("/auth/login", json={"email": account.email, "password": password})
                assert result.status_code == 200
                return {"Authorization": f"Bearer {result.json()['access_token']}"}

            admin_headers = sign_in(admin, "manager-password-123")
            analyst_headers = sign_in(analyst, "managed-password-123")
            viewer_headers = sign_in(viewer, "reader-password-123")

            accounts = client.get("/auth/accounts?page_size=100", headers=admin_headers)
            assert accounts.status_code == 200
            managed = next(row for row in accounts.json()["items"] if row["id"] == str(analyst_id))
            assert managed["active_sessions"] == 1
            assert client.get("/auth/accounts", headers=analyst_headers).status_code == 403
            assert client.get("/auth/accounts", headers=viewer_headers).status_code == 403

            sessions = client.get(f"/auth/accounts/{analyst_id}/sessions", headers=admin_headers)
            assert sessions.status_code == 200
            assert sessions.json()["items"][0]["status"] == "active"
            assert "token_hash" not in sessions.json()["items"][0]

            revoked = client.post(f"/auth/accounts/{analyst_id}/sessions/revoke", headers=admin_headers)
            assert revoked.status_code == 200 and revoked.json()["revoked_sessions"] == 1
            assert client.get("/auth/me", headers=analyst_headers).status_code == 401

            updated = client.patch(f"/auth/accounts/{analyst_id}", headers=admin_headers, json={"role": "viewer"})
            assert updated.status_code == 200 and updated.json()["role"] == "viewer"
            assert client.patch(f"/auth/accounts/{admin_id}", headers=admin_headers, json={"status": "inactive"}).status_code == 409

            audit = client.get(f"/audit?actor_id={admin_id}", headers=admin_headers)
            assert audit.status_code == 200
            assert {row["action"] for row in audit.json()["items"]} >= {"login", "revoke_analyst_sessions", "update_analyst_account"}
            assert client.get("/audit", headers=viewer_headers).status_code == 403
    finally:
        with SessionLocal() as db:
            db.query(UserAccount).filter(UserAccount.id.in_([admin_id, analyst_id, viewer_id])).delete(synchronize_session=False)
            db.commit()


def test_expired_session_is_rejected():
    token = "expired-session-test-token"
    account = UserAccount(email=f"expired-{uuid4().hex}@example.com", password_hash=hash_password("expired-password-123"), role="viewer")
    with SessionLocal() as db:
        db.add(account)
        db.flush()
        account_id = account.id
        db.add(AnalystSession(account_id=account_id, token_hash=token_digest(token),
                              expires_at=datetime.now(timezone.utc) - timedelta(seconds=1)))
        db.commit()
    try:
        with TestClient(app) as client:
            response = client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
            assert response.status_code == 401
    finally:
        with SessionLocal() as db:
            db.query(UserAccount).filter_by(id=account_id).delete()
            db.commit()


def test_event_ingestion_fails_closed_without_configured_key(monkeypatch):
    monkeypatch.setattr(settings, "ingestion_api_key", SecretStr(""))
    with TestClient(app) as client:
        response = client.post("/events", json={
            "user_external_id": "not-written", "event_type": "login",
            "timestamp": "2026-12-24T00:00:00Z", "success": True,
        })
    assert response.status_code == 503
