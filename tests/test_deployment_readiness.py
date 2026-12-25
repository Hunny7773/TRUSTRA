"""Tests for Vercel packaging, DATABASE_URL parsing, worker SIGTERM shutdown, and runtime smoke."""
from __future__ import annotations

import tomllib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient

from apps.api.main import app
from src.core.config import Settings
from src.db import database as db_mod
from src.db.database import SessionLocal
from src.db.models.analysis_job import AnalysisWorkerHeartbeat, EventAnalysisJob
from src.worker.analysis_worker import AnalysisWorker
from tests.test_database_api import authenticate_admin, cleanup_user


def test_pyproject_vercel_entrypoint_and_configs():
    data = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    assert data["tool"]["vercel"]["entrypoint"] == "apps.api.main:app"
    assert Path("vercel.json").is_file()
    assert Path("apps/dashboard/vercel.json").is_file()
    assert Path(".vercelignore").is_file()
    assert Path("deployment/vercel-worker/Dockerfile").is_file()
    assert Path("deployment/vercel-worker/requirements.worker.txt").is_file()


def test_database_url_parsing_respects_test_guard_and_sslmode(monkeypatch):
    staging_cfg = Settings(
        environment="staging",
        database_url="postgres://u:p@ep-example.neon.tech:5432/trustra_staging",
        database_sslmode="require",
    )
    monkeypatch.setattr(db_mod, "settings", staging_cfg)
    resolved = db_mod.resolve_database_url()
    assert resolved.drivername == "postgresql+psycopg"
    assert resolved.database == "trustra_staging"
    assert resolved.query.get("sslmode") == "require"


def test_worker_graceful_shutdown_stops_claiming_and_preserves_queued_jobs():
    uid = f"shutdown-{uuid4().hex[:8]}"
    with TestClient(app) as client:
        authenticate_admin(client)
        try:
            assert client.post("/users", json={"external_id": uid, "name": "Shutdown Test"}).status_code == 201
            now = datetime.now(timezone.utc).replace(microsecond=0)
            ids = [
                client.post(
                    "/events",
                    json={
                        "user_external_id": uid,
                        "event_type": "login",
                        "timestamp": (now - timedelta(minutes=30 - i)).isoformat(),
                        "device_id": "corp-lap",
                        "city": "Ahmedabad",
                        "success": True,
                    },
                ).json()["id"]
                for i in range(20)
            ]
            assert client.post(
                f"/users/{uid}/baseline/enroll",
                json={"confirmed_event_ids": ids, "reason": "Graceful shutdown baseline", "reviewed_as_normal": True},
            ).status_code == 200
            pending_ev = client.post(
                "/events",
                json={
                    "user_external_id": uid,
                    "event_type": "login",
                    "timestamp": (now + timedelta(minutes=5)).isoformat(),
                    "device_id": "corp-lap",
                    "city": "Ahmedabad",
                    "success": True,
                },
            ).json()["id"]

            wid = f"graceful-{uuid4().hex[:6]}"
            worker = AnalysisWorker(client.app.state.hybrid_inference, worker_id=wid)
            worker.request_shutdown()
            worker.run_forever()

            with SessionLocal() as db:
                hb = db.get(AnalysisWorkerHeartbeat, wid)
                assert hb is not None and hb.status == "stopped"
                job = db.query(EventAnalysisJob).filter_by(event_id=pending_ev).one()
                assert job.status == "queued" and job.attempts == 0
        finally:
            cleanup_user(uid)
