"""End-to-end integration tests for informational sequence detection in analysis_service and AnalysisWorker."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

from fastapi.testclient import TestClient

from apps.api.main import app
from src.db.database import SessionLocal
from src.db.models.alert import Alert
from src.db.models.analysis_job import EventAnalysisJob
from src.db.models.risk import RiskAssessment
from src.db.models.sequence_evidence import EventSequenceEvidence
from src.db.services import analysis_service
from src.worker.analysis_worker import AnalysisWorker
from tests.test_database_api import authenticate_admin, cleanup_user


def _enroll_clean_baseline(client: TestClient, uid: str, base_ts: datetime) -> list[str]:
    ids = []
    for i in range(20):
        resp = client.post(
            "/events",
            json={
                "user_external_id": uid,
                "event_type": "login",
                "timestamp": (base_ts - timedelta(minutes=30 - i)).isoformat(),
                "device_id": "corp-laptop",
                "city": "Ahmedabad",
                "success": True,
            },
        )
        assert resp.status_code == 201
        ids.append(resp.json()["id"])
    enrolled = client.post(
        f"/users/{uid}/baseline/enroll",
        json={"confirmed_event_ids": ids, "reason": "Clean sequence test baseline", "reviewed_as_normal": True},
    )
    assert enrolled.status_code == 200 and enrolled.json()["status"] == "mature"
    return ids


def test_informational_sequence_integration_preserves_scores_and_persists_evidence():
    uid = f"seq-int-{uuid4().hex[:8]}"
    with TestClient(app) as client:
        authenticate_admin(client)
        try:
            assert client.post("/users", json={"external_id": uid, "name": "Seq Int User"}).status_code == 201
            base = datetime(2026, 8, 1, 10, 0, tzinfo=timezone.utc)
            _enroll_clean_baseline(client, uid, base)

            # Two failed logins followed by a successful login on a novel device + novel location
            f1 = client.post(
                "/events",
                json={
                    "user_external_id": uid,
                    "event_type": "login",
                    "timestamp": (base + timedelta(minutes=5)).isoformat(),
                    "device_id": "corp-laptop",
                    "city": "Ahmedabad",
                    "success": False,
                },
            ).json()["id"]
            f2 = client.post(
                "/events",
                json={
                    "user_external_id": uid,
                    "event_type": "login",
                    "timestamp": (base + timedelta(minutes=7)).isoformat(),
                    "device_id": "corp-laptop",
                    "city": "Ahmedabad",
                    "success": False,
                },
            ).json()["id"]
            target = client.post(
                "/events",
                json={
                    "user_external_id": uid,
                    "event_type": "login",
                    "timestamp": (base + timedelta(minutes=10)).isoformat(),
                    "device_id": "rogue-device",
                    "city": "Singapore",
                    "success": True,
                },
            ).json()["id"]
            # Future event must never appear in target's sequence evidence
            future = client.post(
                "/events",
                json={
                    "user_external_id": uid,
                    "event_type": "password_change",
                    "timestamp": (base + timedelta(minutes=15)).isoformat(),
                    "device_id": "rogue-device",
                    "city": "Singapore",
                    "success": True,
                },
            ).json()["id"]

            # Measure baseline inference directly without sequence engine to prove scores match
            res = client.post(f"/events/{target}/analyze")
            assert res.status_code == 200
            body = res.json()
            seq = body["sequence_evidence"]
            assert seq["persisted"] is True
            assert seq["engine_version"] == "seq_mvp_v1"
            assert "session_id" in seq["missing_telemetry"]
            assert "SEQ_SESSION_USER_MISMATCH" in seq["unsupported_rules"]

            rule_ids = {f["rule_id"] for f in seq["findings"]}
            assert "SEQ_AUTH_FAIL_THEN_SUCCESS" in rule_ids
            assert "SEQ_NOVEL_DEVICE_AND_LOCATION" in rule_ids
            corr_ids = {cid for f in seq["findings"] for cid in f["correlating_event_ids"]}
            assert f1 in corr_ids and f2 in corr_ids
            assert future not in corr_ids

            # Reanalysis is deterministic and reuses persisted sequence evidence
            reused = client.post(f"/events/{target}/analyze")
            assert reused.status_code == 200
            assert reused.json()["reused"] is True
            assert reused.json()["hybrid_score"] == body["hybrid_score"]
            assert reused.json()["decision"] == body["decision"]
            assert reused.json()["sequence_evidence"]["findings"] == seq["findings"]

            # Verify RiskAssessment numerical scores match direct HybridRiskInference (0 score impact)
            from src.data.event import BehavioralEvent
            from src.features.baseline import UserBehaviorBaseline
            from src.ml.hybrid_inference import HybridRiskInference

            inf = client.app.state.hybrid_inference
            with SessionLocal() as db:
                row = db.query(EventSequenceEvidence).filter_by(event_id=UUID(target)).one()
                assert row.data_confidence in {"medium", "high"}
                assert len(row.findings) >= 2
                assessment = db.query(RiskAssessment).filter_by(event_id=UUID(target)).one()
                # Verify RiskFactor rows remain untouched (only behavioral factors)
                assert all(fac.factor_type == "behavior" for fac in assessment.factors)

                from src.db.models.baseline import BehaviorBaseline
                from src.db.models.event import Event
                db_bl = db.query(BehaviorBaseline).filter_by(user_id=assessment.user_id).one()
                hist_rows = db.query(Event).filter(Event.user_id == assessment.user_id, Event.timestamp < base + timedelta(minutes=10)).order_by(Event.timestamp, Event.id).all()
                cur_ev = db.get(Event, UUID(target))
                bl_map = dict(inf.baselines)
                bl_map[uid] = UserBehaviorBaseline(
                    user_id=uid,
                    known_devices=set(db_bl.known_devices),
                    known_locations=set(db_bl.known_locations),
                    usual_hours=set(db_bl.usual_hours),
                    event_type_rates=db_bl.profile.get("event_type_rates", {}),
                )
                direct_inf = HybridRiskInference(ml_inference=inf.ml_inference, fusion=inf.fusion, baselines=bl_map, risk_engine=inf.risk_engine)
                direct_res = direct_inf.predict_event(
                    BehavioralEvent(uid, cur_ev.event_type, cur_ev.timestamp.astimezone(timezone.utc), cur_ev.device_id, cur_ev.city, cur_ev.success),
                    [BehavioralEvent(uid, r.event_type, r.timestamp.astimezone(timezone.utc), r.device_id, r.city, r.success) for r in hist_rows],
                )
                assert assessment.hybrid_score == direct_res.fused_score
                assert assessment.ml_score == direct_res.ml_anomaly_score
                assert assessment.behavioral_score == direct_res.behavioral_score
                assert assessment.is_anomalous == direct_res.is_anomalous
                assert assessment.decision == ("ANOMALOUS" if direct_res.is_anomalous else "NORMAL")

            listed = client.get("/events", params={"event_id": target}).json()["items"][0]
            assert listed["assessment"]["sequence_evidence"]["engine_version"] == "seq_mvp_v1"
        finally:
            cleanup_user(uid)


def test_session_rules_only_fire_with_real_session_id_and_workers_are_safe():
    uid = f"seq-sess-{uuid4().hex[:8]}"
    with TestClient(app) as client:
        authenticate_admin(client)
        try:
            assert client.post("/users", json={"external_id": uid, "name": "Seq Sess User"}).status_code == 201
            base = datetime(2026, 8, 2, 10, 0, tzinfo=timezone.utc)
            _enroll_clean_baseline(client, uid, base)

            e_login = client.post(
                "/events",
                json={
                    "user_external_id": uid,
                    "event_type": "login",
                    "timestamp": (base + timedelta(minutes=2)).isoformat(),
                    "device_id": "corp-laptop",
                    "city": "Ahmedabad",
                    "success": True,
                    "payload": {"session_id": "sess-real-1"},
                },
            ).json()["id"]
            e_hijack = client.post(
                "/events",
                json={
                    "user_external_id": uid,
                    "event_type": "file_access",
                    "timestamp": (base + timedelta(minutes=5)).isoformat(),
                    "device_id": "other-laptop",
                    "city": "Ahmedabad",
                    "success": True,
                    "payload": {"session_id": "sess-real-1"},
                },
            ).json()["id"]

            with SessionLocal() as db:
                j1 = db.query(EventAnalysisJob.id).filter_by(event_id=UUID(e_login)).scalar()
                j2 = db.query(EventAnalysisJob.id).filter_by(event_id=UUID(e_hijack)).scalar()

            w1 = AnalysisWorker(client.app.state.hybrid_inference, worker_id=f"w1-{uuid4().hex[:6]}")
            w2 = AnalysisWorker(client.app.state.hybrid_inference, worker_id=f"w2-{uuid4().hex[:6]}")

            def _run(pair):
                worker, jid = pair
                return worker.process_one(jid)

            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(_run, [(w1, j1), (w2, j2)]))

            # Concurrent second pass trying same job IDs does nothing
            assert w1.process_one(j2) is False

            with SessionLocal() as db:
                ev_row = db.query(EventSequenceEvidence).filter_by(event_id=UUID(e_hijack)).one()
                rules = {f["rule_id"] for f in ev_row.findings}
                assert "SEQ_SESSION_DEVICE_MISMATCH" in rules
                assert ev_row.findings[0]["correlating_event_ids"] == [e_login]
        finally:
            cleanup_user(uid)


def test_sequence_persistence_gracefully_disabled_when_table_absent(monkeypatch):
    uid = f"seq-nomig-{uuid4().hex[:8]}"
    with TestClient(app) as client:
        authenticate_admin(client)
        try:
            assert client.post("/users", json={"external_id": uid, "name": "NoMig User"}).status_code == 201
            base = datetime(2026, 8, 3, 10, 0, tzinfo=timezone.utc)
            _enroll_clean_baseline(client, uid, base)

            ev_id = client.post(
                "/events",
                json={
                    "user_external_id": uid,
                    "event_type": "login",
                    "timestamp": (base + timedelta(minutes=5)).isoformat(),
                    "device_id": "corp-laptop",
                    "city": "Ahmedabad",
                    "success": True,
                },
            ).json()["id"]

            monkeypatch.setattr(analysis_service, "has_sequence_evidence_table", lambda _db: False)
            res = client.post(f"/events/{ev_id}/analyze")
            assert res.status_code == 200
            assert res.json()["sequence_evidence"]["persisted"] is False
            with SessionLocal() as db:
                assert db.query(EventSequenceEvidence).filter_by(event_id=UUID(ev_id)).count() == 0
        finally:
            cleanup_user(uid)
