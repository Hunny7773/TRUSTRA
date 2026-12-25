from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import UUID

from sqlalchemy import inspect, select
from sqlalchemy.orm import Session

from src.data.event import BehavioralEvent
from src.db.models.alert import Alert
from src.db.models.analysis_job import EventAnalysisJob
from src.db.models.audit_log import AuditLog
from src.db.models.baseline import BehaviorBaseline
from src.db.models.event import Event
from src.db.models.risk import RiskAssessment, RiskFactor
from src.db.models.sequence_evidence import EventSequenceEvidence
from src.detection import BehavioralSequenceEngine, SequenceEvent
from src.features.baseline import UserBehaviorBaseline
from src.ml.hybrid_inference import HybridRiskInference

SEQUENCE_ENGINE_VERSION = "seq_mvp_v1"
SEQUENCE_WINDOW_MINUTES = 60
SEQUENCE_LOOKBACK_HOURS = 4


def has_sequence_evidence_table(db: Session) -> bool:
    """Safely check whether the informational sequence-evidence migration is applied."""
    try:
        return bool(inspect(db.get_bind()).has_table("event_sequence_evidences"))
    except Exception:
        return False


def _to_sequence_event(row: Event, user_external_id: str) -> SequenceEvent:
    payload = row.payload if isinstance(row.payload, dict) else {}
    raw_sess = payload.get("session_id")
    raw_auth = payload.get("auth_method")
    raw_res = payload.get("resource_id")
    raw_sens = payload.get("resource_sensitivity")
    return SequenceEvent(
        event_id=str(row.id),
        user_id=user_external_id,
        event_type=row.event_type,
        timestamp=row.timestamp.astimezone(timezone.utc),
        device_id=row.device_id,
        location=row.city or row.country,
        success=row.success,
        session_id=str(raw_sess) if raw_sess else None,
        auth_method=str(raw_auth) if raw_auth else None,
        resource_id=str(raw_res) if raw_res else None,
        resource_sensitivity=str(raw_sens) if raw_sens else None,
    )


def _run_informational_sequence(
    event: Event,
    history_rows: list[Event],
    user_external_id: str,
    db_baseline: BehaviorBaseline,
) -> dict[str, object]:
    engine = BehavioralSequenceEngine()
    cutoff = event.timestamp.astimezone(timezone.utc) - timedelta(hours=SEQUENCE_LOOKBACK_HOURS)
    bounded_history = [
        _to_sequence_event(row, user_external_id)
        for row in history_rows
        if row.timestamp.astimezone(timezone.utc) >= cutoff
    ]
    seq_event = _to_sequence_event(event, user_external_id)
    user_tz = (db_baseline.profile or {}).get("timezone") if isinstance(db_baseline.profile, dict) else None
    ctx = engine.assess_context(seq_event, user_timezone=user_tz)
    findings = engine.detect(
        seq_event,
        bounded_history,
        known_devices=set(db_baseline.known_devices),
        known_locations=set(db_baseline.known_locations),
    )
    missing: list[str] = []
    unsupported: list[str] = []
    if not ctx.device_present:
        missing.append("device_id")
    if not ctx.location_present:
        missing.append("location")
    if not ctx.session_id_present:
        missing.append("session_id")
        unsupported.extend([
            "SEQ_SESSION_USER_MISMATCH",
            "SEQ_SESSION_DEVICE_MISMATCH",
            "SEQ_ACTIVITY_AFTER_LOGOUT",
            "SEQ_ORPHAN_LOGOUT_NOVEL_CONTEXT",
        ])
    if not ctx.auth_method_present:
        missing.append("auth_method")
        unsupported.append("SEQ_AUTH_METHOD_CHANGE")
    if ctx.timezone_source != "trusted_iana_timezone":
        missing.append("user_timezone")
    if not ctx.resource_sensitivity_present:
        missing.append("resource_sensitivity")

    return {
        "engine_version": SEQUENCE_ENGINE_VERSION,
        "observation_window_minutes": SEQUENCE_WINDOW_MINUTES,
        "data_confidence": ctx.data_confidence,
        "missing_telemetry": missing,
        "unsupported_rules": unsupported,
        "findings": [
            {
                "rule_id": f.rule_id,
                "title": f.title,
                "severity": f.severity,
                "confidence": f.confidence,
                "summary": f.summary,
                "mitre_detection_strategy": f.mitre_detection_strategy,
                "ocsf_class_uid": f.ocsf_class_uid,
                "correlating_event_ids": list(f.correlating_event_ids),
                "required_fields": list(f.required_fields),
            }
            for f in findings
        ],
    }


class AnalysisFailure(Exception):
    def __init__(self, status_code: int, detail: str, *, job_status: str | None = None):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.job_status = job_status


def analyze_stored_event(
    db: Session,
    event_id: UUID,
    inference: HybridRiskInference | None,
    *,
    actor_account_id: UUID | None = None,
) -> dict[str, object]:
    """Persist one repeat-safe analysis. Caller owns transaction commit."""
    event = db.scalar(select(Event).where(Event.id == event_id).with_for_update())
    if event is None:
        raise AnalysisFailure(404, "Event not found.")

    existing = db.scalar(select(RiskAssessment).where(RiskAssessment.event_id == event.id))
    job = db.scalar(select(EventAnalysisJob).where(EventAnalysisJob.event_id == event.id))
    seq_table_ready = has_sequence_evidence_table(db)
    if existing is not None:
        if job is not None:
            job.status = "completed"
            job.completed_at = job.completed_at or datetime.now(timezone.utc)
            job.locked_at = None
            job.worker_id = None
            job.status_reason = None
            job.last_error = None
        existing_seq = None
        if seq_table_ready:
            seq_row = db.scalar(select(EventSequenceEvidence).where(EventSequenceEvidence.assessment_id == existing.id))
            if seq_row is not None:
                existing_seq = {
                    "engine_version": seq_row.engine_version,
                    "observation_window_minutes": seq_row.observation_window_minutes,
                    "data_confidence": seq_row.data_confidence,
                    "missing_telemetry": seq_row.missing_telemetry,
                    "findings": seq_row.findings,
                    "persisted": True,
                }
        if actor_account_id is not None:
            db.add(AuditLog(actor_account_id=actor_account_id, action="review_event_assessment", resource_type="event", resource_id=str(event.id), audit_metadata={"reused": True}))
        return _result(event, existing, reused=True, sequence_evidence=existing_seq)

    if inference is None:
        raise AnalysisFailure(503, "Risk model is not ready.")

    user_id = event.user.external_id
    db_baseline = db.scalar(select(BehaviorBaseline).where(BehaviorBaseline.user_id == event.user_id).with_for_update())
    baseline_version = None
    scoring_inference = inference
    if db_baseline is not None:
        if db_baseline.maturity != "mature":
            raise AnalysisFailure(422, f"Insufficient behavioral history for '{user_id}': {db_baseline.event_count} of the required enrollment events.", job_status="pending_baseline")
        try:
            source_end = datetime.fromisoformat(db_baseline.profile["last_event_at"])
        except (KeyError, TypeError, ValueError) as exc:
            raise AnalysisFailure(422, "The confirmed baseline is missing a valid source-event boundary.", job_status="pending_baseline") from exc
        if event.timestamp <= source_end:
            raise AnalysisFailure(422, "The event is not later than the baseline's latest source event; future behavior cannot be used to score historical activity.", job_status="excluded")
        current_baseline = UserBehaviorBaseline(
            user_id=user_id,
            average_failed_login_ratio=db_baseline.average_failed_login_ratio,
            average_location_anomaly=db_baseline.average_location_anomaly,
            known_devices=set(db_baseline.known_devices),
            known_locations=set(db_baseline.known_locations),
            usual_hours=set(db_baseline.usual_hours),
            event_type_rates=db_baseline.profile.get("event_type_rates", {}),
        )
        baselines = dict(inference.baselines)
        baselines[user_id] = current_baseline
        scoring_inference = HybridRiskInference(
            ml_inference=inference.ml_inference,
            fusion=inference.fusion,
            baselines=baselines,
            risk_engine=inference.risk_engine,
        )
        baseline_version = db_baseline.baseline_version
    else:
        raise AnalysisFailure(422, f"No confirmed database baseline exists for user '{user_id}'. Enroll a production baseline before analysis.", job_status="pending_baseline")

    history_rows = list(
        db.scalars(
            select(Event)
            .where(Event.user_id == event.user_id, Event.timestamp < event.timestamp)
            .order_by(Event.timestamp, Event.id)
        ).all()
    )

    def to_domain(row: Event) -> BehavioralEvent:
        return BehavioralEvent(
            user_id=user_id,
            event_type=row.event_type,
            timestamp=row.timestamp.astimezone(timezone.utc),
            device_id=row.device_id or "unknown",
            location=row.city or row.country or "unknown",
            success=row.success,
        )

    try:
        result = scoring_inference.predict_event(to_domain(event), [to_domain(row) for row in history_rows])
    except (RuntimeError, ValueError) as exc:
        raise AnalysisFailure(422, str(exc)) from exc

    # Informational-only sequence evidence: MUST NEVER modify hybrid_score, risk_level, or alert severity.
    sequence_payload = _run_informational_sequence(event, history_rows, user_id, db_baseline)

    assessment = RiskAssessment(
        event_id=event.id,
        user_id=event.user_id,
        ml_score=result.ml_anomaly_score,
        behavioral_score=result.behavioral_score,
        behavioral_deviation=result.behavioral_deviation,
        hybrid_score=result.fused_score,
        threshold=result.threshold,
        risk_level=result.behavioral_level,
        is_anomalous=result.is_anomalous,
        decision="ANOMALOUS" if result.is_anomalous else "NORMAL",
        baseline_version=baseline_version,
        model_fingerprint=getattr(inference, "artifact_fingerprint", None),
    )
    assessment.factors = [RiskFactor(factor_type="behavior", reason=reason) for reason in result.reasons]
    db.add(assessment)
    db.flush()
    if seq_table_ready:
        db.add(
            EventSequenceEvidence(
                assessment_id=assessment.id,
                event_id=event.id,
                user_id=event.user_id,
                engine_version=str(sequence_payload["engine_version"]),
                observation_window_minutes=int(sequence_payload["observation_window_minutes"]),
                data_confidence=str(sequence_payload["data_confidence"]),
                missing_telemetry=list(sequence_payload["missing_telemetry"]),
                findings=list(sequence_payload["findings"]),
            )
        )
        sequence_payload["persisted"] = True
    else:
        sequence_payload["persisted"] = False
    if result.is_anomalous:
        severity_rank = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}
        hybrid_level = "CRITICAL" if result.fused_score >= 0.85 else ("HIGH" if result.fused_score >= 0.70 else "MEDIUM")
        alert_severity = (
            result.behavioral_level
            if severity_rank.get(result.behavioral_level, 0) >= severity_rank[hybrid_level]
            else hybrid_level
        )
        db.add(Alert(
            assessment_id=assessment.id,
            user_id=event.user_id,
            title=f"{alert_severity} risk: {event.event_type}",
            description="; ".join(result.reasons)[:1000],
            severity=alert_severity,
            status="open",
        ))
    if job is not None:
        job.status = "completed"
        job.completed_at = datetime.now(timezone.utc)
        job.locked_at = None
        job.worker_id = None
        job.status_reason = None
        job.last_error = None
    if actor_account_id is not None:
        db.add(AuditLog(actor_account_id=actor_account_id, action="analyze_event", resource_type="event", resource_id=str(event.id)))
    return _result(event, assessment, reused=False, sequence_evidence=sequence_payload)


def _result(
    event: Event,
    assessment: RiskAssessment,
    *,
    reused: bool,
    sequence_evidence: dict[str, object] | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "event_id": str(event.id),
        "user_id": event.user.external_id,
        "hybrid_score": assessment.hybrid_score,
        "threshold": assessment.threshold,
        "decision": assessment.decision,
        "reasons": [factor.reason for factor in assessment.factors],
        "assessment_id": str(assessment.id),
        "baseline_version": assessment.baseline_version,
        "reused": reused,
    }
    if sequence_evidence is not None:
        payload["sequence_evidence"] = sequence_evidence
    return payload
