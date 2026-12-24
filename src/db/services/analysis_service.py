from __future__ import annotations

from datetime import datetime, timezone
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.data.event import BehavioralEvent
from src.db.models.alert import Alert
from src.db.models.analysis_job import EventAnalysisJob
from src.db.models.audit_log import AuditLog
from src.db.models.baseline import BehaviorBaseline
from src.db.models.event import Event
from src.db.models.risk import RiskAssessment, RiskFactor
from src.features.baseline import UserBehaviorBaseline
from src.ml.hybrid_inference import HybridRiskInference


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
    if existing is not None:
        if job is not None:
            job.status = "completed"
            job.completed_at = job.completed_at or datetime.now(timezone.utc)
            job.locked_at = None
            job.worker_id = None
            job.status_reason = None
            job.last_error = None
        if actor_account_id is not None:
            db.add(AuditLog(actor_account_id=actor_account_id, action="review_event_assessment", resource_type="event", resource_id=str(event.id), audit_metadata={"reused": True}))
        return _result(event, existing, reused=True)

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

    history_rows = db.scalars(
        select(Event)
        .where(Event.user_id == event.user_id, Event.timestamp < event.timestamp)
        .order_by(Event.timestamp, Event.id)
    ).all()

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
    if result.is_anomalous:
        db.add(Alert(
            assessment_id=assessment.id,
            user_id=event.user_id,
            title=f"{result.behavioral_level} risk: {event.event_type}",
            description="; ".join(result.reasons)[:1000],
            severity=result.behavioral_level,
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
    return _result(event, assessment, reused=False)


def _result(event: Event, assessment: RiskAssessment, *, reused: bool) -> dict[str, object]:
    return {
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
