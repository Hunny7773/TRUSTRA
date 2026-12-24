from datetime import datetime
from datetime import timezone
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.api.database_schemas import (
    EventCreate,
    EventListResponse,
    EventResponse,
)
from src.db.database import get_db
from src.db.exceptions import (
    EventAlreadyExistsError,
    InactiveUserError,
    UserNotFoundError,
)
from src.db.services.event_service import EventService
from src.data.event import BehavioralEvent
from src.db.models.event import Event
from src.db.models.risk import RiskAssessment, RiskFactor
from src.db.models.alert import Alert
from src.db.models.baseline import BehaviorBaseline
from src.features.baseline import UserBehaviorBaseline
from src.ml.hybrid_inference import HybridRiskInference
from src.security.auth import require_ingestion_key, require_roles


router = APIRouter(prefix="/events", tags=["Events"])


@router.post("/{event_id}/analyze")
def analyze_stored_event(event_id: UUID, request: Request, db: Session = Depends(get_db), actor=Depends(require_roles("admin", "analyst"))):
    event = db.scalar(select(Event).where(Event.id == event_id).with_for_update())
    if event is None:
        raise HTTPException(status_code=404, detail="Event not found.")
    existing = db.scalar(select(RiskAssessment).where(RiskAssessment.event_id == event.id))
    if existing is not None:
        from src.db.models.audit_log import AuditLog
        db.add(AuditLog(actor_account_id=actor.id, action="review_event_assessment", resource_type="event", resource_id=str(event.id), audit_metadata={"reused": True}))
        db.commit()
        return {"event_id": str(event.id), "user_id": event.user.external_id,
                "hybrid_score": existing.hybrid_score, "threshold": existing.threshold,
                "decision": existing.decision,
                "reasons": [factor.reason for factor in existing.factors],
                "assessment_id": str(existing.id), "baseline_version": existing.baseline_version,
                "reused": True}
    inference = getattr(request.app.state, "hybrid_inference", None)
    if inference is None:
        raise HTTPException(status_code=503, detail="Risk model is not ready.")
    user_id = event.user.external_id
    db_baseline = db.scalar(select(BehaviorBaseline).where(BehaviorBaseline.user_id == event.user_id))
    baseline_version = None
    scoring_inference = inference
    if db_baseline is not None:
        if db_baseline.maturity != "mature":
            raise HTTPException(status_code=422, detail=f"Insufficient behavioral history for '{user_id}': {db_baseline.event_count} of the required enrollment events.")
        source_end = datetime.fromisoformat(db_baseline.profile["last_event_at"])
        if event.timestamp <= source_end:
            raise HTTPException(status_code=422, detail="The event is not later than the baseline's latest source event; future behavior cannot be used to score historical activity.")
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
    elif user_id not in inference.baselines:
        raise HTTPException(status_code=422, detail=f"No model baseline exists for user '{user_id}'.")

    history_rows = db.scalars(
        select(Event)
        .where(Event.user_id == event.user_id, Event.timestamp < event.timestamp)
        .order_by(Event.timestamp)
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
        raise HTTPException(status_code=422, detail=str(exc)) from exc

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
    )
    assessment.factors = [RiskFactor(factor_type="behavior", reason=reason) for reason in result.reasons]
    db.add(assessment)
    from src.db.models.audit_log import AuditLog
    db.add(AuditLog(actor_account_id=actor.id, action="analyze_event", resource_type="event", resource_id=str(event.id)))
    if result.is_anomalous:
        db.flush()
        db.add(Alert(assessment_id=assessment.id, user_id=event.user_id, title=f"{result.behavioral_level} risk: {event.event_type}", description="; ".join(result.reasons)[:1000], severity=result.behavioral_level, status="open"))
    db.commit()
    return {"event_id": str(event.id), "user_id": user_id, "hybrid_score": result.fused_score, "threshold": result.threshold, "decision": assessment.decision, "reasons": list(result.reasons), "assessment_id": str(assessment.id), "baseline_version": baseline_version, "reused": False}


def serialize_event(event) -> EventResponse:
    assessment = event.risk_assessment
    return EventResponse(
        id=event.id,
        user_external_id=event.user.external_id,
        external_event_id=event.external_event_id,
        source=event.source,
        event_type=event.event_type,
        timestamp=event.timestamp,
        device_id=event.device_id,
        ip_address=event.ip_address,
        country=event.country,
        region=event.region,
        city=event.city,
        success=event.success,
        payload=event.payload,
        ingested_at=event.ingested_at,
        assessment=(
            {
                "score": assessment.hybrid_score,
                "decision": assessment.decision,
                "risk_level": assessment.risk_level,
                "reasons": [factor.reason for factor in assessment.factors],
            }
            if assessment is not None
            else None
        ),
    )


@router.post(
    "",
    response_model=EventResponse,
    status_code=status.HTTP_201_CREATED,
)
def ingest_event(
    payload: EventCreate,
    db: Session = Depends(get_db),
    _ingestion_key: None = Depends(require_ingestion_key),
):
    try:
        event = EventService(db).ingest(payload.model_dump())
        db.refresh(event, ["user"])
        return serialize_event(event)
    except UserNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found.",
        )
    except InactiveUserError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="User is inactive.",
        )
    except EventAlreadyExistsError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Event already exists.",
        )


@router.get("", response_model=EventListResponse)
def list_events(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    event_id: UUID | None = Query(default=None),
    assessed: bool | None = Query(default=None),
    user_external_id: str | None = Query(default=None),
    event_type: str | None = Query(default=None),
    source: str | None = Query(default=None),
    db: Session = Depends(get_db),
    _actor=Depends(require_roles("admin", "analyst", "viewer")),
):
    items, total = EventService(db).list(
        page=page,
        page_size=page_size,
        event_id=event_id,
        assessed=assessed,
        user_external_id=user_external_id,
        event_type=event_type,
        source=source,
    )

    return EventListResponse(
        items=[serialize_event(event) for event in items],
        page=page,
        page_size=page_size,
        total=total,
    )
