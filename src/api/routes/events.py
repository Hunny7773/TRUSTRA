from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from src.api.database_schemas import (
    EventCreate,
    EventListResponse,
    EventResponse,
)
from src.core.config import settings
from src.db.database import get_db
from src.db.exceptions import (
    EventAlreadyExistsError,
    InactiveUserError,
    UserNotFoundError,
)
from src.db.services.event_service import EventService
from src.db.models.event import Event
from src.db.models.analysis_job import EventAnalysisJob
from src.db.models.sequence_evidence import EventSequenceEvidence
from src.db.services.analysis_service import (
    AnalysisFailure,
    analyze_stored_event as analyze_event_service,
    has_sequence_evidence_table,
)
from src.security.auth import require_ingestion_key, require_roles
from src.worker.analysis_worker import run_bounded_jobs


router = APIRouter(prefix="/events", tags=["Events"])


@router.post("/{event_id}/analyze")
def analyze_stored_event(event_id: UUID, request: Request, db: Session = Depends(get_db), actor=Depends(require_roles("admin", "analyst"))):
    try:
        result = analyze_event_service(
            db,
            event_id,
            getattr(request.app.state, "hybrid_inference", None),
            actor_account_id=actor.id,
        )
        db.commit()
        return result
    except AnalysisFailure as exc:
        db.rollback()
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


def serialize_event(event, sequence_evidence: EventSequenceEvidence | None = None) -> EventResponse:
    assessment = event.risk_assessment
    assessment_dict = None
    if assessment is not None:
        assessment_dict = {
            "score": assessment.hybrid_score,
            "decision": assessment.decision,
            "risk_level": assessment.risk_level,
            "reasons": [factor.reason for factor in assessment.factors],
            "model_fingerprint": assessment.model_fingerprint,
            "baseline_version": assessment.baseline_version,
        }
        if sequence_evidence is not None:
            assessment_dict["sequence_evidence"] = {
                "engine_version": sequence_evidence.engine_version,
                "observation_window_minutes": sequence_evidence.observation_window_minutes,
                "data_confidence": sequence_evidence.data_confidence,
                "missing_telemetry": sequence_evidence.missing_telemetry,
                "findings": sequence_evidence.findings,
            }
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
        analysis_status=event.analysis_job.status if event.analysis_job else ("completed" if assessment is not None else None),
        analysis_attempts=event.analysis_job.attempts if event.analysis_job else 0,
        analysis_detail=event.analysis_job.status_reason if event.analysis_job else None,
        assessment=assessment_dict,
    )


@router.post(
    "",
    response_model=EventResponse,
    status_code=status.HTTP_201_CREATED,
)
def ingest_event(
    payload: EventCreate,
    request: Request,
    db: Session = Depends(get_db),
    _ingestion_key: None = Depends(require_ingestion_key),
):
    try:
        event = EventService(db).ingest(payload.model_dump())
        event_id = event.id
        job = db.scalar(select(EventAnalysisJob).where(EventAnalysisJob.event_id == event_id))
        if (
            settings.analysis_mode == "request_triggered"
            and job is not None
            and job.status == "queued"
        ):
            inference = getattr(request.app.state, "hybrid_inference", None)
            if inference is not None:
                try:
                    run_bounded_jobs(
                        inference,
                        job_ids=[job.id],
                        max_jobs=1,
                        max_seconds=settings.inline_analysis_timeout_seconds,
                        worker_prefix="inline-api",
                    )
                except Exception:
                    # Event and queued analysis job are already committed; leave recoverable on error.
                    pass
        db.expire_all()
        loaded = db.scalar(
            select(Event)
            .where(Event.id == event_id)
            .options(
                selectinload(Event.user),
                selectinload(Event.analysis_job),
                selectinload(Event.risk_assessment),
            )
        )
        seq_row = None
        if loaded is not None and loaded.risk_assessment is not None and has_sequence_evidence_table(db):
            seq_row = db.scalar(select(EventSequenceEvidence).where(EventSequenceEvidence.event_id == loaded.id))
        return serialize_event(loaded or event, seq_row)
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

    seq_map: dict[UUID, EventSequenceEvidence] = {}
    event_ids = [event.id for event in items if event.risk_assessment is not None]
    if event_ids and has_sequence_evidence_table(db):
        rows = db.scalars(select(EventSequenceEvidence).where(EventSequenceEvidence.event_id.in_(event_ids))).all()
        seq_map = {row.event_id: row for row in rows}

    return EventListResponse(
        items=[serialize_event(event, seq_map.get(event.id)) for event in items],
        page=page,
        page_size=page_size,
        total=total,
    )
