from __future__ import annotations

from datetime import datetime, timedelta, timezone
from math import ceil

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.core.config import settings
from src.db.database import get_db
from src.db.models.analysis_job import AnalysisWorkerHeartbeat, EventAnalysisJob
from src.db.models.audit_log import AuditLog
from src.db.models.event import Event
from src.db.models.user import User
from src.db.models.user_account import UserAccount
from src.security.auth import require_roles
from src.worker.analysis_worker import run_bounded_jobs


router = APIRouter(prefix="/operations", tags=["Operations"])


@router.get("/analysis")
def analysis_operations(db: Session = Depends(get_db), _actor=Depends(require_roles("admin", "analyst", "viewer"))):
    counts = {
        status: db.scalar(select(func.count(EventAnalysisJob.id)).where(EventAnalysisJob.status == status)) or 0
        for status in ("pending_baseline", "queued", "processing", "completed", "failed", "excluded")
    }
    counts["pending"] = counts["queued"]
    completed = db.execute(
        select(EventAnalysisJob.created_at, EventAnalysisJob.completed_at)
        .where(EventAnalysisJob.status == "completed", EventAnalysisJob.completed_at.is_not(None))
        .order_by(EventAnalysisJob.completed_at.desc())
        .limit(1000)
    ).all()
    latencies_ms = sorted(
        max(0.0, (finished - created).total_seconds() * 1000)
        for created, finished in completed
    )
    average = sum(latencies_ms) / len(latencies_ms) if latencies_ms else None
    p95 = latencies_ms[max(0, ceil(len(latencies_ms) * 0.95) - 1)] if latencies_ms else None
    now = datetime.now(timezone.utc)
    workers = db.scalars(
        select(AnalysisWorkerHeartbeat)
        .where(AnalysisWorkerHeartbeat.status == "running", AnalysisWorkerHeartbeat.last_seen_at >= now - timedelta(seconds=30))
        .order_by(AnalysisWorkerHeartbeat.last_seen_at.desc())
    ).all()
    last_ingested_at = db.scalar(select(func.max(Event.ingested_at)))
    source_rows = db.execute(
        select(
            Event.source,
            func.count(Event.id),
            func.max(Event.ingested_at),
        )
        .group_by(Event.source)
        .order_by(func.max(Event.ingested_at).desc())
    ).all()
    failure_rows = db.scalars(
        select(EventAnalysisJob)
        .where(EventAnalysisJob.status == "failed")
        .order_by(EventAnalysisJob.created_at.desc())
        .limit(10)
    ).all()
    return {
        "checked_at": now,
        "analysis_mode": settings.analysis_mode,
        "last_successful_ingestion_at": last_ingested_at,
        "jobs": counts,
        "completed_latency_ms": {"sample_size": len(latencies_ms), "average": average, "p95": p95},
        "active_workers": [{"worker_id": row.worker_id, "started_at": row.started_at, "last_seen_at": row.last_seen_at} for row in workers],
        "connected_sources": [
            {"source": source, "event_count": count, "last_ingested_at": latest}
            for source, count, latest in source_rows
        ],
        "recent_failures": [
            {
                "job_id": str(row.id),
                "event_id": str(row.event_id),
                "attempts": row.attempts,
                "error": row.last_error or row.status_reason or "Unknown failure",
                "updated_at": row.created_at,
            }
            for row in failure_rows
        ],
    }


class AnalysisRetryRequest(BaseModel):
    max_jobs: int = Field(default=5, ge=1, le=20)
    include_failed: bool = True
    user_external_id: str | None = Field(default=None, max_length=128)


@router.post("/analysis/retry")
def retry_analysis_jobs(
    payload: AnalysisRetryRequest,
    request: Request,
    db: Session = Depends(get_db),
    actor: UserAccount = Depends(require_roles("admin")),
):
    inference = getattr(request.app.state, "hybrid_inference", None)
    if not getattr(request.app.state, "ready", False) or inference is None:
        raise HTTPException(status_code=503, detail="Risk model is not ready.")

    batch_limit = min(payload.max_jobs, max(1, settings.admin_retry_max_batch))
    now = datetime.now(timezone.utc)
    user_filter_id = None
    if payload.user_external_id:
        user_filter_id = db.scalar(select(User.id).where(User.external_id == payload.user_external_id))
        if user_filter_id is None:
            raise HTTPException(status_code=404, detail="Monitored user not found.")

    reset_count = 0
    if payload.include_failed:
        failed_query = select(EventAnalysisJob).join(Event, Event.id == EventAnalysisJob.event_id).where(
            EventAnalysisJob.status == "failed"
        )
        if user_filter_id is not None:
            failed_query = failed_query.where(Event.user_id == user_filter_id)
        failed_jobs = list(
            db.scalars(
                failed_query.order_by(EventAnalysisJob.created_at, EventAnalysisJob.id)
                .with_for_update(skip_locked=True)
                .limit(batch_limit)
            ).all()
        )
        for job in failed_jobs:
            job.status = "queued"
            job.attempts = 0
            job.available_at = now
            job.locked_at = None
            job.worker_id = None
            job.last_error = None
            job.status_reason = "Administrator retry queued."
            reset_count += 1
        db.commit()

    queued_query = select(EventAnalysisJob.id).join(Event, Event.id == EventAnalysisJob.event_id).where(
        EventAnalysisJob.status == "queued",
        EventAnalysisJob.available_at <= now,
    )
    if user_filter_id is not None:
        queued_query = queued_query.where(Event.user_id == user_filter_id)
    target_ids = list(
        db.scalars(
            queued_query.order_by(EventAnalysisJob.created_at, EventAnalysisJob.id).limit(batch_limit)
        ).all()
    )
    db.commit()

    run_summary = run_bounded_jobs(
        inference,
        job_ids=target_ids,
        max_jobs=batch_limit,
        max_seconds=settings.inline_analysis_timeout_seconds,
        worker_prefix="admin-retry",
    ) if target_ids else {"attempted": 0, "timed_out": False, "elapsed_ms": 0.0}

    db.expire_all()
    statuses = list(
        db.scalars(select(EventAnalysisJob.status).where(EventAnalysisJob.id.in_(target_ids))).all()
    ) if target_ids else []
    completed_count = sum(1 for s in statuses if s == "completed")
    pending_baseline_count = sum(1 for s in statuses if s == "pending_baseline")
    excluded_count = sum(1 for s in statuses if s == "excluded")
    requeued_count = sum(1 for s in statuses if s == "queued")
    failed_count = sum(1 for s in statuses if s == "failed")

    db.add(
        AuditLog(
            actor_account_id=actor.id,
            action="retry_analysis_jobs",
            resource_type="analysis_jobs",
            resource_id=payload.user_external_id,
            audit_metadata={
                "batch_limit": batch_limit,
                "include_failed": payload.include_failed,
                "reset_failed": reset_count,
                "attempted": run_summary["attempted"],
                "completed": completed_count,
                "timed_out": run_summary["timed_out"],
            },
        )
    )
    db.commit()

    return {
        "analysis_mode": settings.analysis_mode,
        "batch_limit": batch_limit,
        "reset_failed": reset_count,
        "attempted": run_summary["attempted"],
        "completed": completed_count,
        "pending_baseline": pending_baseline_count,
        "excluded": excluded_count,
        "requeued": requeued_count,
        "failed": failed_count,
        "timed_out": run_summary["timed_out"],
        "elapsed_ms": run_summary["elapsed_ms"],
    }
