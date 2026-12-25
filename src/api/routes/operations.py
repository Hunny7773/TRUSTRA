from __future__ import annotations

from datetime import datetime, timedelta, timezone
from math import ceil

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.db.database import get_db
from src.db.models.analysis_job import AnalysisWorkerHeartbeat, EventAnalysisJob
from src.db.models.event import Event
from src.security.auth import require_roles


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
