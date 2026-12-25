from __future__ import annotations

import hashlib
import os
import signal
import socket
import time
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import and_, or_, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from src.core.config import settings
from src.db.database import SessionLocal, engine
from src.db.models.analysis_job import AnalysisWorkerHeartbeat, EventAnalysisJob
from src.db.services.analysis_service import AnalysisFailure, analyze_stored_event
from src.ml.artifacts import load_trustra_artifact
from src.ml.hybrid_inference import HybridRiskInference
from src.ml.inference import RandomForestInference


POLL_SECONDS = 1.0
LEASE_SECONDS = 300
HEARTBEAT_SECONDS = 10
ARTIFACT_PATH = settings.model_artifact_path


def load_inference() -> HybridRiskInference:
    artifact = load_trustra_artifact(ARTIFACT_PATH)
    inference = HybridRiskInference(
        ml_inference=RandomForestInference(artifact["random_forest"]),
        fusion=artifact["score_fusion"],
        baselines=artifact["baselines"],
    )
    inference.artifact_fingerprint = hashlib.sha256(ARTIFACT_PATH.read_bytes()).hexdigest()
    return inference


class AnalysisWorker:
    def __init__(self, inference: HybridRiskInference, worker_id: str | None = None):
        self.inference = inference
        self.worker_id = worker_id or os.environ.get(
            "TRUSTRA_WORKER_ID", f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        )
        self.shutdown_requested = False

    def request_shutdown(self, *_args) -> None:
        self.shutdown_requested = True

    def heartbeat(self, status: str = "running") -> None:
        now = datetime.now(timezone.utc)
        statement = insert(AnalysisWorkerHeartbeat).values(
            worker_id=self.worker_id,
            started_at=now,
            last_seen_at=now,
            status=status,
        ).on_conflict_do_update(
            index_elements=[AnalysisWorkerHeartbeat.worker_id],
            set_={"last_seen_at": now, "status": status},
        )
        with SessionLocal.begin() as db:
            db.execute(statement)

    def claim_one(self, job_id: uuid.UUID | None = None) -> EventAnalysisJob | None:
        now = datetime.now(timezone.utc)
        with SessionLocal() as db:
            db.execute(
                update(EventAnalysisJob)
                .where(
                    EventAnalysisJob.status == "processing",
                    EventAnalysisJob.locked_at < now - timedelta(seconds=LEASE_SECONDS),
                    EventAnalysisJob.attempts >= EventAnalysisJob.max_attempts,
                )
                .values(status="failed", locked_at=None, worker_id=None, last_error="Worker lease expired after the final attempt.")
            )
            criteria = [
                    EventAnalysisJob.attempts < EventAnalysisJob.max_attempts,
                    EventAnalysisJob.available_at <= now,
                    or_(
                    EventAnalysisJob.status == "queued",
                        and_(
                            EventAnalysisJob.status == "processing",
                            EventAnalysisJob.locked_at < now - timedelta(seconds=LEASE_SECONDS),
                        ),
                    ),
                ]
            if job_id is not None:
                criteria.append(EventAnalysisJob.id == job_id)
            job = db.scalar(
                select(EventAnalysisJob)
                .where(*criteria)
                .order_by(EventAnalysisJob.created_at, EventAnalysisJob.id)
                .with_for_update(skip_locked=True)
                .limit(1)
            )
            if job is None:
                db.commit()
                return None
            job.status = "processing"
            job.attempts += 1
            job.locked_at = now
            job.worker_id = self.worker_id
            db.commit()
            return job

    def _record_failure(self, job_id: uuid.UUID, message: str, *, retryable: bool) -> None:
        now = datetime.now(timezone.utc)
        with SessionLocal.begin() as db:
            job = db.scalar(select(EventAnalysisJob).where(EventAnalysisJob.id == job_id).with_for_update())
            if job is None or job.status != "processing" or job.worker_id != self.worker_id:
                return
            job.last_error = message[:1000]
            job.locked_at = None
            job.worker_id = None
            if retryable and job.attempts < job.max_attempts:
                delay = min(300, 2 ** job.attempts)
                job.status = "queued"
                job.available_at = now + timedelta(seconds=delay)
                job.status_reason = None
            else:
                job.status = "failed"
                job.status_reason = message[:500]

    def _record_outcome(self, job_id: uuid.UUID, status: str, message: str) -> None:
        with SessionLocal.begin() as db:
            job = db.scalar(select(EventAnalysisJob).where(EventAnalysisJob.id == job_id).with_for_update())
            if job is None or job.status != "processing" or job.worker_id != self.worker_id:
                return
            job.status = status
            job.status_reason = message[:500]
            job.last_error = None
            job.locked_at = None
            job.worker_id = None

    def process_one(self, job_id: uuid.UUID | None = None) -> bool:
        job = self.claim_one(job_id)
        if job is None:
            return False
        job_id = job.id
        event_id = job.event_id
        with SessionLocal() as db:
            try:
                analyze_stored_event(db, event_id, self.inference)
                db.commit()
            except AnalysisFailure as exc:
                db.rollback()
                if exc.job_status in {"pending_baseline", "excluded"}:
                    self._record_outcome(job_id, exc.job_status, exc.detail)
                else:
                    self._record_failure(job_id, exc.detail, retryable=exc.status_code >= 500)
            except Exception as exc:
                db.rollback()
                self._record_failure(job_id, f"{type(exc).__name__}: {exc}", retryable=True)
            else:
                with SessionLocal.begin() as status_db:
                    status_db.execute(
                        update(EventAnalysisJob)
                        .where(EventAnalysisJob.id == job_id, EventAnalysisJob.worker_id == self.worker_id)
                        .values(status="completed", completed_at=datetime.now(timezone.utc), locked_at=None, worker_id=None, last_error=None, status_reason=None)
                    )
        return True

    def run_forever(self, *, max_cycles: int | None = None) -> None:
        last_heartbeat = 0.0
        cycles = 0
        try:
            while not self.shutdown_requested:
                if max_cycles is not None and cycles >= max_cycles:
                    break
                cycles += 1
                current = time.monotonic()
                if current - last_heartbeat >= HEARTBEAT_SECONDS:
                    self.heartbeat()
                    last_heartbeat = current
                if not self.process_one() and not self.shutdown_requested:
                    time.sleep(POLL_SECONDS)
        except KeyboardInterrupt:
            self.shutdown_requested = True
        finally:
            try:
                self.heartbeat("stopped")
            finally:
                engine.dispose()


def run_bounded_jobs(
    inference: HybridRiskInference,
    *,
    job_ids: list[uuid.UUID] | None = None,
    max_jobs: int = 1,
    max_seconds: float = 10.0,
    worker_prefix: str = "inline",
) -> dict[str, object]:
    """Process at most `max_jobs` queued jobs within `max_seconds` without altering persistent worker heartbeats."""
    started = time.monotonic()
    deadline = started + max(0.5, max_seconds)
    worker = AnalysisWorker(
        inference,
        worker_id=f"{worker_prefix}-{os.getpid()}-{uuid.uuid4().hex[:8]}",
    )
    attempted = 0
    timed_out = False

    if job_ids is not None:
        for jid in job_ids[: max(0, max_jobs)]:
            if time.monotonic() >= deadline:
                timed_out = True
                break
            if worker.process_one(jid):
                attempted += 1
    else:
        while attempted < max_jobs:
            if time.monotonic() >= deadline:
                timed_out = True
                break
            if not worker.process_one():
                break
            attempted += 1

    elapsed_ms = round((time.monotonic() - started) * 1000.0, 2)
    return {"attempted": attempted, "timed_out": timed_out, "elapsed_ms": elapsed_ms}


def main() -> None:
    worker = AnalysisWorker(load_inference())
    signal.signal(signal.SIGINT, worker.request_shutdown)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, worker.request_shutdown)
    worker.run_forever()


if __name__ == "__main__":
    main()
