from sqlalchemy import select
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError
from uuid import UUID

from src.db.exceptions import (
    EventAlreadyExistsError,
    InactiveUserError,
    UserNotFoundError,
)
from src.db.models.event import Event
from src.db.models.analysis_job import EventAnalysisJob
from src.db.models.baseline import BehaviorBaseline
from src.db.repositories.event_repository import EventRepository
from src.db.repositories.user_repository import UserRepository
from src.core.config import settings
from src.db.services.analysis_lifecycle import classify_event_job


class EventService:
    def __init__(self, db: Session):
        self.db = db
        self.events = EventRepository(db)
        self.users = UserRepository(db)

    def ingest(self, data: dict) -> Event:
        user = self.users.get_by_external_id(data["user_external_id"])

        if user is None:
            raise UserNotFoundError(data["user_external_id"])

        if user.status != "active":
            raise InactiveUserError(user.external_id)

        external_event_id = data.get("external_event_id")
        source = data.get("source", "api")

        if external_event_id:
            existing = self.events.get_by_external_id(
                source,
                external_event_id,
            )
            if existing:
                raise EventAlreadyExistsError(external_event_id)

        event = Event(
            user_id=user.id,
            external_event_id=external_event_id,
            source=source,
            event_type=data["event_type"],
            timestamp=data["timestamp"],
            device_id=data.get("device_id"),
            ip_address=data.get("ip_address"),
            country=data.get("country"),
            region=data.get("region"),
            city=data.get("city"),
            success=data["success"],
            payload=data.get("payload"),
        )

        try:
            self.events.add(event)
            self.db.flush()
            baseline = self.db.scalar(select(BehaviorBaseline).where(BehaviorBaseline.user_id == user.id))
            job_status, status_reason = classify_event_job(baseline, event.timestamp, settings.baseline_min_events)
            self.db.add(EventAnalysisJob(event_id=event.id, status=job_status, status_reason=status_reason))
            if user.last_seen_at is None or event.timestamp > user.last_seen_at:
                user.last_seen_at = event.timestamp
            self.db.commit()
        except IntegrityError:
            self.db.rollback()
            if external_event_id and self.events.get_by_external_id(source, external_event_id):
                raise EventAlreadyExistsError(external_event_id)
            if self.users.get_by_external_id(data["user_external_id"]) is None:
                raise UserNotFoundError(data["user_external_id"])
            raise
        self.db.refresh(event)

        return event

    def list(
        self,
        page: int,
        page_size: int,
        event_id: UUID | None = None,
        assessed: bool | None = None,
        user_external_id: str | None = None,
        event_type: str | None = None,
        source: str | None = None,
    ):
        return self.events.list(
            page=page,
            page_size=page_size,
            event_id=event_id,
            assessed=assessed,
            user_external_id=user_external_id,
            event_type=event_type,
            source=source,
        )

    def user_history(
        self,
        user_external_id: str,
        page: int,
        page_size: int,
    ):
        user = self.users.get_by_external_id(user_external_id)

        if user is None:
            raise UserNotFoundError(user_external_id)

        return self.events.list(
            page=page,
            page_size=page_size,
            user_id=user.id,
        )
