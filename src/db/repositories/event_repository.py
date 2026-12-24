from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload
from uuid import UUID

from src.db.models.event import Event
from src.db.models.user import User


class EventRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_by_id(self, event_id):
        return self.db.get(Event, event_id)

    def get_by_external_id(self, source: str, external_event_id: str):
        return self.db.scalar(
            select(Event).where(
                Event.source == source,
                Event.external_event_id == external_event_id,
            )
        )

    def add(self, event: Event) -> Event:
        self.db.add(event)
        self.db.flush()
        return event

    def list(
        self,
        page: int,
        page_size: int,
        user_id=None,
        event_id: UUID | None = None,
        assessed: bool | None = None,
        user_external_id: str | None = None,
        event_type: str | None = None,
        source: str | None = None,
    ):
        filters = []

        if user_id:
            filters.append(Event.user_id == user_id)

        if event_id:
            filters.append(Event.id == event_id)

        if assessed is True:
            filters.append(Event.risk_assessment.has())
        elif assessed is False:
            filters.append(~Event.risk_assessment.has())

        if user_external_id:
            filters.append(User.external_id == user_external_id)

        if event_type:
            filters.append(Event.event_type == event_type)

        if source:
            filters.append(Event.source == source)

        base_query = select(Event).join(User)

        total = self.db.scalar(
            select(func.count())
            .select_from(Event)
            .join(User)
            .where(*filters)
        ) or 0

        events = list(
            self.db.scalars(
                base_query
                .where(*filters)
                .options(selectinload(Event.user), selectinload(Event.analysis_job))
                .order_by(Event.timestamp.desc())
                .offset((page - 1) * page_size)
                .limit(page_size)
            )
        )

        return events, total
