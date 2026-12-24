from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from src.api.database_schemas import EventListResponse
from src.api.routes.events import serialize_event
from src.db.database import get_db
from src.db.exceptions import UserNotFoundError
from src.db.services.event_service import EventService
from src.security.auth import require_roles


router = APIRouter(prefix="/users", tags=["Events"])


@router.get(
    "/{external_id}/events",
    response_model=EventListResponse,
)
def user_event_history(
    external_id: str,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
    _actor=Depends(require_roles("admin", "analyst", "viewer")),
):
    try:
        items, total = EventService(db).user_history(
            user_external_id=external_id,
            page=page,
            page_size=page_size,
        )
    except UserNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found.",
        )

    return EventListResponse(
        items=[serialize_event(event) for event in items],
        page=page,
        page_size=page_size,
        total=total,
    )
