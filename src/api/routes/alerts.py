from datetime import datetime, timezone
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from src.db.database import get_db
from src.db.models.alert import Alert
from src.db.models.risk import RiskAssessment
from src.db.models.event import Event
from src.security.auth import require_roles

router = APIRouter(prefix="/alerts", tags=["Alerts"])


class AlertReview(BaseModel):
    status: Literal["open", "acknowledged", "resolved"]


def serialize(alert: Alert) -> dict:
    return {"id": str(alert.id), "title": alert.title, "description": alert.description,
            "severity": alert.severity, "status": alert.status,
            "created_at": alert.created_at, "acknowledged_at": alert.acknowledged_at,
            "resolved_at": alert.resolved_at, "user_id": alert.user.external_id,
            "event_id": str(alert.assessment.event_id), "event_type": alert.assessment.event.event_type,
            "score": alert.assessment.hybrid_score}


@router.get("")
def list_alerts(status: str | None = Query(default=None), db: Session = Depends(get_db), _actor=Depends(require_roles("admin", "analyst", "viewer"))):
    query = select(Alert).options(joinedload(Alert.user), joinedload(Alert.assessment).joinedload(RiskAssessment.event)).order_by(Alert.created_at.desc())
    if status:
        query = query.where(Alert.status == status)
    return [serialize(alert) for alert in db.scalars(query).unique()]


@router.patch("/{alert_id}")
def review_alert(alert_id: UUID, payload: AlertReview, db: Session = Depends(get_db), actor=Depends(require_roles("admin", "analyst"))):
    alert = db.scalar(select(Alert).options(joinedload(Alert.user), joinedload(Alert.assessment).joinedload(RiskAssessment.event)).where(Alert.id == alert_id))
    if alert is None:
        raise HTTPException(status_code=404, detail="Alert not found.")
    alert.status = payload.status
    from src.db.models.audit_log import AuditLog
    db.add(AuditLog(actor_account_id=actor.id, action="review_alert", resource_type="alert", resource_id=str(alert.id), audit_metadata={"status": payload.status}))
    if payload.status == "acknowledged":
        alert.acknowledged_at = datetime.now(timezone.utc)
    if payload.status == "resolved":
        alert.resolved_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(alert)
    return serialize(alert)
