from uuid import UUID
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from typing import Literal
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.core.config import settings
from src.db.database import get_db
from src.db.models.baseline import BehaviorBaseline, BehaviorBaselineVersion
from src.db.models.user import User
from src.db.services.baseline_service import BaselineEnrollmentError, BaselineService
from src.security.auth import require_roles

router = APIRouter(prefix="/users", tags=["Behavioral Baselines"])


class BaselineEnrollment(BaseModel):
    confirmed_event_ids: list[UUID] = Field(min_length=1, max_length=5000)
    confirmed_benign_failure_ids: list[UUID] = Field(default_factory=list, max_length=1000)
    reason: str = Field(min_length=8, max_length=200)
    reviewed_as_normal: Literal[True]


def serialize(row: BehaviorBaseline | None, minimum: int) -> dict:
    if row is None:
        return {
            "status": "onboarding",
            "event_count": 0,
            "minimum_events": minimum,
            "version": None,
            "failure_rate_status": "no_login_attempts",
        }
    failure_stats = (row.profile or {}).get("login_failure_stats", {})
    return {
        "status": row.maturity,
        "event_count": row.event_count,
        "minimum_events": minimum,
        "version": row.baseline_version,
        "profile": row.profile,
        "failure_rate_status": failure_stats.get("status", "unmeasured_legacy_v1"),
        "updated_at": row.updated_at,
    }


@router.get("/{external_id}/baseline")
def get_baseline(external_id: str, db: Session = Depends(get_db), _actor=Depends(require_roles("admin", "analyst", "viewer"))):
    user = db.scalar(select(User).where(User.external_id == external_id))
    if user is None:
        raise HTTPException(404, "User not found.")
    baseline = db.scalar(select(BehaviorBaseline).where(BehaviorBaseline.user_id == user.id))
    return serialize(baseline, settings.baseline_min_events)


@router.post("/{external_id}/baseline/enroll")
def enroll_baseline(external_id: str, payload: BaselineEnrollment, db: Session = Depends(get_db), actor=Depends(require_roles("admin", "analyst"))):
    user = db.scalar(select(User).where(User.external_id == external_id))
    if user is None:
        raise HTTPException(404, "User not found.")
    try:
        baseline, drift = BaselineService(db).enroll(
            user,
            payload.confirmed_event_ids,
            payload.reason,
            reviewed_as_normal=payload.reviewed_as_normal,
            confirmed_benign_failure_ids=payload.confirmed_benign_failure_ids,
        )
    except BaselineEnrollmentError as exc:
        raise HTTPException(422, str(exc)) from exc
    result = serialize(baseline, settings.baseline_min_events)
    result["drift_score"] = round(drift, 4)
    result["drift_detected"] = drift >= settings.baseline_drift_threshold
    from src.db.models.audit_log import AuditLog
    db.add(AuditLog(actor_account_id=actor.id, action="approve_baseline_enrollment", resource_type="behavior_baseline", resource_id=str(baseline.id), audit_metadata={"reason": payload.reason, "reviewed_as_normal": True, "version": baseline.baseline_version}))
    db.commit()
    return result


@router.get("/{external_id}/baseline/versions")
def baseline_versions(external_id: str, db: Session = Depends(get_db), _actor=Depends(require_roles("admin", "analyst", "viewer"))):
    user = db.scalar(select(User).where(User.external_id == external_id))
    if user is None:
        raise HTTPException(404, "User not found.")
    baseline = db.scalar(select(BehaviorBaseline).where(BehaviorBaseline.user_id == user.id))
    if baseline is None:
        return []
    versions = db.scalars(select(BehaviorBaselineVersion).where(BehaviorBaselineVersion.baseline_id == baseline.id).order_by(BehaviorBaselineVersion.version.desc()))
    return [{"version": item.version, "profile": item.profile, "source_event_ids": item.source_event_ids, "change_reason": item.change_reason, "created_at": item.created_at} for item in versions]
