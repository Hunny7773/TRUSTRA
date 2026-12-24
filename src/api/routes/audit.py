from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func
from sqlalchemy.orm import Session, joinedload

from src.db.database import get_db
from src.db.models.audit_log import AuditLog
from src.security.auth import require_roles

router = APIRouter(prefix="/audit", tags=["Audit"])


@router.get("")
def list_audit_entries(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=100),
    action: str | None = Query(default=None, min_length=1, max_length=128),
    actor_id: UUID | None = Query(default=None),
    resource_type: str | None = Query(default=None, min_length=1, max_length=64),
    db: Session = Depends(get_db),
    _actor=Depends(require_roles("admin", "analyst")),
):
    filters = []
    if action:
        filters.append(AuditLog.action == action)
    if actor_id:
        filters.append(AuditLog.actor_account_id == actor_id)
    if resource_type:
        filters.append(AuditLog.resource_type == resource_type)
    total = db.query(func.count(AuditLog.id)).filter(*filters).scalar() or 0
    query = db.query(AuditLog).options(joinedload(AuditLog.actor_account)).filter(*filters)
    rows = query.order_by(AuditLog.created_at.desc(), AuditLog.id.desc()).offset((page - 1) * page_size).limit(page_size).all()
    return {
        "items": [
            {
                "id": str(row.id),
                "actor_account_id": str(row.actor_account_id) if row.actor_account_id else None,
                "actor_email": row.actor_account.email if row.actor_account else None,
                "action": row.action,
                "resource_type": row.resource_type,
                "resource_id": row.resource_id,
                "metadata": row.audit_metadata,
                "created_at": row.created_at,
            }
            for row in rows
        ],
        "page": page,
        "page_size": page_size,
        "total": total,
    }
