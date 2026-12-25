from datetime import datetime, timezone
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials
from pydantic import BaseModel, EmailStr, Field, model_validator
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.db.database import get_db
from src.db.models.audit_log import AuditLog
from src.db.models.user_account import AnalystSession, UserAccount
from src.security.auth import bearer, create_session, current_account, hash_password, require_roles, token_digest, verify_password

router = APIRouter(prefix="/auth", tags=["Authentication"])


class Login(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=1024)


class Provision(BaseModel):
    email: EmailStr
    password: str = Field(min_length=12, max_length=1024)
    role: Literal["admin", "analyst", "viewer"]


class AccountUpdate(BaseModel):
    role: Literal["admin", "analyst", "viewer"] | None = None
    status: Literal["active", "inactive"] | None = None

    @model_validator(mode="after")
    def require_update(self):
        if self.role is None and self.status is None:
            raise ValueError("At least one account field must be provided.")
        return self


def public_account(account: UserAccount) -> dict:
    return {"id": str(account.id), "email": account.email, "role": account.role}


def directory_account(account: UserAccount, active_sessions: int = 0) -> dict:
    return {**public_account(account), "status": account.status, "created_at": account.created_at,
            "last_login_at": account.last_login_at, "active_sessions": active_sessions}


@router.post("/login")
def login(payload: Login, db: Session = Depends(get_db)):
    account = db.query(UserAccount).filter(UserAccount.email == str(payload.email).lower()).first()
    if account is None or not verify_password(account.password_hash, payload.password):
        raise HTTPException(401, "Invalid email or password.")
    if account.status != "active":
        raise HTTPException(403, "Your analyst account is disabled. Contact an administrator.")
    account.last_login_at = datetime.now(timezone.utc)
    token = create_session(db, account)
    db.add(AuditLog(actor_account_id=account.id, action="login", resource_type="analyst_account", resource_id=str(account.id)))
    db.commit()
    return {"access_token": token, "token_type": "bearer", "account": public_account(account)}


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(account: UserAccount = Depends(current_account), credentials: HTTPAuthorizationCredentials = Depends(bearer), db: Session = Depends(get_db)):
    session = db.query(AnalystSession).filter_by(token_hash=token_digest(credentials.credentials), account_id=account.id, revoked_at=None).first()
    if session:
        session.revoked_at = datetime.now(timezone.utc)
        db.add(AuditLog(actor_account_id=account.id, action="logout", resource_type="analyst_session", resource_id=str(session.id)))
        db.commit()


@router.get("/me")
def me(account: UserAccount = Depends(current_account)):
    return public_account(account)


@router.post("/accounts", status_code=201)
def provision(payload: Provision, actor: UserAccount = Depends(require_roles("admin")), db: Session = Depends(get_db)):
    email = str(payload.email).lower()
    if db.query(UserAccount).filter(UserAccount.email == email).first():
        raise HTTPException(409, "Analyst account already exists.")
    account = UserAccount(email=email, password_hash=hash_password(payload.password), role=payload.role, status="active")
    try:
        db.add(account)
        db.flush()
        db.add(AuditLog(actor_account_id=actor.id, action="provision_account", resource_type="analyst_account", resource_id=str(account.id), audit_metadata={"role": account.role}))
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        if db.query(UserAccount).filter(UserAccount.email == email).first():
            raise HTTPException(409, "Analyst account already exists.") from exc
        raise
    return public_account(account)


@router.get("/accounts")
def list_accounts(
    page: int = 1,
    page_size: int = 25,
    _actor: UserAccount = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    if page < 1 or page_size < 1 or page_size > 100:
        raise HTTPException(422, "Page must be positive and page size must be between 1 and 100.")
    total = db.query(func.count(UserAccount.id)).scalar() or 0
    accounts = db.query(UserAccount).order_by(UserAccount.email).offset((page - 1) * page_size).limit(page_size).all()
    now = datetime.now(timezone.utc)
    session_counts = dict(
        db.query(AnalystSession.account_id, func.count(AnalystSession.id))
        .filter(AnalystSession.account_id.in_([account.id for account in accounts]),
                AnalystSession.revoked_at.is_(None), AnalystSession.expires_at > now)
        .group_by(AnalystSession.account_id)
        .all()
    ) if accounts else {}
    return {"items": [directory_account(account, session_counts.get(account.id, 0)) for account in accounts],
            "page": page, "page_size": page_size, "total": total}


@router.patch("/accounts/{account_id}")
def update_account(
    account_id: UUID,
    payload: AccountUpdate,
    actor: UserAccount = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    account = db.get(UserAccount, account_id)
    if account is None:
        raise HTTPException(404, "Analyst account not found.")
    changes = payload.model_dump(exclude_unset=True, exclude_none=True)
    if account.id == actor.id and any(changes.get(key, getattr(account, key)) != getattr(account, key) for key in ("role", "status")):
        raise HTTPException(409, "Use another administrator account to change your own role or status.")

    next_role = changes.get("role", account.role)
    next_status = changes.get("status", account.status)
    removing_active_admin = account.role == "admin" and account.status == "active" and (next_role != "admin" or next_status != "active")
    if removing_active_admin:
        active_admins = db.query(UserAccount).filter_by(role="admin", status="active").order_by(UserAccount.id).with_for_update().all()
        if len(active_admins) <= 1:
            raise HTTPException(409, "The last active administrator cannot be demoted or deactivated.")

    previous = {key: getattr(account, key) for key in changes}
    for key, value in changes.items():
        setattr(account, key, value)
    if next_status == "inactive":
        db.query(AnalystSession).filter(
            AnalystSession.account_id == account.id,
            AnalystSession.revoked_at.is_(None),
        ).update({AnalystSession.revoked_at: datetime.now(timezone.utc)}, synchronize_session=False)
    db.add(AuditLog(actor_account_id=actor.id, action="update_analyst_account", resource_type="analyst_account",
                    resource_id=str(account.id), audit_metadata={"previous": previous, "updated": changes}))
    db.commit()
    db.refresh(account)
    return directory_account(account)


@router.get("/accounts/{account_id}/sessions")
def list_account_sessions(
    account_id: UUID,
    page: int = 1,
    page_size: int = 25,
    _actor: UserAccount = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    if page < 1 or page_size < 1 or page_size > 100:
        raise HTTPException(422, "Page must be positive and page size must be between 1 and 100.")
    if db.get(UserAccount, account_id) is None:
        raise HTTPException(404, "Analyst account not found.")
    query = db.query(AnalystSession).filter_by(account_id=account_id)
    total = query.count()
    sessions = query.order_by(AnalystSession.created_at.desc()).offset((page - 1) * page_size).limit(page_size).all()
    now = datetime.now(timezone.utc)
    return {"items": [{"id": str(session.id), "created_at": session.created_at, "expires_at": session.expires_at,
                       "revoked_at": session.revoked_at,
                       "status": "revoked" if session.revoked_at else "expired" if session.expires_at <= now else "active"}
                      for session in sessions], "page": page, "page_size": page_size, "total": total}


@router.post("/accounts/{account_id}/sessions/revoke")
def revoke_account_sessions(
    account_id: UUID,
    actor: UserAccount = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    if account_id == actor.id:
        raise HTTPException(409, "Use sign out to revoke your current administrator session.")
    account = db.get(UserAccount, account_id)
    if account is None:
        raise HTTPException(404, "Analyst account not found.")
    now = datetime.now(timezone.utc)
    revoked = db.query(AnalystSession).filter(
        AnalystSession.account_id == account.id,
        AnalystSession.revoked_at.is_(None),
        AnalystSession.expires_at > now,
    ).update({AnalystSession.revoked_at: now}, synchronize_session=False)
    if revoked:
        db.add(AuditLog(actor_account_id=actor.id, action="revoke_analyst_sessions", resource_type="analyst_account",
                        resource_id=str(account.id), audit_metadata={"sessions_revoked": revoked}))
        db.commit()
    return {"account_id": str(account.id), "revoked_sessions": revoked}
