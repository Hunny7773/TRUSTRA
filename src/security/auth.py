from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from fastapi import Depends, Header, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from src.db.database import get_db
from src.db.models.user_account import AnalystSession, UserAccount
from src.core.config import settings

password_hasher = PasswordHasher()
bearer = HTTPBearer(auto_error=False)
SESSION_HOURS = 12
ROLES = {"admin", "analyst", "viewer"}


def hash_password(password: str) -> str:
    return password_hasher.hash(password)


def verify_password(encoded: str, password: str) -> bool:
    try:
        return password_hasher.verify(encoded, password)
    except (VerifyMismatchError, InvalidHashError):
        return False


def token_digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def current_account(credentials: HTTPAuthorizationCredentials | None = Depends(bearer), db: Session = Depends(get_db)) -> UserAccount:
    if credentials is None:
        raise HTTPException(401, "Authentication required.", headers={"WWW-Authenticate": "Bearer"})
    session = db.query(AnalystSession).filter_by(token_hash=token_digest(credentials.credentials)).first()
    if session is None:
        raise HTTPException(401, "Session is invalid or expired.", headers={"WWW-Authenticate": "Bearer"})
    if session.revoked_at is not None:
        raise HTTPException(401, "Your session has been revoked. Sign in again.", headers={"WWW-Authenticate": "Bearer"})
    if session.expires_at <= datetime.now(timezone.utc):
        raise HTTPException(401, "Your session has expired. Sign in again.", headers={"WWW-Authenticate": "Bearer"})
    if session.account.status != "active":
        raise HTTPException(403, "Your analyst account is disabled. Contact an administrator.")
    return session.account


def require_roles(*roles: str):
    def dependency(account: UserAccount = Depends(current_account)) -> UserAccount:
        if account.role not in roles:
            raise HTTPException(403, "Your role cannot perform this action.")
        return account
    return dependency


def require_ingestion_key(
    key: str | None = Header(default=None, alias="X-TRUSTRA-Ingestion-Key"),
) -> None:
    configured = settings.ingestion_api_key.get_secret_value()
    if not configured:
        raise HTTPException(503, "Event ingestion is not configured.")
    if key is None or not hmac.compare_digest(key, configured):
        raise HTTPException(401, "A valid event ingestion key is required.")


def create_session(db: Session, account: UserAccount) -> str:
    token = secrets.token_urlsafe(48)
    db.add(AnalystSession(account_id=account.id, token_hash=token_digest(token), expires_at=datetime.now(timezone.utc) + timedelta(hours=SESSION_HOURS)))
    return token
