from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from src.api.database_schemas import (
    UserCreate,
    UserListResponse,
    UserResponse,
    UserUpdate,
)
from src.db.database import get_db
from src.db.models.user_account import UserAccount
from src.db.exceptions import (
    UserAlreadyExistsError,
    UserEmailAlreadyExistsError,
    UserNotFoundError,
)
from src.db.services.user_service import UserService
from src.security.auth import require_roles


router = APIRouter(prefix="/users", tags=["Users"])


@router.post("", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
def create_user(payload: UserCreate, db: Session = Depends(get_db), actor: UserAccount = Depends(require_roles("admin"))):
    try:
        return UserService(db).create(
            external_id=payload.external_id.strip(),
            name=payload.name.strip(),
            email=str(payload.email) if payload.email else None,
            actor_account_id=actor.id,
        )
    except UserAlreadyExistsError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="User already exists.",
        )
    except UserEmailAlreadyExistsError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Email already exists.",
        )


@router.get("", response_model=UserListResponse)
def list_users(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    status: str | None = Query(default=None),
    search: str | None = Query(default=None, max_length=200),
    sort_by: Literal["created_at", "name", "status", "last_seen_at"] = Query(default="created_at"),
    sort_dir: Literal["asc", "desc"] = Query(default="desc"),
    db: Session = Depends(get_db),
    _actor=Depends(require_roles("admin", "analyst", "viewer")),
):
    items, total = UserService(db).list(
        page=page,
        page_size=page_size,
        status=status,
        search=search,
        sort_by=sort_by,
        sort_dir=sort_dir,
    )

    return UserListResponse(
        items=items,
        page=page,
        page_size=page_size,
        total=total,
    )


@router.get("/{external_id}", response_model=UserResponse)
def get_user(external_id: str, db: Session = Depends(get_db), _actor=Depends(require_roles("admin", "analyst", "viewer"))):
    try:
        return UserService(db).get(external_id)
    except UserNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found.",
        )


@router.patch("/{external_id}", response_model=UserResponse)
def update_user(
    external_id: str,
    payload: UserUpdate,
    db: Session = Depends(get_db),
    actor: UserAccount = Depends(require_roles("admin")),
):
    try:
        return UserService(db).update(
            external_id,
            payload.model_dump(exclude_unset=True),
            actor_account_id=actor.id,
        )
    except UserNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found.",
        )
    except UserEmailAlreadyExistsError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Email already exists.",
        )


@router.post("/{external_id}/deactivate", response_model=UserResponse)
def deactivate_user(
    external_id: str,
    db: Session = Depends(get_db),
    actor: UserAccount = Depends(require_roles("admin")),
):
    try:
        return UserService(db).deactivate(external_id, actor_account_id=actor.id)
    except UserNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found.",
        )
