import uuid
from uuid import UUID

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.db.exceptions import (
    UserAlreadyExistsError,
    UserEmailAlreadyExistsError,
    UserNotFoundError,
)
from src.db.models.audit_log import AuditLog
from src.db.models.user import User
from src.db.repositories.user_repository import UserRepository


class UserService:
    def __init__(self, db: Session):
        self.db = db
        self.repository = UserRepository(db)

    def create(
        self,
        external_id: str,
        name: str,
        email: str | None = None,
        actor_account_id: UUID | None = None,
    ) -> User:
        if self.repository.get_by_external_id(external_id):
            raise UserAlreadyExistsError(external_id)

        if email and self.repository.get_by_email(email):
            raise UserEmailAlreadyExistsError(email)

        user = User(
            id=uuid.uuid4(),
            external_id=external_id,
            name=name,
            email=email,
            status="active",
        )

        try:
            self.repository.add(user)
            if actor_account_id:
                self.db.add(AuditLog(actor_account_id=actor_account_id, action="create_monitored_user",
                                     resource_type="monitored_user", resource_id=str(user.id),
                                     audit_metadata={"external_id": external_id}))
            self.db.commit()
        except IntegrityError:
            self.db.rollback()
            if self.repository.get_by_external_id(external_id):
                raise UserAlreadyExistsError(external_id)
            if email and self.repository.get_by_email(email):
                raise UserEmailAlreadyExistsError(email)
            raise
        self.db.refresh(user)

        return user

    def get(self, external_id: str) -> User:
        user = self.repository.get_by_external_id(external_id)

        if user is None:
            raise UserNotFoundError(external_id)

        return user

    def list(
        self,
        page: int,
        page_size: int,
        status: str | None = None,
        search: str | None = None,
        sort_by: str = "created_at",
        sort_dir: str = "desc",
    ):
        return self.repository.list(
            page,
            page_size,
            status=status,
            search=search,
            sort_by=sort_by,
            sort_dir=sort_dir,
        )

    def update(
        self,
        external_id: str,
        data: dict,
        actor_account_id: UUID | None = None,
    ) -> User:
        user = self.get(external_id)

        email = data.get("email")
        if email and email != user.email:
            existing = self.repository.get_by_email(email)
            if existing and existing.id != user.id:
                raise UserEmailAlreadyExistsError(email)

        for field, value in data.items():
            setattr(user, field, value)

        if actor_account_id:
            self.db.add(AuditLog(actor_account_id=actor_account_id, action="update_monitored_user",
                                 resource_type="monitored_user", resource_id=str(user.id),
                                 audit_metadata={"changed_fields": sorted(data)}))

        try:
            self.db.commit()
        except IntegrityError:
            self.db.rollback()
            if email and self.repository.get_by_email(email):
                raise UserEmailAlreadyExistsError(email)
            raise
        self.db.refresh(user)

        return user

    def deactivate(self, external_id: str, actor_account_id: UUID | None = None) -> User:
        user = self.get(external_id)
        user.status = "inactive"

        if actor_account_id:
            self.db.add(AuditLog(actor_account_id=actor_account_id, action="deactivate_monitored_user",
                                 resource_type="monitored_user", resource_id=str(user.id)))

        self.db.commit()
        self.db.refresh(user)

        return user
