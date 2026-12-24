from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.db.models.user import User


class UserRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_by_id(self, user_id):
        return self.db.get(User, user_id)

    def get_by_external_id(self, external_id: str):
        return self.db.scalar(
            select(User).where(User.external_id == external_id)
        )

    def get_by_email(self, email: str):
        return self.db.scalar(
            select(User).where(User.email == email)
        )

    def list(self, page: int, page_size: int, status: str | None = None):
        filters = []
        if status:
            filters.append(User.status == status)

        total = self.db.scalar(
            select(func.count()).select_from(User).where(*filters)
        ) or 0

        users = list(
            self.db.scalars(
                select(User)
                .where(*filters)
                .order_by(User.created_at.desc())
                .offset((page - 1) * page_size)
                .limit(page_size)
            )
        )

        return users, total

    def add(self, user: User) -> User:
        self.db.add(user)
        self.db.flush()
        return user