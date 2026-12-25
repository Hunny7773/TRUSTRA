from sqlalchemy import func, or_, select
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

    def list(
        self,
        page: int,
        page_size: int,
        status: str | None = None,
        search: str | None = None,
        sort_by: str = "created_at",
        sort_dir: str = "desc",
    ):
        filters = []
        if status:
            filters.append(User.status == status)
        if search and search.strip():
            pattern = f"%{search.strip()}%"
            filters.append(or_(User.name.ilike(pattern), User.external_id.ilike(pattern), User.email.ilike(pattern)))

        sort_columns = {
            "created_at": User.created_at,
            "name": User.name,
            "status": User.status,
            "last_seen_at": User.last_seen_at,
        }
        column = sort_columns.get(sort_by, User.created_at)
        order_expr = column.asc().nulls_last() if sort_dir == "asc" else column.desc().nulls_last()

        total = self.db.scalar(
            select(func.count()).select_from(User).where(*filters)
        ) or 0

        users = list(
            self.db.scalars(
                select(User)
                .where(*filters)
                .order_by(order_expr, User.id.asc())
                .offset((page - 1) * page_size)
                .limit(page_size)
            )
        )

        return users, total

    def add(self, user: User) -> User:
        self.db.add(user)
        self.db.flush()
        return user
