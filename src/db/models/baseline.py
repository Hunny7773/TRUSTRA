from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, Index, Integer, JSON, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.db.database import Base


class BehaviorBaseline(Base):
    __tablename__ = "behavior_baselines"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
    )
    known_devices: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    known_locations: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    usual_hours: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    average_failed_login_ratio: Mapped[float] = mapped_column(
        Float,
        default=0.0,
        nullable=False,
    )
    average_location_anomaly: Mapped[float] = mapped_column(
        Float,
        default=0.0,
        nullable=False,
    )
    event_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    baseline_version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    user = relationship("User", back_populates="behavior_baseline")

    __table_args__ = (
        Index("ix_behavior_baselines_user_id", "user_id"),
    )