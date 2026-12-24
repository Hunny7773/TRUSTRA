from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, Index, Integer, String, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.db.database import Base


class RiskAssessment(Base):
    __tablename__ = "risk_assessments"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    event_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("events.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )
    model_version_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("model_versions.id", ondelete="SET NULL"),
    )
    model_fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True)
    baseline_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    ml_score: Mapped[float] = mapped_column(Float, nullable=False)
    behavioral_score: Mapped[float] = mapped_column(Float, nullable=False)
    behavioral_deviation: Mapped[float] = mapped_column(Float, nullable=False)
    hybrid_score: Mapped[float] = mapped_column(Float, nullable=False)
    threshold: Mapped[float] = mapped_column(Float, nullable=False)
    risk_level: Mapped[str] = mapped_column(String(32), nullable=False)
    is_anomalous: Mapped[bool] = mapped_column(nullable=False)
    decision: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    event = relationship("Event", back_populates="risk_assessment")
    user = relationship("User", back_populates="risk_assessments")
    model_version = relationship(
        "ModelVersion",
        back_populates="risk_assessments",
    )
    factors = relationship(
        "RiskFactor",
        back_populates="assessment",
        cascade="all, delete-orphan",
    )
    alert = relationship(
        "Alert",
        back_populates="assessment",
        uselist=False,
    )

    __table_args__ = (
        Index("ix_risk_assessments_user_created", "user_id", "created_at"),
        Index("ix_risk_assessments_anomalous_created", "is_anomalous", "created_at"),
        Index("ix_risk_assessments_risk_level", "risk_level"),
    )


class RiskFactor(Base):
    __tablename__ = "risk_factors"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    assessment_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("risk_assessments.id", ondelete="CASCADE"),
        nullable=False,
    )
    factor_type: Mapped[str] = mapped_column(String(64), nullable=False)
    value: Mapped[str | None] = mapped_column(String(255))
    reason: Mapped[str] = mapped_column(String(500), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    assessment = relationship("RiskAssessment", back_populates="factors")

    __table_args__ = (
        Index("ix_risk_factors_assessment_id", "assessment_id"),
    )
