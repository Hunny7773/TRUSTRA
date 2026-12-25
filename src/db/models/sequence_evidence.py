from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Index, Integer, JSON, String, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from src.db.database import Base


class EventSequenceEvidence(Base):
    """Informational sequence-engine findings attached to a risk assessment.

    Deliberately kept separate from RiskAssessment and RiskFactor so:
    1. Existing numerical risk scores and alert decisions are never altered.
    2. Older database schemas (e.g., trustra before migration) keep working
       without UndefinedColumn errors until explicitly migrated.
    """

    __tablename__ = "event_sequence_evidences"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    assessment_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("risk_assessments.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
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
    engine_version: Mapped[str] = mapped_column(String(32), nullable=False)
    observation_window_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    data_confidence: Mapped[str] = mapped_column(String(16), nullable=False)
    missing_telemetry: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    findings: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    __table_args__ = (
        Index("ix_event_sequence_evidences_user_created", "user_id", "created_at"),
        Index("ix_event_sequence_evidences_event_id", "event_id"),
    )
