"""Add informational event sequence evidence table.

Revision ID: c7e2a8f41d09
Revises: b4e7c1a9d602
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "c7e2a8f41d09"
down_revision: Union[str, Sequence[str], None] = "b4e7c1a9d602"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "event_sequence_evidences",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("assessment_id", sa.UUID(), nullable=False),
        sa.Column("event_id", sa.UUID(), nullable=False),
        sa.Column("user_id", sa.UUID(), nullable=False),
        sa.Column("engine_version", sa.String(length=32), nullable=False),
        sa.Column("observation_window_minutes", sa.Integer(), nullable=False),
        sa.Column("data_confidence", sa.String(length=16), nullable=False),
        sa.Column("missing_telemetry", sa.JSON(), nullable=False),
        sa.Column("findings", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["assessment_id"], ["risk_assessments.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["event_id"], ["events.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("assessment_id", name="uq_event_sequence_evidences_assessment"),
        sa.UniqueConstraint("event_id", name="uq_event_sequence_evidences_event"),
    )
    op.create_index("ix_event_sequence_evidences_user_created", "event_sequence_evidences", ["user_id", "created_at"])
    op.create_index("ix_event_sequence_evidences_event_id", "event_sequence_evidences", ["event_id"])


def downgrade() -> None:
    op.drop_index("ix_event_sequence_evidences_event_id", table_name="event_sequence_evidences")
    op.drop_index("ix_event_sequence_evidences_user_created", table_name="event_sequence_evidences")
    op.drop_table("event_sequence_evidences")
