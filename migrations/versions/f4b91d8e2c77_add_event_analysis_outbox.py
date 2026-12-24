"""Add durable event analysis jobs and worker heartbeats.

Revision ID: f4b91d8e2c77
Revises: d15a6b4c92e1
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "f4b91d8e2c77"
down_revision: Union[str, Sequence[str], None] = "d15a6b4c92e1"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "event_analysis_jobs",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("event_id", sa.UUID(), nullable=False),
        sa.Column("status", sa.String(length=24), server_default="pending", nullable=False),
        sa.Column("attempts", sa.Integer(), server_default="0", nullable=False),
        sa.Column("max_attempts", sa.Integer(), server_default="5", nullable=False),
        sa.Column("available_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("locked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("worker_id", sa.String(length=128), nullable=True),
        sa.Column("last_error", sa.String(length=1000), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["event_id"], ["events.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("event_id", name="uq_event_analysis_job_event"),
    )
    op.create_index("ix_event_analysis_jobs_ready", "event_analysis_jobs", ["status", "available_at", "created_at"])
    op.create_table(
        "analysis_worker_heartbeats",
        sa.Column("worker_id", sa.String(length=128), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("status", sa.String(length=24), server_default="running", nullable=False),
        sa.PrimaryKeyConstraint("worker_id"),
    )
    op.create_index("ix_analysis_worker_heartbeats_last_seen", "analysis_worker_heartbeats", ["last_seen_at"])


def downgrade() -> None:
    op.drop_index("ix_analysis_worker_heartbeats_last_seen", table_name="analysis_worker_heartbeats")
    op.drop_table("analysis_worker_heartbeats")
    op.drop_index("ix_event_analysis_jobs_ready", table_name="event_analysis_jobs")
    op.drop_table("event_analysis_jobs")
