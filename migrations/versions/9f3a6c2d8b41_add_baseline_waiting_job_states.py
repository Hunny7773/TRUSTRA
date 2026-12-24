"""Add baseline waiting and operator-facing job reasons.

Revision ID: 9f3a6c2d8b41
Revises: e83c0d91a642
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "9f3a6c2d8b41"
down_revision: Union[str, Sequence[str], None] = "e83c0d91a642"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("event_analysis_jobs", sa.Column("status_reason", sa.String(length=500), nullable=True))
    op.execute("UPDATE event_analysis_jobs SET status = 'queued' WHERE status = 'pending'")


def downgrade() -> None:
    op.execute("UPDATE event_analysis_jobs SET status = 'pending' WHERE status = 'queued'")
    op.execute("UPDATE event_analysis_jobs SET status = 'failed', last_error = COALESCE(status_reason, 'Job was waiting for baseline during downgrade.') WHERE status = 'pending_baseline'")
    op.execute("UPDATE event_analysis_jobs SET status = 'failed', last_error = COALESCE(status_reason, 'Job was excluded during downgrade.') WHERE status = 'excluded'")
    op.drop_column("event_analysis_jobs", "status_reason")
