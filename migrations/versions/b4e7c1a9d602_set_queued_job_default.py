"""Use queued as the database default for analysis jobs.

Revision ID: b4e7c1a9d602
Revises: 9f3a6c2d8b41
"""
from typing import Sequence, Union

from alembic import op


revision: str = "b4e7c1a9d602"
down_revision: Union[str, Sequence[str], None] = "9f3a6c2d8b41"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.alter_column("event_analysis_jobs", "status", server_default="queued")


def downgrade() -> None:
    op.alter_column("event_analysis_jobs", "status", server_default="pending")
