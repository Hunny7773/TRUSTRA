"""Add versioned behavioral profiles and maturity."""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "c24f45b18a2d"
down_revision: Union[str, Sequence[str], None] = "3efe0e851902"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("risk_assessments", sa.Column("baseline_version", sa.Integer(), nullable=True))
    op.add_column("behavior_baselines", sa.Column("maturity", sa.String(32), server_default="insufficient_history", nullable=False))
    op.add_column("behavior_baselines", sa.Column("profile", sa.JSON(), server_default=sa.text("'{}'"), nullable=False))
    op.create_table(
        "behavior_baseline_versions",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("baseline_id", sa.UUID(), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("profile", sa.JSON(), nullable=False),
        sa.Column("source_event_ids", sa.JSON(), nullable=False),
        sa.Column("change_reason", sa.String(length=200), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["baseline_id"], ["behavior_baselines.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("baseline_id", "version", name="uq_baseline_version"),
    )


def downgrade() -> None:
    op.drop_table("behavior_baseline_versions")
    op.drop_column("behavior_baselines", "profile")
    op.drop_column("behavior_baselines", "maturity")
    op.drop_column("risk_assessments", "baseline_version")
