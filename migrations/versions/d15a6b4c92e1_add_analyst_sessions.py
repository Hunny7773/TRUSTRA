"""Add revocable analyst sessions."""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "d15a6b4c92e1"
down_revision: Union[str, Sequence[str], None] = "c24f45b18a2d"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.alter_column("user_accounts", "role", server_default="viewer")
    op.create_table(
        "analyst_sessions",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("account_id", sa.UUID(), nullable=False),
        sa.Column("token_hash", sa.String(64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("revoked_at", sa.DateTime(timezone=True)),
        sa.ForeignKeyConstraint(["account_id"], ["user_accounts.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("token_hash"),
    )
    op.create_index("ix_analyst_sessions_account", "analyst_sessions", ["account_id"])


def downgrade() -> None:
    op.drop_index("ix_analyst_sessions_account", table_name="analyst_sessions")
    op.drop_table("analyst_sessions")
