"""Record the loaded model artifact fingerprint on assessments.

Revision ID: e83c0d91a642
Revises: f4b91d8e2c77
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "e83c0d91a642"
down_revision: Union[str, Sequence[str], None] = "f4b91d8e2c77"
branch_labels = None
depends_on = None


def upgrade() -> None:
    columns = {column["name"] for column in sa.inspect(op.get_bind()).get_columns("risk_assessments")}
    if "model_fingerprint" not in columns:
        op.add_column("risk_assessments", sa.Column("model_fingerprint", sa.String(length=64), nullable=True))


def downgrade() -> None:
    columns = {column["name"] for column in sa.inspect(op.get_bind()).get_columns("risk_assessments")}
    if "model_fingerprint" in columns:
        op.drop_column("risk_assessments", "model_fingerprint")
