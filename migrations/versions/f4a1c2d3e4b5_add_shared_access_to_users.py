"""Add per-user shared-locker access.

Revision ID: f4a1c2d3e4b5
Revises: e01a38f0391f
Create Date: 2026-07-23
"""

from alembic import op
import sqlalchemy as sa


revision = "f4a1c2d3e4b5"
down_revision = "e01a38f0391f"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column(
        "users",
        sa.Column(
            "can_use_shared",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("0")
        )
    )


def downgrade():
    op.drop_column("users", "can_use_shared")
