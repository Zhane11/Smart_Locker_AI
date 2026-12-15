"""create inventory

Revision ID: cc6936f4e03c
Revises: f4a1c2d3e4b5
Create Date: 2026-07-23 12:36:57.833521

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = 'cc6936f4e03c'
down_revision = 'f4a1c2d3e4b5'
branch_labels = None
depends_on = None


def upgrade():
    # Bảng inventory đã được tạo trong migration 22f4e0994328 — bỏ qua.
    pass


def downgrade():
    pass
