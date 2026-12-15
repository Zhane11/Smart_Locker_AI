"""xoa dong danh muc mau cu "Thuoc ke"

Dong nay do seed cu tao ra, khong thuoc 5 mon cua ngan dung chung (model YOLO khay
khong nhan dien no). Chi xoa khi chua co giao dich inventory nao dung toi.

Revision ID: e3a5c7d9f1b2
Revises: d2f4a6b8c0e1
Create Date: 2026-11-17

"""
from alembic import op
import sqlalchemy as sa


revision = 'e3a5c7d9f1b2'
down_revision = 'd2f4a6b8c0e1'
branch_labels = None
depends_on = None


def upgrade():
    bind = op.get_bind()
    rows = bind.execute(sa.text(
        "SELECT id FROM item_catalog "
        "WHERE item_name = 'Thuoc ke' AND yolo_class IS NULL")).fetchall()
    for (catalog_id,) in rows:
        used = bind.execute(
            sa.text("SELECT COUNT(*) FROM inventory WHERE catalog_id = :i"),
            {"i": catalog_id}).scalar()
        if not used:
            bind.execute(sa.text("DELETE FROM item_catalog WHERE id = :i"),
                         {"i": catalog_id})


def downgrade():
    # Du lieu mau cu, khong tao lai.
    pass
