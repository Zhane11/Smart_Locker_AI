"""tray_scans: them ket qua phat hien vat la (so anh khay trong)

Tu chi duoc chua dung 5 mon co dinh. Moi lan chup khay so voi anh khay trong:
vung doi mau/do sang ma cac hop YOLO khong giai thich duoc la vat la.

- foreign_status: ok / no_reference (chua chup anh khay trong) /
  reference_mismatch (camera bi doi, anh nen khong con khop). NULL = chua kiem.
- foreign_count: so vung la tim thay.
- foreign_regions: JSON [{"bbox": [x, y, w, h], "area": px}, ...] theo anh 800x600.

Revision ID: a6c8e0f2b4d6
Revises: f5b7d9e1a3c4
Create Date: 2026-11-18

"""
from alembic import op
import sqlalchemy as sa


revision = 'a6c8e0f2b4d6'
down_revision = 'f5b7d9e1a3c4'
branch_labels = None
depends_on = None


def upgrade():
    op.add_column('tray_scans', sa.Column('foreign_status', sa.String(30), nullable=True))
    op.add_column('tray_scans', sa.Column('foreign_count', sa.Integer(), nullable=True))
    op.add_column('tray_scans', sa.Column('foreign_regions', sa.Text(), nullable=True))
    op.create_check_constraint(
        'ck_tray_scans_foreign_count', 'tray_scans',
        'foreign_count IS NULL OR foreign_count >= 0')


def downgrade():
    op.drop_constraint('ck_tray_scans_foreign_count', 'tray_scans', type_='check')
    op.drop_column('tray_scans', 'foreign_regions')
    op.drop_column('tray_scans', 'foreign_count')
    op.drop_column('tray_scans', 'foreign_status')
