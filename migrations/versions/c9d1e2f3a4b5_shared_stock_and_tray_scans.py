"""ngan dung chung: ton kho, giao dich lay/bo, lan chup khay

- item_catalog: them yolo_class (ten lop model YOLO khay) va shared_quantity
  (so luong dang co trong ngan dung chung).
- shared_transactions: moi lan nguoi dung khai lay ra / bo vao o kiosk, hoac
  admin chinh ton kho.
- tray_scans: moi lan camera khay chup (anh + loai do YOLO thay).
- Dua 5 mon cua model YOLO vao item_catalog. Dong "But bi" cu duoc doi ten
  thanh "Bút bi" va gan yolo_class, khong tao dong trung.

Revision ID: c9d1e2f3a4b5
Revises: b8e2f4a6c1d3
Create Date: 2026-11-16

"""
import unicodedata
from datetime import datetime

from alembic import op
import sqlalchemy as sa


revision = 'c9d1e2f3a4b5'
down_revision = 'b8e2f4a6c1d3'
branch_labels = None
depends_on = None


SHARED_ITEMS = [
    ("but_bi", "Bút bi"),
    ("so_tay", "Sổ tay"),
    ("bang_keo", "Băng keo"),
    ("kep_giay", "Kẹp giấy"),
    ("hop_ghim", "Hộp ghim"),
]


def _plain(text):
    """Bo dau, viet thuong: "Bút bi" va "But bi" coi la mot."""
    text = unicodedata.normalize("NFD", text or "").replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in text if unicodedata.category(c) != "Mn").strip().lower()


def _seed_shared_items(bind):
    rows = bind.execute(sa.text(
        "SELECT id, item_name, yolo_class FROM item_catalog")).fetchall()
    by_class = {r[2]: r[0] for r in rows if r[2]}
    by_name = {_plain(r[1]): r[0] for r in rows}
    now = datetime.now()

    for yolo_class, name in SHARED_ITEMS:
        if yolo_class in by_class:
            continue
        existing_id = by_name.get(_plain(name))
        if existing_id:
            bind.execute(
                sa.text("UPDATE item_catalog SET item_name = :n, yolo_class = :y "
                        "WHERE id = :i"),
                {"n": name, "y": yolo_class, "i": existing_id})
        else:
            bind.execute(
                sa.text("INSERT INTO item_catalog "
                        "(item_name, category, yolo_class, shared_quantity, "
                        "created_at, updated_at) "
                        "VALUES (:n, :c, :y, 0, :t, :t)"),
                {"n": name, "c": "Văn phòng phẩm", "y": yolo_class, "t": now})


def upgrade():
    with op.batch_alter_table('item_catalog', schema=None) as batch_op:
        batch_op.add_column(sa.Column('yolo_class', sa.String(length=50), nullable=True))
        batch_op.add_column(sa.Column('shared_quantity', sa.Integer(),
                                      nullable=False, server_default='0'))
        batch_op.create_unique_constraint('uq_item_catalog_yolo_class', ['yolo_class'])

    op.create_table(
        'shared_transactions',
        sa.Column('catalog_id', sa.Integer(), nullable=False),
        sa.Column('user_id', sa.Integer(), nullable=True),
        sa.Column('user_name', sa.String(length=100), nullable=True),
        sa.Column('session_id', sa.Integer(), nullable=True),
        sa.Column('delta', sa.Integer(), nullable=False),
        sa.Column('balance_after', sa.Integer(), nullable=False),
        sa.Column('kind', sa.String(length=20), nullable=False),
        sa.Column('note', sa.String(length=255), nullable=True),
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('created_at', sa.DateTime(), nullable=True),
        sa.Column('updated_at', sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(['catalog_id'], ['item_catalog.id']),
        sa.ForeignKeyConstraint(['user_id'], ['users.id']),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_shared_transactions_session_id',
                    'shared_transactions', ['session_id'])

    op.create_table(
        'tray_scans',
        sa.Column('session_id', sa.Integer(), nullable=True),
        sa.Column('source', sa.String(length=30), nullable=True),
        sa.Column('status', sa.String(length=40), nullable=False),
        sa.Column('image_path', sa.String(length=255), nullable=True),
        sa.Column('detected', sa.Text(), nullable=True),
        sa.Column('model_name', sa.String(length=100), nullable=True),
        sa.Column('elapsed_ms', sa.Float(), nullable=True),
        sa.Column('error', sa.String(length=255), nullable=True),
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('created_at', sa.DateTime(), nullable=True),
        sa.Column('updated_at', sa.DateTime(), nullable=True),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_tray_scans_session_id', 'tray_scans', ['session_id'])

    _seed_shared_items(op.get_bind())


def downgrade():
    op.drop_index('ix_tray_scans_session_id', table_name='tray_scans')
    op.drop_table('tray_scans')
    op.drop_index('ix_shared_transactions_session_id',
                  table_name='shared_transactions')
    op.drop_table('shared_transactions')
    with op.batch_alter_table('item_catalog', schema=None) as batch_op:
        batch_op.drop_constraint('uq_item_catalog_yolo_class', type_='unique')
        batch_op.drop_column('shared_quantity')
        batch_op.drop_column('yolo_class')
