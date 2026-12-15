"""inventory: dua bang ve dung schema cua model (sender_id, receiver_id, status)

Migration cc6936f4e03c tung tao bang inventory theo model moi (sender_id,
receiver_id, status, sent_at, received_at) nhung bi sua thanh no-op vi trung ten
bang voi migration 22f4e0994328. Ket qua: database van giu bang CU (owner_id,
verification_status, slot_id unique), lech voi model. Moi truy van dung
Inventory.sender_id deu loi "Unknown column", trong do co ca chuc nang xoa
nguoi dung.

Cach lam: tao bang moi inventory_new theo dung model, chep du lieu cu sang
(owner_id -> ca sender_id va receiver_id, status = PENDING, sent_at = created_at),
xoa bang cu, doi ten bang moi. Neu bang da dung schema moi thi bo qua.

Revision ID: b8e2f4a6c1d3
Revises: a7c3d9e1f2b4
Create Date: 2026-09-29

"""
from alembic import op
import sqlalchemy as sa


revision = 'b8e2f4a6c1d3'
down_revision = 'a7c3d9e1f2b4'
branch_labels = None
depends_on = None


def upgrade():
    bind = op.get_bind()
    cols = {c["name"] for c in sa.inspect(bind).get_columns("inventory")}
    if "sender_id" in cols:
        return  # đã đúng schema

    op.create_table(
        'inventory_new',
        sa.Column('slot_id', sa.Integer(), nullable=False),
        sa.Column('sender_id', sa.Integer(), nullable=False),
        sa.Column('receiver_id', sa.Integer(), nullable=False),
        sa.Column('catalog_id', sa.Integer(), nullable=True),
        sa.Column('custom_name', sa.String(length=150), nullable=True),
        sa.Column('quantity', sa.Integer(), nullable=False, server_default='1'),
        sa.Column('source', sa.Enum('CATALOG', 'USER_INPUT', name='inventorysource'),
                  nullable=False),
        sa.Column('status', sa.Enum('PENDING', 'RECEIVED', 'CANCELLED',
                                    name='inventorystatus'),
                  nullable=False, server_default='PENDING'),
        sa.Column('sent_at', sa.DateTime(), nullable=True),
        sa.Column('received_at', sa.DateTime(), nullable=True),
        sa.Column('image_path', sa.String(length=255), nullable=True),
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('created_at', sa.DateTime(), nullable=True),
        sa.Column('updated_at', sa.DateTime(), nullable=True),
        # Đặt tên FK tường minh: tên tự sinh (inventory_ibfk_N) đang bị bảng cũ
        # giữ, trùng tên sẽ lỗi khi đổi tên bảng.
        sa.ForeignKeyConstraint(['catalog_id'], ['item_catalog.id'],
                                name='fk_inventory_catalog'),
        sa.ForeignKeyConstraint(['receiver_id'], ['users.id'],
                                name='fk_inventory_receiver'),
        sa.ForeignKeyConstraint(['sender_id'], ['users.id'],
                                name='fk_inventory_sender'),
        sa.ForeignKeyConstraint(['slot_id'], ['locker_slots.id'],
                                name='fk_inventory_slot'),
        sa.PrimaryKeyConstraint('id'),
    )

    op.execute(
        "INSERT INTO inventory_new "
        "(id, slot_id, sender_id, receiver_id, catalog_id, custom_name, quantity, "
        " source, status, sent_at, received_at, image_path, created_at, updated_at) "
        "SELECT id, slot_id, owner_id, owner_id, catalog_id, custom_name, quantity, "
        " source, 'PENDING', created_at, NULL, image_path, created_at, updated_at "
        "FROM inventory"
    )
    op.drop_table('inventory')
    op.rename_table('inventory_new', 'inventory')


def downgrade():
    # Không quay về schema cũ: model hiện tại không dùng được với schema đó.
    pass
