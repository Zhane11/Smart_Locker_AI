"""face_recognition_logs: them live_prob, source, note

Ghi lai day du moi lan nhan dien that bai o kiosk (mat la, mat gia) de admin
xem lai: xac suat mat that cua MiniFASNet, nguon (KIOSK / WORKER) va ghi chu.

Revision ID: a7c3d9e1f2b4
Revises: cc6936f4e03c
Create Date: 2026-09-27

"""
from alembic import op
import sqlalchemy as sa


revision = 'a7c3d9e1f2b4'
down_revision = 'cc6936f4e03c'
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table('face_recognition_logs', schema=None) as batch_op:
        batch_op.add_column(sa.Column('live_prob', sa.Float(), nullable=True))
        batch_op.add_column(sa.Column('source', sa.String(length=20), nullable=True))
        batch_op.add_column(sa.Column('note', sa.String(length=255), nullable=True))


def downgrade():
    with op.batch_alter_table('face_recognition_logs', schema=None) as batch_op:
        batch_op.drop_column('note')
        batch_op.drop_column('source')
        batch_op.drop_column('live_prob')
