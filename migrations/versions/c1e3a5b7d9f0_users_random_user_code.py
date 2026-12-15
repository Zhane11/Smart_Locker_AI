"""users: them user_code (ma nguoi dung ngau nhien 6 chu so, khong trung)

Ngan dung chung go ma nguoi dung truoc PIN. Ban truoc dung users.id lam ma, nhung
id tang dan 1, 2, 3... nen ai cung doan duoc ma nguoi khac de do PIN hay co tinh go
sai cho khoa tai khoan ho. Gio moi tai khoan co ma ngau nhien rieng (secrets).

Tai khoan dang co duoc cap ma ngay trong migration; ma in ra man hinh de bao lai
cho tung nguoi (ma khong bi mat).

Revision ID: c1e3a5b7d9f0
Revises: b7d9f1a3c5e7
Create Date: 2026-11-22

"""
import secrets

import sqlalchemy as sa
from alembic import op


revision = 'c1e3a5b7d9f0'
down_revision = 'b7d9f1a3c5e7'
branch_labels = None
depends_on = None


def _random_code():
    return str(100000 + secrets.randbelow(900000))


def upgrade():
    op.add_column('users', sa.Column('user_code', sa.String(10), nullable=True))

    bind = op.get_bind()
    users = bind.execute(sa.text("SELECT id, username FROM users ORDER BY id")).fetchall()
    used = set()
    for user_id, username in users:
        code = _random_code()
        while code in used:
            code = _random_code()
        used.add(code)
        bind.execute(sa.text("UPDATE users SET user_code = :c WHERE id = :i"),
                     {"c": code, "i": user_id})
        print(f"[c1e3a5b7d9f0] {username}: ma nguoi dung {code}")

    op.alter_column('users', 'user_code', existing_type=sa.String(10), nullable=False)
    op.create_unique_constraint('uq_users_user_code', 'users', ['user_code'])


def downgrade():
    op.drop_constraint('uq_users_user_code', 'users', type_='unique')
    op.drop_column('users', 'user_code')
