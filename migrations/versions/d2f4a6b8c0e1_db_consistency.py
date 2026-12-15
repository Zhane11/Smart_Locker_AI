"""ra soat du lieu: rang buoc so ngan, cau hinh mac dinh, sua du lieu lech

- locker_slots: UNIQUE (locker_id, slot_number). So ngan la so relay ESP32 kich,
  trung so thi mo nham ngan.
- Du lieu (chay giong nhau tren PC va Pi):
  * ngan ca nhan co chu ma slot_status = EMPTY  -> OCCUPIED, khong chu ma
    OCCUPIED -> EMPTY (du lieu cu truoc khi sua LockerService.assign_owner);
  * physical_status dua ve ONLINE; app tu cap nhat lai theo ket noi ESP32 that
    moi lan khoi dong;
  * item_catalog: cac mon cua ngan dung chung chua co category -> Van phong pham;
  * system_configs: them door_open_warn_seconds = 60 neu chua co, de chinh duoc
    tren trang Cau hinh;
  * admin duoc mien co che khoa nen failed_attempts cua admin dua ve 0.

Revision ID: d2f4a6b8c0e1
Revises: c9d1e2f3a4b5
Create Date: 2026-11-17

"""
from datetime import datetime

from alembic import op
import sqlalchemy as sa


revision = 'd2f4a6b8c0e1'
down_revision = 'c9d1e2f3a4b5'
branch_labels = None
depends_on = None


def upgrade():
    bind = op.get_bind()

    duplicates = bind.execute(sa.text(
        "SELECT locker_id, slot_number, COUNT(*) FROM locker_slots "
        "GROUP BY locker_id, slot_number HAVING COUNT(*) > 1")).fetchall()
    if duplicates:
        raise RuntimeError(
            f"locker_slots co ngan trung so, sua tay truoc khi chay tiep: {duplicates}")

    with op.batch_alter_table('locker_slots', schema=None) as batch_op:
        batch_op.create_unique_constraint(
            'uq_locker_slots_locker_slot', ['locker_id', 'slot_number'])

    bind.execute(sa.text(
        "UPDATE locker_slots SET slot_status = 'OCCUPIED' "
        "WHERE mode = 'USER' AND owner_id IS NOT NULL AND slot_status <> 'OCCUPIED'"))
    bind.execute(sa.text(
        "UPDATE locker_slots SET slot_status = 'EMPTY' "
        "WHERE mode = 'USER' AND owner_id IS NULL AND slot_status <> 'EMPTY'"))
    bind.execute(sa.text(
        "UPDATE locker_slots SET physical_status = 'ONLINE' "
        "WHERE physical_status <> 'ONLINE'"))

    bind.execute(
        sa.text("UPDATE item_catalog SET category = :c "
                "WHERE yolo_class IS NOT NULL AND (category IS NULL OR category = '')"),
        {"c": "Văn phòng phẩm"})

    exists = bind.execute(sa.text(
        "SELECT COUNT(*) FROM system_configs "
        "WHERE config_key = 'door_open_warn_seconds'")).scalar()
    if not exists:
        now = datetime.now()
        bind.execute(
            sa.text("INSERT INTO system_configs "
                    "(config_key, config_value, description, created_at, updated_at) "
                    "VALUES (:k, :v, :d, :t, :t)"),
            {"k": "door_open_warn_seconds", "v": "60",
             "d": "Cửa ngăn mở quá số giây này mà chưa đóng thì cảnh báo (10-3600)",
             "t": now})

    bind.execute(sa.text(
        "UPDATE users SET failed_attempts = 0 "
        "WHERE failed_attempts <> 0 AND role_id IN "
        "(SELECT id FROM roles WHERE role_name = 'ADMIN')"))


def downgrade():
    # Chi go rang buoc; cac sua du lieu la sua loi nen khong hoan lai.
    with op.batch_alter_table('locker_slots', schema=None) as batch_op:
        batch_op.drop_constraint('uq_locker_slots_locker_slot', type_='unique')
