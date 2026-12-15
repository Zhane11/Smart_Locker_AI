"""siet rang buoc database: khoa ngoai ON DELETE, CHECK, NOT NULL, UNIQUE, index

Ra soat 17/11/2026. Truoc day cac khoa ngoai deu la NO ACTION va khong co CHECK
nen du lieu sai (so luong am, ma phuong thuc la, phien dong truoc khi mo...) van
ghi duoc, xoa user phai nho xoa tay tung bang.

- Khoa ngoai co hanh dong khi xoa:
    SET NULL : access_logs, face_recognition_logs, shared_transactions.user_id,
               locker_slots.owner_id, shared_transactions/tray_scans.session_id
    CASCADE  : face_data, locker_sessions, inventory, locker_slots.locker_id
  Moi nhom giu dung quy tac ma UserService.delete_user dang thuc hien bang code,
  nen app chay nhu cu, nhung neu ai xoa thang trong DB thi van khong mo coi.
- Them khoa ngoai shared_transactions.session_id / tray_scans.session_id ->
  locker_sessions.id (truoc day chi la so nguyen, co the tro vao phien khong ton tai).
- UNIQUE locker_slots.owner_id: moi nguoi toi da mot ngan.
- CHECK: so luong >= 0, delta khac 0, method/result/status chi nhan tap gia tri
  da biet, live_prob trong [0,1], ended_at >= started_at...
- NOT NULL: users.is_active, alerts.level/status, face_recognition_logs.recognized,
  locker_sessions.status (truoc do cho phep NULL du code luon gan gia tri).
- Index cho cac truy van trang admin: nhat ky theo thoi gian, canh bao chua xu ly,
  phien theo trang thai, kho ngan chung theo mon.

Moi kiem tra du lieu chay TRUOC khi sua bat ky cau truc nao: neu co dong vi pham
thi dung ngay va in ra, khong de DB o nua chung (DDL cua MySQL khong rollback duoc).

Revision ID: f5b7d9e1a3c4
Revises: e3a5c7d9f1b2
Create Date: 2026-11-17

"""
from alembic import op
import sqlalchemy as sa


revision = 'f5b7d9e1a3c4'
down_revision = 'e3a5c7d9f1b2'
branch_labels = None
depends_on = None


# (bang, ten rang buoc, bieu thuc phai dung)
CHECKS = [
    ("users", "ck_users_failed_attempts", "failed_attempts >= 0"),
    ("locker_slots", "ck_locker_slots_number", "slot_number >= 1"),
    ("locker_sessions", "ck_locker_sessions_status",
     "status IN ('ACTIVE','CLOSED','NOT_OPENED','FAILED','REPLACED','ABORTED')"),
    ("locker_sessions", "ck_locker_sessions_time",
     "ended_at IS NULL OR ended_at >= started_at"),
    ("access_logs", "ck_access_logs_method",
     "method IN ('FACE','PASSWORD','WEB','KIOSK','DOOR','SYSTEM','REGISTER')"),
    ("access_logs", "ck_access_logs_result",
     "result IN ('SUCCESS','FAILED')"),
    ("face_recognition_logs", "ck_face_logs_live_prob",
     "live_prob IS NULL OR (live_prob >= 0 AND live_prob <= 1)"),
    ("inventory", "ck_inventory_quantity", "quantity > 0"),
    ("inventory", "ck_inventory_time",
     "received_at IS NULL OR sent_at IS NULL OR received_at >= sent_at"),
    ("item_catalog", "ck_item_catalog_shared_quantity", "shared_quantity >= 0"),
    ("shared_transactions", "ck_shared_tx_delta", "delta <> 0"),
    ("shared_transactions", "ck_shared_tx_balance", "balance_after >= 0"),
    ("shared_transactions", "ck_shared_tx_kind",
     "kind IN ('DECLARE','ADJUST')"),
    ("tray_scans", "ck_tray_scans_elapsed",
     "elapsed_ms IS NULL OR elapsed_ms >= 0"),
]

# (bang, cot, bang tham chieu, cot tham chieu, ON DELETE)
FOREIGN_KEYS = [
    ("access_logs", "user_id", "users", "id", "SET NULL"),
    ("access_logs", "slot_id", "locker_slots", "id", "SET NULL"),
    ("face_data", "user_id", "users", "id", "CASCADE"),
    ("face_recognition_logs", "user_id", "users", "id", "SET NULL"),
    ("inventory", "slot_id", "locker_slots", "id", "CASCADE"),
    ("inventory", "sender_id", "users", "id", "CASCADE"),
    ("inventory", "receiver_id", "users", "id", "CASCADE"),
    ("locker_sessions", "user_id", "users", "id", "CASCADE"),
    ("locker_sessions", "slot_id", "locker_slots", "id", "CASCADE"),
    ("locker_slots", "locker_id", "lockers", "id", "CASCADE"),
    ("locker_slots", "owner_id", "users", "id", "SET NULL"),
    ("shared_transactions", "user_id", "users", "id", "SET NULL"),
]

# Khoa ngoai moi (truoc day khong co)
NEW_FOREIGN_KEYS = [
    ("shared_transactions", "session_id", "locker_sessions", "id", "SET NULL"),
    ("tray_scans", "session_id", "locker_sessions", "id", "SET NULL"),
]

# (ten index, bang, cac cot)
INDEXES = [
    ("ix_access_logs_created_at", "access_logs", ["created_at"]),
    ("ix_face_logs_created_at", "face_recognition_logs", ["created_at"]),
    ("ix_alerts_status_created", "alerts", ["status", "created_at"]),
    ("ix_locker_sessions_status", "locker_sessions", ["status"]),
    ("ix_inventory_receiver_status", "inventory", ["receiver_id", "status"]),
    ("ix_shared_tx_catalog_created", "shared_transactions",
     ["catalog_id", "created_at"]),
]


def _fk_name(inspector, table, column):
    """Ten that cua khoa ngoai tren (table, column); khong cung ten giua PC va Pi."""
    for fk in inspector.get_foreign_keys(table):
        if fk["constrained_columns"] == [column]:
            return fk["name"]
    return None


def _precheck(bind):
    problems = []
    for table, name, expr in CHECKS:
        n = bind.execute(sa.text(
            f"SELECT COUNT(*) FROM {table} WHERE NOT ({expr})")).scalar()
        if n:
            problems.append(f"{table}: {n} dong vi pham {name} ({expr})")

    dup = bind.execute(sa.text(
        "SELECT owner_id, COUNT(*) FROM locker_slots "
        "WHERE owner_id IS NOT NULL GROUP BY owner_id HAVING COUNT(*) > 1"
    )).fetchall()
    if dup:
        problems.append(f"locker_slots: nguoi dung so huu nhieu ngan {dup}")

    # Cac cot NOT NULL moi: NULL se duoc dien gia tri mac dinh o buoc sau,
    # khong coi la loi. Chi bao khi gia tri khong nam trong tap hop le.
    if problems:
        raise RuntimeError(
            "Khong the siet rang buoc, sua du lieu sau roi chay lai:\n  "
            + "\n  ".join(problems))


def upgrade():
    bind = op.get_bind()
    inspector = sa.inspect(bind)

    _precheck(bind)

    # 1. Dien gia tri cho cot sap thanh NOT NULL
    bind.execute(sa.text("UPDATE users SET is_active = 1 WHERE is_active IS NULL"))
    bind.execute(sa.text("UPDATE alerts SET level = 'INFO' WHERE level IS NULL"))
    bind.execute(sa.text("UPDATE alerts SET status = 0 WHERE status IS NULL"))
    bind.execute(sa.text(
        "UPDATE face_recognition_logs SET recognized = 0 WHERE recognized IS NULL"))
    bind.execute(sa.text(
        "UPDATE locker_sessions SET status = 'ABORTED' WHERE status IS NULL"))

    # 2. session_id tro vao phien khong ton tai -> NULL de them duoc khoa ngoai
    for table in ("shared_transactions", "tray_scans"):
        bind.execute(sa.text(
            f"UPDATE {table} SET session_id = NULL WHERE session_id IS NOT NULL "
            "AND session_id NOT IN (SELECT id FROM locker_sessions)"))

    # 3. NOT NULL
    op.alter_column("users", "is_active", existing_type=sa.Boolean(),
                    nullable=False)
    op.alter_column("alerts", "level",
                    existing_type=sa.Enum("INFO", "WARNING", "ERROR",
                                          name="alertlevel"),
                    nullable=False)
    op.alter_column("alerts", "status", existing_type=sa.Boolean(),
                    nullable=False)
    op.alter_column("face_recognition_logs", "recognized",
                    existing_type=sa.Boolean(), nullable=False)
    op.alter_column("locker_sessions", "status",
                    existing_type=sa.String(20), nullable=False)

    # 4. UNIQUE owner_id
    op.create_unique_constraint("uq_locker_slots_owner", "locker_slots",
                                ["owner_id"])

    # 5. CHECK
    for table, name, expr in CHECKS:
        op.create_check_constraint(name, table, expr)

    # 6. Khoa ngoai: bo cai cu (NO ACTION), tao lai co ON DELETE
    for table, column, ref_table, ref_col, ondelete in FOREIGN_KEYS:
        old = _fk_name(inspector, table, column)
        if old:
            op.drop_constraint(old, table, type_="foreignkey")
        op.create_foreign_key(f"fk_{table}_{column}", table, ref_table,
                              [column], [ref_col], ondelete=ondelete)
    for table, column, ref_table, ref_col, ondelete in NEW_FOREIGN_KEYS:
        op.create_foreign_key(f"fk_{table}_{column}", table, ref_table,
                              [column], [ref_col], ondelete=ondelete)

    # 7. Index
    for name, table, cols in INDEXES:
        op.create_index(name, table, cols)


def downgrade():
    bind = op.get_bind()
    inspector = sa.inspect(bind)

    for name, table, _cols in INDEXES:
        op.drop_index(name, table_name=table)

    for table, column, _rt, _rc, _od in NEW_FOREIGN_KEYS:
        op.drop_constraint(f"fk_{table}_{column}", table, type_="foreignkey")
    for table, column, ref_table, ref_col, _ondelete in FOREIGN_KEYS:
        op.drop_constraint(f"fk_{table}_{column}", table, type_="foreignkey")
        op.create_foreign_key(None, table, ref_table, [column], [ref_col])

    for table, name, _expr in CHECKS:
        op.drop_constraint(name, table, type_="check")

    op.drop_constraint("uq_locker_slots_owner", "locker_slots", type_="unique")

    op.alter_column("locker_sessions", "status", existing_type=sa.String(20),
                    nullable=True)
    op.alter_column("face_recognition_logs", "recognized",
                    existing_type=sa.Boolean(), nullable=True)
    op.alter_column("alerts", "status", existing_type=sa.Boolean(),
                    nullable=True)
    op.alter_column("alerts", "level",
                    existing_type=sa.Enum("INFO", "WARNING", "ERROR",
                                          name="alertlevel"),
                    nullable=True)
    op.alter_column("users", "is_active", existing_type=sa.Boolean(),
                    nullable=True)
