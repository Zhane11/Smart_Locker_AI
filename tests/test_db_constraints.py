"""Kiểm các ràng buộc CHECK / UNIQUE / NOT NULL của database (SQLite thi hành CHECK như MySQL).

Khoá ngoại ON DELETE kiểm riêng trên MySQL thật bằng migration f5b7d9e1a3c4.
"""

import re
from pathlib import Path

import pytest
from sqlalchemy.exc import IntegrityError

from app.extensions import db
from app.models import (
    AccessLog, Alert, FaceRecognitionLog, Inventory, ItemCatalog, LockerSession,
    LockerSlot, SharedTransaction, TrayScan, User,
)
from app.models.base import now_vn
from app.enums.inventory import InventorySource

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def session(app):
    with app.app_context():
        yield db.session
        db.session.rollback()


def _expect_rejected(session, obj):
    session.add(obj)
    with pytest.raises(IntegrityError):
        session.flush()
    session.rollback()


def _any_user(session):
    return User.query.first()


def _slot(session, number):
    return LockerSlot.query.filter_by(slot_number=number).first()


def test_access_log_method_and_result_whitelist(session):
    _expect_rejected(session, AccessLog(method="LA", result="SUCCESS"))
    _expect_rejected(session, AccessLog(method="FACE", result="OK"))
    session.add(AccessLog(method="DOOR", result="SUCCESS", message="ok"))
    session.flush()
    session.rollback()


def test_every_method_used_in_code_is_allowed():
    """Mọi method="..." viết trong app/ phải nằm trong AccessLog.METHODS."""
    used = set()
    for path in (ROOT / "app").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        used.update(re.findall(r'method="([A-Z_]+)"', text))
        used.update(re.findall(r'METHOD_[A-Z]+\s*=\s*"([A-Z_]+)"', text))
    unknown = used - set(AccessLog.METHODS)
    assert not unknown, f"method chưa có trong AccessLog.METHODS: {unknown}"


def test_access_log_service_coerces_unknown_values(session):
    from app.services.access_log_service import AccessLogService
    AccessLogService.write(None, None, "KY_LA", "KY_LA", "thử")
    row = AccessLog.query.order_by(AccessLog.id.desc()).first()
    assert (row.method, row.result) == ("SYSTEM", "FAILED")
    assert "KY_LA" in row.message


def test_shared_quantity_not_negative(session):
    item = ItemCatalog.query.filter(ItemCatalog.yolo_class.isnot(None)).first()
    item.shared_quantity = -1
    with pytest.raises(IntegrityError):
        session.flush()
    session.rollback()


def test_shared_transaction_rules(session):
    item = ItemCatalog.query.filter(ItemCatalog.yolo_class.isnot(None)).first()
    base = dict(catalog_id=item.id, kind="DECLARE")
    _expect_rejected(session, SharedTransaction(delta=0, balance_after=1, **base))
    _expect_rejected(session, SharedTransaction(delta=1, balance_after=-1, **base))
    _expect_rejected(session, SharedTransaction(
        delta=1, balance_after=1, catalog_id=item.id, kind="KHAC"))


def test_inventory_quantity_and_time(session):
    user = _any_user(session)
    slot = _slot(session, 1)
    base = dict(slot_id=slot.id, sender_id=user.id, receiver_id=user.id,
                source=InventorySource.USER_INPUT, custom_name="x")
    _expect_rejected(session, Inventory(quantity=0, **base))
    t = now_vn()
    _expect_rejected(session, Inventory(
        quantity=1, sent_at=t, received_at=t.replace(year=t.year - 1), **base))


def test_locker_session_status_and_time(session):
    user = _any_user(session)
    slot = _slot(session, 1)
    t = now_vn()
    _expect_rejected(session, LockerSession(
        user_id=user.id, slot_id=slot.id, status="LUNG_TUNG", started_at=t))
    _expect_rejected(session, LockerSession(
        user_id=user.id, slot_id=slot.id, status="CLOSED", started_at=t,
        ended_at=t.replace(year=t.year - 1)))


def test_live_prob_range(session):
    _expect_rejected(session, FaceRecognitionLog(recognized=False, live_prob=1.5))
    _expect_rejected(session, FaceRecognitionLog(recognized=False, live_prob=-0.1))
    session.add(FaceRecognitionLog(recognized=False, live_prob=None))
    session.flush()
    session.rollback()


def test_one_slot_per_owner(session):
    """Hai ngăn cùng chủ bị từ chối; nhiều ngăn chưa có chủ (NULL) thì được."""
    s2, s3 = _slot(session, 2), _slot(session, 3)
    s2.owner_id = s3.owner_id = _any_user(session).id
    with pytest.raises(IntegrityError):
        session.flush()
    session.rollback()


def test_tray_scan_elapsed_not_negative(session):
    _expect_rejected(session, TrayScan(status="counted", elapsed_ms=-5))


def test_alert_level_and_status_not_null(session):
    # SQL thô: ORM tự điền giá trị mặc định khi gán None nên không thử được qua model
    from sqlalchemy import text
    for sql in ("INSERT INTO alerts (title, level, status) VALUES ('x', NULL, 0)",
                "INSERT INTO alerts (title, level, status) VALUES ('x', 'INFO', NULL)"):
        with pytest.raises(IntegrityError):
            session.execute(text(sql))
        session.rollback()


def test_inventory_validation_messages(session):
    from app.services.inventory_service import InventoryService
    user = _any_user(session)
    other = User.query.filter(User.id != user.id).first()
    cases = [
        (None, 1, InventorySource.USER_INPUT, None, "a"),
        (user, 1, InventorySource.USER_INPUT, None, "a"),     # gửi cho chính mình
        (other, 0, InventorySource.USER_INPUT, None, "a"),
        (other, 5000, InventorySource.USER_INPUT, None, "a"),
        (other, "3", InventorySource.USER_INPUT, None, "a"),
        (other, 1, InventorySource.CATALOG, None, None),
        (other, 1, InventorySource.USER_INPUT, None, "   "),
    ]
    for receiver, qty, source, catalog, name in cases:
        with pytest.raises(ValueError):
            InventoryService.validate_send(user, receiver, qty, source, catalog, name)
    InventoryService.validate_send(
        user, other, 2, InventorySource.USER_INPUT, None, "Bút")
