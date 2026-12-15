"""Cho trang quản trị biết dữ liệu đã đổi để tự làm mới, không phải bấm F5.

Trình duyệt hỏi /live/version mỗi 2 giây. Chuỗi trả về chỉ đổi khi dữ liệu
đổi; lúc đó static/js/live_update.js mới tải lại nội dung trang (cùng URL,
cùng bộ lọc) và thay phần đã khác.

Hai nguồn ghép lại:
- Bộ đếm trong tiến trình: tăng sau mỗi commit có thêm/sửa/xoá dòng qua ORM
  (route, thread cửa, thread camera đều chạy trong cùng tiến trình Flask). Bắt
  được cả hai lần sửa trong cùng một giây, điều mà cột DATETIME của MySQL
  (chỉ tới giây) không phân biệt được.
- Dấu của từng bảng (số dòng, id lớn nhất, updated_at mới nhất): bắt thay đổi
  từ ngoài app, ví dụ sửa tay trong phpMyAdmin.
"""

import hashlib
import threading
import time

from sqlalchemy import event
from sqlalchemy.orm import Session

from app.models import (
    AccessLog,
    Alert,
    FaceData,
    FaceRecognitionLog,
    Inventory,
    ItemCatalog,
    Locker,
    LockerSession,
    LockerSlot,
    SharedTransaction,
    SystemConfig,
    TrayScan,
    User,
)
from app.repositories.live_update_repository import LiveUpdateRepository


class LiveUpdateService:

    # Bảng mà các trang quản trị hiển thị
    WATCHED = (
        User, FaceData, Locker, LockerSlot, LockerSession, AccessLog,
        FaceRecognitionLog, Alert, ItemCatalog, SharedTransaction, TrayScan,
        Inventory, SystemConfig,
    )

    # Nhiều tab cùng hỏi trong 1 giây thì dùng lại kết quả, đỡ truy vấn DB
    CACHE_SECONDS = 1.0

    _lock = threading.Lock()
    _cached = None
    _cached_at = 0.0
    _writes = 0
    _installed = False

    @classmethod
    def install(cls):
        """Gắn bộ nghe sự kiện của SQLAlchemy (một lần cho cả tiến trình)."""
        if cls._installed:
            return
        cls._installed = True
        event.listen(Session, "after_flush", cls._on_flush)
        event.listen(Session, "do_orm_execute", cls._on_execute)
        event.listen(Session, "after_commit", cls._on_commit)
        event.listen(Session, "after_rollback", cls._on_rollback)

    @staticmethod
    def _on_flush(session, _flush_context):
        if session.new or session.dirty or session.deleted:
            session.info["live_changed"] = True

    @staticmethod
    def _on_execute(state):
        # query.update() / query.delete() không đi qua flush
        if state.is_update or state.is_delete:
            state.session.info["live_changed"] = True

    @classmethod
    def _on_commit(cls, session):
        if session.info.pop("live_changed", False):
            with cls._lock:
                cls._writes += 1
                cls._cached = None

    @staticmethod
    def _on_rollback(session):
        session.info.pop("live_changed", None)

    @classmethod
    def version(cls):
        with cls._lock:
            now = time.monotonic()
            if cls._cached is not None and now - cls._cached_at < cls.CACHE_SECONDS:
                return cls._cached
            marks = LiveUpdateRepository.table_marks(cls.WATCHED)
            text = str(cls._writes) + "#" + "|".join(
                "" if m is None else str(m) for m in marks)
            cls._cached = hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]
            cls._cached_at = now
            return cls._cached

    @classmethod
    def clear_cache(cls):
        with cls._lock:
            cls._cached = None
