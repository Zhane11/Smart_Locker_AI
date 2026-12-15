from datetime import datetime
from zoneinfo import ZoneInfo
from app.extensions import db

VN_TZ = ZoneInfo("Asia/Ho_Chi_Minh")


def _now_vn():
    return datetime.now(VN_TZ)


def now_vn():
    """Giờ Việt Nam hiện tại. Dùng cho MỌI cột thời gian ghi tay.

    Không dùng datetime.utcnow() (lệch 7 tiếng so với created_at) hay
    datetime.now() (phụ thuộc múi giờ của máy chạy, PC dev có thể khác Pi).
    """
    return datetime.now(VN_TZ)


class BaseModel(db.Model):
    __abstract__ = True

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    created_at = db.Column(
        db.DateTime,
        default=_now_vn
    )

    updated_at = db.Column(
        db.DateTime,
        default=_now_vn,
        onupdate=_now_vn
    )