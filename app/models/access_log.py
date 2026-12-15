from app.extensions import db
from app.models.base import BaseModel


class AccessLog(BaseModel):
    """Nhật ký mở tủ và sự kiện cửa / hệ thống.

    method: cách mở hoặc nguồn sự kiện (xem METHODS). result: SUCCESS / FAILED.
    Khoá ngoại là SET NULL: xoá người dùng hay ngăn vẫn giữ nhật ký.
    """

    __tablename__ = "access_logs"

    METHODS = ("FACE", "PASSWORD", "WEB", "KIOSK", "DOOR", "SYSTEM",
               "REGISTER")
    RESULTS = ("SUCCESS", "FAILED")

    __table_args__ = (
        db.CheckConstraint(
            "method IN ('FACE','PASSWORD','WEB','KIOSK','DOOR','SYSTEM',"
            "'REGISTER')",
            name="ck_access_logs_method"),
        db.CheckConstraint(
            "result IN ('SUCCESS','FAILED')",
            name="ck_access_logs_result"),
        db.Index("ix_access_logs_created_at", "created_at"),
    )

    user_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id", ondelete="SET NULL")
    )

    slot_id = db.Column(
        db.Integer,
        db.ForeignKey("locker_slots.id", ondelete="SET NULL")
    )

    method = db.Column(
        db.String(20),
        nullable=False
    )

    result = db.Column(
        db.String(20),
        nullable=False
    )

    message = db.Column(
        db.String(255)
    )

    user = db.relationship("User")

    slot = db.relationship("LockerSlot")
