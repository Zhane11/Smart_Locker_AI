from app.extensions import db
from app.models.base import BaseModel


class LockerSession(BaseModel):
    """Một lượt mở tủ (từ lúc gửi lệnh tới lúc đóng cửa)."""

    __tablename__ = "locker_sessions"

    STATUSES = ("ACTIVE", "CLOSED", "NOT_OPENED", "FAILED", "REPLACED",
                "ABORTED")

    __table_args__ = (
        db.CheckConstraint(
            "status IN ('ACTIVE','CLOSED','NOT_OPENED','FAILED','REPLACED',"
            "'ABORTED')",
            name="ck_locker_sessions_status"),
        db.CheckConstraint(
            "ended_at IS NULL OR ended_at >= started_at",
            name="ck_locker_sessions_time"),
        db.Index("ix_locker_sessions_status", "status"),
    )

    # Xoá user hoặc ngăn thì xoá luôn phiên của họ (không có giá trị kiểm toán
    # riêng, nhật ký mở tủ nằm ở access_logs).
    user_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False
    )

    slot_id = db.Column(
        db.Integer,
        db.ForeignKey("locker_slots.id", ondelete="CASCADE"),
        nullable=False
    )

    status = db.Column(
        db.String(20),
        nullable=False,
        default="ACTIVE"
    )

    started_at = db.Column(
        db.DateTime,
        nullable=False
    )

    ended_at = db.Column(
        db.DateTime
    )

    user = db.relationship("User")

    slot = db.relationship("LockerSlot")
