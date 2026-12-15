from app.extensions import db
from app.models.base import BaseModel


class FaceRecognitionLog(BaseModel):
    """Một lần nhận diện khuôn mặt (thành công hoặc thất bại).

    source:
      KIOSK  - người dùng đứng trước màn kiosk để mở tủ
      WORKER - camera chạy nền tự quét (RecognitionWorker), không mở tủ
    live_prob: P(mặt thật) của MiniFASNet. None nếu chưa chạy anti-spoofing
      (không có mặt, hoặc mặt không khớp ai).
    captured_image: đường dẫn tương đối trong instance/ tới ảnh chụp lúc đó.
    """
    __tablename__ = "face_recognition_logs"

    __table_args__ = (
        db.CheckConstraint(
            "live_prob IS NULL OR (live_prob >= 0 AND live_prob <= 1)",
            name="ck_face_logs_live_prob"),
        db.Index("ix_face_logs_created_at", "created_at"),
    )

    # Xoá người dùng vẫn giữ nhật ký (user_id về NULL).
    user_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id", ondelete="SET NULL")
    )

    confidence = db.Column(
        db.Float
    )

    recognized = db.Column(
        db.Boolean,
        nullable=False,
        default=False
    )

    live_prob = db.Column(
        db.Float
    )

    source = db.Column(
        db.String(20)
    )

    note = db.Column(
        db.String(255)
    )

    captured_image = db.Column(
        db.String(255)
    )

    user = db.relationship("User")
