import json

from app.extensions import db
from app.models.base import BaseModel


class TrayScan(BaseModel):
    """Một lần camera khay ngăn 1 chụp ảnh (sau khi đóng cửa hoặc admin bấm)."""

    __tablename__ = "tray_scans"

    __table_args__ = (
        db.CheckConstraint("elapsed_ms IS NULL OR elapsed_ms >= 0",
                           name="ck_tray_scans_elapsed"),
        db.CheckConstraint("foreign_count IS NULL OR foreign_count >= 0",
                           name="ck_tray_scans_foreign_count"),
    )

    # Phiên mở tủ gây ra lần chụp, NULL nếu chụp tay hoặc cửa mở không có lệnh.
    # Xoá phiên thì giữ lần chụp.
    session_id = db.Column(
        db.Integer,
        db.ForeignKey("locker_sessions.id", ondelete="SET NULL"),
        index=True
    )

    source = db.Column(db.String(30))          # door_closed / manual

    status = db.Column(db.String(40), nullable=False)   # counted / captured_model_unavailable / error

    # Đường dẫn ảnh tương đối trong instance/ (ngoài static, chỉ admin xem)
    image_path = db.Column(db.String(255))

    # JSON: {"but_bi": 1, "so_tay": 1} số hộp YOLO thấy theo từng lớp
    detected = db.Column(db.Text)

    model_name = db.Column(db.String(100))

    elapsed_ms = db.Column(db.Float)

    error = db.Column(db.String(255))

    # Kết quả so với ảnh khay trống (xem foreign_object_service). NULL = chưa kiểm.
    # ok / no_reference / reference_mismatch
    foreign_status = db.Column(db.String(30))
    foreign_count = db.Column(db.Integer)
    # JSON: [{"bbox": [x, y, w, h], "area": px}] theo ảnh 800×600
    foreign_regions = db.Column(db.Text)

    def foreign_list(self):
        """Danh sách vùng lạ đã lưu, rỗng nếu không có."""
        if not self.foreign_regions:
            return []
        try:
            data = json.loads(self.foreign_regions)
            return data if isinstance(data, list) else []
        except ValueError:
            return []

    def detected_counts(self):
        """Dict {tên lớp: số hộp}. Rỗng nếu YOLO chưa chạy."""
        if not self.detected:
            return {}
        try:
            data = json.loads(self.detected)
            return data if isinstance(data, dict) else {}
        except ValueError:
            return {}

    def __repr__(self):
        return f"<TrayScan {self.id} {self.status}>"
