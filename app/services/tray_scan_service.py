"""Lưu và đọc các lần camera khay ngăn 1 chụp ảnh (bảng tray_scans)."""

import json
import os
import uuid
from datetime import datetime

from flask import current_app

from app.models import TrayScan
from app.models.base import VN_TZ
from app.repositories.tray_scan_repository import TrayScanRepository


class TrayScanService:

    # Ảnh nằm trong instance/ (ngoài static), chỉ admin xem qua route riêng.
    CAPTURE_DIR = "tray_captures"

    @staticmethod
    def save(result, jpeg, session_id=None):
        """Ghi 1 lần chụp. result là dict của TrayCameraService."""
        image_path = TrayScanService._save_image(jpeg)
        counts = result.get("counts")
        foreign = result.get("foreign")
        scan = TrayScan(
            foreign_status=foreign.get("status") if foreign else None,
            foreign_count=len(foreign["items"]) if foreign else None,
            foreign_regions=(json.dumps(foreign["items"])
                             if foreign and foreign.get("items") else None),
            session_id=session_id,
            source=result.get("source"),
            status=result.get("status") or "error",
            image_path=image_path,
            detected=json.dumps(counts) if counts is not None else None,
            model_name=(os.path.basename(result["model_path"])
                        if result.get("model_path") else None),
            elapsed_ms=result.get("elapsed_ms"),
            error=(result.get("error") or result.get("model_error") or "")[:255] or None,
        )
        return TrayScanRepository.create(scan)

    @staticmethod
    def _save_image(jpeg):
        if not jpeg:
            return None
        try:
            now = datetime.now(VN_TZ)
            rel_dir = os.path.join(TrayScanService.CAPTURE_DIR,
                                   now.strftime("%Y%m%d"))
            abs_dir = os.path.join(current_app.instance_path, rel_dir)
            os.makedirs(abs_dir, exist_ok=True)
            name = f"{now.strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}.jpg"
            with open(os.path.join(abs_dir, name), "wb") as f:
                f.write(jpeg)
            return os.path.join(rel_dir, name).replace("\\", "/")
        except Exception as e:
            print(f"[TrayScanService] Không lưu được ảnh khay: {e}")
            return None

    @staticmethod
    def image_abs_path(scan):
        """Đường dẫn tuyệt đối của ảnh, chặn thoát ra ngoài thư mục ảnh khay."""
        if scan is None or not scan.image_path:
            return None
        base = os.path.realpath(os.path.join(
            current_app.instance_path, TrayScanService.CAPTURE_DIR))
        full = os.path.realpath(os.path.join(
            current_app.instance_path, scan.image_path))
        if not full.startswith(base + os.sep) or not os.path.isfile(full):
            return None
        return full

    @staticmethod
    def get(scan_id):
        return TrayScanRepository.get_by_id(scan_id)

    @staticmethod
    def latest():
        return TrayScanRepository.get_latest()

    @staticmethod
    def for_session(session_id):
        return TrayScanRepository.get_latest_for_session(session_id)

    @staticmethod
    def recent(limit=20):
        return TrayScanRepository.get_recent(limit)

    @staticmethod
    def seen_names(scan):
        """Tên tiếng Việt các loại đồ camera thấy, theo thứ tự danh mục."""
        from app.services.shared_stock_service import SharedStockService

        if scan is None or scan.status != "counted":
            return []
        counts = scan.detected_counts()
        names = SharedStockService.names_by_class()
        return [names[c] for c in names if counts.get(c)]

    @staticmethod
    def summary(scan):
        """Dict gọn cho JSON (kiosk và trang quản trị)."""
        if scan is None:
            return None
        return {
            "id": scan.id,
            "status": scan.status,
            "source": scan.source,
            "session_id": scan.session_id,
            "at": scan.created_at.strftime("%d/%m/%Y %H:%M:%S") if scan.created_at else None,
            "counts": scan.detected_counts(),
            "names": TrayScanService.seen_names(scan),
            "model": scan.model_name,
            "foreign_status": scan.foreign_status,
            "foreign_count": scan.foreign_count,
            "elapsed_ms": scan.elapsed_ms,
            "error": scan.error,
            "has_image": bool(scan.image_path),
        }
