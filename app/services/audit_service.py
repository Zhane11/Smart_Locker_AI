"""Ghi nhật ký an ninh: nhận diện khuôn mặt, xác thực thất bại, cảnh báo.

Gom về một chỗ để kiosk, AuthService và RecognitionWorker ghi cùng một kiểu:
  - FaceRecognitionLog: mỗi lần nhận diện có ý nghĩa (kèm ảnh chụp khi thất bại)
  - AccessLog:          mỗi lần mở tủ thành công hoặc thất bại
  - Alert:              sự kiện admin cần biết ngay (khoá tài khoản, dò mật khẩu,
                        mặt giả), có giãn cách để không spam
"""

import os
import uuid
from datetime import datetime, timedelta

import cv2
from flask import current_app

from app.enums.alert import AlertLevel
from app.models import FaceRecognitionLog
from app.models.base import VN_TZ
from app.repositories.access_log_repository import AccessLogRepository
from app.repositories.face_recognition_log_repository import (
    FaceRecognitionLogRepository,
)
from app.services.access_log_service import AccessLogService
from app.services.alert_service import AlertService


class AuditService:

    SOURCE_KIOSK = "KIOSK"
    SOURCE_WORKER = "WORKER"

    # Ảnh chụp lúc thất bại: thu nhỏ còn chiều ngang này, lưu ở instance/
    # (không nằm trong static nên người ngoài không xem được, chỉ admin).
    CAPTURE_DIR = "face_captures"
    CAPTURE_WIDTH = 640
    CAPTURE_JPEG_QUALITY = 80

    # Dò mật khẩu ngăn dùng chung: sai ngần này lần trong cửa sổ thì báo admin
    BRUTE_FORCE_LIMIT = 5
    BRUTE_FORCE_WINDOW_MIN = 10

    # ------------------------------------------------------------------ #
    #  Ảnh chụp
    # ------------------------------------------------------------------ #

    @staticmethod
    def save_capture(rgb):
        """Lưu ảnh RGB thành JPEG, trả đường dẫn tương đối trong instance/."""
        if rgb is None:
            return None
        try:
            h, w = rgb.shape[:2]
            if w > AuditService.CAPTURE_WIDTH:
                rgb = cv2.resize(
                    rgb,
                    (AuditService.CAPTURE_WIDTH,
                     int(h * AuditService.CAPTURE_WIDTH / w)),
                    interpolation=cv2.INTER_AREA,
                )
            now = datetime.now(VN_TZ)
            rel_dir = os.path.join(AuditService.CAPTURE_DIR, now.strftime("%Y%m%d"))
            abs_dir = os.path.join(current_app.instance_path, rel_dir)
            os.makedirs(abs_dir, exist_ok=True)
            name = f"{now.strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}.jpg"
            ok = cv2.imwrite(
                os.path.join(abs_dir, name),
                cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, AuditService.CAPTURE_JPEG_QUALITY],
            )
            return os.path.join(rel_dir, name).replace("\\", "/") if ok else None
        except Exception as e:
            print(f"[AuditService] Không lưu được ảnh chụp: {e}")
            return None

    @staticmethod
    def capture_abs_path(rel_path):
        """Đường dẫn tuyệt đối, chặn thoát ra ngoài thư mục ảnh."""
        if not rel_path:
            return None
        base = os.path.realpath(
            os.path.join(current_app.instance_path, AuditService.CAPTURE_DIR))
        full = os.path.realpath(os.path.join(current_app.instance_path, rel_path))
        if not full.startswith(base + os.sep) or not os.path.isfile(full):
            return None
        return full

    # ------------------------------------------------------------------ #
    #  Nhật ký nhận diện khuôn mặt
    # ------------------------------------------------------------------ #

    @staticmethod
    def log_face(user_id, confidence, recognized, live_prob=None,
                 source=SOURCE_KIOSK, note=None, rgb=None):
        """Ghi 1 dòng face_recognition_logs. rgb khác None thì lưu kèm ảnh."""
        try:
            return FaceRecognitionLogRepository.create(FaceRecognitionLog(
                user_id=user_id,
                confidence=round(float(confidence), 4) if confidence is not None else None,
                recognized=recognized,
                live_prob=round(float(live_prob), 4) if live_prob is not None else None,
                source=source,
                note=(note or "")[:255] or None,
                captured_image=AuditService.save_capture(rgb),
            ))
        except Exception as e:
            print(f"[AuditService] Lỗi ghi log khuôn mặt: {e}")
            return None

    @staticmethod
    def get_face_logs(limit=300, source=None, failed_only=False):
        return FaceRecognitionLogRepository.get_recent(
            limit=limit, source=source, failed_only=failed_only)

    @staticmethod
    def get_face_log(log_id):
        return FaceRecognitionLogRepository.get_by_id(log_id)

    # ------------------------------------------------------------------ #
    #  Thất bại ở kiosk
    # ------------------------------------------------------------------ #

    @staticmethod
    def kiosk_face_unknown(slot, confidence, rgb):
        """Có mặt trước camera nhưng không khớp ai đã đăng ký."""
        conf = float(confidence or 0.0)
        note = f"Không nhận diện được khuôn mặt (độ tương đồng cao nhất {conf:.2f})"
        AuditService.log_face(None, conf, False, source=AuditService.SOURCE_KIOSK,
                              note=note, rgb=rgb)
        AccessLogService.write(user=None, slot=slot, method="FACE",
                               result="FAILED", message=note)

    @staticmethod
    def kiosk_face_spoof(slot, matched_user, confidence, live_prob, rgb):
        """Khớp người nhưng anti-spoofing chặn (nghi ảnh, màn hình)."""
        from app.services.ai_service import AIService

        who = matched_user.full_name if matched_user else "một người đã đăng ký"
        note = (f"Chặn mặt giả: khớp {who} (độ tương đồng {confidence:.2f}) "
                f"nhưng xác suất mặt thật {live_prob:.2f} < "
                f"{AIService.SPOOF_THRESHOLD}")
        log = AuditService.log_face(
            matched_user.id if matched_user else None, confidence, False,
            live_prob=live_prob, source=AuditService.SOURCE_KIOSK,
            note=note, rgb=rgb)
        AccessLogService.write(user=matched_user, slot=slot, method="FACE",
                               result="FAILED", message=note)
        AlertService.create_alert_throttled(
            "face_spoof", 60,
            title="Phát hiện thử mở tủ bằng mặt giả",
            message=note + (f". Ảnh chụp: nhật ký khuôn mặt #{log.id}" if log else ""),
            level=AlertLevel.WARNING,
        )

    @staticmethod
    def kiosk_face_denied(user, slot, reason):
        """Nhận ra người nhưng không được mở (không có ngăn, không có quyền)."""
        AccessLogService.write(user=user, slot=slot, method="FACE",
                               result="FAILED", message=reason)

    @staticmethod
    def check_password_brute_force(slot):
        since = (datetime.now(VN_TZ)
                 - timedelta(minutes=AuditService.BRUTE_FORCE_WINDOW_MIN)
                 ).replace(tzinfo=None)
        fails = AccessLogRepository.count_failed_since(
            since, method="PASSWORD", slot_id=slot.id if slot else None)
        if fails >= AuditService.BRUTE_FORCE_LIMIT:
            AlertService.create_alert_throttled(
                f"pw_brute_{slot.id if slot else 0}",
                AuditService.BRUTE_FORCE_WINDOW_MIN * 60,
                title="Nhập sai mật khẩu liên tục ở kiosk",
                message=(f"{fails} lần sai mật khẩu ở ngăn "
                         f"{slot.slot_number if slot else '?'} trong "
                         f"{AuditService.BRUTE_FORCE_WINDOW_MIN} phút gần nhất. "
                         f"Có thể có người đang dò mật khẩu."),
                level=AlertLevel.WARNING,
            )

    @staticmethod
    def account_locked(user, via, temporary_minutes=None):
        """Tài khoản vừa chạm ngưỡng khoá (gọi đúng lúc vừa bị khoá).

        temporary_minutes: admin chỉ bị khoá tạm chừng này phút."""
        if temporary_minutes:
            title = f"Tài khoản {user.username} bị tạm khoá {temporary_minutes} phút"
            tail = "Có thể có người đang dò mật khẩu quản trị."
        else:
            title = f"Tài khoản {user.username} bị khoá"
            tail = "Vào trang Người dùng để mở khoá."
        AlertService.create_alert(
            title=title,
            message=(f"{user.full_name} xác thực sai {user.failed_attempts} "
                     f"lần liên tiếp bằng {via}. {tail}"),
            level=AlertLevel.WARNING,
        )
