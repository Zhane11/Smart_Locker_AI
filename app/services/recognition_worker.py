import threading
import time

from app.services.camera_service import CameraService
from app.services.ai_service import AIService
from app.services.event_service import EventBus, Event, EventType
from app.services.alert_service import AlertService
from app.services.audit_service import AuditService
from app.enums.alert import AlertLevel


class RecognitionWorker:


    COOLDOWN_SECONDS = 10

    MIN_CONFIDENCE = 0.55

    SCAN_INTERVAL = 0.5

    # Giãn cách giữa 2 cảnh báo mặt giả, tính bằng giây
    SPOOF_ALERT_COOLDOWN = 60

    # Worker quét 2 lần/giây. Người lạ đứng trước camera 1 phút là 120 dòng
    # log nếu ghi hết, nên mặt lạ và mặt giả chỉ ghi tối đa 1 dòng mỗi khoảng
    # này. Nhật ký chi tiết của lượt mở tủ do kiosk ghi (nguồn KIOSK).
    UNKNOWN_LOG_COOLDOWN = 30

    def __init__(self, app=None):
        self._running = False
        self._thread = None
        self._app = app

        self._cooldowns = {}
        self._unknown_logged_at = None
        self._spoof_logged_at = None
        self._cooldown_lock = threading.Lock()

        self._camera = CameraService()
        self._bus = EventBus()

    def start(self, app=None):
        if self._running:
            return

        if app:
            self._app = app

        if not self._app:
            raise RuntimeError("RecognitionWorker cần Flask app context")

        # Đảm bảo camera đang chạy
        if not self._camera.is_running:
            self._camera.start()

        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        print("[RecognitionWorker] Đã khởi động")

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)
        print("[RecognitionWorker] Đã dừng")

    def _loop(self):
        while self._running:
            try:
                self._scan_once()
            except Exception as e:
                print(f"[RecognitionWorker] Lỗi: {e}")

            time.sleep(self.SCAN_INTERVAL)

    def _scan_once(self):
        frame = self._camera.get_frame()
        if frame is None:
            # Bình thường lúc mới khởi động (camera thread chưa kịp capture)
            return

        with self._app.app_context():
            user_id, confidence, face_location, live_prob = \
                AIService.recognize(frame)

            if face_location is None:
                self._bus.publish(Event(EventType.NO_FACE))
                return

            # Khớp người nhưng anti-spoofing chặn. AIService.recognize() đã ép
            # user_id về None nên tới đây chắc chắn không mở tủ, chỉ cần báo.
            if live_prob is not None and user_id is None:
                self._handle_spoof(confidence, live_prob)
                return

            if user_id is None:
                self._bus.publish(Event(
                    EventType.FACE_UNKNOWN,
                    {"confidence": confidence}
                ))
                if self._throttle("_unknown_logged_at"):
                    self._log_recognition(
                        user_id=None,
                        confidence=confidence,
                        recognized=False,
                        note="Camera nền: mặt lạ",
                    )
                return

            if self._is_cooled_down(user_id):
                return

            self._set_cooldown(user_id)
            self._bus.publish(Event(
                EventType.FACE_RECOGNIZED,
                {
                    "user_id": user_id,
                    "confidence": confidence,
                    "live_prob": live_prob,
                }
            ))

            # Ghi log nhận diện thành công
            self._log_recognition(
                user_id=user_id,
                confidence=confidence,
                recognized=True,
                live_prob=live_prob,
            )
            print(f"[RecognitionWorker] Nhận diện: user_id={user_id}, "
                  f"confidence={confidence}, live_prob={live_prob}")

    def _handle_spoof(self, confidence, live_prob):
        """Khớp người nhưng anti-spoofing cho là mặt giả.

        Không mở tủ. Phát event để UI hiện hướng dẫn nhập mật khẩu, ghi log và
        tạo cảnh báo cho admin, cả hai đều có giãn cách vì worker quét 2 lần
        một giây, giơ một tấm ảnh lên là spam cả trăm bản ghi.
        """
        self._bus.publish(Event(
            EventType.FACE_SPOOF,
            {"confidence": confidence, "live_prob": live_prob}
        ))

        if self._throttle("_spoof_logged_at"):
            self._log_recognition(
                user_id=None,
                confidence=confidence,
                recognized=False,
                live_prob=live_prob,
                note="Camera nền: nghi mặt giả",
            )

        # Dùng chung khoá "face_spoof" với kiosk để không ra 2 cảnh báo cùng lúc
        created = AlertService.create_alert_throttled(
            "face_spoof", self.SPOOF_ALERT_COOLDOWN,
            title="Phát hiện thử mở tủ bằng mặt giả",
            message=(
                f"Khuôn mặt khớp với người đã đăng ký (độ tương đồng "
                f"{confidence}) nhưng bị chặn vì nghi giả mạo. "
                f"Xác suất mặt thật {live_prob}, ngưỡng "
                f"{AIService.SPOOF_THRESHOLD}."
            ),
            level=AlertLevel.WARNING,
        )
        if created:
            print(f"[RecognitionWorker] Chặn mặt giả: live_prob={live_prob}, "
                  f"confidence={confidence}")

    def _throttle(self, attr):
        """True nếu đã qua UNKNOWN_LOG_COOLDOWN kể từ lần ghi trước."""
        now = time.time()
        with self._cooldown_lock:
            last = getattr(self, attr)
            if last is not None and now - last < self.UNKNOWN_LOG_COOLDOWN:
                return False
            setattr(self, attr, now)
            return True

    def _log_recognition(self, user_id, confidence, recognized,
                         live_prob=None, note=None):
        """Ghi 1 bản ghi vào face_recognition_logs, nguồn WORKER."""
        AuditService.log_face(user_id, confidence, recognized,
                              live_prob=live_prob,
                              source=AuditService.SOURCE_WORKER, note=note)

    def _is_cooled_down(self, user_id):
        with self._cooldown_lock:
            last_time = self._cooldowns.get(user_id)
            if last_time is None:
                return False
            return (time.time() - last_time) < self.COOLDOWN_SECONDS

    def _set_cooldown(self, user_id):
        with self._cooldown_lock:
            self._cooldowns[user_id] = time.time()

    @property
    def is_running(self):
        return self._running