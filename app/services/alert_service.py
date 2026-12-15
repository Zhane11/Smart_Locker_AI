import threading
import time

from app.models import Alert
from app.enums.alert import AlertLevel
from app.repositories.alert_repository import AlertRepository


class AlertService:

    # Lần tạo cảnh báo gần nhất theo từng khoá, để không spam cùng một loại
    # (vd camera quét 2 lần/giây, giơ 1 tấm ảnh lên là ra hàng trăm lần).
    _last_by_key = {}
    _lock = threading.Lock()

    @staticmethod
    def create_alert(title, message=None, level=AlertLevel.INFO):
        alert = Alert(
            title=title,
            message=message,
            level=level
        )
        return AlertRepository.create(alert)

    @staticmethod
    def create_alert_throttled(key, cooldown_seconds, title, message=None,
                               level=AlertLevel.INFO):
        """Tạo cảnh báo, nhưng bỏ qua nếu cùng key đã tạo trong cooldown.

        Trả về Alert vừa tạo, hoặc None nếu bị bỏ qua.
        """
        now = time.time()
        with AlertService._lock:
            last = AlertService._last_by_key.get(key)
            if last is not None and now - last < cooldown_seconds:
                return None
            AlertService._last_by_key[key] = now
        return AlertService.create_alert(title, message, level)

    @staticmethod
    def get_all():
        return AlertRepository.get_all()

    @staticmethod
    def get_unread():
        return AlertRepository.get_unread()

    @staticmethod
    def get_unread_count():
        return len(AlertRepository.get_unread())

    @staticmethod
    def mark_read(alert_id):
        alert = AlertRepository.get_by_id(alert_id)
        if not alert:
            return False, "Không tìm thấy cảnh báo."
        AlertRepository.mark_read(alert)
        return True, "Đã đánh dấu đã đọc."

    @staticmethod
    def mark_all_read():
        for alert in AlertRepository.get_unread():
            alert.status = True
        AlertRepository.update()

    @staticmethod
    def delete_alert(alert_id):
        alert = AlertRepository.get_by_id(alert_id)
        if not alert:
            return False, "Không tìm thấy cảnh báo."
        AlertRepository.delete(alert)
        return True, "Đã xóa cảnh báo."
