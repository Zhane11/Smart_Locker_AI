"""Tắt hoặc khởi động lại Raspberry Pi từ trang Cấu hình.

App chạy bằng user `pi` trong một systemd service, không nằm trong phiên đăng
nhập nào, nên logind đòi xác thực ("challenge") khi tắt máy. Cách cho phép là
một quy tắc sudo chỉ mở đúng hai lệnh, do người quản trị tự cài một lần:

    /etc/sudoers.d/smart-locker-power
    pi ALL=(root) NOPASSWD: /usr/bin/systemctl poweroff, /usr/bin/systemctl reboot

App gọi `sudo -n` (không bao giờ hỏi mật khẩu). Chưa cài quy tắc thì nút bị
khoá và trang hiện hướng dẫn.
"""
import platform
import subprocess
import threading
import time

from app.enums.alert import AlertLevel
from app.services.access_log_service import AccessLogService
from app.services.alert_service import AlertService


class PowerService:

    SYSTEMCTL = "/usr/bin/systemctl"

    ACTIONS = {
        "reboot": {"verb": "reboot", "label": "khởi động lại Pi"},
        "poweroff": {"verb": "poweroff", "label": "tắt Pi"},
    }

    SUDOERS_LINE = ("pi ALL=(root) NOPASSWD: /usr/bin/systemctl poweroff, "
                    "/usr/bin/systemctl reboot")

    # Chờ vài giây để trang kịp trả về cho trình duyệt rồi mới ra lệnh.
    DELAY_SECONDS = 3

    CHECK_CACHE_SECONDS = 30

    # Test thay hai biến này để không chạy lệnh thật.
    runner = staticmethod(subprocess.run)
    is_linux = staticmethod(lambda: platform.system() == "Linux")

    _lock = threading.Lock()
    _pending = None          # action đang chờ chạy, chặn bấm hai lần
    _check_at = 0.0
    _check_result = None

    @classmethod
    def _command(cls, action):
        return ["sudo", "-n", cls.SYSTEMCTL, cls.ACTIONS[action]["verb"]]

    @classmethod
    def availability(cls):
        """(dùng được không, lý do nếu không). Có cache ngắn vì gọi sudo -l."""
        now = time.time()
        if cls._check_result is not None and now - cls._check_at < cls.CHECK_CACHE_SECONDS:
            return cls._check_result

        if not cls.is_linux():
            result = (False, "Chỉ dùng được khi app chạy trên Raspberry Pi.")
        else:
            ok = True
            for action in cls.ACTIONS:
                try:
                    proc = cls.runner(
                        ["sudo", "-n", "-l", cls.SYSTEMCTL, cls.ACTIONS[action]["verb"]],
                        capture_output=True, text=True, timeout=5)
                    ok = ok and proc.returncode == 0
                except Exception:
                    ok = False
            result = (True, "") if ok else (
                False, "Pi chưa cho phép app tắt hoặc khởi động lại máy (thiếu quy tắc sudo).")

        cls._check_at = now
        cls._check_result = result
        return result

    @classmethod
    def pending(cls):
        return cls._pending

    @classmethod
    def request(cls, app, admin, action, admin_password):
        """Kiểm mật khẩu admin rồi hẹn chạy lệnh. Trả (ok, message)."""
        if action not in cls.ACTIONS:
            return False, "Thao tác không hợp lệ."
        label = cls.ACTIONS[action]["label"]

        if not admin or not admin.check_password(admin_password or ""):
            return False, f"Mật khẩu admin không đúng, chưa {label}."

        available, reason = cls.availability()
        if not available:
            return False, reason

        with cls._lock:
            if cls._pending:
                return False, "Đã có lệnh tắt hoặc khởi động lại đang chạy."
            cls._pending = action

        AccessLogService.write(admin, None, "WEB", "SUCCESS",
                               f"Admin {admin.username} yêu cầu {label} từ trang Cấu hình")
        AlertService.create_alert(
            f"Admin yêu cầu {label}",
            f"{admin.username} bấm {label} trên trang Cấu hình.",
            AlertLevel.WARNING)

        threading.Thread(target=cls._run, args=(app, action, admin.id),
                         name=f"power-{action}", daemon=True).start()
        return True, label

    @classmethod
    def _run(cls, app, action, admin_id):
        time.sleep(cls.DELAY_SECONDS)
        label = cls.ACTIONS[action]["label"]
        error = None
        try:
            proc = cls.runner(cls._command(action), capture_output=True,
                              text=True, timeout=30)
            if proc.returncode != 0:
                error = (proc.stderr or proc.stdout or "").strip() or f"mã lỗi {proc.returncode}"
        except Exception as exc:
            error = str(exc)

        if error is None:
            return  # Máy đang tắt, service sẽ bị dừng.

        try:
            with app.app_context():
                from app.extensions import db
                from app.models import User
                admin = db.session.get(User, admin_id)
                AccessLogService.write(admin, None, "WEB", "FAILED",
                                       f"Không {label} được: {error}"[:250])
                AlertService.create_alert(f"Không {label} được", error[:500], AlertLevel.ERROR)
        finally:
            cls._check_result = None
            with cls._lock:
                cls._pending = None

    @classmethod
    def reset(cls):
        """Cho test."""
        with cls._lock:
            cls._pending = None
        cls._check_at = 0.0
        cls._check_result = None
