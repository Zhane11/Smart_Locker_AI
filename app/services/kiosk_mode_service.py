"""Bật/tắt chế độ kiosk (Chromium toàn màn hình trên màn 7") từ trang Cấu hình.

Dùng lại `deploy/setup_kiosk.sh on|off`, chạy bằng user `pi`, không cần sudo.
Tắt kiosk: đóng Chromium, màn về ngang, lần khởi động sau vào desktop thường.
Bật kiosk: ghi lại autostart rồi mở kiosk ngay. Web admin vẫn chạy ở cả hai chế độ.
"""
import os
import platform
import subprocess
from pathlib import Path

from app.services.access_log_service import AccessLogService


class KioskModeService:

    REPO = Path(__file__).resolve().parents[2]
    SCRIPT = REPO / "deploy" / "setup_kiosk.sh"
    AUTOSTART = Path.home() / ".config" / "labwc" / "autostart"
    MARKER = "# smart-locker-kiosk"

    # Test thay các biến này để không đụng màn hình thật.
    runner = staticmethod(subprocess.run)
    is_linux = staticmethod(lambda: platform.system() == "Linux")

    @classmethod
    def supported(cls):
        return cls.is_linux() and cls.SCRIPT.is_file()

    @classmethod
    def status(cls):
        if not cls.supported():
            return {"supported": False, "enabled": False, "running": False}
        try:
            enabled = cls.MARKER in cls.AUTOSTART.read_text(encoding="utf-8")
        except OSError:
            enabled = False
        try:
            running = cls.runner(["pgrep", "-f", "deploy/kiosk.sh"],
                                 capture_output=True, timeout=5).returncode == 0
        except Exception:
            running = False
        return {"supported": True, "enabled": enabled, "running": running}

    @classmethod
    def _env(cls):
        env = dict(os.environ)
        runtime = f"/run/user/{os.getuid()}" if hasattr(os, "getuid") else ""
        env.setdefault("XDG_RUNTIME_DIR", runtime)
        env.setdefault("WAYLAND_DISPLAY", "wayland-0")
        env.setdefault("DBUS_SESSION_BUS_ADDRESS",
                       f"unix:path={env['XDG_RUNTIME_DIR']}/bus")
        return env

    @classmethod
    def set_enabled(cls, enabled, admin):
        """Trả (ok, message)."""
        if not cls.supported():
            return False, "Chỉ bật/tắt kiosk được khi app chạy trên Raspberry Pi."
        action = "on" if enabled else "off"
        label = "bật kiosk" if enabled else "tắt kiosk"
        try:
            proc = cls.runner(["bash", str(cls.SCRIPT), action],
                              capture_output=True, text=True, timeout=40,
                              env=cls._env(), cwd=str(cls.REPO))
            ok = proc.returncode == 0
            detail = (proc.stderr or "").strip()[-200:]
        except Exception as exc:
            ok, detail = False, str(exc)

        AccessLogService.write(
            admin, None, "WEB", "SUCCESS" if ok else "FAILED",
            (f"Admin {admin.username} {label} từ trang Cấu hình"
             + ("" if ok else f": {detail}"))[:250])
        if not ok:
            return False, f"Không {label} được. {detail}".strip()
        if enabled:
            return True, "Đã bật kiosk. Màn 7\" mở lại Chromium toàn màn hình sau vài giây."
        return True, ("Đã tắt kiosk. Màn 7\" về desktop thường; lần khởi động sau cũng "
                      "vào desktop. Web admin vẫn chạy.")
