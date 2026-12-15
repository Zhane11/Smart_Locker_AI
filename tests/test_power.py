"""Nút tắt/khởi động lại Pi ở trang Cấu hình. Không bao giờ chạy lệnh thật."""
import subprocess

import pytest

from tests.conftest import ADMIN_PIN, wait_for


class FakeRunner:
    def __init__(self, allowed=True, fail_run=False):
        self.allowed = allowed
        self.fail_run = fail_run
        self.calls = []

    def __call__(self, cmd, **_kw):
        self.calls.append(list(cmd))
        if "-l" in cmd:
            code = 0 if self.allowed else 1
        else:
            code = 1 if self.fail_run else 0
        return subprocess.CompletedProcess(cmd, code, stdout="", stderr="lỗi giả" if code else "")

    def ran(self):
        return [c for c in self.calls if "-l" not in c]


@pytest.fixture()
def power(monkeypatch):
    from app.services.power_service import PowerService

    def setup(**kw):
        runner = FakeRunner(**kw)
        monkeypatch.setattr(PowerService, "runner", staticmethod(runner))
        monkeypatch.setattr(PowerService, "is_linux", staticmethod(lambda: True))
        monkeypatch.setattr(PowerService, "DELAY_SECONDS", 0)
        PowerService.reset()
        return runner
    yield setup
    PowerService.reset()


@pytest.fixture()
def admin(client):
    assert client.post("/auth/login", data={"username": "admin", "password": ADMIN_PIN}
                       ).status_code in (302, 303)
    yield client


def test_reboot_runs_sudo_systemctl(admin, power):
    runner = power()
    page = admin.get("/config/").get_data(as_text=True)
    assert "Khởi động lại Pi" in page and "Tắt Pi" in page

    r = admin.post("/config/power/reboot", data={"admin_password": ADMIN_PIN})
    assert r.status_code == 200
    assert "Đang khởi động lại" in r.get_data(as_text=True)
    assert wait_for(lambda: runner.ran())
    assert runner.ran() == [["sudo", "-n", "/usr/bin/systemctl", "reboot"]]

    # Bấm lần nữa khi lệnh đang chạy thì bị chặn.
    r = admin.post("/config/power/poweroff", data={"admin_password": ADMIN_PIN},
                   follow_redirects=True)
    assert "đang chạy" in r.get_data(as_text=True)
    assert len(runner.ran()) == 1


def test_wrong_password_does_nothing(admin, power):
    runner = power()
    r = admin.post("/config/power/poweroff", data={"admin_password": "000000"},
                   follow_redirects=True)
    assert "Mật khẩu admin không đúng" in r.get_data(as_text=True)
    assert runner.ran() == []


def test_without_sudoers_rule_buttons_are_off(admin, power):
    runner = power(allowed=False)
    page = admin.get("/config/").get_data(as_text=True)
    assert "smart-locker-power" in page
    r = admin.post("/config/power/poweroff", data={"admin_password": ADMIN_PIN},
                   follow_redirects=True)
    assert "chưa cho phép" in r.get_data(as_text=True)
    assert runner.ran() == []


def test_failed_command_is_logged_and_unlocks(app, admin, power):
    from app.models import Alert
    from app.services.power_service import PowerService
    runner = power(fail_run=True)
    assert admin.post("/config/power/poweroff",
                      data={"admin_password": ADMIN_PIN}).status_code == 200
    assert wait_for(lambda: PowerService.pending() is None)
    assert runner.ran() == [["sudo", "-n", "/usr/bin/systemctl", "poweroff"]]
    with app.app_context():
        assert Alert.query.filter(Alert.title == "Không tắt Pi được").count() >= 1


def test_unknown_action_and_non_admin(client, power):
    runner = power()
    # Chưa đăng nhập thì không tới được.
    r = client.post("/config/power/reboot", data={"admin_password": ADMIN_PIN})
    assert r.status_code in (302, 401, 403)
    assert runner.ran() == []


@pytest.fixture()
def kiosk(monkeypatch, tmp_path):
    from app.services.kiosk_mode_service import KioskModeService as K
    autostart = tmp_path / "autostart"
    calls = []

    def runner(cmd, **_kw):
        calls.append(list(cmd))
        if cmd[0] == "bash":
            if cmd[-1] == "on":
                autostart.write_text(K.MARKER + "\nbash kiosk.sh &\n", encoding="utf-8")
            else:
                autostart.write_text("", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(K, "runner", staticmethod(runner))
    monkeypatch.setattr(K, "is_linux", staticmethod(lambda: True))
    monkeypatch.setattr(K, "AUTOSTART", autostart)
    autostart.write_text(K.MARKER + "\n", encoding="utf-8")
    return calls


def test_kiosk_toggle(admin, kiosk):
    page = admin.get("/config/").get_data(as_text=True)
    assert "Đang bật" in page and "Tắt kiosk" in page

    r = admin.post("/config/kiosk/off", follow_redirects=True)
    text = r.get_data(as_text=True)
    assert "Đã tắt kiosk" in text and "Bật kiosk" in text
    runs = [c for c in kiosk if c[0] == "bash"]
    assert runs[-1][-1] == "off"
    assert runs[-1][1].replace("\\", "/").endswith("deploy/setup_kiosk.sh")

    r = admin.post("/config/kiosk/on", follow_redirects=True)
    assert "Đã bật kiosk" in r.get_data(as_text=True)
    assert [c for c in kiosk if c[0] == "bash"][-1][-1] == "on"

    before = len(kiosk)
    admin.post("/config/kiosk/xyz")
    assert all(c[0] != "bash" for c in kiosk[before:])
