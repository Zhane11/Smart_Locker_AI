"""Trang đăng ký khuôn mặt của admin dùng Pi Camera cả khi mở từ laptop."""

from types import SimpleNamespace

from tests.conftest import ADMIN_PIN

REMOTE = {"REMOTE_ADDR": "10.0.0.5"}


def _fake_worker(monkeypatch, running=True):
    import app as app_pkg
    monkeypatch.setattr(app_pkg, "get_recognition_worker",
                        lambda: SimpleNamespace(is_running=running))


def test_status_for_admin_from_laptop(app, client, monkeypatch):
    _fake_worker(monkeypatch)
    client.post("/auth/login", data={"username": "admin", "password": ADMIN_PIN})
    res = client.get("/users/pi-camera-status", environ_base=REMOTE)
    assert res.get_json() == {"available": True}


def test_status_without_login_from_laptop(app, client, monkeypatch):
    _fake_worker(monkeypatch)
    res = client.get("/users/pi-camera-status", environ_base=REMOTE)
    assert res.get_json() == {"available": False}


def test_status_when_camera_not_running(app, client, monkeypatch):
    _fake_worker(monkeypatch, running=False)
    client.post("/auth/login", data={"username": "admin", "password": ADMIN_PIN})
    res = client.get("/users/pi-camera-status", environ_base=REMOTE)
    assert res.get_json() == {"available": False}
