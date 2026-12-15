"""Admin mở đăng ký khuôn mặt từ web, người dùng làm ở kiosk; hai màn dùng chung trạng thái."""
import numpy as np
import pytest

from tests.conftest import ADMIN_PIN, wait_for


@pytest.fixture()
def remote(app, monkeypatch):
    from app.services.ai_service import AIService
    from app.services.remote_face_service import RemoteFaceService as R
    saved = {"n": 0, "fail_next": False}

    def fake_register(user_id, frame):
        if saved["fail_next"]:
            saved["fail_next"] = False
            return False, "Không tìm thấy khuôn mặt."
        saved["n"] += 1
        return True, "Đã lưu ảnh khuôn mặt."

    monkeypatch.setattr(AIService, "register_face", staticmethod(fake_register))
    monkeypatch.setattr(AIService, "get_face_count", staticmethod(lambda uid: saved["n"]))
    monkeypatch.setattr(R, "COUNTDOWN", 0.05)
    monkeypatch.setattr(R, "frame_source", staticmethod(lambda: np.zeros((8, 8, 3), np.uint8)))
    R.reset()
    yield saved
    R.reset()


@pytest.fixture()
def admin(client):
    assert client.post("/auth/login", data={"username": "admin", "password": ADMIN_PIN}
                       ).status_code in (302, 303)
    return client


def _admin_id(app):
    with app.app_context():
        from app.models.user import User
        return User.query.filter_by(username="admin").first().id


def test_kiosk_follows_admin_and_both_sides_share_progress(app, admin, remote):
    from app.services.remote_face_service import RemoteFaceService as R
    assert admin.get("/kiosk/api/remote-face").get_json()["open"] is False

    uid = _admin_id(app)
    r = admin.post(f"/users/face-kiosk/start/{uid}")
    assert r.status_code == 302 and r.headers["Location"].endswith("/users/face-kiosk")
    assert "Đăng ký khuôn mặt" in admin.get("/users/face-kiosk").get_data(as_text=True)

    # trang chủ kiosk thấy phiên và chuyển sang màn đăng ký
    assert admin.get("/kiosk/api/remote-face").get_json()["open"] is True
    assert admin.get("/kiosk/remote-face").status_code == 200
    sid = admin.get("/users/face-kiosk/status.json").get_json()["id"]
    assert admin.get("/users/face-kiosk/status.json").get_json()["kiosk_open"] is True

    # chụp từ kiosk, web thấy bước tăng
    assert admin.post("/kiosk/remote-face/capture", json={"id": sid}).get_json()["ok"]
    wait_for(lambda: R.status()["step"] == 1 and R.status()["phase"] == "ready", 3)
    web = admin.get("/users/face-kiosk/status.json").get_json()
    assert web["done_steps"] == [0] and web["face_count"] == 1

    # chụp hỏng thì giữ bước, báo thử lại
    remote["fail_next"] = True
    admin.post("/users/face-kiosk/capture", json={"id": sid})
    wait_for(lambda: R.status()["ok"] is False, 3)
    assert R.status()["step"] == 1 and "Thử lại" in R.status()["message"]

    # bỏ qua 3 góc còn lại (góc thẳng thì không bỏ được)
    for _ in range(4):
        admin.post("/users/face-kiosk/skip", json={"id": sid})
    assert R.status()["phase"] == "done"

    # kiosk bấm Xong: phiên đóng, trang chủ không chuyển nữa
    admin.post("/kiosk/remote-face/finish", json={"id": sid})
    st = R.status()
    assert st["phase"] == "closed" and st["active"] is False
    assert admin.get("/kiosk/api/remote-face").get_json()["open"] is False
    assert admin.get("/kiosk/remote-face").status_code == 302


def test_front_face_cannot_be_skipped_and_kiosk_cannot_restart(app, admin, remote):
    from app.services.remote_face_service import RemoteFaceService as R
    admin.post(f"/users/face-kiosk/start/{_admin_id(app)}")
    sid = R.status()["id"]
    r = admin.post("/kiosk/remote-face/skip", json={"id": sid}).get_json()
    assert r["ok"] is False and R.status()["step"] == 0
    assert admin.post("/kiosk/remote-face/again", json={"id": sid}).status_code == 403


def test_new_session_replaces_old_and_idle_expires(app, admin, remote, monkeypatch):
    from app.services.remote_face_service import RemoteFaceService as R
    uid = _admin_id(app)
    admin.post(f"/users/face-kiosk/start/{uid}")
    old = R.status()["id"]
    admin.post(f"/users/face-kiosk/start/{uid}")
    r = admin.post("/users/face-kiosk/capture", json={"id": old}).get_json()
    assert r["ok"] is False

    monkeypatch.setattr(R, "IDLE_SECONDS", -1)
    assert R.status()["phase"] == "expired"
    assert R.kiosk_should_open() is False


def test_remote_face_needs_admin_and_local_kiosk(app, client, remote):
    assert client.get("/users/face-kiosk/status.json").status_code in (302, 401)
    r = client.get("/kiosk/remote-face/status.json", environ_base={"REMOTE_ADDR": "192.168.1.5"})
    assert r.status_code == 403
    r = client.post("/kiosk/remote-face/capture", json={"id": 1},
                    environ_base={"REMOTE_ADDR": "192.168.1.5"})
    assert r.status_code == 403


def test_kiosk_cancel_sends_web_back_with_message(app, admin, remote):
    from app.services.remote_face_service import RemoteFaceService as R
    admin.post(f"/users/face-kiosk/start/{_admin_id(app)}")
    sid = R.status()["id"]
    html = admin.get("/users/face-kiosk").get_data(as_text=True)
    assert 'data-home="/users/face-list"' in html
    admin.post("/kiosk/remote-face/finish", json={"id": sid})
    assert R.status()["phase"] == "cancelled"
    page = admin.get("/users/face-list").get_data(as_text=True)
    assert "Người dùng ở kiosk đã huỷ phiên đăng ký" in page
    # chỉ báo một lần
    assert "đã huỷ phiên" not in admin.get("/users/face-list").get_data(as_text=True)
