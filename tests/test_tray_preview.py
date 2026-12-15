"""Xem trực tiếp camera khay ở trang chụp ảnh đăng ký vật (user 9/12/2026)."""

import time

from tests.conftest import ADMIN_PIN, FakeTrayCam, wait_for


def _login(client):
    assert client.post("/auth/login", data={"username": "admin", "password": ADMIN_PIN},
                       follow_redirects=False).status_code == 302


def test_preview_streams_frames_and_stops_when_nobody_watches(app, client, mock):
    from app.services.tray_camera_service import TrayCameraService

    _login(client)
    tray = TrayCameraService()
    seq = 0
    for _ in range(3):
        res = client.get(f"/items/vat_001/preview.jpg?after={seq}")
        if res.status_code == 202:
            continue
        assert res.status_code == 200
        assert res.mimetype == "image/jpeg"
        assert res.data == FakeTrayCam.jpeg
        new = int(res.headers["X-Frame-Seq"])
        assert new > seq
        seq = new
    assert seq > 0
    assert wait_for(lambda: mock._light is True), "đang xem thì đèn khay sáng"

    # Không ai hỏi nữa: luồng dừng, worker rảnh để chụp
    old = tray._preview_seq
    time.sleep(tray.PREVIEW_IDLE + 0.5)
    stopped_at = tray._preview_seq
    time.sleep(0.3)
    assert tray._preview_seq == stopped_at and stopped_at >= old


def test_shot_preempts_preview(app, client, mock):
    from app.services.tray_camera_service import TrayCameraService

    _login(client)
    tray = TrayCameraService()
    client.get("/items/vat_001/preview.jpg?after=0")
    assert wait_for(lambda: tray._preview_seq > 0)
    scan_id = tray.request_scan(source="manual")
    assert scan_id
    assert wait_for(lambda: tray.latest_result().get("scan_id") == scan_id, timeout=8)


def test_preview_requires_admin(client):
    res = client.get("/items/vat_001/preview.jpg")
    assert res.status_code in (302, 401, 403)
