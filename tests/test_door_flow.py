"""Luồng đầu cuối với ESP32 giả lập: mở khoá → cửa mở → cửa đóng → ghi DB."""

import time

from tests.conftest import ADMIN_PIN, USER_CODES, USER_PIN, wait_for


def _door_phase(client):
    return client.get("/kiosk/api/door").get_json()


def _wait_phase(client, phase, timeout=6.0):
    result = wait_for(
        lambda: (lambda st: st if st.get("phase") == phase else None)(_door_phase(client)),
        timeout=timeout)
    assert result, f"không tới pha {phase}, đang là {_door_phase(client)}"
    return result


def _slot(app, number):
    from app.models import LockerSlot
    with app.app_context():
        return LockerSlot.query.filter_by(slot_number=number).first().id


def _logs(app, method=None, since_id=0):
    from app.models import AccessLog
    with app.app_context():
        query = AccessLog.query.filter(AccessLog.id > since_id)
        if method:
            query = query.filter_by(method=method)
        return [(log.result, log.message) for log in query.order_by(AccessLog.id)]


def _last_log_id(app):
    from app.models import AccessLog
    with app.app_context():
        last = AccessLog.query.order_by(AccessLog.id.desc()).first()
        return last.id if last else 0


def _alerts(app, since_id=0):
    from app.models import Alert
    with app.app_context():
        return [(a.level.value, a.title) for a in
                Alert.query.filter(Alert.id > since_id).order_by(Alert.id)]


def _last_alert_id(app):
    from app.models import Alert
    with app.app_context():
        last = Alert.query.order_by(Alert.id.desc()).first()
        return last.id if last else 0


def test_personal_slot_open_and_close(app, client, mock):
    from app.models import LockerSession

    mark = _last_log_id(app)
    res = client.post(f"/kiosk/personal/password/{_slot(app, 2)}",
                      data={"password": USER_PIN})
    assert res.status_code == 302 and res.headers["Location"].endswith("/kiosk/door")
    assert client.get("/kiosk/door").status_code == 200

    state = _wait_phase(client, "open")
    assert state["slot_number"] == 2 and state["online"] is True

    mock.simulate_door(2, False)
    state = _wait_phase(client, "closed")
    assert state["next"].endswith("/kiosk/done")

    with app.app_context():
        session = LockerSession.query.order_by(LockerSession.id.desc()).first()
        assert session.status == "CLOSED" and session.ended_at is not None

    door_logs = _logs(app, "DOOR", mark)
    assert [r for r, _ in door_logs] == ["SUCCESS", "SUCCESS", "SUCCESS"]
    assert "đã nhả" in door_logs[0][1]
    assert "đã mở" in door_logs[1][1] and "đã đóng" in door_logs[2][1]
    # Mọi dòng nhật ký của lượt đều mang mã phiên
    tag = f"[phiên #{session.id}]"
    assert all(m.startswith(tag) for _, m in door_logs)

    page = client.get("/kiosk/done")
    assert "Đã đóng cửa ngăn 2" in page.get_data(as_text=True)
    # Phiếu chỉ dùng một lần
    assert client.get("/kiosk/done").status_code == 302


def test_shared_slot_declare_updates_stock(app, client, mock):
    from app.models import ItemCatalog, SharedTransaction, TrayScan

    with app.app_context():
        pen = ItemCatalog.query.filter_by(yolo_class="but_bi").first()
        book = ItemCatalog.query.filter_by(yolo_class="so_tay").first()
        pen_id, book_id = pen.id, book.id
        pen.shared_quantity, book.shared_quantity = 5, 0
        from app.extensions import db
        db.session.commit()

    res = client.post("/kiosk/shared/password", data={"user_code": USER_CODES["an"], "password": USER_PIN})
    assert res.headers["Location"].endswith("/kiosk/door")
    _wait_phase(client, "open")
    mock.simulate_door(1, False)
    state = _wait_phase(client, "closed")
    assert state["next"].endswith("/kiosk/shared/declare")

    # Camera khay chụp sau khi cửa đóng (ảnh giả, chưa có model)
    def scan_done():
        with app.app_context():
            return TrayScan.query.filter_by(session_id=state["session_id"]).first()
    scan = wait_for(scan_done)
    assert scan is not None and scan.status == "captured_model_unavailable"
    assert scan.image_path
    assert client.get("/kiosk/api/tray").get_json()["status"] == "unavailable"

    page = client.get("/kiosk/shared/declare").get_data(as_text=True)
    assert "Bút bi" in page and "Hộp ghim" in page

    res = client.post("/kiosk/shared/declare",
                      data={f"delta_{pen_id}": "-2", f"delta_{book_id}": "1"})
    assert res.headers["Location"].endswith("/kiosk/done")

    with app.app_context():
        assert ItemCatalog.query.get(pen_id).shared_quantity == 3
        assert ItemCatalog.query.get(book_id).shared_quantity == 1
        txs = SharedTransaction.query.filter_by(
            session_id=state["session_id"]).order_by(SharedTransaction.id).all()
        assert [(t.catalog_id, t.delta, t.balance_after) for t in txs] == [
            (pen_id, -2, 3), (book_id, 1, 1)]
        assert txs[0].user_name == "Nguyễn Văn An"

    done = client.get("/kiosk/done").get_data(as_text=True)
    assert "lấy 2 Bút bi" in done and "bỏ vào 1 Sổ tay" in done


def test_declare_twice_and_overdraw(app):
    from app.models import ItemCatalog, User
    from app.services.shared_stock_service import SharedStockService

    with app.app_context():
        user = User.query.filter_by(username="an").first()
        clip = ItemCatalog.query.filter_by(yolo_class="kep_giay").first()
        clip.shared_quantity = 1
        from app.extensions import db
        db.session.commit()

        ok, _, written = SharedStockService.declare(user, 9001, {clip.id: -3})
        assert ok and written[0].balance_after == 0 and "tồn kho" in written[0].note
        ok, message, _ = SharedStockService.declare(user, 9001, {clip.id: 1})
        assert not ok and "đã được khai báo" in message

        admin = User.query.filter_by(username="admin").first()
        ok, _ = SharedStockService.adjust(admin, clip.id, 7)
        assert ok and ItemCatalog.query.get(clip.id).shared_quantity == 7
        assert SharedStockService.adjust(admin, clip.id, -1)[0] is False


def test_forced_open_raises_alert(app, mock):
    logs, alerts = _last_log_id(app), _last_alert_id(app)

    mock.simulate_door(3, True)
    found = wait_for(lambda: [a for a in _alerts(app, alerts) if "trái phép" in a[1]])
    assert found and found[0][0] == "ERROR"
    assert any(r == "FAILED" and "không có lệnh mở" in m
               for r, m in _logs(app, "DOOR", logs))

    mock.simulate_door(3, False)
    assert wait_for(lambda: any("đã đóng lại" in m for _, m in _logs(app, "DOOR", logs)))


def test_door_bounce_is_not_forced_open(app, client, mock):
    """Reed nảy lúc đóng cửa mạnh: đóng → mở → đóng trong chớp mắt."""
    alerts = _last_alert_id(app)
    client.post(f"/kiosk/personal/password/{_slot(app, 2)}", data={"password": USER_PIN})
    _wait_phase(client, "open")
    mock.simulate_door(2, False)
    mock.simulate_door(2, True, delay=0.1)
    mock.simulate_door(2, False, delay=0.2)
    _wait_phase(client, "closed")
    time.sleep(0.5)
    assert not [a for a in _alerts(app, alerts) if "trái phép" in a[1]]


def test_left_open_warns(app, client, mock):
    from app.services.door_monitor_service import DoorMonitorService

    monitor = DoorMonitorService()
    alerts = _last_alert_id(app)
    monitor._warn_seconds, monitor._warn_read_at = 1, time.time() + 3600
    try:
        client.post(f"/kiosk/personal/password/{_slot(app, 2)}", data={"password": USER_PIN})
        _wait_phase(client, "open")
        state = wait_for(lambda: (lambda s: s if s.get("overdue") else None)(_door_phase(client)))
        assert state and state["phase"] == "open"
        found = wait_for(lambda: [a for a in _alerts(app, alerts) if "chưa đóng cửa" in a[1]])
        assert found and found[0][0] == "WARNING"
    finally:
        monitor._warn_seconds, monitor._warn_read_at = 60, 0.0
        mock.simulate_door(2, False)
        _wait_phase(client, "closed")


def test_not_opened_then_reopen(app, client, mock):
    from app.models import LockerSession

    mock.auto_open = False
    client.post(f"/kiosk/personal/password/{_slot(app, 2)}", data={"password": USER_PIN})
    _wait_phase(client, "unlocked")
    state = _wait_phase(client, "not_opened")
    assert state["can_reopen"] is True
    with app.app_context():
        session_id = state["session_id"]
        assert LockerSession.query.get(session_id).status == "NOT_OPENED"

    mock.auto_open = True
    res = client.post("/kiosk/door/reopen")
    assert res.status_code == 200 and res.get_json()["ok"] is True
    _wait_phase(client, "open")
    with app.app_context():
        assert LockerSession.query.get(session_id).status == "ACTIVE"
    mock.simulate_door(2, False)
    _wait_phase(client, "closed")


def test_reopen_needs_a_ticket(client):
    assert client.post("/kiosk/door/reopen").status_code == 403
    assert client.get("/kiosk/door").status_code == 302
    assert client.get("/kiosk/shared/declare").status_code == 302


def test_light_command(app, mock):
    from app.services.esp32_service import ESP32Service

    esp32 = ESP32Service()
    assert esp32.set_light(True)
    assert wait_for(lambda: esp32.is_light_on() is True)
    assert esp32.set_light(False)
    assert wait_for(lambda: esp32.is_light_on() is False)


def test_tray_light_on_open_then_off(app, mock, monkeypatch):
    """User 28/11: mở ngăn 1 (ESP32 ACK) thì đèn khay sáng một lúc rồi tự tắt;
    cửa đóng, chụp xong thì tắt đèn ngay dù hạn giữ đèn chưa hết."""
    from app.services import tray_camera_service as tcs
    from app.services.door_monitor_service import DoorMonitorService
    from app.services.esp32_service import ESP32Service

    esp32 = ESP32Service()
    tray = tcs.TrayCameraService()
    assert wait_for(esp32.is_online)

    # 1. ACK ngăn 1 → đèn sáng, hết hạn (rút xuống 0,6 s cho test) → tắt
    monkeypatch.setattr(DoorMonitorService, "OPEN_LIGHT_SECONDS", 0.6)
    DoorMonitorService()._on_ack(1)
    assert wait_for(lambda: esp32.is_light_on() is True)
    assert wait_for(lambda: esp32.is_light_on() is False, timeout=3)

    # 2. Ngăn 2 không bật đèn
    DoorMonitorService()._on_ack(2)
    time.sleep(0.3)
    assert esp32.is_light_on() is False

    # 3. Đang giữ đèn 30 s thì chụp: chụp xong tắt ngay
    class FakeCam:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def capture(self):
            assert esp32.is_light_on() is True or tray.light_status()["on"]
            return b"\xff\xd8jpeg\xff\xd9"

    monkeypatch.setattr(tcs, "TrayCamClient", FakeCam)
    monkeypatch.setattr(tcs.TrayCameraService, "LIGHT_SETTLE", 0.2)
    tray.hold_light(30)
    assert wait_for(lambda: esp32.is_light_on() is True)
    jpeg, used = tray._capture()
    assert used is True and jpeg.startswith(b"\xff\xd8")
    assert wait_for(lambda: esp32.is_light_on() is False)
    assert tray.light_status()["hold_left"] == 0


def test_esp32_offline_blocks_open_and_alerts(app, client, mock):
    from app.services.esp32_service import ESP32Service

    alerts, logs = _last_alert_id(app), _last_log_id(app)
    mock.silent = True
    try:
        assert wait_for(lambda: not ESP32Service().is_online(), timeout=8)
        # Báo mất kết nối chỉ sau OFFLINE_GRACE (rớt ngắn thì bỏ qua)
        found = wait_for(lambda: [a for a in _alerts(app, alerts) if "ESP32" in a[1]],
                         timeout=12)
        assert found and found[0][0] == "ERROR"

        res = client.post(f"/kiosk/personal/password/{_slot(app, 2)}",
                          data={"password": USER_PIN})
        assert "/kiosk/door" not in res.headers["Location"]
        assert any(r == "FAILED" and "offline" in m for r, m in _logs(app, "PASSWORD", logs))
    finally:
        mock.silent = False
    assert wait_for(lambda: ESP32Service().is_online(), timeout=8)
    assert wait_for(lambda: any("kết nối lại" in m for _, m in _logs(app, "SYSTEM", logs)))


def test_face_open_failure_does_not_loop_back_to_camera(app, client, mock):
    """ESP32 offline: mở bằng mặt thất bại phải về màn chọn ngăn, không về trang
    khuôn mặt (trang đó tự nhận diện và gửi lại liên tục, Pi 3/12: 23 dòng FAILED
    trong 25 s)."""
    from app.models import LockerSlot
    from app.services.esp32_service import ESP32Service

    with app.app_context():
        owner_id = LockerSlot.query.filter_by(slot_number=2).first().owner_id
    logs = _last_log_id(app)
    mock.silent = True
    try:
        assert wait_for(lambda: not ESP32Service().is_online(), timeout=8)
        for path in ("/kiosk/personal/face", "/kiosk/shared/face"):
            with client.session_transaction() as s:
                s["kiosk_face"] = {"user_id": owner_id, "confidence": 0.9,
                                   "live_prob": 0.95, "at": time.time()}
            res = client.post(path)
            assert res.headers["Location"].endswith("/kiosk/open"), path
        page = client.get("/kiosk/open").get_data(as_text=True)
        assert "ESP32" in page or "Không mở được" in page
        failed = [m for r, m in _logs(app, "FACE", logs) if r == "FAILED"]
        assert len(failed) == 2 and all("offline" in m for m in failed)
    finally:
        mock.silent = False
    assert wait_for(lambda: ESP32Service().is_online(), timeout=8)


def test_face_without_claim_stays_on_face_page(app, client, mock):
    """Không có kết quả nhận diện trong session: quay lại trang khuôn mặt như cũ."""
    for path, page in (("/kiosk/personal/face", "/kiosk/personal"),
                       ("/kiosk/shared/face", "/kiosk/shared")):
        res = client.post(path)
        assert res.headers["Location"].endswith(page), path


def test_admin_pages_render(app, client, mock):
    res = client.post("/auth/login", data={"username": "admin", "password": ADMIN_PIN})
    assert res.status_code in (302, 303)

    status = client.get("/system/status.json").get_json()
    assert status["esp32"]["online"] is True
    assert set(status["doors"]) == {"1", "2", "3"}
    assert len(status["stock"]) == 5

    for url in ("/system/", "/inventory/shared", "/access-logs/?method=DOOR",
                "/access-logs/?method=SYSTEM", "/lockers/"):
        assert client.get(url).status_code == 200, url

    assert client.post("/system/light", data={"on": "1"}).get_json()["ok"] is True
    client.post("/system/light", data={"on": "0"})
    assert client.post("/system/tray-scan").status_code == 202

    def latest_scan():
        return client.get("/system/status.json").get_json()["latest_scan"]
    scan = wait_for(lambda: (lambda s: s if s and s["source"] == "manual" else None)(latest_scan()))
    assert scan and scan["has_image"]
    assert client.get(f"/system/scan/{scan['id']}.jpg").status_code == 200
    assert client.get("/system/scan/999999.jpg").status_code == 404

    assert client.post("/system/mock-door", data={"slot": "3", "open": "1"}).status_code == 404

    mock.simulate_door(3, True)
    assert wait_for(lambda: client.get("/system/status.json").get_json()["doors"]["3"]["door_open"])
    mock.simulate_door(3, False)


def test_tray_capture_failure_is_saved(app, mock, monkeypatch):
    """Camera khay chụp hỏng (vd. "Write timeout" trên Pi 27/11) vẫn phải có một dòng
    tray_scans trạng thái error. Trước đây nhánh lỗi chạy ngoài app context nên mất."""
    from app import get_tray_camera_service
    from app.models import TrayScan
    from tests.conftest import FakeTrayCam

    def broken(self, retries=1):
        raise RuntimeError("Chụp ảnh thất bại: Write timeout")
    monkeypatch.setattr(FakeTrayCam, "capture", broken)

    with app.app_context():
        before = TrayScan.query.count()
    assert get_tray_camera_service().request_scan(source="manual")

    def saved():
        with app.app_context():
            scans = TrayScan.query.order_by(TrayScan.id.desc()).all()
            return scans[0] if len(scans) > before else None
    scan = wait_for(saved)
    assert scan is not None and scan.status == "error"
    assert "Write timeout" in (scan.error or "")


def test_system_status_with_recognition_worker(app, client, mock, monkeypatch):
    """Trên Pi có RecognitionWorker (test thường tắt nó). is_running là property;
    gọi nhầm như hàm từng làm /system/ trả 500 trên Pi (22/11)."""
    from app.services.recognition_worker import RecognitionWorker

    worker = RecognitionWorker.__new__(RecognitionWorker)   # không mở camera
    worker._running = True
    monkeypatch.setattr("app.get_recognition_worker", lambda: worker)

    client.post("/auth/login", data={"username": "admin", "password": ADMIN_PIN})
    res = client.get("/system/status.json")
    assert res.status_code == 200
    assert res.get_json()["face_camera"]["running"] is True
    assert client.get("/system/").status_code == 200

    worker._running = False
    assert client.get("/system/status.json").get_json()["face_camera"]["running"] is False


def test_monitor_started_after_esp32_online_does_not_cry_offline(app, mock):
    """ESP32 đã online từ trước khi bộ giám sát chạy (lỡ event ESP32_ONLINE)."""
    from app.models import LockerSlot
    from app.services.door_monitor_service import DoorMonitorService

    monitor = DoorMonitorService()
    monitor.stop()
    with app.app_context():
        from app.extensions import db
        for slot in LockerSlot.query.all():
            slot.physical_status = "OFFLINE"
        db.session.commit()
    alerts, logs = _last_alert_id(app), _last_log_id(app)

    old = DoorMonitorService.STARTUP_OFFLINE_AFTER
    DoorMonitorService.STARTUP_OFFLINE_AFTER = 0.5
    try:
        monitor.start(app)
        time.sleep(1.5)
    finally:
        DoorMonitorService.STARTUP_OFFLINE_AFTER = old

    assert not [a for a in _alerts(app, alerts) if "ESP32" in a[1]]
    assert not _logs(app, "SYSTEM", logs)
    with app.app_context():
        assert {s.physical_status.value for s in LockerSlot.query.all()} == {"ONLINE"}
