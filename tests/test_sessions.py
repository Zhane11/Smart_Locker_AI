"""Phiên song song (ngăn cá nhân) và phiên lần lượt (ngăn chung), user chốt 27/11.

- Ngăn chung: phiên sau chỉ bắt đầu khi phiên trước đã đóng cửa, chụp khay và
  khai báo xong (hoặc hết giờ khai báo, hoặc admin kết thúc).
- Ngăn cá nhân: song song với mọi phiên khác, kể cả phiên ngăn chung.
- Mọi dòng nhật ký của một phiên có tiền tố "[phiên #id]".
"""

import threading
import time

import pytest

from tests.conftest import ADMIN_PIN, USER_CODES, USER_PIN, wait_for
from tests.test_door_flow import (
    _alerts,
    _door_phase,
    _last_alert_id,
    _last_log_id,
    _logs,
    _slot,
    _wait_phase,
)

B_PIN = "135790"


@pytest.fixture(scope="module")
def binh(app):
    """Người dùng thứ hai: có quyền ngăn chung, chủ ngăn cá nhân 3."""
    from app.extensions import db
    from app.models import LockerSlot, Role, User

    with app.app_context():
        user = User(username="binh", full_name="Trần Thị Bình",
                    role=Role.query.filter_by(role_name="USER").first(),
                    can_use_shared=True)
        user.set_password(B_PIN)
        db.session.add(user)
        db.session.flush()
        slot3 = LockerSlot.query.filter_by(slot_number=3).first()
        assert slot3.owner_id is None
        slot3.owner_id = user.id
        slot3.slot_status = "OCCUPIED"
        db.session.commit()
        info = {"id": user.id, "code": user.user_code}
    yield info
    with app.app_context():
        from app.services.user_service import UserService
        UserService.delete_user(info["id"])


def _turn():
    from app.services.door_monitor_service import DoorMonitorService
    return DoorMonitorService().shared_turn_info()


def _open_shared(client, code, pin):
    return client.post("/kiosk/shared/password",
                       data={"user_code": code, "password": pin})


def _went_to_door(res):
    return res.status_code == 302 and res.headers["Location"].endswith("/kiosk/door")


def _session_logs(app, session_id, since_id):
    tag = f"[phiên #{session_id}]"
    return [(r, m) for r, m in _logs(app, None, since_id) if m.startswith(tag)]


def _finish_shared(app, client, mock):
    """Đóng cửa ngăn 1 và khai báo "không lấy gì" để trả ngăn chung."""
    mock.simulate_door(1, False)
    _wait_phase(client, "closed")
    client.post("/kiosk/shared/declare", data={})
    assert wait_for(lambda: _turn() is None, timeout=8)


def test_tray_event_name_matches():
    from app.services.door_monitor_service import TRAY_SCAN_COMPLETED
    from app.services.tray_camera_service import TrayEvent
    assert TRAY_SCAN_COMPLETED == TrayEvent.SCAN_COMPLETED


def test_shared_slot_is_sequential(app, mock, binh):
    an, other = app.test_client(), app.test_client()
    mark = _last_log_id(app)

    assert _went_to_door(_open_shared(an, USER_CODES["an"], USER_PIN))
    _wait_phase(an, "open")
    sid_an = _door_phase(an)["session_id"]
    assert _turn()["stage"] == "door"

    # Người sau thấy màn chờ thay vì camera
    page = other.get("/kiosk/shared").get_data(as_text=True)
    assert "đang có người dùng" in page and "Nguyễn Văn An" in page
    assert other.get("/kiosk/shared/password").get_data(as_text=True).count("đang có người dùng")
    assert other.get("/kiosk/api/shared-status").get_json()["busy"] is True
    assert "Đang có người dùng" in other.get("/kiosk/open").get_data(as_text=True)

    # Cố mở ngay: bị từ chối, có nhật ký ghi rõ phiên đang chặn
    res = _open_shared(other, binh["code"], B_PIN)
    assert not _went_to_door(res)
    assert any(r == "FAILED" and "từ chối" in m and f"#{sid_an}" in m
               for r, m in _logs(app, "PASSWORD", mark))

    # An đóng cửa nhưng chưa khai báo: vẫn chưa tới lượt người sau
    mock.simulate_door(1, False)
    _wait_phase(an, "closed")
    assert _turn()["stage"] == "declare"
    assert not _went_to_door(_open_shared(other, binh["code"], B_PIN))

    # An khai báo xong (không lấy gì): ngăn chung rảnh khi camera chụp xong
    an.post("/kiosk/shared/declare", data={})
    assert wait_for(lambda: _turn() is None, timeout=8)
    assert any(r == "SUCCESS" and "không lấy" in m
               for r, m in _session_logs(app, sid_an, mark))
    assert other.get("/kiosk/api/shared-status").get_json()["busy"] is False

    # Tới lượt Bình
    assert _went_to_door(_open_shared(other, binh["code"], B_PIN))
    _wait_phase(other, "open")
    assert _door_phase(other)["session_id"] != sid_an
    _finish_shared(app, other, mock)


def test_personal_slots_run_in_parallel_with_shared(app, mock, binh):
    shared_c, binh_c, an_c = app.test_client(), app.test_client(), app.test_client()
    mark = _last_log_id(app)

    # An mở ngăn chung và để cửa mở
    assert _went_to_door(_open_shared(shared_c, USER_CODES["an"], USER_PIN))
    _wait_phase(shared_c, "open")

    # Bình mở ngăn cá nhân 3 trong lúc đó (song song)
    res = binh_c.post(f"/kiosk/personal/password/{_slot(app, 3)}", data={"password": B_PIN})
    assert _went_to_door(res)
    _wait_phase(binh_c, "open")

    # An mở luôn ngăn cá nhân 2 của mình: một người hai phiên song song
    res = an_c.post(f"/kiosk/personal/password/{_slot(app, 2)}", data={"password": USER_PIN})
    assert _went_to_door(res)
    _wait_phase(an_c, "open")

    sids = {n: _door_phase(c)["session_id"]
            for n, c in ((1, shared_c), (3, binh_c), (2, an_c))}
    assert len(set(sids.values())) == 3

    # Kết thúc không đồng thời, mỗi phiên tự kết thúc
    mock.simulate_door(3, False)
    _wait_phase(binh_c, "closed")
    assert _door_phase(shared_c)["phase"] == "open"
    assert _door_phase(an_c)["phase"] == "open"
    mock.simulate_door(2, False)
    _wait_phase(an_c, "closed")
    assert _door_phase(shared_c)["phase"] == "open"
    _finish_shared(app, shared_c, mock)

    # Nhật ký đủ cho từng phiên: gửi lệnh, khoá nhả, cửa mở, cửa đóng
    def complete(sid):
        messages = [m for _, m in _session_logs(app, sid, mark)]
        return all(any(needle in m for m in messages)
                   for needle in ("Mở ngăn", "đã nhả", "đã mở", "đã đóng"))
    for slot_number, sid in sids.items():
        assert wait_for(lambda: complete(sid)), (slot_number,
                                                 _session_logs(app, sid, mark))


def test_shared_not_declared_times_out(app, mock, binh, monkeypatch):
    from app.services.door_monitor_service import DoorMonitorService

    monkeypatch.setattr(DoorMonitorService, "DECLARE_TIMEOUT", 1.0)
    an, other = app.test_client(), app.test_client()
    mark, alerts = _last_log_id(app), _last_alert_id(app)

    assert _went_to_door(_open_shared(an, USER_CODES["an"], USER_PIN))
    _wait_phase(an, "open")
    sid = _door_phase(an)["session_id"]
    mock.simulate_door(1, False)
    _wait_phase(an, "closed")

    assert wait_for(lambda: _turn() is None, timeout=8)
    assert wait_for(lambda: any(r == "FAILED" and "không khai báo" in m
                                for r, m in _session_logs(app, sid, mark)))
    assert wait_for(lambda: [a for a in _alerts(app, alerts) if "không khai báo" in a[1]])

    # Hết giờ thì không khai báo được nữa
    assert an.get("/kiosk/shared/declare").status_code == 302

    # Người sau mở được
    assert _went_to_door(_open_shared(other, binh["code"], B_PIN))
    _wait_phase(other, "open")
    _finish_shared(app, other, mock)


def test_resume_declare_needs_the_same_person(app, mock, binh):
    from app.models import ItemCatalog

    an = app.test_client()
    mark = _last_log_id(app)
    assert _went_to_door(_open_shared(an, USER_CODES["an"], USER_PIN))
    _wait_phase(an, "open")
    sid = _door_phase(an)["session_id"]
    mock.simulate_door(1, False)
    _wait_phase(an, "closed")

    # An rời màn hình (người sau chạm về trang chủ): phiếu khai báo bị bỏ
    an.get("/kiosk/")
    assert an.get("/kiosk/shared/declare").status_code == 302

    screen = app.test_client()
    home = screen.get("/kiosk/").get_data(as_text=True)
    assert "Chờ khai báo" in home and f"/kiosk/declare/{sid}" in home
    assert screen.get(f"/kiosk/declare/{sid}").status_code == 200

    # Khuôn mặt của Bình không khai báo thay An được
    with screen.session_transaction() as s:
        s["kiosk_face"] = {"user_id": binh["id"], "confidence": 0.9,
                           "live_prob": 0.95, "at": time.time()}
    res = screen.post(f"/kiosk/declare/{sid}/face")
    assert res.headers["Location"].endswith(f"/kiosk/declare/{sid}")
    assert screen.get("/kiosk/shared/declare").status_code == 302
    assert any(r == "FAILED" and "không phải người đã mở" in m
               for r, m in _session_logs(app, sid, mark))

    # Sai mật khẩu của An: không vào được, có nhật ký
    res = screen.post(f"/kiosk/declare/{sid}/password", data={"password": "000000"})
    assert res.headers["Location"].endswith(f"/kiosk/declare/{sid}/password")
    assert any(r == "FAILED" and "Sai mật khẩu" in m for r, m in _logs(app, "PASSWORD", mark))

    # Đúng mật khẩu: vào form khai báo của đúng phiên đó
    res = screen.post(f"/kiosk/declare/{sid}/password", data={"password": USER_PIN})
    assert res.headers["Location"].endswith("/kiosk/shared/declare")
    assert screen.get("/kiosk/shared/declare").status_code == 200

    # Khuôn mặt đúng của An (màn hình khác) cũng được cấp phiếu
    other = app.test_client()
    other.get(f"/kiosk/declare/{sid}")
    with other.session_transaction() as s:
        s["kiosk_face"] = {"user_id": _an_id(app), "confidence": 0.9,
                           "live_prob": 0.95, "at": time.time()}
    assert other.post(f"/kiosk/declare/{sid}/face").headers["Location"].endswith(
        "/kiosk/shared/declare")

    with app.app_context():
        pen_id = ItemCatalog.query.filter_by(yolo_class="but_bi").first().id
    res = screen.post("/kiosk/shared/declare", data={f"delta_{pen_id}": "1"})
    assert res.headers["Location"].endswith("/kiosk/done")
    messages = [m for _, m in _session_logs(app, sid, mark)]
    assert any("xác thực lại (mật khẩu)" in m for m in messages)
    assert any("xác thực lại (khuôn mặt)" in m for m in messages)
    assert any("khai báo ngăn chung: bỏ vào 1 Bút bi" in m for m in messages)

    # Chỉ khai báo được một lần cho một phiên
    assert other.post("/kiosk/shared/declare", data={}).status_code == 302
    assert sum("khai báo ngăn chung:" in m
               for m in (m for _, m in _session_logs(app, sid, mark))) == 1
    assert wait_for(lambda: _turn() is None, timeout=8)


def _an_id(app):
    from app.models import User
    with app.app_context():
        return User.query.filter_by(username="an").first().id


def test_admin_can_end_stuck_shared_session(app, mock, binh):
    an, other, admin = app.test_client(), app.test_client(), app.test_client()
    mark = _last_log_id(app)

    assert _went_to_door(_open_shared(an, USER_CODES["an"], USER_PIN))
    _wait_phase(an, "open")
    sid = _door_phase(an)["session_id"]
    mock.simulate_door(1, False)
    _wait_phase(an, "closed")

    admin.post("/auth/login", data={"username": "admin", "password": ADMIN_PIN})
    status = admin.get("/system/status.json").get_json()
    assert status["shared_turn"]["stage"] == "declare"
    assert any(row["session_id"] == sid and "chờ khai báo" in row["stage_text"]
               for row in status["sessions"])
    assert admin.get("/system/").status_code == 200

    res = admin.post("/system/end-shared-session")
    assert res.status_code == 200 and res.get_json()["ok"] is True
    assert _turn() is None
    assert any(r == "SUCCESS" and "kết thúc phiên ngăn chung" in m
               for r, m in _logs(app, "WEB", mark) if m.startswith(f"[phiên #{sid}]"))
    assert admin.post("/system/end-shared-session").status_code == 409

    assert _went_to_door(_open_shared(other, binh["code"], B_PIN))
    _wait_phase(other, "open")
    _finish_shared(app, other, mock)


def test_admin_ends_session_left_open(app, mock, binh):
    """User 1/12: cửa mở quá lâu thì admin bấm "Kết thúc phiên" trên /system/."""
    from app.models import LockerSession

    an, binh_c, admin = app.test_client(), app.test_client(), app.test_client()
    mark = _last_log_id(app)

    res = binh_c.post(f"/kiosk/personal/password/{_slot(app, 3)}", data={"password": B_PIN})
    assert _went_to_door(res)
    _wait_phase(binh_c, "open")
    sid3 = _door_phase(binh_c)["session_id"]
    assert _went_to_door(_open_shared(an, USER_CODES["an"], USER_PIN))
    _wait_phase(an, "open")
    sid1 = _door_phase(an)["session_id"]

    admin.post("/auth/login", data={"username": "admin", "password": ADMIN_PIN})
    page = admin.get("/system/")
    assert page.status_code == 200
    assert "Đã kết nối".encode() in page.data and "Kết thúc phiên".encode() in page.data
    assert admin.post("/system/end-session", data={}).status_code == 400

    # Ngăn cá nhân 3, cửa vẫn mở
    res = admin.post("/system/end-session", data={"slot_number": "3"})
    body = res.get_json()
    assert res.status_code == 200 and body["ok"] is True and "vẫn đang mở" in body["message"]
    assert _door_phase(binh_c)["phase"] == "failed"
    assert not _door_phase(binh_c)["can_reopen"]
    with app.app_context():
        assert LockerSession.query.get(sid3).status == "ABORTED"
    assert any(r == "SUCCESS" and "kết thúc phiên ngăn 3" in m
               for r, m in _logs(app, "WEB", mark) if m.startswith(f"[phiên #{sid3}]"))
    assert admin.post("/system/end-session", data={"slot_number": "3"}).status_code == 409
    status = admin.get("/system/status.json").get_json()
    assert all(row["slot_number"] != 3 for row in status["sessions"])

    # Đóng cửa sau khi đã kết thúc: không còn dòng "đã đóng" gắn với phiên cũ
    mock.simulate_door(3, False)
    time.sleep(2.5)
    assert not any("đã đóng" in m for _, m in _session_logs(app, sid3, mark))

    # Ngăn chung đang mở cửa: kết thúc xong người khác mở được ngay
    assert admin.post("/system/end-session", data={"slot_number": "1"}).status_code == 200
    assert _turn() is None
    mock.simulate_door(1, False)
    assert _went_to_door(_open_shared(binh_c, binh["code"], B_PIN))
    _wait_phase(binh_c, "open")
    assert _door_phase(binh_c)["session_id"] != sid1
    _finish_shared(app, binh_c, mock)


def test_unlock_without_opening_is_logged(app, client, mock):
    mark = _last_log_id(app)
    mock.auto_open = False
    try:
        client.post(f"/kiosk/personal/password/{_slot(app, 2)}", data={"password": USER_PIN})
        sid = _wait_phase(client, "not_opened")["session_id"]
    finally:
        mock.auto_open = True
    # Nhật ký được ghi ngay sau khi trạng thái đổi (ngoài khoá), nên chờ một chút
    assert wait_for(lambda: any(r == "FAILED" and "không ai mở cửa" in m
                                for r, m in _session_logs(app, sid, mark)))
    assert any(r == "SUCCESS" and "đã nhả" in m for r, m in _session_logs(app, sid, mark))


def test_shared_owner_can_retry_when_door_never_opened(app, mock, binh):
    """Khoá ngăn chung nhả mà An chưa kịp kéo cửa: An xác thực lại được, người khác thì không."""
    an, other = app.test_client(), app.test_client()
    mock.auto_open = False
    try:
        assert _went_to_door(_open_shared(an, USER_CODES["an"], USER_PIN))
        _wait_phase(an, "not_opened")
        assert _turn() is not None                      # còn giữ chỗ cho "Mở khoá lại"
        assert not _went_to_door(_open_shared(other, binh["code"], B_PIN))
        assert an.get("/kiosk/shared?mine=1").status_code == 200
    finally:
        mock.auto_open = True
    assert _went_to_door(_open_shared(an, USER_CODES["an"], USER_PIN))
    _wait_phase(an, "open")
    _finish_shared(app, an, mock)


def test_owner_reopening_own_slot_replaces_session(app, mock):
    from app.models import LockerSession

    first, second = app.test_client(), app.test_client()
    mark = _last_log_id(app)
    assert _went_to_door(first.post(f"/kiosk/personal/password/{_slot(app, 2)}",
                                    data={"password": USER_PIN}))
    _wait_phase(first, "open")
    old_sid = _door_phase(first)["session_id"]

    assert _went_to_door(second.post(f"/kiosk/personal/password/{_slot(app, 2)}",
                                     data={"password": USER_PIN}))
    new_sid = _door_phase(second)["session_id"]
    assert new_sid != old_sid
    with app.app_context():
        assert LockerSession.query.get(old_sid).status == "REPLACED"
    assert any("được mở lại" in m and f"#{new_sid}" in m
               for _, m in _session_logs(app, old_sid, mark))

    _wait_phase(second, "open")
    time.sleep(0.4)     # ESP32 giả "mở cửa" 0,2 s sau lệnh mở thứ hai
    mock.simulate_door(2, False)
    _wait_phase(second, "closed")


def test_two_shared_opens_at_once_only_one_wins(app, mock, binh):
    from app.models import LockerSlot, User
    from app.services.door_monitor_service import DoorMonitorService, SlotBusy

    results = []
    gate = threading.Barrier(2)

    def attempt(username):
        with app.app_context():
            user = User.query.filter_by(username=username).first()
            slot = LockerSlot.query.filter_by(slot_number=1).first()
            gate.wait()
            try:
                DoorMonitorService().begin(slot, user=user, method="PASSWORD")
                results.append("ok")
            except SlotBusy:
                results.append("busy")

    threads = [threading.Thread(target=attempt, args=(name,)) for name in ("an", "binh")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
    assert sorted(results) == ["busy", "ok"]
    # Lệnh mở không được gửi nên lượt tự hỏng sau ACK_TIMEOUT; fixture dọn phiên.
    assert wait_for(lambda: not DoorMonitorService()._tracks, timeout=5)


def test_new_face_attempt_drops_previous_match(app, client, mock):
    with client.session_transaction() as s:
        s["kiosk_face"] = {"user_id": 1, "confidence": 0.9, "live_prob": 0.95,
                           "at": time.time()}
    client.get("/kiosk/personal")
    with client.session_transaction() as s:
        assert "kiosk_face" not in s


def test_face_open_writes_timing(app, mock, binh):
    """Mở bằng mặt ở kiosk: ghi độ trễ (ms) vào instance/open_timing.jsonl."""
    import json
    import os
    from app.services.door_monitor_service import DoorMonitorService

    path = os.path.join(app.instance_path, DoorMonitorService.TIMING_FILE)
    before = open(path, encoding="utf-8").read().splitlines() if os.path.exists(path) else []

    c = app.test_client()
    c.get("/kiosk/personal")          # mở trang nhận diện: mốc t0
    time.sleep(0.05)
    with c.session_transaction() as s:
        s["kiosk_face"] = {"user_id": binh["id"], "confidence": 0.9,
                           "live_prob": 0.95, "at": time.time()}
    assert _went_to_door(c.post("/kiosk/personal/face"))
    _wait_phase(c, "open")
    sid = _door_phase(c)["session_id"]

    def new_rows():
        if not os.path.exists(path):
            return []
        lines = open(path, encoding="utf-8").read().splitlines()[len(before):]
        return [json.loads(x) for x in lines]
    assert wait_for(lambda: any(r["session_id"] == sid for r in new_rows()))
    row = next(r for r in new_rows() if r["session_id"] == sid)
    assert row["slot"] == 3 and row["method"] == "FACE"
    assert row["page_to_recognized_ms"] >= 40
    for key in ("recognized_to_submit_ms", "submit_to_ack_ms",
                "command_to_ack_ms", "page_to_ack_ms"):
        assert row[key] is not None and row[key] >= 0, (key, row)
    assert row["page_to_ack_ms"] >= row["page_to_recognized_ms"]

    # Mở bằng mật khẩu thì không ghi (không có bước nhận diện để đo)
    p = app.test_client()
    mock.simulate_door(3, False)
    _wait_phase(c, "closed")
    assert _went_to_door(p.post(f"/kiosk/personal/password/{_slot(app, 3)}",
                                data={"password": B_PIN}))
    _wait_phase(p, "open")
    sid2 = _door_phase(p)["session_id"]
    time.sleep(0.3)
    assert not any(r["session_id"] == sid2 for r in new_rows())
    mock.simulate_door(3, False)
    _wait_phase(p, "closed")
