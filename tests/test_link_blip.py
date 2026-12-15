"""USB của ESP32 rớt vài giây khi relay ngắt khoá (Pi 8/12/2026).

Trên tủ thật, mỗi lần hết xung 5 s, solenoid ngắt làm cổng CP2102 rớt rồi tự
nối lại sau khoảng 2 s. Trước bản sửa: mỗi lần như vậy ghi "Mất kết nối bộ điều
khiển khoá" + cảnh báo ERROR, lượt mở đang chờ cửa bị huỷ, rồi người dùng kéo
cửa thì bị báo "cửa mở khi không có lệnh mở khoá".
"""

import time

from tests.conftest import USER_PIN, wait_for
from tests.test_door_flow import (_alerts, _door_phase, _last_alert_id,
                                  _last_log_id, _logs, _slot, _wait_phase)


def _open_slot2_unlocked(app, client, mock):
    """Mở ngăn 2, khoá nhả nhưng cửa chưa mở (người dùng chưa kéo)."""
    mock.auto_open = False
    res = client.post(f"/kiosk/personal/password/{_slot(app, 2)}",
                      data={"password": USER_PIN})
    assert res.headers["Location"].endswith("/kiosk/door")
    _wait_phase(client, "unlocked")



def _bad_logs(app, mark):
    """Các dòng nhật ký lẽ ra không được có khi rớt ngắn."""
    return [(meth, m) for meth in ("SYSTEM", "DOOR", "PASSWORD")
            for r, m in _logs(app, meth, mark) if r == "FAILED"]


def test_short_usb_drop_is_silent_and_door_open_is_recovered(app, client, mock):
    from app.services.esp32_service import ESP32Service

    logs, alerts = _last_log_id(app), _last_alert_id(app)
    _open_slot2_unlocked(app, client, mock)

    mock.drop_link(2.5)
    assert wait_for(lambda: not ESP32Service().is_online(), timeout=2)
    # Người dùng kéo cửa đúng lúc USB đang rớt: DOOR_EVENT rơi mất
    mock.set_door_silently(2, True)
    # Màn chờ cửa không được nháy "mất kết nối"
    seen = []
    deadline = time.time() + 1.5
    while time.time() < deadline:
        seen.append(_door_phase(client)["online"])
        time.sleep(0.1)
    assert all(seen), seen

    state = _wait_phase(client, "open", timeout=8)
    assert state["slot_number"] == 2
    mock.simulate_door(2, False)
    _wait_phase(client, "closed")

    assert _bad_logs(app, logs) == []
    assert not [a for a in _alerts(app, alerts) if "ESP32" in a[1] or "trái phép" in a[1]]
    door = [m for r, m in _logs(app, "DOOR", logs) if r == "SUCCESS"]
    assert any("đã mở" in m for m in door) and any("đã đóng" in m for m in door)


def test_long_drop_reports_once_and_keeps_unlocked_session(app, client, mock):
    from app.services.door_monitor_service import DoorMonitorService
    from app.services.esp32_service import ESP32Service

    logs = _last_log_id(app)
    _open_slot2_unlocked(app, client, mock)

    hold = DoorMonitorService.OFFLINE_GRACE + 2.5
    mock.drop_link(hold)
    mock.set_door_silently(2, True)
    # Quá OFFLINE_GRACE: ghi mất kết nối (cảnh báo kèm theo bị giãn cách 300 s,
    # test offline khác có thể vừa tạo, nên kiểm nhật ký)
    assert wait_for(lambda: [m for r, m in _logs(app, "SYSTEM", logs)
                             if r == "FAILED" and "Mất kết nối" in m],
                    timeout=hold + 2)
    # Lượt đã nhả khoá không bị huỷ
    assert _door_phase(client)["phase"] == "unlocked"
    assert _door_phase(client)["online"] is False

    assert wait_for(lambda: ESP32Service().is_online(), timeout=8)
    _wait_phase(client, "open", timeout=6)
    mock.simulate_door(2, False)
    _wait_phase(client, "closed")

    system = _logs(app, "SYSTEM", logs)
    assert [r for r, _ in system] == ["FAILED", "SUCCESS"], system
    door = _logs(app, "DOOR", logs)
    assert not [m for r, m in door if r == "FAILED"], door
    assert any("đã mở" in m for r, m in door if r == "SUCCESS")
    assert not [m for r, m in _logs(app, "PASSWORD", logs) if r == "FAILED"]


def test_open_during_short_drop_waits_for_link(app, client, mock):
    from app.services.esp32_service import ESP32Service

    logs = _last_log_id(app)
    mock.drop_link(1.5)
    assert wait_for(lambda: not ESP32Service().is_online(), timeout=2)
    res = client.post(f"/kiosk/personal/password/{_slot(app, 2)}",
                      data={"password": USER_PIN})
    assert res.headers["Location"].endswith("/kiosk/door")
    _wait_phase(client, "open", timeout=6)
    mock.simulate_door(2, False)
    _wait_phase(client, "closed")
    assert _bad_logs(app, logs) == []
