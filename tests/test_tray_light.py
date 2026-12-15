"""Ảnh khay đen vì đèn không sáng lúc chụp (Pi 9/12/2026).

Mở ngăn 1 thì đèn giữ sáng 30 s. Năm giây sau relay ngắt khoá làm USB rớt,
ESP32 tắt đèn, nhưng Pi vẫn nhớ "đèn đang sáng" nên lúc cửa đóng không gửi lệnh
bật và chụp ra ảnh đen (2/3 lần chụp ngày 9/12).
"""

import pytest

from tests.conftest import FakeTrayCam, wait_for


@pytest.fixture()
def lit_at_capture(mock, monkeypatch):
    """Ghi lại đèn của ESP32 giả có sáng đúng lúc camera chụp hay không."""
    seen = []
    orig = FakeTrayCam.capture

    def capture(self, retries=1):
        seen.append(mock._light)
        return orig(self, retries)

    monkeypatch.setattr(FakeTrayCam, "capture", capture)
    return seen


def _force_light_off_silently(mock):
    """ESP32 tắt đèn mà không gửi LIGHT_STATE (như khi nó khởi động lại); Pi chỉ
    biết qua cờ đèn trong PONG kế tiếp."""
    mock._light = False


def test_capture_turns_light_back_on_when_esp32_lost_it(app, mock, lit_at_capture):
    from app.services.esp32_service import ESP32Service
    from app.services.tray_camera_service import TrayCameraService

    esp32 = ESP32Service()
    tray = TrayCameraService()
    seen = []
    orig = esp32.set_light

    def spy(on):
        seen.append(on)
        return orig(on)

    esp32.set_light = spy
    try:
        tray.hold_light(30)                       # vừa mở ngăn 1
        assert wait_for(lambda: esp32.is_light_on() is True)
        _force_light_off_silently(mock)
        assert wait_for(lambda: esp32.is_light_on() is False, timeout=3)
        seen.clear()

        jpeg, used = tray._capture()              # cửa đóng, chụp
        assert used is True
        assert True in seen, "phải gửi lại lệnh bật đèn"
        assert lit_at_capture == [True]
    finally:
        esp32.set_light = orig
    assert wait_for(lambda: esp32.is_light_on() is False)


def test_capture_waits_for_link_after_usb_drop(app, mock, lit_at_capture):
    from app.services.esp32_service import ESP32Service
    from app.services.tray_camera_service import TrayCameraService

    esp32 = ESP32Service()
    tray = TrayCameraService()
    tray.hold_light(30)
    assert wait_for(lambda: esp32.is_light_on() is True)
    _force_light_off_silently(mock)
    mock.drop_link(1.5)
    assert wait_for(lambda: not esp32.is_online(), timeout=2)

    jpeg, used = tray._capture()
    assert used is True
    assert lit_at_capture == [True]
    assert wait_for(lambda: esp32.is_light_on() is False)


def test_hold_light_survives_esp32_reset(app, mock):
    """User 9/12: mở ngăn 1 thì đèn sáng vài giây rồi tắt, phải giữ đủ 30 s.
    USB rớt lúc relay ngắt khoá, ESP32 tắt đèn; Pi phải bật lại khi nối lại."""
    from app.services.esp32_service import ESP32Service
    from app.services.tray_camera_service import TrayCameraService

    esp32 = ESP32Service()
    tray = TrayCameraService()
    tray.hold_light(30)
    assert wait_for(lambda: mock._light is True)
    mock.drop_link(1.5)
    _force_light_off_silently(mock)
    assert wait_for(lambda: mock._light is True, timeout=6), "đèn phải sáng lại"
    with tray._light_lock:
        tray._light_until = 0.0
        tray._sync_light()
    assert wait_for(lambda: esp32.is_light_on() is False)
