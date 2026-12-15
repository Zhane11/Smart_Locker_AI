"""ESP32 nạp sai cài đặt (PSRAM bật trên WROOM-32) khởi động lại liên tục.
Pi chỉ thấy log ROM, không có PONG; trang Trạng thái phải nói rõ nguyên nhân (24/11)."""

from app.services.esp32_service import ESP32Service

BOOT = (b"ets Jul 29 2019 12:21:46\r\n\r\nrst:0xc (SW_CPU_RESET),boot:0x13\r\n"
        b"E (125) quad_psram: PSRAM ID read error: 0xffffffff\r\nRebooting...\r\n")


def _bare(online=False):
    # object.__new__: ESP32Service.__new__ trả về singleton đang chạy, gán
    # is_online lên nó làm hỏng các test sau (ESP32 "luôn online").
    svc = object.__new__(ESP32Service)           # không mở cổng, không chạy thread
    svc._boot_tail = b""
    svc._boot_times = []
    svc._last_error = None
    svc.is_online = lambda: online
    return svc


def test_boot_loop_sets_clear_error():
    svc = _bare()
    for _ in range(3):
        svc._note_boot_banner(BOOT)
    assert svc._last_error == ESP32Service.BOOT_LOOP_MSG


def test_marker_split_across_chunks_is_counted():
    svc = _bare()
    for _ in range(3):
        svc._note_boot_banner(BOOT[:30])        # cắt giữa "rst:0x"
        svc._note_boot_banner(BOOT[30:])
    assert svc._last_error == ESP32Service.BOOT_LOOP_MSG


def test_single_reboot_or_online_board_not_flagged():
    svc = _bare()
    svc._note_boot_banner(BOOT)                 # rút cắm lại cáp: khởi động 1 lần
    assert svc._last_error is None
    online = _bare(online=True)
    for _ in range(5):
        online._note_boot_banner(BOOT)
    assert online._last_error is None
