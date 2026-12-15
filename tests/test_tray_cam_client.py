"""TrayCamClient với cổng serial giả: chụp ảnh, CRC sai, tự RESET khi chụp hỏng."""

import struct
import zlib

import pytest

from app.services.tray_cam_client import TrayCamClient, TrayCamError

JPEG = b"\xff\xd8" + b"\x00" * 64 + b"\xff\xd9"


def _frame(jpeg=JPEG, bad_crc=False):
    crc = zlib.crc32(jpeg) & 0xFFFFFFFF
    if bad_crc:
        crc ^= 1
    return b"IMG0" + struct.pack("<I", len(jpeg)) + jpeg + struct.pack("<I", crc)


class FakeSerial:
    """Mỗi lệnh ghi xuống được trả lời theo kịch bản của test."""

    def __init__(self, script):
        self.script = script          # {lệnh: [phản hồi lần 1, lần 2, ...]}
        self.is_open = True
        self.written = []
        self._buf = bytearray()

    def reset_input_buffer(self):
        self._buf.clear()

    def write(self, data):
        cmd = data.decode().strip()
        self.written.append(cmd)
        replies = self.script.get(cmd, [])
        if replies:
            self._buf.extend(replies.pop(0))

    def read(self, n=1):
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def close(self):
        self.is_open = False


def _client(script, timeout=0.5):
    client = TrayCamClient(port="FAKE", timeout=timeout)
    fake = FakeSerial(script)
    client._serial = fake
    # open() mở lại cổng thật khi đã close(); thay bằng cổng giả dùng chung kịch bản
    client.open = lambda: setattr(client, "_serial", fake) or setattr(fake, "is_open", True)
    return client, fake


def test_capture_ok():
    client, fake = _client({"CAP": [_frame()]})
    assert client.capture() == JPEG
    assert fake.written == ["CAP"]


def test_crc_error_then_retry_succeeds():
    client, fake = _client({"CAP": [_frame(bad_crc=True), _frame()]})
    assert client.capture(retries=1) == JPEG
    assert fake.written == ["CAP", "CAP"]


def test_reset_then_capture_after_failures(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda *_: None)
    client, fake = _client({
        "CAP": [b"ERR capture failed\n", b"ERR capture failed\n", _frame()],
        "RESET": [b"OK\n"],
    })
    assert client.capture(retries=1) == JPEG
    assert fake.written == ["CAP", "CAP", "RESET", "CAP"]


def test_write_timeout_fails_fast_with_reflash_hint(monkeypatch):
    """Trên Pi 27/11: sketch S3 không đọc USB, mỗi lần ghi treo 2 s, cả lượt chụp
    mất gần 100 s rồi chỉ báo "Write timeout". Giờ thử lại đúng một lần (board có
    thể đang khởi động) rồi dừng, chỉ cách sửa; không gửi RESET."""
    import serial

    monkeypatch.setattr("time.sleep", lambda *_: None)
    client, fake = _client({})

    def stuck(data):
        fake.written.append(data.decode().strip())
        raise serial.SerialTimeoutException("Write timeout")
    fake.write = stuck

    with pytest.raises(TrayCamError) as err:
        client.capture(retries=1)
    assert "USB CDC On Boot" in str(err.value)
    assert fake.written == ["CAP", "CAP"]   # thử lại một lần, không gửi RESET


def test_open_does_not_pass_through_reset_state(monkeypatch):
    """Mở cổng không được đi qua (DTR=0, RTS=1): đó là lệnh reset của ESP32-S3."""
    import serial

    states = []

    class Recorder:
        def __init__(self):
            self.port = None
            self.is_open = False
            self._dtr = True      # Linux bật DTR và RTS khi mở cổng
            self._rts = True

        def open(self):
            self.is_open = True
            states.append((self._dtr, self._rts))

        @property
        def dtr(self):
            return self._dtr

        @dtr.setter
        def dtr(self, value):
            self._dtr = value
            if self.is_open:
                states.append((self._dtr, self._rts))

        @property
        def rts(self):
            return self._rts

        @rts.setter
        def rts(self, value):
            self._rts = value
            if self.is_open:
                states.append((self._dtr, self._rts))

    monkeypatch.setattr(serial, "Serial", Recorder)
    client = TrayCamClient(port="FAKE")
    client.open()
    assert (False, True) not in states
    assert states[-1] == (False, False)


def test_old_firmware_without_reset_still_fails_cleanly(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda *_: None)
    client, fake = _client({
        "CAP": [b"ERR capture failed\n", b"ERR capture failed\n"],
        "RESET": [b"ERR unknown command\n"],
    })
    with pytest.raises(TrayCamError):
        client.capture(retries=1)
    assert fake.written == ["CAP", "CAP", "RESET"]
