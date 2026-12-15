"""ESP32 giả lập dùng riêng cho test. Không thuộc code chạy thật của app.

Gắn vào ESP32Service bằng ESP32Service.backend_factory (xem conftest.py).
"""

import threading
import time

from app.services import esp32_protocol as proto
from app.services.esp32_protocol import Command, ErrorCode, Frame, FrameError
from app.services.esp32_service import _BaseBackend


class MockBackend(_BaseBackend):
    """
    Mô phỏng ESP32 firmware v2: PONG kèm cờ đèn, ACK kèm lệnh, SET_LIGHT,
    LIGHT_STATE.

    - Ban đầu tất cả cửa đóng.
    - Khi nhận OPEN_SLOT: 0,2 s sau cửa mở, auto_close_s giây sau đóng lại
      (0 = không tự đóng, test tự đóng bằng simulate_door()).
    - simulate_door(slot, is_open): cửa đổi trạng thái không qua lệnh mở.
    - auto_open=False: nhận lệnh mở nhưng cửa không mở (khoá kẹt).
    - silent=True: ESP32 treo, nhận lệnh nhưng im lặng.
    - drop_link(s): cổng USB rớt s giây rồi tự có lại (như khi relay ngắt khoá,
      Pi 8/12/2026). Cửa vẫn là cửa thật: set_door_silently() đổi cửa mà không
      gửi DOOR_EVENT, giống sự kiện rơi mất lúc USB rớt.
    """

    name = "mock"

    def __init__(self, auto_close_s: float = 0.0):
        self._opened = False
        self._tx_buf = bytearray()
        self._rx_buf = bytearray()
        self._buf_lock = threading.Lock()
        self._doors = {1: False, 2: False, 3: False}
        self._light = False
        self._pending = []
        self._pending_lock = threading.Lock()
        self.auto_close_s = auto_close_s
        self.auto_open = True
        self.silent = False
        self._down_until = 0.0

    def drop_link(self, seconds: float):
        self._down_until = time.time() + seconds

    def set_door_silently(self, slot: int, is_open: bool):
        self._doors[slot] = bool(is_open)

    def _link_down(self) -> bool:
        return time.time() < self._down_until

    def open(self) -> None:
        if self._link_down():
            raise OSError(2, "No such file or directory: '/dev/ttyUSB0'")
        self._opened = True

    def close(self) -> None:
        self._opened = False

    def write(self, data: bytes) -> None:
        if not self._opened:
            raise RuntimeError("Mock serial chưa mở")
        if self._link_down():
            raise OSError(5, "Input/output error")
        if self.silent:
            return
        with self._buf_lock:
            self._tx_buf.extend(data)
        self._parse_tx()

    def read(self, max_bytes: int = 256) -> bytes:
        if not self._opened:
            return b""
        if self._link_down():
            raise OSError(5, "Input/output error")
        self._flush_pending()
        with self._buf_lock:
            if not self._rx_buf:
                return b""
            chunk = bytes(self._rx_buf[:max_bytes])
            del self._rx_buf[:max_bytes]
            return chunk

    @property
    def is_open(self) -> bool:
        return self._opened

    def describe(self) -> str:
        return "mock (test)"

    def simulate_door(self, slot: int, is_open: bool, delay: float = 0.0):
        if slot not in self._doors:
            return
        with self._pending_lock:
            self._pending.append((time.time() + delay, slot, bool(is_open)))

    # ---- nội bộ ----
    def _parse_tx(self):
        while True:
            with self._buf_lock:
                buf = bytes(self._tx_buf)
            if not buf:
                return
            try:
                frame, consumed = proto.try_parse_one(buf)
            except FrameError:
                with self._buf_lock:
                    del self._tx_buf[:1]
                continue
            if frame is None:
                with self._buf_lock:
                    del self._tx_buf[:consumed]
                return
            with self._buf_lock:
                del self._tx_buf[:consumed]
            self._handle_frame(frame)

    def _status_payload(self) -> bytes:
        return proto.build_reed_bitfield(self._doors) + bytes([1 if self._light else 0])

    def _nak(self, slot: int, error: ErrorCode, cmd: Command):
        self._enqueue_response(Command.NAK, slot, bytes([error, cmd]))

    def _handle_frame(self, frame: Frame):
        if frame.cmd == Command.PING:
            self._enqueue_response(Command.PONG, 0, self._status_payload())
        elif frame.cmd == Command.OPEN_SLOT:
            slot = frame.slot_id
            if slot not in (1, 2, 3):
                self._nak(slot, ErrorCode.INVALID_SLOT, Command.OPEN_SLOT)
                return
            self._enqueue_response(Command.ACK, slot, bytes([Command.OPEN_SLOT]))
            if not self.auto_open:
                return
            with self._pending_lock:
                self._pending.append((time.time() + 0.2, slot, True))
                if self.auto_close_s > 0:
                    self._pending.append(
                        (time.time() + 0.2 + self.auto_close_s, slot, False))
        elif frame.cmd == Command.CLOSE_SLOT:
            self._enqueue_response(
                Command.ACK, frame.slot_id, bytes([Command.CLOSE_SLOT]))
        elif frame.cmd == Command.SET_LIGHT:
            if frame.slot_id != 1:
                self._nak(frame.slot_id, ErrorCode.INVALID_SLOT, Command.SET_LIGHT)
                return
            if len(frame.payload) != 1 or frame.payload[0] > 1:
                self._nak(frame.slot_id, ErrorCode.BAD_PAYLOAD, Command.SET_LIGHT)
                return
            on = frame.payload[0] == 1
            if on != self._light:
                self._light = on
                self._enqueue_response(
                    Command.LIGHT_STATE, 1, bytes([1 if on else 0]))
            self._enqueue_response(Command.ACK, 1, bytes([Command.SET_LIGHT]))
        elif frame.cmd == Command.GET_STATUS:
            self._enqueue_response(Command.STATUS, 0, self._status_payload())
        else:
            self._nak(frame.slot_id, ErrorCode.UNKNOWN_CMD, frame.cmd)

    def _enqueue_response(self, cmd: Command, slot: int, payload: bytes):
        data = proto.encode(Frame(cmd, slot, payload))
        with self._buf_lock:
            self._rx_buf.extend(data)

    def _flush_pending(self):
        now = time.time()
        due = []
        with self._pending_lock:
            keep = []
            for at, slot, is_open in self._pending:
                if at <= now:
                    due.append((at, slot, is_open))
                else:
                    keep.append((at, slot, is_open))
            self._pending = keep
        for _at, slot, is_open in sorted(due):
            if self._doors.get(slot) == is_open:
                continue
            self._doors[slot] = is_open
            self._enqueue_response(
                Command.DOOR_EVENT, slot, bytes([1 if is_open else 0])
            )
