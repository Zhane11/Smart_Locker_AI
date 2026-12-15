"""
ESP32 Service — điều khiển phần cứng qua USB serial.

Kiến trúc:
- ESP32Service (singleton, giống CameraService): API cấp cao cho các service khác.
    - open_slot(slot_number): mở solenoid ngăn n.
    - set_light(on): bật/tắt đèn khay ngăn 1.
    - is_online(): ESP32 có đang phản hồi không.
    - get_door_states(): dict {slot: is_open} từ heartbeat gần nhất.
    - status(): ảnh chụp trạng thái cho trang quản trị.
- Backend abstraction:
    - SerialBackend: dùng pyserial thật. Chưa cắm ESP32 thì báo offline và tự
      thử kết nối lại.
- Cổng serial: env ESP32_PORT, hoặc tự dò (xem resolve_serial_port).
- Test thay backend bằng ESP32Service.backend_factory (chỉ tests/ dùng).

Thread bên trong:
- _tx_thread: gửi PING mỗi 1s (heartbeat).
- _rx_thread: đọc byte stream, parse frame, xử lý PONG/DOOR_EVENT/ACK/NAK,
  publish lên EventBus; tự mở lại cổng serial khi mất kết nối.

Fail-safe:
- Nếu >3s không nhận được PONG → is_online() trả False, publish ESP32_OFFLINE.
- Firmware bên ESP32 có watchdog riêng: >5s không PING từ Pi → tự đóng
  hết solenoid và tắt đèn. Phía Pi không thể can thiệp.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Optional

from app.services import esp32_protocol as proto
from app.services.esp32_protocol import Command, ErrorCode, Frame, FrameError


# EventType bổ sung cho ESP32 — không sửa event_service.py để tránh xung đột
class Esp32Event:
    ESP32_ONLINE = "ESP32_ONLINE"
    ESP32_OFFLINE = "ESP32_OFFLINE"
    DOOR_OPENED = "DOOR_OPENED"   # data: {"slot_number": int}
    DOOR_CLOSED = "DOOR_CLOSED"
    SLOT_OPEN_ACK = "SLOT_OPEN_ACK"    # data: {"slot_number": int}
    SLOT_OPEN_NAK = "SLOT_OPEN_NAK"    # data: {"slot_number": int, "error": str}
    WATCHDOG_TRIP = "ESP32_WATCHDOG_TRIP"
    LIGHT_CHANGED = "LIGHT_CHANGED"    # data: {"on": bool}
    LIGHT_NAK = "LIGHT_NAK"            # data: {"error": str}


# Hằng số nghiệp vụ
DEFAULT_BAUD = 115200
DEFAULT_PORT_PI = "/dev/ttyUSB0"
UDEV_ALIAS = "/dev/locker_esp32"
CP2102_VID, CP2102_PID = 0x10C4, 0xEA60
HEARTBEAT_INTERVAL = 1.0        # giây
OFFLINE_THRESHOLD = 3.0         # giây không nhận PONG → offline
RX_READ_INTERVAL = 0.05         # 20 Hz đủ cho tải nhẹ
RECONNECT_INTERVAL = 2.0        # giây giữa hai lần thử mở lại cổng serial
# Giây chờ ACK/NAK cho một lệnh mở. Firmware v2.5 giữ khoá 5 s; lệnh xếp hàng sau
# một xung khác chờ 5 s + khoảng nghỉ + thời gian nguội 2 s mới được ACK.
PENDING_OPEN_TTL = 12.0


def resolve_serial_port() -> str:
    """Tìm cổng của ESP32 DevKit (CP2102).

    Thứ tự: env ESP32_PORT → alias udev /dev/locker_esp32 → dò theo VID:PID
    của CP2102 → /dev/ttyUSB0. Dò lại mỗi lần mở vì rút cắm lại cáp có thể
    đổi ttyUSB0 thành ttyUSB1.
    """
    configured = os.environ.get("ESP32_PORT")
    if configured:
        return configured
    if os.path.exists(UDEV_ALIAS):
        return UDEV_ALIAS
    try:
        from serial.tools import list_ports
        for port in list_ports.comports():
            if port.vid == CP2102_VID and port.pid == CP2102_PID:
                return port.device
    except Exception:
        pass
    return DEFAULT_PORT_PI


# ==================================================================
# Backends
# ==================================================================
class _BaseBackend:
    """Interface chung để tx/rx byte. Không biết gì về protocol."""

    name = "base"

    def open(self) -> None:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    def write(self, data: bytes) -> None:
        raise NotImplementedError

    def read(self, max_bytes: int = 256) -> bytes:
        """Đọc non-blocking. Trả b'' nếu chưa có data. Ném lỗi nếu mất cổng."""
        raise NotImplementedError

    @property
    def is_open(self) -> bool:
        raise NotImplementedError

    def describe(self) -> str:
        return self.name


class SerialBackend(_BaseBackend):
    """Backend thật dùng pyserial. Chỉ load được khi đã cài pyserial."""

    name = "serial"

    def __init__(self, port: Optional[str] = None, baud: int = DEFAULT_BAUD):
        self._fixed_port = port
        self.port = port or DEFAULT_PORT_PI
        self.baud = baud
        self._ser = None

    def open(self) -> None:
        import serial  # import lazy — dev PC không cần cài pyserial
        self.close()
        self.port = self._fixed_port or resolve_serial_port()
        ser = serial.Serial(
            port=None,
            baudrate=self.baud,
            timeout=0,             # non-blocking read
            write_timeout=1.0,
        )
        # Hạ DTR/RTS TRƯỚC khi mở cổng: mạch tự reset của DevKit dùng hai
        # đường này, để mặc định thì mỗi lần app mở cổng là ESP32 khởi động lại.
        ser.dtr = False
        ser.rts = False
        ser.port = self.port
        ser.open()
        self._ser = ser
        # Reset input buffer để bỏ noise lúc mở port
        self._ser.reset_input_buffer()

    def close(self) -> None:
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None

    def write(self, data: bytes) -> None:
        if self._ser is None:
            raise RuntimeError("Serial chưa mở")
        self._ser.write(data)

    def read(self, max_bytes: int = 256) -> bytes:
        if self._ser is None:
            return b""
        # Không nuốt lỗi ở đây: rút cáp USB thì in_waiting ném OSError, service
        # cần biết để đóng cổng và thử kết nối lại.
        waiting = self._ser.in_waiting
        if waiting <= 0:
            return b""
        return self._ser.read(min(waiting, max_bytes))

    @property
    def is_open(self) -> bool:
        return self._ser is not None and self._ser.is_open

    def describe(self) -> str:
        return f"serial {self.port}"


# ==================================================================
# ESP32Service
# ==================================================================
class ESP32Service:
    """API cấp cao cho các service khác gọi. Singleton."""

    _instance = None
    _new_lock = threading.Lock()

    def __new__(cls):
        with cls._new_lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True

        self._backend: Optional[_BaseBackend] = None
        self._running = False
        self._tx_thread: Optional[threading.Thread] = None
        self._rx_thread: Optional[threading.Thread] = None

        # Cổng serial dùng chung cho 2 thread nội bộ và các request Flask,
        # nên mọi lần ghi đều qua khoá này để frame không bị xen vào nhau.
        self._write_lock = threading.Lock()

        # Trạng thái
        self._last_pong_at = 0.0
        self._doors: dict[int, bool] = {1: False, 2: False, 3: False}
        self._doors_synced = False     # đã nhận PONG đầu tiên sau khi kết nối
        self._light_on: Optional[bool] = None
        self._state_lock = threading.Lock()
        self._pending_opens: dict[int, float] = {}
        self._watchdog_trips = 0
        self._last_error: Optional[str] = None
        self._link_broken = False
        self._next_reconnect_at = 0.0

        # Buffer RX
        self._rx_buffer = bytearray()

        # Dò ESP32 khởi động lại liên tục (log ROM "rst:0x..." lẫn vào cổng)
        self._boot_tail = b""
        self._boot_times: list[float] = []

    # ------------- lifecycle -------------
    def start(self):
        if self._running:
            return
        self._backend = self._make_backend()
        self._try_open(first=True)

        self._running = True
        self._tx_thread = threading.Thread(target=self._tx_loop, daemon=True, name="esp32-tx")
        self._rx_thread = threading.Thread(target=self._rx_loop, daemon=True, name="esp32-rx")
        self._tx_thread.start()
        self._rx_thread.start()
        print(f"[ESP32Service] Đã khởi động ({self._backend.describe()}).")

    def stop(self):
        if not self._running:
            return
        self._running = False
        if self._tx_thread:
            self._tx_thread.join(timeout=2.0)
        if self._rx_thread:
            self._rx_thread.join(timeout=2.0)
        if self._backend:
            # Tắt đèn trước khi đóng cổng (firmware cũng tự tắt sau 5s mất PING)
            try:
                if self._backend.is_open and self._light_on:
                    self._backend.write(proto.make_set_light(False))
            except Exception:
                pass
            self._backend.close()
        print("[ESP32Service] Đã dừng.")

    # ------------- API cấp cao -------------
    def open_slot(self, slot_number: int, wait: bool = True) -> bool:
        """
        Gửi lệnh mở ngăn. Trả True nếu đã gửi (không đợi ACK), False nếu offline.
        wait=True: đang rớt kết nối thì chờ tối đa LINK_RECOVER_WAIT giây.
        Callers muốn biết ACK/NAK thì subscribe EventBus SLOT_OPEN_ACK/NAK.
        """
        if not (self.wait_online() if wait else self.is_online()):
            print(f"[ESP32Service] ESP32 offline, không mở được slot {slot_number}.")
            return False
        with self._state_lock:
            self._pending_opens[slot_number] = time.time()
        if self._write(proto.make_open(slot_number)):
            return True
        with self._state_lock:
            self._pending_opens.pop(slot_number, None)
        return False

    def set_light(self, on: bool) -> bool:
        """Bật/tắt đèn khay ngăn 1. Trả True nếu đã gửi được lệnh."""
        if not self.is_online():
            return False
        return self._write(proto.make_set_light(bool(on)))

    # Relay ngắt khoá làm cổng USB rớt và tự nối lại sau 2-3 s (8/12/2026).
    # Lệnh mở rơi đúng lúc đó thì chờ thêm ngần này giây thay vì báo lỗi ngay.
    LINK_RECOVER_WAIT = 4.0

    def wait_online(self, timeout: Optional[float] = None) -> bool:
        """Chờ tới khi online, tối đa timeout giây (mặc định LINK_RECOVER_WAIT)."""
        if self.is_online():
            return True
        if not self._running:
            return False
        deadline = time.time() + (self.LINK_RECOVER_WAIT if timeout is None else timeout)
        while time.time() < deadline:
            time.sleep(0.1)
            if self.is_online():
                return True
        return False

    def is_online(self) -> bool:
        if self._backend is None or not self._backend.is_open or self._link_broken:
            return False
        return (time.time() - self._last_pong_at) < OFFLINE_THRESHOLD

    def get_door_states(self) -> dict[int, bool]:
        with self._state_lock:
            return dict(self._doors)

    def is_light_on(self) -> Optional[bool]:
        """True/False, hoặc None nếu chưa biết (firmware cũ không báo đèn)."""
        with self._state_lock:
            return self._light_on

    @property
    def backend(self) -> Optional[_BaseBackend]:
        return self._backend

    def status(self) -> dict:
        """Ảnh chụp trạng thái cho trang quản trị."""
        now = time.time()
        with self._state_lock:
            doors = dict(self._doors)
            light = self._light_on
        return {
            "running": self._running,
            "online": self.is_online(),
            "backend": self._backend.describe() if self._backend else None,
            "doors": doors,
            "light_on": light,
            "last_pong_age": (round(now - self._last_pong_at, 1)
                              if self._last_pong_at else None),
            "watchdog_trips": self._watchdog_trips,
            "last_error": self._last_error,
        }

    # ------------- backend -------------
    # Chỉ tests/ đặt hàm này để thay cổng serial bằng ESP32 giả. Khi chạy thật
    # luôn là None và dùng SerialBackend: chưa cắm ESP32 thì báo offline, tự thử
    # kết nối lại, tuyệt đối không giả vờ đã mở khoá.
    backend_factory = None

    def _make_backend(self) -> _BaseBackend:
        if ESP32Service.backend_factory is not None:
            return ESP32Service.backend_factory()
        return SerialBackend(port=os.environ.get("ESP32_PORT"))

    # ------------- kết nối -------------
    def _try_open(self, first: bool = False) -> bool:
        """Mở (lại) backend. Không ném lỗi; thất bại thì hẹn thử lại."""
        try:
            self._backend.open()
        except Exception as e:
            message = f"Không mở được cổng ESP32 ({self._backend.describe()}): {e}"
            if first or message != self._last_error:
                print(f"[ESP32Service] {message}")
            self._last_error = message
            self._link_broken = True
            self._next_reconnect_at = time.time() + RECONNECT_INTERVAL
            return False
        self._link_broken = False
        self._last_error = None
        # Chỉ tính online khi có PONG MỚI sau lần nối lại: PONG cũ (trước lúc rớt)
        # chưa quá OFFLINE_THRESHOLD thì trạng thái cửa/đèn đang giữ có thể đã sai
        # (9/12/2026: ESP32 tắt đèn lúc USB rớt, Pi vẫn tưởng đèn sáng).
        self._last_pong_at = 0.0
        self._rx_buffer.clear()
        # Giữ _doors/_doors_synced: cửa là trạng thái vật lý, nên PONG đầu tiên
        # sau khi nối lại được so với trạng thái cũ và phát sự kiện bù nếu cửa
        # đã đổi lúc mất kết nối (8/12/2026: relay ngắt khoá làm USB rớt ~2 s,
        # người dùng mở cửa đúng lúc đó thì sự kiện cửa mở bị mất).
        with self._state_lock:
            self._pending_opens.clear()
        if not first:
            print(f"[ESP32Service] Đã kết nối lại ({self._backend.describe()}).")
        return True

    def _mark_broken(self, where: str, error: Exception):
        if not self._link_broken:
            print(f"[ESP32Service] Mất kết nối khi {where}: {error}")
        self._last_error = f"Mất kết nối khi {where}: {error}"
        self._link_broken = True
        self._next_reconnect_at = time.time() + RECONNECT_INTERVAL
        try:
            self._backend.close()
        except Exception:
            pass

    def _write(self, data: bytes) -> bool:
        if self._backend is None or self._link_broken or not self._backend.is_open:
            return False
        try:
            with self._write_lock:
                self._backend.write(data)
            return True
        except Exception as e:
            self._mark_broken("gửi lệnh", e)
            return False

    # ------------- threads -------------
    def _tx_loop(self):
        """Gửi PING định kỳ."""
        while self._running:
            self._write(proto.make_ping())
            time.sleep(HEARTBEAT_INTERVAL)

    def _rx_loop(self):
        """Đọc byte, parse frame, xử lý; tự kết nối lại khi mất cổng."""
        was_online = False
        while self._running:
            if self._link_broken or not self._backend.is_open:
                if time.time() >= self._next_reconnect_at:
                    self._try_open()
                chunk = b""
            else:
                try:
                    chunk = self._backend.read(256)
                except Exception as e:
                    self._mark_broken("đọc dữ liệu", e)
                    chunk = b""
            if chunk:
                self._note_boot_banner(chunk)
                self._rx_buffer.extend(chunk)
                self._drain_frames()

            # Kiểm tra trạng thái online/offline transition
            now_online = self.is_online()
            if now_online and not was_online:
                self._publish_esp32_event(Esp32Event.ESP32_ONLINE, {})
            elif not now_online and was_online:
                self._publish_esp32_event(Esp32Event.ESP32_OFFLINE, {})
            was_online = now_online

            time.sleep(RX_READ_INTERVAL)

    BOOT_MARKER = b"rst:0x"         # dòng đầu log ROM mỗi lần ESP32 khởi động
    BOOT_LOOP_MSG = ("ESP32 đang khởi động lại liên tục: firmware nạp sai cài đặt. "
                     "Nạp lại với Board ESP32 Dev Module, Flash Size 4MB, PSRAM Disabled.")

    def _note_boot_banner(self, chunk: bytes):
        """Board nạp sai cài đặt (vd PSRAM bật trên WROOM-32) sẽ khởi động lại
        vài lần mỗi giây; Pi chỉ thấy rác + log ROM, không có PONG. Đếm số lần
        khởi động để trang Trạng thái nói rõ nguyên nhân thay vì chỉ "offline"."""
        data = self._boot_tail + chunk
        hits = data.count(self.BOOT_MARKER)
        self._boot_tail = data[-(len(self.BOOT_MARKER) - 1):]
        if not hits:
            return
        now = time.time()
        self._boot_times = [t for t in self._boot_times if now - t < 10] + [now] * hits
        if len(self._boot_times) >= 3 and not self.is_online():
            if self._last_error != self.BOOT_LOOP_MSG:
                print(f"[ESP32Service] {self.BOOT_LOOP_MSG}")
            self._last_error = self.BOOT_LOOP_MSG

    def _drain_frames(self):
        """Parse hết frame còn lại trong buffer."""
        while True:
            try:
                frame, consumed = proto.try_parse_one(bytes(self._rx_buffer))
            except FrameError as e:
                # Skip 1 byte start rồi thử lại
                print(f"[ESP32Service] Frame lỗi ({e}), skip 1 byte.")
                del self._rx_buffer[:1]
                continue
            if frame is None:
                # Chưa đủ data cho 1 frame → giữ lại phần còn lại
                del self._rx_buffer[:consumed]
                return
            del self._rx_buffer[:consumed]
            self._handle_frame(frame)

    def _apply_status(self, payload: bytes):
        """Cập nhật cửa/đèn từ PONG hoặc STATUS.

        PONG đầu tiên sau khi kết nối chỉ dùng để lấy trạng thái ban đầu. Từ
        đó về sau, nếu trạng thái trong PONG khác trạng thái đang biết (frame
        DOOR_EVENT bị mất) thì phát sự kiện bù để các service khác không bị
        lệch với cửa thật.
        """
        if not payload:
            return
        new_doors = proto.parse_reed_bitfield(payload)
        light = proto.parse_light_flag(payload)
        changed = []
        light_changed = False
        with self._state_lock:
            if self._doors_synced:
                for slot, is_open in new_doors.items():
                    if self._doors.get(slot) != is_open:
                        changed.append((slot, is_open))
            self._doors.update(new_doors)
            self._doors_synced = True
            if light is not None and light != self._light_on:
                light_changed = self._light_on is not None
                self._light_on = light
        for slot, is_open in changed:
            evt = Esp32Event.DOOR_OPENED if is_open else Esp32Event.DOOR_CLOSED
            self._publish_esp32_event(evt, {"slot_number": slot, "recovered": True})
        if light_changed:
            self._publish_esp32_event(Esp32Event.LIGHT_CHANGED, {"on": light})

    def _take_pending_open(self, slot: int) -> bool:
        """Có lệnh mở đang chờ phản hồi cho ngăn này không (và xoá nó đi)."""
        with self._state_lock:
            sent_at = self._pending_opens.pop(slot, None)
        return sent_at is not None and time.time() - sent_at <= PENDING_OPEN_TTL

    def _handle_frame(self, frame: Frame):
        if frame.cmd == Command.PONG:
            # Cập nhật cửa trước khi báo online, để ai thấy online là đọc được
            # trạng thái cửa mới.
            self._apply_status(frame.payload)
            self._last_pong_at = time.time()
        elif frame.cmd == Command.STATUS:
            self._apply_status(frame.payload)
        elif frame.cmd == Command.DOOR_EVENT:
            slot = frame.slot_id
            is_open = bool(frame.payload and frame.payload[0])
            with self._state_lock:
                if self._doors.get(slot) == is_open and self._doors_synced:
                    return
                self._doors[slot] = is_open
            evt = Esp32Event.DOOR_OPENED if is_open else Esp32Event.DOOR_CLOSED
            self._publish_esp32_event(evt, {"slot_number": slot})
        elif frame.cmd == Command.ACK:
            cmd = proto.acked_command(frame.payload)
            # Firmware cũ gửi ACK rỗng: coi là ACK mở nếu đang chờ ngăn đó.
            if cmd == Command.OPEN_SLOT or (
                    cmd is None and self._take_pending_open(frame.slot_id)):
                with self._state_lock:
                    self._pending_opens.pop(frame.slot_id, None)
                self._publish_esp32_event(
                    Esp32Event.SLOT_OPEN_ACK, {"slot_number": frame.slot_id}
                )
        elif frame.cmd == Command.NAK:
            err_name, cmd = proto.parse_nak(frame.payload)
            if cmd == Command.SET_LIGHT:
                print(f"[ESP32Service] ESP32 từ chối lệnh đèn: {err_name}")
                self._publish_esp32_event(Esp32Event.LIGHT_NAK, {"error": err_name})
            elif cmd == Command.OPEN_SLOT or (
                    cmd is None and self._take_pending_open(frame.slot_id)):
                with self._state_lock:
                    self._pending_opens.pop(frame.slot_id, None)
                self._publish_esp32_event(
                    Esp32Event.SLOT_OPEN_NAK,
                    {"slot_number": frame.slot_id, "error": err_name},
                )
            else:
                print(f"[ESP32Service] NAK ngăn {frame.slot_id}: {err_name} "
                      f"(lệnh {cmd.name if cmd else 'không rõ'})")
        elif frame.cmd == Command.LIGHT_STATE:
            on = bool(frame.payload and frame.payload[0])
            with self._state_lock:
                self._light_on = on
            self._publish_esp32_event(Esp32Event.LIGHT_CHANGED, {"on": on})
        elif frame.cmd == Command.WATCHDOG_TRIP:
            self._watchdog_trips += 1
            print("[ESP32Service] ESP32 báo watchdog tripped — đã đóng hết solenoid.")
            self._publish_esp32_event(Esp32Event.WATCHDOG_TRIP, {})

    def _publish_esp32_event(self, event_type: str, data: dict):
        """Publish qua EventBus. Import lazy để tránh vòng import."""
        try:
            from app.services.event_service import EventBus, Event
            EventBus().publish(Event(event_type, data))
        except Exception as e:
            print(f"[ESP32Service] Lỗi publish event {event_type}: {e}")
