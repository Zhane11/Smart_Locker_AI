"""USB CDC client for the ESP32-S3 tray camera."""

import os
import struct
import time
import zlib

MAGIC = b"IMG0"
VID_MAGIC = b"VID0"
MAX_JPEG_BYTES = 4 * 1024 * 1024
ESPRESSIF_VID = 0x303A
ESPRESSIF_PID = 0x1001


class TrayCamError(RuntimeError):
    pass


def find_port():
    """Find the native USB CDC port, honoring an explicit deployment setting."""
    configured = os.environ.get("TRAY_CAMERA_PORT")
    if configured:
        return configured
    if os.path.exists("/dev/locker_cam"):
        return "/dev/locker_cam"
    try:
        from serial.tools import list_ports
    except ImportError:
        return None
    for port in list_ports.comports():
        if port.vid == ESPRESSIF_VID and port.pid == ESPRESSIF_PID:
            return port.device
    return None


class TrayCamClient:
    def __init__(self, port=None, timeout=8.0):
        self.port = port or find_port()
        if not self.port:
            raise TrayCamError(
                "Không tìm thấy ESP32-S3 camera USB (VID:PID 303a:1001)."
            )
        self.timeout = timeout
        self._serial = None
        self._pending = b""
        self.streaming = False

    def open(self):
        if self._serial and self._serial.is_open:
            return
        try:
            import serial
        except ImportError as exc:
            raise TrayCamError("Thiếu pyserial; cài pyserial>=3.5 để dùng camera USB.") from exc
        ser = serial.Serial()
        ser.port = self.port
        ser.baudrate = 115200  # USB CDC ignores baud, pyserial still requires a value.
        ser.timeout = 0.2
        ser.write_timeout = 2.0
        # KHÔNG đặt dtr/rts trước khi mở. Trên ESP32-S3 (USB-Serial-JTAG), RTS=1 trong
        # lúc DTR=0 là lệnh reset chip. Linux bật cả DTR và RTS khi mở cổng, rồi
        # pyserial hạ DTR trước, RTS sau, nên đi qua đúng trạng thái (DTR=0, RTS=1):
        # mỗi lần mở cổng là S3 khởi động lại, chưa chạy tới sketch nên lệnh CAP ghi
        # vào bị treo ("Write timeout", thấy trên Pi 27/11). Mở với mặc định (1, 1)
        # rồi hạ RTS trước, DTR sau: (1,1) → (1,0) → (0,0), không lần nào reset.
        ser.open()
        ser.rts = False
        ser.dtr = False
        self._serial = ser

    def close(self):
        if self._serial:
            if self.streaming:
                try:
                    self.stop_stream()
                except Exception:
                    pass
            try:
                # Bỏ dữ liệu chưa gửi được. Không bỏ thì Linux chờ tối đa 30 giây
                # (closing_wait) cho bộ đệm ra cạn rồi mới đóng cổng: đó là lý do
                # một lần "Write timeout" từng mất hơn 30 giây.
                try:
                    self._serial.reset_output_buffer()
                except Exception:
                    pass
                self._serial.close()
            finally:
                self._serial = None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *_exc):
        self.close()

    def _read_exact(self, length, deadline):
        data = bytearray(self._pending[:length])
        self._pending = self._pending[length:]
        while len(data) < length:
            if time.monotonic() >= deadline:
                raise TrayCamError(f"Hết giờ nhận dữ liệu ({len(data)}/{length} byte).")
            chunk = self._serial.read(length - len(data))
            if chunk:
                data.extend(chunk)
        return bytes(data)

    def _read_header(self, deadline):
        window = bytearray()
        while time.monotonic() < deadline:
            byte = self._serial.read(1)
            if not byte:
                continue
            window.extend(byte)
            if window.endswith(MAGIC):
                return
            if byte == b"\n":
                line = window.decode(errors="replace").strip()
                if line.startswith("ERR"):
                    raise TrayCamError(line)
                window.clear()
            elif len(window) > 4096:
                del window[:-len(MAGIC)]
        raise TrayCamError("Hết giờ chờ khung JPEG từ ESP32-S3.")

    def _capture_once(self):
        self.open()
        self._serial.reset_input_buffer()
        self._serial.write(b"CAP\n")
        deadline = time.monotonic() + self.timeout
        self._read_header(deadline)

        (length,) = struct.unpack("<I", self._read_exact(4, deadline))
        if not 0 < length <= MAX_JPEG_BYTES:
            raise TrayCamError(f"Kích thước JPEG không hợp lệ: {length} byte.")
        jpeg = self._read_exact(length, deadline)
        (expected_crc,) = struct.unpack("<I", self._read_exact(4, deadline))
        if zlib.crc32(jpeg) & 0xFFFFFFFF != expected_crc:
            raise TrayCamError("CRC32 sai, ảnh bị lỗi khi truyền qua USB.")
        if not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9"):
            raise TrayCamError("Khung nhận được không phải JPEG hoàn chỉnh.")
        return jpeg

    # ------------------------------------------------------------------ #
    #  Luồng xem trực tiếp (lệnh STREAM của firmware: 800x600, JPEG q20)
    # ------------------------------------------------------------------ #

    def start_stream(self, wait=3.0):
        self.open()
        self._serial.reset_input_buffer()
        self._pending = b""
        self._serial.write(b"STREAM\n")
        deadline = time.monotonic() + wait
        acc = bytearray()
        while time.monotonic() < deadline:
            chunk = self._serial.read(256)
            if not chunk:
                continue
            acc.extend(chunk)
            i = acc.find(b"STREAMING\n")
            if i != -1:
                self._pending = bytes(acc[i + len(b"STREAMING\n"):])
                self.streaming = True
                return
            if b"ERR" in acc and acc.endswith(b"\n"):
                raise TrayCamError(acc.decode(errors="replace").strip()[-80:])
            del acc[:-64]
        raise TrayCamError("Camera khay không vào chế độ xem trực tiếp (không trả STREAMING).")

    def stop_stream(self):
        if not self.streaming:
            return
        self.streaming = False
        self._serial.write(b"STOP\n")
        # bỏ phần khung đang gửi dở cho tới khi firmware báo STOPPED
        deadline = time.monotonic() + 3.0
        window = bytearray()
        while time.monotonic() < deadline:
            chunk = self._serial.read(4096)
            if chunk:
                window.extend(chunk)
                if b"STOPPED\n" in window:
                    break
                del window[:-64]
        self._pending = b""
        self._serial.reset_input_buffer()

    def read_frame(self, timeout=3.0):
        """Đọc một khung JPEG của luồng xem trực tiếp."""
        deadline = time.monotonic() + timeout
        while True:
            window = bytearray(self._read_exact(4, deadline))
            while bytes(window[-4:]) != VID_MAGIC:
                window.extend(self._read_exact(1, deadline))
                if len(window) > 2 * 1024 * 1024:
                    raise TrayCamError("Mất đồng bộ luồng video camera khay.")
            (length,) = struct.unpack("<I", self._read_exact(4, deadline))
            if not 4 <= length <= MAX_JPEG_BYTES:
                continue
            data = self._read_exact(length, deadline)
            if data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9"):
                last = data.rfind(b"\xff\xd8")   # driver đôi khi dồn nhiều ảnh, giữ ảnh cuối
                return data[last:] if last > 0 else data
            nxt = data.find(VID_MAGIC, 1)
            if nxt != -1:
                self._pending = data[nxt:] + self._pending

    def reset_camera(self, wait=6.0):
        """Bảo ESP32-S3 khởi tạo lại driver camera (lệnh RESET của firmware).

        Trả True khi nhận "OK". Firmware cũ không biết lệnh này và trả
        "ERR unknown command", khi đó trả False, không ném lỗi.
        """
        try:
            self.open()
            self._serial.reset_input_buffer()
            self._serial.write(b"RESET\n")
            deadline = time.monotonic() + wait
            line = bytearray()
            while time.monotonic() < deadline:
                byte = self._serial.read(1)
                if not byte:
                    continue
                if byte == b"\n":
                    text = line.decode(errors="replace").strip()
                    if text == "OK":
                        return True
                    if text.startswith("ERR"):
                        return False
                    line.clear()
                else:
                    line.extend(byte)
        except (TrayCamError, OSError):
            pass
        finally:
            self.close()
        return False

    # Ghi lệnh vào cổng USB bị treo: sketch trên ESP32-S3 chưa đọc USB CDC. Có thể
    # board vừa khởi động (cắm lại, reset) nên thử lại một lần sau WRITE_RETRY_DELAY
    # giây; vẫn treo thì do nạp với "USB CDC On Boot: Disabled" hoặc board đang chạy
    # sketch khác. Gửi RESET cũng là ghi nên vô ích, báo luôn cách sửa.
    WRITE_RETRY_DELAY = 3.0
    NOT_READING_MESSAGE = (
        "Camera khay không nhận lệnh (Write timeout): firmware trên ESP32-S3 không đọc "
        "cổng USB. Nạp lại firmware/tray_cam/tray_cam.ino với USB CDC On Boot: Enabled, "
        "USB Mode: Hardware CDC and JTAG, PSRAM: OPI PSRAM, cắm cổng ghi \"USB\".")

    @staticmethod
    def _is_write_timeout(exc):
        return "write timeout" in str(exc).lower()

    def capture(self, retries=1):
        last_error = None
        for attempt in range(retries + 1):
            try:
                return self._capture_once()
            except (TrayCamError, OSError) as exc:
                last_error = exc
                self.close()
                if self._is_write_timeout(exc):
                    if attempt < retries:
                        time.sleep(self.WRITE_RETRY_DELAY)
                        continue
                    raise TrayCamError(self.NOT_READING_MESSAGE) from exc
                if attempt < retries:
                    time.sleep(0.4)
        # Hết lượt thử: khởi tạo lại camera một lần rồi chụp lần cuối.
        if self.reset_camera():
            try:
                return self._capture_once()
            except (TrayCamError, OSError) as exc:
                last_error = exc
                self.close()
        raise TrayCamError(f"Chụp ảnh thất bại: {last_error}") from last_error
