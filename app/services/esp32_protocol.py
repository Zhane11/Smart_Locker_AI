"""
ESP32 <-> Pi 5 serial protocol.

Module thuần dữ liệu, không có I/O — dễ unit test độc lập.

Frame format (little-endian byte stream):

    +------+------+---------+--------------+---------+------+
    | 0xAA | CMD  | SLOT_ID | PAYLOAD_LEN  | PAYLOAD | CRC8 |
    +------+------+---------+--------------+---------+------+
      1B    1B      1B         1B          0..255B    1B

- Start byte cố định 0xAA giúp resync khi bị mất đồng bộ.
- CMD: xem class Command bên dưới.
- SLOT_ID: 0-255. Với hệ hiện tại chỉ dùng 1-3 cho 3 ngăn thật, 0 cho lệnh
  không gắn ngăn cụ thể (PING, GET_STATUS toàn hệ thống).
- PAYLOAD_LEN: độ dài payload (0-255 byte).
- PAYLOAD: dữ liệu tuỳ CMD. Có thể trống.
- CRC8: tính trên [CMD, SLOT_ID, PAYLOAD_LEN, PAYLOAD] theo poly 0x07,
  init 0x00. Không tính start byte để đơn giản.

Baud rate mặc định: 115200. ESP32 và Pi cần thống nhất.

Handshake / heartbeat:
- Pi gửi PING mỗi 1s → ESP32 phản hồi PONG kèm payload = 1 byte bit-field
  trạng thái reed switch (bit0=slot1, bit1=slot2, bit2=slot3, 1 = cửa mở).
- Nếu ESP32 không nhận được PING quá 5s → fail-safe, đóng hết solenoid.
- Nếu Pi không nhận được PONG quá 3s → coi như ESP32 offline, publish
  event ESP32_OFFLINE và không cho phép mở khoá qua giao diện.

Firmware v2 (11/2026):
- SET_LIGHT (slot 1, payload 1 byte: 1 = bật, 0 = tắt) điều khiển đèn khay
  ngăn 1. ESP32 tự tắt đèn sau 60s và khi watchdog kích hoạt.
- LIGHT_STATE (ESP32 → Pi) báo mỗi lần đèn đổi trạng thái.
- ACK kèm payload [cmd], NAK kèm payload [mã lỗi, cmd] để Pi biết phản hồi
  thuộc lệnh nào. Firmware cũ gửi ACK rỗng và NAK 1 byte, vẫn đọc được.
- PONG / STATUS kèm byte thứ hai là cờ (bit0 = đèn đang bật).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable

# Hằng số protocol
START_BYTE = 0xAA
MIN_FRAME_LEN = 5  # START + CMD + SLOT + LEN + CRC (payload có thể trống)
MAX_PAYLOAD_LEN = 255


class Command(IntEnum):
    """Mã lệnh trong protocol. Giá trị byte cố định — không đổi bừa."""

    # Pi -> ESP32
    OPEN_SLOT = 0x10        # Mở solenoid ngăn SLOT_ID trong 1 giây rồi tự đóng
    CLOSE_SLOT = 0x11       # Ép đóng solenoid ngay lập tức (dùng cho debug)
    SET_LIGHT = 0x12        # Bật/tắt đèn khay ngăn 1, payload 1 byte (1/0)
    PING = 0x20             # Heartbeat 1Hz
    GET_STATUS = 0x30       # Yêu cầu trạng thái đầy đủ (reed, mã lỗi)

    # ESP32 -> Pi
    ACK = 0x40              # Xác nhận đã thực thi lệnh
    NAK = 0x41              # Từ chối lệnh (payload = mã lỗi 1 byte)
    PONG = 0x21             # Trả lời PING, payload = bit-field reed
    STATUS = 0x31           # Trả lời GET_STATUS, xem class StatusPayload
    DOOR_EVENT = 0x50       # Sự kiện cửa mở/đóng, payload = 1 byte (1=mở, 0=đóng)
    WATCHDOG_TRIP = 0x51    # ESP32 báo đã kích hoạt watchdog, đóng hết solenoid
    LIGHT_STATE = 0x52      # Đèn khay đổi trạng thái, payload 1 byte (1=bật)


class ErrorCode(IntEnum):
    """Payload cho NAK."""

    OK = 0x00
    UNKNOWN_CMD = 0x01
    INVALID_SLOT = 0x02
    CRC_MISMATCH = 0x03
    WATCHDOG_TRIPPED = 0x04
    HARDWARE_ERROR = 0x05
    BAD_PAYLOAD = 0x06
    # Firmware v2.1: khoá bị kích quá nhiều lần trong 60 giây, phải chờ nguội
    THERMAL_LIMIT = 0x07


class FrameError(Exception):
    """Frame không hợp lệ (start byte sai, CRC sai, quá ngắn...)."""


@dataclass(frozen=True)
class Frame:
    """Frame đã giải mã. Dùng làm cả input lẫn output cho encoder/decoder."""

    cmd: Command
    slot_id: int
    payload: bytes

    def __post_init__(self):
        if not 0 <= self.slot_id <= 255:
            raise ValueError(f"slot_id ngoài range: {self.slot_id}")
        if len(self.payload) > MAX_PAYLOAD_LEN:
            raise ValueError(f"payload quá dài: {len(self.payload)}")


# ------------------------------------------------------------------
# CRC-8 (poly 0x07, init 0x00) — chuẩn "CRC-8/CCITT-like" đơn giản.
# Dùng bảng tra để nhanh, giống cách ESP32 sẽ làm bên firmware.
# ------------------------------------------------------------------
def _build_crc8_table(poly: int = 0x07) -> tuple[int, ...]:
    table = []
    for byte in range(256):
        crc = byte
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ poly) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
        table.append(crc)
    return tuple(table)


_CRC8_TABLE = _build_crc8_table()


def crc8(data: Iterable[int]) -> int:
    """Tính CRC-8 của chuỗi byte. Init 0x00, poly 0x07."""
    crc = 0
    for b in data:
        crc = _CRC8_TABLE[(crc ^ b) & 0xFF]
    return crc


# ------------------------------------------------------------------
# Encode / decode
# ------------------------------------------------------------------
def encode(frame: Frame) -> bytes:
    """Chuyển Frame thành chuỗi byte theo protocol."""
    body = bytes([int(frame.cmd), frame.slot_id, len(frame.payload)]) + frame.payload
    return bytes([START_BYTE]) + body + bytes([crc8(body)])


def decode(data: bytes) -> Frame:
    """
    Giải mã 1 frame nguyên vẹn từ byte stream.

    Không xử lý resync — caller phải tự tách frame trước bằng find_frame_start.
    Ném FrameError nếu frame sai.
    """
    if len(data) < MIN_FRAME_LEN:
        raise FrameError(f"Frame quá ngắn: {len(data)} < {MIN_FRAME_LEN}")
    if data[0] != START_BYTE:
        raise FrameError(f"Start byte sai: 0x{data[0]:02X}")

    cmd_raw, slot_id, payload_len = data[1], data[2], data[3]
    # Tổng: START(1) + CMD(1) + SLOT(1) + LEN(1) + PAYLOAD(payload_len) + CRC(1)
    expected_total = 5 + payload_len
    if len(data) < expected_total:
        raise FrameError(
            f"Frame thiếu byte: có {len(data)}, cần {expected_total}"
        )

    payload = data[4:4 + payload_len]
    received_crc = data[4 + payload_len]
    body = data[1:4 + payload_len]
    computed_crc = crc8(body)
    if received_crc != computed_crc:
        raise FrameError(
            f"CRC sai: nhận 0x{received_crc:02X}, tính được 0x{computed_crc:02X}"
        )

    try:
        cmd = Command(cmd_raw)
    except ValueError:
        raise FrameError(f"Command không hợp lệ: 0x{cmd_raw:02X}")

    return Frame(cmd=cmd, slot_id=slot_id, payload=bytes(payload))


def find_frame_start(buffer: bytes, start: int = 0) -> int:
    """
    Tìm vị trí byte START_BYTE tiếp theo trong buffer.
    Trả -1 nếu không tìm thấy. Dùng để resync khi stream bị lệch.
    """
    try:
        return buffer.index(START_BYTE, start)
    except ValueError:
        return -1


def try_parse_one(buffer: bytes) -> tuple[Frame | None, int]:
    """
    Cố gắng parse 1 frame từ đầu buffer.

    Trả về (frame, bytes_consumed):
    - (Frame, n): parse thành công, đã tiêu thụ n byte đầu buffer.
    - (None, n): chưa đủ data cho 1 frame hoàn chỉnh; caller giữ nguyên
      buffer, chờ nhận thêm. n là số byte đã bỏ qua ở đầu (khi resync).
    - Ném FrameError nếu CRC sai trên 1 frame đã đủ độ dài — caller nên
      bỏ start byte đầu tiên và thử parse lại từ start byte kế tiếp.
    """
    if not buffer:
        return None, 0

    # Resync: bỏ mọi byte trước START_BYTE đầu tiên
    start_idx = find_frame_start(buffer)
    if start_idx == -1:
        return None, len(buffer)  # tiêu thụ hết vì không có start byte nào
    consumed_prefix = start_idx

    remaining = buffer[start_idx:]
    if len(remaining) < 4:  # chưa đủ header
        return None, consumed_prefix

    payload_len = remaining[3]
    total_needed = 1 + 3 + payload_len + 1  # start + cmd/slot/len + payload + crc
    if len(remaining) < total_needed:
        return None, consumed_prefix

    frame_bytes = remaining[:total_needed]
    frame = decode(frame_bytes)
    return frame, consumed_prefix + total_needed


# ------------------------------------------------------------------
# Helpers cho payload có cấu trúc
# ------------------------------------------------------------------
def parse_reed_bitfield(payload: bytes) -> dict[int, bool]:
    """
    Payload PONG / STATUS: 1 byte bit-field.
    bit i = 1 → cửa ngăn (i+1) đang mở.
    Trả dict {slot_number: is_open}.
    """
    if not payload:
        return {}
    byte = payload[0]
    return {i + 1: bool(byte & (1 << i)) for i in range(3)}


def build_reed_bitfield(states: dict[int, bool]) -> bytes:
    """Ngược lại của parse_reed_bitfield. Dùng khi mock ESP32."""
    byte = 0
    for slot, is_open in states.items():
        if 1 <= slot <= 3 and is_open:
            byte |= 1 << (slot - 1)
    return bytes([byte])


def parse_light_flag(payload: bytes) -> bool | None:
    """Byte thứ hai của PONG / STATUS: bit0 = đèn khay đang bật.

    Trả None nếu firmware cũ không gửi byte này (không biết trạng thái đèn).
    """
    if len(payload) < 2:
        return None
    return bool(payload[1] & 0x01)


def acked_command(payload: bytes) -> Command | None:
    """Lệnh mà một ACK xác nhận. None nếu firmware cũ (ACK không payload)."""
    if not payload:
        return None
    try:
        return Command(payload[0])
    except ValueError:
        return None


def parse_nak(payload: bytes) -> tuple[str, Command | None]:
    """Payload NAK → (tên mã lỗi, lệnh bị từ chối hoặc None nếu không rõ)."""
    code = payload[0] if payload else 0
    try:
        name = ErrorCode(code).name
    except ValueError:
        name = f"UNKNOWN_{code}"
    cmd = None
    if len(payload) >= 2:
        try:
            cmd = Command(payload[1])
        except ValueError:
            cmd = None
    return name, cmd


# ------------------------------------------------------------------
# Factory helpers — code phía Pi ít gọi tay
# ------------------------------------------------------------------
def make_open(slot_id: int) -> bytes:
    return encode(Frame(Command.OPEN_SLOT, slot_id, b""))


def make_close(slot_id: int) -> bytes:
    return encode(Frame(Command.CLOSE_SLOT, slot_id, b""))


def make_set_light(on: bool, slot_id: int = 1) -> bytes:
    return encode(Frame(Command.SET_LIGHT, slot_id, bytes([1 if on else 0])))


def make_ping() -> bytes:
    return encode(Frame(Command.PING, 0, b""))


def make_get_status() -> bytes:
    return encode(Frame(Command.GET_STATUS, 0, b""))
