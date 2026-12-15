from app.services import esp32_protocol as proto
from app.services.esp32_protocol import Command, ErrorCode, Frame, FrameError

import pytest


def test_encode_decode_roundtrip():
    frame = Frame(Command.DOOR_EVENT, 2, b"\x01")
    assert proto.decode(proto.encode(frame)) == frame


def test_crc_matches_firmware_vector():
    # PING: AA 20 00 00 + CRC8(poly 0x07) của [20 00 00]
    assert proto.make_ping() == bytes([0xAA, 0x20, 0x00, 0x00, proto.crc8([0x20, 0, 0])])


def test_bad_crc_is_rejected():
    data = bytearray(proto.make_open(1))
    data[-1] ^= 0xFF
    with pytest.raises(FrameError):
        proto.decode(bytes(data))


def test_try_parse_one_resyncs_and_waits_for_more():
    stream = b"\x00\x13" + proto.make_open(3)
    frame, used = proto.try_parse_one(stream)
    assert frame.cmd == Command.OPEN_SLOT and frame.slot_id == 3
    assert used == len(stream)
    partial, used = proto.try_parse_one(stream[:4])
    assert partial is None and used == 2


def test_set_light_frames():
    on = proto.decode(proto.make_set_light(True))
    off = proto.decode(proto.make_set_light(False))
    assert (on.cmd, on.slot_id, on.payload) == (Command.SET_LIGHT, 1, b"\x01")
    assert off.payload == b"\x00"


def test_ack_and_nak_command_echo():
    assert proto.acked_command(bytes([Command.OPEN_SLOT])) == Command.OPEN_SLOT
    assert proto.acked_command(b"") is None          # firmware cũ
    assert proto.parse_nak(bytes([ErrorCode.WATCHDOG_TRIPPED, Command.SET_LIGHT])) == (
        "WATCHDOG_TRIPPED", Command.SET_LIGHT)
    assert proto.parse_nak(bytes([ErrorCode.INVALID_SLOT])) == ("INVALID_SLOT", None)
    assert proto.parse_nak(bytes([99]))[0] == "UNKNOWN_99"


def test_status_payload_helpers():
    assert proto.parse_reed_bitfield(b"\x05") == {1: True, 2: False, 3: True}
    assert proto.build_reed_bitfield({1: True, 3: True}) == b"\x05"
    assert proto.parse_light_flag(b"\x00\x01") is True
    assert proto.parse_light_flag(b"\x00\x00") is False
    assert proto.parse_light_flag(b"\x00") is None  # firmware cũ không báo đèn
