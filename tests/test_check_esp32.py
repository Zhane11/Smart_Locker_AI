"""Check diagnostic safety and protocol without Flask, USB or relay hardware."""
import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "usb_checker", Path(__file__).resolve().parents[1] / "scripts" / "hardware" / "check_esp32.py")
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


class Clock:
    now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class Device:
    def __init__(self, clock, silent=False, corrupt_first=False, v1=False):
        self.clock = clock
        self.silent = silent
        self.v1 = v1
        self.corrupt_first = corrupt_first
        self.proto = checker.load_protocol()
        self.rx = bytearray()
        self.sent = []
        self.port = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def open(self):
        pass

    def reset_input_buffer(self):
        self.rx.clear()

    def write(self, data):
        proto = self.proto
        frame = proto.decode(data)
        self.sent.append(frame)
        if self.silent:
            return
        if frame.cmd == proto.Command.PING:
            reply = proto.encode(proto.Frame(proto.Command.PONG, 0, b"\x05"))
            if self.corrupt_first:
                self.rx.extend(reply[:-1] + bytes([reply[-1] ^ 1]))
                self.corrupt_first = False
            self.rx.extend(reply)
        elif frame.cmd == proto.Command.GET_STATUS:
            self.rx.extend(proto.encode(proto.Frame(proto.Command.STATUS, 0, b"\x05")))
        elif frame.cmd == proto.Command.OPEN_SLOT:
            self.rx.extend(proto.encode(proto.Frame(proto.Command.ACK, frame.slot_id, b"")))
        elif frame.cmd == proto.Command.SET_LIGHT:
            if self.v1:   # firmware v1 rejects any command that carries a payload
                self.rx.extend(proto.encode(proto.Frame(proto.Command.NAK, 1, b"\x05")))
                return
            self.rx.extend(proto.encode(proto.Frame(proto.Command.LIGHT_STATE, 1, frame.payload)))
            self.rx.extend(proto.encode(proto.Frame(
                proto.Command.ACK, 1, bytes([proto.Command.SET_LIGHT]))))

    def read(self, _):
        self.clock.sleep(0.05)
        # Deliberately split frames across serial reads.
        data = bytes(self.rx[:2])
        del self.rx[:2]
        return data


class CheckTests(unittest.TestCase):
    def run_check(self, extra=(), **device_options):
        clock = Clock()
        device = Device(clock, **device_options)
        serial = types.SimpleNamespace(Serial=lambda **_: device, SerialException=OSError)
        output = io.StringIO()
        with patch.dict(sys.modules, {"serial": serial}), \
             patch.object(sys, "argv", ["check_esp32.py", "--port", "fake", "--seconds", "5", *extra]), \
             patch.object(checker.time, "monotonic", clock.monotonic), \
             patch.object(checker.time, "sleep", clock.sleep), \
             contextlib.redirect_stdout(output):
            result = checker.main()
        return result, device, output.getvalue()

    def test_default_never_sends_actuator_commands(self):
        result, device, output = self.run_check()
        self.assertEqual(result, 0, output)
        self.assertTrue(device.sent)
        self.assertTrue(all(frame.cmd in (device.proto.Command.PING,
                                         device.proto.Command.GET_STATUS)
                            for frame in device.sent))

    def test_explicit_open_is_sent_exactly_once(self):
        result, device, output = self.run_check(("--open-slot", "2"))
        self.assertEqual(result, 0, output)
        opens = [frame for frame in device.sent if frame.cmd == device.proto.Command.OPEN_SLOT]
        self.assertEqual([frame.slot_id for frame in opens], [2])
        self.assertIn("ACK slot 2", output)

    def test_offline_device_fails_without_open(self):
        result, device, output = self.run_check(("--open-slot", "1"), silent=True)
        self.assertEqual(result, 1, output)
        self.assertTrue(all(frame.cmd == device.proto.Command.PING for frame in device.sent))
        self.assertIn("no binary PONG", output)

    def test_light_turns_on_then_off(self):
        result, device, output = self.run_check(("--light", "1"))
        self.assertEqual(result, 0, output)
        lights = [frame.payload for frame in device.sent
                  if frame.cmd == device.proto.Command.SET_LIGHT]
        self.assertEqual(lights, [b"\x01", b"\x00"])
        self.assertIn("LIGHT_STATE: ON", output)
        self.assertIn("LIGHT_STATE: OFF", output)

    def test_light_on_v1_firmware_fails_with_hint(self):
        result, _, output = self.run_check(("--light", "1"), v1=True)
        self.assertEqual(result, 1, output)
        self.assertIn("flash the current locker_controller.ino", output)

    def test_corrupt_then_fragmented_valid_frame_resynchronizes(self):
        result, _, output = self.run_check(corrupt_first=True)
        self.assertEqual(result, 0, output)
        self.assertIn("1=OPEN, 2=CLOSED, 3=OPEN", output)


if __name__ == "__main__":
    unittest.main()
