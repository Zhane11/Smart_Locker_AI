"""Standalone USB check; default mode never sends OPEN_SLOT or CLOSE_SLOT.

Loads the project's actual protocol without importing Flask or starting workers.

    check_esp32.py                 heartbeat + status only, no outputs driven
    check_esp32.py --open-slot 1   pulse ONE lock relay for 1 second
    check_esp32.py --light 3       tray light on for 3 seconds (firmware v2)
"""
from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import sys
import time


def load_protocol():
    path = Path(__file__).resolve().parents[2] / "app/services/esp32_protocol.py"
    spec = importlib.util.spec_from_file_location("locker_usb_protocol", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # Required by dataclasses.
    spec.loader.exec_module(module)
    return module


def default_port():
    for path in ("/dev/locker_esp32", "/dev/serial/by-id"):
        if path.endswith("by-id"):
            if Path(path).is_dir():
                matches = sorted(Path(path).glob("*CP2102*"))
                if len(matches) == 1:
                    return str(matches[0])
        elif os.path.exists(path):
            return path
    return "/dev/ttyUSB0"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=default_port())
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--open-slot", type=int, choices=(1, 2, 3),
                        help="Explicitly pulse ONE real relay for 1 second.")
    parser.add_argument("--light", type=float, metavar="SECONDS",
                        help="Turn the slot 1 tray light on for this long, then off "
                             "(needs firmware v2 with SET_LIGHT).")
    args = parser.parse_args()
    if args.light is not None and not 0.5 <= args.light <= 30:
        parser.error("--light must be between 0.5 and 30 seconds")
    if args.seconds < 5:
        parser.error("--seconds must be at least 5")
    try:
        import serial
    except ImportError:
        parser.exit(1, "Missing pyserial. Run with the project's venv Python.\n")
    proto = load_protocol()
    buffer = bytearray()
    pong_count = 0
    status_seen = False
    open_sent = False
    open_ack = False
    light_on_at = None        # when SET_LIGHT(on) was sent
    light_off_sent = False
    light_states = []         # LIGHT_STATE values reported by the ESP32
    try:
        # Set control lines BEFORE opening to reduce CP2102 reset side effects.
        with serial.Serial(port=None, baudrate=115200, timeout=0.05,
                           write_timeout=1) as device:
            device.dtr = False
            device.rts = False
            if os.name == "posix":
                device.exclusive = True
            device.port = args.port
            device.open()
            print(f"Port: {args.port}, 115200 8N1. Waiting for ESP32 boot...", flush=True)
            time.sleep(2)
            device.reset_input_buffer()
            mode = []
            if args.open_slot:
                mode.append(f"PULSE slot {args.open_slot}")
            if args.light is not None:
                mode.append(f"LIGHT on for {args.light:g} s")
            print("Mode: " + (", ".join(mode) if mode
                              else "heartbeat/status only; no relay commands"), flush=True)
            start = last_pong = time.monotonic()
            next_ping = start
            while time.monotonic() - start < args.seconds:
                now = time.monotonic()
                if now >= next_ping:
                    device.write(proto.make_ping())
                    next_ping = now + 1
                if (light_on_at is not None and not light_off_sent
                        and now - light_on_at >= args.light):
                    device.write(proto.make_set_light(False))
                    light_off_sent = True
                buffer.extend(device.read(256))
                while buffer:
                    try:
                        frame, consumed = proto.try_parse_one(bytes(buffer))
                    except proto.FrameError:
                        del buffer[:1]  # Boot noise or corrupt frame: resync.
                        continue
                    del buffer[:consumed]
                    if frame is None:
                        break
                    if frame.cmd == proto.Command.PONG:
                        pong_count += 1
                        last_pong = time.monotonic()
                        doors = proto.parse_reed_bitfield(frame.payload)
                        states = ", ".join(f"{slot}={'OPEN' if opened else 'CLOSED'}"
                                           for slot, opened in doors.items())
                        light = proto.parse_light_flag(frame.payload)
                        if light is not None:
                            states += f", light={'ON' if light else 'OFF'}"
                        print(f"PONG #{pong_count}: {states}", flush=True)
                        if pong_count == 1:
                            device.write(proto.make_get_status())
                            if args.open_slot:
                                device.write(proto.make_open(args.open_slot))
                                open_sent = True
                            if args.light is not None:
                                device.write(proto.make_set_light(True))
                                light_on_at = time.monotonic()
                    elif frame.cmd == proto.Command.STATUS:
                        # 1 byte = firmware v1, 2 bytes = v2 (adds the light flag)
                        status_seen = len(frame.payload) in (1, 2)
                        print(f"STATUS: {proto.parse_reed_bitfield(frame.payload)}", flush=True)
                    elif frame.cmd == proto.Command.ACK:
                        acked = proto.acked_command(frame.payload)
                        if (open_sent and frame.slot_id == args.open_slot
                                and acked in (None, proto.Command.OPEN_SLOT)):
                            open_ack = True
                        name = f" ({acked.name})" if acked is not None else ""
                        print(f"ACK slot {frame.slot_id}{name}", flush=True)
                    elif frame.cmd == proto.Command.LIGHT_STATE:
                        on = frame.payload == b"\x01"
                        light_states.append(on)
                        print(f"LIGHT_STATE: {'ON' if on else 'OFF'}", flush=True)
                    elif frame.cmd == proto.Command.DOOR_EVENT:
                        state = "OPEN" if frame.payload == b"\x01" else "CLOSED"
                        print(f"DOOR_EVENT slot {frame.slot_id}: {state}", flush=True)
                    elif frame.cmd == proto.Command.NAK:
                        error, rejected = proto.parse_nak(frame.payload)
                        what = f" for {rejected.name}" if rejected is not None else ""
                        print(f"FAIL: NAK slot {frame.slot_id}{what}, error={error}", flush=True)
                        if args.light is not None and rejected is None:
                            print("Hint: firmware v1 has no SET_LIGHT; flash the "
                                  "current locker_controller.ino.", flush=True)
                        return 1
                    elif frame.cmd == proto.Command.WATCHDOG_TRIP:
                        print("FAIL: ESP32 heartbeat watchdog tripped", flush=True)
                        return 1
                if time.monotonic() - last_pong > 3:
                    print("FAIL: no binary PONG for 3 seconds. Check firmware/port ownership.")
                    return 1
    except (serial.SerialException, OSError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Stopped. Any started pulse must end automatically on ESP32.")
        return 130
    if pong_count < 2 or not status_seen or (args.open_slot and not open_ack):
        print("FAIL: incomplete heartbeat/status/ACK responses")
        return 1
    if args.light is not None and light_states[:2] != [True, False]:
        print(f"FAIL: expected LIGHT_STATE ON then OFF, got {light_states}. "
              "Use --seconds longer than --light plus 3.")
        return 1
    print("PASS: binary protocol, CRC and heartbeat/status responses received.")
    if args.open_slot:
        print("ACK confirms the GPIO command, not physical relay/lock operation; verify it on the bench.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
