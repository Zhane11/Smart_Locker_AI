"""Chạy firmware locker_controller.ino trên PC (không cần ESP32) và kiểm logic.

Biên dịch đúng file .ino bằng g++ với các header giả trong stubs/ (millis,
GPIO, Serial, esp_timer), rồi bơm frame của Pi vào và đọc những gì firmware
trả lời, dùng chính app/services/esp32_protocol.py để mã hoá/giải mã.

    python firmware/locker_controller/host_test/run.py

Cần g++ (Linux, WSL, hoặc MinGW). Bài test này kiểm logic và giao thức; nó
không thay cho việc biên dịch bằng Arduino IDE và thử trên mạch thật.
"""
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUILD = Path(tempfile.mkdtemp(prefix="locker_fw_"))

# Arduino IDE tự thêm đường dẫn tìm header hệ thống; ở đây chép .ino sang thư
# mục tạm và trỏ -I vào stubs/.
(BUILD / "locker_controller.ino").write_text(
    (HERE.parent / "locker_controller.ino").read_text(encoding="utf-8"),
    encoding="utf-8")
subprocess.run(
    ["g++", "-std=c++17", "-Wall", "-Wextra", f"-I{HERE / 'stubs'}", f"-I{BUILD}",
     "-o", str(BUILD / "sim"), str(HERE / "sim.cpp")],
    check=True)

spec = importlib.util.spec_from_file_location(
    "proto", ROOT / "app" / "services" / "esp32_protocol.py")
proto = importlib.util.module_from_spec(spec)
sys.modules["proto"] = proto
spec.loader.exec_module(proto)
C = proto.Command

def run(steps):
    """steps: list of script lines. Returns list of ('TX', [frames]) / ('PINS', dict) in order."""
    out = subprocess.run([str(BUILD / "sim")], input="\n".join(steps) + "\n", capture_output=True, text=True, check=True).stdout
    events = []
    for line in out.splitlines():
        if line.startswith("TX"):
            buf = bytes(int(x, 16) for x in line.split()[1:])
            while buf:
                frame, used = proto.try_parse_one(buf)
                assert frame is not None, line
                events.append(("TX", frame)); buf = buf[used:]
        elif line.startswith("MODES"):
            events.append(("MODES", dict(kv.split("=") for kv in line.split()[1:])))
        elif line.startswith("PINS"):
            events.append(("PINS", dict(kv.split("=") for kv in line.split()[1:])))
    return events

def hexs(b): return "rx " + b.hex()
def frames(ev, cmd=None): return [f for k, f in ev if k == "TX" and (cmd is None or f.cmd == cmd)]
def pins(ev): return [p for k, p in ev if k == "PINS"]
ok = 0
def check(cond, msg):
    global ok
    assert cond, msg
    ok += 1

ping, st = hexs(proto.make_ping()), hexs(proto.make_get_status())

# 1. Boot: all outputs released (HIGH = relay off), no frames without a request
ev = run(["pins"])
check(all(p == {"t": "1000", "r25": "1", "r26": "1", "r27": "1", "light": "1"} for p in pins(ev)), "boot pins")

# 2. PING -> PONG [reed, flags]
ev = run([ping])
f = frames(ev, C.PONG)
check(len(f) == 1 and f[0].payload == b"\x00\x00", f"pong {f}")

# 3. Light needs a heartbeat
ev = run([hexs(proto.make_set_light(True)), "pins"])
f = frames(ev, C.NAK)
check(len(f) == 1 and proto.parse_nak(f[0].payload) == ("WATCHDOG_TRIPPED", C.SET_LIGHT), f"light w/o ping {f}")
check(pins(ev)[-1]["light"] == "1", "light stays off")

# 4. Light on -> LIGHT_STATE 1 + ACK[SET_LIGHT], pin LOW; PONG flag set; off again
ev = run([ping, hexs(proto.make_set_light(True)), "pins", ping, hexs(proto.make_set_light(False)), "pins", ping])
ls = frames(ev, C.LIGHT_STATE); acks = frames(ev, C.ACK); pongs = frames(ev, C.PONG)
check([x.payload for x in ls] == [b"\x01", b"\x00"] and all(x.slot_id == 1 for x in ls), f"light state {ls}")
check([proto.acked_command(a.payload) for a in acks] == [C.SET_LIGHT, C.SET_LIGHT], f"light acks {acks}")
check([p["light"] for p in pins(ev)][1:] == ["0", "1"], f"light pin {pins(ev)}")
check([p.payload for p in pongs] == [b"\x00\x00", b"\x00\x01", b"\x00\x00"], f"pong flags {pongs}")

# 5. Repeating "on" does not spam LIGHT_STATE; bad slot / bad payload rejected
bad_slot = hexs(proto.encode(proto.Frame(C.SET_LIGHT, 2, b"\x01")))
bad_len = hexs(proto.encode(proto.Frame(C.SET_LIGHT, 1, b"")))
bad_val = hexs(proto.encode(proto.Frame(C.SET_LIGHT, 1, b"\x07")))
ev = run([ping, hexs(proto.make_set_light(True)), hexs(proto.make_set_light(True)), bad_slot, bad_len, bad_val])
check(len(frames(ev, C.LIGHT_STATE)) == 1, "no duplicate light state")
check([proto.parse_nak(n.payload) for n in frames(ev, C.NAK)] == [("INVALID_SLOT", C.SET_LIGHT), ("BAD_PAYLOAD", C.SET_LIGHT), ("BAD_PAYLOAD", C.SET_LIGHT)], f"light naks {frames(ev, C.NAK)}")

# 6. Light auto-off after 60 s even with heartbeat alive
steps = [ping, hexs(proto.make_set_light(True))]
for _ in range(61): steps += ["t 1000", ping]
steps += ["pins"]
ev = run(steps)
check([x.payload for x in frames(ev, C.LIGHT_STATE)] == [b"\x01", b"\x00"], "light auto off")
check(pins(ev)[-1]["light"] == "1", "light pin released after 60s")

# 7. Watchdog (5 s without PING) turns the light off and reports
ev = run([ping, hexs(proto.make_set_light(True)), "t 5200", "pins"])
check(len(frames(ev, C.WATCHDOG_TRIP)) == 1, "watchdog frame")
check([x.payload for x in frames(ev, C.LIGHT_STATE)] == [b"\x01", b"\x00"], "watchdog light off")
check(pins(ev)[-1]["light"] == "1", "watchdog light pin")

# 8. OPEN_SLOT: ACK[OPEN_SLOT], relay energized ~5 s (v2.5) then released; light untouched
ev = run([ping, hexs(proto.make_set_light(True)), hexs(proto.make_open(2)), "t 5", "pins",
          "t 2000", ping, "t 2000", ping, "pins", "t 1100", "pins"])
acks = [a for a in frames(ev, C.ACK) if proto.acked_command(a.payload) == C.OPEN_SLOT]
check(len(acks) == 1 and acks[0].slot_id == 2, f"open ack {frames(ev, C.ACK)}")
p = pins(ev)
check((p[1]["r26"], p[2]["r26"], p[3]["r26"]) == ("0", "0", "1"), f"relay pulse {p}")
check(all(x["r25"] == "1" and x["r27"] == "1" for x in p), "other relays never energized")
check(p[3]["light"] == "0", "light stays on during/after pulse")

# 9. Open without heartbeat is refused; NAK names the command
ev = run([hexs(proto.make_open(1)), "t 50", "pins"])
check([proto.parse_nak(n.payload) for n in frames(ev, C.NAK)] == [("WATCHDOG_TRIPPED", C.OPEN_SLOT)], "open w/o ping")
check(pins(ev)[-1]["r25"] == "1", "relay not energized")

# 10. Three opens queue up: never two solenoids at once
steps = [ping, hexs(proto.make_open(1)), hexs(proto.make_open(2)), hexs(proto.make_open(3))]
for _ in range(170): steps += ["t 100", "pins", ping]          # 3 x 5 s pulses + gaps
ev = run(steps)
check(sorted(a.slot_id for a in frames(ev, C.ACK)) == [1, 2, 3], "three acks")
check(all([x["r25"], x["r26"], x["r27"]].count("0") <= 1 for x in pins(ev)), "one solenoid at a time")
check(pins(ev)[-1] | {"t": ""} == {"t": "", "r25": "1", "r26": "1", "r27": "1", "light": "1"}, "all released at end")

# 11. Reed: DOOR_EVENT after debounce, reflected in PONG; bounce < 20 ms ignored
# (reed MC-38: door open = pin LOW, door closed = pin HIGH; REED_OPEN_LEVEL = LOW)
ev = run([ping, "pin 18 0", "t 5", "pin 18 1", "t 30", "pin 18 0", "t 30", ping, "pin 18 1", "t 30", st])
de = frames(ev, C.DOOR_EVENT)
check([(d.slot_id, d.payload) for d in de] == [(1, b"\x01"), (1, b"\x00")], f"door events {de}")
check(frames(ev, C.PONG)[-1].payload == b"\x01\x00", "pong shows door 1 open")
check(frames(ev, C.STATUS)[-1].payload == b"\x00\x00", "status after close")

# 12. Main loop stalls with a solenoid energized: backup timer cuts relay AND light
ev = run([ping, hexs(proto.make_set_light(True)), hexs(proto.make_open(3)), "t 5", "pins", "stall 5600", "pins", "t 5"])
p = pins(ev)
check(p[1]["r27"] == "0" and p[2]["r27"] == "1" and p[2]["light"] == "1", f"emergency cutoff {p}")
check(frames(ev, C.LIGHT_STATE)[-1].payload == b"\x00", "light state reported after cutoff")

# 13. Unknown command and CRC error
bad = bytearray(proto.make_open(1)); bad[-1] ^= 0x55
ev = run([ping, hexs(proto.encode(proto.Frame(C.STATUS, 0, b""))), "rx " + bytes(bad).hex()])
names = [proto.parse_nak(n.payload)[0] for n in frames(ev, C.NAK)]
check("UNKNOWN_CMD" in names and "CRC_MISMATCH" in names, f"unknown/crc {names}")

# 14. Old Pi code path: OPEN/CLOSE/PING with no payload still behave as before
ev = run([ping, hexs(proto.make_close(2))])
check(proto.acked_command(frames(ev, C.ACK)[0].payload) == C.CLOSE_SLOT, "close ack")

# 15. Output mode follows RELAY_ACTIVE_LOW (open-drain / push-pull), no pull resistor.
#     Pin states above are printed as logical on/off, so the other checks hold for
#     both trigger levels.
ev = run(["modes"])
check([p for k, p in ev if k == "MODES"] == [{"ok": "1"}], "output mode matches trigger level")

# 16. Cooldown: the same lock is not pulsed again until it rested 2 s
steps = [ping, hexs(proto.make_open(2))]
for _ in range(52): steps += ["t 100", "pins", ping]          # pulse ends at ~5 s
steps += [hexs(proto.make_open(2))]                            # ~0.2 s after release
for _ in range(80): steps += ["t 100", "pins", ping]
ev = run(steps)
opens = [i for i, (k, f) in enumerate(ev) if k == "TX" and f.cmd == C.ACK and proto.acked_command(f.payload) == C.OPEN_SLOT]
check(len(opens) == 2, f"second open eventually acked {len(opens)}")
# relay 2 must stay released for >= ~2 s between the two pulses
low = [int(p["t"]) for p in pins(ev) if p["r26"] == "0"]
gaps = [b - a for a, b in zip(low, low[1:]) if b - a > 150]
check(gaps and gaps[0] >= 2000, f"rest between pulses {gaps}")

# 17. Thermal limit: 5th pulse on one lock within 60 s is refused (NAK THERMAL_LIMIT),
#     other locks unaffected, and the lock is usable again after the window
def open_and_wait(slot):
    s = [hexs(proto.make_open(slot))]
    for _ in range(73): s += ["t 100", ping]                   # 5 s pulse + 2 s rest
    return s
steps = [ping]
for _ in range(4): steps += open_and_wait(2)
steps += [hexs(proto.make_open(2)), "t 5", hexs(proto.make_open(3))]
for _ in range(15): steps += ["t 100", ping]
ev = run(steps)
naks = [proto.parse_nak(n.payload) for n in frames(ev, C.NAK)]
check(naks == [("THERMAL_LIMIT", C.OPEN_SLOT)], f"thermal nak {naks}")
acked = [a.slot_id for a in frames(ev, C.ACK) if proto.acked_command(a.payload) == C.OPEN_SLOT]
check(acked == [2] * 4 + [3], f"four pulses then lock 3 still works {acked}")
for _ in range(45): steps += ["t 1000", ping]                  # let the 60 s window pass
steps += [hexs(proto.make_open(2)), "t 50"]
ev = run(steps)
acked = [a.slot_id for a in frames(ev, C.ACK) if proto.acked_command(a.payload) == C.OPEN_SLOT]
check(acked[-1] == 2 and len(acked) == 6, f"lock 2 usable after cooling {acked}")

# 18. v2.5: reed of door 2 is GPIO 33, door 3 is GPIO 32 (swapped on the real board)
ev = run([ping, "pin 33 0", "t 40", "pin 33 1", "t 40", "pin 32 0", "t 40"])
de = [(d.slot_id, d.payload) for d in frames(ev, C.DOOR_EVENT)]
check(de == [(2, b"\x01"), (2, b"\x00"), (3, b"\x01")], f"reed 2/3 mapping {de}")
print(f"firmware host simulation: {ok} checks passed")
