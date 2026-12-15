"""Quay dataset cho model YOLO ngăn 1 bằng camera ESP32-S3 (firmware tray_cam.ino).

Chạy TRÊN PI (S3 cắm USB vào Pi), mở giao diện từ trình duyệt laptop qua Tailscale:

    cd ~/Smart_Locker_AI
    source venv/bin/activate
    python firmware/tray_cam/record_dataset.py --session S04 --split val
    # mở http://<IP Tailscale của Pi>:8765 trên laptop

Hai cách lưu ảnh:
- "Quay video": lưu mọi khung của luồng live (800x600, JPEG q20) kèm file AVI. Nhiều
  ảnh, hợp để lấy ảnh train (sau đó lọc bớt khung giống nhau).
- "Chụp ảnh": dừng luồng, chụp CAP (1600x1200, JPEG q12) đúng như app làm sau khi
  đóng cửa, lưu bản gốc vào <phiên>/full/ và bản thu về 800x600 (INTER_AREA, giống
  TrayCameraService) vào <phiên>/. Dùng cách này cho val/test để ảnh đánh giá cùng
  miền với lúc chạy thật.

Mỗi ảnh được ghi vào <phiên>/manifest.csv kèm tình huống và SỐ MÓN ĐÚNG (người quay
nhập trước khi chụp). Nhờ vậy val/test đo được độ đúng khi đếm ngay cả trước khi
gán nhãn hộp trong CVAT (training/objects/eval_manifest.py). Mỗi lần bấm chụp (hoặc
mỗi clip) là một bố cục, có mã `layout` riêng; cột `group` lấy từ scenarios.json; cột
`tags` ghi hướng/mức che/vị trí (vd huong=cheo;che=1/3;vitri=goc) để chấm theo từng
loại ca. Kế hoạch quay: training/objects/KE_HOACH_CAI_THIEN_YOLO.md.

Đèn và khoá ngăn 1: khi service smart-locker đang chạy, script tạm dừng nó (SIGSTOP,
không cần sudo) để service không báo "cửa mở trái phép", không chụp chen vào camera
và không tranh cổng ESP32. Lúc thoát (Ctrl+C, đóng SSH, lỗi) script gửi SIGCONT
cho service. Nếu script bị giết cứng (kill -9) thì tự bật lại service:
    kill -CONT $(systemctl show -p MainPID --value smart-locker.service)
Khi service dừng, script tự gửi PING 1 Hz cho ESP32 DevKit để watchdog không kích hoạt,
giữ đèn sáng khi cần và có nút "Mở khoá ngăn 1" (lệnh OPEN_SLOT, không ghi nhật ký app).
Trước khi thoát nên đóng cửa ngăn 1, nếu không service chạy lại sẽ báo cửa đang mở.

Chỉ cần pyserial, opencv-python, numpy (có sẵn trong venv của app). Không import app/.
"""
import argparse
import atexit
import csv
import json
import os
import re
import signal
import struct
import subprocess
import sys
import threading
import time
import zlib
from collections import Counter, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import serial
from serial.tools import list_ports

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
CLASSES = ["but_bi", "so_tay", "bang_keo", "kep_giay", "hop_ghim"]   # thứ tự cố định, khớp training/objects/classes.py
CLASS_VN = {"but_bi": "Bút bi", "so_tay": "Sổ tay", "bang_keo": "Băng keo",
            "kep_giay": "Kẹp giấy", "hop_ghim": "Hộp ghim"}
TARGET_SIZE = (800, 600)
SERVICE = "smart-locker.service"
PAUSE_FILE = Path("/tmp/smart_locker_paused_by_recorder.pid")


# =============================================================== camera ESP32-S3
class CamError(RuntimeError):
    pass


class TrayCam:
    """Client USB CDC cho firmware tray_cam.ino (CAP, STREAM, STOP, PING, INFO)."""

    IMG, VID = b"IMG0", b"VID0"
    MAX_JPEG = 4 * 1024 * 1024

    def __init__(self, port=None):
        self.port = port or self.find_port()
        if not self.port:
            raise CamError("Không thấy camera ESP32-S3 (VID:PID 303a:1001). Cắm cổng USB-C ghi 'USB'.")
        self.ser = None
        self.streaming = False
        self.pending = b""
        self.dropped = 0

    @staticmethod
    def find_port():
        if os.environ.get("TRAY_CAMERA_PORT"):
            return os.environ["TRAY_CAMERA_PORT"]
        if os.path.exists("/dev/locker_cam"):
            return "/dev/locker_cam"
        for p in list_ports.comports():
            if p.vid == 0x303A and p.pid == 0x1001:
                return p.device
        return None

    def open(self):
        if "://" in self.port:   # socket://host:port, dùng khi thử với camera giả
            self.ser = serial.serial_for_url(self.port, timeout=0.2)
            return
        ser = serial.Serial()
        ser.port, ser.baudrate, ser.timeout, ser.write_timeout = self.port, 115200, 0.2, 2.0
        # Mở với DTR/RTS mặc định rồi hạ RTS trước, DTR sau. Đặt dtr/rts=False trước khi
        # mở sẽ đi qua (DTR=0, RTS=1) = lệnh reset ESP32-S3 (xem app/services/tray_cam_client.py).
        ser.open()
        ser.rts = False
        ser.dtr = False
        self.ser = ser

    def close(self):
        if self.ser:
            try:
                if self.streaming:
                    self.ser.write(b"STOP\n")
                self.ser.reset_output_buffer()   # tránh Linux chờ 30 s closing_wait
                self.ser.close()
            except Exception:
                pass
        self.ser, self.streaming = None, False

    def _read_exact(self, n, deadline):
        buf = bytearray(self.pending[:n])
        self.pending = self.pending[n:]
        while len(buf) < n:
            if time.monotonic() > deadline:
                raise CamError(f"Hết giờ, mới nhận {len(buf)}/{n} byte")
            chunk = self.ser.read(n - len(buf))
            if chunk:
                buf.extend(chunk)
        return bytes(buf)

    def _wait_line(self, word, timeout=3.0):
        deadline = time.monotonic() + timeout
        acc = bytearray()
        while time.monotonic() < deadline:
            line = self.ser.readline()
            if line:
                acc.extend(line)
                if word in acc:
                    return
                if b"ERR " in acc:
                    break
        raise CamError(f"Camera không trả {word.decode()}: {acc.decode(errors='replace').strip()[-80:] or 'hết giờ'}")

    def info(self):
        self.ser.reset_input_buffer()
        self.ser.write(b"INFO\n")
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            line = self.ser.readline().decode(errors="replace").strip()
            if line.startswith("INFO"):
                return line
        raise CamError("Camera không trả lời INFO (sketch tray_cam chưa chạy?)")

    def start_stream(self):
        self.ser.reset_input_buffer()
        self.pending = b""
        self.ser.write(b"STREAM\n")
        self._wait_line(b"STREAMING")
        self.streaming = True

    def stop_stream(self):
        if not self.streaming:
            return
        self.ser.write(b"STOP\n")
        self.streaming = False
        # bỏ phần khung đang gửi dở cho tới khi firmware báo STOPPED
        deadline = time.monotonic() + 3
        window = bytearray()
        while time.monotonic() < deadline:
            chunk = self.ser.read(4096)
            if chunk:
                window.extend(chunk)
                if b"STOPPED\n" in window[-64 - len(chunk):]:
                    break
                del window[:-64]
        self.pending = b""
        self.ser.reset_input_buffer()

    def read_frame(self, timeout=5.0):
        deadline = time.monotonic() + timeout
        while True:
            window = bytearray(self._read_exact(4, deadline))
            while bytes(window[-4:]) != self.VID:
                window.extend(self._read_exact(1, deadline))
                if len(window) > 2 * 1024 * 1024:
                    raise CamError("Mất đồng bộ luồng video")
            (n,) = struct.unpack("<I", self._read_exact(4, deadline))
            if not 4 <= n <= self.MAX_JPEG:
                self.dropped += 1
                continue
            data = self._read_exact(n, deadline)
            if data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9"):
                last = data.rfind(b"\xff\xd8")   # driver đôi khi dồn nhiều ảnh, giữ ảnh cuối
                return data[last:] if last > 0 else data
            self.dropped += 1
            nxt = data.find(self.VID, 1)
            if nxt != -1:
                self.pending = data[nxt:] + self.pending

    def capture(self, timeout=8.0):
        self.ser.reset_input_buffer()
        self.ser.write(b"CAP\n")
        deadline = time.monotonic() + timeout
        window = bytearray()
        while not window.endswith(self.IMG):
            b = self._read_exact(1, deadline)
            window.extend(b)
            if b == b"\n":
                line = window.decode(errors="replace").strip()
                if line.startswith("ERR"):
                    raise CamError(line)
                window.clear()
            elif len(window) > 4096:
                del window[:-4]
        (n,) = struct.unpack("<I", self._read_exact(4, deadline))
        if not 0 < n <= self.MAX_JPEG:
            raise CamError(f"Độ dài ảnh vô lý: {n}")
        data = self._read_exact(n, deadline)
        (crc,) = struct.unpack("<I", self._read_exact(4, deadline))
        if zlib.crc32(data) & 0xFFFFFFFF != crc:
            raise CamError("Sai CRC, ảnh hỏng trên đường truyền")
        return data


# ============================================================ ESP32 DevKit (đèn, khoá)
def crc8(data):
    crc = 0
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


def esp_frame(cmd, slot=0, payload=b""):
    body = bytes([cmd, slot, len(payload)]) + payload
    return b"\xaa" + body + bytes([crc8(body)])


class DevKit:
    """Nói chuyện với firmware locker_controller (protocol ở app/services/esp32_protocol.py).

    Chỉ dùng khi service smart-locker KHÔNG chạy (đã tạm dừng), nếu không hai bên tranh
    nhau đọc cổng và service tưởng ESP32 mất kết nối.
    """
    OPEN_SLOT, SET_LIGHT, PING, ACK, NAK, PONG = 0x10, 0x12, 0x20, 0x01, 0x02, 0x21

    def __init__(self, port=None):
        self.fixed_port = port   # cổng do --esp32-port chỉ định thì nối lại đúng cổng đó
        self.port = port or self.find_port()
        self.ser = None
        self.lock = threading.Lock()
        self.want_light = False
        self.door1_open = None
        self.light_on = None
        self.last_pong = 0.0
        self.last_msg = ""
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, name="DevKit", daemon=True)

    @staticmethod
    def find_port():
        if os.environ.get("ESP32_PORT"):
            return os.environ["ESP32_PORT"]
        if os.path.exists("/dev/locker_esp32"):
            return "/dev/locker_esp32"
        for p in list_ports.comports():
            if p.vid == 0x10C4 and p.pid == 0xEA60:
                return p.device
        return "/dev/ttyUSB0" if os.path.exists("/dev/ttyUSB0") else None

    def start(self):
        if not self.port:
            self.last_msg = "Không thấy ESP32 DevKit"
            return False
        self.ser = self._open(self.port)
        self.thread.start()
        return True

    @staticmethod
    def _open(port):
        ser = serial.Serial()
        ser.port, ser.baudrate, ser.timeout = port, 115200, 0.1
        ser.open()
        ser.rts = False   # hạ RTS trước DTR để mạch auto-reset của CP2102 không reset ESP32
        ser.dtr = False
        return ser

    def _reconnect(self):
        """Nối lại sau khi cổng USB bị ngắt. Nhiễu từ solenoid/rơ-le làm hub tắt cổng
        ("disabled by hub (EMI?)"), CP2102 hiện lại với tên khác (ttyUSB0 <-> ttyUSB1)."""
        with self.lock:
            if self.ser is not None:
                try:
                    self.ser.close()
                except Exception:
                    pass
                self.ser = None
            port = self.fixed_port or self.find_port()
            if not port:
                return False
            try:
                self.ser = self._open(port)
            except (serial.SerialException, OSError) as exc:
                self.last_msg = f"Đang nối lại ESP32 ({port}): {exc}"
                return False
            self.port = port
        self.last_msg = f"Đã nối lại ESP32 ở {port}"
        print(self.last_msg, flush=True)
        return True

    def send(self, data):
        with self.lock:
            if self.ser is None:
                raise serial.SerialException("ESP32 đang nối lại sau khi rớt USB")
            self.ser.write(data)

    def light(self, on):
        self.want_light = on
        self.send(esp_frame(self.SET_LIGHT, 1, bytes([1 if on else 0])))

    def unlock(self, slot=1):
        self.send(esp_frame(self.OPEN_SLOT, slot))

    def online(self):
        return time.monotonic() - self.last_pong < 3

    def _loop(self):
        buf = bytearray()
        next_ping = next_light = 0.0
        while not self.stop.is_set():
            now = time.monotonic()
            try:
                if self.ser is None:
                    raise serial.SerialException("chưa nối lại được cổng")
                if now >= next_ping:
                    self.send(esp_frame(self.PING))
                    next_ping = now + 1.0
                if self.want_light and now >= next_light:   # firmware tự tắt đèn sau 60 s
                    self.send(esp_frame(self.SET_LIGHT, 1, b"\x01"))
                    next_light = now + 20.0
                buf.extend(self.ser.read(64))
            except (serial.SerialException, OSError) as exc:
                self.last_msg = f"Lỗi cổng ESP32: {exc}"
                time.sleep(1)
                if self._reconnect():
                    buf.clear()
                    next_ping = next_light = 0.0   # gửi lại PING và bật lại đèn ngay
                continue
            while True:
                i = buf.find(b"\xaa")
                if i < 0:
                    buf.clear()
                    break
                del buf[:i]
                if len(buf) < 5 or len(buf) < 5 + buf[3]:
                    break
                n = buf[3]
                body, crc = bytes(buf[1:4 + n]), buf[4 + n]
                if crc8(body) != crc:
                    del buf[:1]
                    continue
                cmd, payload = body[0], body[3:]
                del buf[:5 + n]
                if cmd == self.PONG and payload:
                    self.door1_open = bool(payload[0] & 1)
                    if len(payload) > 1:
                        self.light_on = bool(payload[1] & 1)
                    self.last_pong = time.monotonic()
                elif cmd == self.NAK and payload:
                    self.last_msg = f"ESP32 từ chối lệnh 0x{payload[-1]:02X}, mã lỗi {payload[0]}"
                    if payload[0] == 0x07:
                        self.last_msg += " (khoá nóng: đợi 60 s rồi mở lại)"

    def close(self):
        self.stop.set()
        if self.thread.is_alive():   # đóng cổng khi luồng còn đang read() thì luồng chết với lỗi
            self.thread.join(timeout=2)
        if self.ser:
            try:
                if self.want_light:
                    self.ser.write(esp_frame(self.SET_LIGHT, 1, b"\x00"))
                self.ser.close()
            except Exception:
                pass


# ============================================================ tạm dừng service
class ServicePause:
    def __init__(self):
        self.pid = 0

    def pause(self):
        try:
            out = subprocess.run(["systemctl", "show", "-p", "MainPID", "--value", SERVICE],
                                 capture_output=True, text=True, timeout=5).stdout.strip()
            pid = int(out or 0)
        except (OSError, ValueError, subprocess.SubprocessError):
            pid = 0
        if pid <= 0:
            return False
        os.kill(pid, signal.SIGSTOP)
        self.pid = pid
        PAUSE_FILE.write_text(str(pid))
        print(f"Đã tạm dừng {SERVICE} (PID {pid}). Nếu script chết cứng, chạy: kill -CONT {pid}")
        return True

    def resume(self):
        if self.pid:
            try:
                os.kill(self.pid, signal.SIGCONT)
                print(f"Đã cho {SERVICE} chạy lại (PID {self.pid}).")
            except ProcessLookupError:
                pass
            self.pid = 0
            PAUSE_FILE.unlink(missing_ok=True)


# ============================================================ bộ quay
MANIFEST_HEADER = ["image", "split", "mode", "group", "scenario", "layout", "clip", *CLASSES,
                   "light", "door1_open", "tags", "note", "unix_time"]


FOREIGN_CATALOG = HERE / "vat_la.json"


def load_foreign_catalog(path=FOREIGN_CATALOG):
    """Tên vật lạ hợp lệ trong thẻ vatla=, đọc lại mỗi lần để sửa file lúc đang quay vẫn có tác dụng.
    Trả None nếu không có file (khi đó không kiểm tên)."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))["items"]
    except FileNotFoundError:
        return None


def load_scenarios(path, split):
    """scenarios.json: danh sách {id, title, desc, counts, target}. target là số ảnh cần
    chụp cho phiên, có thể ghi riêng theo tập: {"train": 30, "val": 6, "test": 6}.
    Tình huống có target 0 với tập đang quay thì không hiện."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for s in data:
        s.setdefault("counts", {})
        t = s.get("target", 10)
        s["target"] = int(t.get(split, 0) if isinstance(t, dict) else t)
        if s["target"] > 0:
            out.append(s)
    return out


class Recorder:
    def __init__(self, args, devkit):
        self.args = args
        self.devkit = devkit
        self.session_dir = Path(args.out) / args.session
        self.session_dir.mkdir(parents=True, exist_ok=True)
        (self.session_dir / "full").mkdir(exist_ok=True)
        (self.session_dir / "clips").mkdir(exist_ok=True)
        self.scenarios = load_scenarios(args.scenarios, args.split)
        self.cond = threading.Condition()
        self.stop_event = threading.Event()
        self.latest = None
        self.seq = 0
        self.intervals = deque(maxlen=20)
        self.last_at = None
        self.error = ""
        self.ready = False
        self.cam = None
        self.photo_req = None          # dict yêu cầu chụp, luồng camera xử lý
        self.photo_done = threading.Event()
        self.photo_result = None
        self.rec = None                # trạng thái clip video đang quay
        self.manifest_path = self.session_dir / "manifest.csv"
        self._check_header()
        self.index = self._next_index()
        self.layout_index = self._next_layout()
        self.done = Counter(r["scenario"] for r in self._manifest_rows())
        self.thread = threading.Thread(target=self._loop, name="Camera", daemon=True)
        self.detector = None
        self.check_jpeg = None

    # ---------------------------------------------------------------- manifest
    def _manifest_rows(self):
        if not self.manifest_path.exists():
            return []
        with open(self.manifest_path, encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def _next_index(self):
        nums = [int(m.group(1)) for p in self.session_dir.glob(f"{self.args.session}_*.jpg")
                if (m := re.match(rf"{re.escape(self.args.session)}_(\d+)\.jpg$", p.name))]
        return max(nums, default=0) + 1

    def _check_header(self):
        if not self.manifest_path.exists():
            return
        with open(self.manifest_path, encoding="utf-8") as f:
            head = next(csv.reader(f), [])
        if head and head != MANIFEST_HEADER:
            raise SystemExit(f"{self.manifest_path} dùng định dạng cột cũ. Đặt tên phiên khác "
                             "(manifest mới có thêm cột group, layout, tags).")

    def _next_layout(self):
        nums = [int(m.group(1)) for r in self._manifest_rows()
                if (m := re.search(r"_L(\d+)$", r.get("layout", "")))]
        return max(nums, default=0) + 1

    def _new_layout(self):
        lid = f"{self.args.session}_L{self.layout_index:03d}"
        self.layout_index += 1
        return lid

    def _write_manifest(self, name, mode, meta, layout, clip=""):
        new = not self.manifest_path.exists()
        with open(self.manifest_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(MANIFEST_HEADER)
            dk = self.devkit
            w.writerow([name, self.args.split, mode, meta["group"], meta["scenario"], layout, clip,
                        *[meta["counts"].get(c, 0) for c in CLASSES],
                        "" if not dk or dk.light_on is None else int(dk.light_on),
                        "" if not dk or dk.door1_open is None else int(dk.door1_open),
                        meta.get("tags", ""), meta.get("note", ""), round(time.time(), 3)])
        self.done[meta["scenario"]] += 1

    def _new_name(self):
        name = f"{self.args.session}_{self.index:05d}.jpg"
        self.index += 1
        return name

    # ---------------------------------------------------------------- luồng camera
    def _loop(self):
        while not self.stop_event.is_set():
            try:
                self.cam = TrayCam(self.args.cam_port)
                self.cam.open()
                print("Camera:", self.cam.info())
                self.cam.start_stream()
                while not self.stop_event.is_set():
                    if self.photo_req is not None:
                        self._do_photo()
                        continue
                    jpeg = self.cam.read_frame()
                    self._on_frame(jpeg)
            except (CamError, serial.SerialException, OSError) as exc:
                with self.cond:
                    self.error, self.ready = str(exc), False
                    self.cond.notify_all()
                if self.rec:
                    self.stop_clip()
            finally:
                if self.cam:
                    self.cam.close()
                    self.cam = None
            self.stop_event.wait(2)

    def _on_frame(self, jpeg):
        now = time.time()
        with self.cond:
            if self.last_at:
                self.intervals.append(now - self.last_at)
            self.last_at = now
            self.latest = jpeg
            self.seq += 1
            self.ready, self.error = True, ""
            if self.rec:
                frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                if frame is not None:
                    name = self._new_name()
                    (self.session_dir / name).write_bytes(jpeg)
                    self.rec["writer"].write(frame)
                    self.rec["frames"] += 1
                    self._write_manifest(name, "video", self.rec["meta"], self.rec["layout"], self.rec["clip"])
            self.cond.notify_all()

    def _do_photo(self):
        req = self.photo_req
        saved, err = [], ""
        try:
            self.cam.stop_stream()
            if req.get("settle"):
                time.sleep(req["settle"])
            for k in range(req["burst"]):
                if k:
                    time.sleep(req["interval"])
                jpeg = self.cam.capture()
                img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    raise CamError("Không giải mã được ảnh CAP")
                name = self._new_name()
                (self.session_dir / "full" / name).write_bytes(jpeg)
                h, w = img.shape[:2]
                scale = min(TARGET_SIZE[0] / w, TARGET_SIZE[1] / h, 1.0)
                small = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(self.session_dir / name), small, [cv2.IMWRITE_JPEG_QUALITY, 95])
                self._write_manifest(name, "photo", req["meta"], req["layout"])
                saved.append(name)
                ok, prev = cv2.imencode(".jpg", small)
                if ok:
                    with self.cond:
                        self.latest = prev.tobytes()
                        self.seq += 1
                        self.cond.notify_all()
        except (CamError, serial.SerialException, OSError) as exc:
            err = str(exc)
        finally:
            self.photo_result = {"saved": saved, "error": err}
            self.photo_req = None
            self.photo_done.set()
            if self.cam:
                try:
                    self.cam.start_stream()
                except (CamError, serial.SerialException, OSError):
                    pass

    # ---------------------------------------------------------------- hành động
    def _meta(self, data):
        sid = str(data.get("scenario", "")).strip()
        sc = next((s for s in self.scenarios if s["id"] == sid), None)
        if sc is None:
            raise ValueError("Chọn tình huống trước khi quay.")
        counts = {}
        for c in CLASSES:
            try:
                v = int(data.get("counts", {}).get(c, 0))
            except (TypeError, ValueError):
                raise ValueError(f"Số lượng {CLASS_VN[c]} không hợp lệ.")
            if not 0 <= v <= 20:
                raise ValueError(f"Số lượng {CLASS_VN[c]} phải từ 0 đến 20.")
            counts[c] = v
        note = re.sub(r"[\r\n,]", " ", str(data.get("note", "")))[:120]
        tags = str(data.get("tags", "")).strip().strip(";")
        if tags and not re.fullmatch(r"[a-z_]+=[^;,\s=]+(;[a-z_]+=[^;,\s=]+)*", tags):
            raise ValueError("Thẻ phải có dạng khoa=giatri;khoa=giatri, không dấu cách, không dấu phẩy "
                             "(vd huong=cheo;che=1/3;vitri=goc).")
        foreign = [v for t in tags.split(";") if t.startswith("vatla=")
                   for v in t.split("=", 1)[1].split("+") if v]
        if sc.get("group") == "L" and not foreign:
            raise ValueError("Tình huống nhóm L phải ghi vật lạ trong thẻ: vatla=<tên1+tên2>.")
        catalog = load_foreign_catalog()
        unknown = [v for v in foreign if catalog is not None and v not in catalog]
        if unknown:
            raise ValueError(f"Vật lạ chưa có trong vat_la.json: {', '.join(unknown)}. Dùng tên có sẵn "
                             "hoặc thêm vào vat_la.json (loai cung_loai/khac_loai) rồi chụp lại.")
        return {"scenario": sid, "group": sc.get("group", sid[:1]), "counts": counts,
                "tags": tags, "note": note}

    def take_photos(self, data):
        if self.rec:
            raise ValueError("Đang quay video, dừng trước khi chụp ảnh.")
        if not self.ready or self.cam is None:
            raise ValueError("Camera chưa sẵn sàng.")
        if self.photo_req is not None:
            raise ValueError("Đang chụp, đợi xong lượt trước.")
        meta = self._meta(data)
        # Phiên test (S05) chụp như lúc app chạy thật: cửa ngăn 1 đóng. Chỉ nhóm R (thử độ bền,
        # ánh sáng lọt vào khi hé cửa) được chụp lúc cửa mở. Không đọc được cửa thì cũng chặn.
        if self.args.split == "test" and meta["group"] != "R":
            dk = self.devkit
            if not dk or not dk.online() or dk.door1_open is None:
                raise ValueError("Phiên test phải chụp khi cửa ngăn 1 đóng, nhưng không đọc được cửa "
                                 "(ESP32 DevKit offline hoặc chạy --no-pause).")
            if dk.door1_open:
                raise ValueError("Phiên test: đóng cửa ngăn 1 rồi mới chụp (chỉ nhóm R được chụp khi cửa mở).")
        burst = max(1, min(10, int(data.get("burst", 1))))
        settle = 0.0
        if self.devkit and self.devkit.online() and data.get("light", True):
            if not self.devkit.light_on:
                settle = 1.2   # cho camera kịp chỉnh phơi sáng sau khi bật đèn
            self.devkit.light(True)
        self.photo_done.clear()
        layout = self._new_layout()
        self.photo_req = {"meta": meta, "burst": burst, "interval": 0.7, "settle": settle, "layout": layout}
        if not self.photo_done.wait(30 + burst * 10):
            raise ValueError("Chụp quá lâu, kiểm tra camera.")
        res = self.photo_result
        if res["error"]:
            raise ValueError(f"Chụp lỗi sau {len(res['saved'])} ảnh: {res['error']}")
        return {"message": f"Đã lưu {len(res['saved'])} ảnh ({layout}): {', '.join(res['saved'])}",
                "saved": res["saved"], "layout": layout}

    def discard(self, names):
        """Xoá ảnh chụp hỏng (mờ, dính tay, sai tình huống) khỏi thư mục và manifest."""
        names = {str(n) for n in names}
        if not names or not all(re.fullmatch(rf"{re.escape(self.args.session)}_\d{{5}}\.jpg", n) for n in names):
            raise ValueError("Tên ảnh không hợp lệ.")
        with self.cond:
            rows = self._manifest_rows()
            keep = [r for r in rows if r["image"] not in names]
            gone = [r for r in rows if r["image"] in names]
            if not gone:
                raise ValueError("Không có ảnh nào trong manifest khớp tên đã gửi.")
            if any(r["clip"] for r in gone):
                raise ValueError("Chỉ xoá được ảnh chụp, không xoá khung video (xoá cả clip bằng tay).")
            with open(self.manifest_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(keep)
            for r in gone:
                for p in (self.session_dir / r["image"], self.session_dir / "full" / r["image"]):
                    p.unlink(missing_ok=True)
                self.done[r["scenario"]] -= 1
        return {"message": f"Đã xoá {len(gone)} ảnh: {', '.join(r['image'] for r in gone)}"}

    def start_clip(self, data):
        meta = self._meta(data)
        with self.cond:
            if self.rec:
                raise ValueError("Đang quay rồi.")
            if self.latest is None:
                raise ValueError("Chưa có hình từ camera.")
            frame = cv2.imdecode(np.frombuffer(self.latest, np.uint8), cv2.IMREAD_COLOR)
            clips = self.session_dir / "clips"
            n = len(list(clips.glob("*.avi"))) + 1
            clip = f"{self.args.session}_clip_{n:03d}_{meta['scenario']}"
            fps = 1 / (sum(self.intervals) / len(self.intervals)) if self.intervals else 10.0
            writer = cv2.VideoWriter(str(clips / f"{clip}.avi"), cv2.VideoWriter_fourcc(*"MJPG"),
                                     max(1.0, min(30.0, fps)), (frame.shape[1], frame.shape[0]))
            if not writer.isOpened():
                raise ValueError("OpenCV không mở được bộ ghi AVI.")
            self.rec = {"meta": meta, "clip": clip, "writer": writer, "frames": 0,
                        "layout": self._new_layout()}
        return {"message": f"Đang quay {clip}"}

    def stop_clip(self):
        with self.cond:
            if not self.rec:
                return {"message": "Không có clip nào đang quay."}
            rec, self.rec = self.rec, None
            rec["writer"].release()
        return {"message": f"Đã dừng {rec['clip']}: {rec['frames']} ảnh."}

    def state(self):
        with self.cond:
            fps = 0.0
            if self.intervals and self.last_at and time.time() - self.last_at < 2:
                fps = len(self.intervals) / sum(self.intervals)
            dk = self.devkit
            return {
                "ready": self.ready, "error": self.error, "fps": round(fps, 1),
                "session": self.args.session, "split": self.args.split,
                "recording": self.rec["clip"] if self.rec else "",
                "rec_frames": self.rec["frames"] if self.rec else 0,
                "busy": self.photo_req is not None,
                "done": dict(self.done), "total": sum(self.done.values()),
                "esp32": None if dk is None else {
                    "online": dk.online(), "door1_open": dk.door1_open,
                    "light": dk.light_on, "msg": dk.last_msg},
            }

    def check(self, conf=0.5):
        """Chạy model YOLO đang dùng trong app lên khung mới nhất. Chỉ để GỢI Ý cho người
        (hoặc Claude) đang hướng dẫn quay: model còn yếu ở đúng những ca đang cần quay, nên
        không dùng kết quả này để quyết định ảnh đúng hay sai."""
        if self.detector is None:
            sys.path.insert(0, str(REPO / "training" / "objects"))
            try:
                from onnx_obb import ObbDetector
            except ImportError as exc:
                raise ValueError(f"Không chạy được YOLO: {exc}")
            self.detector = ObbDetector(REPO / "app" / "static" / "models" / "tray_obb.onnx", conf=0.25)
        with self.cond:
            jpeg = self.latest
        if jpeg is None:
            raise ValueError("Chưa có hình từ camera.")
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        dets = self.detector.detect(img, conf=0.25)
        counts = Counter(d["name"] for d in dets if d["conf"] >= conf)
        for d in dets:
            col = (0, 200, 255) if d["conf"] >= conf else (200, 200, 200)
            cv2.polylines(img, [d["poly"].astype(np.int32)], True, col, 2)
            x, y = d["poly"].mean(0)
            cv2.putText(img, f"{d['name']} {d['conf']:.2f}", (int(x) - 50, int(y)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        self.check_jpeg = cv2.imencode(".jpg", img)[1].tobytes()
        return {"conf": conf, "counts": {c: counts.get(c, 0) for c in CLASSES},
                "detections": [{"name": d["name"], "conf": round(d["conf"], 2),
                                "cx": round(d["cx"]), "cy": round(d["cy"])} for d in dets],
                "image": "/api/check.jpg",
                "note": "Chỉ là gợi ý của model hiện tại, tự nhìn ảnh để kết luận."}

    def wait_frame(self, after, timeout=5):
        with self.cond:
            self.cond.wait_for(lambda: self.seq > after or self.stop_event.is_set(), timeout)
            return self.seq, self.latest


# ============================================================ giao diện web
PAGE = r"""<!doctype html><html lang="vi"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Quay dataset ngăn 1</title>
<style>
:root{--bg:#0f1720;--card:#17222d;--line:#2a3a48;--fg:#e8eef3;--mut:#9fb2c0;--ok:#22a06b;--bad:#d64545;--acc:#3b82f6}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px system-ui,sans-serif}
main{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(320px,1fr);gap:16px;padding:16px;max-width:1500px;margin:auto}
@media(max-width:900px){main{grid-template-columns:1fr}}
img{width:100%;border-radius:8px;background:#000;display:block}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;margin-bottom:12px}
h1{font-size:18px;margin:0 0 6px}h2{font-size:15px;margin:0 0 8px;color:var(--mut)}
select,input,textarea,button{font:inherit;color:var(--fg);background:#0c131a;border:1px solid var(--line);border-radius:7px;padding:8px}
select{width:100%}button{cursor:pointer;font-weight:600}button:disabled{opacity:.45;cursor:default}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}.grid5{display:grid;grid-template-columns:repeat(5,1fr);gap:6px}
.grid5 label{font-size:12px;color:var(--mut)}.grid5 input{width:100%}
.go{background:var(--ok);border-color:var(--ok)}.stop{background:var(--bad);border-color:var(--bad)}.acc{background:var(--acc);border-color:var(--acc)}
#desc{color:var(--mut);margin:8px 0;min-height:2.4em}#msg{min-height:1.4em;margin-top:8px}
.pill{display:inline-block;padding:2px 8px;border-radius:99px;background:#24313d;font-size:13px;margin:2px}
table{width:100%;border-collapse:collapse;font-size:13px}td{padding:3px 4px;border-bottom:1px solid var(--line)}
td.n{text-align:right;white-space:nowrap}.full{color:var(--ok)}
</style>
<main><section>
<div class="card"><h1>Camera ngăn 1 · <span id="ses"></span></h1><img id="cam" alt="Hình live từ camera khay" style="aspect-ratio:4/3">
<div class="row" style="margin-top:8px"><span id="st" class="pill">Đang kết nối…</span><span id="esp" class="pill"></span></div></div>
</section><section>
<div class="card"><h2>Tình huống</h2><select id="sc"></select><div id="desc"></div>
<div class="grid5" id="counts"></div>
<input id="tags" placeholder="Thẻ: huong=cheo;che=1/3;vitri=goc;sat=co;vatla=hop_trang" style="width:100%;margin-top:8px" maxlength="120">
<input id="note" placeholder="Ghi chú (bố cục, ánh sáng...)" style="width:100%;margin-top:8px" maxlength="120"></div>
<div class="card"><h2>Lưu ảnh</h2>
<div class="row"><button class="acc" id="snap">Chụp ảnh (CAP)</button>
<label>Số ảnh <input id="burst" type="number" min="1" max="10" value="1" style="width:64px"></label>
<label><input type="checkbox" id="lt" checked> Bật đèn khi chụp</label></div>
<div class="row" style="margin-top:8px"><button class="go" id="rec">Quay video</button><button class="stop" id="stop" disabled>Dừng</button></div>
<div class="row" style="margin-top:8px" id="espbtn"><button id="unlock">Mở khoá ngăn 1</button><button id="lon">Bật đèn</button><button id="loff">Tắt đèn</button></div>
<div id="msg"></div></div>
<div class="card"><h2>Tiến độ phiên</h2><table id="prog"></table></div>
</section></main>
<script>
const C=%CLASSES%,VN=%CLASSVN%;let SC=[];const $=id=>document.getElementById(id);
$('counts').innerHTML=C.map(c=>`<div><label>${VN[c]}</label><input type="number" min="0" max="20" value="0" id="n_${c}"></div>`).join('');
function cur(){return SC.find(s=>s.id===$('sc').value)}
function fill(){const s=cur();if(!s)return;$('desc').textContent=s.desc+(s.variations?' Gợi ý: '+s.variations.join('; ')+'.':'');$('tags').placeholder='Thẻ: '+(s.tags||'huong=..;che=..');$('burst').value=s.burst||1;C.forEach(c=>$('n_'+c).value=s.counts[c]||0)}
async function api(p,b){const r=await fetch(p,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b||{})});const d=await r.json();$('msg').textContent=d.message||d.error||'';$('msg').style.color=r.ok?'':'#ff8a8a';refresh();return r.ok}
function body(){const counts={};C.forEach(c=>counts[c]=+$('n_'+c).value);return{scenario:$('sc').value,counts,tags:$('tags').value,note:$('note').value,burst:+$('burst').value,light:$('lt').checked}}
$('sc').onchange=fill;
$('snap').onclick=async()=>{$('snap').disabled=true;$('msg').textContent='Đang chụp…';await api('/api/photo',body());$('snap').disabled=false};
$('rec').onclick=()=>api('/api/start',body());$('stop').onclick=()=>api('/api/stop');
$('unlock').onclick=()=>{if(confirm('Nhả khoá ngăn 1 trong 5 giây?'))api('/api/unlock')};
$('lon').onclick=()=>api('/api/light',{on:true});$('loff').onclick=()=>api('/api/light',{on:false});
async function refresh(){try{const s=await(await fetch('/api/state',{cache:'no-store'})).json();
 $('ses').textContent=`phiên ${s.session} (${s.split}) · ${s.total} ảnh`;
 $('st').textContent=s.recording?`ĐANG QUAY ${s.recording} · ${s.rec_frames} ảnh`:(s.ready?`Live ${s.fps} FPS`:`Camera: ${s.error||'đang kết nối'}`);
 $('st').style.background=s.recording?'#7a1f1f':(s.ready?'#1c4a35':'#5a4a1a');
 const e=s.esp32;$('espbtn').style.display=e?'flex':'none';
 $('esp').textContent=!e?'Không điều khiển đèn/khoá (chạy --no-pause hoặc không thấy ESP32)':(e.online?`Cửa 1: ${e.door1_open?'MỞ':'đóng'} · Đèn: ${e.light?'bật':'tắt'}`:'ESP32 DevKit offline')+(e&&e.msg?' · '+e.msg:'');
 $('rec').disabled=!!s.recording||!s.ready||s.busy;$('stop').disabled=!s.recording;$('snap').disabled=!!s.recording||!s.ready||s.busy;
 $('prog').innerHTML=SC.map(x=>{const n=s.done[x.id]||0;return`<tr><td>${x.id}</td><td>${x.title}</td><td class="n ${n>=x.target?'full':''}">${n}/${x.target}</td></tr>`}).join('');
 if(s.ready&&!s.busy&&!s.recording)camStale();   // Pi có hình mà trình duyệt không nhận được
}catch(err){$('st').textContent='Mất kết nối với Pi'}}
fetch('/api/scenarios').then(r=>r.json()).then(d=>{SC=d;$('sc').innerHTML=SC.map(s=>`<option value="${s.id}">${s.group||''} · ${s.id} · ${s.title}</option>`).join('');fill();refresh()});
setInterval(refresh,1000);
// Live: lấy từng khung bằng một yêu cầu riêng (Pi giữ yêu cầu tới khi có khung mới, tối đa 2 s).
// Thay cho <img src=preview.mjpg>: luồng MJPEG trong <img> của Edge từng tắt đen giữa chừng và chỉ
// hồi lại khi F5. Ở đây một yêu cầu hỏng thì yêu cầu sau vẫn chạy, hình tự hồi lại.
let camSeq=-1,camUrl=null,camOk=Date.now();const sleep=ms=>new Promise(r=>setTimeout(r,ms));
async function camLoop(){for(;;){try{
 const r=await fetch('/api/frame.jpg?after='+camSeq,{cache:'no-store'});if(!r.ok)throw 0;
 const sq=+(r.headers.get('X-Seq')||-1);const u=URL.createObjectURL(await r.blob());
 const im=new Image();im.src=u;await im.decode();$('cam').src=u;if(camUrl)URL.revokeObjectURL(camUrl);
 camUrl=u;if(sq>camSeq)camOk=Date.now();else await sleep(150);camSeq=sq;
}catch(e){await sleep(500)}}}
camLoop();
function camStale(){if(Date.now()-camOk>3000){$('st').textContent='Mất hình '+Math.round((Date.now()-camOk)/1000)+' s, đang nối lại…';$('st').style.background='#5a4a1a'}}
</script></html>"""


def make_handler(rec, devkit):
    page = (PAGE.replace("%CLASSES%", json.dumps(CLASSES))
                .replace("%CLASSVN%", json.dumps(CLASS_VN, ensure_ascii=False))).encode("utf-8")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json; charset=utf-8", headers=None):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            p = urlparse(self.path).path
            if p == "/":
                self._send(200, page, "text/html; charset=utf-8")
            elif p == "/api/state":
                self._send(200, rec.state())
            elif p == "/api/scenarios":
                self._send(200, rec.scenarios)
            elif p == "/api/frame.jpg":
                # ?after=<seq>: chờ tối đa 2 s cho khung mới hơn (trang web dùng để xem live).
                # Không có after: trả ngay khung mới nhất (khay.py frame).
                after = parse_qs(urlparse(self.path).query).get("after", [None])[0]
                if after is not None and after.lstrip("-").isdigit():
                    seq, jpeg = rec.wait_frame(int(after), timeout=2)
                else:
                    with rec.cond:
                        seq, jpeg = rec.seq, rec.latest
                if jpeg:
                    self._send(200, jpeg, "image/jpeg", {"X-Seq": str(seq)})
                else:
                    self._send(503, {"error": "Chưa có hình."})
            elif p == "/api/check":
                try:
                    self._send(200, rec.check())
                except ValueError as exc:
                    self._send(400, {"error": str(exc)})
            elif p == "/api/check.jpg":
                if rec.check_jpeg:
                    self._send(200, rec.check_jpeg, "image/jpeg")
                else:
                    self._send(404, {"error": "Gọi /api/check trước."})
            elif p == "/preview.mjpg":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                seq = -1
                try:
                    while not rec.stop_event.is_set():
                        seq, jpeg = rec.wait_frame(seq)
                        if jpeg:
                            self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                             + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
                except OSError as exc:
                    print(f"preview.mjpg đứt: {exc!r}", file=sys.stderr, flush=True)
            else:
                self._send(404, {"error": "Không có đường dẫn này."})

        def do_POST(self):
            p = urlparse(self.path).path
            try:
                n = int(self.headers.get("Content-Length") or 0)
                data = json.loads(self.rfile.read(n) or b"{}")
                if p == "/api/photo":
                    self._send(200, rec.take_photos(data))
                elif p == "/api/start":
                    self._send(200, rec.start_clip(data))
                elif p == "/api/stop":
                    self._send(200, rec.stop_clip())
                elif p == "/api/discard":
                    self._send(200, rec.discard(data.get("images", [])))
                elif p in ("/api/unlock", "/api/light"):
                    if not devkit or not devkit.online():
                        raise ValueError("Không điều khiển được ESP32 DevKit.")
                    if p == "/api/unlock":
                        devkit.unlock(1)
                        self._send(200, {"message": "Đã gửi lệnh nhả khoá ngăn 1 (5 giây)."})
                    else:
                        devkit.light(bool(data.get("on")))
                        self._send(200, {"message": "Đã gửi lệnh đèn."})
                else:
                    self._send(404, {"error": "Không có đường dẫn này."})
            except (ValueError, json.JSONDecodeError, serial.SerialException, OSError) as exc:
                self._send(400, {"error": str(exc)})

    return H



def tailscale_ip():
    """IP Tailscale (IPv4) của máy này, None nếu không có Tailscale."""
    import subprocess
    try:
        out = subprocess.run(["tailscale", "ip", "-4"], capture_output=True, text=True, timeout=3).stdout
        return out.split()[0] if out.split() else None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description="Quay dataset camera khay ngăn 1 (ESP32-S3).")
    ap.add_argument("--session", required=True, help="tên phiên, ví dụ S04 (mỗi ngày/đợt quay một phiên)")
    ap.add_argument("--split", choices=["train", "val", "test"], required=True,
                    help="phiên này dùng cho tập nào; val/test nên quay khác ngày với train")
    ap.add_argument("--out", default=str(REPO / "training" / "objects" / "dataset" / "raw"))
    ap.add_argument("--scenarios", default=str(HERE / "scenarios.json"))
    ap.add_argument("--host", default=os.environ.get("TRAY_UI_HOST") or tailscale_ip() or "127.0.0.1",
                    help="IP để mở giao diện (mặc định IP Tailscale của máy, không có thì 127.0.0.1)")
    ap.add_argument("--http-port", type=int, default=8765)
    ap.add_argument("--cam-port", default=None, help="cổng camera, mặc định tự dò 303a:1001")
    ap.add_argument("--esp32-port", default=None)
    ap.add_argument("--no-pause", action="store_true",
                    help="không tạm dừng service (khi đó không bật đèn/mở khoá được, và service có thể chụp chen)")
    args = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,24}", args.session):
        sys.exit("Tên phiên chỉ gồm chữ, số, _ hoặc -.")

    pauser = ServicePause()
    devkit = None
    if not args.no_pause:
        pauser.pause()
        atexit.register(pauser.resume)
        devkit = DevKit(args.esp32_port)
        try:
            if devkit.start():
                print(f"ESP32 DevKit: {devkit.port}")
            else:
                print("Không thấy ESP32 DevKit, quay không có đèn.")
                devkit = None
        except (serial.SerialException, OSError) as exc:
            print(f"Không mở được ESP32 DevKit ({exc}), quay không có đèn.")
            devkit = None

    def bye(*_):
        raise KeyboardInterrupt
    # Chạy nền từ shell không tương tác (nohup ... &, run_in_background) thì SIGINT bị bỏ qua sẵn,
    # kill -INT không dừng được script (thấy trên Pi 30/11). Luôn bắt SIGINT.
    signal.signal(signal.SIGINT, bye)
    for name in ("SIGTERM", "SIGHUP"):   # SIGHUP: SSH bị ngắt (không có trên Windows)
        sig = getattr(signal, name, None)
        if sig is not None and signal.getsignal(sig) is not signal.SIG_IGN:   # chạy bằng nohup thì giữ bỏ qua
            signal.signal(sig, bye)

    rec = Recorder(args, devkit)
    rec.thread.start()
    try:
        server = ThreadingHTTPServer((args.host, args.http_port), make_handler(rec, devkit))
    except OSError:
        print(f"Không nghe được {args.host}, chuyển sang 127.0.0.1")
        server = ThreadingHTTPServer(("127.0.0.1", args.http_port), make_handler(rec, devkit))
    server.daemon_threads = True
    print(f"Giao diện: http://{server.server_address[0]}:{args.http_port}")
    print(f"Lưu tại: {rec.session_dir}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        rec.stop_clip()
        rec.stop_event.set()
        server.server_close()
        if devkit:
            devkit.close()
        pauser.resume()
        rows = rec._manifest_rows()
        print(f"Phiên {args.session}: {len(rows)} ảnh trong manifest.")


if __name__ == "__main__":
    main()
