"""Chụp khay ngăn 1 và nhận diện loại đồ bằng YOLO.

Mỗi lần cửa ngăn 1 đóng ổn định (DoorMonitorService phát DOOR_SETTLED_CLOSED),
hoặc admin bấm chụp thử:

    bật đèn khay → chờ đèn và phơi sáng ổn định → chụp 1 ảnh qua USB
    → tắt đèn → thu ảnh về 800×600 → YOLO → lưu ảnh và kết quả vào DB

Model được train trên ảnh 800×600 của luồng xem trực tiếp, còn lệnh CAP của
camera trả ảnh 1600×1200, nên phải thu nhỏ trước khi nhận diện.

Kết quả chỉ dùng để biết LOẠI đồ đang có trong ngăn. Số lượng lấy ra / bỏ vào
do người dùng tự khai ở kiosk (SharedStockService).
"""

import importlib.util
import os
import queue
import threading
import time
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from app.services import foreign_object_service
from app.services.event_service import Event, EventBus
from app.services.tray_cam_client import TrayCamClient, find_port


class _ObjectParts:
    """Các khối liền khác nền (ảnh 800×600) và tên vật đăng ký YOLO nhận ở hộp chạm vào mỗi khối."""

    BASE = ("but_bi", "so_tay", "bang_keo", "kep_giay", "hop_ghim")

    def __init__(self, found, detections, scale):
        self.changed = found.get("changed")
        self.labels = None
        self.boxes = []
        if self.changed is None:
            return
        for det in detections:
            name = str(det.get("name", ""))
            if not name or name in self.BASE or name.startswith("slot_"):
                continue
            box = np.zeros(self.changed.shape, np.uint8)
            poly = np.round(np.asarray(det["poly"], dtype=np.float64) * scale).astype(np.int32)
            cv2.fillConvexPoly(box, poly, 1)
            self.boxes.append((name, box > 0))

    def component_of(self, region):
        """(mặt nạ khối liền chứa vùng, [(tên vật đăng ký, phần khối nằm trong hộp của nó)]) hoặc
        (None, [])."""
        if self.changed is None or not self.boxes:
            return None, []
        if self.labels is None:
            _n, self.labels = cv2.connectedComponents(self.changed)
        ids = np.unique(self.labels[region])
        ids = ids[ids > 0]
        if not len(ids):
            return None, []
        comp = np.isin(self.labels, ids)
        inside = [(name, box & comp) for name, box in self.boxes]
        return comp, [(name, part) for name, part in inside if part.any()]


class TrayEvent:
    SCAN_STARTED = "TRAY_SCAN_STARTED"
    SCAN_COMPLETED = "TRAY_SCAN_COMPLETED"


class TrayCameraService:
    """Chụp 1 ảnh mỗi lần được yêu cầu; không bao giờ chặn thread đọc serial."""

    # Kích thước ảnh lúc train (dataset quay ở 800×600)
    MODEL_FRAME_SIZE = (800, 600)
    # Giây chờ sau khi bật đèn: relay đóng + camera chỉnh phơi sáng
    LIGHT_SETTLE = 0.8
    # Giây chờ ESP32 báo đèn đã sáng (LIGHT_STATE/PONG) trước khi chụp
    LIGHT_CONFIRM = 2.0
    # Xem trực tiếp: dừng luồng khi không ai hỏi khung mới quá PREVIEW_IDLE giây;
    # trong lúc xem, đèn được giữ sáng (gia hạn PREVIEW_LIGHT_HOLD giây mỗi lần).
    PREVIEW_IDLE = 3.0
    PREVIEW_LIGHT_HOLD = 8.0
    DEFAULT_CONF = 0.5

    _instance = None
    _instance_lock = threading.Lock()

    def __new__(cls):
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self._app = None
        self._bus = EventBus()
        self._queue = queue.Queue(maxsize=1)
        self._running = False
        self._thread = None
        self._lock = threading.Lock()
        self._latest_result = {"status": "idle", "slot_number": 1}
        self._latest_jpeg = None
        self._busy = False
        self._detector = None
        self._detector_error = None
        self._detector_mtime = None
        self._reference_result = None
        self._foreign_cache = (None, None)   # (mtime ảnh khay trống, bộ phát hiện)
        self._detector_key = None            # (đường dẫn, mtime) của model đang nạp
        self._bad_sent_model = None          # (đường dẫn, mtime) model laptop gửi mà nạp hỏng
        self._register_results = {}          # mã vật -> kết quả lần chụp đăng ký gần nhất
        # Đèn khay có hai lý do để sáng: mở ngăn 1 (sáng tới _light_until) và đang
        # chụp (_scan_light). Tắt khi không còn lý do nào. _light_state là trạng thái
        # đã gửi xuống ESP32 lần cuối.
        self._light_lock = threading.RLock()
        self._light_until = 0.0
        self._scan_light = False
        self._light_state = False
        self._light_timer = None
        # Luồng xem trực tiếp (trang chụp ảnh đăng ký vật). Chạy trong worker để
        # không tranh cổng USB với lượt chụp; có lượt chụp thì dừng luồng ngay.
        self._preview_cond = threading.Condition()
        self._preview_wanted_at = 0.0
        self._preview_seq = 0
        self._preview_jpeg = None
        self._preview_error = None

    def start(self, app):
        from app.services.door_monitor_service import DoorEvent
        from app.services.esp32_service import Esp32Event

        if self._running:
            return
        self._app = app
        self._bus.subscribe(DoorEvent.SETTLED_CLOSED, self._on_door_closed)
        self._bus.subscribe(Esp32Event.LIGHT_CHANGED, self._on_light_changed)
        self._running = True
        self._thread = threading.Thread(
            target=self._worker_loop, name="TrayCameraWorker", daemon=True
        )
        self._thread.start()
        self._safe_verify(self._start_verify, None)
        print("[TrayCameraService] Đã khởi động, chờ cửa ngăn 1 đóng.")

    def stop(self):
        from app.services.door_monitor_service import DoorEvent
        from app.services.esp32_service import Esp32Event

        if not self._running:
            return
        self._running = False
        try:
            self._bus.unsubscribe(DoorEvent.SETTLED_CLOSED, self._on_door_closed)
            self._bus.unsubscribe(Esp32Event.LIGHT_CHANGED, self._on_light_changed)
        except ValueError:
            pass
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread:
            self._thread.join(timeout=3)
        self._thread = None
        with self._light_lock:
            if self._light_timer is not None:
                self._light_timer.cancel()
                self._light_timer = None

    @property
    def _instance_path(self):
        """Đọc từ app mỗi lần dùng (test và triển khai có thể đổi instance_path)."""
        return self._app.instance_path if self._app is not None else None

    @property
    def running(self):
        return self._running

    @property
    def busy(self):
        return self._busy

    def _on_door_closed(self, event):
        try:
            slot_number = int(event.data.get("slot_number", 0))
        except (TypeError, ValueError):
            return
        if slot_number == 1:
            self.request_scan(source="door_closed",
                              session_id=event.data.get("session_id"))

    def request_scan(self, source="manual", session_id=None):
        """Xếp 1 lượt chụp, trả mã lượt; None nếu đang tắt hoặc đang bận."""
        if not self._running:
            return None
        scan_id = uuid.uuid4().hex
        job = {"scan_id": scan_id, "source": source, "session_id": session_id,
               "requested_at": time.time()}
        try:
            self._queue.put_nowait(job)
        except queue.Full:
            return None
        return scan_id

    def request_reference(self):
        """Xếp lượt chụp ảnh khay TRỐNG làm nền để phát hiện vật lạ.

        Admin phải lấy hết đồ ra trước. Trả mã lượt; None nếu đang tắt hoặc bận.
        """
        if not self._running:
            return None
        job = {"scan_id": uuid.uuid4().hex, "kind": "reference", "source": "reference",
               "session_id": None, "requested_at": time.time()}
        try:
            self._queue.put_nowait(job)
        except queue.Full:
            return None
        return job["scan_id"]

    def request_register_photo(self, item_key, wait=5.0):
        """Xếp lượt chụp một ảnh đăng ký vật. Chờ tối đa `wait` giây nếu camera đang bận
        (vd. lượt chụp tự động khi cửa vừa đóng). Trả mã lượt hoặc None."""
        if not self._running:
            return None
        job = {"scan_id": uuid.uuid4().hex, "kind": "register", "item_key": item_key,
               "source": "register", "session_id": None, "requested_at": time.time()}
        try:
            self._queue.put(job, timeout=max(0.0, float(wait)))
        except queue.Full:
            return None
        with self._lock:
            self._register_results[item_key] = {"status": "pending", "scan_id": job["scan_id"]}
        return job["scan_id"]

    def register_result(self, item_key):
        with self._lock:
            r = self._register_results.get(item_key)
            return dict(r) if r else None

    def reference_info(self):
        """Ảnh khay trống đã lưu chưa, lưu lúc nào, và kết quả lần chụp nền gần nhất."""
        info = {"exists": False, "saved_at": None, "last": None}
        if self._instance_path:
            path = foreign_object_service.reference_path(self._instance_path)
            if os.path.isfile(path):
                info["exists"] = True
                info["saved_at"] = datetime.fromtimestamp(
                    os.path.getmtime(path)).astimezone().isoformat()
        with self._lock:
            info["last"] = dict(self._reference_result) if self._reference_result else None
        return info

    def preview_frame(self, after=0, timeout=2.0):
        """Khung xem trực tiếp mới hơn `after`. Gọi hàm này là báo "đang có người xem",
        worker sẽ bật luồng video. Trả (seq, jpeg, lỗi); jpeg None nếu chưa có khung mới."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._preview_cond:
            self._preview_wanted_at = time.monotonic()
            while self._preview_seq <= after and self._preview_error is None:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                self._preview_cond.wait(left)
            if self._preview_seq > after:
                return self._preview_seq, self._preview_jpeg, None
            return self._preview_seq, None, self._preview_error

    def _preview_wanted(self):
        return time.monotonic() - self._preview_wanted_at < self.PREVIEW_IDLE

    def _set_preview(self, jpeg=None, error=None):
        with self._preview_cond:
            if jpeg is not None:
                self._preview_seq += 1
                self._preview_jpeg = jpeg
            self._preview_error = error
            self._preview_cond.notify_all()

    def _run_preview(self):
        """Phát luồng video tới khi không còn ai xem hoặc có lượt chụp xếp hàng."""
        client = None
        try:
            client = TrayCamClient()
            client.start_stream()
            last_light = 0.0
            while self._running and self._queue.empty() and self._preview_wanted():
                if time.monotonic() - last_light > 3.0:
                    self.hold_light(self.PREVIEW_LIGHT_HOLD)
                    last_light = time.monotonic()
                self._set_preview(jpeg=client.read_frame())
        except Exception as exc:
            self._set_preview(error=f"Không xem được camera khay: {exc}")
            print(f"[TrayCameraService] Lỗi xem trực tiếp: {exc}")
            time.sleep(1.0)     # đừng mở lại cổng liên tục khi camera lỗi
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass

    def latest_result(self):
        with self._lock:
            return dict(self._latest_result)

    def latest_image(self):
        with self._lock:
            return self._latest_jpeg

    def status(self):
        """Ảnh chụp trạng thái cho trang quản trị."""
        model_path = self._model_path()
        try:
            port = find_port()
        except Exception:
            port = None
        return {
            "running": self._running,
            "busy": self._busy,
            "port": port,
            "model_path": str(model_path),
            "model_available": model_path.is_file(),
            "model_error": self._detector_error,
            "conf": self._conf(),
            "reference": self.reference_info(),
        }

    # ------------------------------------------------------------------ #
    #  Worker
    # ------------------------------------------------------------------ #

    def _worker_loop(self):
        while self._running:
            try:
                job = self._queue.get(timeout=0.2)
            except queue.Empty:
                if self._preview_wanted():
                    self._run_preview()
                continue
            if job is None:
                continue
            self._busy = True
            # Cả nhánh lỗi cũng cần app context: _finish() ghi lần chụp hỏng vào DB.
            # Trước đây nhánh lỗi nằm ngoài context nên lần chụp hỏng không được
            # lưu ("Working outside of application context", thấy trên Pi 27/11).
            ctx = self._app.app_context()
            ctx.push()
            try:
                if job.get("kind") == "reference":
                    self._process_reference(job)
                elif job.get("kind") == "register":
                    self._process_register(job)
                else:
                    self._process_scan(job)
            except Exception as exc:
                if job.get("kind") == "register":
                    with self._lock:
                        self._register_results[job["item_key"]] = {
                            "status": "error", "scan_id": job["scan_id"],
                            "reason": f"Lỗi chụp ảnh: {exc}"}
                    print(f"[TrayCameraService] Lỗi chụp ảnh đăng ký vật: {exc}")
                elif job.get("kind") == "reference":
                    self._set_reference_result({
                        "status": "error", "error": str(exc),
                        "at": datetime.now().astimezone().isoformat()})
                    print(f"[TrayCameraService] Lỗi chụp ảnh khay trống: {exc}")
                else:
                    failure = {
                        "scan_id": job["scan_id"],
                        "slot_number": 1,
                        "source": job["source"],
                        "session_id": job.get("session_id"),
                        "status": "error",
                        "error": str(exc),
                        "completed_at": datetime.now().astimezone().isoformat(),
                    }
                    self._finish(failure, None, job)
                    print(f"[TrayCameraService] Lỗi xử lý ảnh: {exc}")
            finally:
                try:
                    ctx.pop()
                except Exception:
                    pass
                self._busy = False
                self._queue.task_done()

    # ------------------------------------------------------------------ #
    #  Đèn khay
    # ------------------------------------------------------------------ #

    def hold_light(self, seconds):
        """Bật đèn khay trong `seconds` giây (gia hạn nếu đang sáng), rồi tự tắt.

        Dùng khi mở ngăn 1. Không cần camera khay đang chạy, chỉ cần ESP32.
        """
        with self._light_lock:
            self._light_until = max(self._light_until, time.monotonic() + float(seconds))
            self._sync_light()
            self._schedule_light_check()

    def _on_light_changed(self, event):
        """ESP32 báo đèn đổi trạng thái. Relay ngắt khoá (5 s sau khi mở) làm USB
        rớt và ESP32 tắt đèn giữa chừng 30 s giữ sáng (user báo 9/12: đèn sáng vài
        giây rồi tắt): thấy đèn tắt mà Pi còn muốn sáng thì bật lại. Chạy ở luồng
        riêng vì callback này nằm trên luồng đọc serial."""
        def resync():
            from app.services.esp32_service import ESP32Service

            # Sự kiện đến từ PONG đầu tiên sau khi nối lại, lúc đó ESP32Service
            # chưa tính là online nên lệnh đèn sẽ bị bỏ: chờ online rồi mới gửi.
            ESP32Service().wait_online()
            with self._light_lock:
                self._sync_light()

        threading.Thread(target=resync, name="TrayLightResync", daemon=True).start()

    def light_status(self):
        with self._light_lock:
            left = max(0.0, self._light_until - time.monotonic())
            return {"on": self._light_state, "hold_left": round(left, 1),
                    "scanning": self._scan_light}

    def _set_scan_light(self, on):
        with self._light_lock:
            self._scan_light = bool(on)
            self._sync_light()
            return self._light_state

    @staticmethod
    def _real_light():
        """Đèn thật theo ESP32 (PONG/LIGHT_STATE): True/False, None nếu chưa biết."""
        from app.services.esp32_service import ESP32Service

        try:
            return ESP32Service().is_light_on()
        except Exception:
            return None

    def _sync_light(self):
        """Gửi bật/tắt xuống ESP32 khi đèn thật khác trạng thái mong muốn. Gọi
        trong _light_lock.

        So với đèn thật ESP32 báo về, không chỉ với _light_state Pi tự nhớ: relay
        ngắt khoá làm USB rớt, ESP32 khởi động lại và tắt đèn trong khi Pi vẫn nhớ
        là đèn sáng, nên lúc đóng cửa không gửi lệnh bật và chụp ra ảnh đen
        (Pi 9/12/2026, 2/3 lần chụp).
        """
        from app.services.esp32_service import ESP32Service

        want = self._scan_light or time.monotonic() < self._light_until
        real = self._real_light()
        current = self._light_state if real is None else real
        if want == current:
            self._light_state = want
            return
        try:
            sent = ESP32Service().set_light(want)
        except Exception as exc:
            print(f"[TrayCameraService] Lỗi gửi lệnh đèn: {exc!r}")
            sent = False
        if sent:
            self._light_state = want
        elif not want:
            # Không gửi được lệnh tắt (ESP32 mất kết nối): firmware tự tắt đèn sau
            # 60 s hoặc khi watchdog nhả, nên coi như đã tắt.
            self._light_state = False

    def _schedule_light_check(self):
        """Hẹn giờ kiểm lại lúc hết hạn giữ đèn. Gọi trong _light_lock."""
        if self._light_timer is not None:
            self._light_timer.cancel()
            self._light_timer = None
        delay = self._light_until - time.monotonic()
        if delay <= 0:
            return
        timer = threading.Timer(delay + 0.05, self._on_light_timer)
        timer.daemon = True
        self._light_timer = timer
        timer.start()

    def _on_light_timer(self):
        with self._light_lock:
            self._light_timer = None
            self._sync_light()
            if time.monotonic() < self._light_until:
                self._schedule_light_check()

    def _capture(self):
        """Bật đèn, chụp 1 ảnh JPEG, rồi tắt đèn ngay (kể cả khi chụp lỗi).

        User 28/11: cửa đóng thì bật đèn để chụp, chụp xong tắt luôn, kể cả khi
        đèn đang sáng dở 30 giây do vừa mở ngăn 1. Firmware tự tắt đèn sau 60 s
        nếu Pi không gửi lệnh tắt.
        """
        light_used = self._light_on_for_capture()
        try:
            if light_used:
                time.sleep(self.LIGHT_SETTLE)
            else:
                print("[TrayCameraService] Đèn khay không bật được (ESP32 không phản "
                      "hồi hoặc báo đèn tắt), ảnh chụp có thể tối.")
            with TrayCamClient() as camera:
                return camera.capture(), light_used
        finally:
            with self._light_lock:
                self._light_until = 0.0
                self._set_scan_light(False)
                self._schedule_light_check()

    def _light_on_for_capture(self):
        """Bật đèn và chờ ESP32 xác nhận đèn sáng. Trả True nếu đèn đã sáng (hoặc
        đã gửi lệnh mà firmware không báo trạng thái đèn)."""
        from app.services.esp32_service import ESP32Service

        esp32 = ESP32Service()
        if not esp32.is_online():
            # USB vừa rớt (relay ngắt khoá): chờ nối lại rồi mới bật đèn
            esp32.wait_online()
        sent = self._set_scan_light(True)
        deadline = time.monotonic() + self.LIGHT_CONFIRM
        resent = False
        while True:
            real = self._real_light()
            if real is True:
                return True
            if real is None:
                return bool(sent)
            if time.monotonic() >= deadline:
                return False
            if not resent and time.monotonic() >= deadline - self.LIGHT_CONFIRM / 2:
                with self._light_lock:
                    self._sync_light()      # đèn vẫn tắt: gửi lại lệnh bật
                resent = True
            time.sleep(0.05)

    def _process_scan(self, job):
        started = time.perf_counter()
        self._bus.publish(Event(TrayEvent.SCAN_STARTED, {
            "scan_id": job["scan_id"], "slot_number": 1, "source": job["source"]
        }))

        jpeg, light_used = self._capture()

        frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError("Đã nhận JPEG nhưng OpenCV không giải mã được ảnh.")

        result = {
            "scan_id": job["scan_id"],
            "slot_number": 1,
            "source": job["source"],
            "session_id": job.get("session_id"),
            "status": "captured",
            "width": int(frame.shape[1]),
            "height": int(frame.shape[0]),
            "image_bytes": len(jpeg),
            "light_used": bool(light_used),
            "counts": None,
            "detections": None,
            "foreign": None,
            "model_path": None,
            "completed_at": datetime.now().astimezone().isoformat(),
        }

        detector, model_path, detector_error = self._load_detector()
        if detector is None:
            result["status"] = "captured_model_unavailable"
            result["model_error"] = detector_error
        else:
            model_frame = self._to_model_frame(frame)
            detections = detector.detect(model_frame, conf=self._conf())
            registration = self._registration_on()
            if registration:
                detections = self._safe(lambda: self._reg().filter_detections(detections), detections)
            rejected = []
            if self._verify_on():
                detections, rejected = self._safe_verify(
                    lambda: self._verifier().split(model_frame, detections), (detections, []))
            foreign = self._check_foreign(model_frame, detections, frame if registration else None)
            counts = Counter(item["name"] for item in detections)
            for found in foreign.pop("registered", None) or []:
                counts[found["key"]] += 1
            result["status"] = "counted"
            result["model_path"] = str(model_path)
            result["counts"] = {str(name): int(count) for name, count in counts.items()}
            result["detections"] = [
                {
                    "class_id": int(item["cls"]),
                    "name": str(item["name"]),
                    "confidence": round(float(item["conf"]), 4),
                    "center": [round(float(item["cx"]), 1), round(float(item["cy"]), 1)],
                }
                for item in detections
            ] + [
                {"class_id": -1, "name": f["key"], "confidence": f["cos"], "center": f["center"],
                 "source": "nhan_tam", "inliers": f["inliers"]}
                for f in self._last_registered
            ]
            result["foreign"] = foreign
            if rejected:
                # hộp YOLO không qua lớp xác minh món mẫu (món khác hãng): không đếm, chỉ ghi lại để xem
                result["verify_rejected"] = [
                    {"name": str(item["name"]), "confidence": round(float(item["conf"]), 4),
                     "center": [round(float(item["cx"]), 1), round(float(item["cy"]), 1)],
                     **(item.get("verify") or {})}
                    for item in rejected
                ]
                print(f"[TrayCameraService] Không đếm {len(rejected)} món khác hãng: "
                      f"{[r['name'] for r in result['verify_rejected']]}")
            if registration and self._last_registered:
                self._safe(lambda: self._reg().note_seen(
                    {f["key"]: 1 for f in self._last_registered}), None)

        result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 1)
        self._finish(result, jpeg, job)
        if result["status"] == "counted":
            print(f"[TrayCameraService] Ngăn 1 đang có: {result['counts']}")
            self._alert_foreign(result.get("foreign"))
        else:
            print(f"[TrayCameraService] Đã chụp ảnh; YOLO chưa chạy: {result['model_error']}")

    # ------------------------------------------------------------------ #
    #  Vật lạ (so với ảnh khay trống)
    # ------------------------------------------------------------------ #

    def _foreign_detector(self):
        """Bộ phát hiện dựng từ ảnh khay trống; nạp lại khi file đổi."""
        path = foreign_object_service.reference_path(self._instance_path)
        if not os.path.isfile(path):
            self._foreign_cache = (None, None)
            return None
        mtime = os.path.getmtime(path)
        if self._foreign_cache[0] != mtime:
            self._foreign_cache = (
                mtime, foreign_object_service.load_detector(self._instance_path))
        return self._foreign_cache[1]

    @staticmethod
    def _min_foreign_area():
        """Thứ tự ưu tiên: biến môi trường TRAY_FOREIGN_MIN_AREA > trang Cấu hình > mặc định."""
        default = foreign_object_service.ForeignObjectDetector.MIN_AREA
        if "TRAY_FOREIGN_MIN_AREA" in os.environ:
            try:
                return max(int(os.environ["TRAY_FOREIGN_MIN_AREA"]), 100)
            except ValueError:
                return default
        return TrayCameraService._config_number("tray_foreign_min_area", default)

    @staticmethod
    def _config_number(key, fallback):
        try:
            from app.services.system_config_service import SystemConfigService
            return SystemConfigService.number(key, fallback)
        except Exception:
            return fallback

    def _check_foreign(self, model_frame, detections, full_frame=None):
        """Dict {status, items}; không bao giờ làm hỏng lượt đếm nếu bước này lỗi.

        full_frame khác None (đang bật đăng ký vật): mỗi vùng lạ được đưa qua bộ nhận tạm; vùng nào
        khớp vật đăng ký thì chuyển sang khoá "registered" thay vì báo vật lạ.
        """
        self._last_registered = []
        try:
            detector = self._foreign_detector()
            if detector is None:
                return {"status": foreign_object_service.ForeignStatus.NO_REFERENCE,
                        "items": []}

            target_w, target_h = foreign_object_service.ForeignObjectDetector.FRAME_SIZE
            h, w = model_frame.shape[:2]
            sx, sy = target_w / w, target_h / h
            known = [{"poly": np.asarray(item["poly"], dtype=np.float64) * (sx, sy)}
                     for item in detections]
            use_reg = full_frame is not None and self._safe(
                lambda: self._reg().recognition_ready(), False)
            found = detector.find(model_frame, known, min_area=self._min_foreign_area(),
                                  return_mask=use_reg)
            items, registered = [], []
            parts = _ObjectParts(found, detections, (sx, sy)) if use_reg else None
            for rank, item in enumerate(found["foreign"], start=1):
                hit = None
                region = found["mask"] == rank if use_reg else None
                if use_reg:
                    hit = self._safe(lambda: self._reg().identify(full_frame, None, region), None)
                if not hit and parts is not None and self._is_part_of_detected(full_frame, parts, region):
                    continue        # mẩu thò ra ngoài hộp YOLO của chính vật đó, không phải vật lạ
                if hit:
                    registered.append({"key": hit[0], "cos": round(float(hit[1]), 3),
                                       "inliers": int(hit[2]), "bbox": item["bbox"],
                                       "center": item["center"]})
                else:
                    items.append({"bbox": item["bbox"], "area": item["area"]})
            self._last_registered = registered
            out = {"status": found["status"], "items": items}
            if registered:
                out["registered"] = registered
            return out
        except Exception as exc:
            print(f"[TrayCameraService] Lỗi kiểm tra vật lạ: {exc!r}")
            return {"status": "error", "items": []}

    # mẩu thừa phải nhỏ hơn hẳn cả khối thì mới được coi là một phần của vật YOLO đã nhận
    PART_MAX_SHARE = 0.4
    # ghép mẩu vào mà cos tụt quá mức này so với riêng phần trong hộp thì mẩu không thuộc vật.
    # Đo 10/12 trên tủ: chỉ có cái lược thì cos tăng 0,003-0,026; băng keo đen dính sát lược thì
    # tụt 0,133-0,139.
    PART_COS_DROP = 0.03

    def _is_part_of_detected(self, full_frame, parts, region):
        """Vùng lạ có phải mẩu thò ra ngoài hộp YOLO của một vật đăng ký đã được nhận không.

        Lỗi thật 10/12: model laptop train cho vật mới khoanh lệch, đầu cái lược nằm ngoài hộp nên bị
        báo vật lạ; đưa riêng mẩu đó qua bộ nhận tạm thì không khớp vì chỉ là một mảnh. Ở đây lấy cả
        khối liền (vùng khác nền chứa mẩu đó); khối phải chạm hộp YOLO của vật đăng ký, mẩu chiếm
        không quá PART_MAX_SHARE khối, bộ nhận tạm xác nhận cả khối là vật đó, và ghép mẩu vào không
        làm điểm tụt quá PART_COS_DROP so với riêng phần trong hộp (vật lạ dính sát vật đăng ký làm
        điểm tụt rõ, nên vẫn bị báo)."""
        comp, inside = parts.component_of(region)
        if comp is None or not inside:
            return False
        if region.sum() > self.PART_MAX_SHARE * comp.sum():
            return False
        reg = self._reg()
        for name, part in inside:
            whole = self._safe(lambda: reg.score_region(full_frame, comp, name), None)
            if not whole or not whole[0]:
                continue
            alone = self._safe(lambda: reg.score_region(full_frame, part, name), None)
            if alone is not None and whole[1] < alone[1] - self.PART_COS_DROP:
                print(f"[TrayCameraService] Mẩu {int(region.sum())} px dính {name} nhưng làm cos tụt "
                      f"{alone[1]:.3f} -> {whole[1]:.3f}: vật lạ.")
                continue
            print(f"[TrayCameraService] Mẩu {int(region.sum())} px ngoài hộp YOLO là một phần của {name} "
                  f"(cos {whole[1]:.3f}, riêng phần trong hộp {alone[1] if alone else float('nan'):.3f}), "
                  "không báo vật lạ.")
            return True
        return False

    def _alert_foreign(self, foreign):
        if not foreign or not foreign.get("items"):
            return
        if self._registration_on() and self._safe(lambda: self._reg().capture_active(), False):
            # Admin đang chụp ảnh đăng ký vật: vật đặt trong khay là vật đang đăng ký, không báo
            return
        try:
            from app.enums.alert import AlertLevel
            from app.services.alert_service import AlertService

            AlertService.create_alert_throttled(
                "tray_foreign", 120,
                "Phát hiện vật lạ trong ngăn chung",
                f"Camera khay thấy {len(foreign['items'])} vật lạ (không thuộc danh mục "
                "được phép). Kiểm tra lại ngăn 1.",
                AlertLevel.WARNING)
        except Exception as exc:
            print(f"[TrayCameraService] Không tạo được cảnh báo vật lạ: {exc!r}")

    def _process_reference(self, job):
        """Chụp ảnh khay trống làm nền. Từ chối nếu YOLO còn thấy món nào trong khay."""
        jpeg, _light_used = self._capture()
        frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError("Đã nhận JPEG nhưng OpenCV không giải mã được ảnh.")
        model_frame = self._to_model_frame(frame)

        detector, _path, _error = self._load_detector()
        if detector is not None:
            leftovers = detector.detect(model_frame, conf=0.25)
            if leftovers:
                names = sorted({str(item["name"]) for item in leftovers})
                self._set_reference_result({
                    "status": "rejected",
                    "error": "Khay chưa trống, camera còn thấy: " + ", ".join(names),
                    "at": datetime.now().astimezone().isoformat()})
                print("[TrayCameraService] Từ chối ảnh khay trống: còn " + ", ".join(names))
                return

        foreign_object_service.save_reference(self._instance_path, model_frame)
        self._foreign_cache = (None, None)
        self._set_reference_result({
            "status": "saved", "error": None,
            "at": datetime.now().astimezone().isoformat()})
        print("[TrayCameraService] Đã lưu ảnh khay trống làm nền phát hiện vật lạ.")

    # ------------------------------------------------------------------ #
    #  Đăng ký vật mới (tính năng thêm, mặc định tắt)
    # ------------------------------------------------------------------ #

    _last_registered = []

    @staticmethod
    def _reg():
        from app.services.registered_item_service import RegisteredItemService
        return RegisteredItemService

    @staticmethod
    def _safe(fn, default):
        """Chạy phần của tính năng đăng ký vật; lỗi thì in log và trả default, không làm hỏng lượt chụp."""
        try:
            return fn()
        except Exception as exc:
            print(f"[TrayCameraService] Lỗi phần đăng ký vật: {exc!r}")
            return default

    def _registration_on(self):
        return self._safe(lambda: self._reg().enabled(), False)

    # ------------------------------------------------------------------ #
    #  Xác minh món mẫu (tính năng thêm, mặc định tắt)
    # ------------------------------------------------------------------ #

    @staticmethod
    def _verifier():
        from app.services.item_verify_service import ItemVerifyService
        return ItemVerifyService

    @staticmethod
    def _safe_verify(fn, default):
        try:
            return fn()
        except Exception as exc:
            print(f"[TrayCameraService] Lỗi lớp xác minh món mẫu: {exc!r}")
            return default

    def _verify_on(self):
        return self._safe_verify(lambda: self._verifier().enabled() and self._verifier().files_ready(), False)

    def _start_verify(self):
        verifier = self._verifier()
        verifier.cache_dir = str(Path(self._instance_path) / "tray_verify")
        verifier.warmup()

    def _process_register(self, job):
        key = job["item_key"]
        jpeg, _light_used = self._capture()
        frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError("Đã nhận JPEG nhưng OpenCV không giải mã được ảnh.")
        model_frame = self._to_model_frame(frame)
        detector, _path, _error = self._load_detector()
        detections = detector.detect(model_frame, conf=0.25) if detector is not None else []
        target = foreign_object_service.ForeignObjectDetector.FRAME_SIZE
        if model_frame.shape[1::-1] != tuple(target):
            model_frame = cv2.resize(model_frame, tuple(target), interpolation=cv2.INTER_AREA)
        attempt = self._reg().process_photo(key, frame, model_frame, detections,
                                            self._foreign_detector())
        with self._lock:
            self._register_results[key] = dict(attempt, status="done", scan_id=job["scan_id"])
            self._latest_jpeg = jpeg
        print(f"[TrayCameraService] Ảnh đăng ký {key}: "
              + ("đạt" if attempt.get("ok") else f"không đạt ({attempt.get('reason')})"))

    def _set_reference_result(self, result):
        with self._lock:
            self._reference_result = result

    def _to_model_frame(self, frame):
        """Thu ảnh về đúng cỡ lúc train (800×600) nếu camera trả ảnh lớn hơn."""
        target_w, target_h = self.MODEL_FRAME_SIZE
        h, w = frame.shape[:2]
        if w <= target_w and h <= target_h:
            return frame
        scale = min(target_w / w, target_h / h)
        return cv2.resize(frame, (round(w * scale), round(h * scale)),
                          interpolation=cv2.INTER_AREA)

    def _finish(self, result, jpeg, job):
        """Lưu vào DB, cập nhật kết quả mới nhất, phát event."""
        try:
            from app.services.tray_scan_service import TrayScanService
            scan = TrayScanService.save(result, jpeg,
                                        session_id=job.get("session_id"))
            result["db_id"] = scan.id
        except Exception as exc:
            print(f"[TrayCameraService] Không lưu được lần chụp vào DB: {exc!r}")
        self._set_result(result, jpeg)
        self._bus.publish(Event(TrayEvent.SCAN_COMPLETED, dict(result)))

    # ------------------------------------------------------------------ #
    #  Model
    # ------------------------------------------------------------------ #

    def _conf(self):
        """Thứ tự ưu tiên: biến môi trường TRAY_CONF > tray_conf ở trang Cấu hình >
        ngưỡng laptop chọn kèm model đã train > DEFAULT_CONF."""
        try:
            value = float(os.environ.get("TRAY_CONF", TrayCameraService.DEFAULT_CONF))
        except ValueError:
            value = TrayCameraService.DEFAULT_CONF
        if "TRAY_CONF" not in os.environ:
            admin = self._config_number("tray_conf", None)
            if admin is not None:
                value = admin
            elif self._sent_model() is not None:
                # model laptop gửi kèm ngưỡng conf đã chọn trên S04
                sent = self._safe(lambda: self._reg().model_conf(), None)
                if sent is not None:
                    value = sent
        return min(max(value, 0.05), 0.95)

    def _sent_model(self):
        """(đường dẫn, mtime) của model laptop gửi đang được dùng; None nếu không có, tính năng
        đăng ký vật tắt, hoặc file đó đã nạp hỏng (khi đó dùng model gốc)."""
        if not self._registration_on():
            return None
        sent = self._safe(lambda: self._reg().model_path(), None)
        if not sent:
            return None
        try:
            key = (str(Path(sent)), os.path.getmtime(sent))
        except OSError:
            return None
        return None if key == self._bad_sent_model else key

    def _model_path(self):
        configured = os.environ.get("TRAY_MODEL_PATH")
        if configured:
            return Path(configured).expanduser().resolve()
        sent = self._sent_model()
        if sent:
            return Path(sent[0])
        project_root = Path(__file__).resolve().parents[2]
        candidates = (
            project_root / "app" / "static" / "models" / "tray_obb.onnx",
            project_root / "training" / "objects" / "export" / "tray_obb.onnx",
        )
        return next((path for path in candidates if path.is_file()), candidates[0])

    def _load_detector(self):
        model_path = self._model_path()
        if not model_path.is_file():
            self._detector_error = f"Không tìm thấy model ONNX: {model_path}"
            return None, model_path, self._detector_error

        try:
            mtime = model_path.stat().st_mtime_ns
            key = (str(model_path), mtime)
            if self._detector is not None and self._detector_key == key:
                return self._detector, model_path, None

            source = Path(__file__).resolve().parents[2] / "training" / "objects" / "onnx_obb.py"
            if not source.is_file():
                self._detector_error = f"Thiếu bộ giải mã YOLO: {source}"
                return None, model_path, self._detector_error
            spec = importlib.util.spec_from_file_location("tray_onnx_obb_runtime", source)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self._detector = module.ObbDetector(model_path)
            self._detector_mtime = mtime
            self._detector_key = key
            self._detector_error = None
            return self._detector, model_path, None
        except Exception as exc:
            self._detector = None
            self._detector_error = str(exc)
            sent = None if os.environ.get("TRAY_MODEL_PATH") else self._sent_model()
            if sent and str(model_path) == sent[0]:
                # model laptop gửi không dùng được: quay về model gốc thay vì để tủ không đếm được
                self._bad_sent_model = sent
                print(f"[TrayCameraService] Model laptop gửi nạp hỏng ({exc}); dùng model gốc.")
                self._alert_bad_sent_model(model_path, exc)
                return self._load_detector()
            return None, model_path, self._detector_error

    def _alert_bad_sent_model(self, model_path, exc):
        try:
            from app.enums.alert import AlertLevel
            from app.services.alert_service import AlertService

            AlertService.create_alert_throttled(
                "tray_bad_sent_model", 3600,
                "Model laptop gửi không dùng được",
                f"Không nạp được model {model_path.parent.name} ({exc}). Camera khay đang dùng model gốc "
                "(5 món mẫu); vật đăng ký vẫn được nhận tạm. Train lại hoặc bấm \"Quay về model gốc\" ở "
                "trang Đăng ký vật.",
                AlertLevel.WARNING)
        except Exception as alert_exc:
            print(f"[TrayCameraService] Không tạo được cảnh báo model hỏng: {alert_exc!r}")

    def _set_result(self, result, jpeg):
        with self._lock:
            self._latest_result = result
            self._latest_jpeg = jpeg
