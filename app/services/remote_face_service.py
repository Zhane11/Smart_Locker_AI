"""Đăng ký khuôn mặt do admin mở từ web, người dùng làm ở kiosk.

Admin bấm "Chọn" ở trang Đăng ký khuôn mặt: server mở một phiên cho người đó. Kiosk đang ở màn hình
chính thì tự chuyển sang màn đăng ký. Bước hiện tại, đếm ngược, kết quả từng lần chụp đều nằm ở
server nên trang web và màn kiosk hiện giống nhau, bấm "Chụp" ở bên nào cũng được. Ảnh chụp bằng
Pi Camera (camera sẽ dùng để nhận diện), không nhận ảnh từ trình duyệt.

Mỗi lúc chỉ có một phiên (giữ trong bộ nhớ, service khởi động lại thì mất). Không ai thao tác quá
IDLE_SECONDS thì phiên tự hết hạn và kiosk về màn hình chính.
"""
import threading
import time


STEPS = [
    {"text": "Nhìn thẳng vào camera", "arrow": "", "cls": ""},
    {"text": "Quay mặt sang TRÁI", "arrow": "←", "cls": "arrow-left"},
    {"text": "Quay mặt sang PHẢI", "arrow": "→", "cls": "arrow-right"},
    {"text": "Ngửa mặt lên nhẹ", "arrow": "↑", "cls": "arrow-up"},
    {"text": "Cúi mặt xuống nhẹ", "arrow": "↓", "cls": "arrow-down"},
]


class RemoteFaceService:
    COUNTDOWN = 2.1          # giây đếm 3-2-1 trước khi chụp (giống trang đăng ký cũ)
    IDLE_SECONDS = 300       # không ai thao tác ngần này thì hết hạn
    KIOSK_SEEN_SECONDS = 4   # kiosk hỏi trạng thái trong ngần này giây: coi như đang mở màn đăng ký
    MAX_FACES = 20

    # Lấy khung RGB từ Pi Camera; test thay bằng hàm giả.
    frame_source = None

    _lock = threading.Lock()
    _s = None                # phiên hiện tại (dict) hoặc None
    _seq = 0

    # ------------------------------------------------------------------ #

    @classmethod
    def _frame(cls):
        if cls.frame_source is not None:
            return cls.frame_source()
        from app.services.kiosk_camera_service import KioskCameraService
        return KioskCameraService.current_frame()

    @classmethod
    def start(cls, user, admin):
        now = time.time()
        with cls._lock:
            cls._seq += 1
            cls._s = {
                "id": cls._seq, "user_id": user.id, "user_name": user.full_name or user.username,
                "admin": getattr(admin, "username", ""), "started_at": now, "touched_at": now,
                "step": 0, "done_steps": [], "phase": "ready", "countdown_until": 0.0,
                "message": "Đặt khuôn mặt vào giữa khung tròn, đảm bảo đủ ánh sáng.", "ok": None,
                "kiosk_seen_at": 0.0, "ended_by": None,
            }
            return cls._s["id"]

    @classmethod
    def _expire(cls, now):
        s = cls._s
        if s and s["phase"] in ("ready", "countdown", "processing", "done") \
                and now - s["touched_at"] > cls.IDLE_SECONDS:
            s["phase"] = "expired"
            s["message"] = "Hết thời gian chờ, phiên đăng ký đã đóng."

    @classmethod
    def status(cls, from_kiosk=False):
        """Trạng thái cho cả trang web lẫn màn kiosk."""
        now = time.time()
        with cls._lock:
            cls._expire(now)
            s = cls._s
            if s is None:
                return {"active": False, "phase": "none"}
            if from_kiosk:
                s["kiosk_seen_at"] = now
            step = min(s["step"], len(STEPS) - 1)
            out = {k: s[k] for k in ("id", "user_id", "user_name", "admin", "step", "phase",
                                     "message", "ok", "ended_by")}
            out["done_steps"] = list(s["done_steps"])
            out["steps"] = STEPS
            out["step_info"] = STEPS[step]
            out["countdown_left"] = round(max(0.0, s["countdown_until"] - now), 2)
            out["kiosk_open"] = now - s["kiosk_seen_at"] < cls.KIOSK_SEEN_SECONDS
            out["active"] = s["phase"] in ("ready", "countdown", "processing", "done")
            out["face_count"] = cls._face_count(s["user_id"])
            return out

    @staticmethod
    def _face_count(user_id):
        try:
            from app.services.ai_service import AIService
            return AIService.get_face_count(user_id)
        except Exception:
            return None

    @classmethod
    def kiosk_should_open(cls):
        """Kiosk ở màn hình chính hỏi: có phiên đang chờ thì chuyển sang màn đăng ký."""
        now = time.time()
        with cls._lock:
            cls._expire(now)
            s = cls._s
            return bool(s and s["phase"] in ("ready", "countdown", "processing"))

    # ------------------------------------------------------------------ #

    @classmethod
    def capture(cls, app, session_id):
        """Bắt đầu đếm ngược rồi chụp ở luồng nền. (True, '') hoặc (False, lý do)."""
        now = time.time()
        with cls._lock:
            cls._expire(now)
            s = cls._s
            if not s or s["id"] != session_id:
                return False, "Phiên đăng ký đã đóng."
            if s["phase"] != "ready":
                return False, "Đang chụp, chờ chút."
            s["phase"] = "countdown"
            s["countdown_until"] = now + cls.COUNTDOWN
            s["touched_at"] = now
        threading.Thread(target=cls._do_capture, args=(app, session_id),
                         name="remote-face-capture", daemon=True).start()
        return True, ""

    @classmethod
    def _do_capture(cls, app, session_id):
        time.sleep(cls.COUNTDOWN)
        with cls._lock:
            s = cls._s
            if not s or s["id"] != session_id or s["phase"] != "countdown":
                return
            s["phase"] = "processing"
            s["message"] = "Đang xử lý..."
            user_id = s["user_id"]
        ok, message = False, "Không lấy được ảnh từ camera."
        try:
            with app.app_context():
                from app.services.ai_service import AIService
                if AIService.get_face_count(user_id) >= cls.MAX_FACES:
                    ok, message = False, f"Đã đủ {cls.MAX_FACES} ảnh, xoá bớt ở trang web rồi chụp lại."
                else:
                    frame = cls._frame()
                    if frame is not None:
                        ok, message = AIService.register_face(user_id, frame)
        except Exception as exc:
            ok, message = False, f"Lỗi khi lưu ảnh: {exc}"
        with cls._lock:
            s = cls._s
            if not s or s["id"] != session_id:
                return
            s["touched_at"] = time.time()
            s["ok"] = bool(ok)
            if ok:
                if s["step"] not in s["done_steps"]:
                    s["done_steps"].append(s["step"])
                s["step"] += 1
                if s["step"] >= len(STEPS):
                    s["phase"] = "done"
                    s["message"] = f"Hoàn tất! Đã chụp {len(s['done_steps'])}/{len(STEPS)} góc."
                else:
                    s["phase"] = "ready"
                    s["message"] = f"{message} Tiếp: {STEPS[s['step']]['text'].lower()}."
            else:
                s["phase"] = "ready"
                s["message"] = f"{message} Thử lại."

    @classmethod
    def skip(cls, session_id):
        now = time.time()
        with cls._lock:
            cls._expire(now)
            s = cls._s
            if not s or s["id"] != session_id or s["phase"] != "ready":
                return False, "Không bỏ qua được lúc này."
            if s["step"] == 0:
                return False, "Góc nhìn thẳng là bắt buộc."
            s["step"] += 1
            s["touched_at"] = now
            s["ok"] = None
            if s["step"] >= len(STEPS):
                s["phase"] = "done"
                s["message"] = f"Hoàn tất! Đã chụp {len(s['done_steps'])}/{len(STEPS)} góc."
            else:
                s["message"] = STEPS[s["step"]]["text"] + " rồi nhấn Chụp."
            return True, ""

    @classmethod
    def again(cls, session_id):
        """Làm lại 5 góc (ảnh đã lưu vẫn giữ)."""
        now = time.time()
        with cls._lock:
            s = cls._s
            if not s or s["id"] != session_id or s["phase"] not in ("done", "ready"):
                return False, "Phiên đăng ký đã đóng."
            s.update(step=0, done_steps=[], phase="ready", ok=None, touched_at=now,
                     message="Đặt khuôn mặt vào giữa khung tròn, đảm bảo đủ ánh sáng.")
            return True, ""

    @classmethod
    def finish(cls, session_id, by):
        """Đóng phiên (by = 'admin' hoặc 'kiosk'). Ảnh đã lưu vẫn giữ."""
        with cls._lock:
            s = cls._s
            if not s or s["id"] != session_id:
                return False
            if s["phase"] in ("cancelled", "expired", "closed"):
                return True
            done = s["phase"] == "done"
            s["phase"] = "closed" if done else "cancelled"
            s["ended_by"] = by
            who = "Admin" if by == "admin" else "Người dùng ở kiosk"
            s["message"] = (f"{who} đã đóng phiên đăng ký." if done
                            else f"{who} đã huỷ phiên đăng ký. Ảnh đã chụp vẫn được giữ.")
            return True

    @classmethod
    def pop_end_message(cls):
        """Thông báo phiên vừa đóng, trả một lần cho trang danh sách của web admin."""
        with cls._lock:
            cls._expire(time.time())
            s = cls._s
            if not s or s["phase"] not in ("cancelled", "closed", "expired") or s.get("announced"):
                return None
            s["announced"] = True
            return s["message"]

    @classmethod
    def reset(cls):
        """Cho test."""
        with cls._lock:
            cls._s = None
