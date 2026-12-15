"""Giám sát cửa: nối lệnh mở khoá với cảm biến cửa (reed) của ESP32.

Mỗi lần mở tủ là một "lượt" (DoorTrack) đi qua các pha:

    sending   đã gửi lệnh mở, chờ ESP32 xác nhận (ACK)
    unlocked  ESP32 đã kích khoá, chờ người dùng kéo cửa
    open      cửa đang mở
    closing   cửa vừa đóng, chờ ổn định (reed hay nảy khi đóng mạnh)
    closed    cửa đã đóng hẳn, lượt kết thúc
    not_opened  khoá đã nhả nhưng không ai mở cửa
    failed    ESP32 từ chối hoặc không trả lời

Việc service này làm:
  - Ghi vào DB: phiên mở tủ (locker_sessions), nhật ký cửa mở/đóng, ESP32 mất
    kết nối, watchdog, lệnh mở bị từ chối (access_logs).
  - Cảnh báo: cửa mở quá lâu chưa đóng, cửa mở khi không có lệnh mở (cạy tủ),
    ESP32 mất kết nối.
  - Cho kiosk hỏi trạng thái của lượt đang mở (state(token)) để hiện màn chờ
    đóng cửa theo trạng thái thật.
  - Phát event DOOR_SETTLED_CLOSED khi cửa đã đóng ổn định, để camera khay
    ngăn 1 chụp ảnh.

Callback của EventBus chạy trên thread đọc serial, nên ở đó chỉ đẩy việc vào
hàng đợi. Một thread riêng lấy ra xử lý (có app context để ghi DB).

Phiên song song và phiên lần lượt (user chốt 27/11/2026):
  - Ngăn cá nhân (2, 3): song song. Người sau mở ngăn của mình ngay cả khi
    phiên của người trước (ở ngăn khác) chưa xong.
  - Ngăn chung (1): lần lượt. Phiên trước phải kết thúc hẳn thì phiên sau mới
    được bắt đầu. "Kết thúc hẳn" = cửa đóng, camera khay chụp xong và người
    mở đã khai báo lấy/bỏ đồ (hoặc quá DECLARE_TIMEOUT giây không khai báo).
  - Ngăn chung với ngăn cá nhân: song song.
  Phần cứng vẫn nhả khoá từng cái một (firmware xếp hàng lệnh mở).
  Mỗi phiên là một dòng locker_sessions; mọi dòng nhật ký của phiên có tiền tố
  "[phiên #id]" để lọc ra đủ chuỗi sự kiện của một lần mở.
"""

from __future__ import annotations

import os
import queue
import threading
import time
import uuid

from app.services.esp32_service import Esp32Event
from app.services.event_service import Event, EventBus


class DoorEvent:
    # data: {"slot_number", "session_id" (hoặc None), "authorized": bool}
    SETTLED_CLOSED = "DOOR_SETTLED_CLOSED"


# Trùng TrayEvent.SCAN_COMPLETED (tray_camera_service). Không import lớp đó ở đây
# để module này không kéo theo OpenCV; test kiểm hai chuỗi khớp nhau.
TRAY_SCAN_COMPLETED = "TRAY_SCAN_COMPLETED"


class SlotBusy(Exception):
    """Ngăn chung đang có phiên khác chưa kết thúc hẳn (luật lần lượt).

    info: dict như DoorMonitorService.shared_turn_info().
    """

    def __init__(self, info):
        super().__init__(info.get("text", "Ngăn dùng chung đang có người dùng"))
        self.info = info


class SharedStage:
    DOOR = "door"        # đã gửi lệnh mở / cửa đang mở / chưa đóng
    DECLARE = "declare"  # cửa đã đóng, chờ người mở khai báo
    SCAN = "scan"        # đã khai báo, chờ camera khay chụp xong

    TEXT = {
        DOOR: "đang mở tủ",
        DECLARE: "đã đóng cửa, chờ khai báo",
        SCAN: "đang chụp ảnh khay",
    }


class SharedTurn:
    """Phiên ngăn chung, từ lúc gửi lệnh mở tới khi kết thúc hẳn."""

    def __init__(self, track, needs_declare):
        self.track = track
        self.needs_declare = needs_declare
        self.closed_at = None      # lúc cửa đóng ổn định
        self.failed_at = None      # lúc lượt mở hỏng (khoá nhả mà không mở cửa...)
        self.declared = False
        self.scan_expected = False
        self.scan_done = False

    @property
    def session_id(self):
        return self.track.session_id

    def stage(self):
        if self.closed_at is None:
            return SharedStage.DOOR
        if self.needs_declare and not self.declared:
            return SharedStage.DECLARE
        return SharedStage.SCAN


class DoorPhase:
    SENDING = "sending"
    UNLOCKED = "unlocked"
    OPEN = "open"
    CLOSING = "closing"
    CLOSED = "closed"
    NOT_OPENED = "not_opened"
    FAILED = "failed"

    WAITING = (SENDING, UNLOCKED)
    FINISHED = (CLOSED, NOT_OPENED, FAILED)


class SessionStatus:
    ACTIVE = "ACTIVE"
    CLOSED = "CLOSED"
    NOT_OPENED = "NOT_OPENED"
    FAILED = "FAILED"
    REPLACED = "REPLACED"
    ABORTED = "ABORTED"


class DoorTrack:
    """Một lượt mở tủ, chỉ nằm trong bộ nhớ."""

    def __init__(self, slot_number, slot_id=None, user_id=None, user_name=None,
                 method=None, session_id=None, authorized=True):
        self.token = uuid.uuid4().hex
        self.slot_number = slot_number
        self.slot_id = slot_id
        self.user_id = user_id
        self.user_name = user_name
        self.method = method
        self.session_id = session_id
        self.authorized = authorized
        self.phase = DoorPhase.SENDING
        self.sent_at = time.time()
        self.acked_at = None
        self.opened_at = None
        self.closed_at = None
        self.finished_at = None
        self.error = None
        self.reopens = 0
        self.overdue = False
        self.note = None
        # Mốc thời gian (time.time()) của bước xác thực trên kiosk, để đo độ
        # trễ đầu cuối: {"page_at": mở trang nhận diện, "recognized_at": server
        # nhận ra mặt, "submit_at": kiosk gửi yêu cầu mở}. None nếu không có.
        self.timing = None

    def open_seconds(self):
        if not self.opened_at:
            return 0
        return int((self.closed_at or time.time()) - self.opened_at)


class DoorMonitorService:
    """Singleton. Khởi động trong create_app() cùng ESP32Service."""

    # giây chờ ESP32 xác nhận lệnh mở. Firmware v2.5 giữ khoá 5 s, lệnh xếp hàng
    # sau ngăn khác phải chờ hết xung đó (+ nghỉ, + nguội 2 s) mới được ACK.
    ACK_TIMEOUT = 12.0
    OPEN_LIGHT_SECONDS = 30    # mở ngăn 1 thì bật đèn khay ngần này giây
    OPEN_GRACE = 15.0          # giây chờ người dùng kéo cửa sau khi khoá nhả
    CLOSE_SETTLE = 1.5         # giây cửa phải đóng yên mới tính là đã đóng
    DEFAULT_WARN_SECONDS = 60  # cửa mở quá ngần này thì cảnh báo
    WARN_REPEAT_SECONDS = 600  # nhắc lại cảnh báo quên đóng cửa
    MAX_REOPENS = 3            # số lần bấm "mở khoá lại" trong một lượt
    HISTORY_TTL = 600          # giữ lượt đã xong để kiosk còn hỏi được kết quả
    STARTUP_OFFLINE_AFTER = 10.0   # khởi động xong mà ESP32 im lặng thì báo
    # Relay ngắt khoá (hết xung 5 s) làm USB của ESP32 rớt rồi tự nối lại sau
    # 2-3 s (8/12/2026, 6/6 lần mở trên Pi). Rớt ngắn hơn ngần này giây thì coi
    # như không mất kết nối: không ghi lỗi, không cảnh báo, không huỷ lượt mở.
    OFFLINE_GRACE = 6.0
    # Mất kết nối hẳn: lượt đã nhả khoá được giữ thêm ngần này giây (cửa có thể
    # đã mở mà Pi không thấy), nối lại kịp thì đối chiếu với cửa thật.
    OFFLINE_HOLD = 60.0
    TICK = 0.25

    SHARED_SLOT = 1            # ngăn dùng chung: phiên lần lượt
    DECLARE_TIMEOUT = 180      # giây chờ khai báo sau khi đóng cửa ngăn chung
    SCAN_WAIT = 30             # giây tối đa chờ camera khay chụp xong
    REOPEN_WINDOW = 25         # giữ phiên ngăn chung sau khi mở hỏng, cho "Mở khoá lại"
    # Mở ngăn chung ở kiosk thì phải khai báo. Admin mở từ web thì cập nhật tồn
    # kho ở trang Ngăn chung, không khai báo ở kiosk.
    DECLARE_METHODS = ("FACE", "PASSWORD")

    METHOD_DOOR = "DOOR"       # nhật ký do cảm biến cửa sinh ra
    METHOD_SYSTEM = "SYSTEM"   # nhật ký về bộ điều khiển (mất kết nối...)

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
        self._queue = queue.Queue()
        self._running = False
        self._thread = None
        self._lock = threading.RLock()
        self._tracks: dict[int, DoorTrack] = {}      # lượt đang diễn ra theo ngăn
        self._by_token: dict[str, DoorTrack] = {}    # mọi lượt còn giữ
        self._started_at = 0.0
        # Kết nối ESP32 theo góc nhìn của bộ giám sát: None = chưa biết.
        self._link_online = None
        self._offline_since = None     # lúc bắt đầu rớt kết nối (chưa quá OFFLINE_GRACE)
        self._link_blips = 0           # số lần rớt ngắn đã bỏ qua
        self._offline_reported = False
        self._warn_seconds = self.DEFAULT_WARN_SECONDS
        self._warn_read_at = 0.0
        self._shared: SharedTurn | None = None       # phiên ngăn chung hiện tại

    # ------------------------------------------------------------------ #
    #  Vòng đời
    # ------------------------------------------------------------------ #

    # Không nghe ESP32_ONLINE / ESP32_OFFLINE: ESP32Service khởi động trước và
    # có thể phát ESP32_ONLINE trước khi service này kịp đăng ký, lỡ event đó
    # thì báo "mất kết nối" oan. Trạng thái kết nối được hỏi trực tiếp trong
    # _tick() (xem _check_link).
    _EVENTS = (
        Esp32Event.DOOR_OPENED, Esp32Event.DOOR_CLOSED,
        Esp32Event.SLOT_OPEN_ACK, Esp32Event.SLOT_OPEN_NAK,
        Esp32Event.WATCHDOG_TRIP, TRAY_SCAN_COMPLETED,
    )

    def start(self, app):
        if self._running:
            return
        self._app = app
        self._started_at = time.time()
        self._link_online = None
        self._offline_reported = False
        for event_type in self._EVENTS:
            self._bus.subscribe(event_type, self._enqueue)
        self._running = True
        self._thread = threading.Thread(
            target=self._loop, name="DoorMonitor", daemon=True)
        self._thread.start()
        self._queue.put(("startup", None))
        print("[DoorMonitor] Đã khởi động.")

    def stop(self):
        if not self._running:
            return
        self._running = False
        for event_type in self._EVENTS:
            try:
                self._bus.unsubscribe(event_type, self._enqueue)
            except ValueError:
                pass
        if self._thread:
            self._thread.join(timeout=2.0)
        self._thread = None

    @property
    def running(self):
        return self._running

    def _enqueue(self, event):
        self._queue.put(("event", event))

    def _loop(self):
        while self._running:
            try:
                kind, payload = self._queue.get(timeout=self.TICK)
            except queue.Empty:
                kind, payload = "tick", None
            try:
                with self._app.app_context():
                    if kind == "event":
                        self._handle_event(payload)
                    elif kind == "startup":
                        self._on_startup()
                    self._tick()
            except Exception as e:
                print(f"[DoorMonitor] Lỗi xử lý {kind}: {e!r}")

    # ------------------------------------------------------------------ #
    #  API cho OpenService và kiosk
    # ------------------------------------------------------------------ #

    def begin(self, slot, user=None, method="WEB", timing=None):
        """Đăng ký một lượt mở TRƯỚC khi gửi lệnh cho ESP32.

        Phải gọi trước khi gửi vì ACK về sau vài mili giây; đăng ký sau thì
        ACK tới trước, lượt bị coi là không được xác nhận.
        Gọi từ request Flask (đã có app context). Trả về DoorTrack.

        Ngăn chung theo luật lần lượt: còn phiên khác chưa xong hẳn thì ném
        SlotBusy. Việc kiểm tra và giữ chỗ nằm trong cùng một khoá, nên hai
        người bấm cùng lúc thì chỉ một người được mở.
        """
        from app.models import LockerSession
        from app.models.base import now_vn
        from app.repositories.locker_session_repository import (
            LockerSessionRepository,
        )

        shared = slot.slot_number == self.SHARED_SLOT
        track = DoorTrack(
            slot_number=slot.slot_number,
            slot_id=slot.id,
            user_id=user.id if user is not None else None,
            user_name=user.full_name if user is not None else None,
            method=method,
        )
        track.timing = timing

        replaced = None
        with self._lock:
            if shared:
                blocker = self._shared_blocker(user)
                if blocker is not None:
                    raise SlotBusy(blocker)
            old = self._tracks.get(slot.slot_number)
            if old is not None and old.phase not in DoorPhase.FINISHED:
                # Cửa của lượt trước còn mở mà đã có người mở tiếp: lượt mới
                # nhận luôn trạng thái cửa hiện tại.
                if old.phase in (DoorPhase.OPEN, DoorPhase.CLOSING):
                    track.opened_at = old.opened_at
                self._finish(old, DoorPhase.CLOSED, SessionStatus.REPLACED,
                             publish=False)
                replaced = old
            self._tracks[slot.slot_number] = track
            self._by_token[track.token] = track
            if shared:
                self._shared = SharedTurn(
                    track,
                    needs_declare=(user is not None
                                   and method in self.DECLARE_METHODS))

        # Ghi DB ngoài khoá. Lệnh mở chỉ được gửi sau khi hàm này trả về nên
        # chưa có phản hồi nào của ESP32 cần tới session_id.
        if user is not None:
            try:
                session = LockerSessionRepository.create(LockerSession(
                    user_id=user.id,
                    slot_id=slot.id,
                    status=SessionStatus.ACTIVE,
                    started_at=now_vn(),
                ))
                track.session_id = session.id
            except Exception as e:
                print(f"[DoorMonitor] Không tạo được phiên mở tủ: {e!r}")

        if replaced is not None and replaced.authorized:
            new = (f"phiên #{track.session_id}" if track.session_id
                   else "phiên mới")
            who = f" của {track.user_name}" if track.user_name else ""
            self._log(replaced.user_id, replaced.slot_id, method or self.METHOD_DOOR,
                      "SUCCESS",
                      f"{self._tag(replaced)}Phiên kết thúc vì ngăn "
                      f"{slot.slot_number} được mở lại ({new}{who})")
        return track

    def cancel(self, track, reason):
        """Lệnh mở không gửi được: huỷ lượt vừa đăng ký."""
        with self._lock:
            track.error = reason
            self._finish(track, DoorPhase.FAILED, SessionStatus.FAILED,
                         publish=False)

    def reopen(self, token):
        """Kiosk bấm "Mở khoá lại". Trả (ok, thông báo)."""
        from app.services.esp32_service import ESP32Service

        with self._lock:
            track = self._by_token.get(token)
            if track is None:
                return False, "Phiên mở tủ đã hết hạn."
            if track.phase not in (DoorPhase.UNLOCKED, DoorPhase.NOT_OPENED,
                                   DoorPhase.FAILED):
                return False, "Không cần mở khoá lại lúc này."
            if track.reopens >= self.MAX_REOPENS:
                return False, "Đã mở khoá lại quá số lần cho phép."
            current = self._tracks.get(track.slot_number)
            if current is not None and current is not track:
                return False, "Ngăn này đang được người khác sử dụng."
            if track.slot_number == self.SHARED_SLOT:
                # Ngăn chung: chỉ mở lại khi phiên này vẫn là phiên hiện tại
                turn = self._shared
                if turn is None or turn.track is not track:
                    return False, "Phiên mở ngăn chung này đã kết thúc."
                turn.failed_at = None
            track.reopens += 1
            track.phase = DoorPhase.SENDING
            track.sent_at = time.time()
            track.acked_at = None
            track.error = None
            track.finished_at = None
            self._tracks[track.slot_number] = track
            session_id = track.session_id

        self._set_session(session_id, SessionStatus.ACTIVE, ended=False)
        esp32 = ESP32Service()
        from flask import has_app_context
        if not esp32.is_online() and has_app_context():
            # Không giữ giao dịch DB đang đọc dở trong lúc chờ (lỗi 1020, xem
            # open_service._wait_link)
            from app.extensions import db
            db.session.commit()
        if not esp32.open_slot(track.slot_number):   # chờ nối lại tối đa 4 s
            self.cancel(track, "ESP32 không phản hồi")
            return False, "Bộ điều khiển khoá không phản hồi."
        return True, "Đã gửi lại lệnh mở khoá."

    def link_ok(self):
        """Kết nối bộ điều khiển theo góc nhìn kiosk: rớt ngắn (dưới
        OFFLINE_GRACE) vẫn tính là còn, để màn chờ cửa không nháy "mất kết nối"."""
        from app.services.esp32_service import ESP32Service

        if self._link_online is None or not self._running:
            return ESP32Service().is_online()
        return self._link_online

    def state(self, token):
        """Trạng thái một lượt cho kiosk. None nếu không còn giữ."""
        from app.services.esp32_service import ESP32Service

        with self._lock:
            track = self._by_token.get(token)
            if track is None:
                return None
            phase = track.phase
            # Cửa vừa đóng chưa đủ lâu thì vẫn coi là đang mở, tránh kiosk
            # chuyển trang rồi cửa nảy ra lại.
            if phase == DoorPhase.CLOSING:
                phase = DoorPhase.OPEN
            return {
                "phase": phase,
                "slot_number": track.slot_number,
                "session_id": track.session_id,
                "open_seconds": track.open_seconds(),
                "waiting_seconds": int(time.time() - track.sent_at),
                "overdue": track.overdue,
                "error": track.error,
                "can_reopen": (
                    track.phase in (DoorPhase.UNLOCKED, DoorPhase.NOT_OPENED,
                                    DoorPhase.FAILED)
                    and track.reopens < self.MAX_REOPENS),
                "online": self.link_ok(),
                "warn_seconds": self._warn_seconds,
            }

    def snapshot(self):
        """Trạng thái từng ngăn cho trang quản trị."""
        from app.services.esp32_service import ESP32Service

        doors = ESP32Service().get_door_states()
        result = {}
        with self._lock:
            for slot_number in sorted(doors):
                track = self._tracks.get(slot_number)
                active = track is not None and track.phase not in DoorPhase.FINISHED
                result[slot_number] = {
                    "door_open": doors[slot_number],
                    "phase": track.phase if active else None,
                    "authorized": track.authorized if active else None,
                    "user_name": track.user_name if active else None,
                    "method": track.method if active else None,
                    "open_seconds": track.open_seconds() if active else 0,
                    "overdue": track.overdue if active else False,
                }
        return result

    # ---------------- Phiên ngăn chung (lần lượt) ---------------- #

    def _turn_info(self, turn, now=None):
        """Mô tả một phiên ngăn chung. Gọi khi đang giữ self._lock."""
        now = now or time.time()
        stage = turn.stage()
        name = turn.track.user_name or "người dùng"
        declare_left = None
        if stage == SharedStage.DECLARE:
            declare_left = max(0, int(self._declare_timeout() - (now - turn.closed_at)))
        return {
            "session_id": turn.session_id,
            "token": turn.track.token,
            "user_id": turn.track.user_id,
            "user_name": turn.track.user_name,
            "method": turn.track.method,
            "slot_id": turn.track.slot_id,
            "slot_number": turn.track.slot_number,
            "stage": stage,
            "stage_text": SharedStage.TEXT[stage],
            "seconds": int(now - turn.track.sent_at),
            "declare_left": declare_left,
            "text": f"{name} {SharedStage.TEXT[stage]}",
        }

    def _shared_blocker(self, user):
        """Phiên ngăn chung đang chặn người này mở ngăn chung, None nếu không.

        Cùng một người xác thực lại khi chưa đóng cửa (khoá nhả mà chưa kịp
        kéo cửa...) thì không chặn: phiên mới thay phiên cũ. Đã đóng cửa thì
        phải khai báo xong mới mở phiên mới. Gọi khi đang giữ self._lock.
        """
        turn = self._shared
        if turn is None:
            return None
        same_user = user is not None and turn.track.user_id == user.id
        if same_user and turn.stage() == SharedStage.DOOR:
            return None
        return self._turn_info(turn)

    def shared_turn_info(self):
        """Phiên ngăn chung hiện tại (dict) hoặc None nếu ngăn chung đang rảnh."""
        with self._lock:
            return self._turn_info(self._shared) if self._shared else None

    def pending_declaration(self):
        """Phiên ngăn chung đã đóng cửa mà chưa khai báo, hoặc None."""
        info = self.shared_turn_info()
        if info and info["stage"] == SharedStage.DECLARE and info["session_id"]:
            return info
        return None

    def can_declare(self, session_id):
        """Phiên này có đang chờ khai báo không (cửa đã đóng, chưa khai báo)."""
        if not session_id:
            return False
        with self._lock:
            turn = self._shared
            return (turn is not None and turn.session_id == session_id
                    and turn.stage() == SharedStage.DECLARE)

    def record_declaration(self, session_id, user, slot_id, summary):
        """Ghi nhật ký khai báo (kể cả khai "không lấy gì") và đánh dấu phiên.

        summary: danh sách như ["lấy 2 Bút bi"]; rỗng = không lấy, không bỏ.
        """
        with self._lock:
            turn = self._shared
            if turn is not None and turn.session_id == session_id:
                turn.declared = True
        what = ", ".join(summary) if summary else "không lấy và không bỏ vào món nào"
        name = user.full_name if user is not None else "người dùng"
        self._log(user.id if user is not None else None, slot_id, "KIOSK",
                  "SUCCESS",
                  f"{self._tag(session_id)}{name} khai báo ngăn chung: {what}")

    def force_end_shared(self, admin):
        """Admin kết thúc phiên ngăn chung bị kẹt. Trả (ok, thông báo)."""
        with self._lock:
            turn = self._shared
            if turn is None:
                return False, "Ngăn chung không có phiên nào đang chạy."
            info = self._turn_info(turn)
            self._shared = None
        who = info["user_name"] or "người dùng"
        admin_name = admin.full_name if admin is not None else "Admin"
        self._log(admin.id if admin is not None else None, info["slot_id"], "WEB",
                  "SUCCESS",
                  f"{self._tag(info['session_id'])}{admin_name} kết thúc phiên ngăn "
                  f"chung của {who} (đang ở bước: {info['stage_text']})")
        return True, f"Đã kết thúc phiên ngăn chung của {who}."

    def force_end(self, slot_number, admin):
        """Admin kết thúc phiên đang mở của một ngăn (cửa mở quá lâu, phiên kẹt).

        Dùng cho cả ngăn cá nhân lẫn ngăn chung. Cửa vẫn đang mở thì lần đóng
        sau không còn gắn với phiên nào (không ghi "đóng sau N giây"). Trả
        (ok, thông báo).
        """
        with self._lock:
            track = self._tracks.get(slot_number)
            if (track is not None and (not track.authorized
                                       or track.phase in DoorPhase.FINISHED)):
                track = None
            turn = self._shared if slot_number == self.SHARED_SLOT else None
            if track is None and turn is None:
                return False, f"Ngăn {slot_number} không có phiên nào đang mở."
            source = track or turn.track
            info = {
                "session_id": source.session_id,
                "slot_id": source.slot_id,
                "user_name": source.user_name,
                "door_open": track is not None and track.phase in (
                    DoorPhase.OPEN, DoorPhase.CLOSING),
                "seconds": track.open_seconds() if track is not None else 0,
            }
            if track is not None:
                track.error = "Quản trị viên đã kết thúc phiên"
                track.reopens = self.MAX_REOPENS   # không cho "Mở khoá lại"
                self._finish(track, DoorPhase.FAILED, SessionStatus.ABORTED,
                             publish=False)
            if turn is not None and self._shared is turn:
                self._shared = None
        who = info["user_name"] or "người dùng"
        admin_name = admin.full_name if admin is not None else "Admin"
        detail = (f", cửa vẫn đang mở {info['seconds']} giây"
                  if info["door_open"] else "")
        self._log(admin.id if admin is not None else None, info["slot_id"], "WEB",
                  "SUCCESS",
                  f"{self._tag(info['session_id'])}{admin_name} kết thúc phiên "
                  f"ngăn {slot_number} của {who}{detail}")
        message = f"Đã kết thúc phiên ngăn {slot_number} của {who}."
        if info["door_open"]:
            message += " Cửa vẫn đang mở, nhớ đóng cửa."
        return True, message

    def active_sessions(self):
        """Các phiên chưa xong cho trang quản trị (song song và lần lượt)."""
        now = time.time()
        rows = []
        with self._lock:
            turn = self._shared
            for track in self._tracks.values():
                if not track.authorized or track.phase in DoorPhase.FINISHED:
                    continue
                shared = track.slot_number == self.SHARED_SLOT
                rows.append({
                    "session_id": track.session_id,
                    "slot_number": track.slot_number,
                    "user_name": track.user_name,
                    "method": track.method,
                    "mode": "lần lượt" if shared else "song song",
                    "stage_text": {
                        DoorPhase.SENDING: "đang gửi lệnh mở",
                        DoorPhase.UNLOCKED: "khoá đã nhả, chờ kéo cửa",
                        DoorPhase.OPEN: "cửa đang mở",
                        DoorPhase.CLOSING: "cửa vừa đóng",
                    }.get(track.phase, track.phase),
                    "countdown": None,
                    "seconds": int(now - track.sent_at),
                    "overdue": track.overdue,
                })
            # Phiên ngăn chung đã đóng cửa nhưng chưa xong hẳn (chờ khai báo,
            # chờ chụp khay, hoặc vừa mở hỏng còn chờ "Mở khoá lại")
            if turn is not None and turn.track.phase in DoorPhase.FINISHED:
                info = self._turn_info(turn, now)
                text = info["stage_text"]
                countdown = None
                if info["stage"] == SharedStage.DOOR:
                    text = "mở không thành công, chờ mở khoá lại"
                elif info["declare_left"] is not None:
                    # Trang quản trị tự đếm ngược mỗi giây từ số này
                    countdown = info["declare_left"]
                rows.append({
                    "session_id": info["session_id"],
                    "slot_number": info["slot_number"],
                    "user_name": info["user_name"],
                    "method": info["method"],
                    "mode": "lần lượt",
                    "stage_text": text,
                    "countdown": countdown,
                    "seconds": info["seconds"],
                    "overdue": False,
                })
        rows.sort(key=lambda r: r["slot_number"])
        return rows

    # ------------------------------------------------------------------ #
    #  Xử lý sự kiện (thread riêng, có app context)
    # ------------------------------------------------------------------ #

    def _handle_event(self, event):
        kind = event.type
        if kind == TRAY_SCAN_COMPLETED:
            self._on_scan_completed(event.data.get("session_id"))
            return
        slot_number = None
        try:
            slot_number = int(event.data.get("slot_number", 0)) or None
        except (TypeError, ValueError):
            pass

        if kind == Esp32Event.SLOT_OPEN_ACK and slot_number:
            self._on_ack(slot_number)
        elif kind == Esp32Event.SLOT_OPEN_NAK and slot_number:
            self._on_nak(slot_number, event.data.get("error") or "không rõ")
        elif kind == Esp32Event.DOOR_OPENED and slot_number:
            self._on_door_opened(slot_number)
        elif kind == Esp32Event.DOOR_CLOSED and slot_number:
            self._on_door_closed(slot_number)
        elif kind == Esp32Event.WATCHDOG_TRIP:
            self._on_watchdog()

    def _on_startup(self):
        """Phiên còn ACTIVE từ lần chạy trước (app bị tắt giữa chừng)."""
        from app.models.base import now_vn
        from app.repositories.locker_session_repository import (
            LockerSessionRepository,
        )
        try:
            stale = LockerSessionRepository.get_by_status(SessionStatus.ACTIVE)
            aborted = [(s.id, s.user_id, s.slot_id) for s in stale]
            for session in stale:
                session.status = SessionStatus.ABORTED
                session.ended_at = now_vn()
            if stale:
                LockerSessionRepository.update()
            for session_id, user_id, slot_id in aborted:
                self._log(user_id, slot_id, self.METHOD_SYSTEM, "FAILED",
                          f"{self._tag(session_id)}Phiên dừng giữa chừng do ứng "
                          f"dụng khởi động lại")
        except Exception as e:
            print(f"[DoorMonitor] Không dọn được phiên cũ: {e!r}")

    def _on_scan_completed(self, session_id):
        """Camera khay đã chụp xong (thành công hay lỗi) cho phiên này."""
        if not session_id:
            return
        with self._lock:
            turn = self._shared
            if turn is not None and turn.session_id == session_id:
                turn.scan_done = True

    def _on_ack(self, slot_number):
        from app.services.esp32_service import ESP32Service

        door_open = ESP32Service().get_door_states().get(slot_number, False)
        acked = None
        with self._lock:
            track = self._tracks.get(slot_number)
            if track is not None and track.phase == DoorPhase.SENDING:
                track.acked_at = time.time()
                acked = track
                if door_open:
                    # Cửa vốn đang mở sẵn (lượt trước chưa đóng): sẽ không có
                    # sự kiện "cửa mở" nào nữa, nên tính là đang mở luôn.
                    track.phase = DoorPhase.OPEN
                    track.opened_at = track.opened_at or track.acked_at
                else:
                    track.phase = DoorPhase.UNLOCKED
        if acked is not None:
            self._log(acked.user_id, acked.slot_id, self.METHOD_DOOR, "SUCCESS",
                      f"{self._tag(acked)}Khoá ngăn {slot_number} đã nhả")
            if acked.timing and acked.reopens == 0:
                self._write_timing(acked)
        if slot_number == self.SHARED_SLOT:
            # User 28/11: mở ngăn 1 thì đèn khay sáng 30 giây rồi tắt.
            try:
                from app.services.tray_camera_service import TrayCameraService
                seconds = self._cfg("open_light_seconds", self.OPEN_LIGHT_SECONDS)
                if seconds > 0:
                    TrayCameraService().hold_light(seconds)
            except Exception as exc:
                print(f"[DoorMonitorService] Không bật được đèn ngăn 1: {exc!r}")

    def _on_nak(self, slot_number, error):
        if error == "THERMAL_LIMIT":
            # Firmware v2.1: khoá đã kích tối đa 6 lần trong 60 giây
            error = "khoá vừa được kích quá nhiều lần, chờ khoảng 1 phút cho khoá nguội"
        with self._lock:
            track = self._tracks.get(slot_number)
            if track is None or track.phase not in DoorPhase.WAITING:
                track = None
            else:
                track.error = f"ESP32 từ chối lệnh mở ({error})"
                self._finish(track, DoorPhase.FAILED, SessionStatus.FAILED,
                             publish=False)

        message = f"ESP32 từ chối mở ngăn {slot_number}: {error}"
        self._log(track.user_id if track else None,
                  track.slot_id if track else self._slot_id(slot_number),
                  track.method if track else self.METHOD_SYSTEM,
                  "FAILED", (self._tag(track) if track else "") + message)
        self._alert(f"open_nak_{slot_number}", 60,
                    "Bộ điều khiển từ chối lệnh mở khoá", message, "WARNING")

    def _on_door_opened(self, slot_number):
        now = time.time()
        with self._lock:
            track = self._tracks.get(slot_number)
            if track is not None and track.phase in DoorPhase.WAITING:
                track.phase = DoorPhase.OPEN
                track.opened_at = now
                authorized = track
            elif track is not None and track.phase == DoorPhase.CLOSING:
                # Reed nảy, hoặc người dùng mở lại ngay: vẫn là lượt đó
                track.phase = DoorPhase.OPEN
                track.closed_at = None
                return
            elif track is not None and track.phase == DoorPhase.OPEN:
                return
            else:
                authorized = None
                track = DoorTrack(slot_number, slot_id=self._slot_id(slot_number),
                                  authorized=False)
                track.phase = DoorPhase.OPEN
                track.opened_at = now
                self._tracks[slot_number] = track
                self._by_token[track.token] = track

        if authorized is not None:
            who = f" ({authorized.user_name})" if authorized.user_name else ""
            self._log(authorized.user_id, authorized.slot_id, self.METHOD_DOOR,
                      "SUCCESS",
                      f"{self._tag(authorized)}Cửa ngăn {slot_number} đã mở{who}")
            return

        message = (f"Cửa ngăn {slot_number} mở khi không có lệnh mở khoá. "
                   f"Có thể tủ bị cạy hoặc cửa chưa được khoá.")
        self._log(None, track.slot_id, self.METHOD_DOOR, "FAILED", message)
        self._alert(f"forced_open_{slot_number}", 60,
                    f"Cửa ngăn {slot_number} mở trái phép", message, "ERROR")

    def _on_door_closed(self, slot_number):
        with self._lock:
            track = self._tracks.get(slot_number)
            if track is not None and track.phase == DoorPhase.OPEN:
                track.phase = DoorPhase.CLOSING
                track.closed_at = time.time()

    def _on_online(self):
        from app.services.esp32_service import ESP32Service

        recovered = self._offline_reported
        self._offline_reported = False
        self._set_slots_physical("ONLINE")
        if recovered:
            self._log(None, None, self.METHOD_SYSTEM, "SUCCESS",
                      "Đã kết nối lại bộ điều khiển khoá (ESP32)")

        # Đối chiếu với cửa thật: trong lúc mất kết nối cửa có thể đã đổi.
        doors = ESP32Service().get_door_states()
        now = time.time()
        found_open, opened_late = [], []
        with self._lock:
            for slot_number, is_open in doors.items():
                track = self._tracks.get(slot_number)
                active = track is not None and track.phase not in DoorPhase.FINISHED
                if active and track.phase == DoorPhase.OPEN and not is_open:
                    track.phase = DoorPhase.CLOSING
                    track.closed_at = now
                elif active and track.phase == DoorPhase.UNLOCKED and is_open:
                    # Khoá đã nhả, cửa mở lúc mất kết nối: vẫn là lượt đó
                    track.phase = DoorPhase.OPEN
                    track.opened_at = now
                    opened_late.append(track)
                elif is_open and not active:
                    track = DoorTrack(slot_number,
                                      slot_id=self._slot_id(slot_number),
                                      authorized=False)
                    track.phase = DoorPhase.OPEN
                    track.opened_at = now
                    track.note = "đang mở lúc kết nối bộ điều khiển"
                    self._tracks[slot_number] = track
                    self._by_token[track.token] = track
                    found_open.append(track)
        for track in opened_late:
            who = f" ({track.user_name})" if track.user_name else ""
            self._log(track.user_id, track.slot_id, self.METHOD_DOOR, "SUCCESS",
                      f"{self._tag(track)}Cửa ngăn {track.slot_number} đã mở{who} "
                      f"(thấy lúc kết nối lại bộ điều khiển)")
        for track in found_open:
            self._log(None, track.slot_id, self.METHOD_DOOR, "FAILED",
                      f"Cửa ngăn {track.slot_number} đang mở lúc kết nối "
                      f"bộ điều khiển khoá")

    def _on_offline(self):
        self._offline_reported = True
        self._set_slots_physical("OFFLINE")
        with self._lock:
            # Lượt đã nhả khoá (UNLOCKED) được giữ: cửa có thể đã mở, đối chiếu
            # khi nối lại (_on_online, sự kiện bù của ESP32Service).
            waiting = [t for t in self._tracks.values()
                       if t.phase == DoorPhase.SENDING]
            for track in waiting:
                track.error = "Mất kết nối bộ điều khiển khoá"
                self._finish(track, DoorPhase.FAILED, SessionStatus.FAILED,
                             publish=False)
        for track in waiting:
            self._log(track.user_id, track.slot_id,
                      track.method or self.METHOD_SYSTEM, "FAILED",
                      f"{self._tag(track)}Không mở được ngăn {track.slot_number}: "
                      f"mất kết nối bộ điều khiển khoá")
        message = ("Mất kết nối bộ điều khiển khoá (ESP32). Không mở được "
                   "ngăn nào cho tới khi kết nối lại. Kiểm tra cáp USB và nguồn.")
        self._log(None, None, self.METHOD_SYSTEM, "FAILED", message)
        self._alert("esp32_offline", 300, "Mất kết nối ESP32", message, "ERROR")

    def _on_watchdog(self):
        message = ("ESP32 báo watchdog: quá 5 giây không nhận được tín hiệu từ "
                   "Pi nên đã nhả hết khoá và tắt đèn.")
        self._log(None, None, self.METHOD_SYSTEM, "FAILED", message)
        self._alert("esp32_watchdog", 300, "ESP32 kích hoạt watchdog",
                    message, "WARNING")

    # ------------------------------------------------------------------ #
    #  Việc định kỳ
    # ------------------------------------------------------------------ #

    def _tick(self):
        now = time.time()
        self._refresh_warn_seconds(now)

        self._check_link(now)

        # Kết nối đang rớt (ngắn hay hẳn): sự kiện ACK/cửa có thể tới trễ khi
        # nối lại, nên chưa kết luận "không xác nhận" / "không ai mở cửa".
        link_down = self._offline_since is not None or self._link_online is False
        to_settle, to_expire, to_fail, to_warn = [], [], [], []
        with self._lock:
            for track in list(self._tracks.values()):
                if track.phase == DoorPhase.SENDING:
                    if now - track.sent_at >= self.ACK_TIMEOUT and not link_down:
                        to_fail.append(track)
                elif track.phase == DoorPhase.UNLOCKED:
                    waited = now - (track.acked_at or track.sent_at)
                    limit = self.OPEN_GRACE + (self.OFFLINE_HOLD if link_down else 0)
                    if waited >= limit:
                        to_expire.append(track)
                elif track.phase == DoorPhase.CLOSING:
                    if now - track.closed_at >= self.CLOSE_SETTLE:
                        to_settle.append(track)
                elif track.phase == DoorPhase.OPEN:
                    if now - track.opened_at >= self._warn_seconds:
                        track.overdue = True
                        to_warn.append(track)

            for track in to_fail:
                track.error = "Bộ điều khiển khoá không xác nhận lệnh mở"
                self._finish(track, DoorPhase.FAILED, SessionStatus.FAILED,
                             publish=False)
            for track in to_expire:
                self._finish(track, DoorPhase.NOT_OPENED,
                             SessionStatus.NOT_OPENED, publish=False)
            for track in to_settle:
                self._finish(track, DoorPhase.CLOSED, SessionStatus.CLOSED,
                             publish=True)

            not_declared = self._advance_shared(now)

            # Dọn các lượt đã xong quá lâu
            for token, track in list(self._by_token.items()):
                if (track.finished_at is not None
                        and now - track.finished_at > self.HISTORY_TTL):
                    del self._by_token[token]

        for track in to_fail:
            self._log(track.user_id, track.slot_id,
                      track.method or self.METHOD_SYSTEM, "FAILED",
                      f"{self._tag(track)}Đã gửi lệnh mở ngăn {track.slot_number} "
                      f"nhưng ESP32 không xác nhận trong {int(self.ACK_TIMEOUT)} giây")
        for track in to_expire:
            self._log(track.user_id, track.slot_id, self.METHOD_DOOR, "FAILED",
                      f"{self._tag(track)}Khoá ngăn {track.slot_number} đã nhả "
                      f"nhưng không ai mở cửa trong {int(self.OPEN_GRACE)} giây")
        for track in to_settle:
            self._log_closed(track)
        for track in to_warn:
            self._warn_left_open(track)
        if not_declared is not None:
            self._report_not_declared(not_declared)

    def _advance_shared(self, now):
        """Cho phiên ngăn chung đi tiếp; kết thúc khi đã xong hẳn.

        Gọi khi đang giữ self._lock. Trả DoorTrack của phiên vừa hết giờ khai
        báo (để ghi nhật ký ngoài khoá), hoặc None.
        """
        turn = self._shared
        if turn is None:
            return None

        if turn.closed_at is None:
            # Mở hỏng (khoá nhả mà không mở cửa, ESP32 lỗi): giữ phiên thêm một
            # lúc cho nút "Mở khoá lại", rồi trả ngăn cho người khác.
            if (turn.track.phase in DoorPhase.FINISHED and turn.failed_at
                    and now - turn.failed_at >= self.REOPEN_WINDOW):
                self._shared = None
            return None

        timed_out = None
        if (turn.needs_declare and not turn.declared
                and now - turn.closed_at >= self._declare_timeout()):
            turn.declared = True
            timed_out = turn.track

        declare_ok = not turn.needs_declare or turn.declared
        scan_ok = (not turn.scan_expected or turn.scan_done
                   or now - turn.closed_at >= self.SCAN_WAIT)
        if declare_ok and scan_ok:
            self._shared = None
        return timed_out

    def _report_not_declared(self, track):
        name = track.user_name or "Người dùng"
        minutes = max(1, round(self._declare_timeout() / 60))
        message = (f"{name} đóng cửa ngăn chung nhưng không khai báo lấy/bỏ đồ "
                   f"trong {minutes} phút")
        self._log(track.user_id, track.slot_id, "KIOSK", "FAILED",
                  self._tag(track) + message)
        self._alert(f"not_declared_{track.session_id}", 60,
                    "Ngăn chung: có lượt không khai báo",
                    message + ". Kiểm tra lại tồn kho ngăn chung.", "WARNING")

    def _check_link(self, now):
        """Theo dõi kết nối ESP32 bằng cách hỏi thẳng ESP32Service."""
        from app.services.esp32_service import ESP32Service

        esp32 = ESP32Service()
        online = esp32.is_online()
        if online:
            if self._offline_since is not None:
                self._link_blips += 1
                print(f"[DoorMonitor] Bộ điều khiển khoá rớt kết nối "
                      f"{now - self._offline_since:.1f} s rồi tự nối lại "
                      f"(lần {self._link_blips}, không báo lỗi).")
                self._offline_since = None
            if self._link_online is not True:
                self._link_online = True
                self._on_online()
        elif self._link_online is True:
            if self._offline_since is None:
                self._offline_since = now
            elif now - self._offline_since >= self.OFFLINE_GRACE:
                self._offline_since = None
                self._link_online = False
                self._on_offline()
        elif (self._link_online is None
              and now - self._started_at >= self.STARTUP_OFFLINE_AFTER):
            # Khởi động xong mà mãi không thấy ESP32
            self._link_online = False
            if esp32.status()["running"]:
                self._on_offline()

    @staticmethod
    def _cfg(key, fallback):
        """Giá trị trong trang Cấu hình (nếu admin đã đặt), ngược lại hằng số của lớp."""
        try:
            from app.services.system_config_service import SystemConfigService
            return SystemConfigService.number(key, fallback)
        except Exception:
            return fallback

    def _declare_timeout(self):
        return self._cfg("declare_timeout_seconds", self.DECLARE_TIMEOUT)

    def _refresh_warn_seconds(self, now):
        """Ngưỡng quên đóng cửa lấy từ Cấu hình (door_open_warn_seconds)."""
        if now - self._warn_read_at < 30:
            return
        self._warn_read_at = now
        try:
            from app.services.system_config_service import SystemConfigService
            value = int(SystemConfigService.get_value(
                "door_open_warn_seconds", self.DEFAULT_WARN_SECONDS))
            self._warn_seconds = max(10, min(value, 3600))
        except Exception:
            self._warn_seconds = self.DEFAULT_WARN_SECONDS

    def _log_closed(self, track):
        seconds = track.open_seconds()
        if track.authorized:
            who = f" ({track.user_name})" if track.user_name else ""
            self._log(track.user_id, track.slot_id, self.METHOD_DOOR, "SUCCESS",
                      f"{self._tag(track)}Cửa ngăn {track.slot_number} đã đóng "
                      f"sau {seconds} giây{who}")
        else:
            extra = f", {track.note}" if track.note else ", không có lệnh mở"
            self._log(None, track.slot_id, self.METHOD_DOOR, "SUCCESS",
                      f"Cửa ngăn {track.slot_number} đã đóng lại (mở "
                      f"{seconds} giây{extra})")

    def _warn_left_open(self, track):
        who = (f" Người mở gần nhất: {track.user_name}."
               if track.user_name else "")
        self._alert(
            f"left_open_{track.slot_number}", self.WARN_REPEAT_SECONDS,
            f"Ngăn {track.slot_number} chưa đóng cửa",
            f"Cửa ngăn {track.slot_number} đã mở {track.open_seconds()} giây "
            f"mà chưa đóng (ngưỡng {self._warn_seconds} giây).{who}",
            "WARNING")

    # ------------------------------------------------------------------ #
    #  Tiện ích
    # ------------------------------------------------------------------ #

    def _finish(self, track, phase, session_status, publish):
        """Kết thúc một lượt. Gọi khi đang giữ self._lock."""
        track.phase = phase
        track.finished_at = time.time()
        if self._tracks.get(track.slot_number) is track:
            del self._tracks[track.slot_number]
        turn = self._shared
        if turn is not None and turn.track is track:
            if phase == DoorPhase.CLOSED:
                # Cửa ngăn chung đóng: còn chờ khai báo và chờ camera chụp khay
                turn.closed_at = track.finished_at
                turn.scan_expected = publish and self._tray_camera_running()
            else:
                turn.failed_at = track.finished_at
        self._set_session(track.session_id, session_status, ended=True)
        if publish:
            self._bus.publish(Event(DoorEvent.SETTLED_CLOSED, {
                "slot_number": track.slot_number,
                "session_id": track.session_id,
                "authorized": track.authorized,
            }))

    def _set_session(self, session_id, status, ended):
        if not session_id:
            return
        from flask import has_app_context
        if not has_app_context():
            with self._app.app_context():
                return self._set_session(session_id, status, ended)
        from app.models.base import now_vn
        from app.repositories.locker_session_repository import (
            LockerSessionRepository,
        )
        try:
            session = LockerSessionRepository.get_by_id(session_id)
            if session is None:
                return
            session.status = status
            session.ended_at = now_vn() if ended else None
            LockerSessionRepository.update()
        except Exception as e:
            print(f"[DoorMonitor] Không cập nhật được phiên {session_id}: {e!r}")

    TIMING_FILE = "open_timing.jsonl"

    def _write_timing(self, track):
        """Ghi một dòng JSON độ trễ mở tủ vào instance/open_timing.jsonl.

        Chỉ để đo cho báo cáo, không hiện trên giao diện. Các khoảng tính bằng
        ms từ mốc time.time() nên chính xác tới mili giây, khác nhật ký DB chỉ
        ghi tới giây. Lỗi ghi file thì bỏ qua, không ảnh hưởng luồng mở tủ.
        """
        t = track.timing or {}

        def ms(a, b):
            if a is None or b is None:
                return None
            return round((b - a) * 1000)

        row = {
            "at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "session_id": track.session_id,
            "slot": track.slot_number,
            "method": track.method,
            "page_to_recognized_ms": ms(t.get("page_at"), t.get("recognized_at")),
            "recognized_to_submit_ms": ms(t.get("recognized_at"), t.get("submit_at")),
            "submit_to_ack_ms": ms(t.get("submit_at"), track.acked_at),
            "command_to_ack_ms": ms(track.sent_at, track.acked_at),
            "page_to_ack_ms": ms(t.get("page_at"), track.acked_at),
        }
        try:
            import json
            path = os.path.join(self._app.instance_path, self.TIMING_FILE)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except Exception as e:
            print(f"[DoorMonitor] Không ghi được độ trễ mở tủ: {e!r}")

    @staticmethod
    def _tag(track_or_session_id):
        """Tiền tố "[phiên #id] " cho nhật ký; rỗng nếu không biết phiên."""
        session_id = getattr(track_or_session_id, "session_id", track_or_session_id)
        return f"[phiên #{session_id}] " if session_id else ""

    @staticmethod
    def _tray_camera_running():
        try:
            from app import get_tray_camera_service
            service = get_tray_camera_service()
            return bool(service is not None and service.running)
        except Exception:
            return False

    def _slot_id(self, slot_number):
        try:
            from app.repositories.locker_slot_repository import (
                LockerSlotRepository,
            )
            slot = LockerSlotRepository.get_by_slot_number(slot_number)
            return slot.id if slot else None
        except Exception:
            return None

    def _set_slots_physical(self, status):
        """Đánh dấu mọi ngăn ONLINE/OFFLINE theo kết nối ESP32."""
        try:
            from app.enums.slot import PhysicalStatus
            from app.extensions import db
            from app.repositories.locker_slot_repository import (
                LockerSlotRepository,
            )
            target = PhysicalStatus[status]
            changed = False
            for slot in LockerSlotRepository.get_all_slots():
                if slot.physical_status != target:
                    slot.physical_status = target
                    changed = True
            if changed:
                db.session.commit()
        except Exception as e:
            print(f"[DoorMonitor] Không cập nhật được trạng thái ngăn: {e!r}")

    def _log(self, user_id, slot_id, method, result, message):
        try:
            from app.models import AccessLog
            from app.repositories.access_log_repository import (
                AccessLogRepository,
            )
            AccessLogRepository.create(AccessLog(
                user_id=user_id, slot_id=slot_id, method=method,
                result=result, message=(message or "")[:255]))
        except Exception as e:
            print(f"[DoorMonitor] Không ghi được nhật ký: {e!r}")

    def _alert(self, key, cooldown, title, message, level):
        try:
            from app.enums.alert import AlertLevel
            from app.services.alert_service import AlertService
            AlertService.create_alert_throttled(
                key, cooldown, title=title, message=message,
                level=AlertLevel[level])
        except Exception as e:
            print(f"[DoorMonitor] Không tạo được cảnh báo: {e!r}")
