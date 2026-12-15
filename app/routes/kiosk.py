from flask import (
    Blueprint,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    jsonify,
    session,
    abort,
    Response,
    g,
)

import time

from app.services.locker_service import LockerService
from app.services.auth_service import AuthService
from app.services.user_service import UserService
from app.services.event_service import EventBus, EventType
from app.services.kiosk_camera_service import KioskCameraService

kiosk = Blueprint(
    "kiosk",
    __name__,
    url_prefix="/kiosk"
)

LOCKED_MESSAGE = (
    "Tài khoản đã bị khóa do nhập sai quá 3 lần. "
    "Vui lòng liên hệ admin để được mở khóa."
)

# Kết quả nhận diện khuôn mặt được giữ trong session (cookie có ký) tối đa
# chừng này giây. Trang chỉ gửi form rỗng để xác nhận, server lấy user_id từ
# session chứ không tin user_id do trình duyệt gửi lên.
FACE_MATCH_TTL = 15


@kiosk.context_processor
def _kiosk_template_vars():
    """Biến dùng chung cho mọi template kiosk."""
    on_device = KioskCameraService.is_local(request.remote_addr)
    return {
        # Trang đang mở trên chính màn hình của Pi: ẩn con trỏ, bật bàn phím ảo
        "kiosk_on_device": on_device,
        # Dùng Pi Camera của backend thay cho getUserMedia
        "kiosk_backend_camera": on_device and KioskCameraService.worker_running(),
    }


def _remember_face_match(user_id, confidence, live_prob=None):
    session["kiosk_face"] = {
        "user_id": int(user_id),
        "confidence": float(confidence),
        "live_prob": float(live_prob) if live_prob is not None else None,
        "at": time.time(),
    }


def _face_claim():
    """Lấy (user_id, confidence, live_prob) cho bước xác nhận mở tủ bằng mặt.

    Chỉ tin kết quả server đã tự nhận diện (lưu trong session, dùng 1 lần),
    không bao giờ tin user_id do trình duyệt gửi lên.
    """
    data = session.pop("kiosk_face", None)
    if data and time.time() - data.get("at", 0) <= FACE_MATCH_TTL:
        # Mốc thời gian để đo độ trễ "mở trang nhận diện → khoá nhả"
        # (DoorMonitorService ghi ra instance/open_timing.jsonl khi có ACK).
        attempt = session.get("kiosk_face_try") or {}
        g.open_timing = {"page_at": attempt.get("t0"),
                         "recognized_at": data.get("at"),
                         "submit_at": time.time()}
        return data["user_id"], data["confidence"], data.get("live_prob")
    return None, None, None


# ---------- Theo dõi một lượt thử khuôn mặt ----------
# Trang kiosk gửi ảnh nhận diện khoảng 1,4 lần/giây. Ghi log mỗi khung hình thì
# vài giây đã ra hàng chục dòng, nên mỗi lượt vào trang khuôn mặt chỉ ghi tối
# đa 1 dòng "mặt lạ" và 1 dòng "mặt giả". Lượt tính từ lúc mở trang.

# Có mặt mà không khớp ai liên tục ngần này khung (~3,5 giây) thì mới ghi,
# để người vừa bước tới chưa kịp đứng yên không bị tính là thất bại.
UNKNOWN_FRAMES_TO_LOG = 5


def _start_face_attempt(page):
    # Kiosk chỉ có một trình duyệt nên mọi người dùng chung một cookie. Bỏ kết
    # quả nhận diện cũ (của người đứng trước) để không ai dùng nhầm nó.
    session.pop("kiosk_face", None)
    session["kiosk_face_try"] = {"page": page, "unknown": 0, "best": 0.0,
                                 "logged_unknown": False, "logged_spoof": False,
                                 "t0": time.time()}


def _attempt_slot(page, user=None):
    """Ngăn liên quan tới lượt thử: ngăn chung, hoặc ngăn riêng của user."""
    if page == "shared":
        return LockerService.get_slot_by_number(1)
    if user is not None:
        return LockerService.get_personal_slot(user)
    return None


def _track_face_attempt(rgb, r):
    """Cập nhật lượt thử theo kết quả nhận diện r, ghi log khi đủ điều kiện."""
    from app.services.audit_service import AuditService

    state = session.get("kiosk_face_try")
    if not state:
        return

    has_face = r["bbox"] is not None
    spoof = r["user_id"] is None and r["live_prob"] is not None

    if spoof:
        if not state["logged_spoof"]:
            matched = UserService.get_user(r["matched_user_id"]) \
                if r["matched_user_id"] else None
            AuditService.kiosk_face_spoof(
                _attempt_slot(state["page"], matched), matched,
                r["confidence"], r["live_prob"], rgb)
            state["logged_spoof"] = True
    elif has_face and r["user_id"] is None:
        state["unknown"] += 1
        state["best"] = max(state["best"], float(r["confidence"] or 0.0))
        if state["unknown"] >= UNKNOWN_FRAMES_TO_LOG and not state["logged_unknown"]:
            AuditService.kiosk_face_unknown(
                _attempt_slot(state["page"]), state["best"], rgb)
            state["logged_unknown"] = True

    session["kiosk_face_try"] = state


# Đã nhận ra mặt mà vẫn không mở được (ESP32 offline, khoá tài khoản, không có
# quyền / chưa có ngăn): KHÔNG quay lại trang khuôn mặt. Trang đó tự nhận diện
# và tự gửi lại ngay, nên lỗi lặp vài lần mỗi giây và ghi hàng chục dòng FAILED
# (thấy trên Pi 3/12: rút ESP32 → 23 dòng trong 25 s). Về màn chọn ngăn kèm
# thông báo; muốn thử lại thì người dùng tự bấm.
FACE_FAIL_ENDPOINT = "kiosk.open_locker"


def _open_failed_redirect(endpoint, **kwargs):
    """Xác thực đúng nhưng không mở được (ESP32 không phản hồi...).

    OpenService đã ghi log FAILED và flash lý do; chỉ thêm câu chung nếu chưa
    có thông báo nào.
    """
    if not session.get("_flashes"):
        flash("Không mở được ngăn tủ. Vui lòng thử lại hoặc báo quản trị viên.",
              "danger")
    return redirect(url_for(endpoint, **kwargs))


def _monitor():
    """DoorMonitorService nếu đang chạy, None nếu không (khi đó không có luật phiên)."""
    from app.services.door_monitor_service import DoorMonitorService
    monitor = DoorMonitorService()
    return monitor if monitor.running else None


def _shared_turn():
    """Phiên ngăn chung đang chạy (luật lần lượt), None nếu ngăn chung rảnh."""
    monitor = _monitor()
    return monitor.shared_turn_info() if monitor else None


def _shared_busy_page():
    """Màn "ngăn chung đang có người dùng". None nếu ngăn chung đang rảnh."""
    info = _shared_turn()
    if not info:
        return None
    return render_template("kiosk/shared_busy.html", info=info)


# ---------- Màn hình chính ----------

@kiosk.route("/")
def home():

    # Về màn hình chính giữa lúc đăng ký (bỏ ngang, hết giờ chờ) thì huỷ tài
    # khoản đăng ký dở để không sót tài khoản rác.
    _discard_pending_registration()
    # Về trang chủ là rời lượt mở tủ trên màn hình này: người kế tiếp không
    # được thấy hay khai báo thay cho lượt của người trước. Phiên vẫn chạy ở
    # server (cửa vẫn được theo dõi); người mở ngăn chung quay lại khai báo
    # bằng mục "Chờ khai báo" và phải xác thực lại.
    session.pop("kiosk_open", None)
    monitor = _monitor()
    return render_template(
        "kiosk/index.html",
        pending=monitor.pending_declaration() if monitor else None)


@kiosk.route("/open")
def open_locker():

    return render_template("kiosk/open.html", shared_turn=_shared_turn())


@kiosk.route("/api/shared-status")
def api_shared_status():
    """Ngăn chung đang rảnh hay đang có phiên. Màn chờ gọi liên tục."""
    info = _shared_turn()
    if not info:
        return jsonify(busy=False)
    return jsonify(busy=True, user_name=info["user_name"], stage=info["stage"],
                   stage_text=info["stage_text"], session_id=info["session_id"],
                   declare_left=info["declare_left"])


# ---------- Ngăn dùng chung ----------

@kiosk.route("/shared")
def shared():

    # Ngăn chung theo luật lần lượt: đang có phiên thì hiện màn chờ, không
    # nhận diện. ?mine=1: chính người đang mở muốn xác thực lại (khoá nhả mà
    # chưa kịp kéo cửa); server vẫn kiểm đúng người mới cho mở.
    if not request.args.get("mine"):
        busy = _shared_busy_page()
        if busy is not None:
            return busy
    _start_face_attempt("shared")
    return render_template("kiosk/shared.html")


@kiosk.route("/shared/face", methods=["POST"])
def verify_shared_face():

    user_id, confidence, live_prob = _face_claim()
    slot = LockerService.get_slot_by_number(1)

    user, locked = AuthService.verify_face(
        user_id,
        confidence,
        require_shared_access=True,
        live_prob=live_prob,
        slot=slot,
    )

    if user:
        opened = LockerService.open_shared(user, method="FACE")
        if opened:
            return _door_redirect(opened, slot, user)
        if getattr(opened, "busy", False):
            return redirect(url_for("kiosk.shared"))
        return _open_failed_redirect(FACE_FAIL_ENDPOINT)

    if locked:
        flash(LOCKED_MESSAGE, "danger")
    elif user_id and not user:
        flash("Bạn không có quyền dùng ngăn dùng chung", "danger")
    else:
        flash("Không nhận diện được khuôn mặt", "danger")

    return redirect(url_for(FACE_FAIL_ENDPOINT if user_id else "kiosk.shared"))


# Mã người dùng vừa gõ khi nhập sai mật khẩu ở ngăn chung: giữ lại (dùng một lần)
# để màn mở lại thẳng bước 2, người dùng chỉ gõ lại mật khẩu. Muốn đổi mã thì tự
# bấm "Nhập lại mã người dùng". Mã không bí mật nên giữ trong session là được.
SHARED_CODE_KEY = "kiosk_shared_code"


@kiosk.route("/shared/password")
def shared_password():

    if not request.args.get("mine"):
        busy = _shared_busy_page()
        if busy is not None:
            return busy
    return render_template("kiosk/shared_password.html",
                           prefill_code=session.pop(SHARED_CODE_KEY, None))


@kiosk.route("/shared/password", methods=["POST"])
def verify_shared_password():

    code = request.form.get("user_code", "").strip()
    user, _status, message = AuthService.verify_shared_password(
        code, request.form.get("password", ""))

    if user:
        session.pop(SHARED_CODE_KEY, None)
        opened = LockerService.open_shared(user, method="PASSWORD")
        if opened:
            return _door_redirect(
                opened, LockerService.get_slot_by_number(1), user)
        if getattr(opened, "busy", False):
            return redirect(url_for("kiosk.shared"))
        return _open_failed_redirect("kiosk.shared_password")

    if code.isdigit() and len(code) <= 10:
        session[SHARED_CODE_KEY] = code
    flash(message, "danger")

    return redirect(url_for("kiosk.shared_password"))


# ---------- Ngăn cá nhân ----------

@kiosk.route("/personal")
def personal():

    _start_face_attempt("personal")
    return render_template("kiosk/personal.html")


@kiosk.route("/personal/face", methods=["POST"])
def verify_personal_face():

    user_id, confidence, live_prob = _face_claim()

    user, locked = AuthService.verify_face(user_id, confidence,
                                           live_prob=live_prob)

    slot = LockerService.get_personal_slot(user) if user else None

    if user and not slot:
        from app.services.audit_service import AuditService
        AuditService.kiosk_face_denied(
            user, None, f"{user.full_name} chưa được gán ngăn cá nhân")

    if user and slot:
        opened = LockerService.open_personal(user, slot, method="FACE")
        if opened:
            return _door_redirect(opened, slot, user)
        return _open_failed_redirect(FACE_FAIL_ENDPOINT)

    if locked:
        flash(LOCKED_MESSAGE, "danger")
    else:
        flash("Không nhận diện được người dùng có ngăn cá nhân", "danger")

    return redirect(url_for(FACE_FAIL_ENDPOINT if user_id else "kiosk.personal"))


@kiosk.route("/personal/password")
def select_personal_slot():

    return render_template(
        "kiosk/personal_slots.html",
        slots=LockerService.get_user_slots()
    )


@kiosk.route("/personal/password/<int:slot_id>")
def personal_password(slot_id):

    slot = LockerService.get_slot(slot_id)

    if not slot or not slot.owner:
        return redirect(url_for("kiosk.select_personal_slot"))

    return render_template("kiosk/personal_password.html", slot=slot)


@kiosk.route("/personal/password/<int:slot_id>", methods=["POST"])
def verify_personal_password(slot_id):

    password = request.form["password"]

    user, locked = AuthService.verify_personal_password(slot_id, password)

    slot = LockerService.get_slot(slot_id)

    if user and slot:
        opened = LockerService.open_personal(user, slot, method="PASSWORD")
        if opened:
            return _door_redirect(opened, slot, user)
        return _open_failed_redirect("kiosk.personal_password", slot_id=slot_id)

    flash(LOCKED_MESSAGE if locked else "Sai mật khẩu", "danger")

    return redirect(
        url_for("kiosk.personal_password", slot_id=slot_id)
    )


# ---------- Sau khi mở khoá: chờ đóng cửa ----------
# Lượt mở tủ vừa xong được nhớ trong session (cookie có ký) dưới khoá
# "kiosk_open". Các trang bên dưới chỉ làm việc với đúng lượt đó, không nhận
# id ngăn hay id người dùng từ URL.

OPEN_SESSION_KEY = "kiosk_open"
# Sau khi mở khoá, phiếu này còn hiệu lực chừng này giây (đủ để mở cửa, lấy
# đồ, đóng cửa và khai báo).
OPEN_TICKET_TTL = 20 * 60


def _door_redirect(opened, slot, user):
    """Nhớ lượt mở vừa gửi rồi chuyển sang màn chờ đóng cửa."""
    session[OPEN_SESSION_KEY] = {
        "token": opened.token,
        "session_id": opened.session_id,
        "slot_id": slot.id,
        "slot_number": slot.slot_number,
        "shared": slot.slot_number == 1,
        "user_id": user.id,
        "user_name": user.full_name,
        "at": time.time(),
        "declared": False,
    }
    if not opened.token:
        # Bộ giám sát cửa không chạy: không theo dõi được cửa, dùng màn kết
        # quả đơn giản như trước.
        return redirect(url_for("kiosk.done"))
    return redirect(url_for("kiosk.door"))


def _open_ticket():
    """Lượt mở tủ của phiên kiosk này, None nếu không có hoặc đã quá hạn."""
    ticket = session.get(OPEN_SESSION_KEY)
    if not ticket:
        return None
    if time.time() - ticket.get("at", 0) > OPEN_TICKET_TTL:
        session.pop(OPEN_SESSION_KEY, None)
        return None
    return ticket


@kiosk.route("/door")
def door():
    """Màn chờ: hiện trạng thái khoá và cửa theo cảm biến thật."""
    ticket = _open_ticket()
    if not ticket or not ticket.get("token"):
        return redirect(url_for("kiosk.home"))
    return render_template("kiosk/door.html", ticket=ticket)


@kiosk.route("/api/door")
def api_door():
    """Trạng thái lượt mở hiện tại. Trang /door gọi liên tục."""
    from app.services.door_monitor_service import DoorMonitorService, DoorPhase

    ticket = _open_ticket()
    if not ticket or not ticket.get("token"):
        return jsonify(phase="gone", next=url_for("kiosk.home"))

    state = DoorMonitorService().state(ticket["token"])
    if state is None:
        return jsonify(phase="gone", next=url_for("kiosk.home"))

    if state["phase"] == DoorPhase.CLOSED:
        state["next"] = (url_for("kiosk.shared_declare") if ticket["shared"]
                         else url_for("kiosk.done"))
    return jsonify(state)


@kiosk.route("/door/reopen", methods=["POST"])
def door_reopen():
    """Nút "Mở khoá lại" khi khoá đã nhả mà chưa kịp kéo cửa."""
    from app.services.door_monitor_service import DoorMonitorService

    ticket = _open_ticket()
    if not ticket or not ticket.get("token"):
        return jsonify(ok=False, message="Phiên mở tủ đã hết hạn."), 403

    ok, message = DoorMonitorService().reopen(ticket["token"])
    if ok:
        from app.services.access_log_service import AccessLogService
        AccessLogService.write(
            user=UserService.get_user(ticket["user_id"]),
            slot=LockerService.get_slot(ticket["slot_id"]),
            method="KIOSK", result="SUCCESS",
            message=(f"{DoorMonitorService._tag(ticket.get('session_id'))}"
                     f"Mở khoá lại ngăn {ticket['slot_number']} ở kiosk"))
    return jsonify(ok=ok, message=message), (200 if ok else 409)


# ---------- Ngăn dùng chung: khai báo lấy ra / bỏ vào ----------

def _declare_allowed(ticket):
    """Phiên của phiếu này còn chờ khai báo không (chưa hết giờ, chưa khai)."""
    monitor = _monitor()
    if monitor is None or not ticket.get("token") or not ticket.get("session_id"):
        return True     # không theo dõi được phiên: giữ cách cũ
    return monitor.can_declare(ticket["session_id"])


def _declare_expired():
    session.pop(OPEN_SESSION_KEY, None)
    flash("Lượt này không còn chờ khai báo (đã khai báo hoặc đã quá thời gian).",
          "warning")
    return redirect(url_for("kiosk.home"))


@kiosk.route("/shared/declare")
def shared_declare():
    from app.services.shared_stock_service import SharedStockService

    ticket = _open_ticket()
    if not ticket or not ticket.get("shared"):
        return redirect(url_for("kiosk.home"))
    if ticket.get("declared"):
        return redirect(url_for("kiosk.done"))
    if not _declare_allowed(ticket):
        return _declare_expired()

    return render_template(
        "kiosk/shared_declare.html",
        ticket=ticket,
        items=SharedStockService.items(),
        max_per_item=SharedStockService.MAX_PER_DECLARE,
    )


@kiosk.route("/shared/declare", methods=["POST"])
def shared_declare_submit():
    from app.services.shared_stock_service import SharedStockService

    ticket = _open_ticket()
    if not ticket or not ticket.get("shared"):
        return redirect(url_for("kiosk.home"))
    if ticket.get("declared"):
        return redirect(url_for("kiosk.done"))
    if not _declare_allowed(ticket):
        return _declare_expired()

    deltas = {}
    for item in SharedStockService.items():
        deltas[item.id] = request.form.get(f"delta_{item.id}", type=int) or 0

    user = UserService.get_user(ticket["user_id"])
    ok, message, written = SharedStockService.declare(
        user, ticket.get("session_id"), deltas)
    if not ok:
        flash(message, "danger")
        return redirect(url_for("kiosk.shared_declare"))

    summary = SharedStockService.describe(written)
    # Nhật ký khai báo, kể cả khai "không lấy gì" (trường hợp này không có
    # dòng giao dịch nào). Đồng thời đánh dấu phiên ngăn chung đã khai báo.
    from app.services.door_monitor_service import DoorMonitorService
    DoorMonitorService().record_declaration(
        ticket.get("session_id"), user, ticket.get("slot_id"), summary)

    ticket["declared"] = True
    ticket["summary"] = summary
    session[OPEN_SESSION_KEY] = ticket
    return redirect(url_for("kiosk.done"))


# ---------- Quay lại khai báo (sau khi người khác dùng màn hình) ----------
# Kiosk chỉ có một màn hình: người mở ngăn chung có thể rời màn hình cho người
# sau mở ngăn cá nhân, đóng cửa xong mới quay lại khai báo. Khi đó phải xác
# thực lại và phải đúng người đã mở, để người khác không khai báo thay.

def _pending_for(session_id):
    monitor = _monitor()
    info = monitor.pending_declaration() if monitor else None
    return info if info and info["session_id"] == session_id else None


def _no_pending():
    flash("Lượt này không còn chờ khai báo.", "warning")
    return redirect(url_for("kiosk.home"))


def _resume_declare(info, user, how):
    """Xác thực lại đúng người: cấp phiếu khai báo cho đúng phiên đó."""
    from app.services.access_log_service import AccessLogService
    from app.services.door_monitor_service import DoorMonitorService

    slot = LockerService.get_slot(info["slot_id"])
    AccessLogService.write(
        user=user, slot=slot, method="KIOSK", result="SUCCESS",
        message=(f"{DoorMonitorService._tag(info['session_id'])}{user.full_name} "
                 f"xác thực lại ({how}) để khai báo ngăn chung"))
    session[OPEN_SESSION_KEY] = {
        "token": info["token"],
        "session_id": info["session_id"],
        "slot_id": info["slot_id"],
        "slot_number": info["slot_number"],
        "shared": True,
        "user_id": user.id,
        "user_name": user.full_name,
        "at": time.time(),
        "declared": False,
    }
    return redirect(url_for("kiosk.shared_declare"))


@kiosk.route("/declare/<int:session_id>")
def declare_verify(session_id):
    info = _pending_for(session_id)
    if not info:
        return _no_pending()
    _start_face_attempt("shared")
    return render_template("kiosk/declare_verify.html", info=info)


@kiosk.route("/declare/<int:session_id>/face", methods=["POST"])
def declare_verify_face(session_id):
    from app.services.access_log_service import AccessLogService
    from app.services.door_monitor_service import DoorMonitorService

    info = _pending_for(session_id)
    if not info:
        return _no_pending()

    user_id, confidence, live_prob = _face_claim()
    slot = LockerService.get_slot(info["slot_id"])
    user, locked = AuthService.verify_face(user_id, confidence,
                                           live_prob=live_prob, slot=slot)
    if user and user.id == info["user_id"]:
        return _resume_declare(info, user, "khuôn mặt")

    if user:
        AccessLogService.write(
            user=user, slot=slot, method="FACE", result="FAILED",
            message=(f"{DoorMonitorService._tag(session_id)}Xác thực lại để khai "
                     f"báo: nhận ra {user.full_name}, không phải người đã mở "
                     f"({info['user_name']})"))
        flash(f"Chỉ {info['user_name']} mới khai báo được cho lượt này.", "danger")
    elif locked:
        flash(LOCKED_MESSAGE, "danger")
    else:
        flash("Không nhận diện được khuôn mặt", "danger")
    return redirect(url_for("kiosk.declare_verify", session_id=session_id))


@kiosk.route("/declare/<int:session_id>/password")
def declare_password(session_id):
    info = _pending_for(session_id)
    if not info:
        return _no_pending()
    return render_template("kiosk/declare_password.html", info=info)


@kiosk.route("/declare/<int:session_id>/password", methods=["POST"])
def declare_password_submit(session_id):
    info = _pending_for(session_id)
    if not info:
        return _no_pending()

    owner = UserService.get_user(info["user_id"])
    slot = LockerService.get_slot(info["slot_id"])
    # Sai mật khẩu được AuthService ghi nhật ký và tính vào số lần sai
    user, locked = AuthService.verify_user_password(
        owner, request.form.get("password", ""), slot=slot)
    if user:
        return _resume_declare(info, user, "mật khẩu")

    flash(LOCKED_MESSAGE if locked else "Sai mật khẩu", "danger")
    return redirect(url_for("kiosk.declare_password", session_id=session_id))


@kiosk.route("/api/tray")
def api_tray():
    """Camera khay thấy những loại đồ nào sau lượt mở này (để hiện tham khảo)."""
    from app import get_tray_camera_service
    from app.services.tray_scan_service import TrayScanService

    ticket = _open_ticket()
    if not ticket or not ticket.get("shared"):
        return jsonify(status="none")

    service = get_tray_camera_service()
    if service is None or not service.running:
        return jsonify(status="disabled")

    scan = TrayScanService.for_session(ticket.get("session_id"))
    if scan is None:
        # Chưa chụp xong. Quá 20 giây kể từ lúc vào trang thì thôi chờ.
        return jsonify(status="pending")
    if scan.status != "counted":
        return jsonify(status="unavailable")
    return jsonify(status="done", names=TrayScanService.seen_names(scan),
                   foreign=scan.foreign_count or 0)


# ---------- Kết quả ----------

@kiosk.route("/done")
def done():
    """Màn kết thúc một lượt mở tủ."""
    ticket = session.pop(OPEN_SESSION_KEY, None)
    if not ticket:
        return redirect(url_for("kiosk.home"))
    return render_template("kiosk/success.html", ticket=ticket)


# ---------- API nhận diện qua browser camera ----------
# Frontend dùng getUserMedia() để mở webcam của laptop/máy client,
# capture frame → base64 → POST lên đây → backend nhận diện → trả kết quả.
# Không cần CameraService always-on, không xung đột camera giữa các trang.


@kiosk.route("/api/recognize", methods=["POST"])
def api_recognize():
    """
    Nhận 1 frame ảnh (base64) từ browser, chạy nhận diện, trả kết quả.

    Request JSON:
        {"image": "data:image/jpeg;base64,...."}

    Response:
        {"user_id": 1, "confidence": 0.72}   ← match
        {"user_id": null, "confidence": 0.0} ← không match / không có mặt
    """
    import base64
    import cv2
    import numpy as np

    # Trên Pi, kiosk thật dùng /api/recognize-camera. Endpoint này nhận ảnh
    # do trình duyệt gửi lên, nếu mở cho cả LAN thì ai trong mạng cũng gửi
    # được ảnh của người khác để lấy phiên nhận diện rồi mở tủ từ xa.
    if not KioskCameraService.is_local(request.remote_addr):
        abort(403)

    data = request.get_json(silent=True) or {}
    img_b64 = data.get("image", "")

    if "," in img_b64:
        img_b64 = img_b64.split(",", 1)[1]  # bỏ prefix "data:image/jpeg;base64,"

    try:
        img_bytes = base64.b64decode(img_b64)
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return jsonify({"user_id": None, "confidence": 0.0, "error": "invalid_image"})
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except Exception as e:
        return jsonify({"user_id": None, "confidence": 0.0, "error": str(e)})

    return _recognition_response(rgb)


@kiosk.route("/api/recognize-camera", methods=["POST"])
def api_recognize_camera():
    """Như /api/recognize nhưng lấy ảnh từ Pi Camera của backend.

    Dùng khi trang kiosk mở trên chính màn hình của Pi (Chromium không mở
    được camera CSI). Chỉ nhận request từ localhost.
    """
    if not KioskCameraService.is_local(request.remote_addr):
        abort(403)

    rgb = KioskCameraService.current_frame()
    if rgb is None:
        return jsonify({"user_id": None, "confidence": 0.0,
                        "error": "no_frame"})

    return _recognition_response(rgb)


@kiosk.route("/camera/stream")
def camera_stream():
    """MJPEG xem trước từ Pi Camera, chỉ cho localhost."""
    if not KioskCameraService.available(request.remote_addr):
        abort(403)
    return Response(KioskCameraService.mjpeg_stream(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@kiosk.route("/camera/status")
def camera_status():
    return jsonify(available=KioskCameraService.available(request.remote_addr))


def _recognition_response(rgb):
    from app.services.ai_service import AIService

    r = AIService.recognize_detail(rgb)
    user_id, confidence, live_prob = r["user_id"], r["confidence"], r["live_prob"]

    # Nhớ kết quả ở server. Bước POST /shared/face, /personal/face sau đó
    # đọc lại từ session, không tin user_id trình duyệt gửi lên.
    if user_id:
        _remember_face_match(user_id, confidence, live_prob)

    # Ghi nhật ký mặt lạ / mặt giả cho lượt thử hiện tại (có giới hạn tần suất)
    _track_face_attempt(rgb, r)

    # live_prob khác None mà user_id là None nghĩa là khớp người nhưng bị
    # anti-spoofing chặn. Khác hẳn "mặt lạ" (live_prob là None), nên UI báo
    # khác nhau: mặt giả thì hướng người dùng sang nhập mật khẩu.
    spoof = user_id is None and live_prob is not None

    return jsonify({
        "user_id": user_id,
        "confidence": float(confidence) if confidence else 0.0,
        "spoof": spoof,
        "live_prob": live_prob,
        "message": (
            "Không xác thực được khuôn mặt. Vui lòng đăng nhập bằng mật khẩu."
            if spoof else None
        ),
    })


# ---------- Đăng ký người dùng mới ----------
# Ba bước: 1) nhập thông tin  2) quét khuôn mặt  3) chọn ngăn.
# Tài khoản được tạo ở bước 1 nhưng chỉ tính là xong khi qua bước 3. Tài khoản
# đang đăng ký dở nằm trong session["kiosk_reg"]; mọi endpoint của bước 2 và 3
# chỉ làm việc với đúng tài khoản đó, không nhận user_id từ URL, nên người khác
# không thể chụp mặt vào hay xoá tài khoản của ai khác qua kiosk.

REG_SESSION_KEY = "kiosk_reg"


def _pending_registration_user():
    """User đang đăng ký dở trong phiên này, None nếu không có."""
    data = session.get(REG_SESSION_KEY)
    if not data:
        return None
    user = UserService.get_user(data.get("user_id"))
    if not user:
        session.pop(REG_SESSION_KEY, None)
    return user


def _discard_pending_registration():
    """Huỷ tài khoản đăng ký dở (xoá cả ảnh khuôn mặt), nếu có."""
    data = session.pop(REG_SESSION_KEY, None)
    if data and data.get("user_id"):
        UserService.discard_kiosk_registration(data["user_id"])


def _require_registration(step):
    """Lấy user đang đăng ký, hoặc trả redirect nếu không hợp lệ.

    step "face":  vừa xong bước thông tin.
    step "slots": cần có ít nhất 1 ảnh khuôn mặt đã lưu.
    """
    from app.services.ai_service import AIService

    user = _pending_registration_user()
    if not user:
        flash("Phiên đăng ký đã hết hạn. Vui lòng nhập lại thông tin.", "warning")
        return None, redirect(url_for("kiosk.register_form"))

    if step == "slots" and AIService.get_face_count(user.id) == 0:
        flash("Vui lòng đăng ký khuôn mặt trước khi chọn ngăn.", "warning")
        return None, redirect(url_for("kiosk.register_face"))

    return user, None


@kiosk.route("/register")
def register_start():
    return redirect(url_for("kiosk.register_form"))


@kiosk.route("/register/form")
def register_form():

    # Quay lại bước 1 = làm lại từ đầu. Tài khoản đã tạo trước đó bị bỏ.
    _discard_pending_registration()
    return render_template("kiosk/register_form.html")


@kiosk.route("/register/form", methods=["POST"])
def create_registration():

    _discard_pending_registration()

    success_, message_or_user = UserService.register_self(
        full_name=request.form.get("full_name"),
        email=request.form.get("email"),
        phone=request.form.get("phone"),
        username=request.form.get("username"),
        password=request.form.get("password"),
        confirm_password=request.form.get("confirm_password")
    )

    if not success_:
        flash(message_or_user, "danger")
        # Giữ lại những gì đã gõ (trừ mật khẩu) để khỏi nhập lại từ đầu
        return render_template("kiosk/register_form.html", form=request.form)

    session[REG_SESSION_KEY] = {"user_id": message_or_user.id,
                                "at": time.time()}
    return redirect(url_for("kiosk.register_face"))


@kiosk.route("/register/cancel", methods=["POST"])
def register_cancel():
    """Nút "Nhập lại thông tin" ở bước khuôn mặt: xoá tài khoản vừa tạo."""
    _discard_pending_registration()
    return redirect(url_for("kiosk.register_form"))


@kiosk.route("/register/face")
def register_face():
    """Bước 2: quét khuôn mặt cho tài khoản vừa tạo."""
    from app.services.ai_service import AIService

    user, bounce = _require_registration("face")
    if bounce:
        return bounce

    return render_template(
        "kiosk/register_face_capture.html",
        user=user,
        face_count=AIService.get_face_count(user.id),
    )


def _register_face_frame(rgb):
    """Lưu 1 ảnh khuôn mặt cho tài khoản đang đăng ký, trả JSON."""
    from app.services.ai_service import AIService

    user = _pending_registration_user()
    if not user:
        return jsonify(success=False,
                       message="Phiên đăng ký đã hết hạn."), 403

    if AIService.get_face_count(user.id) >= 20:
        return jsonify(success=False, message="Đã đăng ký đủ số ảnh tối đa."), 400

    if rgb is None:
        return jsonify(success=False, message="Không lấy được ảnh từ camera."), 500

    success_, message = AIService.register_face(user.id, rgb)
    return jsonify(success=success_, message=message,
                   face_count=AIService.get_face_count(user.id))


@kiosk.route("/register/face/save", methods=["POST"])
def kiosk_save_face():
    """Nhận ảnh từ webcam của trình duyệt (khi mở kiosk trên PC)."""
    import base64
    import cv2
    import numpy as np

    image_data = request.json.get("image") if request.is_json else None
    if not image_data:
        return jsonify(success=False, message="Không nhận được ảnh."), 400

    try:
        _, encoded = image_data.split(",", 1)
        arr = np.frombuffer(base64.b64decode(encoded), dtype=np.uint8)
        rgb = cv2.cvtColor(cv2.imdecode(arr, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    except Exception:
        return jsonify(success=False, message="Ảnh không hợp lệ."), 400

    return _register_face_frame(rgb)


@kiosk.route("/register/face/capture-pi", methods=["POST"])
def kiosk_capture_face_pi():
    """Như kiosk_save_face nhưng chụp từ Pi Camera của backend (localhost)."""
    if not KioskCameraService.is_local(request.remote_addr):
        abort(403)
    return _register_face_frame(KioskCameraService.current_frame())


@kiosk.route("/register/slots")
def register_slots():
    """Bước 3: chọn ngăn 1 (dùng chung) và/hoặc một ngăn cá nhân."""
    user, bounce = _require_registration("slots")
    if bounce:
        return bounce

    return render_template(
        "kiosk/register_slots.html",
        user=user,
        shared_slot=LockerService.get_slot_by_number(1),
        personal_slots=LockerService.get_user_slots(),
    )


@kiosk.route("/register/slots", methods=["POST"])
def register_slots_submit():
    from app.services.alert_service import AlertService

    user, bounce = _require_registration("slots")
    if bounce:
        return bounce

    use_shared = request.form.get("use_shared") == "1"
    slot_id = request.form.get("slot_id", type=int) or None

    ok, message = UserService.choose_kiosk_slots(user.id, use_shared, slot_id)
    if not ok:
        flash(message, "danger")
        return redirect(url_for("kiosk.register_slots"))

    # Xong cả 3 bước: tài khoản chính thức, không còn bị huỷ khi về trang chủ
    session.pop(REG_SESSION_KEY, None)

    slot = LockerService.get_personal_slot(user)
    chosen = []
    if use_shared:
        chosen.append("ngăn 1 (dùng chung)")
    if slot:
        chosen.append(f"ngăn {slot.slot_number} (cá nhân)")

    AlertService.create_alert(
        title="Người dùng mới đăng ký qua kiosk",
        message=(f"{user.full_name} (tên đăng nhập {user.username}) vừa tự tạo "
                 f"tài khoản và chọn {', '.join(chosen)}."),
    )

    return redirect(url_for("kiosk.register_success",
                            shared=int(use_shared),
                            slot=slot.slot_number if slot else 0,
                            code=user.user_code))


@kiosk.route("/register/success")
def register_success():

    return render_template(
        "kiosk/register_success.html",
        shared=request.args.get("shared", type=int) == 1,
        slot_number=request.args.get("slot", type=int) or None,
        # Mã người dùng chỉ để hiển thị (không bí mật): ở ngăn chung phải gõ mã
        # này trước mật khẩu.
        user_code=(request.args.get("code", "") if request.args.get("code", "").isdigit() else None),
    )


# ---------------------------------------------------------------------------------------------- #
#  Đăng ký khuôn mặt do admin mở từ web (chỉ màn kiosk trên chính Pi)
# ---------------------------------------------------------------------------------------------- #

@kiosk.route("/api/remote-face")
def api_remote_face():
    """Trang chủ kiosk hỏi: admin vừa mở phiên đăng ký khuôn mặt thì chuyển sang màn đăng ký."""
    from app.services.remote_face_service import RemoteFaceService
    if not KioskCameraService.is_local(request.remote_addr):
        return jsonify(open=False)
    return jsonify(open=RemoteFaceService.kiosk_should_open(),
                   url=url_for("kiosk.remote_face"))


@kiosk.route("/remote-face")
def remote_face():
    from app.services.remote_face_service import RemoteFaceService
    if not KioskCameraService.is_local(request.remote_addr):
        abort(403)
    state = RemoteFaceService.status(from_kiosk=True)
    if not state.get("active"):
        return redirect(url_for("kiosk.home"))
    return render_template("kiosk/remote_face.html", state=state)


@kiosk.route("/remote-face/status.json")
def remote_face_status():
    from app.services.remote_face_service import RemoteFaceService
    if not KioskCameraService.is_local(request.remote_addr):
        abort(403)
    return jsonify(RemoteFaceService.status(from_kiosk=True))


@kiosk.route("/remote-face/<action>", methods=["POST"])
def remote_face_action(action):
    from flask import current_app
    from app.routes.user import _remote_face_action
    if not KioskCameraService.is_local(request.remote_addr):
        abort(403)
    if action == "again":
        abort(403)   # chụp thêm do admin quyết ở trang web
    return _remote_face_action(action, "kiosk", current_app._get_current_object())
