from flask import flash, g, has_request_context

from app.services.access_log_service import AccessLogService
from app.services.esp32_service import ESP32Service


def _wait_link(esp32):
    """Chờ ESP32 nối lại. Kết thúc giao dịch DB của request trước khi chờ: giữ
    giao dịch đang đọc dở mấy giây trong lúc luồng khác ghi DB thì MariaDB 11
    (innodb_snapshot_isolation) từ chối lần ghi sau đó với lỗi 1020 "Record has
    changed since last read" (Pi 8/12/2026, kiosk báo 500)."""
    from app.extensions import db

    db.session.commit()
    return esp32.wait_online()


def _request_timing():
    """Mốc thời gian xác thực kiosk đặt vào flask.g (xem routes/kiosk.py), để
    DoorMonitorService ghi độ trễ đầu cuối. None nếu không có."""
    if not has_request_context():
        return None
    return g.get("open_timing")


class OpenResult:
    """Kết quả gửi lệnh mở. Dùng như bool (True = ESP32 đã nhận lệnh).

    token:      mã của lượt mở, kiosk dùng để hỏi trạng thái cửa.
    session_id: id dòng locker_sessions (None nếu không biết người mở).
    busy:       True nếu bị từ chối vì ngăn chung đang có phiên khác (luật
                lần lượt). busy_info là mô tả phiên đang chặn.
    """

    def __init__(self, sent, token=None, session_id=None, busy=False,
                 busy_info=None):
        self.sent = bool(sent)
        self.token = token
        self.session_id = session_id
        self.busy = busy
        self.busy_info = busy_info

    def __bool__(self):
        return self.sent


class OpenService:
    """
    Gửi lệnh mở ngăn tủ qua ESP32 và ghi access log.

    Chỉ gửi lệnh mở, không đợi ACK (tránh block request Flask). Diễn biến sau
    đó (ESP32 xác nhận, cửa mở, cửa đóng, quên đóng cửa) do DoorMonitorService
    theo dõi; kiosk hỏi qua DoorMonitorService().state(token).
    """

    @staticmethod
    def open_slot(
        slot,
        user=None,
        method="WEB",
        message="Mở tủ",
        notify=True,
    ):
        """notify=False: không flash thông báo thành công (kiosk đã có màn
        chờ đóng cửa riêng). Lỗi thì luôn flash."""
        from app.services.door_monitor_service import DoorMonitorService, SlotBusy

        esp32 = ESP32Service()
        monitor = DoorMonitorService()

        # Đăng ký lượt mở trước khi gửi lệnh: ESP32 trả lời sau vài mili
        # giây, đăng ký sau thì bỏ lỡ phản hồi.
        track = None
        # Relay vừa ngắt khoá ngăn khác có thể làm USB rớt 2-3 s: chờ một lần ở đây.
        online = esp32.is_online() or _wait_link(esp32)
        if monitor.running and online:
            try:
                track = monitor.begin(slot, user=user, method=method,
                                      timing=_request_timing())
            except SlotBusy as busy:
                # Ngăn chung đang có phiên khác chưa xong hẳn: không gửi lệnh
                info = busy.info
                owner = info.get("user_name") or "người dùng khác"
                tag = (f" #{info['session_id']}" if info.get("session_id") else "")
                AccessLogService.write(
                    user=user, slot=slot, method=method, result="FAILED",
                    message=(f"{message}: từ chối vì ngăn chung đang có phiên{tag} "
                             f"của {owner} ({info.get('stage_text')})"))
                flash("Ngăn dùng chung đang có người dùng. Vui lòng chờ người "
                      "trước dùng xong.", "warning")
                return OpenResult(False, busy=True, busy_info=info)

        sent = online and esp32.open_slot(slot.slot_number, wait=False)
        if not sent and track is not None:
            monitor.cancel(track, "ESP32 không phản hồi")

        result = "SUCCESS" if sent else "FAILED"
        tag = DoorMonitorService._tag(track) if track is not None else ""
        detail = tag + (message if sent else f"{message} — ESP32 offline")

        AccessLogService.write(
            user=user,
            slot=slot,
            method=method,
            result=result,
            message=detail,
        )

        if sent:
            if notify:
                flash(f"Đã gửi lệnh mở ngăn số {slot.slot_number}", "success")
        else:
            flash(
                f"Không mở được ngăn số {slot.slot_number} — "
                f"ESP32 không phản hồi. Kiểm tra cáp USB / nguồn.",
                "danger",
            )
        return OpenResult(
            sent,
            token=track.token if (sent and track is not None) else None,
            session_id=track.session_id if (sent and track is not None) else None,
        )
