from flask import (
    Blueprint,
    render_template,
    request,
    jsonify,
    abort,
    send_file,
)
from flask_login import login_required

from app.decorators import admin_required
from app.services.system_status_service import SystemStatusService

NO_TRAY_CAMERA_MESSAGE = ("Chưa thấy camera khay (ESP32-S3 CAM) cắm vào cổng USB của Pi. "
                          "Cắm camera rồi thử lại.")

system_status = Blueprint(
    "system_status",
    __name__,
    url_prefix="/system"
)


@system_status.route("/")
@login_required
@admin_required
def index():
    """Trang trạng thái: ESP32, 3 cửa, đèn, camera mặt, camera khay."""
    return render_template(
        "system_status/index.html",
        status=SystemStatusService.snapshot(),
    )


@system_status.route("/status.json")
@login_required
@admin_required
def status_json():
    return jsonify(SystemStatusService.snapshot())


@system_status.route("/light", methods=["POST"])
@login_required
@admin_required
def light():
    """Bật/tắt đèn khay ngăn 1 để thử. ESP32 tự tắt sau 60 giây."""
    from app.services.esp32_service import ESP32Service

    on = request.form.get("on") == "1"
    sent = ESP32Service().set_light(on)
    if not sent:
        return jsonify(ok=False, message="ESP32 không phản hồi."), 503
    return jsonify(ok=True, message="Đã gửi lệnh " + ("bật" if on else "tắt") + " đèn.")


@system_status.route("/end-shared-session", methods=["POST"])
@login_required
@admin_required
def end_shared_session():
    """Kết thúc phiên ngăn chung bị kẹt (vd. người mở bỏ đi không khai báo).

    Ngăn chung mở lần lượt nên phiên kẹt chặn mọi người sau. Có ghi nhật ký.
    """
    from flask_login import current_user

    from app.services.door_monitor_service import DoorMonitorService

    ok, message = DoorMonitorService().force_end_shared(current_user)
    return jsonify(ok=ok, message=message), (200 if ok else 409)


@system_status.route("/end-session", methods=["POST"])
@login_required
@admin_required
def end_session():
    """Kết thúc phiên đang mở của một ngăn (cửa mở quá lâu, phiên kẹt). Có ghi nhật ký."""
    from flask_login import current_user

    from app.services.door_monitor_service import DoorMonitorService

    try:
        slot_number = int(request.form.get("slot_number", ""))
    except ValueError:
        return jsonify(ok=False, message="Thiếu số ngăn."), 400
    ok, message = DoorMonitorService().force_end(slot_number, current_user)
    return jsonify(ok=ok, message=message), (200 if ok else 409)


@system_status.route("/tray-scan", methods=["POST"])
@login_required
@admin_required
def tray_scan():
    """Chụp thử khay ngăn 1 (bật đèn, chụp, nhận diện, lưu DB)."""
    from app import get_tray_camera_service

    service = get_tray_camera_service()
    if service is None or not service.running:
        return jsonify(ok=False,
                       message="Camera khay chưa chạy trên thiết bị này."), 503
    if not service.status()["port"]:
        return jsonify(ok=False, message=NO_TRAY_CAMERA_MESSAGE), 503
    if service.request_scan(source="manual") is None:
        return jsonify(ok=False,
                       message="Camera đang xử lý lượt chụp khác."), 409
    return jsonify(ok=True, message="Đang chụp, kết quả hiện sau vài giây."), 202


@system_status.route("/tray-reference", methods=["POST"])
@login_required
@admin_required
def tray_reference():
    """Chụp ảnh khay TRỐNG làm nền để phát hiện vật lạ. Phải lấy hết đồ ra trước."""
    from app import get_tray_camera_service

    service = get_tray_camera_service()
    if service is None or not service.running:
        return jsonify(ok=False,
                       message="Camera khay chưa chạy trên thiết bị này."), 503
    if not service.status()["port"]:
        return jsonify(ok=False, message=NO_TRAY_CAMERA_MESSAGE), 503
    if service.request_reference() is None:
        return jsonify(ok=False,
                       message="Camera đang xử lý lượt chụp khác."), 409
    return jsonify(ok=True, message="Đang chụp ảnh khay trống, kết quả hiện sau vài giây."), 202


@system_status.route("/reference.png")
@login_required
@admin_required
def reference_image():
    """Ảnh khay TRỐNG đã chụp làm nền phát hiện vật lạ. Lưu ngoài static, chỉ admin xem."""
    import os

    from flask import current_app

    from app.services import foreign_object_service

    path = foreign_object_service.reference_path(current_app.instance_path)
    if not os.path.isfile(path):
        abort(404)
    response = send_file(path, mimetype="image/png")
    response.headers["Cache-Control"] = "no-store"
    return response


@system_status.route("/scan/<int:scan_id>.jpg")
@login_required
@admin_required
def scan_image(scan_id):
    """Ảnh một lần chụp khay. Lưu ngoài static, chỉ admin xem được."""
    from app.services.tray_scan_service import TrayScanService

    path = TrayScanService.image_abs_path(TrayScanService.get(scan_id))
    if not path:
        abort(404)
    return send_file(path, mimetype="image/jpeg")
