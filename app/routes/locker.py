from flask import (
    Blueprint,
    render_template,
    request,
    url_for,
    redirect,
    flash,
    jsonify,
    Response,
)
from flask_login import login_required
from app.decorators import admin_required
from app.services.open_service import OpenService
from app.services.locker_service import LockerService
from app.services.user_service import UserService
from flask_login import current_user

locker = Blueprint(
    "locker",
    __name__,
    url_prefix="/lockers"
)


@locker.route("/")
@login_required
@admin_required
def index():

    data = LockerService.dashboard()

    return render_template(
        "lockers/index.html",
        **data
    )
    
@locker.route("/<int:slot_id>")
@login_required
@admin_required
def detail(slot_id):

    slot = LockerService.get_slot(slot_id)

    # Danh sách user thường (không admin) để chọn làm chủ ngăn
    all_users = UserService.get_all_users()
    assignable_users = [
        u for u in all_users if u.role and u.role.role_name == "USER"
    ]

    return render_template(
        "lockers/detail.html",
        slot=slot,
        assignable_users=assignable_users,
    )


@locker.route("/<int:slot_id>/assign", methods=["POST"])
@login_required
@admin_required
def assign(slot_id):
    """Admin gán/gỡ chủ ngăn cho user."""
    user_id = request.form.get("user_id", type=int)  # None = gỡ chủ

    success, message = LockerService.assign_owner(slot_id, user_id)
    flash(message, "success" if success else "danger")

    return redirect(url_for("locker.detail", slot_id=slot_id))
    
@locker.route("/<int:slot_id>/open", methods=["POST"])
@login_required
@admin_required
def open(slot_id):

    slot = LockerService.get_slot(slot_id)

    OpenService.open_slot(

    slot,

    user=current_user,

    method="WEB",

    message="Mở từ Website"

)

    return redirect(
        url_for(
            "locker.detail",
            slot_id=slot.id
        )
    )


@locker.route("/<int:slot_id>/tray/scan", methods=["POST"])
@login_required
@admin_required
def tray_scan(slot_id):
    """Queue an admin test capture for the slot 1 tray camera."""
    if slot_id != 1:
        return jsonify({"error": "Camera hiện chỉ được cấu hình cho ngăn 1."}), 404

    from app import get_tray_camera_service
    service = get_tray_camera_service()
    if service is None:
        return jsonify({"error": "TrayCameraService chưa chạy trên thiết bị này."}), 503

    scan_id = service.request_scan(source="manual")
    if scan_id is None:
        return jsonify({"error": "Camera đang xử lý lượt chụp khác hoặc đang dừng."}), 409
    return jsonify({"scan_id": scan_id, "status": "queued"}), 202


@locker.route("/<int:slot_id>/tray/latest", methods=["GET"])
@login_required
@admin_required
def tray_latest(slot_id):
    """Return the latest in-memory USB capture and optional YOLO count."""
    if slot_id != 1:
        return jsonify({"error": "Camera hiện chỉ được cấu hình cho ngăn 1."}), 404

    from app import get_tray_camera_service
    service = get_tray_camera_service()
    if service is None:
        return jsonify({"status": "disabled"}), 503
    return jsonify(service.latest_result())


@locker.route("/<int:slot_id>/tray/latest.jpg", methods=["GET"])
@login_required
@admin_required
def tray_latest_image(slot_id):
    """Preview the last captured JPEG for an authenticated admin."""
    if slot_id != 1:
        return jsonify({"error": "Camera hiện chỉ được cấu hình cho ngăn 1."}), 404

    from app import get_tray_camera_service
    service = get_tray_camera_service()
    image = service.latest_image() if service else None
    if image is None:
        return jsonify({"error": "Chưa có ảnh camera ngăn 1."}), 404
    return Response(image, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})
