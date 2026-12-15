import base64

import cv2
import numpy as np
from flask import (
    Blueprint,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    jsonify,
)

from flask_login import login_required, current_user

from app.services.access_log_service import AccessLogService
from app.services.ai_service import AIService
from app.services.user_service import UserService
from app.services.locker_service import LockerService

account = Blueprint(
    "account",
    __name__,
    url_prefix="/account"
)


@account.route("/")
@login_required
def index():

    return render_template(
        "account/index.html",
        user=current_user,
        personal_slot=LockerService.get_personal_slot(current_user)
    )


@account.route("/logs")
@login_required
def logs():

    return render_template(
        "account/logs.html",
        logs=AccessLogService.get_logs_for_user(current_user.id)
    )


@account.route("/face")
@login_required
def face():
    """Trang đăng ký khuôn mặt của chính user đang đăng nhập."""
    face_count = AIService.get_face_count(current_user.id)
    return render_template(
        "account/face.html",
        user=current_user,
        face_count=face_count,
    )


@account.route("/face/save", methods=["POST"])
@login_required
def save_face():
    """User tự lưu ảnh khuôn mặt cho tài khoản mình."""
    image_data = request.json.get("image") if request.is_json else None
    if not image_data:
        return jsonify(success=False, message="Không nhận được ảnh."), 400

    if AIService.get_face_count(current_user.id) > 20:
        return jsonify(success=False, message="Đã đăng ký đủ số ảnh tối đa (20)."), 400

    try:
        _, encoded = image_data.split(",", 1)
        img_bytes = base64.b64decode(encoded)
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except Exception:
        return jsonify(success=False, message="Ảnh không hợp lệ."), 400

    success, message = AIService.register_face(current_user.id, rgb)
    face_count = AIService.get_face_count(current_user.id)
    return jsonify(success=success, message=message, face_count=face_count)


@account.route("/face/delete", methods=["POST"])
@login_required
def delete_face():
    """User tự xóa toàn bộ khuôn mặt đã đăng ký."""
    count = AIService.delete_faces(current_user.id)
    flash(f"Đã xóa {count} ảnh khuôn mặt.", "success")
    return redirect(url_for("account.face"))


@account.route("/password", methods=["GET", "POST"])
@login_required
def password():

    if request.method == "POST":

        success, message = UserService.change_password(
            current_user,
            current_password=request.form.get("current_password"),
            new_password=request.form.get("new_password"),
            confirm_password=request.form.get("confirm_password")
        )

        flash(message, "success" if success else "danger")

        if success:
            return redirect(url_for("account.index"))

    return render_template("account/password.html")