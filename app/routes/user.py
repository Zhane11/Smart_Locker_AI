from flask import Blueprint
from flask_login import login_required, current_user
from app.decorators import admin_required
import cv2
import base64
import numpy as np
from flask import jsonify
from app.services.ai_service import AIService

from app.services.user_service import UserService
from app.services.auth_service import AuthService
from flask import (
    render_template,
    request,
    redirect,
    url_for,
    flash
)
user = Blueprint(
    "user",
    __name__,
    url_prefix="/users"
)
@user.route("/")
@login_required
@admin_required
def index():

    users = UserService.get_all_users()

    return render_template(
        "users/index.html",
        users=users,
        max_failed_attempts=AuthService.MAX_FAILED_ATTEMPTS
    )

@user.route(
    "/create",
    methods=["GET", "POST"]
)
@login_required
@admin_required
def create():

    if request.method == "POST":

        success, message = UserService.create_user(
            request.form
        )

        flash(message)

        if success:

            return redirect(
                url_for("user.index")
            )

    slots = UserService.get_available_slots()

    return render_template(
        "users/create.html",
        slots=slots
    )

@user.route("/edit/<int:user_id>", methods=["GET", "POST"])
@login_required
@admin_required
def edit(user_id):

    target_user = UserService.get_user(user_id)

    if not target_user:
        flash("Không tìm thấy người dùng.")
        return redirect(url_for("user.index"))

    if request.method == "POST":
        success, message = UserService.update_shared_access(
            user_id,
            request.form.get("can_use_shared") == "on"
        )
        flash(message)

        if success:
            return redirect(url_for("user.index"))

    return render_template("users/edit.html", target_user=target_user)

@user.route("/reset-password/<int:user_id>", methods=["POST"])
@login_required
@admin_required
def reset_password(user_id):
    """Admin đặt mật khẩu tạm mới cho user quên mật khẩu."""
    from flask_login import current_user

    success, message = UserService.admin_reset_password(
        current_user,
        user_id,
        request.form.get("admin_password", ""),
        request.form.get("new_password", ""),
        request.form.get("confirm_password", ""),
    )
    flash(message, "success" if success else "danger")

    if success:
        return redirect(url_for("user.index"))
    return redirect(url_for("user.edit", user_id=user_id))

@user.route("/delete/<int:user_id>", methods=["POST"])
@login_required
@admin_required
def delete(user_id):

    success, message = UserService.delete_user(user_id)

    flash(message)

    return redirect(
        url_for("user.index")
    )

@user.route("/unlock/<int:user_id>", methods=["POST"])
@login_required
@admin_required
def unlock(user_id):

    success, message = UserService.unlock_user(user_id)

    flash(message)

    return redirect(
        url_for("user.index")
    )

@user.route("/face-list")
@login_required
@admin_required
def face_list():
    from app.services.remote_face_service import RemoteFaceService

    ended = RemoteFaceService.pop_end_message()
    if ended:
        flash(ended, "info")
    users = UserService.get_all_users()

    return render_template(
        "users/face_list.html",
        users=users
    )

@user.route("/face-list/<int:user_id>")
@login_required
@admin_required
def register_face(user_id):

    target_user = UserService.get_user(user_id)

    if not target_user:
        flash("Không tìm thấy người dùng.")
        return redirect(url_for("user.face_list"))

    face_count = AIService.get_face_count(user_id)
    return render_template(
        "users/register_face.html",
        user=target_user,
        face_count=face_count
    )
    
@user.route("/face-capture-pi/<int:user_id>", methods=["POST"])
@login_required
@admin_required
def capture_from_pi_camera(user_id):
    """Chụp trực tiếp từ Pi Camera (backend) — dùng khi trình duyệt trên Pi
    không truy cập được Pi Camera qua getUserMedia."""
    from app.services.camera_service import CameraService
    target_user = UserService.get_user(user_id)
    if not target_user:
        return jsonify(success=False, message="Không tìm thấy người dùng."), 404

    cam = CameraService()
    frame = cam.get_frame()
    if frame is None:
        return jsonify(success=False, message="Không lấy được ảnh từ camera."), 500

    success, message = AIService.register_face(user_id, frame)
    face_count = AIService.get_face_count(user_id)
    return jsonify(success=success, message=message, face_count=face_count)


def _can_use_pi_camera():
    """Admin (mở từ bất kỳ máy nào) hoặc trình duyệt trên chính Pi."""
    remote = request.remote_addr or ""
    if remote in ("127.0.0.1", "::1", "localhost"):
        return True
    role = getattr(getattr(current_user, "role", None), "role_name", None)
    return current_user.is_authenticated and role == "ADMIN"


@user.route("/pi-camera-stream")
@login_required
def pi_camera_stream():
    """MJPEG stream từ Pi Camera — 1 connection duy nhất, ~10 FPS."""
    from app.services.camera_service import CameraService
    from flask import Response, abort
    import time

    if not _can_use_pi_camera():
        abort(403)

    def gen():
        cam = CameraService()
        while True:
            frame = cam.get_frame()
            if frame is None:
                time.sleep(0.1)
                continue
            bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            _, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")
            time.sleep(0.1)

    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@user.route("/pi-camera-status")
def pi_camera_status():
    """Dùng Pi Camera khi nó đang chạy và người mở là admin (kể cả từ laptop
    qua Tailscale) hoặc trình duyệt trên chính Pi. Đăng ký bằng chính camera
    sẽ dùng để nhận diện thì embedding khớp hơn; webcam laptop qua http cũng
    không mở được (trình duyệt chỉ cho getUserMedia trên https/localhost)."""
    from app import get_recognition_worker
    worker = get_recognition_worker()
    worker_ok = worker is not None and worker.is_running
    return jsonify(available=bool(worker_ok and _can_use_pi_camera()))


@user.route("/face-register/<int:user_id>", methods=["POST"])
@login_required
@admin_required
def save_face(user_id):
    target_user = UserService.get_user(user_id)
    if not target_user:
        return jsonify(success=False, message="Không tìm thấy người dùng."), 404

    image_data = request.json.get("image")
    if not image_data:
        return jsonify(success=False, message="Không nhận được ảnh."), 400

    try:
        header, encoded = image_data.split(",", 1)
        img_bytes = base64.b64decode(encoded)
        img_array = np.frombuffer(img_bytes, dtype=np.uint8)
        img_bgr = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    except Exception:
        return jsonify(success=False, message="Ảnh không hợp lệ."), 400

    success, message = AIService.register_face(user_id, img_rgb)
    face_count = AIService.get_face_count(user_id)
    return jsonify(success=success, message=message, face_count=face_count)


@user.route("/face-delete/<int:user_id>", methods=["POST"])
@login_required
@admin_required
def delete_faces(user_id):
    count = AIService.delete_faces(user_id)
    flash(f"Đã xóa {count} ảnh khuôn mặt.")
    return redirect(url_for("user.register_face", user_id=user_id))

# ---------------------------------------------------------------------------------------------- #
#  Đăng ký khuôn mặt ở kiosk do admin mở từ web (web và kiosk hiện cùng một tiến trình)
# ---------------------------------------------------------------------------------------------- #

@user.route("/face-kiosk/start/<int:user_id>", methods=["POST"])
@login_required
@admin_required
def face_kiosk_start(user_id):
    from app.services.remote_face_service import RemoteFaceService
    target_user = UserService.get_user(user_id)
    if not target_user:
        flash("Không tìm thấy người dùng.", "danger")
        return redirect(url_for("user.face_list"))
    RemoteFaceService.start(target_user, current_user)
    return redirect(url_for("user.face_kiosk"))


@user.route("/face-kiosk")
@login_required
@admin_required
def face_kiosk():
    from app.services.remote_face_service import RemoteFaceService
    state = RemoteFaceService.status()
    if state.get("phase") == "none":
        flash("Chưa mở phiên đăng ký khuôn mặt nào.", "warning")
        return redirect(url_for("user.face_list"))
    return render_template("users/face_kiosk.html", state=state)


@user.route("/face-kiosk/status.json")
@login_required
@admin_required
def face_kiosk_status():
    from app.services.remote_face_service import RemoteFaceService
    return jsonify(RemoteFaceService.status())


@user.route("/face-kiosk/<action>", methods=["POST"])
@login_required
@admin_required
def face_kiosk_action(action):
    from flask import current_app
    return _remote_face_action(action, "admin", current_app._get_current_object())


def _remote_face_action(action, by, app):
    """Dùng chung cho web admin và kiosk."""
    from app.services.remote_face_service import RemoteFaceService as R
    sid = (request.get_json(silent=True) or {}).get("id")
    try:
        sid = int(sid)
    except (TypeError, ValueError):
        return jsonify(ok=False, message="Thiếu mã phiên."), 400
    if action == "capture":
        ok, msg = R.capture(app, sid)
    elif action == "skip":
        ok, msg = R.skip(sid)
    elif action == "again":
        ok, msg = R.again(sid)
    elif action == "finish":
        ok, msg = R.finish(sid, by), ""
    else:
        return jsonify(ok=False, message="Không có thao tác này."), 404
    return jsonify(ok=ok, message=msg, state=R.status(from_kiosk=(by == "kiosk")))
