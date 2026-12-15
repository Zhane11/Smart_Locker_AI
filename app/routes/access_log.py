from flask import Blueprint, render_template, request, abort, send_file
from flask_login import login_required
from app.decorators import admin_required

from app.services.access_log_service import AccessLogService
from app.services.audit_service import AuditService

access_log = Blueprint(
    "access_log",
    __name__,
    url_prefix="/access-logs"
)


@access_log.route("/")
@login_required
@admin_required
def index():
    """Lịch sử mở tủ (access_logs). Lọc ?result=FAILED, ?method=FACE."""

    result = request.args.get("result") or None
    method = request.args.get("method") or None

    return render_template(
        "access_logs/index.html",
        tab="access",
        logs=AccessLogService.get_logs(result=result, method=method),
        result=result,
        method=method,
    )


@access_log.route("/face")
@login_required
@admin_required
def face():
    """Nhật ký nhận diện khuôn mặt (face_recognition_logs), kèm ảnh chụp."""

    failed_only = request.args.get("failed") == "1"
    source = request.args.get("source") or None

    return render_template(
        "access_logs/index.html",
        tab="face",
        face_logs=AuditService.get_face_logs(
            source=source, failed_only=failed_only),
        failed_only=failed_only,
        source=source,
    )


@access_log.route("/capture/<int:log_id>")
@login_required
@admin_required
def capture(log_id):
    """Ảnh chụp lúc nhận diện thất bại. Lưu ngoài static, chỉ admin xem được."""

    log = AuditService.get_face_log(log_id)
    path = AuditService.capture_abs_path(log.captured_image if log else None)
    if not path:
        abort(404)
    return send_file(path, mimetype="image/jpeg")
