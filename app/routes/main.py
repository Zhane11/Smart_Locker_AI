from flask import Blueprint, jsonify, render_template
from flask_login import login_required
from app.decorators import admin_required

from app.models import User, Locker, LockerSlot
from app.enums.slot import SlotStatus
from app.models import AccessLog
main = Blueprint("main", __name__)


@main.route("/")
@login_required
@admin_required
def home():

    return render_template(
        "dashboard.html",

        total_users=User.query.count(),

        total_lockers=Locker.query.count(),

        total_slots=LockerSlot.query.count(),
        
        total_logs = AccessLog.query.count(),
        
        occupied_slots=LockerSlot.query.filter_by(
            slot_status=SlotStatus.OCCUPIED
        ).count()
    )


@main.route("/live/version")
@login_required
def live_version():
    """Dấu phiên bản dữ liệu; đổi khi có bảng nào thêm/xoá/sửa dòng.

    static/js/live_update.js hỏi mỗi 2 giây để biết khi nào tải lại nội dung.
    """
    from app.services.live_update_service import LiveUpdateService

    response = jsonify(v=LiveUpdateService.version())
    response.headers["Cache-Control"] = "no-store"
    return response
