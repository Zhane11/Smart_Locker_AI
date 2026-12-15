from flask import (
    Blueprint,
    render_template,
    redirect,
    url_for,
    flash
)
from flask_login import login_required
from app.decorators import admin_required
from app.services.alert_service import AlertService

alert = Blueprint(
    "alert",
    __name__,
    url_prefix="/alerts"
)


@alert.route("/")
@login_required
@admin_required
def index():
    alerts = AlertService.get_all()
    return render_template(
        "alerts/index.html",
        alerts=alerts
    )


@alert.route("/<int:alert_id>/read", methods=["POST"])
@login_required
@admin_required
def mark_read(alert_id):
    success, message = AlertService.mark_read(alert_id)
    flash(message)
    return redirect(url_for("alert.index"))


@alert.route("/read-all", methods=["POST"])
@login_required
@admin_required
def mark_all_read():
    AlertService.mark_all_read()
    flash("Đã đánh dấu tất cả đã đọc.")
    return redirect(url_for("alert.index"))


@alert.route("/<int:alert_id>/delete", methods=["POST"])
@login_required
@admin_required
def delete(alert_id):
    success, message = AlertService.delete_alert(alert_id)
    flash(message)
    return redirect(url_for("alert.index"))
