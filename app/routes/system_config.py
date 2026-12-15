from flask import (
    Blueprint,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    current_app
)
from flask_login import login_required, current_user
from app.decorators import admin_required
from app.services.item_verify_service import ItemVerifyService
from app.services.kiosk_mode_service import KioskModeService
from app.services.power_service import PowerService
from app.services.system_config_service import SystemConfigService

system_config = Blueprint(
    "system_config",
    __name__,
    url_prefix="/config"
)


@system_config.route("/")
@login_required
@admin_required
def index():
    configs = SystemConfigService.get_all()
    known = SystemConfigService.known()
    present = {c.config_key for c in configs}
    power_ok, power_reason = PowerService.availability()
    return render_template(
        "system_config/index.html",
        configs=configs,
        known=known,
        missing={k for k in known if k not in present},
        power_ok=power_ok,
        power_reason=power_reason,
        power_pending=PowerService.pending(),
        sudoers_line=PowerService.SUDOERS_LINE,
        open_sessions=_open_sessions(),
        kiosk=KioskModeService.status(),
        verify=ItemVerifyService.status()
    )


@system_config.route("/kiosk/<state>", methods=["POST"])
@login_required
@admin_required
def kiosk_mode(state):
    if state not in ("on", "off"):
        flash("Thao tác không hợp lệ.", "danger")
        return redirect(url_for("system_config.index"))
    ok, message = KioskModeService.set_enabled(state == "on", current_user)
    flash(message, "success" if ok else "danger")
    return redirect(url_for("system_config.index"))


@system_config.route("/tray-verify/<state>", methods=["POST"])
@login_required
@admin_required
def tray_verify(state):
    if state not in ("on", "off"):
        flash("Thao tác không hợp lệ.", "danger")
        return redirect(url_for("system_config.index"))
    ok, message = ItemVerifyService.set_enabled(state == "on", current_user)
    flash(message, "success" if ok else "danger")
    return redirect(url_for("system_config.index"))


def _open_sessions():
    try:
        from app.services.door_monitor_service import DoorMonitorService
        return len(DoorMonitorService().active_sessions())
    except Exception:
        return 0


@system_config.route("/power/<action>", methods=["POST"])
@login_required
@admin_required
def power(action):
    ok, message = PowerService.request(
        current_app._get_current_object(), current_user, action,
        request.form.get("admin_password", "")
    )
    if not ok:
        flash(message, "danger")
        return redirect(url_for("system_config.index"))
    return render_template("system_config/power.html", action=action, label=message)


@system_config.route("/add", methods=["POST"])
@login_required
@admin_required
def add():
    key = request.form.get("config_key", "").strip()
    value = request.form.get("config_value", "").strip()
    description = request.form.get("description", "").strip()

    if not key:
        flash("Vui lòng nhập tên cấu hình.", "danger")
        return redirect(url_for("system_config.index"))

    success, message = SystemConfigService.set_value(
        key, value, description or None
    )
    flash(message, "success" if success else "danger")
    return redirect(url_for("system_config.index"))


@system_config.route("/<int:config_id>/edit", methods=["POST"])
@login_required
@admin_required
def edit(config_id):
    value = request.form.get("config_value", "").strip()
    description = request.form.get("description", "").strip()

    success, message = SystemConfigService.update_config(
        config_id, value, description or None
    )
    flash(message, "success" if success else "danger")
    return redirect(url_for("system_config.index"))


@system_config.route("/<int:config_id>/delete", methods=["POST"])
@login_required
@admin_required
def delete(config_id):
    success, message = SystemConfigService.delete_config(config_id)
    flash(message)
    return redirect(url_for("system_config.index"))
