"""Trang admin đăng ký vật mới cho ngăn 1 (tính năng thêm, mặc định tắt)."""
import io
import os
import re

from flask import (Blueprint, abort, flash, jsonify, redirect, render_template, request,
                   send_file, url_for)
from flask_login import current_user, login_required

from app.decorators import admin_required
from app.repositories.registered_item_repository import RegisteredItemRepository as Repo
from app.services.registered_item_service import RegisteredItemService as Svc

item_registration = Blueprint("item_registration", __name__, url_prefix="/items")

KEY_RE = re.compile(r"^vat_\d{3,}$")


def _check_key(key):
    if not KEY_RE.match(key or ""):
        abort(404)


def _need_enabled():
    if not Svc.enabled():
        flash("Tính năng đăng ký vật đang tắt. Bật ở đầu trang này.", "warning")
        return redirect(url_for("item_registration.index"))
    return None


def _tray():
    from app import get_tray_camera_service
    return get_tray_camera_service()


@item_registration.route("/")
@login_required
@admin_required
def index():
    from app.services.shared_stock_service import SharedStockService
    stock = {item.id: item.shared_quantity or 0 for item in SharedStockService.items()}
    return render_template(
        "items/index.html",
        enabled=Svc.enabled(),
        items=Svc.list_items(),
        deleted=[i for i in Svc.list_items(include_deleted=True) if i.get("status") == "deleted"],
        stock=stock,
        recognizer=Svc.recognizer_status(),
        manifest=Svc.model_manifest(),
        tv=Svc.train_view(),
        svc=Svc,
    )


@item_registration.route("/toggle", methods=["POST"])
@login_required
@admin_required
def toggle():
    on = request.form.get("on") == "1"
    Svc.set_enabled(on)
    flash("Đã bật tính năng đăng ký vật." if on else
          "Đã tắt tính năng đăng ký vật: tủ chạy như trước (chỉ 5 món mẫu, model gốc).",
          "success")
    return redirect(url_for("item_registration.index"))


@item_registration.route("/new", methods=["GET", "POST"])
@login_required
@admin_required
def new():
    blocked = _need_enabled()
    if blocked:
        return blocked
    if request.method == "POST":
        ok, message, key = Svc.start_draft(request.form.get("name"), request.form.get("description"),
                                           current_user)
        flash(message, "success" if ok else "danger")
        if key:
            return redirect(url_for("item_registration.capture", key=key))
    return render_template("items/new.html", name=request.form.get("name", ""),
                           description=request.form.get("description", ""))


@item_registration.route("/<key>/capture")
@login_required
@admin_required
def capture(key):
    _check_key(key)
    blocked = _need_enabled()
    if blocked:
        return blocked
    item = Svc.get(key)
    if not item:
        abort(404)
    if item.get("status") != "draft":
        return redirect(url_for("item_registration.detail", key=key))
    tray = _tray()
    reference = tray.reference_info() if tray else {"exists": False}
    return render_template("items/capture.html", item=item, svc=Svc,
                           tray_running=bool(tray and tray.running), reference=reference)


@item_registration.route("/<key>/state.json")
@login_required
@admin_required
def state(key):
    _check_key(key)
    item = Svc.get(key)
    if not item:
        abort(404)
    tray = _tray()
    good = [p for p in item.get("photos", []) if p.get("ok")]
    return jsonify(
        status=item.get("status"),
        photos=[{k: p.get(k) for k in ("n", "stem", "at", "warnings", "area")} for p in good],
        good=len(good),
        min_photos=Svc.MIN_PHOTOS,
        recommended=Svc.RECOMMENDED_PHOTOS,
        max_photos=Svc.MAX_PHOTOS,
        last_attempt=item.get("last_attempt"),
        pending=(tray.register_result(key) or {}).get("status") == "pending" if tray else False,
        camera_busy=bool(tray and tray.busy),
    )


@item_registration.route("/<key>/shoot", methods=["POST"])
@login_required
@admin_required
def shoot(key):
    _check_key(key)
    if not Svc.enabled():
        return jsonify(ok=False, message="Tính năng đăng ký vật đang tắt."), 409
    item = Svc.get(key)
    if not item or item.get("status") != "draft":
        return jsonify(ok=False, message="Bản nháp không còn."), 404
    tray = _tray()
    if tray is None or not tray.running:
        return jsonify(ok=False, message="Camera khay chưa chạy trên thiết bị này."), 503
    if tray.status().get("port") is None:
        return jsonify(ok=False, message="Chưa thấy camera khay cắm vào Pi."), 503
    scan_id = tray.request_register_photo(key)
    if scan_id is None:
        return jsonify(ok=False, message="Camera đang bận, thử lại sau vài giây."), 503
    return jsonify(ok=True, message="Đang chụp...", scan_id=scan_id)


@item_registration.route("/<key>/preview.jpg")
@login_required
@admin_required
def preview(key):
    """Một khung xem trực tiếp camera khay, mới hơn ?after=<số thứ tự>. Trang chụp gọi
    liên tục; ngừng gọi quá 3 giây thì camera tự dừng luồng."""
    _check_key(key)
    tray = _tray()
    if tray is None or not tray.running:
        return jsonify(message="Camera khay chưa chạy trên thiết bị này."), 503
    if tray.status().get("port") is None:
        return jsonify(message="Chưa thấy camera khay cắm vào Pi."), 503
    try:
        after = int(request.args.get("after", 0))
    except ValueError:
        after = 0
    seq, jpeg, error = tray.preview_frame(after=after, timeout=2.0)
    if jpeg is None:
        return jsonify(seq=seq, message=error or ("Camera đang chụp ảnh..." if tray.busy
                                                  else "Đang chờ khung hình...")), 202
    resp = send_file(io.BytesIO(jpeg), mimetype="image/jpeg")
    resp.headers["X-Frame-Seq"] = str(seq)
    resp.headers["Cache-Control"] = "no-store"
    return resp


@item_registration.route("/<key>/unlock", methods=["POST"])
@login_required
@admin_required
def unlock(key):
    """Mở khoá ngăn 1 để đổi tư thế vật (khoá thụt 5 giây)."""
    _check_key(key)
    from app.services.locker_service import LockerService
    from app.services.open_service import OpenService
    slot = LockerService.get_slot_by_number(1)
    if slot is None:
        return jsonify(ok=False, message="Không tìm thấy ngăn 1."), 404
    result = OpenService.open_slot(slot, user=current_user, method="WEB",
                                   message="Mở ngăn 1 để chụp ảnh đăng ký vật", notify=False)
    ok = bool(result)
    if getattr(result, "busy", False):
        return jsonify(ok=False, message="Ngăn chung đang có phiên khác chưa xong, thử lại sau.")
    return jsonify(ok=ok, message="Đã mở khoá ngăn 1, mở cửa trong 5 giây." if ok
                   else "Không mở được khoá ngăn 1 (xem thông báo ở trang Trạng thái hệ thống).")


@item_registration.route("/<key>/photo/<int:n>/delete", methods=["POST"])
@login_required
@admin_required
def delete_photo(key, n):
    _check_key(key)
    ok, message = Svc.delete_photo(key, n)
    return jsonify(ok=ok, message=message), (200 if ok else 400)


@item_registration.route("/<key>/finish", methods=["POST"])
@login_required
@admin_required
def finish(key):
    _check_key(key)
    blocked = _need_enabled()
    if blocked:
        return blocked
    ok, message = Svc.finish(key, current_user)
    flash(message, "success" if ok else "danger")
    return redirect(url_for("item_registration.detail" if ok else "item_registration.capture", key=key))


@item_registration.route("/<key>/cancel", methods=["POST"])
@login_required
@admin_required
def cancel(key):
    _check_key(key)
    ok, message = Svc.cancel_draft(key)
    flash(message, "success" if ok else "danger")
    return redirect(url_for("item_registration.index"))


@item_registration.route("/<key>")
@login_required
@admin_required
def detail(key):
    _check_key(key)
    item = Svc.get(key)
    if not item:
        abort(404)
    if item.get("status") == "draft":
        return redirect(url_for("item_registration.capture", key=key))
    code, label, note = Svc.describe(item)
    stock = None
    if item.get("catalog_id"):
        from app.extensions import db
        from app.models import ItemCatalog
        row = db.session.get(ItemCatalog, item["catalog_id"])
        stock = row.shared_quantity if row is not None else None
    return render_template("items/detail.html", item=item, state=code, state_label=label,
                           state_note=note, stock=stock,
                           has_enrollment=Svc.has_enrollment(key),
                           photos=[p for p in item.get("photos", []) if p.get("ok")])


@item_registration.route("/<key>/rebuild-enrollment", methods=["POST"])
@login_required
@admin_required
def rebuild_enrollment(key):
    _check_key(key)
    ok, message = Svc.rebuild_enrollment(key, current_user)
    flash(message, "success" if ok else "danger")
    return redirect(url_for("item_registration.detail", key=key))


@item_registration.route("/<key>/delete", methods=["POST"])
@login_required
@admin_required
def delete(key):
    _check_key(key)
    ok, message = Svc.delete_item(key, current_user)
    flash(message, "success" if ok else "danger")
    return redirect(url_for("item_registration.index"))


@item_registration.route("/<key>/img/<stem>/<kind>.jpg")
@login_required
@admin_required
def image(key, stem, kind):
    _check_key(key)
    if kind not in ("crop", "full") or not re.match(r"^\d{2,3}$", stem):
        abort(404)
    from flask import current_app
    path = os.path.join(Repo.photo_dir(current_app.instance_path, key), f"{stem}_{kind}.jpg")
    if not os.path.isfile(path):
        abort(404)
    resp = send_file(path, mimetype="image/jpeg")
    resp.headers["Cache-Control"] = "private, max-age=300"
    return resp


@item_registration.route("/rollback-model", methods=["POST"])
@login_required
@admin_required
def rollback_model():
    ok, message = Svc.rollback_model(current_user)
    flash(message, "success" if ok else "info")
    return redirect(url_for("item_registration.index"))


@item_registration.route("/train.json")
@login_required
@admin_required
def train_json():
    return jsonify(Svc.train_view())


@item_registration.route("/train", methods=["POST"])
@login_required
@admin_required
def train_request():
    ok, message = Svc.request_train(current_user)
    if request.headers.get("X-Requested-With") == "fetch":
        return jsonify(ok=ok, message=message, view=Svc.train_view()), (200 if ok else 409)
    flash(message, "success" if ok else "warning")
    return redirect(url_for("item_registration.index"))


@item_registration.route("/train/cancel", methods=["POST"])
@login_required
@admin_required
def train_cancel():
    ok, message = Svc.cancel_train(current_user)
    if request.headers.get("X-Requested-With") == "fetch":
        return jsonify(ok=ok, message=message, view=Svc.train_view()), (200 if ok else 409)
    flash(message, "success" if ok else "warning")
    return redirect(url_for("item_registration.index"))
