from flask import (
    Blueprint,
    render_template,
    request,
    redirect,
    url_for,
    flash
)

from flask_login import (
    login_required,
    current_user
)

from app.models import (
    User,
    ItemCatalog
)

from app.decorators import admin_required
from app.enums.inventory import InventorySource
from app.repositories.user_repository import UserRepository
from app.services.inventory_service import InventoryService


inventory = Blueprint(
    "inventory",
    __name__,
    url_prefix="/inventory"
)

@inventory.route("/send")
@login_required
def send():

    users = UserRepository.get_all_can_receive()

    catalogs = ItemCatalog.query.order_by(
        ItemCatalog.item_name
    ).all()

    return render_template(

        "inventory/send.html",

        users=users,

        catalogs=catalogs

    )
    
@inventory.route(
    "/send",
    methods=["POST"]
)
@login_required
def create():

    receiver = User.query.get(

        request.form.get(
            "receiver_id",
            type=int
        )

    )

    quantity = request.form.get(
        "quantity",
        type=int
    )

    source = InventorySource[
        request.form.get("source")
    ]

    catalog = None

    custom_name = None

    if source == InventorySource.CATALOG:

        catalog = ItemCatalog.query.get(

            request.form.get(
                "catalog_id",
                type=int
            )

        )

    else:

        custom_name = request.form.get(
            "custom_name"
        )

    try:
        InventoryService.create_send_request(

            sender=current_user,

            receiver=receiver,

            quantity=quantity,

            source=source,

            catalog=catalog,

            custom_name=(custom_name or "").strip() or None

        )
    except ValueError as exc:
        flash(str(exc), "danger")
        return redirect(url_for("inventory.send"))

    flash(

        "Đã tạo yêu cầu gửi đồ",

        "success"

    )

    return redirect(

        url_for(
            "inventory.send"
        )

    )


# ---------- Tồn kho ngăn dùng chung (admin) ----------

@inventory.route("/shared")
@login_required
@admin_required
def shared():
    """Số lượng từng loại đồ trong ngăn 1, lịch sử lấy/bỏ, các lần chụp khay."""
    from app.services.shared_stock_service import SharedStockService
    from app.services.tray_scan_service import TrayScanService

    latest = TrayScanService.latest()

    return render_template(
        "inventory/shared.html",
        items=SharedStockService.items(),
        history=SharedStockService.history(limit=100),
        latest_scan=latest,
        compare=SharedStockService.compare_with_scan(latest),
        scans=TrayScanService.recent(limit=12),
        names_by_class=SharedStockService.names_by_class(),
    )


@inventory.route("/shared/adjust", methods=["POST"])
@login_required
@admin_required
def shared_adjust():
    """Admin đặt lại số lượng sau khi kiểm kê."""
    from app.services.shared_stock_service import SharedStockService

    ok, message = SharedStockService.adjust(
        current_user,
        request.form.get("catalog_id", type=int),
        request.form.get("quantity"),
        note=(request.form.get("note") or "").strip() or None,
    )
    flash(message, "success" if ok else "danger")
    return redirect(url_for("inventory.shared"))


@inventory.route("/shared/adjust-many", methods=["POST"])
@login_required
@admin_required
def shared_adjust_many():
    """Admin kiểm kê lại nhiều món một lần (ô qty_<catalog_id> của bảng tồn kho)."""
    from app.services.shared_stock_service import SharedStockService

    quantities = {}
    for key, value in request.form.items():
        if key.startswith("qty_") and key[4:].isdigit():
            quantities[int(key[4:])] = value
    ok, message = SharedStockService.adjust_many(
        current_user, quantities,
        note=(request.form.get("note") or "").strip() or None,
    )
    flash(message, "success" if ok else "danger")
    return redirect(url_for("inventory.shared"))
