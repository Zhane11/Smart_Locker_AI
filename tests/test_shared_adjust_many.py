"""Kiểm kê nhiều món một lần ở trang Ngăn dùng chung."""

from tests.conftest import ADMIN_PIN


def _items(app):
    from app.models import ItemCatalog
    with app.app_context():
        return {i.yolo_class: (i.id, i.shared_quantity or 0)
                for i in ItemCatalog.query.filter(ItemCatalog.yolo_class.isnot(None))}


def _set(app, **qty):
    from app.extensions import db
    from app.models import ItemCatalog
    with app.app_context():
        for cls, n in qty.items():
            ItemCatalog.query.filter_by(yolo_class=cls).first().shared_quantity = n
        db.session.commit()


def _adjust_rows(app, since_id=0):
    from app.models import SharedTransaction
    with app.app_context():
        q = SharedTransaction.query.filter(SharedTransaction.id > since_id,
                                           SharedTransaction.kind == SharedTransaction.KIND_ADJUST)
        return [(t.catalog_id, t.delta, t.balance_after, t.note) for t in q.order_by(SharedTransaction.id)]


def _last_tx(app):
    from app.models import SharedTransaction
    with app.app_context():
        t = SharedTransaction.query.order_by(SharedTransaction.id.desc()).first()
        return t.id if t else 0


def test_adjust_many_saves_only_changed_rows(app):
    from app.models import User
    from app.services.shared_stock_service import SharedStockService

    _set(app, but_bi=1, so_tay=2, bang_keo=0)
    ids = {k: v[0] for k, v in _items(app).items()}
    since = _last_tx(app)
    with app.app_context():
        admin = User.query.filter_by(username="admin").first()
        ok, msg = SharedStockService.adjust_many(
            admin, {ids["but_bi"]: "3", ids["so_tay"]: "2", ids["bang_keo"]: "5"}, note="Đếm tay")
    assert ok and "2 món" in msg and "Bút bi 1 → 3" in msg
    items = _items(app)
    assert items["but_bi"][1] == 3 and items["so_tay"][1] == 2 and items["bang_keo"][1] == 5
    rows = _adjust_rows(app, since)
    assert [(r[1], r[2]) for r in rows] == [(2, 3), (5, 5)]
    assert all(r[3] == "Đếm tay" for r in rows)


def test_adjust_many_is_all_or_nothing(app):
    from app.models import User
    from app.services.shared_stock_service import SharedStockService

    _set(app, but_bi=4, so_tay=4)
    ids = {k: v[0] for k, v in _items(app).items()}
    since = _last_tx(app)
    with app.app_context():
        admin = User.query.filter_by(username="admin").first()
        ok, msg = SharedStockService.adjust_many(admin, {ids["but_bi"]: "1", ids["so_tay"]: "-2"})
        assert not ok and "Sổ tay" in msg
        ok, msg = SharedStockService.adjust_many(admin, {ids["but_bi"]: "1", ids["so_tay"]: "abc"})
        assert not ok
        ok, msg = SharedStockService.adjust_many(admin, {ids["but_bi"]: "1", 999999: "1"})
        assert not ok
        ok, msg = SharedStockService.adjust_many(admin, {ids["but_bi"]: "4"})
        assert ok and "không đổi" in msg
    items = _items(app)
    assert items["but_bi"][1] == 4 and items["so_tay"][1] == 4
    assert _adjust_rows(app, since) == []


def test_adjust_many_route(app, client):
    assert client.post("/auth/login", data={"username": "admin", "password": ADMIN_PIN}).status_code in (302, 303)
    page = client.get("/inventory/shared").get_data(as_text=True)
    assert 'id="stockForm"' in page and 'name="qty_' in page and "Lưu thay đổi" in page

    _set(app, kep_giay=0, hop_ghim=0)
    ids = {k: v[0] for k, v in _items(app).items()}
    res = client.post("/inventory/shared/adjust-many", data={
        f"qty_{ids['kep_giay']}": "2", f"qty_{ids['hop_ghim']}": "6", "note": ""},
        follow_redirects=True)
    assert res.status_code == 200
    assert "Đã cập nhật 2 món" in res.get_data(as_text=True)
    items = _items(app)
    assert items["kep_giay"][1] == 2 and items["hop_ghim"][1] == 6
