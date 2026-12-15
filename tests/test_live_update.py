"""Trang quản trị tự cập nhật (3/12/2026).

/live/version trả một dấu ngắn, đổi khi có bảng thêm/sửa/xoá dòng; live_update.js
hỏi mỗi 2 giây và chỉ tải lại nội dung trang khi dấu đổi.
"""

import pytest

from tests.conftest import ADMIN_PIN


@pytest.fixture()
def admin(app, client):
    from app.extensions import db
    from app.models import User
    with app.app_context():
        u = User.query.filter_by(username="admin").first()
        u.failed_attempts = 0
        u.last_failed_at = None
        db.session.commit()
    client.post("/auth/login", data={"username": "admin", "password": ADMIN_PIN})
    yield client
    client.get("/auth/logout")


def _version(client):
    from app.services.live_update_service import LiveUpdateService
    LiveUpdateService.clear_cache()
    res = client.get("/live/version")
    assert res.status_code == 200
    assert res.headers["Cache-Control"] == "no-store"
    return res.get_json()["v"]


def test_version_needs_login(client):
    res = client.get("/live/version")
    assert res.status_code in (302, 401)


def test_version_stable_without_changes(admin):
    assert _version(admin) == _version(admin)


def test_version_changes_on_insert_update_delete(app, admin):
    from app.extensions import db
    from app.models import Alert
    from app.services.alert_service import AlertService

    v0 = _version(admin)
    with app.app_context():
        AlertService.create_alert("Thử tự cập nhật", "nội dung")
        alert = Alert.query.order_by(Alert.id.desc()).first()
        alert_id = alert.id
    v1 = _version(admin)
    assert v1 != v0, "thêm dòng phải đổi dấu"

    with app.app_context():
        alert = db.session.get(Alert, alert_id)
        alert.status = True
        db.session.commit()
    v2 = _version(admin)
    assert v2 != v1, "sửa dòng phải đổi dấu"

    with app.app_context():
        db.session.delete(db.session.get(Alert, alert_id))
        db.session.commit()
    assert _version(admin) != v2, "xoá dòng phải đổi dấu"


def test_admin_pages_have_live_region(admin):
    for url in ("/", "/alerts/", "/access-logs/", "/inventory/shared", "/users/", "/lockers/"):
        html = admin.get(url, follow_redirects=True).get_data(as_text=True)
        assert 'id="liveContent" data-live' in html, url
        assert "js/live_update.js" in html, url


def test_form_and_script_pages_opt_out(admin):
    # Trang tự vẽ bằng JS hoặc có form nhập liệu không bị thay nội dung
    for url in ("/system/", "/users/create"):
        html = admin.get(url).get_data(as_text=True)
        assert 'id="liveContent" >' in html or 'id="liveContent">' in html, url
        assert "data-live" not in html.split('id="liveContent"', 1)[1][:20], url


def test_background_reload_keeps_flash_messages(admin):
    with admin.session_transaction() as sess:
        sess["_flashes"] = [("success", "Thông báo cần giữ")]
    # Lần tải nền của live_update.js không in flash, để thông báo còn cho lần mở thật
    bg = admin.get("/alerts/", headers={"X-Live-Update": "1"}).get_data(as_text=True)
    assert "Thông báo cần giữ" not in bg
    page = admin.get("/alerts/").get_data(as_text=True)
    assert "Thông báo cần giữ" in page


def test_same_second_update_is_seen(app, admin):
    """Hai lần sửa trong cùng một giây vẫn đổi dấu (MySQL DATETIME chỉ tới giây)."""
    from app.extensions import db
    from app.models import Alert
    from app.services.alert_service import AlertService

    with app.app_context():
        AlertService.create_alert("Cùng giây", None)
        alert_id = Alert.query.order_by(Alert.id.desc()).first().id
    v0 = _version(admin)
    with app.app_context():
        alert = db.session.get(Alert, alert_id)
        alert.title = "Cùng giây (đã sửa)"
        db.session.commit()
    assert _version(admin) != v0
