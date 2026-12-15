"""Chống CSRF (22/11/2026).

Các test khác chạy với WTF_CSRF_ENABLED = False cho gọn. File này bật thật để kiểm:
request POST thiếu token bị chặn, có token thì qua; các thao tác nguy hiểm không còn
gọi được bằng GET (link, ảnh độc).
"""

import re
import uuid

import pytest

from tests.conftest import ADMIN_PIN


@pytest.fixture()
def csrf_on(app):
    app.config["WTF_CSRF_ENABLED"] = True
    yield
    app.config["WTF_CSRF_ENABLED"] = False


def _meta_token(html):
    m = re.search(r'name="csrf-token" content="([^"]+)"', html)
    assert m, "thiếu thẻ meta csrf-token"
    return m.group(1)


def _form_token(html):
    m = re.search(r'name="csrf_token"[^>]*value="([^"]+)"', html) or \
        re.search(r'value="([^"]+)"[^>]*name="csrf_token"', html)
    assert m, "thiếu ô csrf_token trong form"
    return m.group(1)


@pytest.fixture()
def admin_csrf(client, csrf_on):
    """Đăng nhập admin khi CSRF đang bật (form đăng nhập cũng cần token)."""
    token = _form_token(client.get("/auth/login").get_data(as_text=True))
    res = client.post("/auth/login", data={"username": "admin", "password": ADMIN_PIN,
                                           "csrf_token": token})
    assert res.status_code in (302, 303)
    yield client
    client.get("/auth/logout")


@pytest.fixture()
def temp_user(app):
    from app.extensions import db
    from app.models import Role, User
    with app.app_context():
        user = User(username="t_csrf_" + uuid.uuid4().hex[:6], full_name="Người thử CSRF",
                    role=Role.query.filter_by(role_name="USER").first())
        user.set_password("246800")
        db.session.add(user)
        db.session.commit()
        uid = user.id
    yield uid
    with app.app_context():
        user = db.session.get(User, uid)
        if user:
            db.session.delete(user)
            db.session.commit()


def _exists(app, uid):
    from app.extensions import db
    from app.models import User
    with app.app_context():
        return db.session.get(User, uid) is not None


def test_pages_carry_token(client, csrf_on):
    for url in ("/auth/login", "/kiosk/", "/kiosk/shared/password"):
        html = client.get(url).get_data(as_text=True)
        assert _meta_token(html)
        assert "js/csrf.js" in html
    assert 'name="csrf_token"' in client.get("/kiosk/shared/password").get_data(as_text=True)


def test_dangerous_actions_no_longer_accept_get(admin_csrf, app, temp_user):
    for url in (f"/users/delete/{temp_user}", f"/users/unlock/{temp_user}",
                "/lockers/1/open", "/alerts/read-all", "/alerts/1/read",
                "/alerts/1/delete", "/config/1/delete"):
        assert admin_csrf.get(url).status_code in (404, 405), url
    assert _exists(app, temp_user)


def test_delete_user_needs_token(admin_csrf, app, temp_user):
    res = admin_csrf.post(f"/users/delete/{temp_user}", follow_redirects=True)
    assert "Phiên làm việc đã hết hạn hoặc yêu cầu không hợp lệ" in res.get_data(as_text=True)
    assert _exists(app, temp_user)

    token = _form_token(admin_csrf.get("/users/").get_data(as_text=True))
    admin_csrf.post(f"/users/delete/{temp_user}", data={"csrf_token": token})
    assert not _exists(app, temp_user)


def test_reset_password_needs_token(admin_csrf, app, temp_user):
    from app.extensions import db
    from app.models import User
    data = {"new_password": "975310", "confirm_password": "975310",
            "admin_password": ADMIN_PIN}
    admin_csrf.post(f"/users/reset-password/{temp_user}", data=data)
    with app.app_context():
        assert db.session.get(User, temp_user).check_password("246800")

    token = _form_token(admin_csrf.get(f"/users/edit/{temp_user}").get_data(as_text=True))
    admin_csrf.post(f"/users/reset-password/{temp_user}", data=dict(data, csrf_token=token))
    with app.app_context():
        assert db.session.get(User, temp_user).check_password("975310")


def test_fetch_requests_need_header(admin_csrf, mock):
    res = admin_csrf.post("/system/light", data={"on": "0"},
                          headers={"Accept": "application/json"})
    assert res.status_code == 400 and res.get_json()["ok"] is False

    token = _meta_token(admin_csrf.get("/system/").get_data(as_text=True))
    res = admin_csrf.post("/system/light", data={"on": "0"},
                          headers={"X-CSRFToken": token})
    assert res.status_code == 200 and res.get_json()["ok"] is True


def test_kiosk_form_without_token_goes_home_with_message(client, csrf_on):
    res = client.post("/kiosk/shared/password",
                      data={"user_code": "000000", "password": "000000"})
    assert res.status_code in (302, 303)
    assert res.headers["Location"].rstrip("/").endswith("/kiosk")

    token = _form_token(client.get("/kiosk/shared/password").get_data(as_text=True))
    res = client.post("/kiosk/shared/password",
                      data={"user_code": "000000", "password": "000000", "csrf_token": token},
                      follow_redirects=True)
    assert "Sai mã người dùng hoặc mật khẩu" in res.get_data(as_text=True)
