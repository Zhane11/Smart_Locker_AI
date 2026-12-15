"""Các lỗ hổng xác thực đã vá ngày 22/11/2026.

1. Ngăn chung từng nhận diện người chỉ bằng PIN: trùng PIN thì mở nhầm tên, và vì
   không biết ai đang gõ nên không khoá được ai (dò PIN vô hạn). Giờ phải gõ mã
   người dùng trước, PIN chỉ so với đúng tài khoản đó.
2. Admin từng được thử mật khẩu vô hạn; giờ sai 3 lần thì tạm khoá 5 phút.
3. Đăng nhập web không đếm lần sai, và báo riêng "tài khoản không tồn tại" (dò được
   tên đăng nhập). Giờ khoá sau 3 lần sai, thông báo chung, có ghi nhật ký.
4. Vector khuôn mặt từng đọc bằng pickle.loads (chạy được mã tuỳ ý nếu DB bị sửa).
"""

import importlib.util
import os
import pickle
import uuid
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import ADMIN_PIN

ROOT = Path(__file__).resolve().parents[1]
MIGRATION = ROOT / "migrations" / "versions" / "b7d9f1a3c5e7_face_encoding_raw_float32.py"


@pytest.fixture()
def make_user(app):
    """Tạo user thường tạm thời; xoá hết khi test xong."""
    from app.extensions import db
    from app.models import Role, User

    created = []

    def _make(pin, can_use_shared=True):
        with app.app_context():
            user = User(username="t_" + uuid.uuid4().hex[:8], full_name="Người thử",
                        role=Role.query.filter_by(role_name="USER").first(),
                        can_use_shared=can_use_shared)
            user.set_password(pin)
            db.session.add(user)
            db.session.commit()
            created.append(user.id)
            return user.id

    yield _make

    with app.app_context():
        for uid in created:
            user = db.session.get(User, uid)
            if user:
                db.session.delete(user)
        db.session.commit()


@pytest.fixture()
def admin_reset(app):
    """Trả admin về trạng thái chưa sai lần nào sau test."""
    yield
    from app.extensions import db
    from app.models import User
    with app.app_context():
        admin = User.query.filter_by(username="admin").first()
        admin.failed_attempts = 0
        admin.last_failed_at = None
        db.session.commit()


def _code(app, uid):
    from app.extensions import db
    from app.models import User
    with app.app_context():
        return db.session.get(User, uid).user_code


def _shared_code(app, code, pin):
    from app.services.auth_service import AuthService
    with app.app_context():
        user, status, message = AuthService.verify_shared_password(code, pin)
        return (user.id if user else None), status, message


def _shared(app, uid, pin):
    """Gõ mã người dùng của tài khoản uid rồi PIN ở ngăn chung."""
    return _shared_code(app, _code(app, uid), pin)


def _failed(app, uid):
    from app.extensions import db
    from app.models import User
    with app.app_context():
        return db.session.get(User, uid).failed_attempts


# ------------------------------------------------------------------ ngăn chung


def test_same_pin_two_users_each_opens_as_self(app, make_user):
    a = make_user("135790")
    b = make_user("135790")
    assert _shared(app, a, "135790")[:2] == (a, "ok")
    assert _shared(app, b, "135790")[:2] == (b, "ok")


def test_wrong_pin_locks_only_that_user(app, make_user):
    victim = make_user("111222")
    other = make_user("111222")
    assert _shared(app, victim, "000000")[1] == "wrong"
    assert _shared(app, victim, "000001")[1] == "wrong"
    assert _shared(app, victim, "000002")[1] == "locked"
    # Đã khoá thì PIN đúng cũng không mở
    user_id, status, message = _shared(app, victim, "111222")
    assert (user_id, status) == (None, "locked")
    assert "liên hệ admin" in message
    # Người khác (dù trùng PIN) không bị ảnh hưởng
    assert _failed(app, other) == 0
    assert _shared(app, other, "111222")[:2] == (other, "ok")


def test_unknown_or_bad_code_gets_generic_message(app):
    from app.services.auth_service import AuthService
    # "000000" không bao giờ là mã thật (mã không bắt đầu bằng 0)
    for code in ("000000", "abc", "", "1" * 20):
        user_id, status, message = _shared_code(app, code, "123456")
        assert (user_id, status) == (None, "wrong")
        assert message == AuthService.SHARED_WRONG_MESSAGE


def test_no_shared_access_is_revealed_only_after_correct_pin(app, make_user):
    uid = make_user("246802", can_use_shared=False)
    assert _shared(app, uid, "999999")[1] == "wrong"
    assert _shared(app, uid, "246802")[1] == "no_access"


def test_correct_pin_resets_failed_attempts(app, make_user):
    uid = make_user("777888")
    _shared(app, uid, "000000")
    assert _failed(app, uid) == 1
    assert _shared(app, uid, "777888")[1] == "ok"
    assert _failed(app, uid) == 0


def test_kiosk_route_wrong_code_shows_generic_message(client):
    res = client.post("/kiosk/shared/password",
                      data={"user_code": "000000", "password": "123456"},
                      follow_redirects=True)
    assert "Sai mã người dùng hoặc mật khẩu" in res.get_data(as_text=True)


def test_shared_page_has_two_step_keypad(client):
    html = client.get("/kiosk/shared/password").get_data(as_text=True)
    assert 'name="user_code"' in html and 'name="password"' in html


# ------------------------------------------------------------------ mã người dùng


def test_user_codes_are_random_six_digits_and_unique(app, make_user):
    from app.services.user_service import UserService
    ids = [make_user("123123") for _ in range(5)]
    codes = [_code(app, uid) for uid in ids]
    assert len(set(codes)) == len(codes)
    for uid, code in zip(ids, codes):
        assert len(code) == 6 and code.isdigit() and code[0] != "0"
        assert code != str(uid)
    with app.app_context():
        generated = {UserService.generate_user_code() for _ in range(200)}
    assert all(len(c) == 6 and c[0] != "0" for c in generated)
    assert len(generated) > 190          # ngẫu nhiên, gần như không lặp


def test_generate_user_code_skips_taken_codes(app, make_user, monkeypatch):
    from app.services import user_service
    taken = _code(app, make_user("123123"))
    seq = iter([taken, taken, "246813"])
    monkeypatch.setattr(user_service, "random_user_code", lambda: next(seq))
    with app.app_context():
        assert user_service.UserService.generate_user_code() == "246813"


def test_user_id_is_not_a_valid_code(app):
    from app.models import User
    with app.app_context():
        admin = User.query.filter_by(username="admin").first()
        admin_id = str(admin.id)
    assert _shared_code(app, admin_id, ADMIN_PIN)[1] == "wrong"


def test_kiosk_registration_gets_code_and_admin_create_shows_it(app, client):
    from app.models import User
    from app.services.user_service import UserService
    with app.app_context():
        ok, user = UserService.register_self("Người tự đăng ký", "", "", "t_reg_" + uuid.uuid4().hex[:6],
                                            "135799", "135799")
        assert ok and len(user.user_code) == 6
        ok, message = UserService.create_user({"full_name": "Người admin tạo",
                                               "username": "t_adm_" + uuid.uuid4().hex[:6],
                                               "email": None, "password": "135799",
                                               "use_shared": "1"})
        assert ok and "Mã người dùng:" in message
        for u in User.query.filter(User.username.like("t_reg_%") | User.username.like("t_adm_%")).all():
            UserService.delete_user(u.id)


# ------------------------------------------------------------------ admin tạo user


def _admin_create(app, **extra):
    from app.models import User
    from app.services.user_service import UserService
    data = {"full_name": "Người admin tạo", "username": "t_adm_" + uuid.uuid4().hex[:6],
            "email": "", "password": "135799"}
    data.update(extra)
    with app.app_context():
        ok, message = UserService.create_user(data)
        user = User.query.filter_by(username=data["username"]).first()
        info = (user.can_use_shared, user.locker_slot.slot_number if user.locker_slot else None,
                user.email) if user else None
        if user:
            UserService.delete_user(user.id)
    return ok, message, info


def test_admin_create_with_shared_slot_grants_access(app):
    ok, message, info = _admin_create(app, use_shared="1")
    assert ok and info == (True, None, None)
    assert "ngăn 1 (dùng chung)" in message


def test_admin_create_shared_and_personal(app):
    from app.models import LockerSlot
    with app.app_context():
        free = LockerSlot.query.filter_by(mode="USER", owner_id=None).first()
        slot_id, number = free.id, free.slot_number
    ok, message, info = _admin_create(app, use_shared="1", slot_id=str(slot_id))
    assert ok and info == (True, number, None)
    assert f"ngăn {number} (cá nhân)" in message


def test_admin_create_requires_some_slot(app):
    ok, message, info = _admin_create(app)
    assert not ok and info is None
    assert "Chọn ít nhất một ngăn" in message


def test_admin_create_two_users_with_blank_email(app):
    from app.models import User
    from app.services.user_service import UserService
    names = ["t_adm_" + uuid.uuid4().hex[:6] for _ in range(2)]
    with app.app_context():
        for name in names:
            ok, message = UserService.create_user({"full_name": "x", "username": name,
                                                   "email": "", "password": "135799",
                                                   "use_shared": "1"})
            assert ok, message
        for name in names:
            UserService.delete_user(User.query.filter_by(username=name).first().id)


# ------------------------------------------------------------------ kiosk: sai thì ở lại bước 2


def test_wrong_pin_keeps_code_for_step_two_once(app, client, make_user):
    code = _code(app, make_user("864200"))
    client.post("/kiosk/shared/password", data={"user_code": code, "password": "000000"})
    html = client.get("/kiosk/shared/password").get_data(as_text=True)
    assert f'value="{code}"' in html
    assert "Sai mã người dùng hoặc mật khẩu" in html
    # Chỉ dùng một lần: tải lại trang thì về bước 1
    assert f'value="{code}"' not in client.get("/kiosk/shared/password").get_data(as_text=True)


def test_non_numeric_code_is_not_kept(client):
    client.post("/kiosk/shared/password", data={"user_code": "12<b>", "password": "000000"})
    html = client.get("/kiosk/shared/password").get_data(as_text=True)
    assert 'id="user_code" name="user_code" value=""' in html


# ------------------------------------------------------------------ admin


def test_admin_is_temporarily_locked_then_recovers(app, admin_reset):
    from app.extensions import db
    from app.models import User
    with app.app_context():
        admin_id = User.query.filter_by(username="admin").first().id

    for pin in ("000000", "000001"):
        assert _shared(app, admin_id, pin)[1] == "wrong"
    assert _shared(app, admin_id, "000002")[1] == "locked"
    user_id, status, message = _shared(app, admin_id, ADMIN_PIN)
    assert (user_id, status) == (None, "locked")
    assert "5 phút" in message

    # Giả lập đã qua 6 phút kể từ lần sai cuối
    with app.app_context():
        admin = db.session.get(User, admin_id)
        admin.last_failed_at = admin.last_failed_at - timedelta(minutes=6)
        db.session.commit()
    assert _shared(app, admin_id, ADMIN_PIN)[:2] == (admin_id, "ok")
    assert _failed(app, admin_id) == 0


# ------------------------------------------------------------------ đăng nhập web


def test_web_login_generic_message_and_lockout(app, client, make_user):
    from app.models import AccessLog, User
    uid = make_user("13579135")
    with app.app_context():
        from app.extensions import db
        username = db.session.get(User, uid).username

    page = client.post("/auth/login", data={"username": "khong_co_ai", "password": "x"},
                       follow_redirects=True).get_data(as_text=True)
    assert "Sai tên đăng nhập hoặc mật khẩu" in page
    assert "không tồn tại" not in page

    for _ in range(2):
        page = client.post("/auth/login", data={"username": username, "password": "sai"},
                           follow_redirects=True).get_data(as_text=True)
        assert "Sai tên đăng nhập hoặc mật khẩu" in page
    page = client.post("/auth/login", data={"username": username, "password": "sai"},
                       follow_redirects=True).get_data(as_text=True)
    assert "bị khóa" in page

    # Đúng mật khẩu nhưng đã khoá: vẫn không vào được
    res = client.post("/auth/login", data={"username": username, "password": "13579135"})
    assert res.status_code == 200
    with app.app_context():
        logs = AccessLog.query.filter_by(user_id=uid, method="WEB", result="FAILED").count()
    assert logs >= 4


def test_web_login_success_is_logged(app, client, admin_reset):
    from app.models import AccessLog
    with app.app_context():
        before = AccessLog.query.filter_by(method="WEB", result="SUCCESS").count()
    res = client.post("/auth/login", data={"username": "admin", "password": ADMIN_PIN})
    assert res.status_code in (302, 303)
    with app.app_context():
        assert AccessLog.query.filter_by(method="WEB", result="SUCCESS").count() == before + 1
    client.get("/auth/logout")


# ------------------------------------------------------------------ vector khuôn mặt


def _unit(seed):
    v = np.random.default_rng(seed).normal(size=128).astype(np.float32)
    return v / np.linalg.norm(v)


def test_embedding_roundtrip_and_rejects_bad_blobs():
    from app.services.face_embedding import decode_embedding, encode_embedding
    v = _unit(1)
    blob = encode_embedding(v)
    assert len(blob) == 512
    assert np.allclose(decode_embedding(blob), v)
    assert decode_embedding(None) is None
    assert decode_embedding(b"\x00" * 7) is None
    assert decode_embedding(np.array([np.nan] * 128, np.float32).tobytes()) is None
    # Dữ liệu pickle cũ không bao giờ được nạp ở runtime
    assert decode_embedding(pickle.dumps(v)) is None


def test_find_match_uses_raw_and_skips_legacy_rows(app, make_user):
    from app.extensions import db
    from app.models import FaceData
    from app.services.ai_service import AIService
    from app.services.face_embedding import encode_embedding

    owner = make_user("102030")
    other = make_user("405060")
    v = _unit(7)
    with app.app_context():
        db.session.add(FaceData(user_id=owner, image_path="faces/t.jpg",
                                face_encoding=encode_embedding(v)))
        db.session.add(FaceData(user_id=other, image_path="faces/u.jpg",
                                face_encoding=pickle.dumps(v)))   # dòng cũ chưa đổi
        db.session.commit()
        user_id, confidence = AIService.find_match(v)
    assert user_id == owner and confidence > 0.99


def _migration():
    spec = importlib.util.spec_from_file_location("mig_b7d9", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_migration_converts_numpy_pickle():
    mig = _migration()
    v = _unit(3)
    for protocol in (2, 4, 5):
        raw = mig.legacy_to_raw(pickle.dumps(v, protocol=protocol))
        assert raw is not None and np.allclose(np.frombuffer(raw, np.float32), v)
    raw = v.tobytes()
    assert mig.legacy_to_raw(raw) == raw        # chạy lại: không đổi


class _Evil:
    def __reduce__(self):
        return (exec, ("import os; os.environ['PWNED_BY_PICKLE'] = '1'",))


def test_migration_never_runs_malicious_pickle():
    mig = _migration()
    os.environ.pop("PWNED_BY_PICKLE", None)
    assert mig.legacy_to_raw(pickle.dumps(_Evil(), protocol=4)) is None
    assert "PWNED_BY_PICKLE" not in os.environ


def test_admin_create_form_has_shared_checkbox(client, admin_reset):
    client.post("/auth/login", data={"username": "admin", "password": ADMIN_PIN})
    html = client.get("/users/create").get_data(as_text=True)
    client.get("/auth/logout")
    assert 'name="use_shared"' in html and "checked" in html
    assert "Không cấp ngăn cá nhân" in html


# ------------------------------------------------------------------ admin đặt lại mật khẩu


def _reset(client, uid, new, confirm=None, admin_pw=ADMIN_PIN):
    return client.post(f"/users/reset-password/{uid}", data={
        "new_password": new, "confirm_password": new if confirm is None else confirm,
        "admin_password": admin_pw}, follow_redirects=True).get_data(as_text=True)


@pytest.fixture()
def admin_client(client, admin_reset):
    client.post("/auth/login", data={"username": "admin", "password": ADMIN_PIN})
    yield client
    client.get("/auth/logout")


def test_admin_reset_password_sets_new_pin_and_unlocks(app, admin_client, make_user):
    from app.extensions import db
    from app.models import AccessLog, Alert, User
    uid = make_user("111333")
    for pin in ("0", "1", "2"):
        _shared(app, uid, pin)
    assert _failed(app, uid) == 3

    page = _reset(admin_client, uid, "975310")
    assert "Đã đặt lại mật khẩu" in page
    assert _failed(app, uid) == 0
    assert _shared(app, uid, "975310")[1] == "ok"
    assert _shared(app, uid, "111333")[1] == "wrong"      # mật khẩu cũ hết hiệu lực
    with app.app_context():
        name = db.session.get(User, uid).username
        assert Alert.query.filter_by(title=f"Đã đặt lại mật khẩu cho {name}").count() == 1
        logs = [l.message for l in AccessLog.query.filter_by(user_id=uid).all()]
    assert any("đặt lại mật khẩu" in m for m in logs)
    assert not any("975310" in (m or "") for m in logs)   # không ghi mật khẩu


def test_admin_reset_needs_admin_password(app, admin_client, make_user):
    uid = make_user("111444")
    page = _reset(admin_client, uid, "975310", admin_pw="sai_mat_khau")
    assert "Mật khẩu admin không đúng" in page
    assert _shared(app, uid, "111444")[1] == "ok"


def test_admin_reset_validates_new_pin(app, admin_client, make_user):
    uid = make_user("111555")
    assert "chữ số" in _reset(admin_client, uid, "abc123")
    assert "chữ số" in _reset(admin_client, uid, "12345")
    assert "không khớp" in _reset(admin_client, uid, "975310", confirm="975311")
    assert _shared(app, uid, "111555")[1] == "ok"


def test_admin_cannot_reset_admin_password_here(app, admin_client):
    from app.models import User
    with app.app_context():
        admin_id = User.query.filter_by(username="admin").first().id
    page = _reset(admin_client, admin_id, "975310")
    assert "Không đặt lại mật khẩu quản trị" in page
    assert _shared(app, admin_id, ADMIN_PIN)[1] == "ok"


def test_normal_user_cannot_call_reset(app, client, make_user):
    from app.extensions import db
    from app.models import User
    attacker = make_user("222333")
    victim = make_user("222444")
    with app.app_context():
        name = db.session.get(User, attacker).username
    client.post("/auth/login", data={"username": name, "password": "222333"})
    res = client.post(f"/users/reset-password/{victim}", data={
        "new_password": "975310", "confirm_password": "975310", "admin_password": "222333"})
    client.get("/auth/logout")
    assert res.status_code in (302, 303, 403)
    assert _shared(app, victim, "222444")[1] == "ok"


def test_edit_page_shows_reset_form_for_user(admin_client, make_user):
    uid = make_user("333444")
    html = admin_client.get(f"/users/edit/{uid}").get_data(as_text=True)
    assert "Đặt lại mật khẩu" in html and 'name="admin_password"' in html
