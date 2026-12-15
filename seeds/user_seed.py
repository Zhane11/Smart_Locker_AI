import os
import secrets

from app.extensions import db
from app.models import User
from app.repositories.role_repository import RoleRepository


def seed_admin():
    """Tạo tài khoản admin nếu chưa có. Mật khẩu lấy từ biến môi trường SEED_ADMIN_PASSWORD;
    không đặt thì sinh ngẫu nhiên 6 chữ số và in ra màn hình (đổi lại sau khi đăng nhập)."""

    admin = User.query.filter_by(
        username="admin"
    ).first()

    if admin:
        return

    role = RoleRepository.get_by_name("ADMIN")

    admin = User(
        username="admin",
        full_name="Quản trị viên",
        role=role
    )

    password = os.environ.get("SEED_ADMIN_PASSWORD")
    if not password:
        password = str(secrets.randbelow(900000) + 100000)
        print(f"[seed] Đã tạo tài khoản admin, mật khẩu tạm: {password}")
    admin.set_password(password)

    db.session.add(admin)
    db.session.commit()
