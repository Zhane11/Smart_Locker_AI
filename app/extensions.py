from flask_sqlalchemy import SQLAlchemy
from flask_migrate import Migrate
from flask_bcrypt import Bcrypt
from flask_login import LoginManager
from flask_wtf.csrf import CSRFProtect

db = SQLAlchemy()
migrate = Migrate()
bcrypt = Bcrypt()
login_manager = LoginManager()
# Chống CSRF cho MỌI request POST: form phải có csrf_token, fetch phải gửi header
# X-CSRFToken (static/js/csrf.js tự thêm). Thiếu thì trang độc có thể khiến trình
# duyệt của admin đang đăng nhập tự xoá user, đặt lại mật khẩu, mở tủ...
csrf = CSRFProtect()
