import secrets

from flask_login import UserMixin
from app.extensions import db, bcrypt
from app.models.base import BaseModel

USER_CODE_LENGTH = 6


def random_user_code():
    """Mã người dùng ngẫu nhiên USER_CODE_LENGTH chữ số, không bắt đầu bằng 0.

    Dùng secrets (không đoán trước được). Không kiểm trùng ở đây; chỗ tạo tài khoản
    gọi UserService.generate_user_code() để kiểm, ràng buộc UNIQUE là lớp chặn cuối.
    """
    low = 10 ** (USER_CODE_LENGTH - 1)
    return str(low + secrets.randbelow(9 * low))


class User(UserMixin, BaseModel):
    __tablename__ = "users"

    __table_args__ = (
        db.CheckConstraint("failed_attempts >= 0",
                           name="ck_users_failed_attempts"),
        db.UniqueConstraint("user_code", name="uq_users_user_code"),
    )

    # Mã người dùng: số ngẫu nhiên 6 chữ số, mỗi người một mã, KHÔNG bí mật.
    # Ở ngăn dùng chung gõ mã này trước rồi mới gõ PIN. Không dùng id làm mã vì id
    # tăng dần 1, 2, 3... nên ai cũng đoán được mã của người khác để dò PIN hoặc
    # cố tình gõ sai cho khoá tài khoản họ.
    user_code = db.Column(
        db.String(10),
        nullable=False,
        default=random_user_code
    )

    username = db.Column(
        db.String(50),
        unique=True,
        nullable=False
    )

    password_hash = db.Column(
        db.String(255),
        nullable=False
    )

    full_name = db.Column(
        db.String(100),
        nullable=False
    )

    email = db.Column(
        db.String(100),
        unique=True
    )

    phone = db.Column(
        db.String(20)
    )

    avatar = db.Column(
        db.String(255)
    )

    is_active = db.Column(
        db.Boolean,
        default=True,
        nullable=False
    )

    can_use_shared = db.Column(
        db.Boolean,
        default=False,
        nullable=False
    )

    last_login = db.Column(
        db.DateTime
    )
    
    failed_attempts = db.Column(
    db.Integer,
    default=0,
    nullable=False
    )

    last_failed_at = db.Column(
        db.DateTime
    )

    role_id = db.Column(
        db.Integer,
        db.ForeignKey("roles.id"),
        nullable=False
    )

    role = db.relationship(
        "Role",
        back_populates="users"
    )
    
    locker_slot = db.relationship(
    "LockerSlot",
    foreign_keys="LockerSlot.owner_id",
    back_populates="owner",
    uselist=False
    )
    
    sent_items = db.relationship(
        "Inventory",
        foreign_keys="Inventory.sender_id",
        back_populates="sender"
    )

    received_items = db.relationship(
        "Inventory",
        foreign_keys="Inventory.receiver_id",
        back_populates="receiver"
    )

    face_data = db.relationship(
        "FaceData",
        back_populates="owner",
        cascade="all, delete-orphan"
    )

    def set_password(self, password):
        self.password_hash = bcrypt.generate_password_hash(password).decode("utf-8")

    def check_password(self, password):
        return bcrypt.check_password_hash(self.password_hash, password)

    def __repr__(self):
        return f"<User {self.username}>"
