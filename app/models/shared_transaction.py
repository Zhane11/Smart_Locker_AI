from app.extensions import db
from app.models.base import BaseModel


class SharedTransaction(BaseModel):
    """Một lần lấy ra / bỏ vào / chỉnh tồn kho của ngăn dùng chung (ngăn 1).

    delta > 0: bỏ vào, delta < 0: lấy ra. Số lượng do người dùng tự khai ở
    kiosk sau khi đóng cửa (kind = DECLARE) hoặc admin chỉnh trên web
    (kind = ADJUST). Camera khay chỉ nhận diện loại đồ, không quyết định số.
    """

    __tablename__ = "shared_transactions"

    KIND_DECLARE = "DECLARE"
    KIND_ADJUST = "ADJUST"

    __table_args__ = (
        db.CheckConstraint("delta <> 0", name="ck_shared_tx_delta"),
        db.CheckConstraint("balance_after >= 0",
                           name="ck_shared_tx_balance"),
        db.CheckConstraint("kind IN ('DECLARE','ADJUST')",
                           name="ck_shared_tx_kind"),
        db.Index("ix_shared_tx_catalog_created", "catalog_id", "created_at"),
    )

    catalog_id = db.Column(
        db.Integer,
        db.ForeignKey("item_catalog.id"),
        nullable=False
    )

    # Có thể NULL: xoá user vẫn giữ lịch sử, tên lưu lại ở user_name.
    user_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True
    )

    user_name = db.Column(db.String(100))

    # Phiên mở tủ gây ra giao dịch. Xoá phiên thì giữ giao dịch, session_id về NULL.
    session_id = db.Column(
        db.Integer,
        db.ForeignKey("locker_sessions.id", ondelete="SET NULL"),
        index=True
    )

    delta = db.Column(db.Integer, nullable=False)

    balance_after = db.Column(db.Integer, nullable=False)

    kind = db.Column(db.String(20), nullable=False, default=KIND_DECLARE)

    note = db.Column(db.String(255))

    catalog = db.relationship("ItemCatalog")

    user = db.relationship("User")

    def __repr__(self):
        return f"<SharedTransaction catalog={self.catalog_id} delta={self.delta}>"
