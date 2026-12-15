from app.extensions import db
from app.models.base import BaseModel


class ItemCatalog(BaseModel):
    __tablename__ = "item_catalog"

    __table_args__ = (
        db.CheckConstraint("shared_quantity >= 0",
                           name="ck_item_catalog_shared_quantity"),
    )

    item_name = db.Column(
        db.String(100),
        unique=True,
        nullable=False
    )

    category = db.Column(
        db.String(100)
    )

    description = db.Column(
        db.Text
    )

    default_image = db.Column(
        db.String(255)
    )

    # Tên lớp của model YOLO khay ngăn 1 (but_bi, so_tay...). Món nào có giá
    # trị này thì thuộc danh mục ngăn dùng chung.
    yolo_class = db.Column(
        db.String(50),
        unique=True
    )

    # Số lượng đang có trong ngăn dùng chung, cộng dồn từ shared_transactions.
    shared_quantity = db.Column(
        db.Integer,
        nullable=False,
        default=0,
        server_default="0"
    )

    inventories = db.relationship(
        "Inventory",
        back_populates="catalog"
    )

    def __repr__(self):
        return f"<ItemCatalog {self.item_name}>"