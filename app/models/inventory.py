from app.extensions import db
from app.models.base import BaseModel
from app.enums.inventory import (
    InventorySource,
    InventoryStatus
)


class Inventory(BaseModel):
    __tablename__ = "inventory"

    __table_args__ = (
        db.CheckConstraint("quantity > 0", name="ck_inventory_quantity"),
        db.CheckConstraint(
            "received_at IS NULL OR sent_at IS NULL OR received_at >= sent_at",
            name="ck_inventory_time"),
        db.Index("ix_inventory_receiver_status", "receiver_id", "status"),
    )

    # Xoá ngăn hoặc người gửi/nhận thì xoá yêu cầu gửi đồ liên quan.
    slot_id = db.Column(
        db.Integer,
        db.ForeignKey("locker_slots.id", ondelete="CASCADE"),
        nullable=False
    )

    sender_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False
    )

    receiver_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False
    )

    catalog_id = db.Column(
        db.Integer,
        db.ForeignKey("item_catalog.id")
    )

    custom_name = db.Column(
        db.String(150)
    )

    quantity = db.Column(
        db.Integer,
        default=1,
        nullable=False
    )

    source = db.Column(
        db.Enum(InventorySource),
        nullable=False
    )

    status = db.Column(
        db.Enum(InventoryStatus),
        default=InventoryStatus.PENDING,
        nullable=False
    )
    
    sent_at = db.Column(
    db.DateTime
    )

    received_at = db.Column(
        db.DateTime
    )

    image_path = db.Column(
        db.String(255)
    )

    sender = db.relationship(
        "User",
        foreign_keys=[sender_id],
        back_populates="sent_items"
    )

    receiver = db.relationship(
        "User",
        foreign_keys=[receiver_id],
        back_populates="received_items"
    )

    slot = db.relationship(
        "LockerSlot",
        back_populates="inventories"
    )

    catalog = db.relationship(
        "ItemCatalog",
        back_populates="inventories"
    )

    def __repr__(self):
        return (
            f"<Inventory "
            f"Sender={self.sender_id} "
            f"Receiver={self.receiver_id}>"
        )