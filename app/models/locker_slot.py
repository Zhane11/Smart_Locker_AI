from app.extensions import db
from app.models.base import BaseModel
from app.enums.slot import SlotMode, SlotStatus, PhysicalStatus

class LockerSlot(BaseModel):
    __tablename__ = "locker_slots"

    # Trong một tủ không được có hai ngăn cùng số: số ngăn chính là số relay
    # mà ESP32 kích, trùng số thì mở nhầm ngăn.
    # Mỗi người dùng chỉ có tối đa một ngăn (User.locker_slot là uselist=False).
    # MySQL/MariaDB cho phép nhiều NULL trong cột UNIQUE nên ngăn chưa có chủ
    # không bị ảnh hưởng.
    __table_args__ = (
        db.UniqueConstraint("locker_id", "slot_number",
                            name="uq_locker_slots_locker_slot"),
        db.UniqueConstraint("owner_id", name="uq_locker_slots_owner"),
        db.CheckConstraint("slot_number >= 1",
                           name="ck_locker_slots_number"),
    )

    locker_id = db.Column(
        db.Integer,
        db.ForeignKey("lockers.id", ondelete="CASCADE"),
        nullable=False
    )

    # Xoá user thì ngăn về trạng thái chưa có chủ, không xoá ngăn.
    owner_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True
    )
    
    slot_number = db.Column(
        db.Integer,
        nullable=False
    )

    mode = db.Column(
        db.Enum(SlotMode),
        nullable=False,
        default=SlotMode.USER
    )

    slot_status = db.Column(
        db.Enum(SlotStatus),
        nullable=False,
        default=SlotStatus.EMPTY
    )

    physical_status = db.Column(
        db.Enum(PhysicalStatus),
        nullable=False,
        default=PhysicalStatus.ONLINE
    )

    locker = db.relationship(
        "Locker",
        back_populates="slots"
    )
    
    owner = db.relationship(
    "User",
    foreign_keys=[owner_id],
    back_populates="locker_slot"
    )
    
    inventories = db.relationship(
        "Inventory",
        back_populates="slot",
        cascade="all, delete-orphan"
    )

    def __repr__(self):
        return f"<LockerSlot {self.slot_number}>"