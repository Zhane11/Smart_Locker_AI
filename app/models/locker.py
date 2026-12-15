from app.extensions import db
from app.models.base import BaseModel


class Locker(BaseModel):
    __tablename__ = "lockers"

    locker_code = db.Column(
        db.String(20),
        unique=True,
        nullable=False
    )

    locker_name = db.Column(
        db.String(100),
        nullable=False
    )

    location = db.Column(
        db.String(255)
    )

    description = db.Column(
        db.Text
    )

    slots = db.relationship(
        "LockerSlot",
        back_populates="locker",
        cascade="all, delete-orphan"
    )

    def __repr__(self):
        return f"<Locker {self.locker_code}>"