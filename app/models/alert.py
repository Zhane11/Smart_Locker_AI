from app.extensions import db
from app.models.base import BaseModel
from app.enums.alert import AlertLevel

class Alert(BaseModel):
    __tablename__ = "alerts"

    __table_args__ = (
        db.Index("ix_alerts_status_created", "status", "created_at"),
    )

    title = db.Column(
        db.String(100),
        nullable=False
    )

    message = db.Column(
        db.Text
    )

    level = db.Column(
        db.Enum(AlertLevel),
        nullable=False,
        default=AlertLevel.INFO
    )

    # False = chưa xử lý, True = đã xử lý
    status = db.Column(
        db.Boolean,
        nullable=False,
        default=False
    )
