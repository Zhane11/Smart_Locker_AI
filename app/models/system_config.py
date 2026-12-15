from app.extensions import db
from app.models.base import BaseModel


class SystemConfig(BaseModel):
    __tablename__ = "system_configs"

    config_key = db.Column(
        db.String(100),
        unique=True,
        nullable=False
    )

    config_value = db.Column(
        db.String(255)
    )

    description = db.Column(
        db.Text
    )