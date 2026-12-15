from app.extensions import db
from app.models.base import BaseModel


class FaceData(BaseModel):
    __tablename__ = "face_data"

    user_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False
    )

    image_path = db.Column(
        db.String(255),
        nullable=False
    )

    face_encoding = db.Column(
        db.LargeBinary
    )

    owner = db.relationship(
        "User",
        back_populates="face_data"
    )

    def __repr__(self):
        return f"<FaceData {self.user_id}>"