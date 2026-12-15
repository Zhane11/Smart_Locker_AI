from sqlalchemy.orm import joinedload

from app.models import FaceRecognitionLog
from app.extensions import db


class FaceRecognitionLogRepository:

    @staticmethod
    def create(log):

        db.session.add(log)
        db.session.commit()

        return log

    @staticmethod
    def get_by_id(log_id):

        return FaceRecognitionLog.query.get(log_id)

    @staticmethod
    def get_recent(limit=300, source=None, failed_only=False):

        query = FaceRecognitionLog.query.options(
            joinedload(FaceRecognitionLog.user)
        )
        if source:
            query = query.filter(FaceRecognitionLog.source == source)
        if failed_only:
            query = query.filter(FaceRecognitionLog.recognized.is_(False))

        return (
            query
            .order_by(FaceRecognitionLog.created_at.desc())
            .limit(limit)
            .all()
        )
