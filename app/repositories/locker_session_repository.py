from sqlalchemy.orm import joinedload

from app.extensions import db
from app.models import LockerSession


class LockerSessionRepository:

    @staticmethod
    def create(session):
        db.session.add(session)
        db.session.commit()
        return session

    @staticmethod
    def get_by_id(session_id):
        if not session_id:
            return None
        return db.session.get(LockerSession, session_id)

    @staticmethod
    def update():
        db.session.commit()

    @staticmethod
    def get_recent(limit=50):
        return (
            LockerSession.query
            .options(joinedload(LockerSession.user),
                     joinedload(LockerSession.slot))
            .order_by(LockerSession.started_at.desc())
            .limit(limit)
            .all()
        )

    @staticmethod
    def get_by_status(status):
        return LockerSession.query.filter_by(status=status).all()
