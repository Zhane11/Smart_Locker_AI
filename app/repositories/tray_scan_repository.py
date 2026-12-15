from app.extensions import db
from app.models import TrayScan


class TrayScanRepository:

    @staticmethod
    def create(scan):
        db.session.add(scan)
        db.session.commit()
        return scan

    @staticmethod
    def get_by_id(scan_id):
        return db.session.get(TrayScan, scan_id)

    @staticmethod
    def get_latest():
        return TrayScan.query.order_by(TrayScan.id.desc()).first()

    @staticmethod
    def get_latest_for_session(session_id):
        if not session_id:
            return None
        return (
            TrayScan.query
            .filter_by(session_id=session_id)
            .order_by(TrayScan.id.desc())
            .first()
        )

    @staticmethod
    def get_recent(limit=20):
        return TrayScan.query.order_by(TrayScan.id.desc()).limit(limit).all()
