from sqlalchemy.orm import joinedload

from app.extensions import db
from app.models import AccessLog


class AccessLogRepository:

    @staticmethod
    def create(log):

        db.session.add(log)
        db.session.commit()

    @staticmethod
    def get_recent(limit=500, result=None, method=None):

        query = AccessLog.query.options(
            joinedload(AccessLog.user),
            joinedload(AccessLog.slot),
        )
        if result:
            query = query.filter(AccessLog.result == result)
        if method:
            query = query.filter(AccessLog.method == method)

        return (
            query
            .order_by(AccessLog.created_at.desc())
            .limit(limit)
            .all()
        )

    @staticmethod
    def get_all():

        return (
            AccessLog.query
            .order_by(
                AccessLog.created_at.desc()
            )
            .all()
        )

    @staticmethod
    def get_by_user(user_id):

        return (
            AccessLog.query
            .filter_by(user_id=user_id)
            .order_by(
                AccessLog.created_at.desc()
            )
            .all()
        )

    @staticmethod
    def count_failed_since(since, method=None, slot_id=None):
        """Đếm số lần thất bại từ thời điểm since (datetime naive, giờ VN)."""

        query = AccessLog.query.filter(
            AccessLog.result == "FAILED",
            AccessLog.created_at >= since,
        )
        if method:
            query = query.filter(AccessLog.method == method)
        if slot_id:
            query = query.filter(AccessLog.slot_id == slot_id)

        return query.count()
