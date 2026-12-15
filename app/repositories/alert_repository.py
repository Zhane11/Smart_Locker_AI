from app.extensions import db
from app.models import Alert


class AlertRepository:

    @staticmethod
    def create(alert):
        db.session.add(alert)
        db.session.commit()
        return alert

    @staticmethod
    def get_all():
        return (
            Alert.query
            .order_by(Alert.created_at.desc())
            .all()
        )

    @staticmethod
    def get_by_id(alert_id):
        return Alert.query.get(alert_id)

    @staticmethod
    def get_unread():
        return (
            Alert.query
            .filter_by(status=False)
            .order_by(Alert.created_at.desc())
            .all()
        )

    @staticmethod
    def mark_read(alert):
        alert.status = True
        db.session.commit()

    @staticmethod
    def delete(alert):
        db.session.delete(alert)
        db.session.commit()

    @staticmethod
    def update():
        db.session.commit()
