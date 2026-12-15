from app.extensions import db
from app.models import SystemConfig


class SystemConfigRepository:

    @staticmethod
    def get_all():
        return (
            SystemConfig.query
            .order_by(SystemConfig.config_key)
            .all()
        )

    @staticmethod
    def get_by_key(key):
        return SystemConfig.query.filter_by(config_key=key).first()

    @staticmethod
    def get_by_id(config_id):
        return SystemConfig.query.get(config_id)

    @staticmethod
    def create(config):
        db.session.add(config)
        db.session.commit()
        return config

    @staticmethod
    def update():
        db.session.commit()

    @staticmethod
    def delete(config):
        db.session.delete(config)
        db.session.commit()
