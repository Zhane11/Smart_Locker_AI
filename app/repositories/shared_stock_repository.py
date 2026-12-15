from sqlalchemy.orm import joinedload

from app.extensions import db
from app.models import ItemCatalog, SharedTransaction


class SharedStockRepository:

    @staticmethod
    def get_items():
        """Các món thuộc danh mục ngăn dùng chung (có yolo_class)."""
        return (
            ItemCatalog.query
            .filter(ItemCatalog.yolo_class.isnot(None))
            .order_by(ItemCatalog.id)
            .all()
        )

    @staticmethod
    def get_item(catalog_id):
        return db.session.get(ItemCatalog, catalog_id)

    @staticmethod
    def get_all_catalog():
        return ItemCatalog.query.order_by(ItemCatalog.id).all()

    @staticmethod
    def add(obj):
        db.session.add(obj)

    @staticmethod
    def commit():
        db.session.commit()

    @staticmethod
    def rollback():
        db.session.rollback()

    @staticmethod
    def get_recent_transactions(limit=100):
        return (
            SharedTransaction.query
            .options(joinedload(SharedTransaction.catalog),
                     joinedload(SharedTransaction.user))
            .order_by(SharedTransaction.created_at.desc(),
                      SharedTransaction.id.desc())
            .limit(limit)
            .all()
        )

    @staticmethod
    def count_for_session(session_id):
        return SharedTransaction.query.filter_by(session_id=session_id).count()
