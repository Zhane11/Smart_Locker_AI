from app.extensions import db
from app.models import Inventory
from app.enums.inventory import InventoryStatus


class InventoryRepository:

    @staticmethod
    def create(item):

        db.session.add(item)
        db.session.commit()

        return item

    @staticmethod
    def update():

        db.session.commit()

    @staticmethod
    def delete(item):

        db.session.delete(item)
        db.session.commit()

    @staticmethod
    def get_by_id(item_id):

        return Inventory.query.get(item_id)

    @staticmethod
    def get_pending_by_receiver(receiver_id):

        return Inventory.query.filter_by(
            receiver_id=receiver_id,
            status=InventoryStatus.PENDING
        ).all()

    @staticmethod
    def get_received_by_receiver(receiver_id):

        return Inventory.query.filter_by(
            receiver_id=receiver_id,
            status=InventoryStatus.RECEIVED
        ).all()

    @staticmethod
    def get_by_slot(slot_id):

        return Inventory.query.filter_by(
            slot_id=slot_id
        ).all()

    @staticmethod
    def get_all():

        return Inventory.query.order_by(
            Inventory.created_at.desc()
        ).all()