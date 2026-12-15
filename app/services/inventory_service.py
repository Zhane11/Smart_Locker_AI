from app.models.base import now_vn

from app.models import Inventory
from app.enums.inventory import (
    InventoryStatus,
    InventorySource
)
from app.repositories.inventory_repository import InventoryRepository
from app.services.locker_service import LockerService

class InventoryService:

    MAX_QUANTITY = 1000

    @staticmethod
    def validate_send(sender, receiver, quantity, source, catalog, custom_name):
        """Kiểm dữ liệu gửi đồ trước khi ghi DB. Sai thì ném ValueError (tiếng Việt)."""
        if receiver is None:
            raise ValueError("Không tìm thấy người nhận.")
        if receiver.id == sender.id:
            raise ValueError("Không thể gửi đồ cho chính mình.")
        if not isinstance(quantity, int) or quantity < 1:
            raise ValueError("Số lượng phải là số nguyên từ 1 trở lên.")
        if quantity > InventoryService.MAX_QUANTITY:
            raise ValueError(
                f"Số lượng tối đa mỗi lần gửi là {InventoryService.MAX_QUANTITY}.")
        if source == InventorySource.CATALOG:
            if catalog is None:
                raise ValueError("Không tìm thấy món đồ trong danh mục.")
        elif not (custom_name or "").strip():
            raise ValueError("Vui lòng nhập tên món đồ.")

    @staticmethod
    def send_item(
        slot,
        sender,
        receiver,
        source,
        quantity=1,
        catalog=None,
        custom_name=None,
        image_path=None
    ):

        item = Inventory(

            slot_id=slot.id,

            sender_id=sender.id,

            receiver_id=receiver.id,

            catalog_id=catalog.id if catalog else None,

            custom_name=custom_name,

            quantity=quantity,

            source=source,

            status=InventoryStatus.PENDING,

            image_path=image_path,

            sent_at=now_vn()

        )

        return InventoryRepository.create(item)

    @staticmethod
    def receive_item(item):

        item.status = InventoryStatus.RECEIVED

        item.received_at = now_vn()

        InventoryRepository.update()

        return item

    @staticmethod
    def cancel_item(item):

        item.status = InventoryStatus.CANCELLED

        InventoryRepository.update()

        return item

    @staticmethod
    def get_pending(receiver):

        return InventoryRepository.get_pending_by_receiver(
            receiver.id
        )

    @staticmethod
    def get_received(receiver):

        return InventoryRepository.get_received_by_receiver(
            receiver.id
        )

    @staticmethod
    def get_all():

        return InventoryRepository.get_all()

    @staticmethod
    def get(item_id):

        return InventoryRepository.get_by_id(
            item_id
        )
        
        
    @staticmethod
    def create_send_request(
        sender,
        receiver,
        quantity,
        source,
        catalog=None,
        custom_name=None,
        image_path=None
    ):

        InventoryService.validate_send(
            sender, receiver, quantity, source, catalog, custom_name)

        slot = LockerService.get_slot_by_number(1)
        if slot is None:
            raise ValueError("Chưa có ngăn dùng chung để gửi đồ.")

        return InventoryService.send_item(

            slot=slot,

            sender=sender,

            receiver=receiver,

            quantity=quantity,

            source=source,

            catalog=catalog,

            custom_name=custom_name,

            image_path=image_path

        )