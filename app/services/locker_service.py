from app.repositories.locker_slot_repository import LockerSlotRepository

from app.enums.slot import (
    SlotMode,
    SlotStatus,
    PhysicalStatus
)

from app.services.open_service import OpenService
from app.models import LockerSlot


class LockerService:

    @staticmethod
    def dashboard():

        slots = LockerSlotRepository.get_all_slots()

        return {

            "slots": slots,

            "total": len(slots),

            "occupied": len([
                s for s in slots
                if s.slot_status == SlotStatus.OCCUPIED
            ]),

            "empty": len([
                s for s in slots
                if s.slot_status == SlotStatus.EMPTY
            ]),

            "offline": len([
                s for s in slots
                if s.physical_status == PhysicalStatus.OFFLINE
            ])

        }

    @staticmethod
    def get_slot(slot_id):

        return LockerSlotRepository.get_by_id(slot_id)

    @staticmethod
    def get_slot_by_number(number):

        return LockerSlotRepository.get_by_slot_number(number)

    @staticmethod
    def get_user_slots():

        return LockerSlot.query.filter_by(
            mode=SlotMode.USER
        ).order_by(
            LockerSlot.slot_number
        ).all()

    @staticmethod
    def get_personal_slot(user):

        if user.role.role_name != "USER":
            return None

        return LockerSlot.query.filter_by(
            owner_id=user.id,
            mode=SlotMode.USER
        ).first()

    @staticmethod
    def open_shared(user, method="PASSWORD"):

        slot = LockerService.get_slot_by_number(1)

        if not slot:
            return False

        role = user.role.role_name if user.role else None

        # Admin luôn có quyền mở ngăn dùng chung
        is_admin = role == "ADMIN"
        is_valid_user = role == "USER" and user.can_use_shared

        if not (is_admin or is_valid_user):
            return False

        # False nếu ESP32 không nhận lệnh (OpenService đã ghi log và flash lỗi)
        return OpenService.open_slot(
            slot,
            user=user,
            method=method,
            message="Mở ngăn dùng chung" + (" (admin)" if is_admin else ""),
            notify=False,
        )

    @staticmethod
    def open_personal(user, slot, method="PASSWORD"):

        if (
            user.role.role_name != "USER"
            or slot.mode != SlotMode.USER
            or slot.owner_id != user.id
        ):
            return False

        return OpenService.open_slot(
            slot,
            user=user,
            method=method,
            message="Mở ngăn cá nhân",
            notify=False,
        )


    @staticmethod
    def get_available_slots():

        return LockerSlotRepository.get_available_slots()

    # ------------------------------------------------------------------ #
    #  Gán / gỡ chủ ngăn cá nhân (admin)
    # ------------------------------------------------------------------ #

    @staticmethod
    def assign_owner(slot_id, user_id):
        """Gán 1 user làm chủ 1 ngăn cá nhân.

        - Slot phải ở mode USER.
        - Nếu user_id là None hoặc 0 → gỡ chủ (unassign).
        - 1 user chỉ được sở hữu tối đa 1 ngăn — nếu user đã có ngăn khác,
          gỡ ngăn đó trước để tránh vi phạm quan hệ uselist=False.

        Returns: (success: bool, message: str)
        """
        from app.extensions import db
        from app.models import User

        slot = LockerSlotRepository.get_by_id(slot_id)
        if not slot:
            return False, "Không tìm thấy ngăn."

        if slot.mode != SlotMode.USER:
            return False, "Ngăn này không ở chế độ cá nhân."

        # Gỡ chủ
        if not user_id:
            slot.owner_id = None
            slot.slot_status = SlotStatus.EMPTY
            db.session.commit()
            return True, "Đã gỡ chủ khỏi ngăn."

        user = User.query.get(user_id)
        if not user or user.role.role_name != "USER":
            return False, "User không hợp lệ (phải là USER thường)."

        # User đang sở hữu ngăn khác → gỡ trước
        existing = LockerSlot.query.filter_by(
            owner_id=user.id, mode=SlotMode.USER
        ).first()
        if existing and existing.id != slot.id:
            existing.owner_id = None
            existing.slot_status = SlotStatus.EMPTY

        slot.owner_id = user.id
        slot.slot_status = SlotStatus.OCCUPIED
        db.session.commit()
        return True, f"Đã gán {user.full_name} làm chủ ngăn {slot.slot_number}."

