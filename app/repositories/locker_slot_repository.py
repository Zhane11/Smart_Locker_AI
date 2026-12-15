from app.models import LockerSlot
from app.extensions import db
from app.enums.slot import SlotMode

class LockerSlotRepository:

    @staticmethod
    def get_available_slots():
        return (
            LockerSlot.query
            .filter(
                LockerSlot.mode == "USER",
                LockerSlot.owner_id == None
            )
            .order_by(LockerSlot.slot_number)
            .all()
        )

    @staticmethod
    def get_by_id(slot_id):
        return LockerSlot.query.get(slot_id)

    @staticmethod
    def get_by_slot_number(number):
        return LockerSlot.query.filter_by(slot_number=number).first()

    @staticmethod
    def get_personal_slots():
        return (
            LockerSlot.query
            .filter(
                LockerSlot.mode == "USER",
                LockerSlot.owner_id.isnot(None)
            )
            .order_by(LockerSlot.slot_number)
            .all()
        )
    
    @staticmethod
    def assign_owner(slot, user):

        if slot.mode != SlotMode.USER or user.role.role_name != "USER":
            return False

        slot.owner_id = user.id
        slot.slot_status = "OCCUPIED"

        db.session.commit()

        return True
        
    @staticmethod
    def release_slot(slot):

        slot.owner_id = None
        slot.slot_status = "EMPTY"

        db.session.commit()    
    
    @staticmethod
    def get_all_slots():

        return (
            LockerSlot.query
            .order_by(LockerSlot.slot_number)
            .all()
        )

    @staticmethod
    def get_slot(slot_id):

        return LockerSlot.query.get(slot_id)
