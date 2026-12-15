from app.extensions import db
from app.models import Locker, LockerSlot, User
from app.repositories.user_repository import UserRepository


def seed_locker():

    # Lấy admin
    admin = UserRepository.get_by_username("admin")

    if not admin:
        print("Chưa có tài khoản admin!")
        return

    # Nếu đã có locker thì không seed nữa
    locker = Locker.query.filter_by(
        locker_code="LK001"
    ).first()

    if locker:
        return

    locker = Locker(
        locker_code="LK001",
        locker_name="Smart Locker"
    )

    db.session.add(locker)
    db.session.flush()      # lấy locker.id

    admin = (
        User.query
        .join(User.role)
        .filter_by(role_name="ADMIN")
        .first()
    )

    if not admin:
        print("Chưa có tài khoản admin!")
        return  

    for i in range(1, 4):

        slot = LockerSlot(
            locker_id=locker.id,
            slot_number=i
        )

        if i == 1:

            slot.mode = "ADMIN"
            slot.owner_id = admin.id
            slot.slot_status = "OCCUPIED"

        else:

            slot.mode = "USER"
            slot.slot_status = "EMPTY"

        db.session.add(slot)

    db.session.commit()