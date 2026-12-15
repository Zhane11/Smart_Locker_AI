from app.repositories.user_repository import UserRepository
from app.repositories.locker_slot_repository import LockerSlotRepository
from app.repositories.role_repository import RoleRepository

from app.extensions import bcrypt
from app.models import (
    AccessLog,
    FaceData,
    FaceRecognitionLog,
    Inventory,
    LockerSession,
    SharedTransaction,
    User,
)
import re

from app.models.base import now_vn
from app.models.user import random_user_code
from app.extensions import db
class UserService:

    # Màn mở tủ ở kiosk chỉ có bàn phím số, nên mật khẩu tạo từ kiosk phải
    # toàn chữ số, nếu không người dùng sẽ không gõ được để mở tủ.
    KIOSK_PIN_MIN_LENGTH = 6
    _KIOSK_PIN_RE = re.compile(r"[0-9]{%d,}" % KIOSK_PIN_MIN_LENGTH)

    @staticmethod
    def get_all_users():
        return UserRepository.get_all()

    @staticmethod
    def generate_user_code(max_tries=100):
        """Mã người dùng ngẫu nhiên chưa ai dùng (xem User.user_code)."""
        for _ in range(max_tries):
            code = random_user_code()
            if not UserRepository.get_by_user_code(code):
                return code
        raise RuntimeError("Không sinh được mã người dùng chưa trùng.")
    
    @staticmethod
    def get_available_slots():
        return LockerSlotRepository.get_available_slots()
    
    @staticmethod
    def delete_user(user_id):

        user = UserRepository.get_by_id(user_id)

        if not user:
            return False, "Không tìm thấy người dùng."

        if user.role.role_name == "ADMIN":
            return False, "Không thể xóa tài khoản quản trị."

        try:
            if user.locker_slot:
                user.locker_slot.owner_id = None
                user.locker_slot.slot_status = "EMPTY"

            # Preserve audit history while removing the deleted user's identity.
            AccessLog.query.filter_by(user_id=user.id).update(
                {AccessLog.user_id: None},
                synchronize_session=False
            )
            FaceRecognitionLog.query.filter_by(user_id=user.id).update(
                {FaceRecognitionLog.user_id: None},
                synchronize_session=False
            )

            # Lịch sử lấy/bỏ đồ ngăn dùng chung: giữ lại, tên đã lưu ở user_name.
            SharedTransaction.query.filter_by(user_id=user.id).update(
                {SharedTransaction.user_id: None},
                synchronize_session=False
            )

            # These records cannot retain a deleted user because of their foreign keys.
            Inventory.query.filter(
                (Inventory.sender_id == user.id) | (Inventory.receiver_id == user.id)
            ).delete(synchronize_session=False)
            LockerSession.query.filter_by(user_id=user.id).delete(
                synchronize_session=False
            )
            FaceData.query.filter_by(user_id=user.id).delete(
                synchronize_session=False
            )

            db.session.delete(user)
            db.session.commit()
        except Exception as e:
            db.session.rollback()
            # In lỗi thật ra log (journalctl -u smart-locker) để lần sau khỏi đoán
            print(f"[UserService] Lỗi xoá user {user_id}: {e!r}")
            return False, "Không thể xóa người dùng vì dữ liệu liên quan chưa được xử lý."

        return True, "Đã xóa người dùng."

    @staticmethod
    def create_user(data):
        if UserRepository.get_by_username(data["username"]):
            return False, "Username đã tồn tại"

        role = RoleRepository.get_by_name("USER")
        slot_id = data.get("slot_id")
        slot = None
        # Ô "Ngăn 1 (dùng chung)" trong form tạo user: tích thì cấp quyền ngay.
        use_shared = data.get("use_shared") in ("1", "on", True)

        if slot_id:
            try:
                slot_id = int(slot_id)
            except (TypeError, ValueError):
                return False, "Ngăn cá nhân không hợp lệ."

            slot = LockerSlotRepository.get_by_id(slot_id)

            if not slot or slot.mode != "USER" or slot.owner_id is not None:
                return False, "Ngăn cá nhân đã được cấp hoặc không tồn tại."

        if not use_shared and not slot:
            return False, "Chọn ít nhất một ngăn: ngăn 1 (dùng chung) hoặc một ngăn cá nhân."

        email = (data.get("email") or "").strip()
        if email and User.query.filter_by(email=email).first():
            return False, "Email này đã được dùng cho tài khoản khác."

        user = User(
            user_code=UserService.generate_user_code(),
            full_name=data["full_name"],
            username=data["username"],
            # Để trống thì lưu NULL: cột email là UNIQUE, lưu chuỗi rỗng thì người
            # thứ hai để trống email sẽ không tạo được.
            email=email or None,
            phone=data.get("phone") or None,
            role=role,
            can_use_shared=use_shared,
        )

        user.set_password(data["password"])

        try:
            db.session.add(user)
            db.session.flush()

            if slot:
                slot.owner_id = user.id
                slot.slot_status = "OCCUPIED"

            db.session.commit()
        except Exception:
            db.session.rollback()
            return False, "Không thể thêm người dùng."

        granted = []
        if use_shared:
            granted.append("ngăn 1 (dùng chung)")
        if slot:
            granted.append(f"ngăn {slot.slot_number} (cá nhân)")

        return True, (f"Thêm người dùng thành công, được dùng {', '.join(granted)}. "
                      f"Mã người dùng: {user.user_code}.")

    @staticmethod
    def get_user(user_id):
        return UserRepository.get_by_id(user_id)

    @staticmethod
    def update_shared_access(user_id, can_use_shared):

        user = UserRepository.get_by_id(user_id)

        if not user:
            return False, "Không tìm thấy người dùng."

        if user.role.role_name != "USER":
            return False, "Chỉ có thể cấp quyền ngăn chung cho người dùng."

        user.can_use_shared = can_use_shared
        db.session.commit()

        if can_use_shared:
            return True, f"Đã cấp quyền sử dụng ngăn 1 cho {user.full_name}."

        return True, f"Đã thu hồi quyền sử dụng ngăn 1 của {user.full_name}."
    
    
    @staticmethod
    def increase_failed_attempt(user):

        user.failed_attempts += 1
        user.last_failed_at = now_vn()

        db.session.commit()


    @staticmethod
    def reset_failed_attempt(user):

        user.failed_attempts = 0
        user.last_failed_at = None

        db.session.commit()

    @staticmethod
    def unlock_user(user_id):

        user = UserRepository.get_by_id(user_id)

        if not user:
            return False, "Không tìm thấy người dùng."

        if user.failed_attempts == 0:
            return False, "Tài khoản này không bị khóa."

        UserService.reset_failed_attempt(user)

        return True, f"Đã mở khóa tài khoản {user.username}."

    # ---------- Admin đặt lại mật khẩu cho user quên mật khẩu ----------

    @staticmethod
    def admin_reset_password(admin, user_id, admin_password, new_password,
                             confirm_password):
        """Admin đặt mật khẩu tạm mới cho user (mật khẩu cũ không xem được vì đã băm).

        Bắt admin nhập lại mật khẩu của chính mình: app chưa có chống CSRF, nên
        thiếu bước này thì một trang độc có thể khiến trình duyệt của admin đang
        đăng nhập tự gửi form và chiếm tài khoản user. Cũng chặn người khác dùng
        máy admin đang bỏ ngỏ. Trả (ok, message).
        """
        from app.enums.alert import AlertLevel
        from app.services.access_log_service import AccessLogService
        from app.services.alert_service import AlertService

        user = UserRepository.get_by_id(user_id)
        if not user:
            return False, "Không tìm thấy người dùng."

        if user.role.role_name != "USER":
            return False, ("Không đặt lại mật khẩu quản trị ở đây. "
                           "Admin tự đổi mật khẩu ở trang Tài khoản.")

        if not admin or not admin.check_password(admin_password or ""):
            return False, "Mật khẩu admin không đúng, chưa đặt lại mật khẩu."

        new_password = new_password or ""
        if not UserService._KIOSK_PIN_RE.fullmatch(new_password):
            return False, (f"Mật khẩu mới phải gồm ít nhất "
                           f"{UserService.KIOSK_PIN_MIN_LENGTH} chữ số (0-9), vì "
                           f"màn mở tủ chỉ có bàn phím số.")

        if new_password != (confirm_password or ""):
            return False, "Mật khẩu mới nhập lại không khớp."

        user.set_password(new_password)
        # Đặt lại xong thì mở khoá luôn, người dùng thường bị khoá vì quên mật khẩu
        user.failed_attempts = 0
        user.last_failed_at = None
        db.session.commit()

        # Không ghi mật khẩu vào nhật ký
        AccessLogService.write(
            user=user, slot=None, method="WEB", result="SUCCESS",
            message=f"Admin {admin.username} đặt lại mật khẩu")
        AlertService.create_alert(
            title=f"Đã đặt lại mật khẩu cho {user.username}",
            message=(f"Admin {admin.username} đặt lại mật khẩu cho {user.full_name}. "
                     f"Nếu không phải bạn làm, kiểm tra ngay tài khoản admin."),
            level=AlertLevel.INFO)

        return True, (f"Đã đặt lại mật khẩu cho {user.full_name} và mở khoá tài khoản. "
                      f"Báo mật khẩu tạm cho người dùng và nhắc họ tự đổi ở trang Tài khoản.")

    # ---------- Đổi mật khẩu (tự phục vụ, cần mật khẩu hiện tại) ----------

    @staticmethod
    def change_password(user, current_password, new_password, confirm_password):

        if not user.check_password(current_password or ""):
            return False, "Mật khẩu hiện tại không đúng."

        if not new_password or len(new_password) < 6:
            return False, "Mật khẩu mới phải có ít nhất 6 ký tự."

        if new_password != confirm_password:
            return False, "Mật khẩu mới nhập lại không khớp."

        if user.check_password(new_password):
            return False, "Mật khẩu mới phải khác mật khẩu hiện tại."

        user.set_password(new_password)
        db.session.commit()

        return True, "Đổi mật khẩu thành công."

    # ---------- Tự đăng ký tài khoản qua kiosk ----------

    @staticmethod
    def register_self(full_name, email, phone, username, password, confirm_password):

        full_name = (full_name or "").strip()
        email = (email or "").strip()
        phone = (phone or "").strip()
        username = (username or "").strip()
        password = password or ""

        if not full_name or not username or not password:
            return False, "Vui lòng nhập đầy đủ họ tên, tên đăng nhập và mật khẩu."

        if not UserService._KIOSK_PIN_RE.fullmatch(password):
            return False, (f"Mật khẩu phải gồm ít nhất "
                           f"{UserService.KIOSK_PIN_MIN_LENGTH} chữ số (0-9), "
                           f"vì màn mở tủ chỉ có bàn phím số.")

        if password != confirm_password:
            return False, "Mật khẩu nhập lại không khớp."

        if UserRepository.get_by_username(username):
            return False, "Tên đăng nhập đã tồn tại, vui lòng chọn tên khác."

        if email and User.query.filter_by(email=email).first():
            return False, "Email này đã được đăng ký."

        role = RoleRepository.get_by_name("USER")

        user = User(
            user_code=UserService.generate_user_code(),
            full_name=full_name,
            username=username,
            email=email or None,
            phone=phone or None,
            role=role,
            # Quyền ngăn chung do người dùng tự chọn ở bước cuối (chọn ngăn)
            can_use_shared=False
        )

        user.set_password(password)

        try:
            db.session.add(user)
            db.session.commit()
        except Exception:
            db.session.rollback()
            return False, "Không thể tạo tài khoản, vui lòng thử lại."

        # Trả về user object khi thành công — caller có thể redirect sang
        # bước tiếp (VD: quét khuôn mặt).
        return True, user

    @staticmethod
    def discard_kiosk_registration(user_id):
        """Huỷ tài khoản đăng ký dở ở kiosk: xoá ảnh khuôn mặt rồi xoá user.

        Dùng khi người dùng bấm "Nhập lại thông tin" ở bước khuôn mặt, hoặc
        bỏ ngang giữa chừng rồi quay về màn hình chính.
        """
        from app.services.ai_service import AIService

        user = UserRepository.get_by_id(user_id)
        if not user or user.role.role_name != "USER":
            return False

        try:
            AIService.delete_faces(user_id)   # xoá cả file ảnh, delete_user thì không
        except Exception as e:
            print(f"[UserService] Lỗi xoá ảnh khuôn mặt user {user_id}: {e!r}")

        ok, _ = UserService.delete_user(user_id)
        return ok

    @staticmethod
    def choose_kiosk_slots(user_id, use_shared, slot_id):
        """Bước cuối đăng ký ở kiosk: người dùng tự chọn ngăn.

        use_shared: có dùng ngăn 1 (dùng chung) không.
        slot_id:    ngăn cá nhân muốn nhận (None nếu không lấy). Ngăn đã có
                    chủ thì từ chối, kể cả khi trang hiển thị còn trống (hai
                    người đăng ký cùng lúc).
        Trả (success, message).
        """
        from app.enums.slot import SlotMode, SlotStatus

        user = UserRepository.get_by_id(user_id)
        if not user:
            return False, "Không tìm thấy người dùng."

        if not use_shared and not slot_id:
            return False, "Vui lòng chọn ít nhất một ngăn."

        slot = None
        if slot_id:
            slot = LockerSlotRepository.get_by_id(slot_id)
            if not slot or slot.mode != SlotMode.USER:
                return False, "Ngăn cá nhân không hợp lệ."
            if slot.owner_id is not None and slot.owner_id != user.id:
                return False, (f"Ngăn {slot.slot_number} vừa có người đăng ký. "
                               f"Vui lòng chọn ngăn khác.")

        try:
            user.can_use_shared = bool(use_shared)
            if slot:
                slot.owner_id = user.id
                slot.slot_status = SlotStatus.OCCUPIED
            db.session.commit()
        except Exception as e:
            db.session.rollback()
            print(f"[UserService] Lỗi gán ngăn cho user {user_id}: {e!r}")
            return False, "Không lưu được lựa chọn ngăn, vui lòng thử lại."

        return True, "Đã lưu lựa chọn ngăn."