from flask_login import login_user, logout_user

from app.models.base import VN_TZ, now_vn
from app.repositories.user_repository import UserRepository
from app.repositories.locker_slot_repository import LockerSlotRepository
from app.services.ai_service import AIService
from app.services.user_service import UserService
from app.services.access_log_service import AccessLogService
from app.services.audit_service import AuditService
from app.enums.slot import SlotMode


class AuthService:

    MAX_FAILED_ATTEMPTS = 3

    # Admin không bị khoá hẳn (tránh tự khoá mất quyền quản trị), nhưng sai đủ
    # MAX_FAILED_ATTEMPTS lần thì phải chờ chừng này giây mới được thử tiếp.
    # Trước đây admin được thử vô hạn, nên mật khẩu admin dò được qua web/kiosk.
    ADMIN_LOCK_SECONDS = 300

    # Không nói rõ sai tên hay sai mật khẩu, để không dò được tên đăng nhập.
    GENERIC_LOGIN_ERROR = "Sai tên đăng nhập hoặc mật khẩu."
    SHARED_WRONG_MESSAGE = "Sai mã người dùng hoặc mật khẩu."
    SHARED_NO_ACCESS_MESSAGE = "Tài khoản này chưa được cấp quyền dùng ngăn dùng chung."

    # Ngưỡng confidence cho phép mở khóa (cosine similarity từ MobileFaceNet).
    # 0.52 tương ứng TAR@FAR=0.1% trên LFW — đủ tin cậy cho smart locker.
    MIN_FACE_CONFIDENCE = 0.52


    @staticmethod
    def login(username, password, remember=False):
        """Đăng nhập web. Trả (ok, message). Mọi lần thất bại đều ghi nhật ký."""

        username = (username or "").strip()
        user = UserRepository.get_by_username(username)

        if not user or not user.is_active:
            AccessLogService.write(
                user=user, slot=None, method="WEB", result="FAILED",
                message=f"Đăng nhập web thất bại: không có tài khoản hoạt động "
                        f"'{username[:50]}'")
            return False, AuthService.GENERIC_LOGIN_ERROR

        ok_user, locked = AuthService._try_password(user, password, method="WEB")

        if locked:
            return False, AuthService.locked_message(user)
        if not ok_user:
            return False, AuthService.GENERIC_LOGIN_ERROR

        login_user(user, remember=remember)
        AccessLogService.write(user=user, slot=None, method="WEB",
                               result="SUCCESS", message="Đăng nhập web")

        return True, "Đăng nhập thành công."

    @staticmethod
    def logout():
        logout_user()

    @staticmethod
    def home_redirect(user):

        from flask import url_for

        if user.role.role_name == "ADMIN":
            return url_for("main.home")

        return url_for("account.index")



    @staticmethod
    def _is_admin(user):
        """Admin miễn cơ chế khóa/track failed_attempts."""
        return user and user.role and user.role.role_name == "ADMIN"

    @staticmethod
    def is_locked(user):
        """User thường: khoá hẳn khi sai đủ MAX lần (admin mở khoá).
        Admin: chỉ khoá tạm ADMIN_LOCK_SECONDS kể từ lần sai gần nhất."""
        if not user or user.failed_attempts < AuthService.MAX_FAILED_ATTEMPTS:
            return False
        if not AuthService._is_admin(user):
            return True
        last = user.last_failed_at
        if last is None:
            return False
        if last.tzinfo is None:
            last = last.replace(tzinfo=VN_TZ)
        return (now_vn() - last).total_seconds() < AuthService.ADMIN_LOCK_SECONDS

    @staticmethod
    def locked_message(user):
        if AuthService._is_admin(user):
            return (f"Nhập sai quá {AuthService.MAX_FAILED_ATTEMPTS} lần. Vui lòng "
                    f"thử lại sau {AuthService.ADMIN_LOCK_SECONDS // 60} phút.")
        return (f"Tài khoản đã bị khóa do nhập sai quá "
                f"{AuthService.MAX_FAILED_ATTEMPTS} lần. Vui lòng liên hệ admin "
                f"để được mở khóa.")

    # Trả về (user, locked): user=None nếu sai/khóa, locked=True nếu tài
    # khoản đang/vừa bị khóa do đủ số lần sai cho phép. Mọi lần thất bại ghi
    # access_logs (method PASSWORD ở kiosk, WEB khi đăng nhập web).
    @staticmethod
    def _try_password(user, password, slot=None, method="PASSWORD"):

        is_admin = AuthService._is_admin(user)

        if AuthService.is_locked(user):
            AccessLogService.write(
                user=user, slot=slot, method=method, result="FAILED",
                message=("Admin đang bị tạm khoá do nhập sai nhiều lần" if is_admin
                         else "Tài khoản đang bị khóa do nhập sai quá số lần cho phép"))
            return None, True

        if not user.check_password(password or ""):

            UserService.increase_failed_attempt(user)
            if user.failed_attempts == AuthService.MAX_FAILED_ATTEMPTS:
                AuditService.account_locked(
                    user, "mật khẩu",
                    temporary_minutes=(AuthService.ADMIN_LOCK_SECONDS // 60
                                       if is_admin else None))

            AccessLogService.write(
                user=user, slot=slot, method=method, result="FAILED",
                message=(f"Sai mật khẩu (lần {user.failed_attempts}/"
                         f"{AuthService.MAX_FAILED_ATTEMPTS})"))

            return None, AuthService.is_locked(user)

        if user.failed_attempts or user.last_failed_at:
            UserService.reset_failed_attempt(user)

        return user, False



    @staticmethod
    def verify_user_password(user, password, slot=None):
        """Kiểm mật khẩu của một người đã biết trước (xác thực lại để khai báo
        ngăn chung). Sai cũng tính vào số lần sai như mọi chỗ khác.
        Trả (user, locked)."""
        if user is None or not user.is_active:
            return None, False
        return AuthService._try_password(user, password, slot=slot)

    @staticmethod
    def verify_personal_password(slot_id, password):

        slot = LockerSlotRepository.get_by_id(slot_id)

        if (
            not slot
            or slot.mode != SlotMode.USER
            or not slot.owner
            or slot.owner.role.role_name != "USER"
        ):
            return None, False

        return AuthService._try_password(slot.owner, password, slot=slot)

    # Ngăn dùng chung: người dùng gõ MÃ NGƯỜI DÙNG (users.user_code, số ngẫu nhiên
    # 6 chữ số, không bí mật)
    # rồi mới gõ PIN. Trước đây chỉ gõ PIN và hệ thống quét mọi tài khoản tìm
    # người khớp, nên: hai người trùng PIN thì mở nhầm tên; và vì không biết ai
    # đang gõ nên không khoá được ai, dò PIN vô hạn. Kiểm trùng PIN lúc đăng ký
    # cũng không được, vì báo "PIN đã có người dùng" là lộ PIN của người khác.
    # Biết trước là ai thì PIN chỉ so với đúng một tài khoản, trùng PIN vô hại,
    # và khoá sau MAX lần sai áp dụng theo từng người.
    @staticmethod
    def verify_shared_password(user_code, password):
        """Trả (user, status, message). status: ok / wrong / locked / no_access."""

        slot = LockerSlotRepository.get_by_slot_number(1)
        code = str(user_code or "").strip()
        user = (UserRepository.get_by_user_code(code)
                if code.isdigit() and len(code) <= 10 else None)

        if not user or not user.is_active:
            AccessLogService.write(
                user=None, slot=slot, method="PASSWORD", result="FAILED",
                message=f"Ngăn chung: mã người dùng không hợp lệ ({code[:12] or 'trống'})")
            AuditService.check_password_brute_force(slot)
            return None, "wrong", AuthService.SHARED_WRONG_MESSAGE

        ok_user, locked = AuthService._try_password(user, password, slot=slot)

        if not ok_user:
            AuditService.check_password_brute_force(slot)
            if locked:
                return None, "locked", AuthService.locked_message(user)
            return None, "wrong", AuthService.SHARED_WRONG_MESSAGE

        # Kiểm quyền SAU khi đúng PIN, để người không biết PIN không dò được
        # tài khoản nào có quyền ngăn chung.
        if not (AuthService._is_admin(user) or user.can_use_shared):
            AccessLogService.write(
                user=user, slot=slot, method="PASSWORD", result="FAILED",
                message=f"{user.full_name} không có quyền dùng ngăn dùng chung")
            return None, "no_access", AuthService.SHARED_NO_ACCESS_MESSAGE

        return user, "ok", None



    @staticmethod
    def verify_face(user_id, confidence, require_shared_access=False,
                    live_prob=None, slot=None):
        """Xác nhận mở tủ bằng khuôn mặt. Trả (user, locked).

        Mọi kết quả đều được ghi: face_recognition_logs (nguồn KIOSK) và,
        khi thất bại, access_logs để admin thấy trong Lịch sử truy cập.
        slot là ngăn đang định mở (None nếu chưa biết).
        """

        user = UserRepository.get_by_id(user_id) if user_id else None
        is_admin = AuthService._is_admin(user)

        def fail(note, recognized=False):
            AuditService.log_face(user.id if user else None, confidence,
                                  recognized, live_prob=live_prob, note=note)
            AccessLogService.write(user=user, slot=slot, method="FACE",
                                   result="FAILED", message=note)

        if not user:
            fail("Phiên nhận diện không hợp lệ hoặc đã hết hạn")
            return None, False

        # Admin miễn cơ chế khóa
        if not is_admin and user.failed_attempts >= AuthService.MAX_FAILED_ATTEMPTS:
            fail(f"Nhận ra {user.full_name} nhưng tài khoản đang bị khoá")
            return None, True

        # Admin bypass require_shared_access (được mở mọi ngăn).
        # Không có quyền KHÔNG phải xác thực sai, nên không tăng số lần sai.
        shared_ok = (
            not require_shared_access
            or is_admin
            or (user.role.role_name == "USER" and user.can_use_shared)
        )
        if not shared_ok:
            fail(f"{user.full_name} không có quyền dùng ngăn dùng chung",
                 recognized=True)
            return None, False

        if confidence is None or confidence < AuthService.MIN_FACE_CONFIDENCE:
            if not is_admin:
                UserService.increase_failed_attempt(user)
                if user.failed_attempts == AuthService.MAX_FAILED_ATTEMPTS:
                    AuditService.account_locked(user, "khuôn mặt")
            fail(f"Độ tương đồng {confidence} thấp hơn ngưỡng "
                 f"{AuthService.MIN_FACE_CONFIDENCE}")
            locked = (not is_admin) and (
                user.failed_attempts >= AuthService.MAX_FAILED_ATTEMPTS)
            return None, locked

        AuditService.log_face(user.id, confidence, True, live_prob=live_prob)

        if not is_admin:
            UserService.reset_failed_attempt(user)

        return user, False
