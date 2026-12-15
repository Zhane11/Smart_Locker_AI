from app.models import AccessLog
from app.repositories.access_log_repository import AccessLogRepository


class AccessLogService:

    # Cột message là String(255)
    MESSAGE_MAX = 255

    @staticmethod
    def write(
        user,
        slot,
        method,
        result,
        message
    ):
        """Ghi 1 dòng nhật ký mở tủ.

        user và slot đều có thể là None: ví dụ nhập sai mật khẩu ngăn dùng
        chung (không biết là ai) hay mặt lạ ở ngăn cá nhân (chưa biết ngăn nào).
        """

        message = message or ""

        # CHECK ở DB chỉ nhận tập giá trị đã biết. Ghi nhật ký không được làm hỏng
        # luồng mở tủ, nên giá trị lạ bị đưa về SYSTEM/FAILED và giữ giá trị gốc
        # trong message để còn truy được.
        if method not in AccessLog.METHODS:
            message = f"[{method}] {message}"
            method = "SYSTEM"
        if result not in AccessLog.RESULTS:
            message = f"[{result}] {message}"
            result = "FAILED"

        log = AccessLog(

            user_id=user.id if user else None,

            slot_id=slot.id if slot else None,

            method=method,

            result=result,

            message=message[:AccessLogService.MESSAGE_MAX]

        )

        AccessLogRepository.create(log)

    @staticmethod
    def get_logs(limit=500, result=None, method=None):

        return AccessLogRepository.get_recent(
            limit=limit, result=result, method=method
        )

    @staticmethod
    def get_logs_for_user(user_id):

        return AccessLogRepository.get_by_user(user_id)
