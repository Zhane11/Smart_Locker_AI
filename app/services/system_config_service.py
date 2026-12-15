import time

from app.models import SystemConfig
from app.repositories.system_config_repository import SystemConfigRepository


# Các khoá mà code thật sự đọc. Khoá gõ thêm ngoài danh sách này được lưu nhưng không có tác dụng.
# kind: int / float (có min, max), flag01 ("1" bật, "0" tắt), truefalse ("true"/"false").
KNOWN_CONFIGS = {
    "door_open_warn_seconds": {
        "kind": "int", "default": 60, "min": 10, "max": 3600, "unit": "giây",
        "desc": "Cửa ngăn mở quá số giây này mà chưa đóng thì tạo cảnh báo quên đóng cửa.",
        "applies": "Sau tối đa 30 giây.",
    },
    "declare_timeout_seconds": {
        "kind": "int", "default": 180, "min": 60, "max": 900, "unit": "giây",
        "desc": "Đóng cửa ngăn chung xong, người mở có ngần này giây để khai báo lấy/bỏ đồ. "
                "Quá hạn thì ghi nhật ký không khai báo và người sau được mở ngăn chung.",
        "applies": "Ngay (khoảng 5 giây).",
    },
    "open_light_seconds": {
        "kind": "int", "default": 30, "min": 0, "max": 60, "unit": "giây",
        "desc": "Mở ngăn chung thì đèn khay sáng ngần này giây (0 = không bật). "
                "ESP32 tự tắt đèn sau 60 giây nên tối đa 60.",
        "applies": "Lần mở ngăn 1 kế tiếp.",
    },
    "tray_conf": {
        "kind": "float", "default": 0.5, "min": 0.1, "max": 0.9, "unit": "",
        "desc": "Ngưỡng tin cậy của YOLO khi đếm đồ ngăn chung. Thấp thì ít bỏ sót nhưng dễ đếm dư, "
                "cao thì ngược lại. Không đặt thì dùng ngưỡng laptop chọn kèm model đã train (nếu có), "
                "không có thì 0,5. Đặt khoá này là ghi đè cả ngưỡng của model đã train.",
        "applies": "Lần chụp khay kế tiếp.",
    },
    "tray_foreign_min_area": {
        "kind": "int", "default": 5000, "min": 1000, "max": 50000, "unit": "điểm ảnh",
        "desc": "Vùng khác nền nhỏ hơn ngần này (trên ảnh 800×600) thì không báo vật lạ. "
                "Nhỏ thì bắt được vật nhỏ nhưng dễ báo oan vì bóng, mép món.",
        "applies": "Lần chụp khay kế tiếp.",
    },
    "item_registration_enabled": {
        "kind": "flag01", "default": "0",
        "desc": "Bật (1) / tắt (0) tính năng đăng ký vật mới cho ngăn chung.",
        "applies": "Ngay.",
    },
    "tray_verify_enabled": {
        "kind": "flag01", "default": "0",
        "desc": "Bật (1) / tắt (0) lớp xác minh món mẫu: hộp YOLO là món cùng loại khác hãng "
                "(bút, sổ, hộp kẹp, hộp ghim khác) thì không đếm và báo vật lạ.",
        "applies": "Lần chụp khay kế tiếp.",
    },
    "camera_enabled": {
        "kind": "truefalse", "default": "true",
        "desc": "true / false: chạy camera nhận diện khuôn mặt nền trên Pi.",
        "applies": "Chỉ khi khởi động lại service.",
    },
}


class SystemConfigService:

    CACHE_SECONDS = 5
    _cache = {}  # key -> (lúc đọc, giá trị đã kiểm hoặc None)

    @staticmethod
    def get_all():
        return SystemConfigRepository.get_all()

    @staticmethod
    def get_value(key, default=None):
        config = SystemConfigRepository.get_by_key(key)
        if config:
            return config.config_value
        return default

    @staticmethod
    def known():
        return KNOWN_CONFIGS

    @staticmethod
    def validate(key, value):
        """(True, giá trị chuẩn hoá) hoặc (False, lời báo lỗi). Khoá lạ thì nhận nguyên giá trị."""
        spec = KNOWN_CONFIGS.get(key)
        value = ("" if value is None else str(value)).strip()
        if spec is None:
            return True, value
        kind = spec["kind"]
        if kind == "flag01":
            if value not in ("0", "1"):
                return False, f"{key} chỉ nhận 1 (bật) hoặc 0 (tắt)."
            return True, value
        if kind == "truefalse":
            if value.lower() not in ("true", "false"):
                return False, f"{key} chỉ nhận true hoặc false."
            return True, value.lower()
        try:
            num = float(value.replace(",", "."))
        except ValueError:
            return False, f"{key} phải là số."
        if kind == "int":
            if num != int(num):
                return False, f"{key} phải là số nguyên."
            num = int(num)
        if not spec["min"] <= num <= spec["max"]:
            unit = f" {spec['unit']}" if spec.get("unit") else ""
            return False, f"{key} phải từ {spec['min']} đến {spec['max']}{unit}."
        return True, str(num)

    @classmethod
    def number(cls, key, fallback):
        """Giá trị số của khoá đã biết nếu có trong DB và hợp lệ, ngược lại `fallback`.
        Không bao giờ ném lỗi (gọi được từ luồng nền); đọc DB tối đa mỗi CACHE_SECONDS giây."""
        now = time.monotonic()
        hit = cls._cache.get(key)
        if hit is None or now - hit[0] >= cls.CACHE_SECONDS:
            value = None
            try:
                raw = cls.get_value(key)
                if raw is not None:
                    ok, norm = cls.validate(key, raw)
                    if ok:
                        value = float(norm) if KNOWN_CONFIGS[key]["kind"] == "float" else int(norm)
            except Exception:
                value = None   # không có app context, DB lỗi...: dùng giá trị mặc định
            hit = (now, value)
            cls._cache[key] = hit
        return fallback if hit[1] is None else hit[1]

    @classmethod
    def _clear_cache(cls):
        cls._cache.clear()

    @classmethod
    def set_value(cls, key, value, description=None):
        ok, norm = cls.validate(key, value)
        if not ok:
            return False, norm
        cls._clear_cache()
        config = SystemConfigRepository.get_by_key(key)
        if config:
            config.config_value = norm
            if description is not None:
                config.description = description
            SystemConfigRepository.update()
            return True, "Đã cập nhật cấu hình."

        spec = KNOWN_CONFIGS.get(key)
        config = SystemConfig(
            config_key=key,
            config_value=norm,
            description=description if description is not None else (spec["desc"] if spec else None)
        )
        SystemConfigRepository.create(config)
        return True, "Đã thêm cấu hình mới."

    @classmethod
    def delete_config(cls, config_id):
        config = SystemConfigRepository.get_by_id(config_id)
        if not config:
            return False, "Không tìm thấy cấu hình."
        cls._clear_cache()
        SystemConfigRepository.delete(config)
        return True, "Đã xóa cấu hình."

    @classmethod
    def update_config(cls, config_id, value, description=None):
        config = SystemConfigRepository.get_by_id(config_id)
        if not config:
            return False, "Không tìm thấy cấu hình."
        ok, norm = cls.validate(config.config_key, value)
        if not ok:
            return False, norm
        cls._clear_cache()
        config.config_value = norm
        if description is not None:
            config.description = description
        SystemConfigRepository.update()
        return True, "Đã cập nhật cấu hình."
