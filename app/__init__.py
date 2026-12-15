import os

from flask import Flask
from app.extensions import (
    db,
    migrate,
    bcrypt,
    login_manager,
    csrf
)
from app.config import Config

from app.routes.main import main
from app.models.role import Role
from app.models.user import User
from app import models
from app.routes.auth import auth
from app.routes.user import user
from app.routes.locker import locker
from app.routes.kiosk import kiosk
from app.routes.access_log import access_log
from app.routes.account import account
from app.routes.inventory import inventory
from app.routes.alert import alert as alert_bp
from app.routes.system_config import system_config
from app.routes.system_status import system_status
from app.routes.item_registration import item_registration


# Worker toàn cục — khởi tạo 1 lần
_recognition_worker = None
_tray_camera_service = None


def get_recognition_worker():
    return _recognition_worker


def get_tray_camera_service():
    return _tray_camera_service


def create_app():

    app = Flask(__name__)

    app.config.from_object(Config)
    db.init_app(app)
    migrate.init_app(app, db)

    bcrypt.init_app(app)
    login_manager.init_app(app)
    login_manager.login_view = "auth.login"

    # Token sống theo phiên, không hết hạn sau 1 giờ như mặc định: trang kiosk có
    # thể để mở lâu rồi mới có người bấm.
    app.config.setdefault("WTF_CSRF_TIME_LIMIT", None)
    csrf.init_app(app)
    _register_csrf_error(app)

    # Đếm số lần ghi DB để trang quản trị tự cập nhật (xem LiveUpdateService)
    from app.services.live_update_service import LiveUpdateService
    LiveUpdateService.install()
    app.register_blueprint(main)
    app.register_blueprint(auth)
    app.register_blueprint(user)
    app.register_blueprint(locker)
    app.register_blueprint(kiosk)
    app.register_blueprint(access_log)
    app.register_blueprint(account)
    app.register_blueprint(inventory)
    app.register_blueprint(alert_bp)
    app.register_blueprint(system_config)
    app.register_blueprint(system_status)
    app.register_blueprint(item_registration)

    @login_manager.user_loader
    def load_user(user_id):
        return User.query.get(int(user_id))

    # Khởi động Camera + Recognition Worker
    # Cần tránh chạy 2 lần khi Flask debug reloader tạo parent + child process.
    # - Debug mode: chỉ chạy trong child (WERKZEUG_RUN_MAIN=true).
    # - Prod mode: luôn chạy (không có reloader).
    debug_mode = os.environ.get("FLASK_DEBUG") in ("1", "true", "True")
    is_reloader_child = os.environ.get("WERKZEUG_RUN_MAIN") == "true"
    if not debug_mode or is_reloader_child:
        _start_workers(app)

    return app


def _register_csrf_error(app):
    """Token CSRF sai hoặc thiếu: báo tiếng Việt thay vì trang lỗi 400 trần."""
    from urllib.parse import urlparse

    from flask import flash, jsonify, redirect, request, url_for
    from flask_wtf.csrf import CSRFError

    message = "Phiên làm việc đã hết hạn hoặc yêu cầu không hợp lệ. Vui lòng thử lại."

    @app.errorhandler(CSRFError)
    def handle_csrf_error(_error):
        # Request do JS gửi (fetch) thì trả JSON để trang tự hiện lỗi
        if request.is_json or "application/json" in request.headers.get("Accept", ""):
            return jsonify(ok=False, message=message), 400
        if request.headers.get("X-CSRFToken") is not None or                 request.headers.get("Sec-Fetch-Mode") == "cors":
            return jsonify(ok=False, message=message), 400

        flash(message, "danger")
        if request.path.startswith("/kiosk"):
            return redirect(url_for("kiosk.home"))
        ref = request.referrer
        if ref and urlparse(ref).netloc == request.host:
            return redirect(ref)
        return redirect(url_for("main.home"))


def _is_raspberry_pi():
    """Phát hiện đang chạy trên Raspberry Pi hay không."""
    import platform
    if platform.system() != "Linux":
        return False
    try:
        with open("/proc/device-tree/model", "r") as f:
            return "raspberry pi" in f.read().lower()
    except FileNotFoundError:
        return False


def _start_workers(app):
    """Khởi động các background worker (camera recognition + ESP32 serial).

    Camera và ESP32 khởi động độc lập nhau — tắt worker này không ảnh hưởng
    worker kia. Đăng ký atexit ở cuối để dừng cả hai clean khi process thoát.
    """
    _start_recognition_worker(app)
    # Thứ tự: ESP32 trước, rồi bộ giám sát cửa (nghe sự kiện ESP32), rồi camera
    # khay (nghe sự kiện "cửa đã đóng hẳn" của bộ giám sát cửa).
    if _start_esp32_service():
        _start_door_monitor(app)
    _start_tray_camera_service(app)
    _start_train_watcher(app)
    import atexit
    atexit.register(_stop_workers)


def _start_recognition_worker(app):
    """
    Khởi động camera + recognition worker.

    Chiến lược:
      - Windows/Mac (dev): KHÔNG tự động chạy — vì browser cần camera cho
        đăng ký khuôn mặt (Windows chỉ cho 1 process dùng webcam). Muốn test
        kiosk mode trên dev thì set ENABLE_CAMERA_WORKER=1.
      - Raspberry Pi (production): tự động chạy — kiosk always-on như thiết kế.
      - Override thủ công qua env:
          ENABLE_CAMERA_WORKER=1  → bật (dùng khi test kiosk trên PC)
          DISABLE_CAMERA_WORKER=1 → tắt (dùng khi cần đăng ký trên Pi)
    """
    global _recognition_worker

    if os.environ.get("DISABLE_CAMERA_WORKER") == "1":
        print("[App] DISABLE_CAMERA_WORKER=1 → bỏ qua CameraService.")
        return
    force_enable = os.environ.get("ENABLE_CAMERA_WORKER") == "1"

    is_pi = _is_raspberry_pi()
    if not is_pi and not force_enable:
        print("[App] Đang chạy trên PC (dev). Bỏ qua CameraService — "
              "browser sẽ dùng camera cho đăng ký. "
              "Muốn test kiosk trên PC: set ENABLE_CAMERA_WORKER=1.")
        return

    with app.app_context():
        from app.services.system_config_service import SystemConfigService
        camera_enabled = SystemConfigService.get_value("camera_enabled", "true")

    if camera_enabled.lower() != "true":
        print("[App] Camera bị tắt trong cấu hình. Bỏ qua khởi động worker.")
        return

    try:
        from app.services.recognition_worker import RecognitionWorker
        _recognition_worker = RecognitionWorker(app=app)
        _recognition_worker.start()
    except Exception as e:
        print(f"[App] Không thể khởi động camera/worker: {e}")
        print("[App] App vẫn chạy bình thường, chỉ không có nhận diện khuôn mặt tự động.")


def _start_esp32_service():
    """Khởi động ESP32Service (cổng serial thật; chưa cắm thì báo offline)."""
    if os.environ.get("DISABLE_ESP32") == "1":
        print("[App] DISABLE_ESP32=1 → bỏ qua ESP32Service.")
        return False
    try:
        from app.services.esp32_service import ESP32Service
        ESP32Service().start()
        return True
    except Exception as e:
        print(f"[App] Không khởi động được ESP32Service: {e}")
        print("[App] App vẫn chạy, các thao tác mở tủ sẽ báo offline.")
        return False


def _start_door_monitor(app):
    """Theo dõi cửa: ghi nhật ký, cảnh báo quên đóng cửa / mở trái phép."""
    try:
        from app.services.door_monitor_service import DoorMonitorService
        DoorMonitorService().start(app)
    except Exception as e:
        print(f"[App] Không khởi động được DoorMonitorService: {e}")


def _start_tray_camera_service(app):
    """Đăng ký xử lý sự kiện đóng cửa ngăn 1 trên Pi."""
    global _tray_camera_service

    if os.environ.get("DISABLE_TRAY_CAMERA") == "1":
        print("[App] DISABLE_TRAY_CAMERA=1 → bỏ qua TrayCameraService.")
        return
    # Trên PC không có camera khay: chỉ chạy khi bật tay (ENABLE_TRAY_CAMERA=1,
    # cắm ESP32-S3 vào PC).
    if not _is_raspberry_pi() and os.environ.get("ENABLE_TRAY_CAMERA") != "1":
        return
    try:
        from app.services.tray_camera_service import TrayCameraService
        _tray_camera_service = TrayCameraService()
        _tray_camera_service.start(app)
    except Exception as e:
        print(f"[App] Không khởi động được TrayCameraService: {e}")


def _start_train_watcher(app):
    """Luồng nhẹ hỏi trạng thái train của laptop mỗi 10 s (chỉ đọc vài file JSON nhỏ) để tạo cảnh báo
    khi train xong / không đạt / mất liên lạc với laptop. Tính năng đăng ký vật tắt thì không làm gì."""
    if os.environ.get("DISABLE_TRAIN_WATCHER") == "1" or app.config.get("TESTING"):
        return
    import threading
    import time

    def loop():
        from app.services.registered_item_service import RegisteredItemService
        while True:
            time.sleep(10)
            try:
                with app.app_context():
                    if RegisteredItemService.enabled():
                        RegisteredItemService.check_train_events()
            except Exception as exc:
                print(f"[App] Theo dõi train lỗi: {exc!r}")

    threading.Thread(target=loop, name="train-watcher", daemon=True).start()


def _stop_workers():
    """Dừng worker khi process thoát."""
    global _recognition_worker, _tray_camera_service
    if _recognition_worker:
        try:
            _recognition_worker.stop()
        except Exception:
            pass
        _recognition_worker = None
    if _tray_camera_service:
        try:
            _tray_camera_service.stop()
        except Exception:
            pass
        _tray_camera_service = None
    try:
        from app.services.door_monitor_service import DoorMonitorService
        DoorMonitorService().stop()
    except Exception:
        pass
    try:
        from app.services.esp32_service import ESP32Service
        ESP32Service().stop()
    except Exception:
        pass
