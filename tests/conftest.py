"""Môi trường test: SQLite tạm + ESP32 giả lập, không cần phần cứng hay MySQL.

Chạy từ gốc repo:   python -m pytest tests -q
"""

import os
import sys
import tempfile
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_TMP = tempfile.mkdtemp(prefix="smart_locker_test_")

# Phải đặt trước khi import app (Config đọc env lúc import)
os.environ.update({
    "SECRET_KEY": "test-secret",
    "DISABLE_CAMERA_WORKER": "1",
    "DISABLE_TRAIN_WATCHER": "1",
    "ENABLE_TRAY_CAMERA": "1",       # PC không phải Pi, bật tay để chạy luồng khay
    "FLASK_DEBUG": "0",
})

# Ảnh mà camera khay giả trả về. Test nào cần ảnh khác thì đổi thuộc tính này.
_DEFAULT_TRAY_JPEG = []


class FakeTrayCam:
    """Thay TrayCamClient (ESP32-S3 qua USB) bằng ảnh có sẵn. Chỉ dùng khi test."""

    jpeg = b""

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def capture(self, retries=1):
        return FakeTrayCam.jpeg

    # Luồng xem trực tiếp giả: mỗi khung cách nhau 30 ms
    streaming = False
    stream_starts = 0

    def start_stream(self):
        FakeTrayCam.stream_starts += 1
        self.streaming = True

    def read_frame(self, timeout=3.0):
        time.sleep(0.03)
        return FakeTrayCam.jpeg

    def stop_stream(self):
        self.streaming = False

    def close(self):
        self.streaming = False

USER_PIN = "246810"
# Mã người dùng (users.user_code) để mở ngăn chung bằng mật khẩu; điền khi tạo DB test.
USER_CODES = {}
ADMIN_PIN = "123456"


def wait_for(predicate, timeout=6.0, step=0.05):
    """Chờ predicate() trả giá trị đúng. Trả giá trị đó, hoặc None nếu hết giờ."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(step)
    return None


@pytest.fixture(scope="session")
def app():
    import cv2
    import numpy as np

    # Ảnh giả cho camera khay (không có camera USB khi test)
    ok, buf = cv2.imencode(".jpg", np.full((1200, 1600, 3), 128, np.uint8))
    FakeTrayCam.jpeg = buf.tobytes()
    _DEFAULT_TRAY_JPEG.append(FakeTrayCam.jpeg)
    from unittest import mock as _mock
    patches = [
        _mock.patch("app.services.tray_camera_service.TrayCamClient", FakeTrayCam),
        _mock.patch("app.services.tray_camera_service.find_port",
                    lambda: "camera khay giả (test)"),
    ]
    for p in patches:
        p.start()
    os.environ["TRAY_MODEL_PATH"] = os.path.join(_TMP, "khong_co_model.onnx")

    # ESP32 giả thay cho cổng serial
    from app.services.esp32_service import ESP32Service
    from tests.mock_esp32 import MockBackend
    ESP32Service.backend_factory = staticmethod(lambda: MockBackend(auto_close_s=0.0))

    from app.config import Config
    Config.SQLALCHEMY_DATABASE_URI = "sqlite:///" + os.path.join(_TMP, "test.db")

    from app.services.door_monitor_service import DoorMonitorService
    from app.services.tray_camera_service import TrayCameraService
    # Rút ngắn các khoảng chờ để test chạy nhanh
    DoorMonitorService.CLOSE_SETTLE = 0.3
    DoorMonitorService.OPEN_GRACE = 1.2
    DoorMonitorService.ACK_TIMEOUT = 1.0
    TrayCameraService.LIGHT_SETTLE = 0.1

    from app import create_app
    from app.extensions import db

    flask_app = create_app()
    flask_app.config["WTF_CSRF_ENABLED"] = False   # form đăng nhập admin
    flask_app.instance_path = os.path.join(_TMP, "instance")
    os.makedirs(flask_app.instance_path, exist_ok=True)

    with flask_app.app_context():
        db.create_all()
        from seeds.role_seed import seed_roles
        from seeds.user_seed import seed_admin
        from seeds.locker_seed import seed_locker
        from seeds.catalog_seed import seed_catalog
        seed_roles()
        os.environ["SEED_ADMIN_PASSWORD"] = ADMIN_PIN
        seed_admin()
        seed_locker()
        seed_catalog()

        from app.models import LockerSlot, Role, User
        user = User(username="an", full_name="Nguyễn Văn An",
                    role=Role.query.filter_by(role_name="USER").first(),
                    can_use_shared=True)
        user.set_password(USER_PIN)
        db.session.add(user)
        db.session.flush()
        USER_CODES["an"] = user.user_code
        slot2 = LockerSlot.query.filter_by(slot_number=2).first()
        slot2.owner_id = user.id
        slot2.slot_status = "OCCUPIED"
        db.session.commit()

    assert wait_for(lambda: ESP32Service().is_online()), "ESP32 giả lập không lên"
    yield flask_app
    for p in patches:
        p.stop()
    ESP32Service.backend_factory = None


@pytest.fixture()
def mock(app):
    """Backend giả lập, đưa về trạng thái ban đầu trước mỗi test."""
    from app.services.door_monitor_service import DoorMonitorService
    from app.services.esp32_service import ESP32Service

    backend = ESP32Service().backend
    backend.silent = False
    backend.auto_open = True
    backend._down_until = 0.0
    FakeTrayCam.jpeg = _DEFAULT_TRAY_JPEG[0]
    for slot in (1, 2, 3):
        backend.simulate_door(slot, False)
    assert wait_for(lambda: ESP32Service().is_online())
    assert wait_for(
        lambda: not any(ESP32Service().get_door_states().values())
        and not DoorMonitorService()._tracks)
    # Phiên ngăn chung của test trước có thể còn chờ khai báo (luật lần lượt
    # sẽ chặn test sau). Mỗi test bắt đầu với ngăn chung rảnh.
    with DoorMonitorService()._lock:
        DoorMonitorService()._shared = None
    # Giãn cách cảnh báo (vật lạ 120 s...) của test trước không được nuốt cảnh báo của test sau.
    from app.services.alert_service import AlertService
    with AlertService._lock:
        AlertService._last_by_key.clear()
    return backend


@pytest.fixture()
def client(app):
    return app.test_client()
