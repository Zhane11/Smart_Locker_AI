"""Trang Cấu hình: khoá đã biết được kiểm giá trị, và có tác dụng thật trong code."""
import pytest

from tests.conftest import ADMIN_PIN


@pytest.fixture()
def admin(client):
    assert client.post("/auth/login", data={"username": "admin", "password": ADMIN_PIN}
                       ).status_code in (302, 303)
    yield client


@pytest.fixture()
def clean_configs(app):
    from app.services.system_config_service import KNOWN_CONFIGS, SystemConfigService
    from app.repositories.system_config_repository import SystemConfigRepository
    keys = [k for k in KNOWN_CONFIGS if k not in ("door_open_warn_seconds", "item_registration_enabled")]

    def wipe():
        with app.app_context():
            for k in keys:
                row = SystemConfigRepository.get_by_key(k)
                if row:
                    SystemConfigRepository.delete(row)
            SystemConfigService._clear_cache()
    wipe()
    yield
    wipe()


def test_validate_known_and_unknown_keys():
    from app.services.system_config_service import SystemConfigService as S
    assert S.validate("declare_timeout_seconds", "240") == (True, "240")
    assert S.validate("declare_timeout_seconds", 240) == (True, "240")
    assert S.validate("declare_timeout_seconds", "10")[0] is False
    assert S.validate("declare_timeout_seconds", "12.5")[0] is False
    assert S.validate("tray_conf", "0,4") == (True, "0.4")
    assert S.validate("tray_conf", "abc")[0] is False
    assert S.validate("item_registration_enabled", "2")[0] is False
    assert S.validate("camera_enabled", "FALSE") == (True, "false")
    assert S.validate("khoa_la", "gì cũng được") == (True, "gì cũng được")


def test_page_lists_known_keys_and_quick_add(admin, app, clean_configs):
    html = admin.get("/config/").get_data(as_text=True)
    assert "Các cấu hình hệ thống dùng được" in html
    assert "declare_timeout_seconds" in html and "tray_conf" in html
    r = admin.post("/config/add", data={"config_key": "tray_conf", "config_value": "0.4"},
                   follow_redirects=True)
    assert "Đã thêm cấu hình mới" in r.get_data(as_text=True)
    r = admin.post("/config/add", data={"config_key": "tray_conf", "config_value": "5"},
                   follow_redirects=True)
    assert "tray_conf phải từ 0.1 đến 0.9" in r.get_data(as_text=True)
    with app.app_context():
        from app.services.system_config_service import SystemConfigService
        assert SystemConfigService.get_value("tray_conf") == "0.4"
        # khoá đã biết, không truyền mô tả: tự điền mô tả
        from app.repositories.system_config_repository import SystemConfigRepository
        assert SystemConfigRepository.get_by_key("tray_conf").description


def test_values_take_effect(app, mock, clean_configs):
    from app.services.door_monitor_service import DoorMonitorService
    from app.services.system_config_service import SystemConfigService
    from app.services.tray_camera_service import TrayCameraService
    tray, door = TrayCameraService(), DoorMonitorService()
    with app.app_context():
        assert door._declare_timeout() == DoorMonitorService.DECLARE_TIMEOUT
        assert tray._min_foreign_area() == 5000
        base_conf = tray._conf()
        SystemConfigService.set_value("declare_timeout_seconds", "300")
        SystemConfigService.set_value("tray_foreign_min_area", "8000")
        SystemConfigService.set_value("tray_conf", "0.35")
        assert door._declare_timeout() == 300
        assert tray._min_foreign_area() == 8000
        assert tray._conf() == pytest.approx(0.35)
        # giá trị sai lọt vào DB (sửa tay): bỏ qua, dùng mặc định
        from app.repositories.system_config_repository import SystemConfigRepository
        row = SystemConfigRepository.get_by_key("tray_conf")
        row.config_value = "99"
        SystemConfigRepository.update()
        SystemConfigService._clear_cache()
        assert tray._conf() == pytest.approx(base_conf)
