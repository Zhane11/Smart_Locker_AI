"""Lớp xác minh món mẫu cho ngăn chung (15/12/2026): mặc định tắt; bật thì hộp YOLO không qua xác minh
(món khác hãng) không được đếm; lỗi thì giữ nguyên số đếm YOLO; nút bật/tắt ở trang Cấu hình."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from tests.conftest import ADMIN_PIN, USER_CODES, USER_PIN, FakeTrayCam, wait_for
from tests.test_door_flow import _wait_phase

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "app" / "static" / "models" / "tray_obb.onnx"
SAMPLE = ROOT / "tests" / "data" / "tray_sample_5_items.jpg"
ALL5 = {"but_bi": 1, "so_tay": 1, "bang_keo": 1, "kep_giay": 1, "hop_ghim": 1}


@pytest.fixture()
def verify(app, monkeypatch):
    """Bật/tắt xác minh qua cấu hình thật; dọn khoá sau test."""
    from app.services.item_verify_service import CONFIG_KEY, ItemVerifyService
    from app.services.system_config_service import SystemConfigService

    monkeypatch.setattr(ItemVerifyService, "warmup", classmethod(lambda cls: None))

    def set_on(on):
        with app.app_context():
            SystemConfigService.set_value(CONFIG_KEY, "1" if on else "0")
    yield set_on
    set_on(False)


def _scan_after_close(app, client, mock, monkeypatch):
    from app.models import TrayScan

    monkeypatch.setenv("TRAY_MODEL_PATH", str(MODEL))
    monkeypatch.setattr(FakeTrayCam, "jpeg", SAMPLE.read_bytes())
    monkeypatch.setenv("TRAY_CONF", "0.5")
    client.post("/kiosk/shared/password", data={"user_code": USER_CODES["an"], "password": USER_PIN})
    _wait_phase(client, "open")
    mock.simulate_door(1, False)
    state = _wait_phase(client, "closed")

    def done():
        with app.app_context():
            return TrayScan.query.filter_by(session_id=state["session_id"]).first()
    scan = wait_for(done, timeout=20)
    assert scan is not None and scan.status == "counted", scan and scan.error
    return scan


needs_model = pytest.mark.skipif(not MODEL.is_file(), reason="chưa có tray_obb.onnx")


@needs_model
def test_off_by_default_does_not_call_verifier(app, client, mock, monkeypatch, verify):
    from app.services.item_verify_service import ItemVerifyService

    calls = []
    monkeypatch.setattr(ItemVerifyService, "files_ready", staticmethod(lambda: True))
    monkeypatch.setattr(ItemVerifyService, "split",
                        classmethod(lambda cls, f, d: calls.append(1) or (d, [])))
    scan = _scan_after_close(app, client, mock, monkeypatch)
    assert scan.detected_counts() == ALL5
    assert calls == []


@needs_model
def test_rejected_box_is_not_counted(app, client, mock, monkeypatch, verify):
    from app.services.item_verify_service import ItemVerifyService
    from app.services.tray_camera_service import TrayCameraService

    def fake_split(cls, frame, dets):
        kept = [d for d in dets if d["name"] != "hop_ghim"]
        return kept, [dict(d, verify={"score": 0.1, "cos": 0.5, "inliers": 3})
                      for d in dets if d["name"] == "hop_ghim"]
    monkeypatch.setattr(ItemVerifyService, "files_ready", staticmethod(lambda: True))
    monkeypatch.setattr(ItemVerifyService, "split", classmethod(fake_split))
    verify(True)
    scan = _scan_after_close(app, client, mock, monkeypatch)
    assert scan.detected_counts() == {k: v for k, v in ALL5.items() if k != "hop_ghim"}
    rejected = TrayCameraService().latest_result()["verify_rejected"]
    assert [r["name"] for r in rejected] == ["hop_ghim"] and rejected[0]["inliers"] == 3


@needs_model
def test_verifier_crash_keeps_yolo_counts(app, client, mock, monkeypatch, verify):
    from app.services.item_verify_service import ItemVerifyService

    def boom(cls, frame, dets):
        raise RuntimeError("hỏng giả")
    monkeypatch.setattr(ItemVerifyService, "files_ready", staticmethod(lambda: True))
    monkeypatch.setattr(ItemVerifyService, "split", classmethod(boom))
    verify(True)
    assert _scan_after_close(app, client, mock, monkeypatch).detected_counts() == ALL5


def test_split_keeps_everything_when_model_fails(monkeypatch):
    from app.services.item_verify_service import ItemVerifyService

    def bad_load(cls):
        raise FileNotFoundError("thiếu model")
    monkeypatch.setattr(ItemVerifyService, "_load", classmethod(bad_load))
    dets = [{"name": "but_bi", "poly": [[0, 0], [10, 0], [10, 10], [0, 10]]}]
    kept, rejected = ItemVerifyService.split(np.zeros((600, 800, 3), np.uint8), dets)
    assert kept == dets and rejected == []


def test_item_mask_removes_smaller_overlapping_item():
    from app.services.item_verify_service import item_mask

    big = [[100, 100], [500, 100], [500, 400], [100, 400]]
    small = [[200, 200], [300, 200], [300, 300], [200, 300]]
    m = item_mask(big, [small], (600, 800, 3))
    assert m[250, 250] == 0 and m[150, 150] == 255
    # món lớn không bị che bởi món lớn hơn nó
    assert item_mask(small, [big], (600, 800, 3))[250, 250] == 255


@needs_model
@pytest.mark.skipif(not (ROOT / "app/static/models/verify_5mon/verify.npz").is_file()
                    or not (ROOT / "app/static/models/registration/xfeat_sparse.onnx").is_file(),
                    reason="chưa có model xác minh hoặc DINOv3/XFeat")
def test_real_verifier_keeps_template_items(monkeypatch, tmp_path):
    """Ảnh mẫu 5 món đúng mẫu: lớp xác minh thật không được loại món nào."""
    import importlib.util

    from app.services.item_verify_service import ItemVerifyService

    monkeypatch.setattr(ItemVerifyService, "cache_dir", str(tmp_path))
    spec = importlib.util.spec_from_file_location("obb", ROOT / "training/objects/onnx_obb.py")
    obb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obb)
    img = cv2.imread(str(SAMPLE))
    dets = obb.ObbDetector(MODEL).detect(img, conf=0.5)
    kept, rejected = ItemVerifyService.split(img, dets)
    assert rejected == [], [r["verify"] for r in rejected]
    assert sorted(d["name"] for d in kept) == sorted(ALL5)
    assert list(tmp_path.glob("xfeat_*.npz")), "lưu đệm XFeat ảnh mẫu"


def test_config_toggle(app, client, monkeypatch, verify):
    from app.services.item_verify_service import ItemVerifyService

    assert client.post("/auth/login", data={"username": "admin", "password": ADMIN_PIN}
                       ).status_code in (302, 303)
    monkeypatch.setattr(ItemVerifyService, "files_ready", staticmethod(lambda: False))
    page = client.get("/config/").get_data(as_text=True)
    assert "Xác minh món mẫu ngăn chung" in page and "thiếu model" in page
    client.post("/config/tray-verify/on")
    with app.app_context():
        assert not ItemVerifyService.enabled()

    monkeypatch.setattr(ItemVerifyService, "files_ready", staticmethod(lambda: True))
    res = client.post("/config/tray-verify/on", follow_redirects=True).get_data(as_text=True)
    assert "Đã bật xác minh món mẫu" in res
    with app.app_context():
        assert ItemVerifyService.enabled()
    assert "Tắt xác minh" in client.get("/config/").get_data(as_text=True)
    client.post("/config/tray-verify/off")
    with app.app_context():
        assert not ItemVerifyService.enabled()
    assert client.post("/config/tray-verify/xyz", follow_redirects=True).status_code == 200
