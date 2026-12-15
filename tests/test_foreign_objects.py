"""Phát hiện vật lạ trong khay ngăn 1 bằng cách so với ảnh khay trống.

Phần đầu kiểm thuật toán trên ảnh tổng hợp. Phần sau kiểm cả luồng trong app: chụp nền
khay trống → chụp khay có vật lạ → ghi DB và tạo cảnh báo. YOLO được thay bằng bộ giả
để kết quả không phụ thuộc model thật.
"""

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.services.foreign_object_service import (
    ForeignObjectDetector, ForeignStatus, load_detector, reference_path, save_reference)
from tests.conftest import ADMIN_PIN, FakeTrayCam, wait_for

W, H = 800, 600


def _table(seed=0):
    """Nền khay: xám có chuyển sáng nhẹ từ trên xuống và chút nhiễu."""
    rng = np.random.default_rng(seed)
    gradient = np.linspace(120, 150, H, dtype=np.float32)[:, None] * np.ones((1, W), np.float32)
    gray = gradient + rng.normal(0, 1.5, (H, W)).astype(np.float32)
    return cv2.cvtColor(np.clip(gray, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def _with_box(img, x, y, w, h, color):
    out = img.copy()
    out[y:y + h, x:x + w] = color
    return out


def _poly(x, y, w, h):
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float64)


@pytest.fixture()
def detector():
    return ForeignObjectDetector(_table())


# ------------------------------------------------------------------ thuật toán


def test_empty_tray_has_no_foreign(detector):
    result = detector.find(_table(seed=1))
    assert result["status"] == ForeignStatus.OK
    assert result["foreign"] == []


def test_unknown_object_is_reported(detector):
    frame = _with_box(_table(1), 300, 200, 150, 120, (30, 30, 200))
    result = detector.find(frame)
    assert result["status"] == ForeignStatus.OK
    assert len(result["foreign"]) == 1
    item = result["foreign"][0]
    assert item["area"] > 15000
    x, y, w, h = item["bbox"]
    assert abs(x - 300) < 12 and abs(y - 200) < 12


def test_object_explained_by_yolo_box_is_not_foreign(detector):
    frame = _with_box(_table(1), 300, 200, 150, 120, (30, 30, 200))
    result = detector.find(frame, [{"poly": _poly(300, 200, 150, 120)}])
    assert result["foreign"] == []


def test_dark_object_and_white_object_are_both_found(detector):
    dark = detector.find(_with_box(_table(1), 100, 100, 120, 120, (10, 10, 10)))
    white = detector.find(_with_box(_table(1), 500, 300, 120, 120, (250, 250, 250)))
    assert len(dark["foreign"]) == 1
    assert len(white["foreign"]) == 1


def test_camera_exposure_change_is_not_foreign(detector):
    """Camera tự tối đi 15% (sổ màu cam to chiếm khung) vẫn không báo vật lạ."""
    darker = np.clip(_table(1).astype(np.float32) * 0.85, 0, 255).astype(np.uint8)
    result = detector.find(darker)
    assert result["status"] == ForeignStatus.OK
    assert result["foreign"] == []
    assert 0.8 < result["gain"] < 0.9


def test_object_still_found_when_exposure_changed(detector):
    darker = np.clip(_table(1).astype(np.float32) * 0.85, 0, 255).astype(np.uint8)
    frame = _with_box(darker, 300, 200, 150, 120, (30, 30, 200))
    assert len(detector.find(frame)["foreign"]) == 1


def test_soft_shadow_is_not_foreign(detector):
    """Bóng đổ nhẹ (tối đi khoảng 12%) cạnh món đồ không bị coi là vật lạ."""
    frame = _table(1).astype(np.float32)
    frame[200:400, 300:520] *= 0.88
    frame = np.clip(frame, 0, 255).astype(np.uint8)
    assert detector.find(frame)["foreign"] == []


def _bright_table(seed=0):
    """Nền sáng như vùng gần đèn trên khay thật (L 160-180)."""
    rng = np.random.default_rng(seed)
    gray = np.full((H, W), 175, np.float32) + rng.normal(0, 1.5, (H, W)).astype(np.float32)
    return cv2.cvtColor(np.clip(gray, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def test_dark_shadow_next_to_known_item_is_not_foreign():
    """Đo 1/12: cuốn sổ dày làm nền cạnh nó tối 20-22%, từng bị báo 2 vật lạ."""
    det = ForeignObjectDetector(_bright_table())
    frame = _with_box(_bright_table(1), 100, 50, 300, 450, (40, 120, 230))   # sổ cam
    frame = frame.astype(np.float32)
    frame[60:500, 400:460] *= 0.78                                          # dải bóng
    frame = np.clip(frame, 0, 255).astype(np.uint8)
    assert det.find(frame)["foreign"] != []                 # không có hộp YOLO: chưa giải thích
    assert det.find(frame, [{"poly": _poly(100, 50, 300, 450)}])["foreign"] == []


def test_gray_object_far_from_known_items_is_still_found():
    """Vật xám tối 22% đứng riêng (không sát món nào) vẫn là vật lạ."""
    det = ForeignObjectDetector(_bright_table())
    frame = _with_box(_bright_table(1), 100, 50, 200, 200, (40, 120, 230))
    frame = frame.astype(np.float32)
    frame[300:500, 550:700] *= 0.78
    frame = np.clip(frame, 0, 255).astype(np.uint8)
    found = det.find(frame, [{"poly": _poly(100, 50, 200, 200)}])["foreign"]
    assert len(found) == 1 and found[0]["bbox"][0] > 500


def test_item_sticking_out_of_its_yolo_box_is_not_foreign(detector):
    """Hộp OBB hụt mép sổ khoảng 25 px (đo 1/12) không làm phần thò ra thành vật lạ."""
    frame = _with_box(_table(1), 200, 100, 300, 420, (40, 120, 230))
    assert detector.find(frame, [{"poly": _poly(200, 125, 300, 395)}])["foreign"] == []


def test_tiny_blob_is_ignored(detector):
    frame = _with_box(_table(1), 300, 200, 30, 30, (30, 30, 200))   # 900 px
    assert detector.find(frame)["foreign"] == []


def test_min_area_can_be_lowered(detector):
    frame = _with_box(_table(1), 300, 200, 40, 40, (30, 30, 200))   # 1600 px
    assert detector.find(frame)["foreign"] == []
    assert len(detector.find(frame, min_area=1000)["foreign"]) == 1


def test_reference_mismatch_when_scene_is_totally_different(detector):
    """Đổi đèn màu hoặc dời camera: cả khung khác nền, không đủ tin để kết luận."""
    other = np.full((H, W, 3), (200, 60, 60), np.uint8)
    result = detector.find(other)
    assert result["status"] == ForeignStatus.REFERENCE_MISMATCH
    assert result["foreign"] == []


# ------------------------------------------------------------------ cờ so sánh (ablation)


def test_return_mask_labels_each_region_in_order(detector):
    frame = _with_box(_table(1), 100, 100, 200, 150, (30, 30, 200))
    frame = _with_box(frame, 500, 350, 120, 100, (10, 10, 10))
    result = detector.find(frame, return_mask=True)
    mask = result["mask"]
    assert mask.shape == (H, W)
    assert len(result["foreign"]) == 2
    for rank, region in enumerate(result["foreign"], start=1):
        assert (mask == rank).sum() == region["area"]
    assert result["foreign"][0]["area"] >= result["foreign"][1]["area"]


def test_mask_is_empty_without_foreign_and_absent_by_default(detector):
    assert "mask" not in detector.find(_table(1))
    assert not detector.find(_table(1), return_mask=True)["mask"].any()


def test_no_exposure_compensation_breaks_on_darker_frame():
    """Không bù phơi sáng thì khung tối đi 15% bị coi là nền không khớp hoặc báo vật lạ."""
    darker = np.clip(_table(1).astype(np.float32) * 0.85, 0, 255).astype(np.uint8)
    result = ForeignObjectDetector(_table(), exposure="none").find(darker)
    assert result["gain"] == 1.0
    assert result["status"] == ForeignStatus.REFERENCE_MISMATCH or result["foreign"]


def test_mean_ratio_and_hist_match_handle_uniform_exposure_change():
    darker = np.clip(_table(1).astype(np.float32) * 0.85, 0, 255).astype(np.uint8)
    for mode in ("mean_ratio", "hist_match"):
        result = ForeignObjectDetector(_table(), exposure=mode).find(darker)
        assert result["status"] == ForeignStatus.OK, mode
        assert result["foreign"] == [], mode


def test_unknown_exposure_mode_is_rejected():
    with pytest.raises(ValueError):
        ForeignObjectDetector(_table(), exposure="abc")


def test_default_detector_uses_app_constants(detector):
    assert detector.exposure == "robust" and detector.shadow
    assert detector.known_scale == ForeignObjectDetector.KNOWN_SCALE
    assert detector.known_dilate == ForeignObjectDetector.KNOWN_DILATE


def test_reference_roundtrip(tmp_path):
    assert load_detector(str(tmp_path)) is None
    save_reference(str(tmp_path), _table())
    assert os.path.isfile(reference_path(str(tmp_path)))
    loaded = load_detector(str(tmp_path))
    assert loaded is not None
    assert loaded.find(_table(3))["foreign"] == []


def test_frame_of_other_size_is_resized(detector):
    small = cv2.resize(_with_box(_table(1), 300, 200, 150, 120, (30, 30, 200)), (400, 300))
    assert len(detector.find(small)["foreign"]) == 1


# ------------------------------------------------------------------ luồng trong app


class _FakeYolo:
    def __init__(self, detections=()):
        self._detections = list(detections)

    def detect(self, _frame, conf=0.5):
        return list(self._detections)


def _det(x, y, w, h, name="so_tay"):
    return {"cls": 1, "name": name, "conf": 0.9, "cx": x + w / 2, "cy": y + h / 2,
            "w": w, "h": h, "angle": 0.0, "poly": _poly(x, y, w, h)}


def _jpeg(box=None):
    """Ảnh camera khay giả 1600×1200 (nền xám 128), có thể kèm một hình chữ nhật tối."""
    img = np.full((1200, 1600, 3), 128, np.uint8)
    if box:
        x, y, w, h = (v * 2 for v in box)         # toạ độ theo ảnh 800×600
        img[y:y + h, x:x + w] = (30, 30, 200)
    return cv2.imencode(".jpg", img)[1].tobytes()


@pytest.fixture()
def tray(app, client, mock, monkeypatch):
    """Đăng nhập admin, thay YOLO bằng bộ giả, bỏ ảnh nền cũ; trả hàm điều khiển."""
    from app.services.tray_camera_service import TrayCameraService

    assert client.post("/auth/login", data={"username": "admin", "password": ADMIN_PIN}
                       ).status_code in (302, 303)
    ref = reference_path(app.instance_path)
    if os.path.isfile(ref):
        os.remove(ref)

    state = {"yolo": _FakeYolo()}
    monkeypatch.setattr(TrayCameraService, "_load_detector",
                        lambda self: (state["yolo"], Path("fake_tray.onnx"), None))

    def idle():
        return not TrayCameraService()._busy and TrayCameraService()._queue.empty()

    def scan(jpeg):
        assert wait_for(idle), "camera khay vẫn bận"
        FakeTrayCam.jpeg = jpeg
        before = client.get("/system/status.json").get_json()["latest_scan"]
        before_id = before["id"] if before else 0
        assert client.post("/system/tray-scan").status_code == 202
        got = wait_for(lambda: (lambda s: s if s and s["id"] > before_id else None)(
            client.get("/system/status.json").get_json()["latest_scan"]))
        assert got, "không có lần chụp mới"
        return got

    def reference(jpeg):
        assert wait_for(idle), "camera khay vẫn bận"
        FakeTrayCam.jpeg = jpeg
        assert client.post("/system/tray-reference").status_code == 202
        assert wait_for(lambda: client.get("/system/status.json").get_json()
                        ["tray"]["reference"]["last"]) is not None
        return client.get("/system/status.json").get_json()["tray"]["reference"]

    yield type("Tray", (), {"state": state, "scan": staticmethod(scan),
                            "reference": staticmethod(reference), "ref_path": ref})

    FakeTrayCam.jpeg = _jpeg()
    if os.path.isfile(ref):
        os.remove(ref)
    TrayCameraService()._set_reference_result(None)


def test_scan_without_reference_says_so(tray):
    scan = tray.scan(_jpeg())
    assert scan["foreign_status"] == "no_reference"
    assert not scan["foreign_count"]


def test_reference_is_rejected_when_yolo_still_sees_items(tray):
    tray.state["yolo"] = _FakeYolo([_det(100, 100, 200, 150)])
    info = tray.reference(_jpeg())
    assert info["last"]["status"] == "rejected"
    assert "Khay chưa trống" in info["last"]["error"]
    assert info["exists"] is False


def test_foreign_object_flows_into_scan_and_alert(app, tray):
    from app.models import Alert, TrayScan

    info = tray.reference(_jpeg())
    assert info["last"]["status"] == "saved" and info["exists"] is True

    clean = tray.scan(_jpeg())
    assert clean["foreign_status"] == "ok" and clean["foreign_count"] == 0

    box = (300, 200, 150, 120)
    with app.app_context():
        alerts_before = Alert.query.filter(Alert.title.like("Phát hiện vật lạ%")).count()
    dirty = tray.scan(_jpeg(box))
    assert dirty["foreign_status"] == "ok" and dirty["foreign_count"] == 1
    with app.app_context():
        row = TrayScan.query.get(dirty["id"])
        regions = row.foreign_list()
        assert len(regions) == 1 and regions[0]["area"] > 15000
        assert Alert.query.filter(Alert.title.like("Phát hiện vật lạ%")).count() == alerts_before + 1

    # Cùng ảnh nhưng YOLO đã nhận ra hộp đó: không còn là vật lạ
    tray.state["yolo"] = _FakeYolo([_det(*box)])
    explained = tray.scan(_jpeg(box))
    assert explained["foreign_count"] == 0


def test_kiosk_shows_foreign_warning(app, client, tray, mock):
    """Sau lượt mở ngăn chung có vật lạ, /kiosk/api/tray báo số vùng lạ."""
    from tests.conftest import USER_CODES, USER_PIN
    from tests.test_door_flow import _wait_phase

    tray.reference(_jpeg())
    client.get("/auth/logout")
    FakeTrayCam.jpeg = _jpeg((300, 200, 150, 120))

    client.post("/kiosk/shared/password", data={"user_code": USER_CODES["an"], "password": USER_PIN})
    _wait_phase(client, "open")
    mock.simulate_door(1, False)
    _wait_phase(client, "closed")

    def tray_info():
        data = client.get("/kiosk/api/tray").get_json()
        return data if data["status"] == "done" else None
    data = wait_for(tray_info, timeout=20)
    assert data and data["foreign"] == 1


# ------------------------------------------------------------------ chưa cắm camera, xem ảnh nền


def test_buttons_refuse_when_tray_camera_not_plugged(app, client, mock, monkeypatch):
    from tests.conftest import ADMIN_PIN
    client.post("/auth/login", data={"username": "admin", "password": ADMIN_PIN})
    monkeypatch.setattr("app.services.tray_camera_service.find_port", lambda: None)
    for url in ("/system/tray-scan", "/system/tray-reference"):
        res = client.post(url)
        assert res.status_code == 503, url
        assert "Chưa thấy camera khay" in res.get_json()["message"]
    assert client.get("/system/status.json").get_json()["tray"]["port"] is None
    client.get("/auth/logout")


def test_reference_image_can_be_viewed_by_admin_only(app, client, tray):
    assert client.get("/system/reference.png").status_code == 404     # chưa có ảnh nền
    tray.reference(_jpeg())
    res = client.get("/system/reference.png")
    assert res.status_code == 200 and res.mimetype == "image/png"
    assert res.data[:8] == b"\x89PNG\r\n\x1a\n"
    ref = client.get("/system/status.json").get_json()["tray"]["reference"]
    assert ref["exists"] and ref["saved_at"]

    client.get("/auth/logout")
    assert client.get("/system/reference.png").status_code in (302, 401, 403)
