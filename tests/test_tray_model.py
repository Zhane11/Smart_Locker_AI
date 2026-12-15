"""Model YOLO thật (app/static/models/tray_obb.onnx) chạy trong luồng đóng cửa ngăn 1.

Ảnh mẫu tests/data/tray_sample_5_items.jpg là 1 ảnh test của bộ pilot (800×600), có
đúng 5 món, mỗi loại một cái. Test kiểm cả chuỗi: mở ngăn chung → cửa đóng → đèn →
chụp → YOLO → lưu DB → kiosk hiện tên các loại đồ camera thấy.
"""

from pathlib import Path

import pytest

from tests.conftest import USER_CODES, USER_PIN, FakeTrayCam, wait_for
from tests.test_door_flow import _wait_phase

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "app" / "static" / "models" / "tray_obb.onnx"
SAMPLE = ROOT / "tests" / "data" / "tray_sample_5_items.jpg"

pytestmark = pytest.mark.skipif(not MODEL.is_file(), reason="chưa có tray_obb.onnx")


def test_real_model_counts_five_items_after_door_close(app, client, mock, monkeypatch):
    from app.models import TrayScan

    monkeypatch.setenv("TRAY_MODEL_PATH", str(MODEL))
    monkeypatch.setattr(FakeTrayCam, "jpeg", SAMPLE.read_bytes())
    monkeypatch.setenv("TRAY_CONF", "0.5")

    client.post("/kiosk/shared/password", data={"user_code": USER_CODES["an"], "password": USER_PIN})
    _wait_phase(client, "open")
    mock.simulate_door(1, False)
    state = _wait_phase(client, "closed")

    def scan_done():
        with app.app_context():
            return TrayScan.query.filter_by(session_id=state["session_id"]).first()

    scan = wait_for(scan_done, timeout=20)
    assert scan is not None
    assert scan.status == "counted", scan.error
    assert scan.model_name and "tray_obb" in scan.model_name
    assert scan.detected_counts() == {
        "but_bi": 1, "so_tay": 1, "bang_keo": 1, "kep_giay": 1, "hop_ghim": 1}

    tray = client.get("/kiosk/api/tray").get_json()
    assert tray["status"] == "done"
    assert set(tray["names"]) == {"Bút bi", "Sổ tay", "Băng keo", "Kẹp giấy", "Hộp ghim"}
