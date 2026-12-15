"""Đăng ký vật mới cho ngăn 1: chụp ảnh, kiểm ảnh, hoàn tất, nhận tạm khi chụp khay, xoá, bật/tắt.

Không cần model DINOv3/XFeat: bộ nhận tạm được thay bằng bộ giả so màu trung bình của vùng vật.
YOLO được thay bằng bộ giả như test_foreign_objects.
"""
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from tests.conftest import ADMIN_PIN, FakeTrayCam, wait_for

from app.services.tray_camera_service import TrayCameraService as _Tray  # noqa: E402

# hàm thật (fixture reg thay _load_detector bằng YOLO giả)
_ORIG_LOAD_DETECTOR = _Tray.__dict__["_load_detector"]

BLUE = (200, 60, 30)
RED = (30, 40, 210)
GREEN = (40, 190, 40)


def _jpeg(*boxes):
    """Ảnh khay giả 1600×1200 nền xám; mỗi box = (x, y, w, h, màu) theo toạ độ ảnh 800×600."""
    img = np.full((1200, 1600, 3), 128, np.uint8)
    for x, y, w, h, color in boxes:
        img[y * 2:(y + h) * 2, x * 2:(x + w) * 2] = color
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()


class _FakeYolo:
    def __init__(self, dets=None):
        self.dets = dets or []

    def detect(self, frame, conf=None):
        return [dict(d) for d in self.dets]


class _FakeRecognizer:
    """So màu trung bình của vật (đủ để phân biệt các hộp màu trong ảnh giả)."""

    @staticmethod
    def _color(bgr, mask):
        m = mask > 0
        v = bgr[m].astype(np.float64).mean(axis=0) if m.any() else bgr.reshape(-1, 3).mean(axis=0)
        v = v - 128.0                      # bỏ phần xám của nền cho dễ tách màu
        return v / (np.linalg.norm(v) + 1e-9)

    def local(self, bgr):
        return np.zeros((200, 2), np.float32), np.zeros((200, 64), np.float32)

    def enroll(self, crops):
        return {"emb": np.stack([self._color(b, m) for b, m in crops]), "xfeat": []}

    def verify_all(self, bgr, mask, items):
        e = self._color(bgr, mask)
        out = {}
        for k, it in items.items():
            cos = float((it["emb"] @ e).max())
            out[k] = (cos >= 0.9, cos, 30 if cos >= 0.9 else 0)
        return out


@pytest.fixture()
def reg(app, client, mock, monkeypatch):
    from app.repositories.registered_item_repository import RegisteredItemRepository as Repo
    from app.services.foreign_object_service import reference_path
    from app.services.registered_item_service import RegisteredItemService as Svc
    from app.services.tray_camera_service import TrayCameraService

    assert client.post("/auth/login", data={"username": "admin", "password": ADMIN_PIN}
                       ).status_code in (302, 303)
    state = {"yolo": _FakeYolo()}
    monkeypatch.setattr(TrayCameraService, "_load_detector",
                        lambda self: (state["yolo"], Path("fake_tray.onnx"), None))
    monkeypatch.setattr(Svc, "recognizer_factory", staticmethod(lambda: _FakeRecognizer()))
    monkeypatch.setattr(Svc, "_recognizer", None)
    monkeypatch.setattr(Svc, "_recognizer_error", None)
    Svc._invalidate_gallery()

    def idle():
        return not TrayCameraService()._busy and TrayCameraService()._queue.empty()

    def set_enabled(on):
        with app.app_context():
            Svc.set_enabled(on)

    def reference(jpeg=None):
        assert wait_for(idle)
        FakeTrayCam.jpeg = jpeg or _jpeg()
        assert client.post("/system/tray-reference").status_code == 202
        assert wait_for(lambda: os.path.isfile(reference_path(app.instance_path)))

    def shoot(key, jpeg):
        assert wait_for(idle)
        FakeTrayCam.jpeg = jpeg
        r = client.post(f"/items/{key}/shoot")
        assert r.status_code == 200, r.get_json()
        assert wait_for(lambda: (TrayCameraService().register_result(key) or {}).get("status") == "done")
        return TrayCameraService().register_result(key)

    def scan(jpeg):
        assert wait_for(idle)
        FakeTrayCam.jpeg = jpeg
        before = client.get("/system/status.json").get_json()["latest_scan"]
        before_id = before["id"] if before else 0
        assert client.post("/system/tray-scan").status_code == 202
        got = wait_for(lambda: (lambda s: s if s and s["id"] > before_id else None)(
            client.get("/system/status.json").get_json()["latest_scan"]))
        assert got
        return TrayCameraService().latest_result()

    def register(name, color, n=6):
        r = client.post("/items/new", data={"name": name})
        assert r.status_code == 302
        key = r.headers["Location"].rstrip("/").split("/")[-2]
        for i in range(n):
            res = shoot(key, _jpeg((250 + 20 * i, 180 + 10 * i, 160, 110, color)))
            assert res["ok"], res
        r = client.post(f"/items/{key}/finish")
        assert r.status_code == 302 and r.headers["Location"].endswith(f"/items/{key}")
        return key

    set_enabled(True)
    reference()
    yield type("Reg", (), {"state": state, "shoot": staticmethod(shoot), "scan": staticmethod(scan),
                           "register": staticmethod(register), "set_enabled": staticmethod(set_enabled),
                           "svc": Svc})
    set_enabled(False)
    FakeTrayCam.jpeg = _jpeg()
    with app.app_context():
        import shutil
        shutil.rmtree(Repo.root(app.instance_path), ignore_errors=True)
        shutil.rmtree(Repo.models_root(app.instance_path), ignore_errors=True)
        from app.extensions import db
        from app.models import ItemCatalog
        for row in ItemCatalog.query.filter(ItemCatalog.category == "Vật đăng ký").all():
            row.yolo_class = None
        db.session.commit()
        if os.path.isfile(reference_path(app.instance_path)):
            os.remove(reference_path(app.instance_path))
    Svc._invalidate_gallery()


# ---------------------------------------------------------------------------------------------- #

def test_feature_is_off_by_default_and_pages_redirect(app, client, mock):
    assert client.post("/auth/login", data={"username": "admin", "password": ADMIN_PIN}
                       ).status_code in (302, 303)
    with app.app_context():
        from app.services.registered_item_service import RegisteredItemService
        assert RegisteredItemService.enabled() is False
    assert client.get("/items/").status_code == 200
    r = client.get("/items/new")
    assert r.status_code == 302 and r.headers["Location"].endswith("/items/")


def test_register_flow_then_scan_counts_item(app, client, reg):
    key = reg.register("Hộp xanh", BLUE)
    with app.app_context():
        from app.services.shared_stock_service import SharedStockService
        assert key in [i.yolo_class for i in SharedStockService.items()]
        assert SharedStockService.names_by_class()[key] == "Hộp xanh"
        item = reg.svc.get(key)
        assert item["status"] == "active" and len(item["photos"]) == 6
        assert reg.svc.registry()["train_requested_at"]
    assert client.get(f"/items/{key}").status_code == 200
    assert client.get("/items/").status_code == 200

    result = reg.scan(_jpeg((300, 220, 160, 110, BLUE)))
    assert result["counts"] == {key: 1}
    assert result["foreign"]["items"] == []
    # vật khác màu vẫn là vật lạ
    result = reg.scan(_jpeg((300, 220, 160, 110, RED)))
    assert result["counts"] == {}
    assert len(result["foreign"]["items"]) == 1
    with app.app_context():
        assert reg.svc.get(key)["seen_count"] == 1


def test_kiosk_declare_lists_registered_item(app, client, reg):
    key = reg.register("Hộp xanh lá", GREEN)
    with app.app_context():
        from app.services.shared_stock_service import SharedStockService
        names = [i.item_name for i in SharedStockService.items()]
        assert "Hộp xanh lá" in names
    reg.set_enabled(False)
    with app.app_context():
        from app.services.shared_stock_service import SharedStockService
        assert "Hộp xanh lá" not in [i.item_name for i in SharedStockService.items()]
        assert key not in [i.yolo_class for i in SharedStockService.items()]


def test_photo_checks_reject_bad_photos(app, client, reg):
    r = client.post("/items/new", data={"name": "Vật thử"})
    key = r.headers["Location"].rstrip("/").split("/")[-2]
    cases = [
        (_jpeg(), "Không thấy vật"),
        (_jpeg((100, 100, 120, 100, BLUE), (450, 300, 120, 100, RED)), "thấy 2 vật"),
        (_jpeg((0, 200, 160, 110, BLUE)), "chạm mép"),
        (_jpeg((300, 250, 40, 40, BLUE)), "quá nhỏ"),
    ]
    for jpeg, text in cases:
        res = reg.shoot(key, jpeg)
        assert not res["ok"] and text in res["reason"], (text, res)
    with app.app_context():
        assert reg.svc.get(key)["photos"] == []
    # chưa đủ ảnh thì không hoàn tất được
    client.post(f"/items/{key}/finish")
    with app.app_context():
        assert reg.svc.get(key)["status"] == "draft"
    client.post(f"/items/{key}/cancel")
    with app.app_context():
        assert reg.svc.get(key) is None


def test_glare_is_only_a_warning(app, client, reg):
    """Vật bóng loáng (phần lớn bề mặt loá đèn) vẫn được nhận ảnh, chỉ kèm cảnh báo (user chốt 10/12)."""
    r = client.post("/items/new", data={"name": "Vật bóng"})
    key = r.headers["Location"].rstrip("/").split("/")[-2]
    res = reg.shoot(key, _jpeg((300, 220, 160, 110, (255, 255, 255))))
    assert res["ok"], res
    assert any("loá" in w for w in res["warnings"]), res
    with app.app_context():
        assert len(reg.svc.get(key)["photos"]) == 1
    client.post(f"/items/{key}/cancel")


def test_duplicate_of_base_item_is_refused(app, client, reg):
    # YOLO nhận vật trong khay là bút bi (món mẫu)
    box = (300, 220, 160, 110)
    poly = np.array([[300, 220], [460, 220], [460, 330], [300, 330]], float)
    reg.state["yolo"] = _FakeYolo([{"cls": 0, "name": "but_bi", "conf": 0.9, "cx": 380, "cy": 275,
                                    "poly": poly}])
    r = client.post("/items/new", data={"name": "Bút giống mẫu"})
    key = r.headers["Location"].rstrip("/").split("/")[-2]
    for _ in range(6):
        assert reg.shoot(key, _jpeg((*box, BLUE)))["ok"]
    client.post(f"/items/{key}/finish")
    with app.app_context():
        assert reg.svc.get(key)["status"] == "draft"


def test_duplicate_of_registered_item_is_refused(app, client, reg):
    reg.register("Hộp đỏ", RED)
    r = client.post("/items/new", data={"name": "Hộp đỏ thứ hai"})
    key = r.headers["Location"].rstrip("/").split("/")[-2]
    for i in range(6):
        res = reg.shoot(key, _jpeg((260 + 10 * i, 200, 160, 110, RED)))
        assert res["ok"] and any("Trùng" in w for w in res["warnings"])
    client.post(f"/items/{key}/finish")
    with app.app_context():
        assert reg.svc.get(key)["status"] == "draft"


def test_duplicate_name_is_refused(app, client, reg):
    r = client.post("/items/new", data={"name": "bút bi"}, follow_redirects=True)
    assert "Đã có món tên" in r.get_data(as_text=True)


def test_delete_takes_effect_immediately_and_keeps_history(app, client, reg):
    key = reg.register("Hộp xanh dương", BLUE)
    with app.app_context():
        from app.services.shared_stock_service import SharedStockService
        item = next(i for i in SharedStockService.items() if i.yolo_class == key)
        from app.models import User
        ok, _msg = SharedStockService.adjust(User.query.filter_by(username="admin").first(), item.id, 3)
        assert ok
        catalog_id = item.id
    r = client.post(f"/items/{key}/delete", follow_redirects=True)
    text = r.get_data(as_text=True)
    assert "Đã xoá" in text and "còn ghi 3 cái" in text
    with app.app_context():
        from app.extensions import db
        from app.models import ItemCatalog
        row = db.session.get(ItemCatalog, catalog_id)
        assert row is not None and row.yolo_class is None and "đã xoá" in row.item_name
        assert reg.svc.get(key)["status"] == "deleted"
    result = reg.scan(_jpeg((300, 220, 160, 110, BLUE)))
    assert result["counts"] == {}
    assert len(result["foreign"]["items"]) == 1
    # đăng ký lại cùng tên được
    r = client.post("/items/new", data={"name": "Hộp xanh dương"})
    assert r.status_code == 302 and "/capture" in r.headers["Location"]


def test_rebuild_enrollment_after_registering_without_models(app, client, reg, monkeypatch):
    """Lỗi thật 9/12: đăng ký xong lúc Pi chưa có model nhận tạm nên không có kho nhận, vật bị báo là vật lạ.
    Nút "Tạo lại kho nhận tạm" dựng lại từ ảnh đã chụp, không phải chụp lại."""
    # lúc đăng ký: chưa có model nhận tạm
    def no_model():
        raise RuntimeError("thiếu file model")

    monkeypatch.setattr(reg.svc, "recognizer_factory", staticmethod(no_model))
    monkeypatch.setattr(reg.svc, "_recognizer", None)
    key = reg.register("Hộp tím", BLUE)
    with app.app_context():
        assert reg.svc.has_enrollment(key) is False
        assert any("chưa có model" in w for w in reg.svc.get(key)["warnings"])
    page = client.get(f"/items/{key}").get_data(as_text=True)
    assert "Chưa có" in page and "Tạo lại kho nhận tạm" in page
    assert len(reg.scan(_jpeg((300, 220, 160, 110, BLUE))).get("foreign", {}).get("items", [])) == 1

    # vẫn chưa có model: báo lỗi rõ, không tạo gì
    r = client.post(f"/items/{key}/rebuild-enrollment", follow_redirects=True)
    assert "Pi chưa có model nhận tạm" in r.get_data(as_text=True)
    with app.app_context():
        assert reg.svc.has_enrollment(key) is False

    # model về: tạo lại được, vật hết bị báo là vật lạ
    monkeypatch.setattr(reg.svc, "recognizer_factory", staticmethod(lambda: _FakeRecognizer()))
    monkeypatch.setattr(reg.svc, "_recognizer", None)
    monkeypatch.setattr(reg.svc, "_recognizer_error", None)
    r = client.post(f"/items/{key}/rebuild-enrollment", follow_redirects=True)
    assert "Đã tạo lại kho nhận tạm" in r.get_data(as_text=True)
    with app.app_context():
        assert reg.svc.has_enrollment(key) is True
        assert not any("chưa có model" in w for w in reg.svc.get(key)["warnings"])
    result = reg.scan(_jpeg((300, 220, 160, 110, BLUE)))
    assert result["counts"] == {key: 1} and result["foreign"]["items"] == []
    # vật đã xoá thì không tạo lại được
    client.post(f"/items/{key}/delete")
    r = client.post(f"/items/{key}/rebuild-enrollment", follow_redirects=True)
    assert "Không có vật này" in r.get_data(as_text=True)


def test_recognizer_retries_when_model_files_appear_later(app, reg, monkeypatch):
    """Chép model vào Pi sau khi service đã chạy: không được nhớ mãi lỗi "thiếu file model"."""
    from app.services import item_recognizer as ir
    svc = reg.svc
    monkeypatch.setattr(svc, "recognizer_factory", None)
    monkeypatch.setattr(svc, "_recognizer", None)
    monkeypatch.setattr(svc, "_recognizer_error", None)
    monkeypatch.setattr(svc, "_recognizer_load_failed", False)
    present = {"ok": False}
    monkeypatch.setattr(ir, "models_available", lambda: present["ok"])
    monkeypatch.setattr(ir, "ItemRecognizer", _FakeRecognizer)
    with app.app_context():
        assert svc._get_recognizer() is None and "thiếu file model" in svc._recognizer_error
        present["ok"] = True
        assert svc._get_recognizer() is not None and svc._recognizer_error is None
    # file có mà nạp hỏng: không thử lại mỗi lần gọi
    monkeypatch.setattr(svc, "_recognizer", None)
    calls = []

    def broken():
        calls.append(1)
        raise RuntimeError("onnx hỏng")

    monkeypatch.setattr(ir, "ItemRecognizer", broken)
    with app.app_context():
        assert svc._get_recognizer() is None and svc._get_recognizer() is None
    assert len(calls) == 1


def test_yolo_detections_of_empty_or_deleted_slots_are_dropped(app, client, reg, monkeypatch):
    key = reg.register("Hộp lọc", GREEN)
    with app.app_context():
        dets = [{"name": "but_bi"}, {"name": "slot_3"}, {"name": "vat_999"}, {"name": key}]
        # model chưa học vật này (hoặc học chưa đạt): bỏ, để nhận tạm lo
        assert [d["name"] for d in reg.svc.filter_detections(dets)] == ["but_bi"]
        monkeypatch.setattr(reg.svc, "model_classes", classmethod(lambda cls: {key}))
        assert [d["name"] for d in reg.svc.filter_detections(dets)] == ["but_bi", key]


def test_model_from_laptop_needs_matching_sha256(app, client, reg, tmp_path):
    import hashlib
    import json
    from app.repositories.registered_item_repository import RegisteredItemRepository as Repo
    with app.app_context():
        root = Repo.models_root(app.instance_path)
        os.makedirs(os.path.join(root, "g1"), exist_ok=True)
        path = os.path.join(root, "g1", "tray_obb.onnx")
        with open(path, "wb") as f:
            f.write(b"model bytes")
        good = hashlib.sha256(b"model bytes").hexdigest()
        man = {"generation": "g1", "path": "g1/tray_obb.onnx", "sha256": "0" * 64, "classes": []}
        Repo.save_model_manifest(app.instance_path, man)
        reg.svc._verified = {}
        assert reg.svc.model_path() is None
        man["sha256"] = good
        Repo.save_model_manifest(app.instance_path, man)
        reg.svc._verified = {}
        assert reg.svc.model_path() == os.path.normpath(path)
        man["path"] = "../../g1/tray_obb.onnx"
        Repo.save_model_manifest(app.instance_path, man)
        assert reg.svc.model_path() is None
    r = client.post("/items/rollback-model", follow_redirects=True)
    assert "model gốc" in r.get_data(as_text=True)
    with app.app_context():
        assert reg.svc.model_manifest() is None


def test_part_outside_yolo_box_of_registered_item_is_not_foreign(app, client, reg, monkeypatch):
    """Lỗi thật 10/12: hộp YOLO của vật đăng ký khoanh lệch, đầu vật thò ra ngoài hộp bị báo vật lạ.
    Mẩu đó dính liền vật, cả khối được bộ nhận tạm xác nhận là vật YOLO đã gọi tên thì bỏ qua."""
    key = reg.register("Lược", BLUE)
    monkeypatch.setattr(reg.svc, "model_classes", classmethod(lambda cls: {key}))
    # vật: thân xanh dương 160×110 + đầu màu khác 70×130 dính liền; YOLO chỉ khoanh phần thân.
    # Riêng mẩu đầu thì bộ nhận giả không khớp (cos ~0,86), cả khối thì khớp (~0,99).
    scene = _jpeg((300, 220, 160, 110, BLUE), (460, 210, 70, 130, (200, 128, 60)))
    poly = [[300, 220], [460, 220], [460, 330], [300, 330]]

    def yolo(name):
        return _FakeYolo([{"cls": 5, "name": name, "conf": 0.6, "cx": 380, "cy": 275, "poly": poly}])

    reg.state["yolo"] = yolo(key)
    result = reg.scan(scene)
    assert result["counts"] == {key: 1}, result
    assert result["foreign"]["items"] == [], result["foreign"]
    # YOLO gọi tên món mẫu thì không gộp: mẩu thừa vẫn là vật lạ (giữ cách cũ cho 5 món mẫu)
    reg.state["yolo"] = yolo("but_bi")
    result = reg.scan(scene)
    assert len(result["foreign"]["items"]) == 1, result["foreign"]
    # vật lạ nhỏ dính sát: cả khối vẫn qua ngưỡng nhận (~0,94) nhưng điểm tụt so với riêng phần
    # trong hộp (~1,0), giống băng keo đen dính cái lược trên tủ 10/12, nên vẫn là vật lạ
    reg.state["yolo"] = yolo(key)
    result = reg.scan(_jpeg((300, 220, 160, 110, BLUE), (460, 210, 70, 130, (128, 128, 230))))
    assert result["counts"] == {key: 1}, result
    assert len(result["foreign"]["items"]) == 1, result["foreign"]
    # vật khác hẳn dính vào vật đăng ký (cả khối không còn giống vật đó) vẫn bị báo
    result = reg.scan(_jpeg((300, 220, 160, 110, BLUE), (460, 200, 120, 150, RED)))
    assert len(result["foreign"]["items"]) == 1, result["foreign"]


def test_bad_model_from_laptop_falls_back_to_base_model(app, client, reg, monkeypatch):
    """Lỗi thật 10/12: laptop gửi ONNX xuất thiếu nms=True, Pi không nạp được nên mọi lần chụp khay
    ra "chưa có model". Giờ Pi tự dùng model gốc, bỏ conf của model hỏng và tạo cảnh báo."""
    import hashlib
    from app.models import Alert
    from app.repositories.registered_item_repository import RegisteredItemRepository as Repo
    from app.services.tray_camera_service import TrayCameraService
    base = Path(__file__).resolve().parents[1] / "app" / "static" / "models" / "tray_obb.onnx"
    if not base.is_file():
        pytest.skip("không có model gốc tray_obb.onnx")
    monkeypatch.delenv("TRAY_MODEL_PATH", raising=False)
    monkeypatch.delenv("TRAY_CONF", raising=False)
    svc = TrayCameraService()
    with app.app_context():
        root = Repo.models_root(app.instance_path)
        os.makedirs(os.path.join(root, "g1"), exist_ok=True)
        bad = os.path.join(root, "g1", "tray_obb.onnx")
        with open(bad, "wb") as f:
            f.write(b"khong phai onnx")
        Repo.save_model_manifest(app.instance_path, {
            "generation": "g1", "path": "g1/tray_obb.onnx", "conf": 0.3, "classes": [],
            "sha256": hashlib.sha256(b"khong phai onnx").hexdigest()})
        reg.svc._verified = {}
        monkeypatch.setattr(svc, "_detector", None)
        monkeypatch.setattr(svc, "_detector_key", None)
        monkeypatch.setattr(svc, "_bad_sent_model", None)
        monkeypatch.setattr(svc, "_load_detector", _ORIG_LOAD_DETECTOR.__get__(svc))
        assert svc._model_path() == Path(os.path.normpath(bad)) and svc._conf() == 0.3
        det, path, err = svc._load_detector()
        assert det is not None and err is None, err
        assert path.resolve() == base.resolve()
        assert svc._conf() == TrayCameraService.DEFAULT_CONF     # bỏ conf của model hỏng
        assert Alert.query.filter_by(title="Model laptop gửi không dùng được").count() == 1
        # laptop gửi file mới (mtime đổi) thì thử lại file đó
        os.utime(bad, (os.path.getmtime(bad) + 5,) * 2)
        assert svc._model_path() == Path(os.path.normpath(bad))


def test_status_labels(app, reg):
    with app.app_context():
        item = {"key": "vat_001", "status": "active"}
        assert reg.svc.describe(item, set(), None)[0] == "waiting"
        assert reg.svc.describe(item, {"vat_001"}, None)[0] == "official"
        assert reg.svc.describe(item, set(), {"state": "running", "items": ["vat_001"]})[0] == "training"
        code, _label, note = reg.svc.describe(
            item, set(), {"state": "failed", "items": ["vat_001"], "per_item": {"vat_001": "Giống Bút bi."}})
        assert code == "failed" and "Giống Bút bi." in note


def test_disabled_feature_does_not_recognize(app, client, reg):
    key = reg.register("Hộp xanh nhạt", BLUE)
    reg.set_enabled(False)
    result = reg.scan(_jpeg((300, 220, 160, 110, BLUE)))
    assert key not in (result["counts"] or {})
    assert len(result["foreign"]["items"]) == 1


# ---------------------------------------------------------------------------------------------- #
# Train trên laptop: nút gửi yêu cầu, tiến trình, mất liên lạc, huỷ, cảnh báo

def _iso(seconds_ago=0):
    from datetime import datetime, timedelta
    return (datetime.now().astimezone() - timedelta(seconds=seconds_ago)).isoformat(timespec="seconds")


def _write(app, name, data):
    import json
    from app.repositories.registered_item_repository import RegisteredItemRepository as Repo
    path = os.path.join(Repo.models_root(app.instance_path), name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)


def _view(client):
    r = client.get("/items/train.json")
    assert r.status_code == 200
    return r.get_json()


def _post(client, url):
    return client.post(url, headers={"X-Requested-With": "fetch"})


def _alerts(app, title):
    from app.models import Alert
    with app.app_context():
        return Alert.query.filter(Alert.title == title).count()


def test_train_request_progress_lost_and_done(app, client, reg):
    key = reg.register("Train hộp xanh", BLUE)
    v = _view(client)
    assert v["phase"] == "none" and v["can_request"] and v["active_count"] == 1
    assert v["pending_change"] and v["untrained"] == [key] and not v["laptop"]["online"]

    r = _post(client, "/items/train")
    assert r.status_code == 200 and "Laptop đang tắt" in r.get_json()["message"]
    v = _view(client)
    req_id = v["request"]["id"]
    assert v["phase"] == "requested" and v["request"]["items"] == [key] and not v["can_request"]
    assert _post(client, "/items/train").status_code == 409          # đã có yêu cầu đang chờ

    _write(app, "laptop_agent.json", {"host": "LAPTOP", "last_seen": _iso(), "busy": False})
    v = _view(client)
    assert v["laptop"]["online"] and "Laptop đã thấy yêu cầu" in v["message"]

    status = {"state": "running", "generation": "g1", "request_id": req_id, "started_at": _iso(60),
              "heartbeat": _iso(), "items": [key], "step": "train epoch 5/20",
              "progress": {"percent": 40, "epoch": 5, "epochs": 20, "eta_s": 600}}
    _write(app, "train_status.json", status)
    v = _view(client)
    assert v["phase"] == "running" and v["percent"] == 40 and v["progress"]["epoch"] == 5
    assert v["item_names"] == {key: "Train hộp xanh"} and v["can_cancel"] and not v["pending_change"]
    with app.app_context():
        assert reg.svc.describe(reg.svc.get(key))[0] == "training"
        assert reg.svc.check_train_events() is None                   # đang chạy bình thường: im

        # laptop tắt / mất mạng: cả trạng thái lẫn nhịp tim đều cũ
        _write(app, "train_status.json", dict(status, heartbeat=_iso(600)))
        _write(app, "laptop_agent.json", {"host": "LAPTOP", "last_seen": _iso(600)})
        assert reg.svc.train_view()["phase"] == "lost"
        assert reg.svc.check_train_events() == "lost"
        assert reg.svc.check_train_events() is None                   # báo một lần
    assert _alerts(app, "Mất liên lạc với laptop đang train") == 1

    # nhịp tim laptop có lại (dù trạng thái chưa kịp gửi): hết "mất liên lạc"
    _write(app, "laptop_agent.json", {"host": "LAPTOP", "last_seen": _iso(), "busy": True})
    with app.app_context():
        assert reg.svc.check_train_events() == "running"
    assert _alerts(app, "Laptop kết nối lại") == 1

    _write(app, "train_status.json", dict(status, state="done", finished_at=_iso(), reason="Đạt: S04 91/94 @ 0.5.",
                                          progress={"percent": 100}))
    v = _view(client)
    assert v["phase"] == "done" and v["percent"] == 100 and v["can_request"]
    with app.app_context():
        assert reg.svc.check_train_events() == "done"
        assert reg.svc.check_train_events() is None
    assert _alerts(app, "Laptop train xong") == 1


def test_train_queue_cancel_and_failed(app, client, reg):
    key = reg.register("Train hộp đỏ", RED)
    assert _post(client, "/items/train").status_code == 200
    first = _view(client)["request"]["id"]
    _write(app, "train_status.json", {"state": "running", "generation": "g2", "request_id": first,
                                      "started_at": _iso(), "heartbeat": _iso(), "items": [key]})
    import time
    time.sleep(1.1)                                                   # mã yêu cầu theo giây
    r = _post(client, "/items/train")                                 # đăng ký thêm vật giữa lúc train
    assert r.status_code == 200 and "xếp hàng" in r.get_json()["message"]
    v = _view(client)
    assert v["phase"] == "running" and v["queued"] and not v["can_request"]
    assert _post(client, "/items/train").status_code == 409

    r = _post(client, "/items/train/cancel")
    assert r.status_code == 200
    with app.app_context():
        req = reg.svc.train_request()
    assert req["cancel_id"] == req["id"] != first and req["cancel_running"] == first
    v = _view(client)
    assert v["cancel_requested"] and not v["can_cancel"]
    assert _post(client, "/items/train/cancel").status_code == 409

    _write(app, "train_status.json", {"state": "failed", "generation": "g2", "request_id": first,
                                      "started_at": _iso(), "finished_at": _iso(), "items": [key],
                                      "reason": "5 món mẫu tụt còn 88/94 trên S04 (cần 90). Pi giữ model cũ.",
                                      "per_item": {key: "Model chưa nhận ổn vật này."}})
    with app.app_context():
        item = reg.svc.get(key)
        assert reg.svc.describe(item)[0] == "failed"
        assert reg.svc.check_train_events() == "failed"
    assert _alerts(app, "Train trên laptop chưa đạt") == 1
    page = client.get(f"/items/{key}").get_data(as_text=True)
    assert "Gửi laptop train" in page                                 # nút ở trang thông tin vật


def test_train_request_needs_items_and_feature(app, client, reg):
    assert _post(client, "/items/train").status_code == 409           # chưa có vật nào
    reg.register("Train hộp xanh lá", GREEN)
    reg.set_enabled(False)
    r = _post(client, "/items/train")
    assert r.status_code == 409 and "đang tắt" in r.get_json()["message"]
