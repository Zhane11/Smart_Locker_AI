"""Xác minh món mẫu cho ngăn chung: hộp YOLO nào không phải đúng 5 món mẫu (bút khác hãng, sổ khác, hộp
kẹp/hộp ghim hãng khác...) thì không được đếm. Tính năng thêm, MẶC ĐỊNH TẮT.

YOLO chỉ biết LOẠI đồ nên món cùng loại khác hãng vẫn bị đếm. Mỗi hộp YOLO được cắt ra (che phần món nhỏ
hơn nằm đè lên) và phải qua đủ 3 cổng của đúng lớp đó:
    1. bộ phân loại hồi quy logistic trên DINOv3-small + histogram màu HSV
    2. độ giống (cosine DINOv3) với kho món mẫu
    3. số cặp điểm khớp XFeat với 24 ảnh mẫu
Ngưỡng chọn trên phiên S04 cho cả 3 cổng cùng giữ 97% món mẫu (training/objects/doi_chieu_cv3.py; chấm chéo:
loại 34/34 món khác hãng đã thấy, giữ 287/303 món mẫu; sản phẩm chưa từng thấy: sổ cam 4/5, bút 10/12,
hộp kẹp 10/10, hộp ghim 4/7). Model xuất bằng training/objects/export_xac_minh.py.

Hộp bị loại bị bỏ khỏi số đếm; bước so với ảnh khay trống thấy vùng đó chưa được giải thích nên báo vật lạ
như mọi vật lạ khác. Lỗi bất kỳ (thiếu model DINOv3/XFeat, ảnh hỏng) thì giữ nguyên mọi hộp như khi tắt.

Bật: Cấu hình hệ thống, khoá `tray_verify_enabled` = 1. Env `DISABLE_TRAY_VERIFY=1` ép tắt.
Cần model DINOv3 + XFeat của tính năng đăng ký vật (app/static/models/registration/, chép tay lên Pi).
"""
import json
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from app.services import item_recognizer as ir

CONFIG_KEY = "tray_verify_enabled"
MODEL_DIR = Path(__file__).resolve().parents[1] / "static" / "models" / "verify_5mon"
CLASSES = ("but_bi", "so_tay", "bang_keo", "kep_giay", "hop_ghim")
OCCLUDE_KEEP = 0.35     # che phần món nhỏ hơn đè lên, nhưng còn dưới 35% thì thôi không che
MIN_CROP = 12


def color_hist(bgr, mask):
    """40 chiều: 18 bin hue ở độ bão hoà vừa, 18 bin ở bão hoà cao, 4 mức sáng của điểm ảnh xám; căn bậc hai."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sel = mask > 0
    h, s, v = hsv[..., 0][sel], hsv[..., 1][sel], hsv[..., 2][sel]
    if len(h) == 0:
        return np.zeros(40, np.float32)
    col = s >= 50
    hh = np.zeros(36, np.float32)
    for k, smask in enumerate([(s >= 50) & (s < 130), s >= 130]):
        hh[k * 18:(k + 1) * 18] = np.bincount((h[smask].astype(int) * 18) // 180, minlength=18)[:18]
    gray = np.bincount(np.minimum(v[~col].astype(int) // 64, 3), minlength=4)[:4].astype(np.float32)
    return np.sqrt(np.concatenate([hh, gray]) / max(1, len(h)))


def _fill(poly, shape):
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(poly, np.float32)).astype(np.int32)], 255)
    return m


def item_mask(poly, others, shape):
    """Mặt nạ một món, bỏ phần các món NHỎ HƠN nằm đè lên (món nhỏ thường nằm trên món to)."""
    m = _fill(poly, shape)
    area = abs(cv2.contourArea(np.asarray(poly, np.float32)))
    full = int((m > 0).sum())
    out = m.copy()
    for o in others:
        if abs(cv2.contourArea(np.asarray(o, np.float32))) < area:
            out[_fill(o, shape) > 0] = 0
    return out if (out > 0).sum() >= OCCLUDE_KEEP * full else m


class ItemVerifyService:
    _lock = threading.Lock()
    _model = None           # {"rec": ItemRecognizer, "cls": {name: {...}}}
    _model_key = None
    _load_error = None
    cache_dir = None        # instance/tray_verify (TrayCameraService đặt khi khởi động)

    # ------------------------------------------------------------------ #
    #  Bật / tắt, sẵn sàng
    # ------------------------------------------------------------------ #

    @staticmethod
    def enabled():
        if os.environ.get("DISABLE_TRAY_VERIFY") == "1":
            return False
        try:
            from app.services.system_config_service import SystemConfigService
            return str(SystemConfigService.get_value(CONFIG_KEY, "0")).strip() == "1"
        except Exception:
            return False

    @classmethod
    def set_enabled(cls, on, admin):
        """Bật/tắt từ trang Cấu hình. Trả (ok, message)."""
        from app.services.access_log_service import AccessLogService
        from app.services.system_config_service import SystemConfigService
        if on and not cls.files_ready():
            return False, ("Chưa bật được: thiếu model DINOv3/XFeat (app/static/models/registration/) "
                           "hoặc model xác minh (app/static/models/verify_5mon/).")
        ok, message = SystemConfigService.set_value(CONFIG_KEY, "1" if on else "0")
        if not ok:
            return False, message
        label = "bật" if on else "tắt"
        AccessLogService.write(admin, None, "WEB", "SUCCESS",
                               f"Admin {admin.username} {label} xác minh món mẫu ngăn chung")
        if on:
            cls.warmup()
            return True, ("Đã bật xác minh món mẫu. Lần đầu Pi cần khoảng nửa phút để nạp model; "
                          "từ lượt chụp khay sau, món khác hãng không được đếm và bị báo vật lạ.")
        return True, "Đã tắt xác minh món mẫu. Số đếm ngăn chung lấy thẳng từ YOLO như trước."

    @staticmethod
    def files_ready():
        return (MODEL_DIR / "verify.npz").is_file() and (MODEL_DIR / "meta.json").is_file() \
            and ir.models_available()

    @classmethod
    def status(cls):
        return {"enabled": cls.enabled(), "files_ready": cls.files_ready(),
                "loaded": cls._model is not None, "error": cls._load_error}

    # ------------------------------------------------------------------ #
    #  Nạp model (một lần; XFeat của ảnh mẫu lưu đệm ra đĩa)
    # ------------------------------------------------------------------ #

    @classmethod
    def _load(cls):
        key = (MODEL_DIR / "verify.npz").stat().st_mtime_ns
        with cls._lock:
            if cls._model is not None and cls._model_key == key:
                return cls._model
            started = time.time()
            meta = json.loads((MODEL_DIR / "meta.json").read_text(encoding="utf-8"))
            z = np.load(MODEL_DIR / "verify.npz")
            rec = ir.ItemRecognizer(threads=2)
            classes = {}
            for name in CLASSES:
                spec = meta["classes"][name]
                classes[name] = {
                    "w": z[f"{name}_w"], "b": float(z[f"{name}_b"]),
                    "mu": z[f"{name}_mu"], "sd": z[f"{name}_sd"],
                    "bank": z[f"{name}_bank"].astype(np.float32),
                    "thr_score": float(spec["thr_score"]), "thr_cos": float(spec["thr_cos"]),
                    "thr_inliers": int(spec["thr_inliers"]),
                    "xfeat": cls._gallery_xfeat(rec, name, key),
                }
            cls._model, cls._model_key, cls._load_error = {"rec": rec, "cls": classes}, key, None
            print(f"[ItemVerify] Đã nạp lớp xác minh món mẫu ({time.time() - started:.1f} s)")
            return cls._model

    @classmethod
    def _gallery_xfeat(cls, rec, name, key):
        cache = Path(cls.cache_dir) / f"xfeat_{name}_{key}.npz" if cls.cache_dir else None
        if cache is not None and cache.is_file():
            return ir.load_enrollment(cache)["xfeat"]
        crops = []
        for png in sorted((MODEL_DIR / "gallery").glob(f"{name}_*.png")):
            rgba = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
            crops.append(rgba[..., :3].copy())
        feats = []
        for bgr in crops:                       # như ItemRecognizer.enroll: 4 hướng xoay mỗi ảnh
            for rot in ir.XF_ROTS:
                feats.append(rec.local(bgr if rot is None else cv2.rotate(bgr, rot)))
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            for old in cache.parent.glob(f"xfeat_{name}_*.npz"):
                old.unlink()
            ir.save_enrollment(cache, {"emb": np.zeros((0, 768), np.float32), "xfeat": feats})
        return feats

    @classmethod
    def warmup(cls):
        """Nạp model ở luồng nền để lượt chụp đầu không phải chờ (lần đầu trên Pi tính XFeat ảnh mẫu)."""
        if not (cls.enabled() and cls.files_ready()):
            return

        def run():
            try:
                cls._load()
            except Exception as exc:
                cls._load_error = repr(exc)
                print(f"[ItemVerify] Không nạp được: {exc!r}")
        threading.Thread(target=run, daemon=True, name="item-verify-warmup").start()

    # ------------------------------------------------------------------ #
    #  Xác minh
    # ------------------------------------------------------------------ #

    @classmethod
    def check(cls, frame, det, others):
        """(đạt, chi tiết) cho một hộp YOLO trên ảnh 800×600. Lớp ngoài 5 món mẫu thì luôn đạt."""
        name = det.get("name")
        model = cls._load()
        spec = model["cls"].get(name)
        if spec is None:
            return True, None
        b, m = ir.crop_region(frame, item_mask(det["poly"], others, frame.shape))
        if b is None or b.shape[0] < MIN_CROP or b.shape[1] < MIN_CROP:
            return True, None
        rec = model["rec"]
        r = ir.rotmask(b, m)
        e = rec.embed([r, cv2.rotate(r, cv2.ROTATE_180)]).mean(0)
        e = e / np.linalg.norm(e)
        x = np.concatenate([e, 2.0 * color_hist(b, m)]).astype(np.float32)
        z = (x - spec["mu"]) / spec["sd"]
        score = float(1 / (1 + np.exp(-(z @ spec["w"] + spec["b"]))))
        cos = float((spec["bank"] @ e).max())
        inl = 0
        if score >= spec["thr_score"] and cos >= spec["thr_cos"]:
            kd = rec.local(b)
            for kg, dg in spec["xfeat"]:
                inl = max(inl, ir.XFeatOnnx.inliers(kd[0], kd[1], kg, dg))
                if inl >= spec["thr_inliers"]:
                    break
        ok = score >= spec["thr_score"] and cos >= spec["thr_cos"] and inl >= spec["thr_inliers"]
        return ok, {"score": round(score, 3), "cos": round(cos, 3), "inliers": int(inl)}

    @classmethod
    def split(cls, frame, detections):
        """(giữ, bị loại) trên ảnh model 800×600. Lỗi thì giữ hết."""
        try:
            kept, rejected = [], []
            for det in detections:
                others = [o["poly"] for o in detections if o is not det]
                ok, info = cls.check(frame, det, others)
                if ok:
                    kept.append(det)
                else:
                    rejected.append(dict(det, verify=info))
            return kept, rejected
        except Exception as exc:
            cls._load_error = repr(exc)
            print(f"[ItemVerify] Lỗi xác minh, giữ nguyên số đếm YOLO: {exc!r}")
            return list(detections), []
