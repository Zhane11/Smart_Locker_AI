"""Xuất lớp xác minh món mẫu 3 cổng (doi_chieu_cv3.py) cho app: app/static/models/verify_5mon/.

    verify.npz        trọng số hồi quy logistic, kho vector DINOv3 món mẫu (float16), ngưỡng 3 cổng của 5 lớp
    meta.json         ngưỡng, số mẫu, nguồn, cách tính đặc trưng
    gallery/*.png     24 ảnh mẫu mỗi lớp (BGRA, alpha = mặt nạ món) cho cổng khớp điểm XFeat; app tự tính
                      XFeat lần đầu rồi lưu đệm trong instance/

Kho ảnh mẫu dựng y hệt doi_chieu_mau.py (cùng thứ tự ảnh, S06 trước) để số cặp khớp giống lúc chấm.
Bản cuối train trên toàn bộ dữ liệu (train + S05, không ảnh ghép), ngưỡng chọn trên S04 giữ 97% món mẫu.

    PYTHONUTF8=1 ../../venv/Scripts/python.exe export_xac_minh.py
"""
import glob
import json
import shutil
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import doi_chieu_cv as cv  # noqa: E402
from app.services.item_recognizer import crop_region  # noqa: E402
from classes import CLASSES  # noqa: E402
from doi_chieu_cv3 import fit3  # noqa: E402
from doi_chieu_mau import GALLERY_N, item_mask, read_polys  # noqa: E402

OUT = ROOT / "app" / "static" / "models" / "verify_5mon"
DS = HERE / "dataset"
KEEP = 0.97


def crop(img, m):
    b, mm = crop_region(img, m)
    if b is None or b.shape[0] < 12 or b.shape[1] < 12:
        return None, None
    return b, mm


def gallery():
    train_imgs = sorted(p for p in glob.glob(str(DS / "yolo_B/images/train/*.jpg")) if "SYN3" not in p)
    pos_items, gal = [], defaultdict(list)
    order = np.random.default_rng(0).permutation(len(train_imgs))
    for idx in order:
        p = train_imgs[idx]
        img = cv2.imread(p)
        h, w = img.shape[:2]
        lab = read_polys(p.replace("images", "labels").rsplit(".", 1)[0] + ".txt", w, h)
        polys = [q for _c, q in lab]
        for c, q in lab:
            if c >= 5:
                continue
            m = item_mask(q, [o for o in polys if o is not q], img.shape)
            pos_items.append((p, c, m))
            if len(gal[c]) < GALLERY_N and "S06" in Path(p).name:
                b, mm = crop(img, m)
                if b is not None:
                    gal[c].append((b, mm))
    for c in range(5):
        for p, cc, m in pos_items:
            if len(gal[c]) >= GALLERY_N:
                break
            if cc == c and "S06" not in Path(p).name:
                b, mm = crop(cv2.imread(p), m)
                if b is not None:
                    gal[c].append((b, mm))
    return gal


def main():
    data, _man, test = cv.load()
    arrays, meta = {}, {"classes": {}, "keep": KEEP, "created": datetime.now().isoformat(timespec="seconds"),
                        "features": "DINOv3-small CLS+mean patch (rotmask, trung bình xoay 0/180) 768 + 2*HSV 40",
                        "nguon": "training/objects/export_xac_minh.py (doi_chieu_cv3.py)"}
    for c in range(5):
        model, bank, ts, tc, ti = fit3(data, test, c, [], KEEP)
        name = CLASSES[c]
        arrays[f"{name}_w"] = model["w"].astype(np.float32)
        arrays[f"{name}_b"] = np.array(model["b"], np.float32)
        arrays[f"{name}_mu"] = model["mu"].astype(np.float32)
        arrays[f"{name}_sd"] = model["sd"].astype(np.float32)
        arrays[f"{name}_bank"] = bank.astype(np.float16)
        meta["classes"][name] = {"thr_score": round(float(ts), 4), "thr_cos": round(float(tc), 4),
                                 "thr_inliers": int(ti), "n_bank": int(len(bank))}
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "gallery").mkdir(parents=True)
    np.savez_compressed(OUT / "verify.npz", **arrays)
    for c, crops in gallery().items():
        for i, (b, m) in enumerate(crops):
            cv2.imwrite(str(OUT / "gallery" / f"{CLASSES[c]}_{i:02d}.png"), np.dstack([b, m]))
        meta["classes"][CLASSES[c]]["n_gallery"] = len(crops)
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(meta["classes"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
