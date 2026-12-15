"""Đo MiniFASNet trên tập test CelebA-Spoof bằng ĐÚNG đường xử lý của app (5/12/2026).

evaluate.py đo trên data/celeba_cropped_test: ảnh cắt sẵn bằng FaceCropper (dataset.py), vốn lấy hộp có
DIỆN TÍCH LỚN NHẤT trong mọi anchor vượt ngưỡng 0,5 mà không qua NMS. App thì chạy
AIService.detect_faces (ngưỡng 0,6, có NMS), chọn mặt lớn nhất, rồi AIService.check_liveness
(crop vuông 1,4 lần quanh hộp). Hai cách cắt có thể khác nhau, nên script này chạy lại toàn bộ
67.170 ảnh test gốc qua chính các hàm của app và file app/static/models/antispoof.onnx.

Ảnh không tìm thấy mặt: trên tủ thì không mở được. Báo hai kiểu số: chỉ tính ảnh có mặt, và tính cả
ảnh không có mặt (mặt thật không có mặt = từ chối oan, ảnh giả không có mặt = chặn đúng).

Chạy (venv của app, có onnxruntime):
  venv\\Scripts\\python.exe training\\antispoofing\\eval_app_pipeline.py --workers 4
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

GOC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.path.join(GOC, "training", "antispoofing", "data", "celeba_spoof", "CelebA_Spoof")
OUT = os.path.join(GOC, "training", "antispoofing", "eval_results", "v3_epoch17_app_pipeline")
NGUONG = 0.870


def _init():
    os.environ.setdefault("DISABLE_CAMERA_WORKER", "1")
    sys.path.insert(0, GOC)
    global AIService, cv2
    import cv2  # noqa
    from app.services.ai_service import AIService  # noqa


def _mot(item):
    rel, lab = item
    img = cv2.imread(os.path.join(DATA, rel))
    if img is None:
        return rel, lab, -2.0, 0
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    dets = AIService.detect_faces(rgb)
    if not dets:
        return rel, lab, -1.0, 0
    best = max(dets, key=lambda d: (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][1] - d["bbox"][3]))
    _, p = AIService.check_liveness(rgb, best["bbox"])
    return rel, lab, float(p), len(dets)


def chi_so(p, y, nguong):
    """y: 0 live, 1 spoof. p: P(live); p < 0 nghĩa là không có mặt (luôn bị từ chối)."""
    live, spoof = y == 0, y == 1
    acc_live = p >= nguong
    apcer = float((acc_live & spoof).sum() / spoof.sum() * 100)
    bpcer = float((~acc_live & live).sum() / live.sum() * 100)
    return {"threshold": nguong, "n_live": int(live.sum()), "n_spoof": int(spoof.sum()),
            "apcer": apcer, "bpcer": bpcer, "acer": (apcer + bpcer) / 2,
            "tp": int((acc_live & live).sum()), "fn": int((~acc_live & live).sum()),
            "fp": int((acc_live & spoof).sum()), "tn": int((~acc_live & spoof).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    items = []
    for line in open(os.path.join(DATA, "metas", "intra_test", "test_label.txt"), encoding="utf-8"):
        rel, _ = line.split()
        lab = 1 if "/spoof/" in rel else 0
        items.append((rel, lab))
    if a.limit:
        rng = np.random.default_rng(0)
        items = [items[i] for i in rng.choice(len(items), a.limit, replace=False)]

    t0 = time.time()
    with Pool(a.workers, initializer=_init) as pool:
        kq = []
        for i, r in enumerate(pool.imap(_mot, items, chunksize=64)):
            kq.append(r)
            if i % 5000 == 0:
                print(f"  {i}/{len(items)}  {time.time() - t0:.0f}s", flush=True)

    rel = np.array([r[0] for r in kq])
    y = np.array([r[1] for r in kq])
    p = np.array([r[2] for r in kq])
    nf = np.array([r[3] for r in kq])
    co = p >= 0
    res = {
        "model": "app/static/models/antispoof.onnx",
        "pipeline": "AIService.detect_faces (conf 0.6, NMS) -> mặt lớn nhất -> AIService.check_liveness",
        "n_images": len(kq),
        "khong_doc_duoc": int((p == -2).sum()),
        "khong_co_mat": {"live": int(((p == -1) & (y == 0)).sum()), "spoof": int(((p == -1) & (y == 1)).sum())},
        "nhieu_mat": int((nf > 1).sum()),
        "chi_anh_co_mat": chi_so(p[co], y[co], NGUONG),
        "tinh_ca_anh_khong_mat": chi_so(p, y, NGUONG),
        "median_plive_live": float(np.median(p[co & (y == 0)])),
        "median_plive_spoof": float(np.median(p[co & (y == 1)])),
        "seconds": round(time.time() - t0),
    }
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if not a.limit:
        os.makedirs(OUT, exist_ok=True)
        json.dump(res, open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        np.savez_compressed(os.path.join(OUT, "probs.npz"), path=rel, label=y, plive=p, n_faces=nf)
        print("lưu", OUT)


if __name__ == "__main__":
    main()
