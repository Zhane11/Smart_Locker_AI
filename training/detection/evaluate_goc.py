"""Đánh giá lại RetinaFace trên WIDER_val ở KÍCH THƯỚC ẢNH GỐC (5/12/2026).

evaluate.py bóp mọi ảnh về 640x640 (không giữ tỉ lệ) trước khi đo. Ảnh WIDER rộng 1024 px nên mặt bị thu
nhỏ khoảng 1,6 lần, 2/3 số mặt còn dưới 20 px. Giao thức chuẩn của WIDER FACE và các bản cài RetinaFace
phổ biến chạy model ở kích thước gốc. Script này đo cả hai cách trên cùng checkpoint để so:

  --mode stretch640 : giống evaluate.py (và giống app: AIService resize khung camera về 640x640)
  --mode goc        : giữ nguyên kích thước ảnh

Cách tính AP giữ như evaluate.py (VOC, IoU 0,5, mọi khuôn mặt trong label.txt), cộng thêm AP theo cỡ mặt
tính trên ẢNH GỐC: với một nhóm cỡ, mặt ngoài nhóm được bỏ qua (dự đoán trùng chúng không tính FP), giống
cách WIDER FACE bỏ qua mặt không thuộc tập Easy/Medium. Không có file .mat chính thức nên KHÔNG phải
Easy/Medium/Hard chính thức (vốn chia theo độ khó phát hiện, không chỉ theo cỡ).

Chạy:  cd training
       objects\\venv_train\\Scripts\\python.exe -m detection.evaluate_goc --mode goc
"""
import argparse
import json
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from detection.data.wider_face import WiderFaceDataset
from detection.evaluate import iou_matrix, voc_ap
from detection.models import RetinaFace
from detection.utils import PriorBox, decode_bbox, nms

MEAN = np.array([104.0, 117.0, 123.0], dtype=np.float32)
# nhóm cỡ theo chiều cao mặt trên ảnh gốc (px)
NHOM = {"cao >= 64 px": (64, 1e9), "cao 32-64 px": (32, 64), "cao 16-32 px": (16, 32), "cao < 16 px": (0, 16),
        "cao >= 32 px": (32, 1e9)}


def doc_anh(ds, i):
    path = ds.img_paths[i] if hasattr(ds, "img_paths") else ds.imgs_path[i]
    return cv2.imread(path)


@torch.no_grad()
def detect(model, img, mode, device, conf=0.02, nms_t=0.4):
    h, w = img.shape[:2]
    if mode == "stretch640":
        x = cv2.resize(img, (640, 640)).astype(np.float32)
        ih, iw, sx, sy = 640, 640, w / 640, h / 640
    else:
        x = img.astype(np.float32)
        ih, iw, sx, sy = h, w, 1.0, 1.0
    t = torch.from_numpy((x - MEAN).transpose(2, 0, 1)).unsqueeze(0).to(device)
    cls, box, _ = model(t)
    sc = F.softmax(cls, dim=-1)[0, :, 1]
    pri = PriorBox((ih, iw)).forward().to(device)
    b = decode_bbox(box[0], pri) * torch.tensor([iw, ih, iw, ih], device=device, dtype=torch.float32)
    m = sc > conf
    b, sc = b[m], sc[m]
    if b.size(0) == 0:
        return np.zeros((0, 5), np.float32)
    k = nms(b, sc, threshold=nms_t)
    d = np.hstack([b[k].cpu().numpy(), sc[k].cpu().numpy()[:, None]]).astype(np.float32)
    d[:, [0, 2]] *= sx
    d[:, [1, 3]] *= sy
    return d


def ap_nhom(dets, gts, lo, hi, iou_t=0.5):
    """AP chỉ tính mặt có chiều cao trong [lo, hi); mặt khác bị bỏ qua."""
    rows = []
    n_gt = 0
    for i, (d, g) in enumerate(zip(dets, gts)):
        hgt = g[:, 3] - g[:, 1] if len(g) else np.zeros(0)
        care = (hgt >= lo) & (hgt < hi)
        n_gt += int(care.sum())
        for r in d:
            rows.append((r[4], i, r[:4]))
    rows.sort(key=lambda x: -x[0])
    used = [np.zeros(len(g), bool) for g in gts]
    tp, fp = [], []
    for s, i, bx in rows:
        g = gts[i]
        if len(g) == 0:
            tp.append(0); fp.append(1); continue
        hgt = g[:, 3] - g[:, 1]
        care = (hgt >= lo) & (hgt < hi)
        ious = iou_matrix(bx[None].astype(np.float32), g)[0]
        j = int(np.argmax(ious))
        if ious[j] >= iou_t:
            if not care[j]:
                continue  # trùng mặt bị bỏ qua: không tính
            if not used[i][j]:
                used[i][j] = True; tp.append(1); fp.append(0); continue
        # dự đoán không khớp mặt nào: nếu là mặt cỡ ngoài nhóm thì đã continue ở trên
        # dự đoán quá nhỏ/lớn so với nhóm mà không trùng mặt nào: chỉ tính FP khi cỡ hộp nằm trong nhóm
        bh = bx[3] - bx[1]
        if lo * 0.5 <= bh < hi * 2:
            tp.append(0); fp.append(1)
    tp, fp = np.cumsum(tp), np.cumsum(fp)
    rec = tp / max(n_gt, 1)
    prec = tp / np.clip(tp + fp, 1e-9, None)
    return float(voc_ap(rec, prec)), n_gt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="detection/work_dirs/retinaface_best.pth")
    ap.add_argument("--data_root", default="detection/data")
    ap.add_argument("--mode", choices=["goc", "stretch640"], default="goc")
    ap.add_argument("--conf_thresh", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save_dir", default="detection/export/eval_results")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.checkpoint, map_location=dev, weights_only=False)
    model = RetinaFace(ck["cfg"]).to(dev).eval()
    model.load_state_dict(ck["model"])
    ds = WiderFaceDataset(label_path=os.path.join(a.data_root, "val", "label.txt"),
                          img_dir=os.path.join(a.data_root, "WIDER_val", "images"), preproc=None)
    n = len(ds) if not a.limit else a.limit
    dets, gts = [], []
    for i in range(n):
        img, tg = ds[i]
        if isinstance(img, torch.Tensor):
            raise SystemExit("dataset trả tensor, cần ảnh gốc")
        g = tg[:, :4].astype(np.float32) if len(tg) else np.zeros((0, 4), np.float32)
        dets.append(detect(model, img, a.mode, dev))
        gts.append(g)
        if i % 500 == 0:
            print(f"  {i}/{n}", flush=True)

    kq = {"checkpoint": a.checkpoint, "mode": a.mode, "n_images": n,
          "n_gt": int(sum(len(g) for g in gts))}
    kq["AP_all"], _ = ap_nhom(dets, gts, 0, 1e9)
    # điểm vận hành
    tp = fp = 0
    for d, g in zip(dets, gts):
        d = d[d[:, 4] >= a.conf_thresh]
        used = np.zeros(len(g), bool)
        for r in d[np.argsort(-d[:, 4])]:
            if len(g):
                ious = iou_matrix(r[None, :4], g)[0]; j = int(np.argmax(ious))
                if ious[j] >= 0.5 and not used[j]:
                    used[j] = True; tp += 1; continue
            fp += 1
    kq["operating_point"] = {"conf": a.conf_thresh, "tp": tp, "fp": fp, "fn": kq["n_gt"] - tp,
                             "precision": tp / max(tp + fp, 1), "recall": tp / max(kq["n_gt"], 1)}
    kq["AP_theo_co"] = {}
    for ten, (lo, hi) in NHOM.items():
        v, ng = ap_nhom(dets, gts, lo, hi)
        kq["AP_theo_co"][ten] = {"AP": v, "n_gt": ng}
    print(json.dumps(kq, ensure_ascii=False, indent=2))
    if not a.limit:
        os.makedirs(a.save_dir, exist_ok=True)
        out = os.path.join(a.save_dir, f"detection_metrics_retinaface_best_{a.mode}.json")
        json.dump(kq, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print("lưu", out)


if __name__ == "__main__":
    main()
