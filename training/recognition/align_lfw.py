"""
Align ảnh LFW về 112×112 theo đúng pipeline của app (RetinaFace ONNX → 5 điểm
mốc → similarity transform về mẫu ArcFace), lưu ra thư mục mới cùng cấu trúc.

Vì sao cần: ảnh train CASIA-WebFace đã được align 112×112 theo mẫu ArcFace
(mắt ở y ≈ 51). LFW deepfunneled là ảnh 250×250 chưa align; `evaluate_lfw.py`
cũ chỉ center-crop 150 rồi resize, nên mặt lệch vị trí và tỉ lệ so với lúc
train, số LFW bị kéo xuống. Align bằng chính RetinaFace của app thì số LFW đo
đúng thứ mà tủ khoá chạy thật.

Usage (từ thư mục training):
    python -m recognition.align_lfw \
        --lfw_dir recognition/data/lfw \
        --out_dir recognition/data/lfw_aligned

Ảnh không tìm được mặt thì rơi về center-crop 150 → 112 (cách cũ) và được ghi
vào `align_report.json` trong out_dir.
"""

import argparse
import json
import os
from math import ceil

import cv2
import numpy as np
import onnxruntime as ort

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_DET = os.path.join(REPO, "app", "static", "models", "retinaface_mobile.onnx")

# Giống hệt AIService (app/services/ai_service.py)
INPUT_SIZE = 640
VARIANCE = (0.1, 0.2)
RGB_MEAN = np.array([104.0, 117.0, 123.0], dtype=np.float32)
REF_LANDMARKS = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)


def make_priors():
    min_sizes = [[16, 32], [64, 128], [256, 512]]
    steps = [8, 16, 32]
    anchors = []
    for k, step in enumerate(steps):
        f = ceil(INPUT_SIZE / step)
        for i in range(f):
            for j in range(f):
                for ms in min_sizes[k]:
                    anchors.append([(j + 0.5) * step / INPUT_SIZE,
                                    (i + 0.5) * step / INPUT_SIZE,
                                    ms / INPUT_SIZE, ms / INPUT_SIZE])
    return np.array(anchors, dtype=np.float32)


def detect(session, priors, rgb, min_conf):
    """Trả list (score, box[x1,y1,x2,y2], landmarks[5,2]) theo pixel."""
    h, w = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    img = cv2.resize(bgr, (INPUT_SIZE, INPUT_SIZE)).astype(np.float32) - RGB_MEAN
    cls_out, loc, ldm = session.run(None, {"input": img.transpose(2, 0, 1)[None]})
    scores = cls_out[0, :, 1]
    mask = scores > min_conf
    if not mask.any():
        return []
    loc, ldm, p = loc[0][mask], ldm[0][mask], priors[mask]
    scores = scores[mask]
    cx = p[:, 0] + loc[:, 0] * VARIANCE[0] * p[:, 2]
    cy = p[:, 1] + loc[:, 1] * VARIANCE[0] * p[:, 3]
    bw = p[:, 2] * np.exp(loc[:, 2] * VARIANCE[1])
    bh = p[:, 3] * np.exp(loc[:, 3] * VARIANCE[1])
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
    pts = (ldm.reshape(-1, 5, 2) * VARIANCE[0] * p[:, None, 2:4] + p[:, None, :2])
    boxes[:, 0::2] *= w
    boxes[:, 1::2] *= h
    pts[..., 0] *= w
    pts[..., 1] *= h
    # NMS
    order = scores.argsort()[::-1]
    keep = []
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[1:][iou <= 0.4]
    return [(float(scores[i]), boxes[i], pts[i]) for i in keep]


def align(rgb, landmarks, size=112):
    M, _ = cv2.estimateAffinePartial2D(landmarks.astype(np.float32),
                                       REF_LANDMARKS, method=cv2.LMEDS)
    if M is None:
        return None
    return cv2.warpAffine(rgb, M, (size, size), borderValue=0)


def center_crop(rgb, crop=150, size=112):
    h, w = rgb.shape[:2]
    y0, x0 = (h - crop) // 2, (w - crop) // 2
    return cv2.resize(rgb[y0:y0 + crop, x0:x0 + crop], (size, size),
                      interpolation=cv2.INTER_AREA)


def main(args):
    session = ort.InferenceSession(args.det_model, providers=["CPUExecutionProvider"])
    priors = make_priors()
    people = sorted(d for d in os.listdir(args.lfw_dir)
                    if os.path.isdir(os.path.join(args.lfw_dir, d)))
    report = {"total": 0, "aligned": 0, "low_conf": 0, "fallback": []}

    for n, person in enumerate(people):
        src_dir = os.path.join(args.lfw_dir, person)
        dst_dir = os.path.join(args.out_dir, person)
        os.makedirs(dst_dir, exist_ok=True)
        for name in sorted(os.listdir(src_dir)):
            dst = os.path.join(dst_dir, name)
            report["total"] += 1
            bgr = cv2.imread(os.path.join(src_dir, name))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            faces = detect(session, priors, rgb, 0.6)
            if not faces:
                faces = detect(session, priors, rgb, 0.1)
                if faces:
                    report["low_conf"] += 1
            out = None
            if faces:
                # LFW: người cần nhận nằm giữa ảnh → chọn mặt gần tâm nhất
                c = np.array([w / 2, h / 2])
                best = min(faces, key=lambda f: np.linalg.norm(
                    (f[1][:2] + f[1][2:]) / 2 - c))
                out = align(rgb, best[2])
            if out is None:
                out = center_crop(rgb)
                report["fallback"].append(f"{person}/{name}")
            else:
                report["aligned"] += 1
            cv2.imwrite(dst, cv2.cvtColor(out, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
        if (n + 1) % 500 == 0:
            print(f"[align] {n + 1}/{len(people)} người, {report['total']} ảnh")

    with open(os.path.join(args.out_dir, "align_report.json"), "w",
              encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[align] Xong: {report['aligned']}/{report['total']} ảnh align bằng "
          f"RetinaFace ({report['low_conf']} ảnh phải hạ ngưỡng 0,1), "
          f"{len(report['fallback'])} ảnh dùng center-crop.")


def parse_args():
    p = argparse.ArgumentParser(description="Align LFW bằng RetinaFace của app")
    p.add_argument("--lfw_dir", default="recognition/data/lfw")
    p.add_argument("--out_dir", default="recognition/data/lfw_aligned")
    p.add_argument("--det_model", default=DEFAULT_DET)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
