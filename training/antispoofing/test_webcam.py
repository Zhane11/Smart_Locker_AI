"""
Test anti-spoofing model qua webcam trực tiếp — chạy trên PC (Windows).

Pipeline: webcam frame -> RetinaFace detect (bbox+landmarks)
        -> expand bbox (crop_scale=1.4, khớp lúc train antispoof)
        -> resize 112x112 -> MiniFASNet v3 (antispoof.onnx) -> live/spoof + score

Cach chay (trong venv Flask co san opencv-python + onnxruntime):
    cd D:\\DoAn\\Smart_Locker_AI
    venv\\Scripts\\activate
    python training\\antispoofing\\test_webcam.py

Phim tat:
    q       - thoat
    +  / -  - tang / giam threshold (mac dinh 0.87, khop v3 dang deploy)

Luu y: model dang test la v3 epoch 17 (input 112x112). Tren toan bo
66.990 anh test: ACER 7.02% @ threshold 0.870, APCER 8.88%, BPCER 5.16%.
Threshold 0.5 KHONG dung duoc. Threshold 0.98 la cua v2 cu da bo — de
nham gia tri do thi mat that cung bi bao SPOOF, vi P(live) trung vi cua
mat that chi khoang 0.95.

Ky vong khi chay: mat that P(live) quanh 0.95, dien thoai va anh in
quanh 0.05. Rieng man hinh may tinh (PC) van lot khoang 38% — day la
han che da do va da ghi trong CLAUDE.md, khong phai loi cua script nay.
"""

import argparse
import os
import time
from math import ceil

import cv2
import numpy as np
import onnxruntime as ort

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_DIR = os.path.join(BASE_DIR, "app", "static", "models")

RETINAFACE_PATH = os.path.join(MODEL_DIR, "retinaface_mobile.onnx")
ANTISPOOF_PATH = os.path.join(MODEL_DIR, "antispoof.onnx")

DET_INPUT_SIZE = 640
DET_CONF_THRESHOLD = 0.8  # tang tu 0.6 -> 0.8 de bot false-positive (quat, do vat...)
DET_NMS_THRESHOLD = 0.4

# Lam muot bbox + live_prob qua nhieu frame (giam giat/rung)
SMOOTH_ALPHA_BOX = 0.4     # cang nho cang muot nhung cang tre
SMOOTH_ALPHA_PROB = 0.3
MAX_MISSED_FRAMES = 5      # mat mat qua N frame lien tiep -> reset smoothing
RGB_MEAN = np.array([104.0, 117.0, 123.0], dtype=np.float32)
VARIANCE = [0.1, 0.2]

ANTISPOOF_INPUT_SIZE = 112  # v2 train voi input_size=112 (v1 la 80)
CROP_SCALE = 1.4  # khop voi FaceCropper luc train (data/dataset.py)

# Noi luu anh khi bam phim 's' — dung de chan doan khi ket qua bat thuong
CAPTURE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "webcam_captures")


def generate_priors(input_size=DET_INPUT_SIZE):
    min_sizes = [[16, 32], [64, 128], [256, 512]]
    steps = [8, 16, 32]
    anchors = []
    for k, step in enumerate(steps):
        fh = ceil(input_size / step)
        fw = ceil(input_size / step)
        for i in range(fh):
            for j in range(fw):
                for ms in min_sizes[k]:
                    cx = (j + 0.5) * step / input_size
                    cy = (i + 0.5) * step / input_size
                    sx = ms / input_size
                    sy = ms / input_size
                    anchors.append([cx, cy, sx, sy])
    return np.array(anchors, dtype=np.float32)


def decode_boxes(loc, priors):
    v0, v1 = VARIANCE
    cx = priors[:, 0] + loc[:, 0] * v0 * priors[:, 2]
    cy = priors[:, 1] + loc[:, 1] * v0 * priors[:, 3]
    w = priors[:, 2] * np.exp(loc[:, 2] * v1)
    h = priors[:, 3] * np.exp(loc[:, 3] * v1)
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2
    return np.stack([x1, y1, x2, y2], axis=1)


def nms(boxes, scores, thresh):
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        ids = np.where(iou <= thresh)[0]
        order = order[ids + 1]
    return keep


def detect_faces(bgr_frame, det_session, priors):
    h_orig, w_orig = bgr_frame.shape[:2]
    img = cv2.resize(bgr_frame, (DET_INPUT_SIZE, DET_INPUT_SIZE))
    img = img.astype(np.float32) - RGB_MEAN
    img = img.transpose(2, 0, 1)[None]

    cls_out, bbox_out, _ = det_session.run(None, {"input": img})
    scores = cls_out[0, :, 1]

    mask = scores > DET_CONF_THRESHOLD
    if not mask.any():
        return []

    boxes = decode_boxes(bbox_out[0], priors)
    scores = scores[mask]
    boxes = boxes[mask]

    keep = nms(boxes, scores, DET_NMS_THRESHOLD)
    boxes = boxes[keep]
    scores = scores[keep]

    boxes[:, 0::2] *= w_orig
    boxes[:, 1::2] *= h_orig

    results = []
    for i in range(len(boxes)):
        x1, y1, x2, y2 = boxes[i]
        results.append((int(x1), int(y1), int(x2), int(y2), float(scores[i])))
    return results


def pick_best_face(faces):
    """Chi lay 1 mat — mat lon nhat (gan camera nhat), giong ai_service.py.
    Tranh ve nhieu khung khi detect nham vat khac (quat, do vat...)."""
    if not faces:
        return None
    return max(faces, key=lambda f: (f[2] - f[0]) * (f[3] - f[1]))


def expand_bbox(x1, y1, x2, y2, img_shape, scale=CROP_SCALE):
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = (x2 - x1) * scale, (y2 - y1) * scale
    side = max(w, h)
    nx1 = int(max(0, cx - side / 2))
    ny1 = int(max(0, cy - side / 2))
    nx2 = int(min(img_shape[1], cx + side / 2))
    ny2 = int(min(img_shape[0], cy + side / 2))
    return nx1, ny1, nx2, ny2


def check_liveness(crop_bgr, antispoof_session):
    """Return (live_prob, spoof_prob)."""
    img = cv2.resize(crop_bgr, (ANTISPOOF_INPUT_SIZE, ANTISPOOF_INPUT_SIZE))
    img = img.astype(np.float32) / 255.0
    img = img.transpose(2, 0, 1)[None]
    logits = antispoof_session.run(None, {"input": img})[0][0]
    ex = np.exp(logits - logits.max())
    probs = ex / ex.sum()
    return float(probs[0]), float(probs[1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.87,
                         help="live_prob >= threshold => LIVE "
                              "(mac dinh 0.87, khop AIService.SPOOF_THRESHOLD "
                              "cua v3 dang deploy)")
    args = parser.parse_args()
    threshold = args.threshold

    if not os.path.exists(RETINAFACE_PATH):
        print(f"[!] Khong tim thay RetinaFace ONNX: {RETINAFACE_PATH}")
        return
    if not os.path.exists(ANTISPOOF_PATH):
        print(f"[!] Khong tim thay antispoof ONNX: {ANTISPOOF_PATH}")
        return

    print(f"[*] Load RetinaFace: {RETINAFACE_PATH}")
    det_session = ort.InferenceSession(RETINAFACE_PATH)
    priors = generate_priors()

    print(f"[*] Load antispoof: {ANTISPOOF_PATH}")
    antispoof_session = ort.InferenceSession(ANTISPOOF_PATH)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[!] Khong mo duoc webcam index {args.camera}")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\n[*] Nhan 'q' de thoat, '+'/'-' de chinh threshold,")
    print(f"    's' de luu khung hinh + crop vao {CAPTURE_DIR}/ (de chan doan).\n")

    prev_t = time.time()
    fps = 0.0

    # State lam muot (EMA) qua cac frame — chi 1 mat tai 1 thoi diem
    smooth_box = None       # np.array([x1,y1,x2,y2], dtype=float)
    smooth_live_prob = None
    missed_frames = 0

    # Crop moi nhat da dua vao model, de phim 's' luu ra dia
    last_crop = None
    last_live_prob = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[!] Khong doc duoc frame, dung.")
            break

        # Ban sach truoc khi ve overlay — luu ra dia phai la anh chua bi ve len
        frame_clean = frame.copy()

        faces = detect_faces(frame, det_session, priors)
        best = pick_best_face(faces)

        if best is None:
            missed_frames += 1
            if missed_frames > MAX_MISSED_FRAMES:
                smooth_box = None
                smooth_live_prob = None
        else:
            missed_frames = 0
            x1, y1, x2, y2, det_score = best
            raw_box = np.array([x1, y1, x2, y2], dtype=np.float32)

            if smooth_box is None:
                smooth_box = raw_box
            else:
                smooth_box = (SMOOTH_ALPHA_BOX * raw_box
                              + (1 - SMOOTH_ALPHA_BOX) * smooth_box)

            sx1, sy1, sx2, sy2 = smooth_box.astype(int)
            ex1, ey1, ex2, ey2 = expand_bbox(sx1, sy1, sx2, sy2, frame.shape)
            crop = frame[ey1:ey2, ex1:ex2]

            if crop.size > 0:
                live_prob, _ = check_liveness(crop, antispoof_session)
                last_crop = crop.copy()
                last_live_prob = live_prob
                if smooth_live_prob is None:
                    smooth_live_prob = live_prob
                else:
                    smooth_live_prob = (SMOOTH_ALPHA_PROB * live_prob
                                         + (1 - SMOOTH_ALPHA_PROB) * smooth_live_prob)

                is_live = smooth_live_prob >= threshold
                color = (0, 200, 0) if is_live else (0, 0, 255)
                label = "LIVE" if is_live else "SPOOF"
                text = f"{label}  live={smooth_live_prob:.3f}"

                # Chi ve 1 khung — khung crop mo rong (dung de dua vao model)
                # khong ve nua de tranh roi mat "2 khung"
                cv2.rectangle(frame, (sx1, sy1), (sx2, sy2), color, 2)
                cv2.putText(frame, text, (sx1, max(20, sy1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(1e-6, now - prev_t))
        prev_t = now
        cv2.putText(frame, f"FPS: {fps:.1f}  threshold={threshold:.3f}  "
                           f"[s]=luu anh de chan doan",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        cv2.imshow("Anti-Spoofing Test (q=quit, +/- threshold, s=save)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key in (ord("+"), ord("=")):
            threshold = min(0.999, threshold + 0.01)
        elif key in (ord("-"), ord("_")):
            threshold = max(0.01, threshold - 0.01)
        elif key == ord("s"):
            if last_crop is None:
                print("[!] Chua co crop nao — dua mat vao khung roi bam 's'.")
            else:
                os.makedirs(CAPTURE_DIR, exist_ok=True)
                stamp = time.strftime("%H%M%S")
                cname = os.path.join(
                    CAPTURE_DIR, f"crop_{stamp}_live{last_live_prob:.3f}.png")
                fname = os.path.join(
                    CAPTURE_DIR, f"frame_{stamp}_live{last_live_prob:.3f}.png")
                # PNG khong nen mat mat, tranh artifact JPEG lam sai chan doan
                cv2.imwrite(cname, last_crop)
                cv2.imwrite(fname, frame_clean)
                print(f"[+] Da luu (live={last_live_prob:.3f}):")
                print(f"    {cname}")
                print(f"    {fname}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
