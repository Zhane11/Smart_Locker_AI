"""
Trực quan hóa RetinaFace: chạy inference trên vài ảnh WIDER_val, vẽ
bounding box (xanh) + 5 điểm landmark (đỏ/vàng/xanh dương) + confidence
score, ghép thành 1 ảnh lưới (grid) để chèn trực tiếp vào báo cáo đồ án.

Usage:
    cd training
    python -m detection.visualize_detections \
        --checkpoint detection/work_dirs/retinaface_epoch_50.pth \
        --data_root detection/data --num_images 12

Output: detection/export/report_charts/detection_samples_<tag>.png
"""

import argparse
import os
import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from detection.models import RetinaFace
from detection.utils import PriorBox, decode_bbox, decode_landmarks, nms


RGB_MEAN = np.array([104.0, 117.0, 123.0], dtype=np.float32)

# Màu landmark theo thứ tự: mắt trái, mắt phải, mũi, miệng trái, miệng phải
LANDMARK_COLORS = [
    (0, 0, 255),    # đỏ — mắt trái
    (0, 255, 255),  # vàng — mắt phải
    (255, 0, 255),  # tím — mũi
    (255, 0, 0),    # xanh dương — miệng trái
    (0, 255, 0),    # xanh lá — miệng phải
]


@torch.no_grad()
def detect_one(model, img_bgr, priors, img_dim, conf_thresh, nms_thresh, device):
    """Chạy inference trên 1 ảnh, trả về boxes/landmarks/scores theo pixel
    coords của ảnh đã resize (img_dim × img_dim)."""
    img_resized = cv2.resize(img_bgr, (img_dim, img_dim))
    img_in = img_resized.astype(np.float32) - RGB_MEAN
    img_in = img_in.transpose(2, 0, 1)
    img_tensor = torch.from_numpy(img_in).unsqueeze(0).to(device)

    cls_pred, bbox_pred, ldm_pred = model(img_tensor)
    cls_pred = F.softmax(cls_pred, dim=-1)

    scores = cls_pred[0, :, 1]
    boxes = decode_bbox(bbox_pred[0], priors) * img_dim
    landmarks = decode_landmarks(ldm_pred[0], priors) * img_dim

    mask = scores > conf_thresh
    boxes, scores, landmarks = boxes[mask], scores[mask], landmarks[mask]

    if boxes.size(0) == 0:
        return img_resized, np.zeros((0, 4)), np.zeros((0, 10)), np.zeros((0,))

    keep = nms(boxes, scores, threshold=nms_thresh)
    boxes = boxes[keep].cpu().numpy()
    scores = scores[keep].cpu().numpy()
    landmarks = landmarks[keep].cpu().numpy()

    return img_resized, boxes, landmarks, scores


def draw_detections(img, boxes, landmarks, scores):
    """Vẽ bbox xanh lá + landmark màu + score lên ảnh (in-place copy)."""
    out = img.copy()
    for box, ldm, score in zip(boxes, landmarks, scores):
        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)

        label = f"{score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, y1 - th - 6), (x1 + tw + 4, y1), (0, 255, 0), -1)
        cv2.putText(out, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

        ldm_pts = ldm.reshape(5, 2)
        for i, (lx, ly) in enumerate(ldm_pts):
            if lx <= 0 or ly <= 0:
                continue
            cv2.circle(out, (int(lx), int(ly)), 3, LANDMARK_COLORS[i], -1)

    return out


def make_grid(images, cols=4, cell_size=280):
    """Ghép list ảnh (BGR, có thể khác kích thước) thành 1 grid ảnh vuông đều."""
    n = len(images)
    rows = (n + cols - 1) // cols

    grid = np.full((rows * cell_size, cols * cell_size, 3), 255, dtype=np.uint8)

    for i, img in enumerate(images):
        r, c = divmod(i, cols)
        resized = cv2.resize(img, (cell_size, cell_size))
        grid[r * cell_size:(r + 1) * cell_size, c * cell_size:(c + 1) * cell_size] = resized

    return grid


def visualize(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Viz] Device: {device}")

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt.get("cfg", {
        "in_channels": [64, 128, 256], "out_channel": 64, "num_anchors": 2,
    })
    img_dim = args.img_dim or cfg.get("img_dim", 640)

    model = RetinaFace(cfg).to(device)
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    model.eval()
    print(f"[Viz] Loaded checkpoint: {args.checkpoint} (img_dim={img_dim})")

    priors = PriorBox((img_dim, img_dim)).forward().to(device)

    # Lấy danh sách ảnh val trực tiếp từ label.txt (không cần augment pipeline)
    label_path = os.path.join(args.data_root, "val", "label.txt")
    img_dir = os.path.join(args.data_root, "WIDER_val", "images")

    img_paths = []
    with open(label_path, "r") as f:
        for line in f:
            line = line.strip()
            if line.startswith("#"):
                img_paths.append(line[2:].strip())

    print(f"[Viz] Tìm thấy {len(img_paths)} ảnh val")

    random.seed(args.seed)
    chosen = random.sample(img_paths, min(args.num_images, len(img_paths)))

    results = []
    for rel_path in chosen:
        full_path = os.path.join(img_dir, rel_path)
        img = cv2.imread(full_path)
        if img is None:
            print(f"  [Viz] Bỏ qua (không đọc được): {full_path}")
            continue

        resized, boxes, landmarks, scores = detect_one(
            model, img, priors, img_dim, args.conf_thresh, args.nms_thresh, device,
        )
        drawn = draw_detections(resized, boxes, landmarks, scores)
        results.append(drawn)
        print(f"  [Viz] {rel_path}: {len(boxes)} khuôn mặt phát hiện")

    if not results:
        print("[Viz] Không có ảnh nào xử lý được.")
        return

    grid = make_grid(results, cols=args.cols)

    os.makedirs(args.save_dir, exist_ok=True)
    tag = os.path.splitext(os.path.basename(args.checkpoint))[0]
    out_path = os.path.join(args.save_dir, f"detection_samples_{tag}.png")
    cv2.imwrite(out_path, grid)
    print(f"[Viz] Đã lưu: {out_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Trực quan hóa detection RetinaFace")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data_root", type=str, default="detection/data")
    parser.add_argument("--save_dir", type=str, default="detection/export/report_charts")
    parser.add_argument("--img_dim", type=int, default=None)
    parser.add_argument("--num_images", type=int, default=12)
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--conf_thresh", type=float, default=0.6)
    parser.add_argument("--nms_thresh", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=42,
                        help="Seed để chọn cùng bộ ảnh mẫu mỗi lần chạy")
    return parser.parse_args()


if __name__ == "__main__":
    visualize(parse_args())
