"""
Đánh giá RetinaFace trên WIDER_val: Precision / Recall / F1 / AP,
ma trận TP/FP/FN, và Precision-Recall curve.

LƯU Ý QUAN TRỌNG: Đây là protocol đánh giá TỰ VIẾT (simplified), KHÔNG PHẢI
official WIDER FACE benchmark script (evaluation/matlab hoặc widerface-evaluate
Cython). Khác biệt chính:
    - WIDER FACE official chia Easy/Medium/Hard theo SỰ KIỆN (event category)
      được gán sẵn trong file annotation gốc. Ở đây không có thông tin đó nên
      dùng PROXY dựa trên diện tích khuôn mặt (pixel²) sau khi resize về
      img_dim × img_dim — nhỏ hơn ~ khó hơn, giống ý tưởng gốc nhưng không
      tương đương chính xác 3 subset chuẩn.
    - Matching: greedy IoU >= 0.5, 1 GT chỉ match 1 prediction tốt nhất
      (chuẩn VOC-style AP), không dùng "ignore" flag như WIDER official
      (ảnh có vùng "hard/blur/invalid" được loại trừ khỏi đánh giá).

Kết quả từ script này dùng để MINH HỌA xu hướng train tốt/xấu trong báo cáo
đồ án — không nên so sánh trực tiếp với con số AP công bố trong paper
RetinaFace gốc (dùng official protocol + backbone lớn hơn nhiều).

Usage:
    cd training
    python -m detection.evaluate --checkpoint detection/work_dirs/retinaface_epoch_50.pth \
        --data_root detection/data --conf_thresh 0.5

Output (--save_dir, default detection/export/eval_results/):
    - detection_metrics_<tag>.json   — AP, Precision/Recall/F1, confusion counts, size buckets
    - detection_pr_curve_<tag>.npz   — mảng precision/recall thô để vẽ lại sau này
    - detection_pr_curve_<tag>.png
    - detection_confusion_<tag>.png
    - detection_size_buckets_<tag>.png
"""

import argparse
import json
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from detection.models import RetinaFace
from detection.data.wider_face import WiderFaceDataset
from detection.utils import PriorBox, decode_bbox, nms


plt.rcParams.update({
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

RGB_MEAN = np.array([104.0, 117.0, 123.0], dtype=np.float32)

# Ngưỡng diện tích (pixel², trên ảnh đã resize img_dim×img_dim) để phân nhóm
# Easy/Medium/Hard theo kích thước khuôn mặt — PROXY, xem docstring ở trên.
SIZE_BUCKETS = {
    "Easy (mặt lớn, >48px)": (48 ** 2, float("inf")),
    "Medium (mặt vừa, 20-48px)": (20 ** 2, 48 ** 2),
    "Hard (mặt nhỏ, <20px)": (0, 20 ** 2),
}


# ── Eval-only transform (KHÔNG augment) ─────────────────────────


class EvalTransform:
    """Resize về img_dim×img_dim + normalize, KHÔNG random crop/flip/color jitter
    — cần thiết để kết quả đánh giá tái lập được (deterministic)."""

    def __init__(self, img_dim=640):
        self.img_dim = img_dim

    def __call__(self, img, targets):
        h, w, _ = img.shape
        img_r = cv2.resize(img, (self.img_dim, self.img_dim))
        scale_x = self.img_dim / w
        scale_y = self.img_dim / h

        if targets.size == 0:
            boxes = np.zeros((0, 4), dtype=np.float32)
        else:
            boxes = targets[:, :4].copy()
            boxes[:, 0::2] *= scale_x
            boxes[:, 1::2] *= scale_y

        img_norm = img_r.astype(np.float32) - RGB_MEAN
        img_norm = img_norm.transpose(2, 0, 1).copy()

        return torch.from_numpy(img_norm), torch.from_numpy(boxes)


def eval_collate(batch):
    imgs = torch.stack([b[0] for b in batch], 0)
    boxes = [b[1] for b in batch]
    return imgs, boxes


# ── Inference + decode ──────────────────────────────────────────


@torch.no_grad()
def run_inference(model, images, priors, img_dim, conf_thresh, nms_thresh, device):
    """Chạy model + decode + NMS cho 1 batch.

    Returns: list (per image) of np.array [K, 5] — x1,y1,x2,y2,score (pixel coords)
    """
    images = images.to(device)
    cls_pred, bbox_pred, _ = model(images)  # logits thô — model không tự softmax nữa
    cls_pred = F.softmax(cls_pred, dim=-1)

    results = []
    for i in range(images.size(0)):
        scores = cls_pred[i, :, 1]  # xác suất "face"
        boxes = decode_bbox(bbox_pred[i], priors) * img_dim  # → pixel coords

        mask = scores > conf_thresh
        boxes_f = boxes[mask]
        scores_f = scores[mask]

        if boxes_f.size(0) == 0:
            results.append(np.zeros((0, 5), dtype=np.float32))
            continue

        keep = nms(boxes_f, scores_f, threshold=nms_thresh)
        boxes_f = boxes_f[keep].cpu().numpy()
        scores_f = scores_f[keep].cpu().numpy()

        det = np.hstack([boxes_f, scores_f[:, None]]).astype(np.float32)
        results.append(det)

    return results


def iou_matrix(boxes_a, boxes_b):
    """IoU giữa 2 tập box [N,4] và [M,4] → [N,M]."""
    if boxes_a.shape[0] == 0 or boxes_b.shape[0] == 0:
        return np.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=np.float32)

    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])

    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.clip(union, 1e-9, None)


def voc_ap(recall, precision):
    """AP theo công thức VOC 2010+ (continuous, all-point interpolation)."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))

    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])
    return ap


# ── Main evaluation loop ────────────────────────────────────────


def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Eval] Device: {device}")

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt.get("cfg", {
        "in_channels": [64, 128, 256], "out_channel": 64, "num_anchors": 2,
    })
    img_dim = args.img_dim or cfg.get("img_dim", 640)

    model = RetinaFace(cfg).to(device)
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    model.eval()
    print(f"[Eval] Loaded checkpoint: {args.checkpoint} (img_dim={img_dim})")

    priors = PriorBox((img_dim, img_dim)).forward().to(device)

    val_set = WiderFaceDataset(
        label_path=os.path.join(args.data_root, "val", "label.txt"),
        img_dir=os.path.join(args.data_root, "WIDER_val", "images"),
        preproc=EvalTransform(img_dim),
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        collate_fn=eval_collate, num_workers=args.num_workers,
    )
    print(f"[Eval] Val set: {len(val_set)} ảnh")

    # Thu thập toàn bộ detections (conf_thresh THẤP để vẽ full PR curve chuẩn AP)
    all_detections = []   # (image_idx, x1,y1,x2,y2, score)
    all_gt_boxes = {}     # image_idx -> [N,4]
    n_gt_total = 0

    img_idx = 0
    for images, gt_boxes_batch in val_loader:
        dets_batch = run_inference(
            model, images, priors, img_dim,
            conf_thresh=0.02, nms_thresh=args.nms_thresh, device=device,
        )
        for dets, gt in zip(dets_batch, gt_boxes_batch):
            gt_np = gt.numpy() if gt.numel() > 0 else np.zeros((0, 4), dtype=np.float32)
            all_gt_boxes[img_idx] = gt_np
            n_gt_total += gt_np.shape[0]
            for d in dets:
                all_detections.append((img_idx, *d))
            img_idx += 1

        if img_idx % 200 < args.batch_size:
            print(f"  [Eval] Đã xử lý {img_idx}/{len(val_set)} ảnh...")

    print(f"[Eval] Tổng GT faces: {n_gt_total}, tổng detections (conf>0.02): {len(all_detections)}")

    # ── AP / PR curve (toàn bộ threshold, VOC-style greedy matching) ──
    all_detections.sort(key=lambda x: -x[5])  # sort theo score giảm dần
    n_dets = len(all_detections)
    tp = np.zeros(n_dets)
    fp = np.zeros(n_dets)
    matched_gt = {k: np.zeros(v.shape[0], dtype=bool) for k, v in all_gt_boxes.items()}

    for i, (im_idx, x1, y1, x2, y2, score) in enumerate(all_detections):
        gt = all_gt_boxes.get(im_idx, np.zeros((0, 4), dtype=np.float32))
        if gt.shape[0] == 0:
            fp[i] = 1
            continue

        box = np.array([[x1, y1, x2, y2]], dtype=np.float32)
        ious = iou_matrix(box, gt)[0]
        best_j = np.argmax(ious)
        best_iou = ious[best_j]

        if best_iou >= args.iou_thresh and not matched_gt[im_idx][best_j]:
            tp[i] = 1
            matched_gt[im_idx][best_j] = True
        else:
            fp[i] = 1

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recall_curve = tp_cum / max(n_gt_total, 1)
    precision_curve = tp_cum / np.clip(tp_cum + fp_cum, 1e-9, None)
    ap = voc_ap(recall_curve, precision_curve)

    print(f"[Eval] AP (IoU>={args.iou_thresh}): {ap*100:.2f}%")

    # ── Confusion counts tại 1 operating threshold cụ thể (conf_thresh) ──
    op_tp = op_fp = 0
    matched_gt_op = {k: np.zeros(v.shape[0], dtype=bool) for k, v in all_gt_boxes.items()}
    for (im_idx, x1, y1, x2, y2, score) in all_detections:
        if score < args.conf_thresh:
            continue
        gt = all_gt_boxes.get(im_idx, np.zeros((0, 4), dtype=np.float32))
        if gt.shape[0] == 0:
            op_fp += 1
            continue
        box = np.array([[x1, y1, x2, y2]], dtype=np.float32)
        ious = iou_matrix(box, gt)[0]
        best_j = np.argmax(ious)
        if ious[best_j] >= args.iou_thresh and not matched_gt_op[im_idx][best_j]:
            op_tp += 1
            matched_gt_op[im_idx][best_j] = True
        else:
            op_fp += 1

    op_fn = n_gt_total - op_tp
    precision = op_tp / (op_tp + op_fp) if (op_tp + op_fp) > 0 else 0.0
    recall = op_tp / (op_tp + op_fn) if (op_tp + op_fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    print(f"[Eval] Tại conf_thresh={args.conf_thresh}: "
          f"TP={op_tp} FP={op_fp} FN={op_fn} | "
          f"Precision={precision:.4f} Recall={recall:.4f} F1={f1:.4f}")

    # ── Size-bucket breakdown (Easy/Medium/Hard proxy) ──
    bucket_stats = {}
    for name, (lo, hi) in SIZE_BUCKETS.items():
        b_tp = b_fn = 0
        for im_idx, gt in all_gt_boxes.items():
            if gt.shape[0] == 0:
                continue
            areas = (gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1])
            in_bucket = (areas >= lo) & (areas < hi)
            if not in_bucket.any():
                continue
            matched = matched_gt_op[im_idx][in_bucket]
            b_tp += int(matched.sum())
            b_fn += int((~matched).sum())
        total = b_tp + b_fn
        recall_b = b_tp / total if total > 0 else None
        bucket_stats[name] = {"total_gt": total, "detected": b_tp, "missed": b_fn,
                               "recall": recall_b}
        rec_str = f"{recall_b*100:.1f}%" if recall_b is not None else "N/A"
        print(f"  [{name}] GT={total} phát hiện={b_tp} bỏ sót={b_fn} recall={rec_str}")

    # ── Save results ──
    os.makedirs(args.save_dir, exist_ok=True)
    tag = os.path.splitext(os.path.basename(args.checkpoint))[0]

    metrics = {
        "checkpoint": args.checkpoint,
        "img_dim": img_dim,
        "iou_thresh": args.iou_thresh,
        "conf_thresh_operating": args.conf_thresh,
        "n_val_images": len(val_set),
        "n_gt_faces": n_gt_total,
        "AP": float(ap),
        "operating_point": {
            "tp": int(op_tp), "fp": int(op_fp), "fn": int(op_fn),
            "precision": float(precision), "recall": float(recall), "f1": float(f1),
        },
        "size_buckets": bucket_stats,
        "note": "Simplified self-implemented protocol — không phải official WIDER FACE benchmark",
    }
    json_path = os.path.join(args.save_dir, f"detection_metrics_{tag}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"[Eval] Đã lưu metrics: {json_path}")

    npz_path = os.path.join(args.save_dir, f"detection_pr_curve_{tag}.npz")
    np.savez(npz_path, precision=precision_curve, recall=recall_curve, ap=ap)

    # ── Charts ──
    plot_pr_curve(recall_curve, precision_curve, ap, tag, args.save_dir)
    plot_confusion(op_tp, op_fp, op_fn, precision, recall, f1, tag, args.save_dir)
    plot_size_buckets(bucket_stats, tag, args.save_dir)


# ── Plotting ─────────────────────────────────────────────────────


def plot_pr_curve(recall, precision, ap, tag, out_dir):
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot(recall, precision, color="#1565C0", linewidth=2)
    ax.fill_between(recall, precision, alpha=0.1, color="#1565C0")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title(f"Precision-Recall Curve — AP = {ap*100:.2f}%")
    fig.tight_layout()
    path = os.path.join(out_dir, f"detection_pr_curve_{tag}.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"[Eval] Đã lưu: {path}")


def plot_confusion(tp, fp, fn, precision, recall, f1, tag, out_dir):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    labels = ["TP\n(phát hiện đúng)", "FP\n(báo nhầm)", "FN\n(bỏ sót)"]
    values = [tp, fp, fn]
    colors = ["#2E7D32", "#C62828", "#EF6C00"]
    bars = ax.bar(labels, values, color=colors)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v, str(v),
                ha="center", va="bottom", fontweight="bold")
    ax.set_ylabel("Số lượng")
    ax.set_title(f"Detection Confusion Counts\nPrecision={precision:.3f} "
                 f"Recall={recall:.3f} F1={f1:.3f}")
    fig.tight_layout()
    path = os.path.join(out_dir, f"detection_confusion_{tag}.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"[Eval] Đã lưu: {path}")


def plot_size_buckets(bucket_stats, tag, out_dir):
    names = list(bucket_stats.keys())
    recalls = [bucket_stats[n]["recall"] or 0.0 for n in names]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#2E7D32", "#EF6C00", "#C62828"]
    bars = ax.bar(names, [r * 100 for r in recalls], color=colors[:len(names)])
    for bar, r in zip(bars, recalls):
        ax.text(bar.get_x() + bar.get_width() / 2, r * 100, f"{r*100:.1f}%",
                ha="center", va="bottom", fontweight="bold")
    ax.set_ylabel("Recall (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Recall theo kích thước khuôn mặt (Easy/Medium/Hard — proxy)")
    plt.setp(ax.get_xticklabels(), rotation=10, ha="right")
    fig.tight_layout()
    path = os.path.join(out_dir, f"detection_size_buckets_{tag}.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"[Eval] Đã lưu: {path}")


# ── CLI ────────────────────────────────────────────────────────


def parse_args():
    parser = argparse.ArgumentParser(description="Đánh giá RetinaFace trên WIDER_val")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data_root", type=str, default="detection/data")
    parser.add_argument("--save_dir", type=str, default="detection/export/eval_results")
    parser.add_argument("--img_dim", type=int, default=None,
                        help="Mặc định lấy từ cfg trong checkpoint")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--conf_thresh", type=float, default=0.5,
                        help="Ngưỡng confidence cho operating point (confusion counts)")
    parser.add_argument("--nms_thresh", type=float, default=0.4)
    parser.add_argument("--iou_thresh", type=float, default=0.5,
                        help="Ngưỡng IoU để tính match TP (chuẩn VOC = 0.5)")
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
