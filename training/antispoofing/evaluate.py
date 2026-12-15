"""
Evaluate MiniFASNet — APCER/BPCER/ACER metrics + ROC curve + confusion matrix.

Usage:
  python evaluate.py --checkpoint checkpoints/best.pth --data data/celeba_spoof
  python evaluate.py --checkpoint checkpoints/best.pth --data data/my_data --format flat
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.dataset import (
    CelebASpoofDataset,
    FaceCropper,
    FlatFolderDataset,
    NoOpCropper,
    antispoof_collate,
    preprocess_val,
)
from models.minifasnet import build_model


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate MiniFASNet")
    p.add_argument("--checkpoint", required=True, help="Checkpoint .pth")
    p.add_argument("--data", required=True, help="Đường dẫn dataset")
    p.add_argument("--format", choices=["celeba", "flat"], default="celeba")
    p.add_argument("--label-file", default=None)
    p.add_argument("--subset", type=int, default=None)
    p.add_argument("--precropped", action="store_true",
                   help="Ảnh đã crop sẵn mặt — bỏ qua RetinaFace")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--input-size", type=int, default=80)
    p.add_argument("--retinaface", default=None)
    p.add_argument("--output-dir", default="eval_results",
                   help="Thư mục lưu kết quả (ROC, confusion matrix)")
    p.add_argument("--threshold", type=float, default=0.5,
                   help="Ngưỡng live probability (default: 0.5)")
    return p.parse_args()


def find_retinaface(args):
    """Tìm RetinaFace ONNX."""
    if args.retinaface and os.path.isfile(args.retinaface):
        return args.retinaface
    candidates = [
        os.path.join(os.path.dirname(__file__), "..", "..",
                     "app", "static", "models", "retinaface_mobile.onnx"),
    ]
    for c in candidates:
        p = os.path.abspath(c)
        if os.path.isfile(p):
            return p
    print("[!] Không tìm thấy RetinaFace ONNX! Dùng --retinaface")
    sys.exit(1)


def find_label_file(data_dir, split="test"):
    """Tìm label file."""
    for name in [f"{split}_label.txt", "train_label.txt", "label.txt"]:
        for sub in ["metas/intra_test", ""]:
            path = os.path.join(data_dir, sub, name)
            if os.path.isfile(path):
                return path
    return None


@torch.no_grad()
def collect_predictions(model, loader, device):
    """Thu thập tất cả predictions + labels."""
    model.eval()
    all_probs = []
    all_labels = []

    for batch in loader:
        if batch is None or batch[0] is None:
            continue
        imgs, labels = batch
        if imgs is None or len(imgs) == 0:
            continue

        imgs = imgs.to(device)
        logits = model(imgs)
        probs = torch.softmax(logits, dim=1).cpu().numpy()

        all_probs.append(probs)
        all_labels.append(labels.numpy())

    all_probs = np.concatenate(all_probs, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    return all_probs, all_labels


def compute_metrics(probs, labels, threshold=0.5):
    """Tính APCER, BPCER, ACER tại threshold cho trước.

    probs[:, 0] = live probability
    probs[:, 1] = spoof probability
    labels: 0 = live, 1 = spoof
    """
    live_prob = probs[:, 0]
    preds = (live_prob >= threshold).astype(int)  # 1 = predict live, 0 = predict spoof
    preds = 1 - preds  # convert: 0 = predict live, 1 = predict spoof

    # Masks
    is_live = labels == 0
    is_spoof = labels == 1

    # APCER: spoof bị classify là live
    n_spoof = is_spoof.sum()
    apcer = (preds[is_spoof] == 0).sum() / n_spoof * 100 if n_spoof > 0 else 0

    # BPCER: live bị classify là spoof
    n_live = is_live.sum()
    bpcer = (preds[is_live] == 1).sum() / n_live * 100 if n_live > 0 else 0

    # ACER
    acer = (apcer + bpcer) / 2

    # Accuracy
    accuracy = (preds == labels).mean() * 100

    # Confusion matrix
    tp = ((preds == 0) & (labels == 0)).sum()  # live predicted as live
    fp = ((preds == 0) & (labels == 1)).sum()  # spoof predicted as live (dangerous!)
    tn = ((preds == 1) & (labels == 1)).sum()  # spoof predicted as spoof
    fn = ((preds == 1) & (labels == 0)).sum()  # live predicted as spoof

    return {
        "threshold": threshold,
        "accuracy": float(accuracy),
        "apcer": float(apcer),
        "bpcer": float(bpcer),
        "acer": float(acer),
        "confusion_matrix": {
            "tp": int(tp), "fp": int(fp),
            "tn": int(tn), "fn": int(fn),
        },
        "n_live": int(n_live),
        "n_spoof": int(n_spoof),
    }


def compute_roc(probs, labels, n_points=200):
    """Tính ROC curve (APCER vs BPCER tại nhiều threshold)."""
    thresholds = np.linspace(0, 1, n_points)
    roc_points = []

    for t in thresholds:
        m = compute_metrics(probs, labels, threshold=t)
        roc_points.append({
            "threshold": float(t),
            "apcer": m["apcer"],
            "bpcer": m["bpcer"],
            "acer": m["acer"],
        })

    return roc_points


def find_best_threshold(roc_points):
    """Tìm threshold cho ACER thấp nhất."""
    best = min(roc_points, key=lambda x: x["acer"])
    return best


def plot_results(roc_points, metrics, output_dir):
    """Vẽ ROC curve và confusion matrix, lưu file."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[!] matplotlib không có — bỏ qua plot")
        print("    Cài: pip install matplotlib")
        return

    os.makedirs(output_dir, exist_ok=True)

    # === ROC Curve (APCER vs BPCER) ===
    apcers = [p["apcer"] for p in roc_points]
    bpcers = [p["bpcer"] for p in roc_points]

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    ax.plot(apcers, bpcers, "b-", linewidth=2)
    ax.set_xlabel("APCER (%)", fontsize=12)
    ax.set_ylabel("BPCER (%)", fontsize=12)
    ax.set_title("ROC Curve — MiniFASNet Anti-Spoofing", fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)

    # Mark best threshold
    best = find_best_threshold(roc_points)
    ax.plot(best["apcer"], best["bpcer"], "ro", markersize=10,
            label=f'Best ACER={best["acer"]:.2f}% (t={best["threshold"]:.2f})')
    ax.legend(fontsize=10)

    fig.tight_layout()
    roc_path = os.path.join(output_dir, "roc_curve.png")
    fig.savefig(roc_path, dpi=150)
    plt.close(fig)
    print(f"  ROC curve: {roc_path}")

    # === ACER vs Threshold ===
    thresholds = [p["threshold"] for p in roc_points]
    acers = [p["acer"] for p in roc_points]

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    ax.plot(thresholds, apcers, "r--", label="APCER", linewidth=1.5)
    ax.plot(thresholds, bpcers, "b--", label="BPCER", linewidth=1.5)
    ax.plot(thresholds, acers, "g-", label="ACER", linewidth=2)
    ax.axvline(best["threshold"], color="gray", linestyle=":", alpha=0.7)
    ax.set_xlabel("Threshold", fontsize=12)
    ax.set_ylabel("Error Rate (%)", fontsize=12)
    ax.set_title("Error Rates vs Threshold", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    thresh_path = os.path.join(output_dir, "threshold_curve.png")
    fig.savefig(thresh_path, dpi=150)
    plt.close(fig)
    print(f"  Threshold curve: {thresh_path}")

    # === Confusion Matrix ===
    cm = metrics["confusion_matrix"]
    matrix = np.array([[cm["tp"], cm["fn"]], [cm["fp"], cm["tn"]]])
    class_names = ["Live", "Spoof"]

    fig, ax = plt.subplots(1, 1, figsize=(6, 5))
    im = ax.imshow(matrix, cmap="Blues")

    for i in range(2):
        for j in range(2):
            text = f"{matrix[i, j]}"
            color = "white" if matrix[i, j] > matrix.max() / 2 else "black"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=16)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predict Live", "Predict Spoof"])
    ax.set_yticklabels(["Actual Live", "Actual Spoof"])
    ax.set_title(f"Confusion Matrix (threshold={metrics['threshold']:.2f})", fontsize=13)
    fig.colorbar(im)

    fig.tight_layout()
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    print(f"  Confusion matrix: {cm_path}")


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Device: {device}")

    # Load checkpoint
    print(f"[*] Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)

    # Lấy model config từ checkpoint
    ckpt_args = ckpt.get("args", {})
    embed_dim = ckpt_args.get("embed_dim", 128)
    base_ch = ckpt_args.get("base_ch", 64)
    input_size = ckpt_args.get("input_size", args.input_size)

    model = build_model(
        num_classes=2, embed_dim=embed_dim,
        input_size=input_size, base_channels=base_ch,
    )

    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"    Epoch: {ckpt.get('epoch', '?')}")
    else:
        model.load_state_dict(ckpt)

    model = model.to(device)

    # Dataset — NoOpCropper nếu ảnh đã crop sẵn (--precropped)
    if args.precropped:
        print("[*] --precropped: ảnh đã crop sẵn mặt, bỏ qua RetinaFace")
        cropper = NoOpCropper()
    else:
        retinaface_path = find_retinaface(args)
        cropper = FaceCropper(retinaface_path, crop_scale=1.4)

    if args.format == "flat":
        dataset = FlatFolderDataset(
            args.data, cropper, preprocess_val(input_size)
        )
    else:
        label_file = args.label_file or find_label_file(args.data, "test")
        if not label_file:
            label_file = find_label_file(args.data, "train")
        if not label_file:
            print("[!] Không tìm thấy label file!")
            sys.exit(1)

        dataset = CelebASpoofDataset(
            args.data, label_file, cropper,
            preprocess_val(input_size), args.subset,
        )

    loader = DataLoader(
        dataset, batch_size=args.batch, shuffle=False,
        num_workers=args.workers, pin_memory=True,
        collate_fn=antispoof_collate,
    )

    # Collect predictions
    print(f"\n[*] Đang evaluate trên {len(dataset)} samples...")
    probs, labels = collect_predictions(model, loader, device)
    print(f"    Thu thập {len(probs)} predictions")

    # Metrics tại threshold mặc định
    metrics = compute_metrics(probs, labels, args.threshold)

    # ROC
    roc_points = compute_roc(probs, labels)
    best_thresh = find_best_threshold(roc_points)

    # Metrics tại best threshold
    best_metrics = compute_metrics(probs, labels, best_thresh["threshold"])

    # Print
    print(f"\n{'='*55}")
    print(f"  EVALUATION RESULTS — MiniFASNet Anti-Spoofing")
    print(f"{'='*55}")
    print(f"\n  Dataset:   {args.data}")
    print(f"  Samples:   {len(probs)} (live={metrics['n_live']}, "
          f"spoof={metrics['n_spoof']})")
    print(f"\n  --- Tại threshold = {args.threshold} ---")
    print(f"  Accuracy:  {metrics['accuracy']:.2f}%")
    print(f"  APCER:     {metrics['apcer']:.2f}%  "
          f"(spoof bị nhận là live — NGUY HIỂM)")
    print(f"  BPCER:     {metrics['bpcer']:.2f}%  "
          f"(live bị nhận là spoof — phiền)")
    print(f"  ACER:      {metrics['acer']:.2f}%")

    print(f"\n  --- Best threshold = {best_thresh['threshold']:.3f} ---")
    print(f"  Accuracy:  {best_metrics['accuracy']:.2f}%")
    print(f"  APCER:     {best_metrics['apcer']:.2f}%")
    print(f"  BPCER:     {best_metrics['bpcer']:.2f}%")
    print(f"  ACER:      {best_metrics['acer']:.2f}%")

    cm = best_metrics["confusion_matrix"]
    print(f"\n  Confusion Matrix (best threshold):")
    print(f"                    Predict Live  Predict Spoof")
    print(f"    Actual Live     {cm['tp']:>8}      {cm['fn']:>8}")
    print(f"    Actual Spoof    {cm['fp']:>8}      {cm['tn']:>8}")
    print(f"{'='*55}")

    # Đánh giá
    acer = best_metrics["acer"]
    if acer < 2:
        grade = "Rất tốt (ACER < 2%)"
    elif acer < 5:
        grade = "Tốt (ACER < 5%)"
    elif acer < 10:
        grade = "Chấp nhận được (ACER < 10%)"
    else:
        grade = "Cần cải thiện (ACER >= 10%)"
    print(f"\n  Đánh giá: {grade}")

    # Save
    os.makedirs(args.output_dir, exist_ok=True)

    results = {
        "checkpoint": args.checkpoint,
        "dataset": args.data,
        "n_samples": len(probs),
        "metrics_default": metrics,
        "metrics_best": best_metrics,
        "best_threshold": best_thresh["threshold"],
    }
    results_path = os.path.join(args.output_dir, "eval_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Kết quả JSON: {results_path}")

    # Plot
    print(f"\n[*] Vẽ biểu đồ...")
    plot_results(roc_points, best_metrics, args.output_dir)

    print(f"\n  Tất cả kết quả lưu tại: {args.output_dir}/")


if __name__ == "__main__":
    main()
