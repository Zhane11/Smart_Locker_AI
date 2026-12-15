"""
Vẽ biểu đồ đánh giá MobileFaceNet cho báo cáo đồ án.

Đọc dữ liệu đã lưu từ evaluate_lfw.py (chạy nhiều lần ở các epoch khác nhau,
mỗi lần lưu 1 file .npz + .json vào recognition/export/lfw_results/).

Xuất ra 5 biểu đồ PNG (300 DPI, sẵn sàng chèn vào Word):
    1. accuracy_trend.png       — LFW accuracy qua các epoch đã đánh giá
    2. tar_far_trend.png        — TAR@FAR=1% và FAR=0.1% qua các epoch
    3. similarity_histogram.png — Phân bố cosine similarity (cùng người vs khác người)
    4. roc_curve.png            — ROC curve + AUC (checkpoint cuối cùng)
    5. confusion_matrix.png     — Ma trận nhầm lẫn dạng heatmap (checkpoint cuối cùng)

Usage:
    cd training
    # Chạy evaluate_lfw.py ở nhiều epoch trước (mỗi lần tự lưu vào save_dir)
    python -m recognition.plot_report
"""

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")  # Không cần display, chỉ xuất file
import matplotlib.pyplot as plt
import numpy as np


# ── Style chung ──────────────────────────────────────────────

plt.rcParams.update({
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

COLOR_SAME = "#2E7D32"   # xanh lá — cùng người
COLOR_DIFF = "#C62828"   # đỏ — khác người
COLOR_ACC = "#1565C0"    # xanh dương — accuracy
COLOR_TAR1 = "#EF6C00"   # cam
COLOR_TAR01 = "#6A1B9A"  # tím


# ── Load dữ liệu ─────────────────────────────────────────────


def load_all_metrics(results_dir, pattern="lfw_metrics_*.json"):
    """Đọc các file lfw_metrics_*.json khớp pattern, sắp xếp theo epoch.

    Thư mục có cả kết quả đo kiểu cũ (ảnh chưa align) lẫn kiểu mới (đã align):
    dùng --pattern để chỉ vẽ một loại, ví dụ "lfw_metrics_run2_*.json".
    """
    paths = sorted(glob.glob(os.path.join(results_dir, pattern)))
    metrics = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            metrics.append(json.load(f))

    # Sắp xếp theo epoch (None → cuối)
    metrics.sort(key=lambda m: (m["epoch"] is None, m["epoch"] or 0))
    return metrics


def load_raw(results_dir, tag):
    """Đọc similarities + labels từ file .npz theo tag."""
    path = os.path.join(results_dir, f"lfw_raw_{tag}.npz")
    data = np.load(path)
    return data["similarities"], data["labels"].astype(bool)


# ── Biểu đồ 1: Accuracy trend ────────────────────────────────


def plot_accuracy_trend(metrics, out_dir):
    epochs = [m["epoch"] for m in metrics if m["epoch"] is not None]
    accs = [m["lfw_accuracy_mean"] * 100 for m in metrics if m["epoch"] is not None]
    stds = [m["lfw_accuracy_std"] * 100 for m in metrics if m["epoch"] is not None]

    if len(epochs) < 2:
        print("[Plot] Cần ít nhất 2 điểm epoch để vẽ accuracy trend. Bỏ qua.")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(
        epochs, accs, yerr=stds, marker="o", markersize=6,
        color=COLOR_ACC, ecolor=COLOR_ACC, elinewidth=1, capsize=4,
        linewidth=2, label="LFW Accuracy (10-fold)",
    )
    ax.axhline(95, color="gray", linestyle="--", linewidth=1, alpha=0.6,
               label="Ngưỡng 'dùng được' (95%)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Độ chính xác LFW theo Epoch — MobileFaceNet + ArcFace")
    ax.legend(loc="lower right")
    ax.set_ylim(min(accs) - 5, max(100, max(accs) + 3))

    out_path = os.path.join(out_dir, "accuracy_trend.png")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[Plot] Đã lưu: {out_path}")


# ── Biểu đồ 2: TAR@FAR trend ─────────────────────────────────


def plot_tar_far_trend(metrics, out_dir):
    epochs = [m["epoch"] for m in metrics if m["epoch"] is not None]
    tar1 = [m["tar_at_far_1pct"] * 100 for m in metrics if m["epoch"] is not None]
    tar01 = [m["tar_at_far_01pct"] * 100 for m in metrics if m["epoch"] is not None]

    if len(epochs) < 2:
        print("[Plot] Cần ít nhất 2 điểm epoch để vẽ TAR/FAR trend. Bỏ qua.")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, tar1, marker="s", markersize=6, color=COLOR_TAR1,
            linewidth=2, label="TAR @ FAR=1%")
    ax.plot(epochs, tar01, marker="^", markersize=6, color=COLOR_TAR01,
            linewidth=2, label="TAR @ FAR=0.1%")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("True Accept Rate (%)")
    ax.set_title("TAR tại các mức FAR cố định theo Epoch")
    ax.legend(loc="lower right")

    out_path = os.path.join(out_dir, "tar_far_trend.png")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[Plot] Đã lưu: {out_path}")


# ── Biểu đồ 3: Similarity histogram ──────────────────────────


def plot_similarity_histogram(similarities, labels, tag, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5))

    bins = np.linspace(-0.2, 1.0, 60)
    ax.hist(similarities[labels], bins=bins, alpha=0.6, color=COLOR_SAME,
            label=f"Cùng người (n={labels.sum()})", density=True)
    ax.hist(similarities[~labels], bins=bins, alpha=0.6, color=COLOR_DIFF,
            label=f"Khác người (n={(~labels).sum()})", density=True)

    ax.axvline(similarities[labels].mean(), color=COLOR_SAME, linestyle="--", linewidth=1.5)
    ax.axvline(similarities[~labels].mean(), color=COLOR_DIFF, linestyle="--", linewidth=1.5)

    ax.set_xlabel("Cosine Similarity")
    ax.set_ylabel("Mật độ")
    ax.set_title(f"Phân bố Cosine Similarity — {tag}")
    ax.legend(loc="upper left")

    out_path = os.path.join(out_dir, "similarity_histogram.png")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[Plot] Đã lưu: {out_path}")


# ── Biểu đồ 4: ROC curve ─────────────────────────────────────


def plot_roc_curve(similarities, labels, tag, out_dir):
    # ROC bằng numpy (venv train không có sklearn): quét ngưỡng giảm dần
    order = np.argsort(-similarities, kind="mergesort")
    lab = labels[order]
    tpr = np.concatenate([[0.0], np.cumsum(lab) / lab.sum()])
    fpr = np.concatenate([[0.0], np.cumsum(~lab) / (~lab).sum()])
    auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(fpr, tpr, color=COLOR_ACC, linewidth=2.5, label=f"ROC (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1, label="Random")

    # Đánh dấu điểm FAR=1% và FAR=0.1%
    for far_target, marker, color, label in [
        (0.01, "s", COLOR_TAR1, "FAR=1%"),
        (0.001, "^", COLOR_TAR01, "FAR=0.1%"),
    ]:
        idx = np.argmin(np.abs(fpr - far_target))
        ax.plot(fpr[idx], tpr[idx], marker=marker, color=color, markersize=10,
                label=f"{label} (TAR={tpr[idx]*100:.1f}%)")

    ax.set_xlabel("False Accept Rate (FAR)")
    ax.set_ylabel("True Accept Rate (TAR)")
    ax.set_title(f"ROC Curve — {tag}")
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 1.0)
    ax.legend(loc="lower right", fontsize=9)

    out_path = os.path.join(out_dir, "roc_curve.png")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[Plot] Đã lưu: {out_path} (AUC={auc:.4f})")


# ── Biểu đồ 5: Confusion matrix heatmap ──────────────────────


def plot_confusion_matrix(metrics_latest, tag, out_dir):
    cm = metrics_latest["confusion_matrix"]
    matrix = np.array([[cm["tp"], cm["fn"]], [cm["fp"], cm["tn"]]])

    fig, ax = plt.subplots(figsize=(6, 5.5))
    im = ax.imshow(matrix, cmap="Blues")

    labels_axis = ["Cùng người", "Khác người"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels([f"Dự đoán:\n{l}" for l in labels_axis])
    ax.set_yticklabels([f"Thực tế:\n{l}" for l in labels_axis])

    # Ghi số vào từng ô
    thresh = matrix.max() / 2
    cell_names = [["TP", "FN"], ["FP", "TN"]]
    for i in range(2):
        for j in range(2):
            color = "white" if matrix[i, j] > thresh else "black"
            ax.text(j, i, f"{cell_names[i][j]}\n{matrix[i, j]:,}",
                    ha="center", va="center", color=color, fontsize=13, fontweight="bold")

    ax.set_title(
        f"Confusion Matrix — {tag}\n"
        f"Precision={metrics_latest['precision']:.4f}  "
        f"Recall={metrics_latest['recall']:.4f}  "
        f"F1={metrics_latest['f1']:.4f}"
    )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    out_path = os.path.join(out_dir, "confusion_matrix.png")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[Plot] Đã lưu: {out_path}")


# ── Main ─────────────────────────────────────────────────────


def main(args):
    metrics = load_all_metrics(args.results_dir, args.pattern)

    if not metrics:
        print(f"[Plot] Không tìm thấy file metrics nào trong {args.results_dir}")
        print("[Plot] Chạy evaluate_lfw.py trước (nhiều lần ở các epoch khác nhau).")
        return

    print(f"[Plot] Đã đọc {len(metrics)} kết quả đánh giá:")
    for m in metrics:
        ep = m["epoch"] if m["epoch"] is not None else "?"
        print(f"    epoch={ep}  LFW={m['lfw_accuracy_mean']*100:.2f}%  "
              f"tag={m['tag']}")

    os.makedirs(args.out_dir, exist_ok=True)

    # Biểu đồ xu hướng (cần ≥2 điểm epoch)
    plot_accuracy_trend(metrics, args.out_dir)
    plot_tar_far_trend(metrics, args.out_dir)

    # Biểu đồ chi tiết cho checkpoint cuối cùng (mới nhất / tốt nhất)
    latest = metrics[-1]
    print(f"\n[Plot] Dùng checkpoint mới nhất cho biểu đồ chi tiết: {latest['tag']}")

    try:
        similarities, labels = load_raw(args.results_dir, latest["tag"])
        plot_similarity_histogram(similarities, labels, latest["tag"], args.out_dir)
        plot_roc_curve(similarities, labels, latest["tag"], args.out_dir)
    except FileNotFoundError:
        print(f"[Plot] Không tìm thấy file raw .npz cho {latest['tag']}, "
              f"bỏ qua histogram/ROC.")

    plot_confusion_matrix(latest, latest["tag"], args.out_dir)

    print(f"\n[Plot] Hoàn tất! Toàn bộ biểu đồ trong: {args.out_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description="Vẽ biểu đồ báo cáo cho MobileFaceNet")
    parser.add_argument(
        "--results_dir", type=str, default="recognition/export/lfw_results",
        help="Thư mục chứa kết quả từ evaluate_lfw.py",
    )
    parser.add_argument(
        "--out_dir", type=str, default="recognition/export/report_charts",
        help="Thư mục xuất biểu đồ PNG",
    )
    parser.add_argument(
        "--pattern", type=str, default="lfw_metrics_*.json",
        help="chỉ đọc file JSON khớp mẫu này",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
