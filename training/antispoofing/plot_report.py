"""
Vẽ biểu đồ training cho báo cáo luận văn.

Usage:
  python plot_report.py --history checkpoints/history.json --eval eval_results/
"""

import argparse
import json
import os
import sys


def parse_args():
    p = argparse.ArgumentParser(description="Plot training report charts")
    p.add_argument("--history", default="checkpoints/history.json",
                   help="Training history JSON")
    p.add_argument("--eval", default="eval_results",
                   help="Eval results directory")
    p.add_argument("--output", default="report_charts",
                   help="Output directory for charts")
    return p.parse_args()


def main():
    args = parse_args()

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[!] Cần cài matplotlib: pip install matplotlib")
        sys.exit(1)

    os.makedirs(args.output, exist_ok=True)

    # Load history
    if not os.path.isfile(args.history):
        print(f"[!] Không tìm thấy {args.history}")
        print("    Chạy train.py trước để tạo history")
        sys.exit(1)

    with open(args.history, "r") as f:
        history = json.load(f)

    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    train_acc = [h["train_acc"] for h in history]
    val_acc = [h["val_acc"] for h in history]
    apcers = [h["apcer"] for h in history]
    bpcers = [h["bpcer"] for h in history]
    acers = [h["acer"] for h in history]
    lrs = [h["lr"] for h in history]

    # === 1. Loss curve ===
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_loss, "b-", label="Train Loss", linewidth=2)
    ax.plot(epochs, val_loss, "r-", label="Val Loss", linewidth=2)
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Loss", fontsize=12)
    ax.set_title("Training & Validation Loss", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.output, "loss_curve.png"), dpi=200)
    plt.close(fig)
    print("[+] loss_curve.png")

    # === 2. Accuracy curve ===
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_acc, "b-", label="Train Acc", linewidth=2)
    ax.plot(epochs, val_acc, "r-", label="Val Acc", linewidth=2)
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("Training & Validation Accuracy", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.output, "accuracy_curve.png"), dpi=200)
    plt.close(fig)
    print("[+] accuracy_curve.png")

    # === 3. APCER / BPCER / ACER ===
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, apcers, "r--", label="APCER", linewidth=1.5)
    ax.plot(epochs, bpcers, "b--", label="BPCER", linewidth=1.5)
    ax.plot(epochs, acers, "g-", label="ACER", linewidth=2)
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Error Rate (%)", fontsize=12)
    ax.set_title("Anti-Spoofing Error Rates (ISO 30107-3)", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    # Target line
    ax.axhline(5, color="orange", linestyle=":", alpha=0.6, label="Target (5%)")
    ax.axhline(2, color="green", linestyle=":", alpha=0.6, label="Excellent (2%)")

    fig.tight_layout()
    fig.savefig(os.path.join(args.output, "error_rates.png"), dpi=200)
    plt.close(fig)
    print("[+] error_rates.png")

    # === 4. Learning rate schedule ===
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(epochs, lrs, "purple", linewidth=2)
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Learning Rate", fontsize=12)
    ax.set_title("Learning Rate Schedule (CosineAnnealing)", fontsize=14)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.output, "lr_schedule.png"), dpi=200)
    plt.close(fig)
    print("[+] lr_schedule.png")

    # === 5. Summary table (text) ===
    best_epoch = min(history, key=lambda h: h["acer"])
    summary = f"""
MiniFASNet Anti-Spoofing — Training Summary
============================================
Total epochs:      {len(epochs)}
Best epoch:        {best_epoch['epoch']}
Best ACER:         {best_epoch['acer']:.2f}%
  - APCER:         {best_epoch['apcer']:.2f}%
  - BPCER:         {best_epoch['bpcer']:.2f}%
Best val accuracy: {best_epoch['val_acc']:.2f}%
Final train loss:  {train_loss[-1]:.4f}
Final val loss:    {val_loss[-1]:.4f}
"""
    summary_path = os.path.join(args.output, "summary.txt")
    with open(summary_path, "w") as f:
        f.write(summary)
    print(f"[+] summary.txt")
    print(summary)

    print(f"\nTất cả charts lưu tại: {args.output}/")
    print("Dùng cho báo cáo luận văn (chương Thực nghiệm & Đánh giá)")


if __name__ == "__main__":
    main()
