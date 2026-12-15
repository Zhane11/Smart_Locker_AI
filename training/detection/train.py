"""
Train RetinaFace face detector trên WIDER FACE dataset.

Usage:
    cd training
    python -m detection.train --data_root detection/data

Cấu trúc data mong đợi:
    detection/data/
    ├── WIDER_train/images/          ← ảnh train
    ├── WIDER_val/images/            ← ảnh val
    ├── train/label.txt              ← annotation train (RetinaFace format)
    └── val/label.txt                ← annotation val

Checkpoint lưu tại: detection/work_dirs/
TensorBoard log: detection/work_dirs/logs/
"""

import argparse
import os
import time

import torch
import torch.optim as optim
from torch.amp import autocast, GradScaler
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from detection.models import RetinaFace
from detection.data import WiderFaceDataset, detection_collate, preprocess, preprocess_val
from detection.utils import PriorBox, MultiBoxLoss


# ── Config ───────────────────────────────────────────────────

DEFAULT_CFG = {
    # Data
    "img_dim": 640,
    "batch_size": 8,
    "num_workers": 4,

    # Model
    "in_channels": [64, 128, 256],
    "out_channel": 64,
    "num_anchors": 2,

    # Training
    # 100 epoch đủ hội tụ cho MobileNet-0.25 + WIDER FACE (paper gốc dùng 250
    # nhưng với batch lớn hơn nhiều; 100 epoch + milestone sớm hơn tương đương
    # thời gian huấn luyện thực tế trên RTX 3050).
    "epochs": 100,
    "lr": 0.01,
    "momentum": 0.9,
    "weight_decay": 5e-4,
    "warmup_epochs": 5,
    "lr_milestones": [70, 90],
    "gamma": 0.1,

    # Loss
    "overlap_thresh": 0.35,
    "neg_pos_ratio": 7,
    "bbox_weight": 2.0,
    "landmark_weight": 1.0,

    # Output — lưu mỗi epoch (checkpoint nhẹ ~2MB) để không mất tiến độ
    # nếu cần dừng/resume giữa chừng, giống bài học từ recognition training.
    "save_interval": 1,
    # Validate mỗi N epoch — WIDER val ~3200 ảnh khá chậm, không cần mỗi epoch.
    # Luôn validate ở epoch cuối bất kể interval.
    "val_interval": 5,
}


# ── LR scheduler with warmup ────────────────────────────────


def adjust_lr(optimizer, epoch, cfg):
    """Linear warmup + step decay."""
    warmup = cfg["warmup_epochs"]
    base_lr = cfg["lr"]

    if epoch < warmup:
        lr = base_lr * (epoch + 1) / warmup
    else:
        lr = base_lr
        for milestone in cfg["lr_milestones"]:
            if epoch >= milestone:
                lr *= cfg["gamma"]

    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    return lr


# ── Validation ───────────────────────────────────────────────


@torch.no_grad()
def validate(model, val_loader, criterion, priors, device, use_amp):
    """Tính val loss trung bình (không augment, không cập nhật gradient).

    Dùng làm tiêu chí chọn best checkpoint — giống vai trò Val Acc bên
    recognition training. model.eval() đóng băng BatchNorm running stats;
    RetinaFace.forward() luôn trả logits thô (softmax được áp dụng riêng ở
    các script inference), nên dùng chung được với MultiBoxLoss ở cả 2 mode.
    """
    model.eval()
    total_loss = 0.0
    n_batches = 0

    for images, targets in val_loader:
        images = images.to(device, non_blocking=True)
        targets = [t.to(device, non_blocking=True) for t in targets]

        with autocast(device_type="cuda", enabled=use_amp):
            predictions = model(images)
            predictions = tuple(p.float() for p in predictions)
            loss_cls, loss_bbox, loss_ldm = criterion(predictions, priors, targets)
            loss = loss_cls + loss_bbox + loss_ldm

        total_loss += loss.item()
        n_batches += 1

    model.train()
    return total_loss / max(n_batches, 1)


# ── Training ─────────────────────────────────────────────────


def train(cfg, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Device: {device}")
    if device.type == "cuda":
        print(f"[Train] GPU: {torch.cuda.get_device_name(0)}")
        # Input size cố định (640x640) → cudnn.benchmark tăng tốc ~10-15%
        torch.backends.cudnn.benchmark = True

    # ── Data ──
    train_set = WiderFaceDataset(
        label_path=os.path.join(args.data_root, "train", "label.txt"),
        img_dir=os.path.join(args.data_root, "WIDER_train", "images"),
        preproc=preprocess(cfg["img_dim"]),
    )

    loader_kwargs = {"num_workers": cfg["num_workers"], "pin_memory": True}
    if cfg["num_workers"] > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2

    train_loader = DataLoader(
        train_set,
        batch_size=cfg["batch_size"],
        shuffle=True,
        collate_fn=detection_collate,
        drop_last=True,
        **loader_kwargs,
    )
    print(f"[Train] Dataset: {len(train_set)} images, "
          f"{len(train_loader)} batches/epoch")

    # ── Val data (để track best checkpoint) ──
    val_label_path = os.path.join(args.data_root, "val", "label.txt")
    val_loader = None
    if os.path.exists(val_label_path):
        val_set = WiderFaceDataset(
            label_path=val_label_path,
            img_dir=os.path.join(args.data_root, "WIDER_val", "images"),
            preproc=preprocess_val(cfg["img_dim"]),
        )
        val_loader_kwargs = {
            "num_workers": cfg["num_workers"],
            "pin_memory": True,
        }
        if cfg["num_workers"] > 0:
            val_loader_kwargs["persistent_workers"] = True
        val_loader = DataLoader(
            val_set,
            batch_size=cfg["batch_size"],
            shuffle=False,
            collate_fn=detection_collate,
            **val_loader_kwargs,
        )
        print(f"[Train] Val dataset: {len(val_set)} images, "
              f"{len(val_loader)} batches")
    else:
        print(f"[Train] Không tìm thấy {val_label_path} — bỏ qua validation, "
              f"sẽ KHÔNG lưu được best checkpoint.")

    # ── Model ──
    model = RetinaFace(cfg).to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Train] Parameters: {total_params:,} total, {train_params:,} trainable")

    # ── Priors ──
    priors = PriorBox((cfg["img_dim"], cfg["img_dim"])).forward()
    priors = priors.to(device)
    print(f"[Train] Anchors: {priors.size(0)}")

    # ── Loss, optimizer ──
    criterion = MultiBoxLoss(
        overlap_thresh=cfg["overlap_thresh"],
        neg_pos_ratio=cfg["neg_pos_ratio"],
        bbox_weight=cfg["bbox_weight"],
        landmark_weight=cfg["landmark_weight"],
    )
    optimizer = optim.SGD(
        model.parameters(),
        lr=cfg["lr"],
        momentum=cfg["momentum"],
        weight_decay=cfg["weight_decay"],
    )

    # ── Resume ──
    # weights_only=False cần thiết để load optimizer state (chứa non-tensor data)
    start_epoch = 0
    best_val_loss = float("inf")
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        print(f"[Train] Resumed from epoch {start_epoch} "
              f"(best_val_loss={best_val_loss:.4f})")

    # ── TensorBoard ──
    log_dir = os.path.join(args.save_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir)

    # ── Mixed Precision (FP16) ──
    use_amp = device.type == "cuda"
    scaler = GradScaler("cuda", enabled=use_amp)
    if use_amp:
        print("[Train] Mixed Precision (FP16): ON")

    # ── Train loop ──
    os.makedirs(args.save_dir, exist_ok=True)

    for epoch in range(start_epoch, cfg["epochs"]):
        model.train()
        lr = adjust_lr(optimizer, epoch, cfg)

        epoch_loss = 0.0
        epoch_cls = 0.0
        epoch_bbox = 0.0
        epoch_ldm = 0.0
        t0 = time.time()

        for batch_idx, (images, targets) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            targets = [t.to(device, non_blocking=True) for t in targets]

            # Forward (FP16 autocast)
            with autocast(device_type="cuda", enabled=use_amp):
                predictions = model(images)
                # match_priors bên trong MultiBoxLoss dùng argmax/index_fill —
                # không ổn định dưới fp16, ép loss về fp32 để chắc chắn đúng.
                predictions = tuple(p.float() for p in predictions)
                loss_cls, loss_bbox, loss_ldm = criterion(predictions, priors, targets)
                loss = loss_cls + loss_bbox + loss_ldm

            # Backward (scaled gradients)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            # Log
            epoch_loss += loss.item()
            epoch_cls += loss_cls.item()
            epoch_bbox += loss_bbox.item()
            epoch_ldm += loss_ldm.item()

            if (batch_idx + 1) % 50 == 0:
                print(
                    f"  Epoch {epoch+1}/{cfg['epochs']} "
                    f"[{batch_idx+1}/{len(train_loader)}] "
                    f"Loss: {loss.item():.4f} "
                    f"(cls={loss_cls.item():.3f} "
                    f"bbox={loss_bbox.item():.3f} "
                    f"ldm={loss_ldm.item():.3f}) "
                    f"LR: {lr:.6f}"
                )

        # Epoch summary
        n_batches = len(train_loader)
        avg_loss = epoch_loss / n_batches
        elapsed = time.time() - t0
        print(
            f"Epoch {epoch+1}/{cfg['epochs']} — "
            f"Loss: {avg_loss:.4f} — "
            f"Time: {elapsed:.1f}s — "
            f"LR: {lr:.6f}"
        )

        # ── Validation (để track best checkpoint) ──
        # Chỉ chạy mỗi val_interval epoch + epoch cuối — WIDER val ~3200 ảnh
        # tốn ~30-60s/lần, không cần mỗi epoch.
        val_loss = None
        val_interval = cfg.get("val_interval", 5)
        run_val = (epoch + 1) % val_interval == 0 or (epoch + 1) == cfg["epochs"]
        if val_loader is not None and run_val:
            val_loss = validate(model, val_loader, criterion, priors, device, use_amp)
            print(f"  Val Loss: {val_loss:.4f}"
                  f"{'  ← best' if val_loss < best_val_loss else ''}")

        # TensorBoard
        step = epoch + 1
        writer.add_scalar("Loss/total", epoch_loss / n_batches, step)
        writer.add_scalar("Loss/cls", epoch_cls / n_batches, step)
        writer.add_scalar("Loss/bbox", epoch_bbox / n_batches, step)
        writer.add_scalar("Loss/landmark", epoch_ldm / n_batches, step)
        writer.add_scalar("LR", lr, step)
        if val_loss is not None:
            writer.add_scalar("Loss/val", val_loss, step)

        # Cập nhật best_val_loss TRƯỚC khi tạo ckpt_dict — để cả epoch
        # checkpoint lẫn best checkpoint đều lưu giá trị mới nhất. Nếu không,
        # resume từ epoch checkpoint sẽ dùng threshold cũ → có thể ghi đè
        # best bằng model kém hơn.
        is_best = val_loss is not None and val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss

        # Save checkpoint (mỗi epoch, giữ progress khi cần Ctrl+C nghỉ)
        ckpt_dict = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "cfg": cfg,
            "best_val_loss": best_val_loss,
        }
        if (epoch + 1) % cfg["save_interval"] == 0 or epoch + 1 == cfg["epochs"]:
            ckpt_path = os.path.join(args.save_dir, f"retinaface_epoch_{epoch+1}.pth")
            torch.save(ckpt_dict, ckpt_path)
            print(f"  → Saved checkpoint: {ckpt_path}")

        # Save best (theo val loss thấp nhất — chỉ có nếu val_loader tồn tại)
        if is_best:
            best_path = os.path.join(args.save_dir, "retinaface_best.pth")
            torch.save(ckpt_dict, best_path)
            print(f"  → Saved BEST checkpoint: {best_path} (val_loss={val_loss:.4f})")

    writer.close()
    print("[Train] Hoàn tất!")

    # Save final model (state_dict only, nhẹ hơn)
    final_path = os.path.join(args.save_dir, "retinaface_final.pth")
    torch.save(model.state_dict(), final_path)
    print(f"[Train] Final model: {final_path}")


# ── CLI ──────────────────────────────────────────────────────


def parse_args():
    parser = argparse.ArgumentParser(description="Train RetinaFace")
    parser.add_argument(
        "--data_root", type=str, default="detection/data",
        help="Root directory chứa WIDER FACE data + annotations",
    )
    parser.add_argument(
        "--save_dir", type=str, default="detection/work_dirs",
        help="Thư mục lưu checkpoints",
    )
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Path tới checkpoint để resume training",
    )
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = DEFAULT_CFG.copy()

    # Override config từ CLI
    for key in ["batch_size", "epochs", "lr", "num_workers"]:
        val = getattr(args, key, None)
        if val is not None:
            cfg[key] = val

    train(cfg, args)
