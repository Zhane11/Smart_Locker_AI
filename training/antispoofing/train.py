"""
Training script cho MiniFASNet anti-spoofing.

Usage:
  # Train với CelebA-Spoof (subset 50K)
  python train.py --data data/celeba_spoof --epochs 30 --batch 128 --subset 50000

  # Train với dữ liệu cá nhân (fine-tune từ pretrained)
  python train.py --data data/my_data --format flat --epochs 20 --batch 32 --resume checkpoints/best.pth --lr 0.0001

  # Train với mixed precision (nhanh hơn ~30% trên RTX 3050)
  python train.py --data data/celeba_spoof --epochs 30 --batch 128 --amp

  # Chỉ validate (không train)
  python train.py --data data/celeba_spoof --resume checkpoints/best.pth --eval-only
"""

import argparse
import json
import os
import sys
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

# Thêm project root vào path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.dataset import (
    CelebASpoofDataset,
    FaceCropper,
    FlatFolderDataset,
    NoOpCropper,
    SplitFileDataset,
    SplitFileDatasetFT,
    antispoof_collate,
    antispoof_collate_ft,
    preprocess,
    preprocess_strong,
    preprocess_v3,
    preprocess_val,
)
from models.minifasnet import build_model, build_model_ft


def parse_args():
    p = argparse.ArgumentParser(description="Train MiniFASNet anti-spoofing")

    # Data
    p.add_argument("--data", required=True, help="Đường dẫn dataset")
    p.add_argument("--format", choices=["celeba", "flat"], default="celeba",
                   help="Format dataset: celeba (CelebA-Spoof) hoặc flat (live/spoof)")
    p.add_argument("--label-file", default=None,
                   help="Label file (CelebA format). Mặc định tự tìm.")
    p.add_argument("--subset", type=int, default=None,
                   help="Chỉ dùng N ảnh (balanced live/spoof)")
    p.add_argument("--precropped", action="store_true",
                   help="Ảnh đã crop sẵn mặt (vd: dataset HuggingFace) — "
                        "bỏ qua bước RetinaFace detect/crop, nhanh hơn")
    p.add_argument("--val-split", type=float, default=0.15,
                   help="Tỉ lệ validation split khi dùng random_split "
                        "(bỏ qua nếu --split-dir được set)")
    p.add_argument("--split-dir", default=None,
                   help="Thư mục chứa train_split.txt + val_split.txt "
                        "(subject-aware split — tạo bằng create_subject_split.py). "
                        "Khi set, override random_split → val tin cậy hơn nhiều.")
    p.add_argument("--strong-aug", action="store_true",
                   help="[cũ, giữ để tương thích] Tương đương --aug strong")
    p.add_argument("--aug", choices=["basic", "strong", "v3"], default=None,
                   help="Chọn augmentation. basic = nhẹ; strong = bản dùng cho "
                        "v2 (giữ hue, chỉ làm mờ); v3 = phá shortcut màu và độ "
                        "nét (khuyến nghị — xem lý do trong data/dataset.py, "
                        "class preprocess_v3). Mặc định theo --strong-aug.")
    p.add_argument("--workers", type=int, default=4,
                   help="DataLoader num_workers (default: 4)")

    # Model
    p.add_argument("--input-size", type=int, default=80)
    p.add_argument("--embed-dim", type=int, default=128)
    p.add_argument("--base-ch", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.2)

    # Training
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--amp", action="store_true",
                   help="Mixed precision training (FP16)")
    p.add_argument("--label-smoothing", type=float, default=0.0,
                   help="Label smoothing epsilon cho CrossEntropyLoss "
                        "(0.05 khuyến nghị khi có subject-aware split — "
                        "chống overconfident, giúp threshold ổn định)")
    p.add_argument("--class-weight", default=None,
                   help="Trọng số class cho CrossEntropyLoss, format "
                        "'live,spoof' (VD: '2.0,1.0'). Dataset lệch 1:2 "
                        "(33%% live / 67%% spoof) → weight live gấp đôi để "
                        "cân bằng gradient mà KHÔNG cần oversampling "
                        "(oversampling lặp mẫu live → tăng nguy cơ "
                        "học thuộc subject).")
    p.add_argument("--ft-loss", action="store_true",
                   help="Bật Fourier Spectrum auxiliary loss (MultiFTNet). "
                        "Dùng MiniFASNetFT + SplitFileDatasetFT.")
    p.add_argument("--ft-weight", type=float, default=0.5,
                   help="Trọng số FT loss: total = (1-w)*CE + w*MSE. "
                        "w=0.5 khớp đúng công thức gốc MultiFTNet "
                        "(0.5*loss_cls + 0.5*loss_fea)")
    p.add_argument("--patience", type=int, default=0,
                   help="Early stopping — dừng nếu val ACER không cải "
                        "thiện sau N epoch liên tiếp (0 = tắt, default)")
    p.add_argument("--min-epochs", type=int, default=0,
                   help="Không cho early-stop trước epoch này. Với setup "
                        "mới (FT loss + class weight + input lớn hơn) model "
                        "hội tụ chậm hơn — đặt 15 để tránh dừng quá sớm.")
    p.add_argument("--resume", default=None,
                   help="Checkpoint để resume/fine-tune")
    p.add_argument("--eval-only", action="store_true",
                   help="Chỉ evaluate, không train")

    # RetinaFace crop
    p.add_argument("--retinaface", default=None,
                   help="RetinaFace ONNX path (tự tìm nếu không chỉ)")
    p.add_argument("--crop-scale", type=float, default=1.4,
                   help="Tỉ lệ mở rộng bbox khi crop mặt")

    # Output
    p.add_argument("--save-dir", default="checkpoints",
                   help="Thư mục lưu checkpoint (default: checkpoints)")
    p.add_argument("--log-interval", type=int, default=50,
                   help="In loss mỗi N batch (default: 50)")
    p.add_argument("--save-every", type=int, default=1,
                   help="Lưu checkpoint riêng epoch_N.pth mỗi N epoch "
                        "(default: 1 = lưu mỗi epoch, để chắc chắn không mất "
                        "tiến độ nếu crash giữa chừng)")

    return p.parse_args()


def build_cropper(args):
    """Trả về cropper phù hợp — NoOpCropper nếu ảnh đã crop sẵn (--precropped),
    ngược lại tìm và dùng RetinaFace ONNX."""
    if args.precropped:
        print("[*] --precropped: ảnh đã crop sẵn mặt, bỏ qua RetinaFace")
        return NoOpCropper()

    retinaface_path = find_retinaface(args)
    return FaceCropper(retinaface_path, crop_scale=args.crop_scale)


def find_retinaface(args):
    """Tìm RetinaFace ONNX — ưu tiên arg, rồi thử project paths."""
    if args.retinaface and os.path.isfile(args.retinaface):
        return args.retinaface

    candidates = [
        os.path.join(os.path.dirname(__file__), "..", "..",
                     "app", "static", "models", "retinaface_mobile.onnx"),
        os.path.join(os.path.dirname(__file__),
                     "data", "retinaface_mobile.onnx"),
    ]
    for c in candidates:
        p = os.path.abspath(c)
        if os.path.isfile(p):
            print(f"[*] Tìm thấy RetinaFace: {p}")
            return p

    print("[!] Không tìm thấy RetinaFace ONNX!")
    print("    Chỉ đường dẫn qua --retinaface hoặc copy vào app/static/models/")
    sys.exit(1)


def find_label_file(data_dir, split="train"):
    """Tìm label file trong dataset CelebA-Spoof (bao gồm nested subfolder).

    Trả về (label_path, root_dir) — root_dir là folder chứa metas/ và Data/,
    dùng làm root cho CelebASpoofDataset (path trong label relative to root_dir).
    """
    candidates = [
        os.path.join(data_dir, "metas", "intra_test", f"{split}_label.txt"),
        os.path.join(data_dir, f"{split}_label.txt"),
        os.path.join(data_dir, "label.txt"),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c, data_dir

    # Nested: tìm trong subfolder (VD: data/celeba_spoof/CelebA_Spoof/)
    if os.path.isdir(data_dir):
        for sub in os.listdir(data_dir):
            sub_path = os.path.join(data_dir, sub)
            if os.path.isdir(sub_path):
                nested = find_label_file(sub_path, split)
                if nested[0]:
                    return nested

    return None, data_dir


def build_datasets(args, cropper):
    """Tạo train + val datasets."""
    # Chọn augmentation cho train.
    # --aug có mức ưu tiên cao hơn --strong-aug (giữ lại để tương thích ngược).
    aug = args.aug
    if aug is None:
        aug = "strong" if args.strong_aug else "basic"

    if aug == "v3":
        train_preproc = preprocess_v3(args.input_size)
        print("[*] Augmentation v3: hue xoay toàn dải + đôi khi ảnh xám, "
              "độ nét hai chiều (mờ và nét), alignment jitter, random erasing")
        print("    Mục tiêu: phá shortcut màu và shortcut độ nét đã đo được "
              "ở model v2")
    elif aug == "strong":
        train_preproc = preprocess_strong(args.input_size)
        print("[*] Augmentation strong (bản v2): color jitter nhẹ, giữ hue, "
              "chỉ làm mờ")
    else:
        train_preproc = preprocess(args.input_size)
        print("[*] Augmentation basic")

    val_preproc = preprocess_val(args.input_size)

    # Ưu tiên subject-aware split khi có --split-dir
    if args.split_dir:
        train_split = os.path.join(args.split_dir, "train_split.txt")
        val_split = os.path.join(args.split_dir, "val_split.txt")
        if not (os.path.isfile(train_split) and os.path.isfile(val_split)):
            print(f"[!] Không tìm thấy {train_split} hoặc {val_split}")
            print(f"    Chạy trước: python create_subject_split.py")
            sys.exit(1)
        print(f"[*] Subject-aware split: {args.split_dir}")
        if args.ft_loss:
            # ft_size phải khớp spatial size của feature tại tap point
            # (sau stage4) = input_size // 8
            ft_size = args.input_size // 8
            train_ds = SplitFileDatasetFT(
                root=args.data, split_file=train_split,
                cropper=cropper, preproc=train_preproc, ft_size=ft_size,
            )
            val_ds = SplitFileDatasetFT(
                root=args.data, split_file=val_split,
                cropper=cropper, preproc=val_preproc, ft_size=ft_size,
            )
        else:
            train_ds = SplitFileDataset(
                root=args.data, split_file=train_split,
                cropper=cropper, preproc=train_preproc,
            )
            val_ds = SplitFileDataset(
                root=args.data, split_file=val_split,
                cropper=cropper, preproc=val_preproc,
            )
        return train_ds, val_ds

    if args.format == "flat":
        # Flat folder: live/ + spoof/
        full_ds = FlatFolderDataset(
            root=args.data,
            cropper=cropper,
            preproc=preprocess(args.input_size),
        )
        # Split train/val
        n = len(full_ds)
        n_val = int(n * args.val_split)
        n_train = n - n_val
        train_ds, val_ds = random_split(
            full_ds, [n_train, n_val],
            generator=torch.Generator().manual_seed(42)
        )
        # Val cần preprocess khác (không augment)
        # Workaround: tạo dataset riêng cho val
        val_full = FlatFolderDataset(
            root=args.data,
            cropper=cropper,
            preproc=preprocess_val(args.input_size),
        )
        _, val_ds = random_split(
            val_full, [n_train, n_val],
            generator=torch.Generator().manual_seed(42)
        )
        return train_ds, val_ds

    else:
        # CelebA-Spoof format
        if args.label_file:
            label_file = args.label_file
            root_dir = args.data
        else:
            label_file, root_dir = find_label_file(args.data, "train")
        if not label_file:
            print("[!] Không tìm thấy label file!")
            print("    Chạy prepare_dataset.py trước hoặc chỉ --label-file")
            sys.exit(1)

        print(f"[*] Label file: {label_file}")
        print(f"[*] Root dir:   {root_dir}")

        full_ds = CelebASpoofDataset(
            root=root_dir,
            label_file=label_file,
            cropper=cropper,
            preproc=preprocess(args.input_size),
            subset=args.subset,
        )

        n = len(full_ds)
        n_val = int(n * args.val_split)
        n_train = n - n_val
        train_ds, val_ds = random_split(
            full_ds, [n_train, n_val],
            generator=torch.Generator().manual_seed(42)
        )

        return train_ds, val_ds


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, args,
                    epoch, ft_criterion=None):
    """Train 1 epoch.

    Nếu ft_criterion khác None → MultiFT mode: model trả (logits, ft_pred),
    loss = (1 - ft_weight) * CE + ft_weight * MSE(ft_pred, ft_target).

    Trả về (avg_loss, accuracy, avg_ce, avg_ft).

    ce_loss và ft_loss được track RIÊNG BIỆT — nếu ft_loss không giảm qua
    các epoch nghĩa là FTGenerator không học được gì (target sai shape,
    tap point sai, hoặc target không mang tín hiệu) → cần debug ngay thay
    vì đợi hết 15 tiếng train.
    """
    model.train()
    total_loss = 0.0
    total_ce = 0.0
    total_ft = 0.0
    correct = 0
    total = 0

    use_ft = ft_criterion is not None

    for i, batch in enumerate(loader):
        if batch is None or batch[0] is None:
            continue

        if use_ft:
            imgs, ft_targets, labels = batch
            if imgs is None or len(imgs) == 0:
                continue
            ft_targets = ft_targets.to(device)
        else:
            imgs, labels = batch
            if imgs is None or len(imgs) == 0:
                continue
            ft_targets = None

        imgs = imgs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        def _forward():
            if use_ft:
                logits, ft_pred = model(imgs)
                ce = criterion(logits, labels)
                ft = ft_criterion(ft_pred, ft_targets)
                # Khớp công thức gốc MultiFTNet: 0.5*loss_cls + 0.5*loss_fea
                loss = (1.0 - args.ft_weight) * ce + args.ft_weight * ft
                return logits, loss, ce, ft
            logits = model(imgs)
            ce = criterion(logits, labels)
            return logits, ce, ce, None

        if scaler is not None:
            with torch.amp.autocast("cuda"):
                logits, loss, ce, ft = _forward()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits, loss, ce, ft = _forward()
            loss.backward()
            optimizer.step()

        bs = imgs.size(0)
        total_loss += loss.item() * bs
        total_ce += ce.item() * bs
        if ft is not None:
            total_ft += ft.item() * bs
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += bs

        if (i + 1) % args.log_interval == 0:
            n = total if total > 0 else 1
            acc = correct / n * 100
            if use_ft:
                print(f"  Epoch {epoch} [{i+1}/{len(loader)}] "
                      f"loss={total_loss/n:.4f} ce={total_ce/n:.4f} "
                      f"ft={total_ft/n:.4f} acc={acc:.1f}%")
            else:
                print(f"  Epoch {epoch} [{i+1}/{len(loader)}] "
                      f"loss={total_loss/n:.4f} acc={acc:.1f}%")

    n = total if total > 0 else 1
    return total_loss / n, correct / n * 100, total_ce / n, total_ft / n


@torch.no_grad()
def validate(model, loader, criterion, device, use_ft=False):
    """Validate, trả về avg loss, accuracy, và per-class stats.

    use_ft=True: loader trả (img, ft_target, label) — ft_target bị bỏ qua
    vì model ở eval mode chỉ trả logits (FTGenerator không chạy).
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    # Per-class tracking
    tp = {0: 0, 1: 0}  # true positive
    fp = {0: 0, 1: 0}  # false positive
    fn = {0: 0, 1: 0}  # false negative

    for batch in loader:
        if batch is None or batch[0] is None:
            continue

        if use_ft:
            imgs, _, labels = batch
        else:
            imgs, labels = batch
        if imgs is None or len(imgs) == 0:
            continue

        imgs = imgs.to(device)
        labels = labels.to(device)

        logits = model(imgs)
        loss = criterion(logits, labels)

        total_loss += loss.item() * imgs.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += imgs.size(0)

        for cls in [0, 1]:
            tp[cls] += ((preds == cls) & (labels == cls)).sum().item()
            fp[cls] += ((preds == cls) & (labels != cls)).sum().item()
            fn[cls] += ((preds != cls) & (labels == cls)).sum().item()

    avg_loss = total_loss / total if total > 0 else 0
    accuracy = correct / total * 100 if total > 0 else 0

    # APCER: spoof bị nhận nhầm là live = FN(spoof) / total_spoof
    total_spoof = tp[1] + fn[1]  # tổng spoof thực sự
    total_live = tp[0] + fn[0]   # tổng live thực sự
    apcer = fn[1] / total_spoof * 100 if total_spoof > 0 else 0
    bpcer = fn[0] / total_live * 100 if total_live > 0 else 0
    acer = (apcer + bpcer) / 2

    stats = {
        "loss": avg_loss,
        "accuracy": accuracy,
        "apcer": apcer,
        "bpcer": bpcer,
        "acer": acer,
        "live_precision": tp[0] / (tp[0] + fp[0]) * 100 if (tp[0] + fp[0]) > 0 else 0,
        "spoof_precision": tp[1] / (tp[1] + fp[1]) * 100 if (tp[1] + fp[1]) > 0 else 0,
    }
    return stats


def main():
    args = parse_args()

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Device: {device}")
    if device.type == "cuda":
        print(f"    GPU: {torch.cuda.get_device_name(0)}")
        print(f"    VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Cropper — NoOpCropper nếu --precropped, ngược lại RetinaFace
    cropper = build_cropper(args)

    # Datasets
    print(f"\n[*] Chuẩn bị dataset: {args.data}")
    train_ds, val_ds = build_datasets(args, cropper)
    print(f"    Train: {len(train_ds)} samples")
    print(f"    Val:   {len(val_ds)} samples")

    collate = antispoof_collate_ft if args.ft_loss else antispoof_collate
    train_loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True,
        num_workers=args.workers, pin_memory=True,
        collate_fn=collate, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch, shuffle=False,
        num_workers=args.workers, pin_memory=True,
        collate_fn=collate,
    )

    # Model — MiniFASNetFT nếu bật Fourier aux loss, ngược lại MiniFASNet
    factory = build_model_ft if args.ft_loss else build_model
    model = factory(
        num_classes=2,
        embed_dim=args.embed_dim,
        input_size=args.input_size,
        base_channels=args.base_ch,
        drop_rate=args.dropout,
    )
    model = model.to(device)

    # Resume / fine-tune
    start_epoch = 0
    best_acer = 100.0
    resume_ckpt = None  # giữ lại để load optimizer/scheduler sau khi tạo
    if args.resume:
        print(f"[*] Loading checkpoint: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        if "model_state_dict" in ckpt:
            # model_state_dict luôn là backbone thuần (xem phần lưu ckpt)
            if args.ft_loss:
                model.backbone.load_state_dict(ckpt["model_state_dict"])
                ft_sd = ckpt.get("ft_generator_state_dict")
                if ft_sd:
                    model.FTGenerator.load_state_dict(ft_sd)
                    print("    Resumed FTGenerator weights")
                else:
                    print("    [!] Checkpoint không có FTGenerator — "
                          "khởi tạo mới (train từ checkpoint non-FT)")
            else:
                model.load_state_dict(ckpt["model_state_dict"])
            start_epoch = ckpt.get("epoch", 0)
            best_acer = ckpt.get("best_acer", 100.0)
            print(f"    Epoch {start_epoch}, best ACER: {best_acer:.2f}%")
            resume_ckpt = ckpt
        else:
            model.load_state_dict(ckpt)
            print("    Loaded model weights (no metadata)")

    # Eval only
    if args.eval_only:
        stats = validate(model, val_loader, nn.CrossEntropyLoss(), device,
                         use_ft=args.ft_loss)
        print(f"\n{'='*50}")
        print(f"  VALIDATION RESULTS")
        print(f"{'='*50}")
        print(f"  Loss:     {stats['loss']:.4f}")
        print(f"  Accuracy: {stats['accuracy']:.2f}%")
        print(f"  APCER:    {stats['apcer']:.2f}% (spoof bị nhận là live)")
        print(f"  BPCER:    {stats['bpcer']:.2f}% (live bị nhận là spoof)")
        print(f"  ACER:     {stats['acer']:.2f}%")
        return

    # Optimizer + Scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    # Resume optimizer/scheduler state (phải làm sau khi optimizer/scheduler
    # được tạo) — nếu không, LR sẽ bị reset về giá trị ban đầu thay vì tiếp
    # tục đúng lịch cosine annealing từ epoch đã dừng.
    if resume_ckpt is not None:
        if "optimizer_state_dict" in resume_ckpt:
            optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
            print("    Resumed optimizer state")
        if "scheduler_state_dict" in resume_ckpt:
            scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
            print(f"    Resumed scheduler state (LR: "
                  f"{optimizer.param_groups[0]['lr']:.6f})")

    # Loss — CrossEntropyLoss + label smoothing (chống overconfident,
    # giúp threshold ổn định) + class weight (cân bằng live/spoof)
    class_weight = None
    if args.class_weight:
        w = [float(x) for x in args.class_weight.split(",")]
        if len(w) != 2:
            print("[!] --class-weight phải có đúng 2 giá trị 'live,spoof'")
            sys.exit(1)
        class_weight = torch.tensor(w, dtype=torch.float32, device=device)
        print(f"[*] Class weight: live={w[0]}, spoof={w[1]}")

    criterion = nn.CrossEntropyLoss(
        weight=class_weight, label_smoothing=args.label_smoothing
    )
    if args.label_smoothing > 0:
        print(f"[*] Label smoothing: {args.label_smoothing}")

    # Fourier auxiliary loss (MSE) — chỉ khi bật --ft-loss
    ft_criterion = None
    if args.ft_loss:
        ft_criterion = nn.MSELoss()
        print(f"[*] Fourier auxiliary loss BẬT — ft_weight={args.ft_weight} "
              f"(total = {1-args.ft_weight:.2f}*CE + {args.ft_weight:.2f}*MSE)")
        print(f"    ft_map size: {args.input_size // 8}×{args.input_size // 8}")

    # AMP scaler
    scaler = torch.amp.GradScaler("cuda") if args.amp and device.type == "cuda" else None
    if scaler:
        print("[*] Mixed precision training (AMP) enabled")

    # Checkpoint dir
    os.makedirs(args.save_dir, exist_ok=True)

    # Training log
    history = []
    # Early stopping counter — số epoch liên tiếp không cải thiện best_acer
    epochs_without_improve = 0

    print(f"\n{'='*50}")
    print(f"  TRAINING START")
    print(f"  Epochs: {args.epochs}, Batch: {args.batch}, LR: {args.lr}")
    if args.patience > 0:
        print(f"  Early stopping: patience={args.patience} epoch")
    print(f"{'='*50}\n")

    for epoch in range(start_epoch + 1, args.epochs + 1):
        t0 = time.time()

        # Train
        train_loss, train_acc, train_ce, train_ft = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler,
            device, args, epoch, ft_criterion=ft_criterion
        )

        # Validate
        val_stats = validate(model, val_loader, criterion, device,
                             use_ft=args.ft_loss)

        # LR step
        scheduler.step()
        lr = optimizer.param_groups[0]["lr"]

        elapsed = time.time() - t0

        # Log
        entry = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "train_ce": train_ce,
            "train_ft": train_ft,
            "val_loss": val_stats["loss"],
            "val_acc": val_stats["accuracy"],
            "apcer": val_stats["apcer"],
            "bpcer": val_stats["bpcer"],
            "acer": val_stats["acer"],
            "lr": lr,
            "time": elapsed,
        }
        history.append(entry)

        # Print
        print(f"\n  Epoch {epoch}/{args.epochs} ({elapsed:.0f}s)")
        if args.ft_loss:
            print(f"  Train — loss: {train_loss:.4f} "
                  f"(ce: {train_ce:.4f}, ft: {train_ft:.4f}), "
                  f"acc: {train_acc:.1f}%")
        else:
            print(f"  Train — loss: {train_loss:.4f}, acc: {train_acc:.1f}%")
        print(f"  Val   — loss: {val_stats['loss']:.4f}, "
              f"acc: {val_stats['accuracy']:.1f}%")
        print(f"  APCER: {val_stats['apcer']:.2f}%, "
              f"BPCER: {val_stats['bpcer']:.2f}%, "
              f"ACER: {val_stats['acer']:.2f}%")
        print(f"  LR: {lr:.6f}")

        # Save checkpoint + early-stopping counter
        is_best = val_stats["acer"] < best_acer
        if is_best:
            best_acer = val_stats["acer"]
            epochs_without_improve = 0
            print(f"  ★ New best ACER: {best_acer:.2f}%")
        else:
            epochs_without_improve += 1
            if args.patience > 0:
                print(f"  (no improve {epochs_without_improve}/"
                      f"{args.patience})")

        # "model_state_dict" LUÔN là weights của MiniFASNet thuần (backbone)
        # → evaluate.py và export_onnx.py dùng build_model() load được ngay,
        # không cần sửa. FTGenerator lưu riêng (chỉ cần khi resume training).
        if args.ft_loss:
            model_sd = model.backbone.state_dict()
            ft_sd = model.FTGenerator.state_dict()
        else:
            model_sd = model.state_dict()
            ft_sd = None

        ckpt = {
            "epoch": epoch,
            "model_state_dict": model_sd,
            "ft_generator_state_dict": ft_sd,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_acer": best_acer,
            "val_stats": val_stats,
            "args": vars(args),
        }

        # Lưu latest (mỗi epoch) + best
        torch.save(ckpt, os.path.join(args.save_dir, "latest.pth"))
        if is_best:
            torch.save(ckpt, os.path.join(args.save_dir, "best.pth"))

        # Lưu checkpoint riêng mỗi N epoch (mặc định mỗi epoch — an toàn tối đa)
        if args.save_every > 0 and epoch % args.save_every == 0:
            torch.save(ckpt, os.path.join(args.save_dir, f"epoch_{epoch}.pth"))
            print(f"  Saved: {args.save_dir}/epoch_{epoch}.pth")

        # Early stopping — chỉ cho phép sau khi đã qua min_epochs
        if (args.patience > 0
                and epochs_without_improve >= args.patience
                and epoch >= args.min_epochs):
            print(f"\n[!] Early stop: {args.patience} epoch không cải thiện. "
                  f"Best ACER: {best_acer:.2f}%")
            break

    # Save training history
    history_path = os.path.join(args.save_dir, "history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n{'='*50}")
    print(f"  TRAINING COMPLETE")
    print(f"  Best ACER: {best_acer:.2f}%")
    print(f"  Checkpoints: {args.save_dir}/")
    print(f"  History: {history_path}")
    print(f"{'='*50}")
    print(f"\n  Bước tiếp:")
    print(f"  python evaluate.py --checkpoint {args.save_dir}/best.pth")
    print(f"  python export_onnx.py --checkpoint {args.save_dir}/best.pth")


if __name__ == "__main__":
    main()
