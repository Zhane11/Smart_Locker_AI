"""
Train MobileFaceNet + ArcFace cho face recognition.

Ba cách chạy (từ thư mục `training`):

1. Train từ đầu:
    python -m recognition.train --data_root recognition/data/casia_webface \
        --save_dir recognition/checkpoints/run_x

2. Train tiếp từ một checkpoint cũ với LỊCH MỚI (nạp trọng số model + ArcFace,
   bỏ optimizer cũ, đếm epoch lại từ 0, lưu vào save_dir mới):
    python -m recognition.train --init_from recognition/checkpoints/mobilefacenet_best.pth \
        --save_dir recognition/checkpoints/run2_m05 --margin 0.5 ...

3. Chạy tiếp đúng run đang dở (máy tắt, Ctrl+C, mất điện):
    python -m recognition.train --resume recognition/checkpoints/run2_m05/last.pth
   Khôi phục model, ArcFace, optimizer, GradScaler, cấu hình, epoch, VỊ TRÍ
   trong epoch (thứ tự xáo trộn cố định theo seed + epoch), LFW tốt nhất.

Mỗi run ghi vào save_dir:
    last.pth                 trạng thái đầy đủ, ghi đè mỗi --save_every_iters
                             vòng lặp, cuối mỗi epoch và khi Ctrl+C
    epoch_XX.pth             trạng thái cuối epoch XX (đánh số từ 1)
    best_lfw.pth             epoch tốt nhất theo LFW View 1 (3.200 cặp
                             DevTrain + DevTest, bộ dành cho phát triển model).
                             Không chọn theo val split (cùng identity với train)
                             và không chọn theo 6.000 cặp View 2 (số báo cáo).
    train.log                toàn bộ dòng in ra màn hình
    history.csv              mỗi epoch một dòng: loss, acc, LR, margin, LFW...
    lfw_epoch_XX.json        số LFW của từng epoch (ảnh LFW đã align)

Cấu trúc data mong đợi (folder-based, ảnh 112×112 đã align theo mẫu ArcFace):
    recognition/data/casia_webface/<identity>/<ảnh>.jpg
"""

import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import autocast, GradScaler
from torch.utils.data import DataLoader, Sampler, Subset

from recognition.models import MobileFaceNet, ArcFaceHead
from recognition.data.dataset import FaceDataset, get_train_transforms

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # tensorboard chưa cài thì vẫn train được
    SummaryWriter = None


# ── Config ───────────────────────────────────────────────────

DEFAULT_CFG = {
    # Data
    "img_size": 112,
    "batch_size": 128,
    "num_workers": 4,
    "val_ratio": 0.01,      # 1% để theo dõi, cùng identity với train
    "split_seed": 42,       # PHẢI giữ 42 để val không lẫn vào train khi train tiếp
    "shuffle_seed": 0,

    # Model
    "embedding_dim": 128,

    # ArcFace
    "arcface_s": 64.0,
    "arcface_m": 0.35,
    # Margin: m = margin_init tới epoch margin_start_epoch, tăng tuyến tính lên
    # arcface_m tại epoch margin_full_epoch (tính theo vòng lặp, không nhảy bậc).
    "margin_init": 0.0,
    "margin_start_epoch": 5,
    "margin_full_epoch": 20,

    # Training
    "epochs": 40,
    "lr": 0.1,
    "momentum": 0.9,
    "weight_decay": 5e-4,
    "lr_milestones": [5, 20, 30],
    "gamma": 0.1,
    # Warmup LR tuyến tính theo vòng lặp, từ lr * warmup_factor lên lr.
    "warmup_epochs": 2,
    "warmup_factor": 0.0,
    # Gradient clipping: None = tắt (unscale_ mỗi vòng tốn đồng bộ GPU).
    "grad_clip": None,
}


# ── Log ra cả màn hình lẫn file ──────────────────────────────


class Logger:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, *parts):
        line = " ".join(str(p) for p in parts)
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


# ── Lịch LR + margin (tính theo vòng lặp) ────────────────────


def lr_at(cfg, epoch, it, iters_per_epoch):
    """LR tại vòng lặp `it` của `epoch` (epoch đếm từ 0)."""
    base = cfg["lr"]
    warm_iters = int(cfg["warmup_epochs"] * iters_per_epoch)
    g = epoch * iters_per_epoch + it
    if g < warm_iters:
        f0 = cfg["warmup_factor"]
        return base * (f0 + (1.0 - f0) * (g + 1) / warm_iters)
    lr = base
    for ms in cfg["lr_milestones"]:
        if epoch >= ms:
            lr *= cfg["gamma"]
    return lr


def margin_at(cfg, epoch, it, iters_per_epoch):
    m0, m1 = cfg["margin_init"], cfg["arcface_m"]
    start, full = cfg["margin_start_epoch"], cfg["margin_full_epoch"]
    pos = epoch + it / iters_per_epoch
    if pos < start:
        return m0
    if pos >= full or full <= start:
        return m1
    return m0 + (m1 - m0) * (pos - start) / (full - start)


# ── Sampler xáo trộn cố định, chạy tiếp giữa epoch được ─────


class ResumableSampler(Sampler):
    """Hoán vị theo (seed, epoch); bắt đầu từ vị trí `start` trong hoán vị.

    Nhờ vậy resume giữa epoch lấy đúng các ảnh còn lại của epoch đó.
    """

    def __init__(self, n, seed):
        self.n = n
        self.seed = seed
        self.epoch = 0
        self.start = 0

    def set_epoch(self, epoch, start=0):
        self.epoch = epoch
        self.start = start

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed * 100003 + self.epoch)
        perm = torch.randperm(self.n, generator=g).tolist()
        return iter(perm[self.start:])

    def __len__(self):
        return self.n - self.start


# ── Validation (theo dõi, không dùng chọn checkpoint) ───────


@torch.no_grad()
def validate(model, arcface, val_loader, device):
    """Trả (acc không margin, acc có margin hiện tại) trên val split."""
    model.eval()
    arcface.eval()
    plain = with_m = total = 0
    for images, labels in val_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with autocast(device_type="cuda", enabled=device.type == "cuda"):
            emb = model(images)
            logits = arcface(emb, labels)
        cos = arcface.cosine(emb.float())
        plain += (cos.argmax(1) == labels).sum().item()
        with_m += (logits.argmax(1) == labels).sum().item()
        total += labels.size(0)
    model.train()
    arcface.train()
    return (plain / total, with_m / total) if total else (0.0, 0.0)


# ── Checkpoint ───────────────────────────────────────────────


def save_state(path, **state):
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)  # ghi nguyên tử: tắt máy giữa chừng không hỏng file cũ


# ── Training ─────────────────────────────────────────────────


def train(cfg, args):
    os.makedirs(args.save_dir, exist_ok=True)
    log = Logger(os.path.join(args.save_dir, "train.log"))
    log("=" * 70)
    log(f"[Train] Bắt đầu {time.strftime('%Y-%m-%d %H:%M:%S')}  argv: {' '.join(sys.argv[1:])}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"[Train] Device: {device}")
    if device.type == "cuda":
        log(f"[Train] GPU: {torch.cuda.get_device_name(0)}, "
            f"VRAM {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        torch.backends.cudnn.benchmark = True

    resume = None
    if args.resume:
        resume = torch.load(args.resume, map_location="cpu", weights_only=False)
        cfg = resume["cfg"]
        if args.epochs is not None:  # cho phép kéo dài run
            cfg["epochs"] = args.epochs
        if args.num_workers is not None:
            cfg["num_workers"] = args.num_workers
        log(f"[Train] Resume {args.resume}: epoch {resume['epoch'] + 1}, "
            f"vòng lặp {resume['iter']}")
    log("[Train] Cấu hình: " + json.dumps(cfg, ensure_ascii=False))

    # ── Data ──
    full_dataset = FaceDataset(args.data_root, transform=get_train_transforms(cfg["img_size"]))
    num_classes = full_dataset.num_classes
    n = len(full_dataset)
    n_val = max(1, int(n * cfg["val_ratio"]))
    # Giống hệt random_split(..., generator=manual_seed(42)) của lần train trước
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(cfg["split_seed"])).tolist()
    train_set = Subset(full_dataset, perm[:n - n_val])
    val_set = Subset(full_dataset, perm[n - n_val:])

    loader_kwargs = {"num_workers": cfg["num_workers"], "pin_memory": True}
    if cfg["num_workers"] > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 4

    sampler = ResumableSampler(len(train_set), cfg["shuffle_seed"])
    train_loader = DataLoader(train_set, batch_size=cfg["batch_size"], sampler=sampler,
                              drop_last=True, **loader_kwargs)
    val_loader = DataLoader(val_set, batch_size=256, shuffle=False,
                            num_workers=min(2, cfg["num_workers"]), pin_memory=True)
    iters_per_epoch = len(train_set) // cfg["batch_size"]
    log(f"[Train] Train {len(train_set)}, Val {n_val}, Classes {num_classes}, "
        f"{iters_per_epoch} vòng lặp/epoch")

    # ── Model ──
    model = MobileFaceNet(cfg["embedding_dim"]).to(device)
    arcface = ArcFaceHead(cfg["embedding_dim"], num_classes, s=cfg["arcface_s"],
                          m=cfg["arcface_m"]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        [{"params": model.parameters()}, {"params": arcface.parameters()}],
        lr=cfg["lr"], momentum=cfg["momentum"], weight_decay=cfg["weight_decay"],
    )
    use_amp = device.type == "cuda"
    scaler = GradScaler("cuda", enabled=use_amp)

    start_epoch, start_iter = 0, 0
    best_lfw, best_epoch = -1.0, None
    if resume is not None:
        model.load_state_dict(resume["model"])
        arcface.load_state_dict(resume["arcface"])
        optimizer.load_state_dict(resume["optimizer"])
        if resume.get("scaler"):
            scaler.load_state_dict(resume["scaler"])
        start_epoch, start_iter = resume["epoch"], resume["iter"]
        if start_iter >= iters_per_epoch:
            start_epoch, start_iter = start_epoch + 1, 0
        best_lfw = resume.get("best_lfw", -1.0)
        best_epoch = resume.get("best_epoch")
    elif args.init_from:
        ck = torch.load(args.init_from, map_location="cpu", weights_only=False)
        if ck.get("num_classes", num_classes) != num_classes:
            raise SystemExit(f"num_classes khác nhau: checkpoint {ck.get('num_classes')}, "
                             f"dữ liệu {num_classes}")
        model.load_state_dict(ck["model"])
        arcface.load_state_dict(ck["arcface"])
        log(f"[Train] Nạp trọng số từ {args.init_from} (epoch {ck.get('epoch', -1) + 1} "
            f"của run cũ, margin cũ {ck.get('cfg', {}).get('arcface_m')}); "
            f"optimizer mới, epoch đếm lại từ 1")

    # ── LFW ──
    lfw = sel = None
    if args.lfw_dir:
        from recognition.evaluate_lfw import LFWBenchmark
        lfw = LFWBenchmark(args.lfw_dir, args.lfw_pairs, log=log)
        if args.select_pairs:
            sel = LFWBenchmark(args.lfw_dir, args.select_pairs, log=log)

    def run_lfw(tag):
        res = lfw.evaluate(model, device)
        if sel is not None:
            s = sel.evaluate(model, device)
            res["select_view1_accuracy"] = s["best_threshold_accuracy"]
            res["select_view1_tar_at_far_1pct"] = s["tar_at_far_1pct"]
        else:  # không có View 1 thì đành chọn theo View 2
            res["select_view1_accuracy"] = res["lfw_accuracy_mean"]
        model.train()
        res["tag"] = tag
        with open(os.path.join(args.save_dir, f"lfw_{tag}.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        log(f"[LFW] {tag}: acc {res['lfw_accuracy_mean'] * 100:.2f}% ± "
            f"{res['lfw_accuracy_std'] * 100:.2f}%, TAR@FAR=1% {res['tar_at_far_1pct'] * 100:.2f}%, "
            f"TAR@FAR=0,1% {res['tar_at_far_01pct'] * 100:.2f}%, "
            f"sim cùng/khác {res['sim_same_mean']:.3f}/{res['sim_diff_mean']:.3f}; "
            f"View 1 (chọn checkpoint) {res['select_view1_accuracy'] * 100:.2f}%")
        return res

    if lfw is not None and args.eval_first and resume is None:
        run_lfw("start")

    writer = None
    if SummaryWriter is not None:
        writer = SummaryWriter(os.path.join(args.save_dir, "logs"))

    hist_path = os.path.join(args.save_dir, "history.csv")
    hist_fields = ["epoch", "loss", "train_acc_margin", "val_acc", "val_acc_margin",
                   "lr_end", "margin_end", "view1_acc", "lfw_acc", "lfw_std", "tar_far1", "tar_far01",
                   "seconds", "img_per_s", "time"]
    if not os.path.exists(hist_path):
        with open(hist_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(hist_fields)

    def state(epoch, it):
        return dict(epoch=epoch, iter=it, model=model.state_dict(),
                    arcface=arcface.state_dict(), optimizer=optimizer.state_dict(),
                    scaler=scaler.state_dict(), cfg=cfg, num_classes=num_classes,
                    best_lfw=best_lfw, best_epoch=best_epoch)

    last_path = os.path.join(args.save_dir, "last.pth")
    max_iters = args.max_iters  # chỉ để chạy thử
    model.train()
    arcface.train()

    for epoch in range(start_epoch, cfg["epochs"]):
        it0 = start_iter if epoch == start_epoch else 0
        sampler.set_epoch(epoch, it0 * cfg["batch_size"])
        loss_sum = torch.zeros(1, device=device)
        correct = torch.zeros(1, device=device)
        seen = 0
        t0 = tw = time.time()
        it = it0
        lr = margin = None
        try:
            for images, labels in train_loader:
                if it >= iters_per_epoch or (max_iters and it - it0 >= max_iters):
                    break
                lr = lr_at(cfg, epoch, it, iters_per_epoch)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr
                margin = margin_at(cfg, epoch, it, iters_per_epoch)
                arcface.set_margin(margin)

                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                with autocast(device_type="cuda", enabled=use_amp):
                    logits = arcface(model(images), labels)
                    loss = criterion(logits, labels)
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                if cfg["grad_clip"] is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        list(model.parameters()) + list(arcface.parameters()), cfg["grad_clip"])
                scaler.step(optimizer)
                scaler.update()

                correct += (logits.argmax(1) == labels).sum()
                loss_sum += loss.detach()
                seen += labels.size(0)
                it += 1

                if it % args.print_every == 0:
                    l = loss.item()
                    if not math.isfinite(l):
                        save_state(last_path, **state(epoch, it))
                        raise SystemExit(f"[Train] Loss = {l} ở epoch {epoch + 1} vòng {it}. "
                                         f"Dừng. Thử --grad_clip 5 hoặc hạ LR.")
                    dt = time.time() - tw
                    tw = time.time()
                    log(f"  Epoch {epoch + 1}/{cfg['epochs']} [{it}/{iters_per_epoch}] "
                        f"loss {l:.3f} (tb {loss_sum.item() / (it - it0):.3f}) "
                        f"acc {correct.item() / seen:.3f} lr {lr:.5f} m {margin:.3f} "
                        f"{args.print_every * cfg['batch_size'] / dt:.0f} ảnh/s")
                if args.save_every_iters and it % args.save_every_iters == 0:
                    save_state(last_path, **state(epoch, it))
        except KeyboardInterrupt:
            save_state(last_path, **state(epoch, it))
            log(f"[Train] Ctrl+C: đã lưu {last_path} (epoch {epoch + 1}, vòng {it}). "
                f"Chạy tiếp bằng --resume {last_path}")
            return

        elapsed = time.time() - t0
        n_done = it - it0
        partial = it < iters_per_epoch
        val_plain, val_m = validate(model, arcface, val_loader, device)
        tag = f"epoch_{epoch + 1:02d}" + ("_partial" if partial else "")
        res = run_lfw(tag) if lfw is not None else None
        train_acc = correct.item() / max(seen, 1)
        avg_loss = loss_sum.item() / max(n_done, 1)
        log(f"Epoch {epoch + 1}/{cfg['epochs']}{' (chưa hết epoch)' if partial else ''} — "
            f"loss {avg_loss:.4f} — train acc (có margin) {train_acc:.4f} — "
            f"val acc {val_plain:.4f} (có margin {val_m:.4f}) — LR {lr:.5f} — "
            f"margin {margin:.3f} — {elapsed / 60:.1f} phút, {seen / elapsed:.0f} ảnh/s")

        if res is not None and not partial and res["select_view1_accuracy"] > best_lfw:
            best_lfw, best_epoch = res["select_view1_accuracy"], epoch + 1
        with open(hist_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                tag, f"{avg_loss:.4f}", f"{train_acc:.4f}", f"{val_plain:.4f}", f"{val_m:.4f}",
                f"{lr:.6f}", f"{margin:.4f}",
                *( [f"{res['select_view1_accuracy']:.4f}", f"{res['lfw_accuracy_mean']:.4f}", f"{res['lfw_accuracy_std']:.4f}",
                    f"{res['tar_at_far_1pct']:.4f}", f"{res['tar_at_far_01pct']:.4f}"]
                   if res else ["", "", "", "", ""]),
                f"{elapsed:.0f}", f"{seen / elapsed:.0f}", time.strftime("%Y-%m-%d %H:%M"),
            ])
        if writer is not None:
            for k, v in [("Loss/train", avg_loss), ("Accuracy/train_margin", train_acc),
                         ("Accuracy/val", val_plain), ("LR", lr), ("Margin", margin)]:
                writer.add_scalar(k, v, epoch + 1)
            if res is not None:
                writer.add_scalar("LFW/accuracy", res["lfw_accuracy_mean"], epoch + 1)

        if partial:
            save_state(last_path, **state(epoch, it))
            log(f"[Train] Dừng sau {n_done} vòng lặp (--max_iters). Đã lưu {last_path}")
            return

        st = state(epoch + 1, 0)
        save_state(last_path, **st)
        save_state(os.path.join(args.save_dir, f"epoch_{epoch + 1:02d}.pth"), **st)
        if res is not None and best_epoch == epoch + 1:
            save_state(os.path.join(args.save_dir, "best_lfw.pth"), **st)
            log(f"  → Tốt nhất mới theo View 1: {best_lfw * 100:.2f}% (epoch {epoch + 1}, "
                f"View 2 {res['lfw_accuracy_mean'] * 100:.2f}%), lưu best_lfw.pth")

    if writer is not None:
        writer.close()
    log(f"[Train] Hoàn tất. Tốt nhất theo View 1: {best_lfw * 100:.2f}% ở epoch {best_epoch} "
        f"(best_lfw.pth). Đo lại View 2 bằng evaluate_lfw.py.")


# ── CLI ──────────────────────────────────────────────────────


def parse_args():
    p = argparse.ArgumentParser(description="Train MobileFaceNet + ArcFace")
    p.add_argument("--data_root", default="recognition/data/casia_webface")
    p.add_argument("--save_dir", default=None,
                   help="thư mục của run; khi --resume mặc định là thư mục chứa last.pth")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--resume", help="last.pth của run đang dở: chạy tiếp y nguyên")
    g.add_argument("--init_from", help="checkpoint cũ: nạp trọng số, lịch mới từ epoch 1")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch_size", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--lr_milestones", type=str, help="ví dụ 8,13,16")
    p.add_argument("--warmup_epochs", type=float)
    p.add_argument("--warmup_factor", type=float)
    p.add_argument("--margin", type=float, help="margin ArcFace đích")
    p.add_argument("--margin_init", type=float)
    p.add_argument("--margin_start_epoch", type=float)
    p.add_argument("--margin_full_epoch", type=float)
    p.add_argument("--weight_decay", type=float)
    p.add_argument("--grad_clip", type=float)
    p.add_argument("--num_workers", type=int)
    p.add_argument("--lfw_dir", default="recognition/data/lfw_aligned",
                   help="LFW đã align bằng align_lfw.py; để rỗng '' thì không đo LFW")
    p.add_argument("--lfw_pairs", default="recognition/data/pairs.csv")
    p.add_argument("--select_pairs", default=",".join(
        f"recognition/data/lfw-dataset-raw/{k}pairsDev{v}.csv"
        for k in ("match", "mismatch") for v in ("Train", "Test")),
        help="cặp LFW View 1 để chọn checkpoint; '' thì chọn theo View 2")
    p.add_argument("--eval_first", action="store_true",
                   help="đo LFW một lần trước khi train (mốc xuất phát)")
    p.add_argument("--print_every", type=int, default=100)
    p.add_argument("--save_every_iters", type=int, default=1000)
    p.add_argument("--max_iters", type=int, default=0,
                   help="chỉ chạy N vòng lặp rồi dừng (chạy thử)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = DEFAULT_CFG.copy()
    overrides = {
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
        "warmup_epochs": args.warmup_epochs, "warmup_factor": args.warmup_factor,
        "arcface_m": args.margin, "margin_init": args.margin_init,
        "margin_start_epoch": args.margin_start_epoch,
        "margin_full_epoch": args.margin_full_epoch,
        "weight_decay": args.weight_decay, "grad_clip": args.grad_clip,
        "num_workers": args.num_workers,
    }
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    if args.save_dir is None:
        args.save_dir = (os.path.dirname(os.path.abspath(args.resume)) if args.resume
                         else "recognition/checkpoints/run")
    if args.lr_milestones:
        cfg["lr_milestones"] = [float(x) for x in args.lr_milestones.split(",")]
    train(cfg, args)
