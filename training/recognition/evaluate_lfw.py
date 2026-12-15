"""
Đánh giá MobileFaceNet trên LFW (Labeled Faces in the Wild), giao thức chuẩn
6000 cặp, 10 fold (9 fold chọn ngưỡng, 1 fold đo), kèm TAR @ FAR.

QUAN TRỌNG về ảnh đầu vào. Ảnh train CASIA-WebFace đã được align 112×112
theo mẫu 5 điểm ArcFace. LFW phải được xử lý giống vậy:

    python -m recognition.align_lfw            # một lần, ra data/lfw_aligned/
    python -m recognition.evaluate_lfw \
        --checkpoint recognition/checkpoints/run2_m05/best_lfw.pth \
        --lfw_dir recognition/data/lfw_aligned --tag run2_best

Thư mục có `align_report.json` (do align_lfw.py tạo) thì tự tắt center-crop.
Dùng thẳng ảnh deepfunneled 250×250 (`--lfw_dir recognition/data/lfw`) thì
script center-crop 150 rồi resize như bản cũ; đó là cách đã cho ra số
62,02% ở epoch 24, mặt KHÔNG nằm đúng vị trí như lúc train.

Usage (từ thư mục training):
    python -m recognition.evaluate_lfw --checkpoint <file.pth> \
        [--lfw_dir recognition/data/lfw_aligned] [--pairs recognition/data/pairs.csv] \
        [--tag ten_ket_qua] [--save_dir recognition/export/lfw_results]
"""

import argparse
import json
import os

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

from recognition.models import MobileFaceNet


# ── Đọc file pairs.txt ───────────────────────────────────────


def load_pairs(pairs_path):
    """Đọc pairs.txt (hoặc bản CSV tương đương, ví dụ pairs.csv trên Kaggle)
    theo format chuẩn LFW.

    Format gốc (.txt, phân cách bằng tab/space):
        Dòng 1:  "10  300"   (số fold, số cặp mỗi loại mỗi fold)
        Cặp cùng người:  "Tên  idx1  idx2"
        Cặp khác người:  "Tên1  idx1  Tên2  idx2"

    Format CSV (Kaggle, phân cách bằng dấu phẩy, có header + dấu phẩy thừa
    cuối dòng match):
        Dòng 1:  "name,imagenum1,imagenum2,"
        Cặp cùng người:  "Tên,idx1,idx2,"
        Cặp khác người:  "Tên1,idx1,Tên2,idx2"

    Tự nhận diện delimiter dựa trên đuôi file / ký tự phân cách trong dòng đầu.

    Returns:
        list of ((name1, idx1), (name2, idx2), is_same)
    """
    pairs = []
    with open(pairs_path, "r") as f:
        lines = [l.rstrip("\n") for l in f.readlines()]

    is_csv = pairs_path.lower().endswith(".csv") or "," in lines[0]
    delimiter = "," if is_csv else None  # None = split() theo whitespace

    for line_idx, line in enumerate(lines):
        raw = line.strip()
        if not raw:
            continue

        parts = raw.split(delimiter) if delimiter else raw.split()
        # Loại bỏ field rỗng do dấu phẩy thừa cuối dòng CSV
        parts = [p.strip() for p in parts if p.strip() != ""]

        # Bỏ dòng header: "name,imagenum1,imagenum2" hoặc "10  300"
        if line_idx == 0 and (not parts[-1].lstrip("-").isdigit() or len(parts) <= 2):
            continue
        if line_idx == 0 and len(parts) == 2:
            continue

        if len(parts) == 3:
            # Cùng người: name idx1 idx2
            name, i1, i2 = parts
            pairs.append((
                (name, int(i1)),
                (name, int(i2)),
                True,
            ))
        elif len(parts) == 4:
            # Khác người: name1 idx1 name2 idx2
            n1, i1, n2, i2 = parts
            pairs.append((
                (n1, int(i1)),
                (n2, int(i2)),
                False,
            ))

    return pairs


def build_path(lfw_dir, name, idx):
    """Tạo đường dẫn ảnh LFW: lfw/Ten_Nguoi/Ten_Nguoi_0001.jpg"""
    return os.path.join(lfw_dir, name, f"{name}_{idx:04d}.jpg")


# ── Đánh giá 10-fold ─────────────────────────────────────────


def find_best_threshold(similarities, labels, thresholds):
    """Tìm ngưỡng cho accuracy cao nhất trên tập train fold."""
    best_acc = 0.0
    best_threshold = 0.0

    for threshold in thresholds:
        predictions = similarities > threshold
        acc = np.mean(predictions == labels)
        if acc > best_acc:
            best_acc = acc
            best_threshold = threshold

    return best_threshold, best_acc


def evaluate_10fold(similarities, labels, num_folds=10):
    """10-fold cross validation theo protocol LFW chuẩn.

    Mỗi fold: dùng 9 fold còn lại tìm threshold, test trên fold hiện tại.
    Cách này tránh overfitting threshold vào tập test.
    """
    thresholds = np.arange(-1.0, 1.0, 0.001)
    n = len(labels)
    fold_size = n // num_folds

    accuracies = []
    best_thresholds = []

    for fold in range(num_folds):
        # Chia train/test cho fold này
        test_start = fold * fold_size
        test_end = test_start + fold_size if fold < num_folds - 1 else n

        test_mask = np.zeros(n, dtype=bool)
        test_mask[test_start:test_end] = True
        train_mask = ~test_mask

        # Tìm threshold tốt nhất trên train fold
        threshold, _ = find_best_threshold(
            similarities[train_mask], labels[train_mask], thresholds
        )

        # Áp dụng lên test fold
        predictions = similarities[test_mask] > threshold
        acc = np.mean(predictions == labels[test_mask])

        accuracies.append(acc)
        best_thresholds.append(threshold)

    return np.array(accuracies), np.array(best_thresholds)


def compute_tar_at_far(similarities, labels, target_far=0.01):
    """Tính TAR (True Accept Rate) tại một mức FAR (False Accept Rate) cho trước.

    Đây là chỉ số quan trọng nhất cho ứng dụng bảo mật như tủ khóa:
    "Với tỷ lệ mở nhầm cho người lạ chỉ 1%, hệ thống nhận đúng người quen bao nhiêu %?"
    """
    same_sims = similarities[labels]        # cặp cùng người
    diff_sims = similarities[~labels]       # cặp khác người

    # Tìm ngưỡng sao cho FAR = target_far
    # FAR = tỷ lệ cặp khác người bị nhận nhầm là cùng người
    threshold = np.percentile(diff_sims, (1 - target_far) * 100)

    # TAR = tỷ lệ cặp cùng người được nhận đúng ở ngưỡng đó
    tar = np.mean(same_sims > threshold)

    return tar, threshold


# ── Bộ đánh giá dùng chung (train.py gọi mỗi epoch) ─────────


class LFWBenchmark:
    """Nạp sẵn ảnh của 6000 cặp vào RAM (uint8), đo nhanh trên GPU."""

    def __init__(self, lfw_dir, pairs_path, center_crop=None, log=print):
        aligned = os.path.exists(os.path.join(lfw_dir, "align_report.json"))
        if center_crop is None:
            center_crop = not aligned
        self.lfw_dir = lfw_dir
        self.aligned = aligned
        self.center_crop = center_crop

        # Nhiều file cặp cách nhau dấu phẩy (ví dụ 4 file View 1 của LFW)
        pairs = []
        for one in pairs_path.split(","):
            pairs += load_pairs(one.strip())
        paths, index, valid = [], {}, []
        for (n1, i1), (n2, i2), same in pairs:
            p1, p2 = build_path(lfw_dir, n1, i1), build_path(lfw_dir, n2, i2)
            if not (os.path.exists(p1) and os.path.exists(p2)):
                continue
            for p in (p1, p2):
                if p not in index:
                    index[p] = len(paths)
                    paths.append(p)
            valid.append((index[p1], index[p2], same))
        if not valid:
            raise SystemExit(f"[LFW] Không thấy ảnh nào trong {lfw_dir}")
        self.n_pairs_file = len(pairs)
        self.idx1 = np.array([v[0] for v in valid])
        self.idx2 = np.array([v[1] for v in valid])
        self.labels = np.array([v[2] for v in valid], dtype=bool)

        if center_crop:
            prep = T.Compose([T.CenterCrop(150), T.Resize((112, 112))])
        else:
            prep = T.Resize((112, 112))
        imgs = np.stack([np.asarray(prep(Image.open(p).convert("RGB"))) for p in paths])
        self.images = torch.from_numpy(imgs).permute(0, 3, 1, 2).contiguous()  # uint8
        log(f"[LFW] {len(valid)}/{len(pairs)} cặp, {len(paths)} ảnh từ {lfw_dir} "
            f"({'đã align' if aligned else 'chưa align'}, "
            f"{'center-crop 150' if center_crop else 'không crop'})")

    @torch.no_grad()
    def embeddings(self, model, device, batch_size=256):
        """Embedding = normalize(f(x) + f(flip(x))), giống AIService._encode_face."""
        model.eval()
        out = []
        for i in range(0, len(self.images), batch_size):
            x = self.images[i:i + batch_size].to(device).float().div_(127.5).sub_(1.0)
            e = model(x) + model(torch.flip(x, dims=[3]))
            out.append(torch.nn.functional.normalize(e, p=2, dim=1).float().cpu())
        return torch.cat(out).numpy()

    def evaluate(self, model, device):
        emb = self.embeddings(model, device)
        sims = np.sum(emb[self.idx1] * emb[self.idx2], axis=1)
        labels = self.labels
        accs, thrs = evaluate_10fold(sims, labels)
        tar_1, thr_1 = compute_tar_at_far(sims, labels, 0.01)
        tar_01, thr_01 = compute_tar_at_far(sims, labels, 0.001)
        # Accuracy ở ngưỡng tốt nhất trên toàn bộ cặp (dùng xếp hạng checkpoint
        # trên View 1, nơi không có thứ tự 10 fold)
        _, best_acc = find_best_threshold(sims, labels, np.arange(-1.0, 1.0, 0.001))
        thr = float(thrs.mean())
        pred = sims >= thr
        tp, fp = int(np.sum(pred & labels)), int(np.sum(pred & ~labels))
        tn, fn = int(np.sum(~pred & ~labels)), int(np.sum(~pred & labels))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        self.last_similarities = sims
        return {
            "lfw_dir": self.lfw_dir,
            "aligned": self.aligned,
            "center_crop": self.center_crop,
            "n_pairs": int(len(labels)),
            "n_pairs_skipped": int(self.n_pairs_file - len(labels)),
            "lfw_accuracy_mean": float(accs.mean()),
            "lfw_accuracy_std": float(accs.std()),
            "fold_accuracies": [float(a) for a in accs],
            "best_threshold_accuracy": float(best_acc),
            "threshold": thr,
            "tar_at_far_1pct": float(tar_1),
            "threshold_far_1pct": float(thr_1),
            "tar_at_far_01pct": float(tar_01),
            "threshold_far_01pct": float(thr_01),
            "sim_same_mean": float(sims[labels].mean()),
            "sim_diff_mean": float(sims[~labels].mean()),
            "sim_gap": float(sims[labels].mean() - sims[~labels].mean()),
            "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
            "precision": prec,
            "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        }


# ── Main ─────────────────────────────────────────────────────


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[LFW] Device: {device}")

    model = MobileFaceNet(args.embedding_dim).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    ckpt_epoch = None
    if isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"])
        if "iter" in ckpt:      # định dạng mới: epoch = số epoch đã xong
            ckpt_epoch = ckpt["epoch"]
        elif "epoch" in ckpt:   # định dạng cũ: epoch đếm từ 0
            ckpt_epoch = ckpt["epoch"] + 1
        print(f"[LFW] Checkpoint {args.checkpoint}, epoch {ckpt_epoch}")
    else:
        model.load_state_dict(ckpt)

    crop = None
    if args.center_crop:
        crop = True
    if args.no_center_crop:
        crop = False
    bench = LFWBenchmark(args.lfw_dir, args.pairs, center_crop=crop)
    m = bench.evaluate(model, device)
    sims, labels = bench.last_similarities, bench.labels

    print()
    print("=" * 58)
    print("  KẾT QUẢ ĐÁNH GIÁ LFW")
    print("=" * 58)
    print(f"  Accuracy (10-fold):     {m['lfw_accuracy_mean']*100:.2f}% ± {m['lfw_accuracy_std']*100:.2f}%")
    print(f"  Ngưỡng tối ưu:          {m['threshold']:.4f}")
    print(f"  TAR @ FAR=1%:           {m['tar_at_far_1pct']*100:.2f}%  (ngưỡng {m['threshold_far_1pct']:.4f})")
    print(f"  TAR @ FAR=0.1%:         {m['tar_at_far_01pct']*100:.2f}%  (ngưỡng {m['threshold_far_01pct']:.4f})")
    print(f"  Cosine trung bình cùng / khác người: {m['sim_same_mean']:.4f} / {m['sim_diff_mean']:.4f}")
    cm = m["confusion_matrix"]
    print(f"  TP={cm['tp']} FN={cm['fn']} FP={cm['fp']} TN={cm['tn']}  "
          f"Precision {m['precision']:.4f} Recall {m['recall']:.4f} F1 {m['f1']:.4f}")
    print("=" * 58)

    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
        tag = args.tag or (f"epoch_{ckpt_epoch}" if ckpt_epoch else
                           os.path.splitext(os.path.basename(args.checkpoint))[0])
        m.update({"tag": tag, "epoch": ckpt_epoch, "checkpoint": args.checkpoint})
        npz_path = os.path.join(args.save_dir, f"lfw_raw_{tag}.npz")
        json_path = os.path.join(args.save_dir, f"lfw_metrics_{tag}.json")
        if not args.overwrite and (os.path.exists(json_path) or os.path.exists(npz_path)):
            raise SystemExit(f"[LFW] {json_path} đã có. Đặt --tag khác hoặc thêm --overwrite.")
        np.savez(npz_path, similarities=sims, labels=labels)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(m, f, ensure_ascii=False, indent=2)
        print(f"  Đã lưu: {npz_path}")
        print(f"  Đã lưu: {json_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Đánh giá MobileFaceNet trên LFW")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--lfw_dir", default="recognition/data/lfw_aligned")
    parser.add_argument("--pairs", default="recognition/data/pairs.csv")
    parser.add_argument("--embedding_dim", type=int, default=128)
    parser.add_argument("--center_crop", action="store_true",
                        help="ép center-crop 150 (cách cũ, cho ảnh deepfunneled)")
    parser.add_argument("--no_center_crop", action="store_true",
                        help="ép tắt center-crop")
    parser.add_argument("--tag", default=None, help="tên file kết quả lfw_metrics_<tag>.json")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--save_dir", default="recognition/export/lfw_results",
                        help="'' để không lưu")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
