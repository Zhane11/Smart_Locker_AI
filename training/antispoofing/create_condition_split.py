"""
Tạo train/val split theo ĐIỀU KIỆN THU NHẬN cho CelebA-Spoof.

BỐI CẢNH — vì sao cần script này (đo ngày 20/09/2026):

`create_subject_split.py` đã xử lý đúng vấn đề subject leak, nhưng val sinh ra
vẫn dễ hơn test rất nhiều. Lý do: val được tách từ chính train pool nên thừa
hưởng cùng điều kiện thu nhận. Đo trên metadata gốc cho thấy tập test của
CelebA-Spoof có phân bố điều kiện khác hẳn train, và chỉ ở 2 loại tấn công:

    Loại              Split   Normal  Strong   Back   Dark   Indoor  Outdoor
    UpperBodyMask     train    61.4%   18.0%  10.4%  10.1%    73.7%   26.3%
    UpperBodyMask     test     98.9%    1.1%   0.0%   0.0%    99.9%    0.1%
    PC                train    61.7%   17.4%  10.1%  10.8%    78.1%   21.9%
    PC                test    100.0%    0.0%   0.0%   0.0%   100.0%    0.0%
    Photo (đối chứng) train    63.0%   18.1%   9.5%   9.3%    77.7%   22.3%
    Photo (đối chứng) test     74.6%   12.4%   5.2%   7.8%    88.2%   11.8%

Hệ quả đo được trên model v2 (threshold 0.981): 8/10 loại tấn công có APCER
0-1.6%, nhưng UpperBodyMask 40.4% và PC 31.2%. Hai loại này chiếm 26.6% số ảnh
spoof của test nhưng gây khoảng 70% tổng lỗi. Nếu chúng đạt mức 8 loại còn lại,
ACER sẽ từ 8.13% xuống 2.38%.

GIẢI PHÁP: ngoài subject-disjoint, script này sinh thêm một tập val "khó"
(`val_hard_split.txt`) chỉ gồm các ảnh có điều kiện giống test — indoor +
normal light.

KẾT QUẢ KIỂM CHỨNG (20/09/2026) — val_hard theo metadata KHÔNG đủ:

    Tập đo           ACER (model v2)
    val thường            0.42%
    val_hard              0.46%
    test thật             7.87%

Lọc theo illumination và environment gần như không làm val khó lên. Nguyên
nhân thật nằm ở đặc trưng ảnh chứ không ở nhãn điều kiện: ảnh Upper Body Mask
của test có 45.6% diện tích màu đỏ (train 1.4%) và ảnh PC của test nét gấp 2.05
lần train. Model v2 học màu và độ nét làm shortcut.

Vì vậy val_hard ở đây chỉ nên dùng như một kiểm tra phụ. Công cụ đo chính là
`stress_test.py` — đánh giá theo từng loại tấn công kèm can thiệp màu/độ nét.

Output trong `--output-dir`:
    train_split.txt       — dùng để train (subject-disjoint với val)
    val_split.txt         — val thường, so sánh được với các lần train trước
    val_hard_split.txt    — val khó, tập con của val_split, mô phỏng test
    split_report.json     — thống kê chi tiết để đối chiếu

Cách chạy:
    python create_condition_split.py

Sau đó train và theo dõi CẢ HAI val:
    python train.py --data data/celeba_cropped --precropped \
        --split-dir data/celeba_cropped --strong-aug ...

Lưu ý: file train_label.json khoảng 84 MB, load hết vào RAM tốn ~1.5 GB.
"""

import argparse
import json
import os
import random
from collections import defaultdict, Counter

# ── Ánh xạ metadata CelebA-Spoof ────────────────────────────
# Mỗi entry trong train_label.json là list 44 phần tử:
#   index 0-39 : 40 face attributes (không dùng ở đây)
#   index 40   : spoof type
#   index 41   : illumination condition
#   index 42   : environment
#   index 43   : nhãn live/spoof (0 = live, 1 = spoof)
IDX_SPOOF_TYPE = 40
IDX_ILLUMINATION = 41
IDX_ENVIRONMENT = 42
IDX_LABEL = 43

SPOOF_TYPE_NAMES = {
    0: "Live", 1: "Photo", 2: "Poster", 3: "A4", 4: "Face Mask",
    5: "Upper Body Mask", 6: "Region Mask", 7: "PC", 8: "Pad",
    9: "Phone", 10: "3D Mask",
}
ILLUMINATION_NAMES = {0: "Live", 1: "Normal", 2: "Strong", 3: "Back", 4: "Dark"}
ENVIRONMENT_NAMES = {0: "Live", 1: "Indoor", 2: "Outdoor"}

# Hai loại tấn công mà model v2 không tổng quát hoá được
WEAK_TYPES = {5, 7}  # Upper Body Mask, PC

# Điều kiện đặc trưng của test set ở hai loại trên
TEST_LIKE_ILLUMINATION = 1  # Normal
TEST_LIKE_ENVIRONMENT = 1   # Indoor


def parse_args():
    p = argparse.ArgumentParser(
        description="Tạo condition-aware train/val split cho CelebA-Spoof")
    p.add_argument(
        "--original-label",
        default="data/celeba_spoof/CelebA_Spoof/metas/intra_test/train_label.txt",
        help="Label gốc dạng txt (chứa subject ID trong path)")
    p.add_argument(
        "--meta-json",
        default="data/celeba_spoof/CelebA_Spoof/metas/intra_test/train_label.json",
        help="Metadata JSON (chứa spoof type, illumination, environment)")
    p.add_argument(
        "--crop-label", default="data/celeba_cropped/label.txt",
        help="Label sau pre-crop (crops/NNNNNN.jpg <label>)")
    p.add_argument("--output-dir", default="data/celeba_cropped")
    p.add_argument("--val-ratio", type=float, default=0.15,
                   help="Tỉ lệ subject cho val (default 0.15)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--min-hard-per-type", type=int, default=800,
        help="Số ảnh tối thiểu mỗi loại yếu cần có trong val_hard. "
             "Nếu không đủ, script tăng val-ratio và cảnh báo.")
    return p.parse_args()


def load_source_metadata(original_label, meta_json):
    """Đọc label gốc + metadata, trả mapping line_idx → thông tin ảnh.

    Returns:
        info_of_idx: dict line_idx → dict(subject, label, spoof_type,
                     illumination, environment)
    """
    print(f"[*] Đọc label gốc: {original_label}")
    paths = []
    with open(original_label) as f:
        for line in f:
            parts = line.strip().split()
            if parts:
                paths.append(parts[0])
    print(f"    {len(paths)} dòng")

    print(f"[*] Đọc metadata JSON: {meta_json}")
    print("    (file lớn, mất khoảng 30-60 giây)")
    with open(meta_json) as f:
        meta = json.load(f)
    print(f"    {len(meta)} entry")

    info_of_idx = {}
    missing_meta = 0
    for i, path in enumerate(paths):
        m = meta.get(path)
        if m is None:
            missing_meta += 1
            continue
        # Path dạng: Data/train/<subject_id>/<live|spoof>/NNNNNN.jpg
        segments = path.split("/")
        if len(segments) < 3:
            missing_meta += 1
            continue
        info_of_idx[i] = {
            "subject": segments[2],
            "label": m[IDX_LABEL],
            "spoof_type": m[IDX_SPOOF_TYPE],
            "illumination": m[IDX_ILLUMINATION],
            "environment": m[IDX_ENVIRONMENT],
        }

    if missing_meta:
        print(f"    [!] {missing_meta} dòng không có metadata, đã bỏ qua")
    print(f"    {len(info_of_idx)} dòng có đủ metadata, "
          f"{len(set(v['subject'] for v in info_of_idx.values()))} subject unique")
    return info_of_idx


def load_crops(crop_label, info_of_idx):
    """Ghép crop đã tạo với metadata nguồn.

    Returns:
        subject_samples: dict subject → list[dict(line, label, spoof_type, ...)]
    """
    print(f"[*] Đọc crop label: {crop_label}")
    subject_samples = defaultdict(list)
    orphan = 0

    with open(crop_label) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            crop_path, label = parts[0], int(parts[-1])
            # Tên file crop = line index của label gốc (prepare_dataset.py
            # đánh số tuần tự), nên khôi phục được metadata nguồn
            idx = int(crop_path.split("/")[-1].split(".")[0])
            info = info_of_idx.get(idx)
            if info is None:
                orphan += 1
                continue
            if info["label"] != label:
                # Nhãn crop lệch nhãn nguồn — bỏ để tránh nhiễu
                orphan += 1
                continue
            subject_samples[info["subject"]].append({
                "line": line,
                "label": label,
                "spoof_type": info["spoof_type"],
                "illumination": info["illumination"],
                "environment": info["environment"],
            })

    total = sum(len(v) for v in subject_samples.values())
    print(f"    {total} crop ghép được metadata, {len(subject_samples)} subject")
    if orphan:
        print(f"    [!] {orphan} crop không ghép được, đã bỏ qua")
    return subject_samples


def is_test_like(sample):
    """Ảnh có điều kiện giống test set không (indoor + normal light)."""
    return (sample["illumination"] == TEST_LIKE_ILLUMINATION
            and sample["environment"] == TEST_LIKE_ENVIRONMENT)


def split_subjects(subject_samples, val_ratio, seed):
    """Chia subject thành train/val, stratified theo class composition.

    Chia ngẫu nhiên trong từng nhóm, KHÔNG ưu tiên subject nào. Lý do: dataset
    có 8192 subject và khoảng 30 nghìn ảnh cho mỗi loại tấn công, nên val lấy
    15% subject đã dư ảnh để đo APCER từng loại. Nếu cố dồn subject "khó" vào
    val thì train mất chính dữ liệu của hai loại đang yếu — phản tác dụng.
    """
    has_live = {s: any(x["label"] == 0 for x in v)
                for s, v in subject_samples.items()}
    has_spoof = {s: any(x["label"] == 1 for x in v)
                 for s, v in subject_samples.items()}

    both, live_only, spoof_only = [], [], []
    for s in subject_samples:
        if has_live[s] and has_spoof[s]:
            both.append(s)
        elif has_live[s]:
            live_only.append(s)
        else:
            spoof_only.append(s)

    print(f"[*] Phân loại subject: both={len(both)}, "
          f"live-only={len(live_only)}, spoof-only={len(spoof_only)}")

    rng = random.Random(seed)

    def split_group(group):
        g = list(group)
        rng.shuffle(g)
        n_val = int(len(g) * val_ratio)
        return g[n_val:], g[:n_val]  # (train, val)

    train_both, val_both = split_group(both)
    train_live, val_live = split_group(live_only)
    train_spoof, val_spoof = split_group(spoof_only)

    train_subj = set(train_both + train_live + train_spoof)
    val_subj = set(val_both + val_live + val_spoof)
    assert train_subj.isdisjoint(val_subj), "Subject bị trùng giữa train và val"
    return train_subj, val_subj


def write_split(path, subject_samples, subject_set, keep=None):
    """Ghi split file. `keep` là hàm lọc thêm (dùng cho val_hard)."""
    stats = {
        "n": 0, "live": 0, "spoof": 0,
        "by_type": Counter(), "by_illumination": Counter(),
        "by_environment": Counter(),
    }
    with open(path, "w") as f:
        for subj, samples in subject_samples.items():
            if subj not in subject_set:
                continue
            for s in samples:
                if keep is not None and not keep(s):
                    continue
                f.write(s["line"] + "\n")
                stats["n"] += 1
                stats["live" if s["label"] == 0 else "spoof"] += 1
                stats["by_type"][s["spoof_type"]] += 1
                stats["by_illumination"][s["illumination"]] += 1
                stats["by_environment"][s["environment"]] += 1
    return stats


def print_stats(name, stats):
    n = stats["n"]
    if n == 0:
        print(f"[!] {name}: rỗng")
        return
    print(f"[+] {name}: {n} ảnh "
          f"({stats['live']} live [{stats['live']/n*100:.1f}%], "
          f"{stats['spoof']} spoof [{stats['spoof']/n*100:.1f}%])")
    weak_total = sum(stats["by_type"][t] for t in WEAK_TYPES)
    print(f"    Hai loại yếu (Upper Body Mask + PC): {weak_total} ảnh "
          f"[{weak_total/n*100:.1f}%]")


def main():
    args = parse_args()

    info_of_idx = load_source_metadata(args.original_label, args.meta_json)
    subject_samples = load_crops(args.crop_label, info_of_idx)

    train_subj, val_subj = split_subjects(
        subject_samples, args.val_ratio, args.seed)
    print(f"[*] Chia subject: train={len(train_subj)}, val={len(val_subj)}")

    os.makedirs(args.output_dir, exist_ok=True)
    train_path = os.path.join(args.output_dir, "train_split.txt")
    val_path = os.path.join(args.output_dir, "val_split.txt")
    hard_path = os.path.join(args.output_dir, "val_hard_split.txt")

    print()
    train_stats = write_split(train_path, subject_samples, train_subj)
    print_stats("train_split.txt", train_stats)

    val_stats = write_split(val_path, subject_samples, val_subj)
    print_stats("val_split.txt", val_stats)

    # val_hard: giữ toàn bộ live của val (để tính BPCER trên cùng nền so sánh),
    # còn spoof thì chỉ lấy ảnh có điều kiện giống test
    def keep_hard(s):
        if s["label"] == 0:
            return True
        return is_test_like(s)

    hard_stats = write_split(hard_path, subject_samples, val_subj, keep=keep_hard)
    print_stats("val_hard_split.txt", hard_stats)

    # ── Kiểm tra val_hard có đủ ảnh hai loại yếu không ──
    print()
    print("[*] Số ảnh mỗi loại yếu trong val_hard:")
    warn = False
    for t in sorted(WEAK_TYPES):
        cnt = hard_stats["by_type"][t]
        flag = "" if cnt >= args.min_hard_per_type else "  << QUÁ ÍT"
        if cnt < args.min_hard_per_type:
            warn = True
        print(f"    {SPOOF_TYPE_NAMES[t]:<18}{cnt:6d}{flag}")

    if warn:
        print(f"\n[!] Một số loại có dưới {args.min_hard_per_type} ảnh trong "
              f"val_hard. APCER đo trên nhóm đó sẽ nhiễu.")
        print(f"    Cách xử lý: chạy lại với --val-ratio 0.20 "
              f"hoặc --seed khác.")

    # ── Train phải giữ đủ dữ liệu hai loại yếu ──
    # Val lấy mất quá nhiều ảnh của chính hai loại model đang yếu là phản
    # tác dụng: đo tốt hơn nhưng học kém đi.
    print()
    print("[*] Tỉ trọng hai loại yếu trong train (cần gần mức tự nhiên ~14%):")
    for t in sorted(WEAK_TYPES):
        n_train = train_stats["by_type"][t]
        n_val = val_stats["by_type"][t]
        total = n_train + n_val
        if total == 0:
            continue
        pct_in_train = n_train / total * 100
        flag = "" if pct_in_train >= 80 else "  << TRAIN MẤT QUÁ NHIỀU"
        print(f"    {SPOOF_TYPE_NAMES[t]:<18}train={n_train:6d}  val={n_val:6d}"
              f"  (train giữ {pct_in_train:.1f}%){flag}")

    # ── So sánh phân bố điều kiện train vs val_hard ──
    print()
    print("[*] Phân bố điều kiện (kiểm tra val_hard có giống test không):")
    print(f"    {'Tập':<16}{'Normal':>9}{'Strong':>9}{'Back':>8}{'Dark':>8}")
    for label, st in (("train", train_stats), ("val", val_stats),
                      ("val_hard", hard_stats)):
        tot = sum(st["by_illumination"][i] for i in (1, 2, 3, 4))
        if tot == 0:
            continue
        row = "".join(
            f"{st['by_illumination'][i]/tot*100:8.1f}%" for i in (1, 2, 3, 4))
        print(f"    {label:<16}{row}")
    print("    (test set thật: Normal ~99-100%, ba loại còn lại ~0%)")

    # ── Lưu report ──
    report = {
        "seed": args.seed,
        "val_ratio": args.val_ratio,
        "n_subject_train": len(train_subj),
        "n_subject_val": len(val_subj),
        "splits": {},
    }
    for name, st in (("train", train_stats), ("val", val_stats),
                     ("val_hard", hard_stats)):
        report["splits"][name] = {
            "n": st["n"], "live": st["live"], "spoof": st["spoof"],
            "by_spoof_type": {SPOOF_TYPE_NAMES.get(k, str(k)): v
                              for k, v in sorted(st["by_type"].items())},
            "by_illumination": {ILLUMINATION_NAMES.get(k, str(k)): v
                                for k, v in sorted(st["by_illumination"].items())},
            "by_environment": {ENVIRONMENT_NAMES.get(k, str(k)): v
                               for k, v in sorted(st["by_environment"].items())},
        }
    report_path = os.path.join(args.output_dir, "split_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n[+] Thống kê chi tiết: {report_path}")

    print()
    print("=" * 70)
    print("BƯỚC TIẾP THEO")
    print("=" * 70)
    print("1. Train như bình thường (train.py đọc train_split.txt + val_split.txt):")
    print("   python train.py --data data/celeba_cropped --precropped \\")
    print("       --split-dir data/celeba_cropped --strong-aug \\")
    print("       --input-size 112 --dropout 0.3 --label-smoothing 0.1 \\")
    print("       --weight-decay 1e-3 --ft-loss --ft-weight 0.5 \\")
    print("       --patience 6 --min-epochs 15 --epochs 30 --batch 128 --amp")
    print()
    print("   Bỏ --class-weight: dataset có tỉ lệ live:spoof = 1:2, đặt")
    print("   live=2 như lần trước là thiên lệch ngược hướng bảo mật.")
    print()
    print("2. Sau khi train xong, đánh giá trên val_hard để biết model có")
    print("   tổng quát hoá sang điều kiện lạ hay không:")
    print("   python evaluate.py --checkpoint checkpoints/best.pth \\")
    print("       --data data/celeba_cropped --precropped \\")
    print("       --label-file data/celeba_cropped/val_hard_split.txt \\")
    print("       --output-dir eval_results_valhard")
    print()
    print("   Nếu ACER trên val_hard vẫn thấp hơn nhiều so với test thật,")
    print("   nghĩa là val_hard chưa đủ khó — cần siết thêm tiêu chí lọc.")


if __name__ == "__main__":
    main()
