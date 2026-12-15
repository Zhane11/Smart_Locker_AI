"""
Tạo subject-aware train/val split cho CelebA-Spoof.

VẤN ĐỀ: `random_split` trong PyTorch trộn ảnh ngẫu nhiên, khiến cùng 1 người
xuất hiện ở cả train và val → model "nhớ mặt" thay vì học pattern spoof
generic → val ACER nhìn thấp lừa dối (0.74% ở lần train trước, thực chất
7.93% khi eval trên test set người khác).

GIẢI PHÁP: tách 85% subject cho train, 15% cho val — KHÔNG giao nhau. Val
chứa những người model chưa từng thấy → tín hiệu val trong lúc train phản
ánh trung thực khả năng generalize, có thể tin để early-stopping.

Output: `train_split.txt` và `val_split.txt` trong `data/celeba_cropped/`,
mỗi file format giống `label.txt` (crops/NNNNNN.jpg <label>).

Cách chạy:
    python create_subject_split.py
    # (dùng default paths và val_ratio=0.15)
"""

import argparse
import os
import random
from collections import defaultdict


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--original-label",
        default="data/celeba_spoof/CelebA_Spoof/metas/intra_test/train_label.txt",
        help="Label gốc CelebA-Spoof (path chứa subject ID)",
    )
    p.add_argument(
        "--crop-label",
        default="data/celeba_cropped/label.txt",
        help="Label sau pre-crop (chỉ có crops/NNNNNN.jpg)",
    )
    p.add_argument("--output-dir", default="data/celeba_cropped",
                   help="Nơi lưu train_split.txt, val_split.txt")
    p.add_argument("--val-ratio", type=float, default=0.15,
                   help="Tỉ lệ subject cho val (default 0.15)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()

    # ── Bước 1: build mapping crop_idx → subject_id từ label gốc ──
    print(f"[*] Đọc label gốc: {args.original_label}")
    subject_of_idx = {}
    with open(args.original_label) as f:
        for i, line in enumerate(f):
            parts = line.strip().split()
            if not parts:
                continue
            # Path format: Data/train/<subject_id>/live_or_spoof/NNNNNN.jpg
            subj = parts[0].split("/")[2]
            subject_of_idx[i] = subj
    print(f"    Tổng {len(subject_of_idx)} dòng, "
          f"{len(set(subject_of_idx.values()))} subject unique")

    # ── Bước 2: đọc crop_label để biết crop nào tồn tại (có thể fail 1 số) ──
    print(f"[*] Đọc crop label: {args.crop_label}")
    subject_samples = defaultdict(list)  # subj → [(line, label)]
    subject_has_live = defaultdict(bool)
    subject_has_spoof = defaultdict(bool)

    with open(args.crop_label) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            crop_path = parts[0]  # crops/NNNNNN.jpg
            label = int(parts[-1])
            # crop_idx = tên file (deterministic theo line_idx của label gốc)
            idx = int(crop_path.split("/")[-1].split(".")[0])
            subj = subject_of_idx.get(idx)
            if subj is None:
                continue
            subject_samples[subj].append((line, label))
            if label == 0:
                subject_has_live[subj] = True
            else:
                subject_has_spoof[subj] = True

    print(f"    {len(subject_samples)} subject có ít nhất 1 crop")

    # ── Bước 3: phân loại subject theo class-composition ──
    both = [s for s in subject_samples
            if subject_has_live[s] and subject_has_spoof[s]]
    live_only = [s for s in subject_samples
                 if subject_has_live[s] and not subject_has_spoof[s]]
    spoof_only = [s for s in subject_samples
                  if not subject_has_live[s] and subject_has_spoof[s]]
    print(f"    Both classes: {len(both)}, live-only: {len(live_only)}, "
          f"spoof-only: {len(spoof_only)}")

    # ── Bước 4: shuffle từng nhóm riêng, tách theo val_ratio ──
    # (Stratified theo class composition — giữ tỉ lệ 3 nhóm ổn định
    # ở cả train và val)
    rng = random.Random(args.seed)

    def split_group(group):
        g = list(group)
        rng.shuffle(g)
        n_val = int(len(g) * args.val_ratio)
        return g[n_val:], g[:n_val]  # (train, val)

    train_both, val_both = split_group(both)
    train_live, val_live = split_group(live_only)
    train_spoof, val_spoof = split_group(spoof_only)

    train_subj = set(train_both + train_live + train_spoof)
    val_subj = set(val_both + val_live + val_spoof)

    assert train_subj.isdisjoint(val_subj), "Subject overlap phát hiện!"
    print(f"[*] Split subject: train={len(train_subj)}, val={len(val_subj)}")

    # ── Bước 5: viết ra file ──
    os.makedirs(args.output_dir, exist_ok=True)
    train_path = os.path.join(args.output_dir, "train_split.txt")
    val_path = os.path.join(args.output_dir, "val_split.txt")

    def write_split(path, subj_set):
        n_lines, n_live, n_spoof = 0, 0, 0
        with open(path, "w") as f:
            for subj, samples_list in subject_samples.items():
                if subj not in subj_set:
                    continue
                for line, label in samples_list:
                    f.write(line + "\n")
                    n_lines += 1
                    if label == 0:
                        n_live += 1
                    else:
                        n_spoof += 1
        return n_lines, n_live, n_spoof

    tn, tl, ts = write_split(train_path, train_subj)
    vn, vl, vs = write_split(val_path, val_subj)

    print(f"[+] Train split: {train_path}")
    print(f"    {tn} samples ({tl} live [{tl/tn*100:.1f}%], "
          f"{ts} spoof [{ts/tn*100:.1f}%])")
    print(f"[+] Val   split: {val_path}")
    print(f"    {vn} samples ({vl} live [{vl/vn*100:.1f}%], "
          f"{vs} spoof [{vs/vn*100:.1f}%])")

    # Sanity check: tỉ lệ live/spoof của val phải gần train
    # (nếu lệch >5 điểm %, split bị imbalance nặng, cần rerun với seed khác)
    train_live_pct = tl / tn * 100
    val_live_pct = vl / vn * 100
    diff = abs(train_live_pct - val_live_pct)
    if diff > 5.0:
        print(f"\n[!] CẢNH BÁO: Val live%={val_live_pct:.1f} lệch "
              f"{diff:.1f} điểm so với train live%={train_live_pct:.1f}")
        print(f"    Val có thể bias — cân nhắc rerun với --seed khác")
    elif vl < 5000 or vs < 5000:
        print(f"\n[!] CẢNH BÁO: Val có ít samples (live={vl}, spoof={vs}). "
              f"APCER/BPCER có thể noise. Cân nhắc tăng --val-ratio.")
    else:
        print(f"\n[+] Class balance OK — train và val cùng tỉ lệ "
              f"(chênh {diff:.1f} điểm %)")

    print()
    print("[*] Chạy train với subject-aware split:")
    print("    python train.py --data data/celeba_cropped --precropped \\")
    print("        --split-dir data/celeba_cropped --strong-aug \\")
    print("        --label-smoothing 0.05 --weight-decay 1e-3 --dropout 0.3 \\")
    print("        --patience 5 --epochs 40 --batch 128 --amp")


if __name__ == "__main__":
    main()
