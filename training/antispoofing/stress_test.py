"""
Đánh giá anti-spoofing theo TỪNG LOẠI TẤN CÔNG, kèm kiểm tra shortcut.

VÌ SAO CẦN SCRIPT NÀY

`evaluate.py` trả về một con số ACER gộp. Con số đó che mất vấn đề thật. Đo trên
model v2 ngày 20/09/2026, threshold 0.981:

    Loại tấn công       APCER        Loại tấn công    APCER
    Upper Body Mask     40.4%        Photo             1.2%
    PC                  31.2%        A4                0.8%
    Poster               1.6%        Face Mask         0.4%
    Region Mask, Pad, Phone, 3D Mask  0.0%

Tám trên mười loại gần như hoàn hảo. Toàn bộ lỗi nằm ở hai loại, và hai loại đó
chiếm 26.6% số ảnh spoof nhưng gây khoảng 70% tổng lỗi. Nếu chúng đạt mức tám
loại còn lại, ACER sẽ từ 8.13% xuống 2.38%.

Script còn chạy ba can thiệp để phát hiện model có dựa vào shortcut không:

    khử màu     — giảm bão hoà xuống 0.25, giữ nguyên texture
    làm mờ      — GaussianBlur 5x5
    làm nét     — unsharp mask

Nếu APCER thay đổi mạnh sau một can thiệp mà can thiệp đó không hề làm ảnh trông
"thật" hơn, model đang dựa vào đặc trưng phụ. Kết quả trên model v2:

    Loại              Nguyên bản   Khử màu
    Upper Body Mask   APCER 35.0%  APCER 11.8%
    PC                APCER 27.7%  APCER 17.7%
    Phone (đối chứng) APCER  0.0%  APCER  0.5%

Cách chạy:

    # Model ONNX đang deploy
    python stress_test.py

    # Checkpoint PyTorch cụ thể
    python stress_test.py --checkpoint checkpoints/best.pth

    # Nhanh hơn, ít ảnh hơn
    python stress_test.py --per-type 120 --n-live 600

Yêu cầu: onnxruntime (chế độ ONNX) hoặc torch (chế độ checkpoint), opencv, numpy.
"""

import argparse
import json
import os
import random
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── Ánh xạ metadata CelebA-Spoof ────────────────────────────
IDX_SPOOF_TYPE = 40
IDX_LABEL = 43

SPOOF_TYPE_NAMES = {
    0: "Live", 1: "Photo", 2: "Poster", 3: "A4", 4: "Face Mask",
    5: "Upper Body Mask", 6: "Region Mask", 7: "PC", 8: "Pad",
    9: "Phone", 10: "3D Mask",
}

# Số ảnh mỗi loại trong tập test đầy đủ — dùng để tính APCER có trọng số
TEST_TYPE_COUNTS = {
    1: 3586, 2: 5421, 3: 6075, 4: 4280, 5: 6049,
    6: 3516, 7: 6476, 8: 3657, 9: 4472, 10: 3583,
}


def parse_args():
    p = argparse.ArgumentParser(
        description="Đánh giá anti-spoofing theo loại tấn công + kiểm tra shortcut")
    p.add_argument("--onnx", default="../../app/static/models/antispoof.onnx",
                   help="Model ONNX (mặc định: bản đang deploy trong app)")
    p.add_argument("--checkpoint", default=None,
                   help="Checkpoint .pth. Khi có, dùng thay cho ONNX.")
    p.add_argument("--data", default="data/celeba_cropped_test",
                   help="Thư mục crop đã pre-crop")
    p.add_argument("--label-file", default=None,
                   help="Mặc định: <data>/label.txt")
    p.add_argument(
        "--source-label",
        default="data/celeba_spoof/CelebA_Spoof/metas/intra_test/test_label.txt")
    p.add_argument(
        "--source-meta",
        default="data/celeba_spoof/CelebA_Spoof/metas/intra_test/test_label.json")
    p.add_argument("--per-type", type=int, default=250,
                   help="Số ảnh mỗi loại tấn công (default 250)")
    p.add_argument("--n-live", type=int, default=1200,
                   help="Số ảnh live (default 1200)")
    p.add_argument("--input-size", type=int, default=None,
                   help="Mặc định lấy từ model")
    p.add_argument("--threshold", type=float, default=None,
                   help="Ngưỡng cố định. Không truyền thì tự tìm ngưỡng tối ưu.")
    p.add_argument("--seed", type=int, default=20260920)
    p.add_argument("--no-interventions", action="store_true",
                   help="Bỏ qua phần kiểm tra shortcut (chạy nhanh hơn)")
    p.add_argument("--output", default=None,
                   help="Lưu kết quả ra file JSON")
    return p.parse_args()


# ── Nạp model ───────────────────────────────────────────────

class OnnxRunner:
    def __init__(self, path):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(
            path, providers=["CPUExecutionProvider"])
        self.iname = self.sess.get_inputs()[0].name
        shape = self.sess.get_inputs()[0].shape
        self.size = shape[2] if isinstance(shape[2], int) else 112
        print(f"[*] ONNX: {path}  (input {self.size}x{self.size})")

    def __call__(self, batch):
        logits = self.sess.run(None, {self.iname: batch})[0]
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return (e / e.sum(axis=1, keepdims=True))[:, 0]   # cột 0 = P(live)


class TorchRunner:
    def __init__(self, path, input_size):
        import torch
        from models.minifasnet import build_model
        self.torch = torch
        # weights_only=True an toàn hơn vì không unpickle object tuỳ ý. Checkpoint
        # của train.py có lưu thêm `args` dạng dict nên thường vẫn đọc được. Nếu
        # gặp checkpoint cũ lưu Namespace thì mới cần hạ xuống False, và chỉ nên
        # làm vậy với file do chính mình train ra.
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            print("    [!] Không đọc được ở chế độ weights_only=True. "
                  "Đang thử lại với weights_only=False.")
            print("        Chỉ làm vậy với checkpoint do chính bạn train ra.")
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
        a = ckpt.get("args", {})
        if not isinstance(a, dict):
            a = vars(a)
        self.size = input_size or a.get("input_size", 112)
        model = build_model(
            num_classes=2, embed_dim=a.get("embed_dim", 128),
            input_size=self.size, base_channels=a.get("base_ch", 64),
            drop_rate=0.0)
        sd = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(sd, strict=False)
        model.eval()
        self.model = model
        print(f"[*] Checkpoint: {path}  (epoch {ckpt.get('epoch','?')}, "
              f"input {self.size}x{self.size})")

    def __call__(self, batch):
        with self.torch.no_grad():
            logits = self.model(self.torch.from_numpy(batch))
            return self.torch.softmax(logits, dim=1)[:, 0].numpy()


# ── Can thiệp để phát hiện shortcut ─────────────────────────

def intervene_none(img):
    return img


def intervene_desaturate(img):
    """Giảm bão hoà màu, giữ nguyên cấu trúc và texture."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] *= 0.25
    return cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)


def intervene_blur(img):
    return cv2.GaussianBlur(img, (5, 5), 0)


def intervene_sharpen(img):
    blurred = cv2.GaussianBlur(img, (0, 0), 1.5)
    return cv2.addWeighted(img, 1.8, blurred, -0.8, 0)


INTERVENTIONS = [
    ("nguyên bản", intervene_none),
    ("khử màu", intervene_desaturate),
    ("làm mờ", intervene_blur),
    ("làm nét", intervene_sharpen),
]


# ── Dữ liệu ─────────────────────────────────────────────────

def build_sample(args):
    """Ghép crop với loại tấn công từ metadata nguồn, rồi lấy mẫu phân tầng."""
    label_file = args.label_file or os.path.join(args.data, "label.txt")

    print(f"[*] Đọc metadata nguồn: {args.source_meta}")
    with open(args.source_label) as f:
        src_paths = [l.split()[0] for l in f if l.strip()]
    with open(args.source_meta) as f:
        meta = json.load(f)

    type_of_crop = {}
    with open(label_file) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2:
                continue
            crop_path, label = parts[0], int(parts[-1])
            idx = int(crop_path.split("/")[-1].split(".")[0])
            if idx >= len(src_paths):
                continue
            m = meta.get(src_paths[idx])
            if m is None or m[IDX_LABEL] != label:
                continue
            type_of_crop[crop_path] = (label, m[IDX_SPOOF_TYPE])

    print(f"    Ghép được {len(type_of_crop)} crop")

    by_type = {}
    for path, (label, stype) in type_of_crop.items():
        by_type.setdefault(stype, []).append((path, label))

    rnd = random.Random(args.seed)
    sample = []
    for stype in sorted(by_type):
        n = args.n_live if stype == 0 else args.per_type
        pool = by_type[stype]
        sample += [(p, l, stype) for p, l in rnd.sample(pool, min(n, len(pool)))]
    rnd.shuffle(sample)
    print(f"    Mẫu đánh giá: {len(sample)} ảnh")
    return sample


def run_inference(runner, sample, data_dir, size, transform, batch_size=256):
    probs, labels, types = [], [], []
    buf, meta = [], []

    def flush():
        if not buf:
            return
        x = np.stack(buf).astype(np.float32)
        probs.extend(runner(x).tolist())
        labels.extend(m[0] for m in meta)
        types.extend(m[1] for m in meta)
        buf.clear()
        meta.clear()

    for path, label, stype in sample:
        img = cv2.imread(os.path.join(data_dir, path))
        if img is None:
            continue
        img = transform(img)
        img = cv2.resize(img, (size, size)).astype(np.float32) / 255.0
        buf.append(img.transpose(2, 0, 1))
        meta.append((label, stype))
        if len(buf) == batch_size:
            flush()
    flush()
    return np.array(probs), np.array(labels), np.array(types)


# ── Tính chỉ số ─────────────────────────────────────────────

def weighted_apcer(probs, types, thr):
    """APCER có trọng số theo tỉ lệ thật của từng loại trong test set."""
    num = den = 0.0
    for t, w in TEST_TYPE_COUNTS.items():
        m = types == t
        if m.sum() == 0:
            continue
        num += (probs[m] >= thr).mean() * w
        den += w
    return num / den * 100 if den else 0.0


def find_best_threshold(probs, labels, types):
    live = labels == 0
    best = (1e9, 0.5, 0.0, 0.0)
    for thr in np.linspace(0.01, 0.999, 400):
        ap = weighted_apcer(probs, types, thr)
        bp = (probs[live] < thr).mean() * 100
        acer = (ap + bp) / 2
        if acer < best[0]:
            best = (acer, thr, ap, bp)
    return best


def report_per_type(probs, labels, types, thr):
    live = labels == 0
    rows = []
    for t in sorted(TEST_TYPE_COUNTS):
        m = types == t
        if m.sum() == 0:
            continue
        rows.append({
            "type": t,
            "name": SPOOF_TYPE_NAMES[t],
            "apcer": float((probs[m] >= thr).mean() * 100),
            "n": int(m.sum()),
            "median_live_prob": float(np.median(probs[m])),
        })
    rows.sort(key=lambda r: r["apcer"], reverse=True)

    print(f"\n  {'Loại tấn công':<20}{'APCER':>9}{'n':>7}{'P(live) trung vị':>20}")
    print(f"  {'-'*56}")
    for r in rows:
        mark = "  <<" if r["apcer"] >= 10 else ""
        print(f"  {r['name']:<20}{r['apcer']:8.1f}%{r['n']:7d}"
              f"{r['median_live_prob']:20.4f}{mark}")
    print(f"  {'-'*56}")
    print(f"  {'Live thật':<20}{'':>9}{int(live.sum()):7d}"
          f"{np.median(probs[live]):20.4f}")
    return rows


def main():
    args = parse_args()

    if args.checkpoint:
        runner = TorchRunner(args.checkpoint, args.input_size)
    else:
        runner = OnnxRunner(args.onnx)
    size = args.input_size or runner.size

    sample = build_sample(args)

    results = {}
    interventions = ([INTERVENTIONS[0]] if args.no_interventions
                     else INTERVENTIONS)

    baseline_thr = args.threshold
    for name, fn in interventions:
        print(f"\n[*] Chạy: {name}")
        probs, labels, types = run_inference(
            runner, sample, args.data, size, fn)

        if name == "nguyên bản":
            if baseline_thr is None:
                acer, thr, ap, bp = find_best_threshold(probs, labels, types)
                baseline_thr = thr
                print(f"    Ngưỡng tối ưu: {thr:.3f}")
            else:
                thr = baseline_thr
                ap = weighted_apcer(probs, types, thr)
                bp = (probs[labels == 0] < thr).mean() * 100
                acer = (ap + bp) / 2
            print(f"    ACER {acer:.2f}%   APCER {ap:.2f}%   BPCER {bp:.2f}%")
            rows = report_per_type(probs, labels, types, thr)
            results["baseline"] = {
                "threshold": float(thr), "acer": float(acer),
                "apcer": float(ap), "bpcer": float(bp), "per_type": rows,
            }
        else:
            # Can thiệp dùng chung ngưỡng với baseline để so sánh được
            thr = baseline_thr
            ap = weighted_apcer(probs, types, thr)
            bp = (probs[labels == 0] < thr).mean() * 100
            print(f"    APCER {ap:.2f}%   BPCER {bp:.2f}%  (ngưỡng {thr:.3f})")
            rows = report_per_type(probs, labels, types, thr)
            results[name] = {
                "apcer": float(ap), "bpcer": float(bp), "per_type": rows,
            }

    # ── Kết luận về shortcut ──
    if not args.no_interventions:
        print(f"\n{'='*70}")
        print("KIỂM TRA SHORTCUT — APCER thay đổi thế nào sau mỗi can thiệp")
        print(f"{'='*70}")
        base = {r["name"]: r["apcer"] for r in results["baseline"]["per_type"]}
        names = [n for n, _ in interventions[1:]]
        header = "".join(f"{n:>12}" for n in names)
        print(f"  {'Loại tấn công':<20}{'nguyên bản':>12}{header}")
        print(f"  {'-'*(32+12*len(names))}")
        for r in results["baseline"]["per_type"]:
            cells = ""
            for n in names:
                v = {x["name"]: x["apcer"] for x in results[n]["per_type"]}
                cells += f"{v.get(r['name'], 0):11.1f}%"
            print(f"  {r['name']:<20}{r['apcer']:11.1f}%{cells}")
        print()
        print("  Cách đọc: can thiệp không làm ảnh 'thật' hơn, nên APCER lẽ ra")
        print("  phải giữ nguyên. Nếu một loại giảm mạnh sau khi khử màu,")
        print("  model đang dùng màu làm shortcut cho loại đó.")

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\n[+] Đã lưu: {args.output}")


if __name__ == "__main__":
    main()
