"""Đánh giá model đếm đồ: mAP theo lớp VÀ độ chính xác của số đếm.

    python evaluate_counts.py --model runs/obb/obb_640/weights/best.pt

mAP đo khung, không đo trực tiếp điều người dùng cần là "đếm có đúng không".
Script đo thêm:
- exact_match: tỉ lệ ảnh mà số đồ của MỌI lớp đều đúng
- per_class: với từng lớp, tỉ lệ ảnh đếm đúng, sai số tuyệt đối trung bình (MAE),
  và độ lệch trung bình (âm = đếm thiếu, dương = đếm thừa)

Ngưỡng conf để đếm được CHỌN TRÊN VAL (ngưỡng cho exact_match cao nhất), rồi mới
áp lên test. Không chọn ngưỡng trên chính tập test, nếu không con số báo cáo sẽ đẹp
giả (cùng cách làm với ngưỡng 0,870 của MiniFASNet).

Kết quả: eval_results/<tên run>/count_eval.json và test_per_image.csv (để xem lại
ảnh nào đếm sai).
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import yaml
from ultralytics import YOLO

from classes import CLASSES

HERE = Path(__file__).resolve().parent
SWEEP = [round(0.05 * i, 2) for i in range(2, 15)]   # 0.10 .. 0.70


def gt_counts(label_path):
    c = Counter()
    if label_path.exists():
        for line in label_path.read_text().splitlines():
            if line.strip():
                c[int(line.split()[0])] += 1
    return c


def predict_split(model, root, split, imgsz):
    """Dự đoán một lần ở conf thấp, giữ (cls, conf) để lọc theo nhiều ngưỡng."""
    img_dir = root / "images" / split
    rows = []
    files = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    for r in model.predict([str(p) for p in files], imgsz=imgsz, conf=0.05,
                           stream=True, verbose=False):
        p = Path(r.path)
        preds = list(zip(r.obb.cls.int().tolist(), r.obb.conf.tolist())) if r.obb is not None else []
        rows.append({"file": p.name, "gt": gt_counts(root / "labels" / split / (p.stem + ".txt")),
                     "preds": preds})
    return rows


def score(rows, conf):
    n = len(rows)
    exact = 0
    per = {k: {"exact": 0, "abs_err": 0, "signed_err": 0, "gt_total": 0} for k in range(len(CLASSES))}
    for row in rows:
        pc = Counter(k for k, c in row["preds"] if c >= conf)
        ok = True
        for k in range(len(CLASSES)):
            g, p = row["gt"].get(k, 0), pc.get(k, 0)
            per[k]["exact"] += int(g == p)
            per[k]["abs_err"] += abs(p - g)
            per[k]["signed_err"] += p - g
            per[k]["gt_total"] += g
            ok &= g == p
        exact += int(ok)
    return {
        "conf": conf,
        "images": n,
        "exact_match": exact / n if n else 0.0,
        "per_class": {CLASSES[k]: {"exact": v["exact"] / n, "mae": v["abs_err"] / n,
                                   "bias": v["signed_err"] / n, "gt_total": v["gt_total"]}
                      for k, v in per.items()} if n else {},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="best.pt hoặc .onnx")
    ap.add_argument("--data", default=str(HERE / "dataset" / "yolo" / "data.yaml"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=None, help="bỏ trống: chọn trên val")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.data, encoding="utf-8"))
    root = Path(cfg["path"])
    model = YOLO(args.model, task="obb")
    run_name = Path(args.model).parent.parent.name if Path(args.model).suffix == ".pt" else Path(args.model).stem
    out = Path(args.out) if args.out else HERE / "eval_results" / run_name
    out.mkdir(parents=True, exist_ok=True)

    result = {"model": str(args.model), "imgsz": args.imgsz}

    # 1) chọn ngưỡng trên val
    if args.conf is None:
        val_rows = predict_split(model, root, "val", args.imgsz)
        sweep = [score(val_rows, c) for c in SWEEP]
        best = max(sweep, key=lambda s: (s["exact_match"], s["conf"]))
        conf = best["conf"]
        result["val_sweep"] = [{"conf": s["conf"], "exact_match": s["exact_match"]} for s in sweep]
        result["val_at_conf"] = best
        print(f"Ngưỡng chọn trên val: conf={conf} (exact_match val {best['exact_match']:.1%})")
    else:
        conf = args.conf
    result["count_conf"] = conf

    # 2) đếm trên test
    test_rows = predict_split(model, root, "test", args.imgsz)
    result["test"] = score(test_rows, conf)

    # 3) mAP trên test (đo khung)
    m = model.val(data=args.data, split="test", imgsz=args.imgsz, verbose=False, plots=True,
                  project=str(out), name="val_test", exist_ok=True)
    result["test_map"] = {
        "mAP50": float(m.box.map50), "mAP50_95": float(m.box.map),
        "per_class_mAP50_95": {CLASSES[i]: float(v) for i, v in enumerate(m.box.maps[:len(CLASSES)])},
    }

    json.dump(result, open(out / "count_eval.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    with open(out / "test_per_image.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "dung_het"] + [f"{c}_gt" for c in CLASSES] + [f"{c}_pred" for c in CLASSES])
        for row in test_rows:
            pc = Counter(k for k, c in row["preds"] if c >= conf)
            g = [row["gt"].get(k, 0) for k in range(len(CLASSES))]
            p = [pc.get(k, 0) for k in range(len(CLASSES))]
            w.writerow([row["file"], int(g == p)] + g + p)

    t = result["test"]
    print(f"\nTEST ({t['images']} ảnh, conf={conf}): đếm đúng hết {t['exact_match']:.1%}, "
          f"mAP50 {result['test_map']['mAP50']:.3f}, mAP50-95 {result['test_map']['mAP50_95']:.3f}")
    print(f"{'Lớp':<12}{'đúng':>8}{'MAE':>8}{'lệch':>8}{'tổng GT':>9}")
    for c, v in t["per_class"].items():
        print(f"{c:<12}{v['exact']:>8.1%}{v['mae']:>8.3f}{v['bias']:>+8.3f}{v['gt_total']:>9}")
    print(f"Đã ghi {out / 'count_eval.json'}")


if __name__ == "__main__":
    main()
