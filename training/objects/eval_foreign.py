"""Đo model có bỏ qua vật lạ (kể cả cùng loại với 5 món) hay không, trên khung hình gốc của các đoạn quay.

Mỗi nhóm khung hình có số món "đúng" biết trước (chỉ tính 5 món mẫu). Script đếm số hộp model
báo cho từng lớp và so với số đúng.

Lưu ý: các khung này cùng cảnh với ảnh đã đưa vào train (mỗi nhóm có 1 khung được chọn gán nhãn),
nên đây là phép kiểm "model đã học đúng nhãn mới chưa", KHÔNG phải đánh giá trên dữ liệu độc lập.

Chạy (từ training/objects):
    .\\venv_train\\Scripts\\python.exe eval_foreign.py --model runs/obb/obb_800_clean/weights/best.pt
"""
import argparse
import json
from pathlib import Path

from ultralytics import YOLO

from classes import CLASSES

HERE = Path(__file__).resolve().parent
RAW = HERE / "dataset" / "raw"

# (tên nhóm, thư mục, khung đầu, khung cuối, số đúng theo lớp, mô tả)
GROUPS = [
    ("C07_but_cam", "S02-C07", 1, 122, {"but_bi": 1}, "bút mẫu + bút cam khác mẫu"),
    ("C04_3but", "S03-C04", 1, 63, {"but_bi": 1}, "bút mẫu + bút cam + bút đen"),
    ("C04_6but", "S03-C04", 64, 155, {"but_bi": 1}, "bút mẫu + 5 bút khác"),
    ("C04_7but", "S03-C04", 156, 213, {"but_bi": 1}, "bút mẫu + 6 bút khác"),
    ("C04_so_sach", "S03-C04", 214, 284, {"so_tay": 1}, "sổ KUKA + sách"),
    ("C04_sach", "S03-C04", 285, 439, {}, "chỉ có sách"),
    ("C06_vat_la", "S03-C06", 1, 385, {}, "vật lạ (kéo, USB, băng keo đen, bút lông...)"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--imgsz", type=int, default=800)
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--stride", type=int, default=3, help="lấy 1 khung mỗi n khung")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None, help="file JSON kết quả")
    args = ap.parse_args()

    model = YOLO(args.model)
    report = {"model": args.model, "imgsz": args.imgsz, "conf": args.conf, "groups": []}
    print(f"{'nhóm':14} {'khung':>5} {'đúng hết':>9}  dư/thiếu trung bình theo lớp")
    for name, clip, a, b, truth, desc in GROUPS:
        frames = [RAW / clip / f"{clip}_{i:05d}.jpg" for i in range(a, b + 1, args.stride)]
        frames = [f for f in frames if f.is_file()]
        exact, extra = 0, {c: 0 for c in CLASSES}
        for f in frames:
            r = model.predict(str(f), imgsz=args.imgsz, conf=args.conf, device=args.device,
                              verbose=False)[0]
            cls = r.obb.cls.tolist() if r.obb is not None else []
            counts = {c: 0 for c in CLASSES}
            for k in cls:
                counts[CLASSES[int(k)]] += 1
            ok = True
            for c in CLASSES:
                d = counts[c] - truth.get(c, 0)
                extra[c] += d
                ok &= d == 0
            exact += ok
        n = len(frames)
        diff = {c: round(v / n, 3) for c, v in extra.items() if v}
        report["groups"].append(dict(name=name, desc=desc, frames=n, exact=exact,
                                     exact_rate=round(exact / n, 3), mean_diff=diff))
        print(f"{name:14} {n:5d} {exact / n:9.1%}  {diff}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
