"""Đo kích thước (cạnh dài, cạnh ngắn của hộp OBB, đơn vị pixel ở ảnh 800×600) của 5 món mẫu từ nhãn
đã gán tay, ghi ra file kích thước mà bộ kiểm kích thước (app/services/item_size_check.py) dùng.

Camera khay gắn cố định nên mỗi món mẫu có kích thước pixel gần như không đổi. Hộp YOLO có kích thước
lệch xa khoảng này là dấu hiệu vật lạ bị nhận nhầm thành món mẫu (vd sổ KUKA nhỏ thành sổ tay, cạnh
điện thoại thành bút bi).

Chỉ dùng nhãn ảnh THẬT (bỏ thư mục SYN*, ảnh ghép có món bị co giãn) và KHÔNG dùng phiên test (S05).

    cd training/objects
    PYTHONUTF8=1 ../../venv/Scripts/python.exe do_kich_thuoc_mau.py --out ../../app/static/models/tray_sizes.json
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from classes import CLASSES

HERE = Path(__file__).resolve().parent
W, H = 800, 600
PCTS = (0, 0.5, 1, 5, 50, 95, 99, 99.5, 100)


def obb_sides(poly):
    """Cạnh dài, cạnh ngắn của tứ giác 4 đỉnh (lấy trung bình hai cạnh đối diện). Giống hàm cùng tên
    trong app/services/item_size_check.py."""
    p = np.asarray(poly, dtype=np.float64).reshape(4, 2)
    a = (np.linalg.norm(p[1] - p[0]) + np.linalg.norm(p[3] - p[2])) / 2
    b = (np.linalg.norm(p[2] - p[1]) + np.linalg.norm(p[0] - p[3])) / 2
    return max(a, b), min(a, b)


def collect(labeled, exclude):
    sizes = defaultdict(list)
    sessions = []
    for d in sorted(Path(labeled).iterdir()):
        if not (d / "labels").is_dir() or d.name.startswith("SYN") or d.name in exclude:
            continue
        sessions.append(d.name)
        for f in (d / "labels").glob("*.txt"):
            for line in f.read_text().splitlines():
                parts = line.split()
                if len(parts) != 9 or not 0 <= int(float(parts[0])) < len(CLASSES):
                    continue
                pts = np.array([float(v) for v in parts[1:]]).reshape(4, 2) * (W, H)
                sizes[int(float(parts[0]))].append(obb_sides(pts))
    return sizes, sessions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labeled", default=str(HERE / "dataset" / "labeled_v2"))
    ap.add_argument("--exclude", nargs="*", default=["S05"], help="phiên không dùng (tập test)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    sizes, sessions = collect(args.labeled, set(args.exclude))
    report = {"frame": [W, H], "sessions": sessions, "classes": {}}
    print(f"Phiên: {', '.join(sessions)}")
    for i, c in enumerate(CLASSES):
        arr = np.array(sizes[i])
        if not len(arr):
            continue
        long_p = {str(k): round(float(np.percentile(arr[:, 0], k)), 1) for k in PCTS}
        short_p = {str(k): round(float(np.percentile(arr[:, 1], k)), 1) for k in PCTS}
        report["classes"][c] = {"n": int(len(arr)), "long": long_p, "short": short_p}
        print(f"{c:9} n={len(arr):4d}  dài p1/p50/p99 = {long_p['1']}/{long_p['50']}/{long_p['99']}  "
              f"ngắn p1/p50/p99 = {short_p['1']}/{short_p['50']}/{short_p['99']}  "
              f"(min {long_p['0']}×{short_p['0']}, max {long_p['100']}×{short_p['100']})")
    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        print("Đã ghi", args.out)


if __name__ == "__main__":
    main()
