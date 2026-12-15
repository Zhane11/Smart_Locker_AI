"""Đo thời gian từng bước của đường kiểm kê ngăn 1 trên Pi (cho bài báo).

Mỗi ảnh: giải mã JPEG CAP 1600x1200 -> thu về 800x600 (INTER_AREA, như app) -> YOLO (ONNX) ->
trừ nền có bù phơi sáng (foreign_object_service của app). Đo wall-clock từng bước, thời gian CPU
của tiến trình (CPU/wall = số lõi dùng trung bình) và RSS lớn nhất. Không đụng camera, ESP32 hay DB;
service của app vẫn chạy song song như lúc vận hành.

    python bench_vat_la_pi.py --images /tmp/bench/full --list /tmp/bench/list.txt \
        --reference /tmp/bench/ref.jpg --model app/static/models/tray_obb.onnx --out /tmp/bench/obb.json
"""
import argparse
import importlib.util
import json
import resource
import statistics as st
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def summary(v):
    v = sorted(v)
    return {"mean": round(st.mean(v), 1), "median": round(st.median(v), 1),
            "p90": round(v[max(0, int(round(0.9 * len(v))) - 1)], 1), "min": round(v[0], 1), "max": round(v[-1], 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="thư mục ảnh CAP 1600x1200")
    ap.add_argument("--list", required=True)
    ap.add_argument("--reference", required=True, help="ảnh khay trống 800x600")
    ap.add_argument("--model", required=True)
    ap.add_argument("--onnx-obb", default=str(HERE / "onnx_obb.py"))
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default=str(ROOT), help="gốc repo (chứa app/services)")
    args = ap.parse_args()

    fo_mod = load(Path(args.root) / "app" / "services" / "foreign_object_service.py", "fo")
    det_mod = load(Path(args.onnx_obb), "onnx_obb")
    W, H = fo_mod.ForeignObjectDetector.FRAME_SIZE
    ref = cv2.imread(args.reference)
    if (ref.shape[1], ref.shape[0]) != (W, H):
        ref = cv2.resize(ref, (W, H), interpolation=cv2.INTER_AREA)
    t0 = time.perf_counter()
    yolo = det_mod.ObbDetector(args.model)
    fo = fo_mod.ForeignObjectDetector(ref)
    load_ms = (time.perf_counter() - t0) * 1000
    rss_after_load = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

    names = [n.strip() for n in Path(args.list).read_text().split() if n.strip()]
    blobs = [(n, (Path(args.images) / n).read_bytes()) for n in names]
    rec = {"decode_resize": [], "yolo": [], "foreign": [], "total": []}
    cpu0 = wall0 = None
    for i, (name, blob) in enumerate(blobs[:args.warmup] + blobs):
        if i == args.warmup:
            cpu0, wall0 = time.process_time(), time.perf_counter()
        a = time.perf_counter()
        img = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
        frame = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        b = time.perf_counter()
        dets = yolo.detect(frame, conf=args.conf)
        c = time.perf_counter()
        fo.find(frame, dets)
        d = time.perf_counter()
        if i >= args.warmup:
            rec["decode_resize"].append((b - a) * 1000)
            rec["yolo"].append((c - b) * 1000)
            rec["foreign"].append((d - c) * 1000)
            rec["total"].append((d - a) * 1000)
    cpu, wall = time.process_time() - cpu0, time.perf_counter() - wall0
    out = {
        "model": Path(args.model).name, "images": len(blobs), "warmup": args.warmup,
        "input": f"{img.shape[1]}x{img.shape[0]} JPEG", "model_input": f"{W}x{H}",
        "ms": {k: summary(v) for k, v in rec.items()},
        "cpu_cores_mean": round(cpu / wall, 2),
        "rss_max_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "rss_after_load_mb": round(rss_after_load, 1), "load_ms": round(load_ms, 1),
        "python": sys.version.split()[0],
    }
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
