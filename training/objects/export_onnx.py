"""Export model đếm đồ sang ONNX cho Pi và kiểm tra bản ONNX ra đúng như bản .pt.

    python export_onnx.py --model runs/obb/obb_640/weights/best.pt --check dataset/yolo/images/test

Export với nms=True để lọc trùng nằm sẵn trong ONNX, Pi chỉ cần onnxruntime.
Sau khi export, script:
1. Kiểm tra ra MỘT file .onnx, không có file .onnx.data đi kèm (lỗi đã gặp với
   MiniFASNet khi torch ≥ 2.9 đổi exporter mặc định).
2. Chạy cùng các ảnh bằng .pt (ultralytics) và bằng onnx_obb.py (onnxruntime
   thuần), so số đồ đếm được từng lớp và vị trí khung. Lệch là báo lỗi.
"""
import argparse
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from onnx_obb import ObbDetector

HERE = Path(__file__).resolve().parent


def check_decoder(onnx_path, det, files, imgsz, conf):
    """So onnx_obb.py với chính ultralytics chạy CÙNG file ONNX. Phải trùng khớp:
    cùng đầu vào vuông imgsz×imgsz nên mọi khác biệt là lỗi giải mã."""
    ref = YOLO(str(onnx_path), task="obb")
    worst = 0.0
    for p in files:
        bgr = cv2.imread(str(p))
        r = ref.predict(bgr, imgsz=imgsz, conf=conf, verbose=False)[0]
        a = np.array([[*b[:4], c, k] for b, c, k in
                      zip(r.obb.xywhr.tolist(), r.obb.conf.tolist(), r.obb.cls.tolist())]).reshape(-1, 6)
        b = np.array([[d["cx"], d["cy"], d["w"], d["h"], d["conf"], d["cls"]]
                      for d in det.detect(bgr, conf=conf)]).reshape(-1, 6)
        if len(a) != len(b):
            return False, f"{p.name}: ultralytics {len(a)} khung, onnx_obb {len(b)} khung"
        if len(a):
            a = a[np.lexsort((a[:, 0], -a[:, 4]))]
            b = b[np.lexsort((b[:, 0], -b[:, 4]))]
            if not (a[:, 5] == b[:, 5]).all():
                return False, f"{p.name}: lớp khác nhau"
            worst = max(worst, float(np.abs(a[:, :4] - b[:, :4]).max()))
    return worst < 1.0, f"lệch toạ độ tối đa {worst:.4f} px"


def compare_pt(pt_model, det, files, imgsz, conf):
    """So số đếm giữa .pt và .onnx. Chỉ để tham khảo: ultralytics chạy .pt với đệm
    tối thiểu (ảnh chữ nhật) còn ONNX đệm thành ảnh vuông, nên khung sát ngưỡng
    conf có thể lệch vài cái."""
    same, worst = 0, None
    for p in files:
        bgr = cv2.imread(str(p))
        r = pt_model.predict(bgr, imgsz=imgsz, conf=conf, verbose=False)[0]
        c_pt = Counter(int(k) for k in r.obb.cls.tolist())
        c_ox = Counter(d["cls"] for d in det.detect(bgr, conf=conf))
        if c_pt == c_ox:
            same += 1
        else:
            worst = (p.name, dict(c_pt), dict(c_ox))
    return same, worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="best.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default=str(HERE / "export" / "tray_obb.onnx"))
    ap.add_argument("--check", default=None, help="thư mục ảnh để so .pt với .onnx")
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    model = YOLO(args.model)
    path = Path(model.export(format="onnx", imgsz=args.imgsz, opset=12,
                             simplify=True, nms=True, dynamic=False))
    if path.with_suffix(".onnx.data").exists() or Path(str(path) + ".data").exists():
        raise SystemExit("Export ra file .onnx.data riêng, chép lên Pi sẽ hỏng. "
                         "Kiểm tra lại phiên bản torch/ultralytics.")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, out)
    print(f"ONNX: {out} ({out.stat().st_size / 1e6:.1f} MB)")

    det = ObbDetector(out)
    print(f"Lớp trong file: {det.names}")

    if args.check:
        files = sorted(p for p in Path(args.check).iterdir()
                       if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[:30]
        ok, msg = check_decoder(out, det, files, args.imgsz, args.conf)
        print(f"[1] onnx_obb.py so với ultralytics trên cùng file ONNX: "
              f"{'KHỚP' if ok else 'SAI'} ({msg})")
        if not ok:
            raise SystemExit("onnx_obb.py giải mã sai, không dùng được trên Pi.")
        same, worst = compare_pt(model, det, files, args.imgsz, args.conf)
        print(f"[2] Số đếm .pt so với .onnx: {same}/{len(files)} ảnh giống hệt")
        if same < len(files):
            print(f"    Ví dụ ảnh lệch: {worst}. Lệch ít ảnh, ít khung là do cách đệm "
                  "ảnh khác nhau; lệch nhiều thì xem lại bản export.")


if __name__ == "__main__":
    main()
