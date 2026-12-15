"""Chạy model YOLO26-OBB bản ONNX bằng onnxruntime, KHÔNG cần ultralytics/torch.

Đây là phần sẽ chạy trên Pi (app chỉ có onnxruntime + opencv + numpy).

File ONNX phải export bằng export_onnx.py (nms=True). Đầu ra của model có dạng
(1, 300, 7), mỗi dòng là [cx, cy, w, h, conf, cls, angle], toạ độ theo ảnh đã
letterbox về imgsz×imgsz, angle tính bằng radian. Thứ tự cột này đã được kiểm
bằng cách so với kết quả của chính ultralytics (export_onnx.py chạy lại phép so
mỗi lần export).

Thử / đo tốc độ trên Pi:
    python onnx_obb.py --onnx export/tray_obb.onnx --images some_folder --bench 20
"""
import argparse
import ast
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


class ObbDetector:
    def __init__(self, onnx_path, conf=0.25, threads=None):
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(onnx_path), so,
                                         providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.size = int(inp.shape[2])
        out_shape = self.sess.get_outputs()[0].shape
        if len(out_shape) != 3 or out_shape[2] not in (6, 7):
            raise ValueError(
                f"Đầu ra ONNX là {out_shape}, cần (1, N, 7) (OBB) hoặc (1, N, 6) (hộp thẳng, mốc so "
                "sánh HBB). Export lại bằng export_onnx.py (có nms=True).")
        # (1, N, 6): model detect hộp thẳng, mỗi dòng [x1, y1, x2, y2, conf, cls]; trả về như OBB góc 0
        self.axis_aligned = out_shape[2] == 6
        meta = self.sess.get_modelmeta().custom_metadata_map
        names = meta.get("names")
        self.names = ast.literal_eval(names) if names else {}
        self.conf = conf

    def _letterbox(self, bgr):
        """Giống LetterBox của ultralytics: giữ tỉ lệ, đệm xám 114 ở giữa."""
        h, w = bgr.shape[:2]
        r = min(self.size / h, self.size / w)
        nw, nh = round(w * r), round(h * r)
        dw, dh = (self.size - nw) / 2, (self.size - nh) / 2
        left, top = round(dw - 0.1), round(dh - 0.1)
        img = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else bgr
        out = np.full((self.size, self.size, 3), 114, np.uint8)
        out[top:top + nh, left:left + nw] = img
        return out, r, left, top

    def detect(self, bgr, conf=None):
        """Trả list dict: cls, name, conf, cx, cy, w, h, angle (rad), poly (4×2) theo ảnh gốc."""
        conf = self.conf if conf is None else conf
        lb, r, left, top = self._letterbox(bgr)
        x = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None]
        x = np.ascontiguousarray(x, dtype=np.float32) / 255.0
        out = self.sess.run(None, {self.input_name: x})[0][0]
        out = out[out[:, 4] >= conf]
        dets = []
        if self.axis_aligned:
            out = np.column_stack([(out[:, 0] + out[:, 2]) / 2, (out[:, 1] + out[:, 3]) / 2,
                                   out[:, 2] - out[:, 0], out[:, 3] - out[:, 1],
                                   out[:, 4], out[:, 5], np.zeros(len(out))])
        for cx, cy, w, h, c, k, a in out.tolist():
            cx, cy = (cx - left) / r, (cy - top) / r
            w, h = w / r, h / r
            poly = cv2.boxPoints(((cx, cy), (w, h), np.degrees(a)))
            k = int(round(k))
            dets.append({"cls": k, "name": self.names.get(k, str(k)), "conf": c,
                         "cx": cx, "cy": cy, "w": w, "h": h, "angle": a, "poly": poly})
        return dets

    def count(self, bgr, conf=None):
        return Counter(d["name"] for d in self.detect(bgr, conf))


def draw(bgr, dets):
    img = bgr.copy()
    for d in dets:
        cv2.polylines(img, [d["poly"].astype(np.int32)], True, (0, 200, 255), 2)
        x, y = d["poly"][0]
        cv2.putText(img, f"{d['name']} {d['conf']:.2f}", (int(x), int(y) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--images", required=True, help="thư mục ảnh")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--bench", type=int, default=0, help="số lần lặp để đo tốc độ")
    ap.add_argument("--save", default=None, help="thư mục lưu ảnh vẽ khung")
    args = ap.parse_args()

    det = ObbDetector(args.onnx, conf=args.conf)
    files = sorted(p for p in Path(args.images).iterdir()
                   if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if args.save:
        Path(args.save).mkdir(parents=True, exist_ok=True)
    for p in files:
        bgr = cv2.imread(str(p))
        dets = det.detect(bgr)
        print(f"{p.name}: {dict(Counter(d['name'] for d in dets))}")
        if args.save:
            cv2.imwrite(str(Path(args.save) / p.name), draw(bgr, dets))

    if args.bench and files:
        bgr = cv2.imread(str(files[0]))
        det.detect(bgr)                       # khởi động
        t0 = time.perf_counter()
        for _ in range(args.bench):
            det.detect(bgr)
        ms = (time.perf_counter() - t0) * 1000 / args.bench
        print(f"Trung bình {ms:.1f} ms mỗi ảnh (gồm letterbox + model + giải mã), "
              f"ảnh {bgr.shape[1]}×{bgr.shape[0]}, imgsz {det.size}")


if __name__ == "__main__":
    main()
