"""Nhận tạm vật đã đăng ký: DINOv3-small (vector toàn cục) + XFeat (khớp điểm cục bộ), quy tắc VÀ.

Chỉ cần numpy, cv2, onnxruntime (chạy được trên Pi). Cách tiền xử lý giữ đúng eval_nhan_tam.py
(biến thể "rotmask", vector "clsmean") vì ngưỡng 0,74 / 15 được chọn trên đúng cách đó.

    nt = NhanTam(dino_path, xfeat_path)
    item = nt.enroll([(bgr, mask), ...])          # ảnh đăng ký của MỘT vật -> dict vector + điểm
    ok, cos, inl = nt.verify(bgr, mask, item)     # vùng ảnh khay có phải vật đó không
    res = nt.verify_all(bgr, mask, {tên: item})   # so một vùng với mọi vật
"""
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from xfeat_onnx import XFeatOnnx

GRAY = 128
SIZE = 224
SKIP = 5  # DINOv3: CLS + 4 register token
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
COS_MIN = 0.74
INLIER_MIN = 15
XF_ROTS = (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE)


def letterbox(img, size=SIZE):
    h, w = img.shape[:2]
    s = size / max(h, w)
    r = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    out = np.full((size, size, 3), GRAY, np.uint8)
    y, x = (size - r.shape[0]) // 2, (size - r.shape[1]) // 2
    out[y:y + r.shape[0], x:x + r.shape[1]] = r
    return out


def rotmask(img, mask):
    """Xoay vật cho cạnh dài nằm ngang, nền ngoài mặt nạ thành xám."""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return img
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(max(cnts, key=cv2.contourArea))
    if rw < rh:
        ang += 90
        rw, rh = rh, rw
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    h, w = img.shape[:2]
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2 - cx
    M[1, 2] += nh / 2 - cy
    ri = cv2.warpAffine(img, M, (nw, nh), borderValue=(GRAY, GRAY, GRAY))
    rm = cv2.warpAffine(mask, M, (nw, nh), flags=cv2.INTER_NEAREST)
    rm = cv2.dilate(rm, np.ones((9, 9), np.uint8))
    ri[rm == 0] = GRAY
    x0, y0 = int(max(0, nw / 2 - rw / 2 - 6)), int(max(0, nh / 2 - rh / 2 - 6))
    x1, y1 = int(min(nw, nw / 2 + rw / 2 + 6)), int(min(nh, nh / 2 + rh / 2 + 6))
    return ri[y0:y1, x0:x1]


def to_tensor(bgr):
    x = cv2.cvtColor(letterbox(bgr), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return ((x - MEAN) / STD).transpose(2, 0, 1)


class NhanTam:
    def __init__(self, dino_path, xfeat_path, threads=None):
        opt = ort.SessionOptions()
        if threads:
            opt.intra_op_num_threads = threads
        self.dino = ort.InferenceSession(str(dino_path), opt, providers=["CPUExecutionProvider"])
        self.dino_in = self.dino.get_inputs()[0].name
        self.xf = XFeatOnnx(xfeat_path, threads=threads)

    def embed(self, views):
        """Danh sách ảnh BGR (đã rotmask) -> vector L2 (n, 768) = CLS nối trung bình patch."""
        tok = self.dino.run(None, {self.dino_in: np.stack([to_tensor(v) for v in views])})[0]
        f = np.concatenate([tok[:, 0], tok[:, SKIP:].mean(1)], 1)
        return f / np.linalg.norm(f, axis=1, keepdims=True)

    def local(self, bgr):
        return self.xf.detect(XFeatOnnx.prepare(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)))

    def enroll(self, crops):
        """crops: [(bgr, mask)] ảnh cắt của một vật -> kho đăng ký."""
        views = []
        for bgr, mask in crops:
            r = rotmask(bgr, mask)
            views += [r, cv2.rotate(r, cv2.ROTATE_180)]
        feats = []
        for bgr, _ in crops:
            for rot in XF_ROTS:
                feats.append(self.local(bgr if rot is None else cv2.rotate(bgr, rot)))
        return {"emb": self.embed(views), "xfeat": feats}

    def verify_all(self, bgr, mask, items):
        """So một vùng ảnh với mọi vật đã đăng ký: {tên: (đạt, cos, số cặp khớp)}.
        Vector DINOv3 và điểm XFeat của vùng chỉ tính một lần; XFeat chỉ chạy khi có vật qua ngưỡng cos."""
        e = self.embed([rotmask(bgr, mask)])[0]
        kd = None
        out = {}
        for name, item in items.items():
            cos = float((item["emb"] @ e).max())
            best = 0
            if cos >= COS_MIN:  # VÀ: DINOv3 đã từ chối thì khỏi chạy XFeat
                if kd is None:
                    kd = self.local(bgr)
                for kg, dg in item["xfeat"]:
                    best = max(best, XFeatOnnx.inliers(kd[0], kd[1], kg, dg))
                    if best >= INLIER_MIN:
                        break
            out[name] = (cos >= COS_MIN and best >= INLIER_MIN, cos, best)
        return out

    def verify(self, bgr, mask, item):
        return self.verify_all(bgr, mask, {"_": item})["_"]


def load_crop(folder, cid):
    folder = Path(folder)
    return (cv2.imread(str(folder / f"{cid}.jpg")),
            cv2.imread(str(folder / f"{cid}_m.png"), cv2.IMREAD_GRAYSCALE))
