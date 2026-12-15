"""Nhận tạm vật đã đăng ký: DINOv3-small (vector toàn cục) + XFeat (khớp điểm cục bộ), quy tắc VÀ.

Bản chạy trong app của training/registration/nhan_tam.py + xfeat_onnx.py (giữ đúng tiền xử lý đã
chấm ở training/registration/README.md: ảnh cắt xoay cho cạnh dài nằm ngang, nền ngoài vật tô xám,
vector = CLS nối trung bình patch; XFeat 1.024 điểm, cạnh dài ≤ 480 px, khớp hai chiều cos > 0,82,
RANSAC homography 5 px). Chỉ cần numpy, cv2, onnxruntime.

Model (không commit, chép tay lên Pi): thư mục ITEM_REG_MODEL_DIR, mặc định
app/static/models/registration/ gồm
    dinov3_small/model.onnx + dinov3_small/model.onnx_data
    xfeat_sparse.onnx
"""
import os
from pathlib import Path

import cv2
import numpy as np

GRAY = 128
SIZE = 224
SKIP = 5  # DINOv3: CLS + 4 register token
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
COS_MIN = 0.74
INLIER_MIN = 15
XF_TOP_K = 1024
XF_MIN_COSSIM = 0.82
XF_MAX_SIDE = 480
XF_ROTS = (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE)


def model_dir():
    configured = os.environ.get("ITEM_REG_MODEL_DIR")
    if configured:
        return Path(configured).expanduser()
    return Path(__file__).resolve().parents[1] / "static" / "models" / "registration"


def model_files(folder=None):
    folder = Path(folder) if folder else model_dir()
    return folder / "dinov3_small" / "model.onnx", folder / "xfeat_sparse.onnx"


def models_available(folder=None):
    dino, xfeat = model_files(folder)
    return dino.is_file() and (dino.parent / "model.onnx_data").is_file() and xfeat.is_file()


# ---------------------------------------------------------------------------------------------- #
# Tiền xử lý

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


def crop_region(frame, mask, pad=12, with_origin=False):
    """Cắt hình chữ nhật quanh mặt nạ (cùng cỡ với frame): (ảnh cắt BGR, mặt nạ cắt 0/255)
    [, (x0, y0) góc trên trái của vùng cắt trên frame]."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return (None, None, None) if with_origin else (None, None)
    h, w = mask.shape[:2]
    x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + pad + 1)
    y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + pad + 1)
    m = (mask[y0:y1, x0:x1] > 0).astype(np.uint8) * 255
    if with_origin:
        return frame[y0:y1, x0:x1].copy(), m, (int(x0), int(y0))
    return frame[y0:y1, x0:x1].copy(), m


# ---------------------------------------------------------------------------------------------- #
# XFeat bằng onnxruntime

class XFeatOnnx:
    def __init__(self, path, threads=None):
        import onnxruntime as ort
        opt = ort.SessionOptions()
        if threads:
            opt.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])

    def detect(self, gray):
        s = XF_MAX_SIDE / max(gray.shape)
        if s < 1:
            gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        h, w = gray.shape[:2]
        h32, w32 = (h // 32) * 32, (w // 32) * 32
        if h32 < 32 or w32 < 32:
            return np.zeros((0, 2), np.float32), np.zeros((0, 64), np.float32)
        x = gray.astype(np.float32) / 255.0
        if (h32, w32) != (h, w):
            x = cv2.resize(x, (w32, h32), interpolation=cv2.INTER_LINEAR)
        kp, sc, desc = self.sess.run(None, {"image": x[None, None]})
        if len(kp) == 0:
            return kp.reshape(0, 2), desc.reshape(0, 64)
        sc = np.where(np.all(kp == 0, axis=1), -1.0, sc)
        order = np.argsort(-sc, kind="stable")[:XF_TOP_K]
        kp, sc, desc = kp[order], sc[order], desc[order]
        keep = sc > 0
        return kp[keep] * np.array([w / w32, h / h32], np.float32), desc[keep]

    @staticmethod
    def inliers(k0, d0, k1, d1):
        if len(d0) < 8 or len(d1) < 8:
            return 0
        cs = d0 @ d1.T
        m12 = cs.argmax(1)
        m21 = cs.argmax(0)
        idx0 = np.arange(len(d0))
        ok = (m21[m12] == idx0) & (cs[idx0, m12] > XF_MIN_COSSIM)
        i0, i1 = idx0[ok], m12[ok]
        if len(i0) < 8:
            return 0
        _, inl = cv2.findHomography(k0[i0], k1[i1], cv2.USAC_MAGSAC, 5.0)
        return 0 if inl is None else int(inl.sum())


# ---------------------------------------------------------------------------------------------- #

class ItemRecognizer:
    """Nạp model một lần; enroll() dựng kho của một vật, verify_all() so một vùng với mọi vật."""

    def __init__(self, folder=None, threads=2):
        import onnxruntime as ort
        dino, xfeat = model_files(folder)
        opt = ort.SessionOptions()
        if threads:
            opt.intra_op_num_threads = threads
        self.dino = ort.InferenceSession(str(dino), opt, providers=["CPUExecutionProvider"])
        self.dino_in = self.dino.get_inputs()[0].name
        self.xf = XFeatOnnx(xfeat, threads=threads)

    def embed(self, views):
        tok = self.dino.run(None, {self.dino_in: np.stack([to_tensor(v) for v in views])})[0]
        f = np.concatenate([tok[:, 0], tok[:, SKIP:].mean(1)], 1)
        return f / np.linalg.norm(f, axis=1, keepdims=True)

    def local(self, bgr):
        return self.xf.detect(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))

    def enroll(self, crops):
        """crops: [(bgr, mask)] ảnh cắt của một vật -> {"emb": (n, 768), "xfeat": [(kp, desc)]}."""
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
        """{tên: (đạt, cos, số cặp khớp)}; XFeat chỉ chạy khi có vật qua ngưỡng cos."""
        e = self.embed([rotmask(bgr, mask)])[0]
        kd = None
        out = {}
        for name, item in items.items():
            cos = float((item["emb"] @ e).max()) if len(item["emb"]) else 0.0
            best = 0
            if cos >= COS_MIN:
                if kd is None:
                    kd = self.local(bgr)
                for kg, dg in item["xfeat"]:
                    best = max(best, XFeatOnnx.inliers(kd[0], kd[1], kg, dg))
                    if best >= INLIER_MIN:
                        break
            out[name] = (cos >= COS_MIN and best >= INLIER_MIN, cos, best)
        return out


def save_enrollment(path, data):
    """Lưu kho đăng ký một vật ra .npz (đỡ tính lại khi app khởi động)."""
    arrays = {"emb": data["emb"]}
    for i, (k, d) in enumerate(data["xfeat"]):
        arrays[f"k{i}"] = k
        arrays[f"d{i}"] = d
    tmp = str(path) + ".tmp.npz"
    np.savez_compressed(tmp, n=np.array(len(data["xfeat"])), **arrays)
    os.replace(tmp, path)


def load_enrollment(path):
    z = np.load(path)
    n = int(z["n"])
    return {"emb": z["emb"], "xfeat": [(z[f"k{i}"], z[f"d{i}"]) for i in range(n)]}
