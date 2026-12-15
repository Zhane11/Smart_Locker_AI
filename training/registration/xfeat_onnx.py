"""XFeat chạy bằng onnxruntime + numpy (không cần torch), dùng trên Pi.

    from xfeat_onnx import XFeatOnnx
    xf = XFeatOnnx("models/xfeat/xfeat_sparse.onnx")
    kp, desc = xf.detect(gray_uint8)          # (N, 2), (N, 64)
    n = xf.inliers(kp_a, desc_a, kp_b, desc_b) # số cặp khớp còn lại sau RANSAC homography

Khớp với XFeat.detectAndCompute + XFeat.match gốc (xem export_xfeat_onnx.py): resize về bội số 32
(bilinear), giữ top_k điểm điểm cao nhất, so khớp láng giềng gần nhất hai chiều với cos > 0,82.
"""
import cv2
import numpy as np
import onnxruntime as ort

TOP_K = 1024
MIN_COSSIM = 0.82
MAX_SIDE = 480


class XFeatOnnx:
    def __init__(self, path, threads=None, top_k=TOP_K):
        opt = ort.SessionOptions()
        if threads:
            opt.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])
        self.top_k = top_k

    @staticmethod
    def prepare(gray, max_side=MAX_SIDE):
        """Ảnh xám uint8 -> thu nhỏ cho cạnh dài ≤ max_side (giống xfeat_score.load)."""
        s = max_side / max(gray.shape)
        if s < 1:
            gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        return gray

    def detect(self, gray):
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
        order = np.argsort(-sc, kind="stable")[: self.top_k]
        kp, sc, desc = kp[order], sc[order], desc[order]
        keep = sc > 0
        kp = kp[keep] * np.array([w / w32, h / h32], np.float32)
        return kp, desc[keep]

    @staticmethod
    def match(d0, d1, min_cossim=MIN_COSSIM):
        if len(d0) == 0 or len(d1) == 0:
            return np.zeros(0, int), np.zeros(0, int)
        cs = d0 @ d1.T
        m12 = cs.argmax(1)
        m21 = cs.argmax(0)
        idx0 = np.arange(len(d0))
        ok = (m21[m12] == idx0) & (cs[idx0, m12] > min_cossim)
        return idx0[ok], m12[ok]

    @classmethod
    def inliers(cls, k0, d0, k1, d1):
        if len(d0) < 8 or len(d1) < 8:
            return 0
        i0, i1 = cls.match(d0, d1)
        if len(i0) < 8:
            return 0
        _, inl = cv2.findHomography(k0[i0], k1[i1], cv2.USAC_MAGSAC, 5.0)
        return 0 if inl is None else int(inl.sum())
