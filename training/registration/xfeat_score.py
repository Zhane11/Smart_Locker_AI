"""Điểm XFeat (so điểm đặc trưng cục bộ) giữa ảnh cắt S04 và ảnh "đăng ký" S06 của từng vật.

Chạy bằng venv_train (có torch, CUDA); đọc out/meta.json do eval_nhan_tam.py crops sinh ra:
    cd training/registration
    ../objects/venv_train/Scripts/python.exe xfeat_score.py

Điểm của (ảnh thử, vật) = số cặp điểm khớp còn lại sau RANSAC homography, lấy lớn nhất trên mọi ảnh
đăng ký của vật đó (ảnh đăng ký xoay 0/90/180/270 vì XFeat không bất biến với phép xoay lớn).
Cách chia kho đăng ký / ảnh thử chép đúng hàm split() của eval_nhan_tam.py (giữ đồng bộ khi sửa).
"""
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
CROPS = OUT / "crops"
sys.path.insert(0, str(HERE / "third_party" / "xfeat"))
try:
    import tqdm  # noqa: F401  (xfeat.py import tqdm nhưng phần dùng ở đây không cần)
except ImportError:
    import types
    sys.modules["tqdm"] = types.ModuleType("tqdm")
from modules.xfeat import XFeat  # noqa: E402

CLASSES = ["but_bi", "so_tay", "bang_keo", "kep_giay", "hop_ghim"]
MAX_SIDE = 480
TOP_K = 1024


def split(meta, seed=0, gallery_max=20):
    by = defaultdict(list)
    for m in meta:
        if (m["session"] == "S06" and m["identity"] and m["clean"]
                and m["kind"] in ("sample_box", "foreign")):
            by[m["identity"]].append(m["id"])
    rng = random.Random(seed)
    gallery = {}
    for k, v in by.items():
        v = sorted(v)
        rng.shuffle(v)
        gallery[k] = v[:gallery_max]
    queries = [m for m in meta if m["session"] == "S04"]
    s4 = {m["identity"] for m in queries if m["identity"]}
    gallery = {k: v for k, v in gallery.items() if k in CLASSES or (k in s4 and len(v) >= 3)}
    queries = [q for q in queries if q["kind"] in ("sample_box", "foreign")]
    used = {cid for v in gallery.values() for cid in v}
    queries += [m for m in meta if m["session"] == "S06" and m["kind"] == "foreign" and m["id"] not in used]
    return gallery, queries


def load(cid):
    img = cv2.imread(str(CROPS / f"{cid}.jpg"), cv2.IMREAD_GRAYSCALE)
    s = MAX_SIDE / max(img.shape)
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img


def main():
    meta = json.loads((OUT / "meta.json").read_text(encoding="utf-8"))["crops"]
    gallery, queries = split(meta)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    xf = XFeat(weights=str(HERE / "third_party" / "xfeat" / "weights" / "xfeat.pt"), top_k=TOP_K)
    xf.dev = torch.device(dev)
    xf.net = xf.net.to(dev).eval()

    def feats(img):
        t = torch.tensor(img, dtype=torch.float32, device=dev)[None, None] / 255.0
        o = xf.detectAndCompute(t, top_k=TOP_K)[0]
        return o["keypoints"], o["descriptors"]

    # tốc độ trên CPU (để ước lượng cho Pi), 10 ảnh
    xf_cpu = XFeat(weights=str(HERE / "third_party" / "xfeat" / "weights" / "xfeat.pt"), top_k=TOP_K)
    sample = [load(q["id"]) for q in queries[:10]]
    t0 = time.perf_counter()
    with torch.inference_mode():
        for img in sample:
            xf_cpu.detectAndCompute(torch.tensor(img, dtype=torch.float32)[None, None] / 255.0, top_k=TOP_K)
    ms_cpu = 1000 * (time.perf_counter() - t0) / len(sample)

    gfeat = {}
    with torch.inference_mode():
        for k, ids in gallery.items():
            for cid in ids:
                img = load(cid)
                for rot in (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE):
                    gfeat.setdefault(k, []).append(feats(img if rot is None else cv2.rotate(img, rot)))
        scores = {}
        for n, q in enumerate(queries):
            kq, dq = feats(load(q["id"]))
            scores[q["id"]] = {}
            for k, fl in gfeat.items():
                best = 0
                for kg, dg in fl:
                    if len(dq) < 8 or len(dg) < 8:
                        continue
                    i0, i1 = xf.match(dq, dg, min_cossim=0.82)
                    if len(i0) < 8:
                        continue
                    p0, p1 = kq[i0].cpu().numpy(), kg[i1].cpu().numpy()
                    _, inl = cv2.findHomography(p0, p1, cv2.USAC_MAGSAC, 5.0)
                    if inl is not None:
                        best = max(best, int(inl.sum()))
                scores[q["id"]][k] = best
            if n % 40 == 0:
                print(n, "/", len(queries), flush=True)
    (OUT / "xfeat_scores.json").write_text(json.dumps(scores))
    (OUT / "speed_xfeat.json").write_text(json.dumps({"ms_per_crop_pc_cpu": round(ms_cpu, 1),
                                                      "max_side": MAX_SIDE, "top_k": TOP_K}))
    print("xong", len(scores), "ảnh thử;", f"{ms_cpu:.1f} ms/ảnh (CPU PC)")


if __name__ == "__main__":
    main()
