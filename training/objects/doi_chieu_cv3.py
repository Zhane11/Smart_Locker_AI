"""Lớp xác minh món mẫu với 3 cổng (15/12/2026): bộ phân loại DINOv3 + màu, độ giống ảnh mẫu (cosine với
kho món mẫu), và số cặp điểm khớp XFeat với 24 ảnh mẫu S06. Một hộp YOLO chỉ được đếm khi qua cả 3 cổng.
Ngưỡng mỗi cổng chọn trên món mẫu S04 sao cho cả 3 cổng cùng giữ KEEP món mẫu. Chấm chéo như doi_chieu_cv.py.
Cổng XFeat không cần train nên không rò dữ liệu S05; nó giúp nhất với sản phẩm khác hãng CHƯA từng thấy.

    PYTHONUTF8=1 ../../venv/Scripts/python.exe doi_chieu_cv3.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import doi_chieu_cv as cv  # noqa: E402
from classes import CLASSES  # noqa: E402
from doi_chieu_mau import mats, score  # noqa: E402


def fit3(data, tr, c, sy, keep):
    model, bank, _, _ = cv.fit(data, tr, c, "gall", sy)
    vs = [v for v in data["val"] if v[0] == c and v[3] == "pos"]
    each = 1 - (1 - keep) / 3
    q = lambda a: float(np.quantile(a, 1 - each))  # noqa: E731
    sv = score(model, mats([v[1] for v in vs], False))
    return (model, bank, min(q(sv), 0.5), q(cv.cos_of([v[1] for v in vs], bank)),
            q(np.array([v[1]["inl"] for v in vs])))


def judge3(f, items):
    model, bank, ts, tc, ti = f
    if not items:
        return np.array([], bool)
    s = score(model, mats([t[1] for t in items], False))
    c = cv.cos_of([t[1] for t in items], bank)
    i = np.array([t[1]["inl"] for t in items])
    return (s >= ts) & (c >= tc) & (i >= ti)


def main():
    data, man, test = cv.load()
    synth = cv.synth_feats()
    rng = np.random.default_rng(0)
    layouts = sorted({man[t[3]]["layout"] for t in test})
    rng.shuffle(layouts)
    fold = {lay: i % 5 for i, lay in enumerate(layouts)}
    out = {}
    for keep in (0.97, 0.95):
        for use in (False, True):
            tag = f"keep{keep}_{'co' if use else 'khong'}_ghep"
            res = []
            for k in range(5):
                tr = [t for t in test if fold[man[t[3]]["layout"]] != k]
                te = [t for t in test if fold[man[t[3]]["layout"]] == k]
                sy = [t for t in synth if use and fold.get(t["src_layout"], -1) != k]
                for c in range(5):
                    it = [t for t in te if t[0] == c]
                    kp = judge3(fit3(data, tr, c, sy, keep), it)
                    res += [(CLASSES[c], t[4], bool(x)) for t, x in zip(it, kp)]
            rep = {"cheo_bo_cuc": cv.tally(res), "chua_thay": {}}
            for p, cls in cv.PRODUCTS.items():
                held = {t[3] for t in test if cv.product_of(t, man) == p}
                if p == "but_khac":
                    held |= {t[3] for t in test if any(n.startswith("but_") for n in man[t[3]]["vatla"])}
                hl = {man[s]["layout"] for s in held}
                tr = [t for t in test if t[3] not in held]
                sy = [t for t in synth if use and t["product"] != p and t["src_layout"] not in hl]
                c = CLASSES.index(cls)
                it = [t for t in test if t[3] in held and t[0] == c]
                kp = judge3(fit3(data, tr, c, sy, keep), it)
                rep["chua_thay"][p] = {
                    "khac_hang": sum(t[4] == "la_cung_loai" for t in it),
                    "khac_hang_loai": int(sum(t[4] == "la_cung_loai" and not x for t, x in zip(it, kp))),
                    "mau": sum(t[4] == "mau" for t in it),
                    "mau_giu": int(sum(t[4] == "mau" and x for t, x in zip(it, kp)))}
            out[tag] = rep
            t = rep["cheo_bo_cuc"]["tong"]
            print(f"\n== {tag}: chéo bố cục mẫu giữ {t['mau_giu']}/{t['mau']}, khác hãng loại "
                  f"{t['khac_hang_loai']}/{t['khac_hang']}")
            for p, v in rep["chua_thay"].items():
                print(f"   chưa thấy {p:13s} loại {v['khac_hang_loai']}/{v['khac_hang']}, mẫu giữ {v['mau_giu']}/{v['mau']}")
    # bản cuối (keep 0,97, không ảnh ghép): ngưỡng 3 cổng của từng lớp, train trên toàn bộ
    final = {}
    for c in range(5):
        _m, bank, ts, tc, ti = fit3(data, test, c, [], 0.97)
        final[CLASSES[c]] = {"thr_score": round(ts, 4), "thr_cos": round(tc, 4), "thr_inliers": ti}
    out["ban_cuoi_keep0.97"] = final
    print("\nngưỡng bản cuối:", final)
    (cv.OUT / "ket_qua_cv_3cong.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
