"""Lớp xác minh món mẫu, có thêm ảnh vật lạ của S05 vào dữ liệu train (user yêu cầu 15/12/2026).

Đọc đặc trưng đã tính sẵn của doi_chieu_mau.py (runs/doi_chieu_features.pkl). Khi S05 đã vào train thì
không còn tập chấm độc lập, nên chấm theo hai cách:
  1. Chấm chéo 5 phần theo BỐ CỤC (mã layout trong manifest): ảnh cùng một cách đặt đồ không nằm ở cả
     phần train lẫn phần chấm. Đo được: món khác hãng ĐÃ THẤY lúc train (khác vị trí, khác góc) có bị
     loại không.
  2. Bỏ hẳn một sản phẩm (hộp kẹp khác, hộp ghim khác, sổ cam mới, các bút khác) khỏi train rồi chấm
     đúng ảnh có sản phẩm đó: món khác hãng CHƯA TỪNG THẤY có bị loại không.
Ngưỡng luôn chọn trên S04 (giữ 97% món mẫu, chia đều cho hai cổng), không chỉnh theo kết quả chấm.

Hai kiểu kho ảnh mẫu cho cổng "giống ảnh mẫu":
  g24  24 ảnh mẫu S06 (như doi_chieu_mau.py)
  gall mọi món mẫu của dữ liệu train (láng giềng gần nhất)

    PYTHONUTF8=1 venv/Scripts/python.exe training/objects/doi_chieu_cv.py
"""
import csv
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from classes import CLASSES  # noqa: E402
from doi_chieu_mau import mats, score, train_logreg  # noqa: E402

KEEP = 0.97
EACH = 1 - (1 - KEEP) / 2
PRODUCTS = {"hop_kep_khac": "kep_giay", "hop_ghim_khac": "hop_ghim", "so_cam_moi": "so_tay",
            "but_khac": "but_bi"}
OUT = HERE / "eval_results" / "doi_chieu"


def load():
    # file do chính doi_chieu_mau.py ghi trên máy này (runs/, không commit), không nhận từ nơi khác
    with open(HERE / "runs" / "doi_chieu_features.pkl", "rb") as f:
        data = pickle.load(f)
    man = {}
    with open(HERE / "dataset/raw/S05/manifest.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            tags = dict(t.split("=", 1) for t in (r.get("tags") or "").split(";") if "=" in t)
            r["vatla"] = [v for v in tags.get("vatla", "").split("+") if v]
            man[Path(r["image"]).stem] = r
    test = [t for t in data["test"] if t[4] in ("mau", "la_cung_loai", "la_khac_loai")]
    return data, man, test


def fit(data, extra, c, gallery, synth=()):
    """extra: các hộp S05 được đưa vào train; synth: hộp trên ảnh ghép KH05 được đưa vào train.
    Trả (model, kho vector mẫu hoặc None, ngưỡng điểm, ngưỡng cos)."""
    pos = [f for f, cc in zip(data["feats_train"], data["cls_train"]) if cc == c]
    pos += [t[1] for t in extra if t[0] == c and t[4] == "mau"]
    pos += [t["f"] for t in synth if t["cls"] == c and t["kind"] == "mau"]
    neg = [nf for nf, _per, _why, _s in data["neg_feats"]]
    neg += [t[1] for t in extra if t[4] != "mau"]          # vật lạ là mẫu âm của mọi lớp
    neg += [t["f"] for t in synth if t["kind"] != "mau"]
    Xp, Xn = mats(pos, False), mats(neg, False)
    model = train_logreg(np.vstack([Xp, Xn]), np.concatenate([np.ones(len(Xp)), np.zeros(len(Xn))]))
    bank = np.array([f["dino"] for f in pos]) if gallery == "gall" else None

    vs = [v for v in data["val"] if v[0] == c and v[3] == "pos"]
    sv = score(model, mats([v[1] for v in vs], False))
    cv = cos_of([v[1] for v in vs], bank)
    thr_s = min(float(np.quantile(sv, 1 - EACH)), 0.5)
    thr_c = float(np.quantile(cv, 1 - EACH))
    return model, bank, thr_s, thr_c


def synth_feats():
    """Đặc trưng các hộp YOLO trên ảnh ghép KH05 (synth_khac_hang.py), lưu đệm ở runs/kh05_features.pkl."""
    cache = HERE / "runs" / "kh05_features.pkl"
    kdir = HERE / "dataset/synth/KH05"
    if not (kdir / "meta.json").exists():
        return []
    if cache.exists() and cache.stat().st_mtime > (kdir / "meta.json").stat().st_mtime:
        with open(cache, "rb") as f:     # file do chính hàm này ghi trên máy này
            return pickle.load(f)
    import cv2
    from doi_chieu_mau import Featurizer, item_mask, iou, read_polys
    from onnx_obb import ObbDetector
    meta = json.loads((kdir / "meta.json").read_text(encoding="utf-8"))
    fz = Featurizer()
    yolo = ObbDetector(str(HERE.parents[1] / "app/static/models/tray_obb.onnx"), conf=0.3)
    out = []
    for i, m in enumerate(meta):
        img = cv2.imread(str(kdir / "images" / f"{m['image']}.jpg"))
        gt = read_polys(kdir / "labels" / f"{m['image']}.txt", img.shape[1], img.shape[0])
        kh = [np.array(e["poly"], np.float32) for e in m["khac_hang"]]
        dets = [d for d in yolo.detect(img) if d["cls"] < 5]
        for d in dets:
            if max([iou(d["poly"], q, img.shape)[0] for cc, q in gt if cc == d["cls"]], default=0) >= 0.5:
                kind = "mau"
            elif max([iou(d["poly"], q, img.shape)[1] for q in kh], default=0) >= 0.5:
                kind = "la_cung_loai"
            else:
                continue
            others = [o["poly"] for o in dets if o is not d]
            f = fz.features(img, item_mask(d["poly"], others, img.shape), d["cls"], with_match=False)
            if f:
                out.append({"cls": d["cls"], "f": f, "img": m["image"], "kind": kind, "product": m["product"],
                            "src_layout": m["src_layout"], "ghep": m["kind"]})
        if i % 100 == 0:
            print(f"  ảnh ghép {i}/{len(meta)}", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "wb") as f:
        pickle.dump(out, f)
    return out


def cos_of(feats, bank):
    if bank is None:
        return np.array([f["cos"] for f in feats])
    return np.array([float((bank @ f["dino"]).max()) for f in feats])


def judge(fitted, items):
    model, bank, thr_s, thr_c = fitted
    if not items:
        return np.array([], bool)
    s = score(model, mats([t[1] for t in items], False))
    c = cos_of([t[1] for t in items], bank)
    return (s >= thr_s) & (c >= thr_c)


def tally(results):
    """results: list (cls, kind, kept)."""
    out = {}
    for c in CLASSES + ["tong"]:
        sel = [r for r in results if c == "tong" or r[0] == c]
        out[c] = {"mau": sum(r[1] == "mau" for r in sel),
                  "mau_giu": sum(r[1] == "mau" and r[2] for r in sel),
                  "khac_hang": sum(r[1] == "la_cung_loai" for r in sel),
                  "khac_hang_loai": sum(r[1] == "la_cung_loai" and not r[2] for r in sel)}
    return out


def product_of(t, man):
    names = man[t[3]]["vatla"]
    if t[0] == CLASSES.index("but_bi"):
        return "but_khac" if any(n.startswith("but_") for n in names) else None
    for p, cls in PRODUCTS.items():
        if p in names and CLASSES[t[0]] == cls:
            return p
    return None


def main():
    data, man, test = load()
    synth = synth_feats()
    report = {"keep": KEEP, "anh_ghep": {
        "hop": len(synth), "khac_hang": sum(t["kind"] != "mau" for t in synth),
        "mau": sum(t["kind"] == "mau" for t in synth),
        "khac_hang_theo_lop": {CLASSES[c]: sum(t["kind"] != "mau" and t["cls"] == c for t in synth) for c in range(5)}}}
    print("ảnh ghép:", report["anh_ghep"])
    rng = np.random.default_rng(0)
    layouts = sorted({man[t[3]]["layout"] for t in test})
    rng.shuffle(layouts)
    fold_of = {lay: i % 5 for i, lay in enumerate(layouts)}

    for tag, use in (("khong_ghep", False), ("co_ghep", True)):
        # 1. chấm chéo theo bố cục: ảnh ghép chỉ vào train khi món khác hãng của nó cắt từ bố cục ngoài phần chấm
        res = []
        for k in range(5):
            tr = [t for t in test if fold_of[man[t[3]]["layout"]] != k]
            te = [t for t in test if fold_of[man[t[3]]["layout"]] == k]
            sy = [t for t in synth if use and fold_of.get(t["src_layout"], -1) != k]
            for c in range(5):
                items = [t for t in te if t[0] == c]
                kept = judge(fit(data, tr, c, "gall", sy), items)
                res += [(CLASSES[c], t[4], bool(x)) for t, x in zip(items, kept)]
        report[f"cheo_bo_cuc_{tag}"] = tally(res)

        # 2. sản phẩm chưa từng thấy: bỏ cả ảnh thật lẫn ảnh ghép của sản phẩm đó
        rep = report[f"chua_thay_{tag}"] = {}
        for prod, cls in PRODUCTS.items():
            held = {t[3] for t in test if product_of(t, man) == prod}
            if prod == "but_khac":    # bỏ cả mọi ảnh có bút lạ (S06 vẫn còn bút lạ, xem ghi chú)
                held |= {t[3] for t in test if any(n.startswith("but_") for n in man[t[3]]["vatla"])}
            held_layouts = {man[s]["layout"] for s in held}
            tr = [t for t in test if t[3] not in held]
            sy = [t for t in synth if use and t["product"] != prod and t["src_layout"] not in held_layouts]
            c = CLASSES.index(cls)
            items = [t for t in test if t[3] in held and t[0] == c]
            kept = judge(fit(data, tr, c, "gall", sy), items)
            rep[prod] = {"anh": len(held),
                         "khac_hang": sum(t[4] == "la_cung_loai" for t in items),
                         "khac_hang_loai": int(sum((t[4] == "la_cung_loai") and not x for t, x in zip(items, kept))),
                         "mau": sum(t[4] == "mau" for t in items),
                         "mau_giu": int(sum((t[4] == "mau") and x for t, x in zip(items, kept)))}

    # 3. bản cuối: train trên toàn bộ (train + mọi ảnh S05 + mọi ảnh ghép), lưu trọng số
    arrays, meta = {}, {}
    for c in range(5):
        model, bank, thr_s, thr_c = fit(data, test, c, "gall", synth)
        name = CLASSES[c]
        arrays[f"{name}_w"], arrays[f"{name}_b"] = model["w"], np.array(model["b"])
        arrays[f"{name}_mu"], arrays[f"{name}_sd"] = model["mu"], model["sd"]
        arrays[f"{name}_bank"] = bank.astype(np.float16)
        meta[name] = {"thr_score": round(thr_s, 4), "thr_cos": round(thr_c, 4), "n_bank": int(len(bank))}
    np.savez_compressed(OUT / "xac_minh_gall.npz", **arrays)
    report["ban_cuoi_gall"] = meta
    report["ghi_chu"] = ("S05 đã vào train nên không còn tập chấm độc lập. 'cheo_bo_cuc' = món khác hãng đã thấy "
                         "lúc train; 'chua_thay' = sản phẩm bị bỏ khỏi train (cả ảnh thật lẫn ảnh ghép). Bút: S06 "
                         "còn ảnh bút lạ nên 'but_khac' không hoàn toàn là chưa thấy. Ảnh ghép KH05 cắt món khác "
                         "hãng từ S05 (synth_khac_hang.py).")
    (OUT / "ket_qua_cv.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    for tag in ("khong_ghep", "co_ghep"):
        print(f"\n== chéo theo bố cục, {tag}")
        for c, v in report[f"cheo_bo_cuc_{tag}"].items():
            print(f"  {c:9s} món mẫu giữ {v['mau_giu']}/{v['mau']}   khác hãng bị loại {v['khac_hang_loai']}/{v['khac_hang']}")
        print(f"== sản phẩm chưa thấy, {tag}")
        for p, v in report[f"chua_thay_{tag}"].items():
            print(f"  {p:13s} ({v['anh']} ảnh) khác hãng bị loại {v['khac_hang_loai']}/{v['khac_hang']}, món mẫu giữ {v['mau_giu']}/{v['mau']}")
    print("\nbản cuối:", meta)


if __name__ == "__main__":
    main()
