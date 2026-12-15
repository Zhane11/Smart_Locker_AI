"""Thử lớp xác minh "đúng món mẫu hay món khác hãng" cho từng hộp YOLO (5 lớp).

Ý tưởng: YOLO chỉ biết loại đồ (bút, sổ, băng keo, kẹp, hộp ghim) nên món khác hãng cùng loại vẫn bị
đếm. Mỗi hộp YOLO được cắt ra và cho qua một bộ phân loại nhỏ của đúng lớp đó:
    đặc trưng = DINOv3-small (CLS + trung bình patch, giữ nguyên model) + histogram màu HSV
                [+ tuỳ chọn: điểm giống và số cặp khớp XFeat so với ảnh mẫu]
    bộ phân loại = hồi quy logistic (numpy, L2) học riêng cho từng lớp.
Cách 1 (che món khác): khi cắt, phần ảnh thuộc hộp của món NHỎ HƠN nằm đè lên bị tô xám
(món nhỏ thường nằm trên món to: hộp kẹp trên sổ, bút trên cuộn băng keo).

Dữ liệu, tách đúng như kế hoạch YOLO (S05 chỉ chấm một lần):
    train  món mẫu = nhãn yolo_B/train (ảnh thật, bỏ ảnh ghép SYN3)
           món lạ  = vùng lạ cắt tự động trên ảnh S06 có thẻ vatla (so với ảnh khay trống A01 cùng ngày,
                     trừ hộp nhãn món mẫu) + hộp YOLO bắn nhầm trên ảnh train
    chọn ngưỡng  S04: hộp YOLO của lớp c trong ảnh không có vật lạ giống lớp c và YOLO đếm đúng lớp c
                 -> món mẫu; ngưỡng = mức giữ được KEEP (mặc định 97%) món mẫu
    chấm   S05 (nhãn labels_eval/S05 có class 6 vat_la_cung_loai)

Chạy (venv của app):
    PYTHONUTF8=1 venv/Scripts/python.exe training/objects/doi_chieu_mau.py --out training/objects/eval_results/doi_chieu
"""
import argparse
import csv
import glob
import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from app.services.foreign_object_service import ForeignObjectDetector  # noqa: E402
from app.services.item_recognizer import ItemRecognizer, XFeatOnnx, crop_region, rotmask  # noqa: E402
from classes import CLASSES  # noqa: E402
from onnx_obb import ObbDetector  # noqa: E402

DS = HERE / "dataset"
CATALOG = json.loads((ROOT / "firmware/tray_cam/vat_la.json").read_text(encoding="utf-8"))["items"]
GALLERY_N = 24


# ------------------------------------------------------------------------------------------- #
def read_polys(txt, w, h):
    out = []
    p = Path(txt)
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        v = line.split()
        if len(v) >= 9:
            out.append((int(v[0]), (np.array(v[1:9], float).reshape(4, 2) * [w, h]).astype(np.float32)))
    return out


def fill(poly, shape):
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 255)
    return m


def area(poly):
    return abs(cv2.contourArea(np.asarray(poly, np.float32)))


def item_mask(poly, others, shape, occlude=True):
    """Mặt nạ của một món; occlude: bỏ phần thuộc món nhỏ hơn đè lên (cách 1)."""
    m = fill(poly, shape)
    if not occlude:
        return m
    a = area(poly)
    full = int((m > 0).sum())
    out = m.copy()
    for o in others:
        if area(o) < a:
            out[fill(o, shape) > 0] = 0
    return out if (out > 0).sum() >= 0.35 * full else m


def iou(a, b, shape):
    ma, mb = fill(a, shape) > 0, fill(b, shape) > 0
    inter = int((ma & mb).sum())
    return inter / max(1, int((ma | mb).sum())), inter / max(1, int(ma.sum()))


def color_hist(bgr, mask):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sel = mask > 0
    h, s, v = hsv[..., 0][sel], hsv[..., 1][sel], hsv[..., 2][sel]
    if len(h) == 0:
        return np.zeros(18 * 2 + 4, np.float32)
    col = s >= 50
    hh = np.zeros(36, np.float32)
    for k, smask in enumerate([(s >= 50) & (s < 130), s >= 130]):
        hh[k * 18:(k + 1) * 18] = np.bincount((h[smask].astype(int) * 18) // 180, minlength=18)[:18]
    gray = np.bincount(np.minimum(v[~col].astype(int) // 64, 3), minlength=4)[:4].astype(np.float32)
    f = np.concatenate([hh, gray]) / max(1, len(h))
    return np.sqrt(f)


class Featurizer:
    def __init__(self, threads=4):
        self.rec = ItemRecognizer(threads=threads)
        self.gallery = None

    def crop(self, img, mask):
        b, m = crop_region(img, mask)
        if b is None or b.shape[0] < 12 or b.shape[1] < 12:
            return None, None
        return b, m

    def dino(self, b, m):
        r = rotmask(b, m)
        e = self.rec.embed([r, cv2.rotate(r, cv2.ROTATE_180)])
        e = e.mean(0)
        return e / np.linalg.norm(e)

    def build_gallery(self, crops_by_class):
        self.gallery = {c: self.rec.enroll(v[:GALLERY_N]) for c, v in crops_by_class.items()}

    def match(self, b, m, cls, emb):
        g = self.gallery[cls]
        cos = float((g["emb"] @ emb).max())
        kd = self.rec.local(b)
        inl = max(XFeatOnnx.inliers(kd[0], kd[1], kg, dg) for kg, dg in g["xfeat"])
        return cos, inl

    def features(self, img, mask, cls=None, with_match=True):
        b, m = self.crop(img, mask)
        if b is None:
            return None
        e = self.dino(b, m)
        f = {"dino": e, "color": color_hist(b, m)}
        if with_match and cls is not None and self.gallery is not None:
            f["cos"], f["inl"] = self.match(b, m, cls, e)
        return f


# ------------------------------------------------------------------------------------------- #
def load_manifest(session):
    rows = {}
    with open(DS / "raw" / session / "manifest.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            tags = dict(t.split("=", 1) for t in (r.get("tags") or "").split(";") if "=" in t)
            names = [v for v in tags.get("vatla", "").split("+") if v]
            r["foreign_like"] = {CATALOG.get(v, {}).get("giong", "") for v in names} - {""}
            r["has_foreign"] = bool(names)
            r["truth"] = {c: int(r[c] or 0) for c in CLASSES}
            rows[Path(r["image"]).stem] = r
    return rows


def references(session, rows):
    by_day = defaultdict(list)
    for stem, r in rows.items():
        if r["scenario"] == "A01":
            t = float(r.get("unix_time") or 0)
            by_day[time.strftime("%Y-%m-%d", time.localtime(t))].append((t, stem))
    refs = {d: min(v)[1] for d, v in by_day.items()}
    any_ref = min((min(v) for v in by_day.values()))[1]

    def pick(stem):
        t = float(rows[stem].get("unix_time") or 0)
        return refs.get(time.strftime("%Y-%m-%d", time.localtime(t)), any_ref)
    return pick


def mats(feats, use_match):
    X = []
    for f in feats:
        parts = [f["dino"], 2.0 * f["color"]]
        if use_match:
            parts.append(np.array([f["cos"], np.log1p(f["inl"]) / 3.0], np.float32))
        X.append(np.concatenate(parts))
    return np.array(X, np.float32)


def train_logreg(X, y, l2=1.0, iters=3000, lr=0.5):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    n, d = Z.shape
    w, b = np.zeros(d), 0.0
    pos = max(1, y.sum())
    neg = max(1, n - y.sum())
    sw = np.where(y == 1, n / (2 * pos), n / (2 * neg))
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        g = (p - y) * sw
        w -= lr * (Z.T @ g / n + l2 * w / n)
        b -= lr * g.mean()
    return {"mu": mu, "sd": sd, "w": w, "b": b}


def score(model, X):
    Z = (X - model["mu"]) / model["sd"]
    return 1 / (1 + np.exp(-(Z @ model["w"] + model["b"])))


# ------------------------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "app/static/models/tray_obb.onnx"))
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--keep", type=float, default=0.97)
    ap.add_argument("--out", default=str(HERE / "eval_results/doi_chieu"))
    ap.add_argument("--features", default=str(HERE / "runs/doi_chieu_features.pkl"),
                    help="đặc trưng đã tính (pickle, không commit); có sẵn thì bỏ qua bước tính")
    ap.add_argument("--cache", default=None, help="file .npz lưu đặc trưng để chạy lại nhanh")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache) if args.cache else out / "features_cache.npz"

    feat_file = Path(args.features)
    if feat_file.exists():
        with open(feat_file, "rb") as f:
            data = pickle.load(f)
        print(f"đọc đặc trưng đã tính: {feat_file}")
        return analyze(data, args, out)

    fz = Featurizer()
    yolo = ObbDetector(args.model, conf=args.conf)
    t0 = time.time()

    # ---- món mẫu train (nhãn yolo_B, bỏ SYN3) ---------------------------------------------- #
    train_imgs = sorted(p for p in glob.glob(str(DS / "yolo_B/images/train/*.jpg")) if "SYN3" not in p)
    pos_items = []          # (img_path, cls, mask) cho train
    gal = defaultdict(list)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(train_imgs))
    for idx in order:
        p = train_imgs[idx]
        img = cv2.imread(p)
        h, w = img.shape[:2]
        lab = read_polys(p.replace("images", "labels").rsplit(".", 1)[0] + ".txt", w, h)
        polys = [q for _c, q in lab]
        for c, q in lab:
            if c >= 5:
                continue
            m = item_mask(q, [o for o in polys if o is not q], img.shape)
            pos_items.append((p, c, m))
            if len(gal[c]) < GALLERY_N and "S06" in Path(p).name:
                b, mm = fz.crop(img, m)
                if b is not None:
                    gal[c].append((b, mm))
    for c in range(5):   # đủ 24 ảnh mẫu mỗi lớp, thiếu thì lấy thêm từ phiên khác
        for p, cc, m in pos_items:
            if len(gal[c]) >= GALLERY_N:
                break
            if cc == c and "S06" not in Path(p).name:
                b, mm = fz.crop(cv2.imread(p), m)
                if b is not None:
                    gal[c].append((b, mm))
    fz.build_gallery(dict(gal))
    print(f"kho ảnh mẫu: { {CLASSES[c]: len(v) for c, v in gal.items()} }  ({time.time() - t0:.0f}s)", flush=True)

    feats_train, y_train, cls_train, src_train = [], [], [], []
    img_cache = {}

    def get(p):
        if p not in img_cache:
            if len(img_cache) > 40:
                img_cache.clear()
            img_cache[p] = cv2.imread(p)
        return img_cache[p]

    for i, (p, c, m) in enumerate(pos_items):
        f = fz.features(get(p), m, c)
        if f:
            feats_train.append(f); y_train.append(1); cls_train.append(c); src_train.append(Path(p).stem)
        if i % 200 == 0:
            print(f"  món mẫu {i}/{len(pos_items)} ({time.time() - t0:.0f}s)", flush=True)

    # ---- món lạ train: vùng lạ trên S06 có vật lạ + hộp YOLO bắn nhầm ----------------------- #
    s06 = load_manifest("S06")
    pick = references("S06", s06)
    detectors = {}
    neg_items = []      # (img_path, mask, tên vật lạ / nguồn)
    for stem, r in s06.items():
        p = str(DS / "yolo_B/images/train" / f"{stem}.jpg")
        if not Path(p).exists():
            continue
        img = get(p)
        h, w = img.shape[:2]
        lab = read_polys(p.replace("images", "labels").rsplit(".", 1)[0] + ".txt", w, h)
        polys = [q for _c, q in lab]
        if r["has_foreign"]:
            ref = pick(stem)
            if ref not in detectors:
                detectors[ref] = ForeignObjectDetector(cv2.imread(str(DS / "raw/S06" / f"{ref}.jpg")))
            res = detectors[ref].find(img, [{"poly": q} for q in polys], min_area=3000, return_mask=True)
            for k, reg in enumerate(res["foreign"], start=1):
                rm = (res["mask"] == k).astype(np.uint8) * 255
                cnts, _ = cv2.findContours(rm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not cnts:
                    continue
                q = cv2.boxPoints(cv2.minAreaRect(max(cnts, key=cv2.contourArea))).astype(np.float32)
                neg_items.append((p, item_mask(q, polys, img.shape), "vung_la:" + r["tags"]))
    for p in train_imgs:     # hộp YOLO không trùng nhãn nào = bắn nhầm
        img = get(p)
        h, w = img.shape[:2]
        lab = read_polys(p.replace("images", "labels").rsplit(".", 1)[0] + ".txt", w, h)
        dets = yolo.detect(img, conf=0.25)
        for d in dets:
            if d["cls"] >= 5:
                continue
            best = max([iou(d["poly"], q, img.shape)[0] for _c, q in lab], default=0)
            if best < 0.2:
                others = [o["poly"] for o in dets if o is not d]
                neg_items.append((p, item_mask(d["poly"], others, img.shape), f"yolo_nham:{CLASSES[d['cls']]}"))
    print(f"món lạ train: {len(neg_items)} ({time.time() - t0:.0f}s)", flush=True)
    neg_feats = []
    for p, m, why in neg_items:
        # món lạ là mẫu âm của MỌI lớp: đặc trưng khớp tính riêng theo từng lớp
        b, mm = fz.crop(get(p), m)
        if b is None:
            continue
        e = fz.dino(b, mm)
        per = {c: fz.match(b, mm, c, e) for c in range(5)}
        neg_feats.append(({"dino": e, "color": color_hist(b, mm)}, per, why, Path(p).stem))

    # ---- S04: món mẫu để chọn ngưỡng ------------------------------------------------------ #
    s04 = load_manifest("S04")
    val = []    # (cls, f, stem, bucket) bucket: pos | extra (ảnh có vật lạ giống lớp và YOLO đếm dư)
    for stem, r in s04.items():
        if r["mode"] != "photo" or r["scenario"] == "A01":
            continue
        img = cv2.imread(str(DS / "raw/S04" / f"{stem}.jpg"))
        dets = yolo.detect(img)
        by = defaultdict(list)
        for d in dets:
            if d["cls"] < 5:
                by[d["cls"]].append(d)
        for c, ds in by.items():
            name = CLASSES[c]
            if name not in r["foreign_like"] and len(ds) == r["truth"][name]:
                bucket = "pos"
            elif name in r["foreign_like"] and len(ds) > r["truth"][name]:
                bucket = "extra"
            else:
                continue
            for d in ds:
                others = [o["poly"] for o in dets if o is not d]
                f = fz.features(img, item_mask(d["poly"], others, img.shape), c)
                if f:
                    val.append((c, f, stem, bucket, len(ds) - r["truth"][name]))
    print(f"S04: {sum(v[3] == 'pos' for v in val)} món mẫu, {sum(v[3] == 'extra' for v in val)} hộp ở ảnh đếm dư"
          f" ({time.time() - t0:.0f}s)", flush=True)

    # ---- S05: chấm ------------------------------------------------------------------------- #
    s05 = load_manifest("S05")
    test = []   # (cls, f, f_noocc, stem, kind, conf)
    for p in sorted(glob.glob(str(DS / "yolo_S05/images/test/*.jpg"))):
        img = cv2.imread(p)
        stem = Path(p).stem
        h, w = img.shape[:2]
        gt = read_polys(DS / "labels_eval/S05" / f"{stem}.txt", w, h)
        dets = yolo.detect(img)
        for d in dets:
            if d["cls"] >= 5:
                continue
            bp = max([iou(d["poly"], q, img.shape)[0] for c, q in gt if c == d["cls"]], default=0)
            bf = max([(iou(d["poly"], q, img.shape)[1], c) for c, q in gt if c >= 5], default=(0, None))
            if bp >= 0.5:
                kind = "mau"
            elif bf[0] >= 0.5:
                kind = "la_cung_loai" if bf[1] == 6 else "la_khac_loai"
            else:
                kind = "khac"
            others = [o["poly"] for o in dets if o is not d]
            f = fz.features(img, item_mask(d["poly"], others, img.shape), d["cls"])
            f0 = fz.features(img, item_mask(d["poly"], others, img.shape, occlude=False), d["cls"])
            if f and f0:
                test.append((d["cls"], f, f0, stem, kind, round(float(d["conf"]), 3)))
    print(f"S05: {len(test)} hộp ({time.time() - t0:.0f}s)", flush=True)

    data = {"feats_train": feats_train, "cls_train": cls_train, "y_train": y_train,
            "neg_feats": [(nf, per, why, st) for nf, per, why, st in neg_feats],
            "val": val, "test": test, "seconds_features": round(time.time() - t0)}
    feat_file.parent.mkdir(parents=True, exist_ok=True)
    with open(feat_file, "wb") as f:
        pickle.dump(data, f)
    return analyze(data, args, out)


def analyze(data, args, out):
    feats_train, cls_train, y_train = data["feats_train"], data["cls_train"], data["y_train"]
    neg_feats, val, test = data["neg_feats"], data["val"], data["test"]
    # ---- train + chọn ngưỡng + chấm --------------------------------------------------------- #
    report = {"conf": args.conf, "keep": args.keep, "n_train_pos": int(sum(y_train)),
              "n_train_neg": len(neg_feats), "variants": {}}
    rows_out, rows_val = [], []
    each = 1 - (1 - args.keep) / 2      # kết hợp hai cổng: mỗi cổng giữ một nửa phần được phép loại

    def q(arr, keep):
        return float(np.quantile(arr, 1 - keep)) if len(arr) >= 5 else None

    for variant in ("phan_loai", "giong_mau", "ket_hop"):
        report["variants"][variant] = {}
    for c in range(5):
        Xp = mats([f for f, cc in zip(feats_train, cls_train) if cc == c], False)
        Xn = mats([nf for nf, _per, _why, _s in neg_feats], False)
        model = train_logreg(np.vstack([Xp, Xn]), np.concatenate([np.ones(len(Xp)), np.zeros(len(Xn))]))
        vs = [v for v in val if v[0] == c]
        sv = score(model, mats([v[1] for v in vs], False)) if vs else np.array([])
        cv = np.array([v[1]["cos"] for v in vs])
        pos = np.array([v[3] == "pos" for v in vs], bool)
        ts = [t for t in test if t[0] == c]
        st = score(model, mats([t[1] for t in ts], False)) if ts else np.array([])
        ct = np.array([t[1]["cos"] for t in ts])
        kinds = np.array([t[4] for t in ts])
        thr = {
            "phan_loai": (min(q(sv[pos], args.keep) or 0.5, 0.5), -1.0),
            "giong_mau": (-1.0, q(cv[pos], args.keep) or 0.0),
            "ket_hop": (min(q(sv[pos], each) or 0.5, 0.5), q(cv[pos], each) or 0.0),
        }
        for variant, (ts_thr, cos_thr) in thr.items():
            kv = (sv >= ts_thr) & (cv >= cos_thr) if len(vs) else np.array([], bool)
            kt = (st >= ts_thr) & (ct >= cos_thr) if len(ts) else np.array([], bool)
            report["variants"][variant][CLASSES[c]] = {
                "thr_score": round(ts_thr, 4), "thr_cos": round(cos_thr, 4),
                "s04_pos": int(pos.sum()), "s04_pos_kept": int((kv & pos).sum()),
                "s04_extra_boxes": int((~pos).sum()), "s04_extra_rejected": int((~kv & ~pos).sum()),
                "s05_mau": int((kinds == "mau").sum()), "s05_mau_kept": int((kt & (kinds == "mau")).sum()),
                "s05_la_cung_loai": int((kinds == "la_cung_loai").sum()),
                "s05_la_rejected": int((~kt & (kinds == "la_cung_loai")).sum()),
            }
            for t, s_, k in zip(ts, st, kt):
                rows_out.append({"variant": variant, "img": t[3], "cls": CLASSES[c], "kind": t[4],
                                 "yolo_conf": t[5], "score": round(float(s_), 4), "cos": round(t[1]["cos"], 4),
                                 "inl": t[1]["inl"], "kept": bool(k),
                                 "cos_khong_che": round(t[2]["cos"], 4), "inl_khong_che": t[2]["inl"]})
        for v, s_ in zip(vs, sv):
            rows_val.append({"img": v[2], "cls": CLASSES[c], "bucket": v[3], "score": round(float(s_), 4),
                             "cos": round(v[1]["cos"], 4), "inl": v[1]["inl"]})
    # mốc so sánh: quy tắc nhận tạm cũ (cos >= 0,74 và khớp >= 15), có / không che
    base = {}
    for tag, key in (("khong_che", 2), ("che", 1)):
        b = base[tag] = {}
        for c in range(5):
            ts = [t for t in test if t[0] == c]
            ok = [(t[key]["cos"] >= 0.74 and t[key]["inl"] >= 15) for t in ts]
            b[CLASSES[c]] = {
                "s05_mau": sum(t[4] == "mau" for t in ts),
                "s05_mau_kept": sum(o for o, t in zip(ok, ts) if t[4] == "mau"),
                "s05_la_cung_loai": sum(t[4] == "la_cung_loai" for t in ts),
                "s05_la_rejected": sum((not o) for o, t in zip(ok, ts) if t[4] == "la_cung_loai")}
    report["baseline_cos074_inl15"] = base
    report["seconds_features"] = data.get("seconds_features")
    (out / "ket_qua.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(out / "s05_tung_hop.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        wr.writeheader()
        wr.writerows(rows_out)
    with open(out / "s04_tung_hop.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows_val[0].keys()))
        wr.writeheader()
        wr.writerows(rows_val)
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
