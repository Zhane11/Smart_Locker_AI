"""Bước 0 của chức năng đăng ký vật mới: chọn model NHẬN TẠM vật vừa đăng ký, dùng trong lúc chờ
fine-tune YOLO xong. Chỉ chạy trên PC, không đụng app.

Mô phỏng việc đăng ký bằng dữ liệu đã có:
- Vùng vật lấy bằng phép so ảnh nền của app (foreign_object_service, KHÔNG che hộp YOLO), đúng
  như khi vật mới chưa có trong YOLO. Vùng gộp nhiều vật thì bỏ (đếm riêng).
- "Đăng ký" = ảnh cắt sạch của S06 (phiên train); "nhận" = ảnh cắt của S04 (val, ngày khác).
- Thử 1: coi 5 món mẫu là vật mới. Ảnh thật = cùng món; ảnh mạo danh = món khác và mọi vật lạ,
  trong đó vật lạ CÙNG LOẠI (bút khác, sổ khác...) tính riêng vì đây là chỗ khó nhất.
- Thử 2: vật lạ có ở cả S06 và S04 (vật mới hoàn toàn với YOLO). Ít ảnh, chỉ tham khảo.

Chạy bằng venv của app (có onnxruntime):
    cd training/registration
    PYTHONUTF8=1 ../../venv/Scripts/python.exe eval_nhan_tam.py crops
    PYTHONUTF8=1 ../../venv/Scripts/python.exe eval_nhan_tam.py embed
    ../objects/venv_train/Scripts/python.exe xfeat_score.py        (cần torch)
    PYTHONUTF8=1 ../../venv/Scripts/python.exe eval_nhan_tam.py report
"""
import argparse
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OBJ = ROOT / "training" / "objects"
sys.path.insert(0, str(OBJ))

import eval_vat_la as EV  # noqa: E402  (nạp foreign_object_service của app, không kéo Flask)
from classes import CLASSES  # noqa: E402

OUT = HERE / "out"
CROPS = OUT / "crops"
META = OUT / "meta.json"
APP_YOLO = ROOT / "app" / "static" / "models" / "tray_obb.onnx"
GALLERY_SESSION, QUERY_SESSION = "S06", "S04"
GRAY = 128

MODELS = {
    "dinov2_small": {"path": HERE / "models" / "dinov2_small" / "model.onnx", "size": 224, "skip": 1},
    "dinov3_small": {"path": HERE / "models" / "dinov3_small" / "model.onnx", "size": 224, "skip": 5},
}
VARIANTS = ("bbox", "rotmask")
POOLS = ("cls", "clsmean")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


# ---------------------------------------------------------------------------------------------- #
# 1. Cắt vùng vật

def label_boxes(session, stem):
    p = OBJ / "dataset" / "labeled_v2" / session / "labels" / f"{stem}.txt"
    if not p.exists():
        return None
    out = []
    for line in p.read_text().splitlines():
        parts = line.split()
        if len(parts) != 9:
            continue
        c = int(float(parts[0]))
        if 0 <= c < len(CLASSES):
            poly = (np.array([float(v) for v in parts[1:]]).reshape(4, 2) * (EV.W, EV.H)).astype(np.float32)
            out.append((CLASSES[c], poly))
    return out


def assign(region_mask, boxes):
    """Gán vùng cho đúng một món mẫu, cho vật lạ, hoặc 'merged'. Hộp OBB chỉ ôm mặt trên nên nới
    hộp 15 px khi tính phần vùng nằm trong hộp (mặt bên lộ ra ngoài hộp)."""
    area = region_mask.sum()
    k = np.ones((31, 31), np.uint8)
    hits = []
    for name, poly in boxes:
        bm = EV.poly_mask(poly)
        inter = int((region_mask & bm).sum())
        if inter == 0:
            continue
        bd = cv2.dilate(bm, k)
        hits.append((name, inter / bm.sum(), (region_mask & bd).sum() / area, inter / area))
    if not hits or max(h[3] for h in hits) < 0.10:
        return "foreign", None, False
    inside = [h for h in hits if h[1] >= 0.5]
    others = [h for h in hits if h[1] < 0.5 and h[3] >= 0.10]
    if len(inside) == 1 and not others and inside[0][2] >= 0.6:
        n, cover_box, cover_region, _ = inside[0]
        return "sample", n, bool(cover_box >= 0.75 and cover_region >= 0.8)
    return "merged", None, False


def cmd_crops(args):
    catalog = EV.load_catalog()
    yolo = EV.ObbDetector(str(APP_YOLO))
    CROPS.mkdir(parents=True, exist_ok=True)
    meta, stats = [], Counter()
    for session in (GALLERY_SESSION, QUERY_SESSION):
        sdir = OBJ / "dataset" / "raw" / session
        rows, _ = EV.load_rows([sdir], "photo", catalog)
        refs = EV.pick_references(rows, None)
        ref_paths = {str(p) for p in refs.values()}
        dets = {k: EV.FO.ForeignObjectDetector(EV.read_frame(p)) for k, p in refs.items()}
        for r in rows:
            if str(r["path"]) in ref_paths or "ban_tay" in r["foreign_names"]:
                continue
            img = EV.read_frame(r["path"])
            stem = Path(r["image"]).stem
            if session == GALLERY_SESSION:
                boxes = label_boxes(session, stem)
            else:
                d = yolo.detect(img, conf=0.5)
                got = tuple(sum(1 for x in d if x["cls"] == i) for i in range(len(CLASSES)))
                boxes = [(x["name"], x["poly"]) for x in d] if got == r["truth"] else None
            if boxes is None:
                stats[f"{session}_skip_image"] += 1
                continue
            res = dets[EV.day_key(r)].find(img, (), return_mask=True)
            if res["status"] != "ok":
                stats[f"{session}_{res['status']}"] += 1
                continue
            full_path = sdir / "full" / r["image"]
            full = cv2.imread(str(full_path)) if full_path.exists() else None
            scale = full.shape[1] / EV.W if full is not None else 1.0
            src = full if full is not None else img
            items = []
            for i, reg in enumerate(res["foreign"]):
                m = (res["mask"] == i + 1).astype(np.uint8)
                kind, ident, clean = assign(m, boxes)
                items.append((i, reg, m, kind, ident, clean))
            foreign_regs = [it for it in items if it[3] == "foreign"]
            # Ảnh cắt theo HỘP từng món mẫu (nhãn S06 / YOLO S04): món đứng tách riêng = ảnh "đăng ký"
            k15 = np.ones((31, 31), np.uint8)
            raws = [EV.poly_mask(poly) for _, poly in boxes]
            bms = [cv2.dilate(m0, k15) for m0 in raws]
            fm = np.zeros((EV.H, EV.W), np.uint8)
            for _, reg, m, *_ in foreign_regs:
                fm |= m
            for j, (name, poly) in enumerate(boxes):
                bm = bms[j]
                others = any((bm & bms[t]).any() for t in range(len(boxes)) if t != j)
                isolated = not others and not (bm & fm).any()
                # bị che = hộp gốc chồng lên hộp gốc món khác quá 2% diện tích (nằm sát thì không tính)
                ov = max([(raws[j] & raws[t]).sum() for t in range(len(boxes)) if t != j] or [0])
                occluded = bool(ov > 0.02 * raws[j].sum())
                ys, xs = np.nonzero(bm)
                x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
                X0, Y0, X1, Y1 = (int(round(v * scale)) for v in (x0, y0, x1, y1))
                crop = src[Y0:Y1, X0:X1]
                mm = cv2.resize(bm[y0:y1, x0:x1] * 255, (crop.shape[1], crop.shape[0]),
                                interpolation=cv2.INTER_NEAREST)
                cid = f"{session}_{stem}_b{j}"
                cv2.imwrite(str(CROPS / f"{cid}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                cv2.imwrite(str(CROPS / f"{cid}_m.png"), mm)
                stats[f"{session}_box_{'isolated' if isolated else 'touching'}"] += 1
                meta.append({"id": cid, "session": session, "image": r["image"], "kind": "sample_box",
                             "identity": name, "giong": None, "clean": not occluded,
                             "isolated": bool(isolated),
                             "area": int(bm.sum()), "scenario": r["scenario"]})
            for i, reg, m, kind, ident, clean in items:
                stats[f"{session}_{kind}"] += 1
                if kind == "merged":
                    continue
                giong = None
                if kind == "foreign":
                    if len(r["foreign_names"]) == 1 and len(foreign_regs) == 1:
                        ident = r["foreign_names"][0]
                        giong = catalog.get(ident, {}).get("giong") or None
                    else:
                        ident = None
                    clean = True
                x, y, w, h = reg["bbox"]
                pad = 12
                x0, y0 = max(0, x - pad), max(0, y - pad)
                x1, y1 = min(EV.W, x + w + pad), min(EV.H, y + h + pad)
                X0, Y0, X1, Y1 = (int(round(v * scale)) for v in (x0, y0, x1, y1))
                crop = src[Y0:Y1, X0:X1]
                mm = cv2.resize(m[y0:y1, x0:x1] * 255, (crop.shape[1], crop.shape[0]),
                                interpolation=cv2.INTER_NEAREST)
                cid = f"{session}_{stem}_r{i}"
                cv2.imwrite(str(CROPS / f"{cid}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                cv2.imwrite(str(CROPS / f"{cid}_m.png"), mm)
                meta.append({"id": cid, "session": session, "image": r["image"], "kind": kind,
                             "identity": ident, "giong": giong, "clean": clean,
                             "area": int(reg["area"]), "scenario": r["scenario"]})
        print(session, "xong", flush=True)
    META.write_text(json.dumps({"crops": meta, "stats": stats}, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    print(json.dumps(stats, indent=1))
    print("Theo danh tính:", Counter((m["session"], m["identity"]) for m in meta).most_common(40))


# ---------------------------------------------------------------------------------------------- #
# 2. Tính vector

def letterbox(img, size):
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


def views(cid, variant):
    """Các ảnh đưa vào model: hướng gốc + các hướng xoay (xoay chỉ dùng cho ảnh đăng ký)."""
    img = cv2.imread(str(CROPS / f"{cid}.jpg"))
    if variant == "bbox":
        base = img
        rots = [None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE]
    else:
        base = rotmask(img, cv2.imread(str(CROPS / f"{cid}_m.png"), cv2.IMREAD_GRAYSCALE))
        rots = [None, cv2.ROTATE_180]
    return [base if r is None else cv2.rotate(base, r) for r in rots]


def to_tensor(bgr, size):
    x = cv2.cvtColor(letterbox(bgr, size), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return ((x - MEAN) / STD).transpose(2, 0, 1)


def cmd_embed(args):
    import onnxruntime as ort
    meta = json.loads(META.read_text(encoding="utf-8"))["crops"]
    for mname, cfg in MODELS.items():
        sess = ort.InferenceSession(str(cfg["path"]), providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0].name
        # đo tốc độ một ảnh (batch 1) trên CPU PC, chỉ để so tương đối; tốc độ Pi đo riêng
        x1 = to_tensor(np.full((300, 300, 3), 100, np.uint8), cfg["size"])[None]
        for _ in range(3):
            sess.run(None, {inp: x1})
        t0 = time.perf_counter()
        for _ in range(20):
            sess.run(None, {inp: x1})
        ms = 1000 * (time.perf_counter() - t0) / 20
        for variant in VARIANTS:
            ids, rot, batch, feats = [], [], [], {p: [] for p in POOLS}

            def flush():
                if not batch:
                    return
                tok = sess.run(None, {inp: np.stack(batch)})[0]
                cls = tok[:, 0]
                patch = tok[:, cfg["skip"]:].mean(1)
                feats["cls"].append(cls)
                feats["clsmean"].append(np.concatenate([cls, patch], 1))
                batch.clear()

            for m in meta:
                for k, v in enumerate(views(m["id"], variant)):
                    ids.append(m["id"])
                    rot.append(k)
                    batch.append(to_tensor(v, cfg["size"]))
                    if len(batch) == 32:
                        flush()
            flush()
            out = {}
            for p in POOLS:
                f = np.concatenate(feats[p])
                out[p] = f / np.linalg.norm(f, axis=1, keepdims=True)
            np.savez(OUT / f"emb_{mname}_{variant}.npz", ids=np.array(ids), rot=np.array(rot), **out)
            print(mname, variant, len(ids), "vector", flush=True)
        (OUT / f"speed_{mname}.json").write_text(json.dumps({"ms_per_crop_pc_cpu": round(ms, 1)}))
        print(mname, f"{ms:.1f} ms/ảnh (CPU PC)", flush=True)


# ---------------------------------------------------------------------------------------------- #
# 3. Chấm

def split(meta, seed=0, gallery_max=20):
    by = defaultdict(list)
    for m in meta:
        if (m["session"] == GALLERY_SESSION and m["identity"] and m["clean"]
                and m["kind"] in ("sample_box", "foreign")):
            by[m["identity"]].append(m["id"])
    rng = random.Random(seed)
    gallery = {}
    for k, v in by.items():
        v = sorted(v)
        rng.shuffle(v)
        gallery[k] = v[:gallery_max]
    queries = [m for m in meta if m["session"] == QUERY_SESSION]
    return gallery, queries


def roc(gen, imp):
    gen, imp = np.asarray(gen), np.asarray(imp)
    if not len(gen) or not len(imp):
        return {}
    # AUC = P(điểm thật > điểm mạo danh)
    allv = np.concatenate([gen, imp])
    order = allv.argsort()
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    auc = (ranks[:len(gen)].sum() - len(gen) * (len(gen) + 1) / 2) / (len(gen) * len(imp))
    out = {"auc": round(float(auc), 4), "n_gen": int(len(gen)), "n_imp": int(len(imp))}
    for far in (0.01, 0.05):
        thr = float(np.quantile(imp, 1 - far))
        out[f"tar@far{int(far * 100)}"] = round(float((gen > thr).mean()), 4)
        out[f"thr@far{int(far * 100)}"] = round(thr, 4)
    return out


def score_table(emb, gallery, queries, pool):
    idx, by_cid = {}, defaultdict(list)
    for i, (cid, r) in enumerate(zip(emb["ids"], emb["rot"])):
        idx[(str(cid), int(r))] = [i]
        by_cid[str(cid)].append(i)
    F = emb[pool]
    G = {k: F[[i for cid in v for i in by_cid[cid]]] for k, v in gallery.items()}
    S = {}
    for q in queries:
        qi = idx[(q["id"], 0)][0]
        S[q["id"]] = {k: float((g @ F[qi]).max()) for k, g in G.items()}
    return S


def evaluate(S, gallery, queries, xf=None, alpha=0.0):
    samples = [c for c in CLASSES if c in gallery]
    foreign_ids = [k for k in gallery if k not in CLASSES]

    def s(qid, k):
        v = S[qid][k]
        if xf is not None:
            v += alpha * min(xf.get(qid, {}).get(k, 0), 60) / 60
        return v

    res = {}
    # Thử 1: 5 món mẫu là vật mới
    gen, imp, same, top1, n1 = [], [], [], 0, 0
    gen_clean, gen_occl = [], []
    for q in queries:
        for k in samples:
            v = s(q["id"], k)
            if q["identity"] == k:
                gen.append(v)
                (gen_clean if q["clean"] else gen_occl).append(v)
            else:
                imp.append(v)
                if q["kind"] == "foreign" and q.get("giong") == k:
                    same.append(v)
        if q["identity"] in samples:
            n1 += 1
            top1 += max(samples, key=lambda k: s(q["id"], k)) == q["identity"]
    r1 = roc(gen, imp)
    for far in (1, 5):
        thr = r1.get(f"thr@far{far}")
        if thr is not None:
            r1[f"same_type_far@thr{far}"] = round(float(np.mean(np.array(same) > thr)), 4) if same else None
            r1[f"tar_clean@thr{far}"] = round(float(np.mean(np.array(gen_clean) > thr)), 4) if gen_clean else None
            r1[f"tar_occluded@thr{far}"] = round(float(np.mean(np.array(gen_occl) > thr)), 4) if gen_occl else None
    r1["top1_among_5"] = round(top1 / n1, 4) if n1 else None
    r1["n_same_type_imp"] = len(same)
    r1["n_gen_clean"], r1["n_gen_occluded"] = len(gen_clean), len(gen_occl)
    res["thu1_mon_mau"] = r1
    # Thử 2: vật lạ có ở cả hai phiên
    gen, imp = [], []
    for q in queries:
        for k in foreign_ids:
            (gen if q["identity"] == k else imp).append(s(q["id"], k))
    res["thu2_vat_moi"] = roc(gen, imp) if foreign_ids else {}
    res["thu2_vat_moi"]["ten"] = foreign_ids
    return res


def cmd_report(args):
    meta = json.loads(META.read_text(encoding="utf-8"))
    gallery, queries = split(meta["crops"])
    s4 = {m["identity"] for m in queries if m["identity"]}
    gallery = {k: v for k, v in gallery.items() if k in CLASSES or (k in s4 and len(v) >= 3)}
    queries = [q for q in queries if q["kind"] in ("sample_box", "foreign")]
    # Ảnh mạo danh thêm: vật lạ của S06 (kho đăng ký chỉ lấy hộp món mẫu nên không trùng), và gán
    # "cùng loại" khi mọi vật lạ trong ảnh đều cùng loại với một món mẫu (tra vat_la.json)
    catalog = EV.load_catalog()
    names = {}
    for sname in (GALLERY_SESSION, QUERY_SESSION):
        rows, _ = EV.load_rows([OBJ / "dataset" / "raw" / sname], "photo", catalog)
        for r in rows:
            names[(sname, r["image"])] = r["foreign_names"]
    used = {cid for v in gallery.values() for cid in v}
    extra = [m for m in meta["crops"] if m["session"] == GALLERY_SESSION and m["kind"] == "foreign"
             and m["id"] not in used]
    queries = queries + extra
    for q in queries:
        if q["kind"] != "foreign":
            continue
        g = {catalog.get(n, {}).get("giong") or None for n in names.get((q["session"], q["image"]), [])}
        q["giong"] = g.pop() if len(g) == 1 else None
        q["identity"] = q["identity"] if q["session"] == QUERY_SESSION else (q["identity"] and "S06:" + q["identity"])
    xf_path = OUT / "xfeat_scores.json"
    xf = json.loads(xf_path.read_text()) if xf_path.exists() else None
    report = {"gallery_sizes": {k: len(v) for k, v in gallery.items()},
              "n_queries": len(queries), "crop_stats": meta["stats"], "configs": {}}
    for mname in MODELS:
        for variant in VARIANTS:
            p = OUT / f"emb_{mname}_{variant}.npz"
            if not p.exists():
                continue
            emb = dict(np.load(p))
            for pool in POOLS:
                S = score_table(emb, gallery, queries, pool)
                key = f"{mname}|{variant}|{pool}"
                report["configs"][key] = evaluate(S, gallery, queries)
                if xf is not None:
                    for a in (0.15, 0.3):
                        report["configs"][f"{key}+xfeat{a}"] = evaluate(S, gallery, queries, xf, a)
    if xf is not None:
        zero = {q["id"]: {k: 0.0 for k in gallery} for q in queries}
        report["configs"]["xfeat_only"] = evaluate(zero, gallery, queries, xf, 1.0)
    for m in MODELS:
        sp = OUT / f"speed_{m}.json"
        if sp.exists():
            report[f"speed_{m}"] = json.loads(sp.read_text())
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Kho đăng ký:", report["gallery_sizes"], "| ảnh thử:", len(queries))
    hdr = f"{'cấu hình':44} {'AUC':>6} {'TAR@1%':>7} {'TAR@5%':>7} {'cùngloại@5%':>11} {'che@5%':>7} {'top1':>6} | {'vật mới AUC':>11}"
    print(hdr)
    rows = sorted(report["configs"].items(), key=lambda kv: -(kv[1]["thu1_mon_mau"].get("auc") or 0))
    for k, v in rows:
        a, b = v["thu1_mon_mau"], v["thu2_vat_moi"]
        print(f"{k:44} {a.get('auc', 0):6.3f} {a.get('tar@far1', 0):7.3f} {a.get('tar@far5', 0):7.3f} "
              f"{a.get('same_type_far@thr5') if a.get('same_type_far@thr5') is not None else '-':>11} "
              f"{a.get('tar_occluded@thr5') if a.get('tar_occluded@thr5') is not None else '-':>7} "
              f"{a.get('top1_among_5', 0):6.3f} | {b.get('auc', '-'):>11}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["crops", "embed", "report"])
    args = ap.parse_args()
    {"crops": cmd_crops, "embed": cmd_embed, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
