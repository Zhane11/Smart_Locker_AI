"""Ảnh ghép món KHÁC HÃNG cùng loại (bút khác, sổ khác, hộp kẹp/hộp ghim khác...) cho lớp xác minh món mẫu.

User yêu cầu 15/12/2026: lấy các vật lạ cùng loại trong S05 (nhãn class 6 ở labels_eval/S05), sinh thêm
ảnh nhiều tình huống rồi đưa vào train. Dùng lại toàn bộ cách ghép của synth_copy_paste.py (bản 3: xoay
quanh tâm quang học, bóng tiếp xúc, cân sáng theo nền, hạ cấp cả ảnh như camera), chỉ đổi nguồn vật lạ.
HỆ QUẢ: S05 không còn là tập chấm độc lập cho lớp xác minh; chấm bằng chấm chéo (doi_chieu_cv.py).

    .\\venv_rembg\\Scripts\\python.exe synth_khac_hang.py cutout      # cắt món khác hãng từ raw/S05/full
    .\\venv_rembg\\Scripts\\python.exe synth_khac_hang.py compose --n 600

Mỗi ảnh ghép: 1-3 món mẫu (ảnh cắt S06 của SYN3) + 1-2 món khác hãng lấy từ MỘT sản phẩm, đặt theo một
trong bốn kiểu: rời, nằm sát món mẫu cùng loại, bị gác/che hoặc gác lên món khác, nằm trên mặt sổ mẫu.
meta.json ghi từng món khác hãng: sản phẩm, ảnh S05 gốc, mã bố cục gốc, đa giác (ảnh 800x600).
"""
import argparse
import csv
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np

import synth_copy_paste as sp
from classes import CLASSES

HERE = Path(__file__).resolve().parent
DS = HERE / "dataset"
LIBK = DS / "synth" / "lib_khac_hang"
OUT = DS / "synth" / "KH05"
CATALOG = json.loads((HERE.parents[1] / "firmware/tray_cam/vat_la.json").read_text(encoding="utf-8"))["items"]
S, FW, FH = sp.S, sp.FW, sp.FH


def manifest():
    rows = {}
    with open(DS / "raw/S05/manifest.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            tags = dict(t.split("=", 1) for t in (r.get("tags") or "").split(";") if "=" in t)
            r["vatla"] = [v for v in tags.get("vatla", "").split("+") if v]
            rows[Path(r["image"]).stem] = r
    return rows


def like_class(poly800, names, dets=()):
    """Món khác hãng này giống lớp nào: theo danh mục vật lạ của ảnh; còn mơ hồ thì theo lớp YOLO gán cho
    nó (hộp YOLO trùng đa giác nhất), rồi theo hình dáng."""
    cand = {CATALOG[n]["giong"]: n for n in names
            if CATALOG.get(n, {}).get("loai") == "cung_loai" and CATALOG[n].get("giong")}
    (_, _), (w, h), _ = cv2.minAreaRect(poly800.astype(np.float32))
    ratio = max(w, h) / max(1.0, min(w, h))
    if len(cand) > 1 and dets:
        m = sp.poly_mask((600, 800), poly800) > 0
        best = max(((m & (sp.poly_mask((600, 800), d["poly"]) > 0)).sum() / max(1, m.sum()), d["name"])
                   for d in dets)
        if best[0] >= 0.5 and best[1] in cand:
            cand = {best[1]: cand[best[1]]}
    if len(cand) > 1:
        if ratio > 3.5 and "but_bi" in cand:
            cand = {"but_bi": cand["but_bi"]}
        else:
            cand.pop("but_bi", None)
    if len(cand) != 1:
        return None, None
    cls = next(iter(cand))
    prods = [n for n in names if CATALOG.get(n, {}).get("giong") == cls]
    prod = prods[0] if len(prods) == 1 else ("but_khac" if cls == "but_bi" else "nhieu_" + cls)
    if cls == "but_bi":
        prod = "but_khac"           # các bút khác hãng xếp chung một sản phẩm khi chấm
    return cls, prod


def cmd_cutout(args):
    if args.model != "grabcut":
        from PIL import Image
        from rembg import new_session, remove
        sess = new_session(args.model)
    man = manifest()
    from onnx_obb import ObbDetector
    yolo = ObbDetector(str(HERE.parents[1] / "app/static/models/tray_obb.onnx"), conf=0.25)
    out = LIBK / "cutouts"
    out.mkdir(parents=True, exist_ok=True)
    meta, bad = [], []
    for txt in sorted((DS / "labels_eval/S05").glob("*.txt")):
        stem = txt.stem
        lab = [ln.split() for ln in txt.read_text().splitlines() if ln.strip()]
        polys = [(int(v[0]), np.array(v[1:9], float).reshape(4, 2) * [800, 600]) for v in lab]
        if not any(c == 6 for c, _ in polys):
            continue
        full = cv2.imread(str(DS / "raw/S05/full" / f"{stem}.jpg"))
        if full is None or full.shape[:2] != (FH, FW):
            bad.append({"image": stem, "why": "không có ảnh gốc 1600x1200"})
            continue
        lab_l = cv2.cvtColor(full, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
        for j, (c, p800) in enumerate(polys):
            if c != 6:
                continue
            if "dets" not in locals() or dets_stem != stem:
                dets, dets_stem = yolo.detect(cv2.resize(full, (800, 600), interpolation=cv2.INTER_AREA)), stem
            cls, prod = like_class(p800, man[stem]["vatla"], dets)
            tag = f"{stem}_k{j}"
            if cls is None:
                bad.append({"image": tag, "why": "không rõ giống lớp nào"})
                continue
            p = p800 * S
            core = sp.poly_mask((FH, FW), p)
            zone = sp.poly_mask((FH, FW), p, dilate=14 * S)
            others = np.zeros((FH, FW), np.uint8)
            for k, (_c, q) in enumerate(polys):
                if k != j:
                    others |= sp.poly_mask((FH, FW), q * S, dilate=2 * S)
            ys, xs = np.nonzero(zone)
            pad = 30 * S
            x0, y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
            x1, y1 = min(FW, xs.max() + pad + 1), min(FH, ys.max() + pad + 1)
            crop = full[y0:y1, x0:x1]
            done_png = list(out.glob(f"kh_*_{tag}.png"))
            if done_png:     # lượt trước đã cắt (birefnet): dùng lại mặt nạ trong kênh alpha
                rgba = cv2.imread(str(done_png[0]), cv2.IMREAD_UNCHANGED)
                if rgba.shape[:2] == crop.shape[:2]:
                    raw = rgba[..., 3]
                else:
                    done_png = []
            if not done_png and args.model == "grabcut":
                # GrabCut khởi tạo từ nhãn: lõi đa giác (co 6 px) chắc là món, trong đa giác + 14 px có thể
                # là món, vòng ngoài là nền khay
                gm = np.full(crop.shape[:2], cv2.GC_BGD, np.uint8)
                gm[zone[y0:y1, x0:x1] > 0] = cv2.GC_PR_FGD
                inner = cv2.erode(core, np.ones((6 * S + 1,) * 2, np.uint8))[y0:y1, x0:x1]
                gm[inner > 0] = cv2.GC_FGD
                gm[others[y0:y1, x0:x1] > 0] = cv2.GC_BGD
                bgm, fgm = np.zeros((1, 65)), np.zeros((1, 65))
                cv2.grabCut(crop, gm, None, bgm, fgm, 5, cv2.GC_INIT_WITH_MASK)
                raw = np.where((gm == cv2.GC_FGD) | (gm == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
                raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((3 * S + 1,) * 2, np.uint8))
            elif not done_png:
                raw = np.array(remove(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)), session=sess,
                                      only_mask=True, post_process_mask=False))
            fg = (raw > 127) & (zone[y0:y1, x0:x1] > 0) & (others[y0:y1, x0:x1] == 0)
            n, cc, st, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8))
            ids = [i for i in range(1, n) if ((cc == i) & (core[y0:y1, x0:x1] > 0)).sum() > 0.3 * st[i, cv2.CC_STAT_AREA]]
            item = np.isin(cc, ids)
            cover = item.sum() / max(1, (core[y0:y1, x0:x1] > 0).sum())
            # món chạm mép khung vẫn giữ (sổ khác hãng gần như toàn nằm ở mép); bút mảnh hơn đa giác nhãn
            lo = 0.3 if cls == "but_bi" else 0.6
            if not ids or not lo <= cover <= 1.5:
                bad.append({"image": tag, "why": f"phủ {cover:.2f}"})
                continue
            # bỏ món bị che vỡ thành nhiều mảnh (bút dưới món khác) và mặt nạ lem (độ đặc thấp)
            n2, _cc2, st2, _ = cv2.connectedComponentsWithStats(item.astype(np.uint8))
            big = [a for a in st2[1:, cv2.CC_STAT_AREA] if a > 0.05 * item.sum()]
            cnts, _ = cv2.findContours(item.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            hull = cv2.contourArea(cv2.convexHull(np.concatenate(cnts)))
            solid = item.sum() / max(1.0, hull)
            if len(big) > 1 or solid < 0.8:
                bad.append({"image": tag, "why": f"vỡ {len(big)} mảnh, đặc {solid:.2f}"})
                continue
            alpha = np.where(cv2.dilate(item.astype(np.uint8), np.ones((2 * S + 1,) * 2, np.uint8)) > 0,
                             raw, 0).astype(np.uint8)
            fa = np.zeros((FH, FW), np.uint8)
            fa[y0:y1, x0:x1] = alpha
            fo = np.zeros((FH, FW), np.uint8)
            fo[y0:y1, x0:x1] = item
            src_l = sp.ring_l(lab_l, fa, fo, others, 18 * S, 40 * S)
            if src_l is None:
                bad.append({"image": tag, "why": "không đo được nền quanh món"})
                continue
            name = f"kh_{cls}_{tag}.png"
            cv2.imwrite(str(out / name), np.dstack([crop, alpha]))
            meta.append({"file": name, "kind": "foreign", "cls": "vatla", "giong": cls, "product": prod,
                         "image": stem, "layout": man[stem]["layout"], "x0": int(x0), "y0": int(y0),
                         "area": int(item.sum()), "cover": round(float(cover), 3), "src_bg_l": round(src_l, 2)})
            print(f"{name} {prod} phủ {cover:.2f}", flush=True)
    (LIBK / "cutouts.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    (LIBK / "cutouts_rejected.json").write_text(json.dumps(bad, ensure_ascii=False, indent=1), encoding="utf-8")
    by = {}
    for m in meta:
        by[m["product"]] = by.get(m["product"], 0) + 1
    print(f"giữ {len(meta)} {by}, bỏ {len(bad)}")
    sp.contact_sheet(meta, out, LIBK / "cutouts_sheet.jpg")


# ------------------------------------------------------------------------------------------- #
def poly800(mask):
    ys, xs = np.nonzero(mask)
    box = cv2.boxPoints(cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32)))
    return (box / S).round(1).tolist()


def build(sc, refs_pool, kh, kind):
    """Đặt 1-3 món mẫu + các món khác hãng kh (cùng sản phẩm) theo kiểu kind. Trả list món khác hãng đã dán."""
    rng = sc.rng
    like = CLASSES.index(kh[0].meta["giong"])
    placed = []
    if kind == "tren_so":
        so = refs_pool[CLASSES.index("so_tay")]
        if not sp.place_free(sc, rng.choice(so)):
            return []
        small = [k for k in kh if k.size < 0.6 * sc.items[0]["cut"].size]
        if not small:
            return []
        it = sp.place_over(sc, 0, small, inside=True)
        placed += [it] if it else []
    else:
        same = refs_pool[like]
        # sổ mẫu to: ảnh có sổ khác hãng chỉ thêm sổ mẫu ở kiểu "sat"
        skip = CLASSES[like] == "so_tay" and kind != "sat"
        first = sp.place_free(sc, rng.choice(same)) if same and not skip else None
        for _ in range(rng.randint(0, 2)):
            c = rng.choice([c for c in range(len(CLASSES)) if refs_pool[c]])
            sp.place_free(sc, rng.choice(refs_pool[c]))
        for k in rng.sample(kh, min(len(kh), rng.choice([1, 1, 2]))):
            if kind == "sat" and first is not None:
                it = sp.place_touch(sc, [k])
            elif kind == "che":
                if k.thin and rng.random() < 0.5 and sc.items:   # bút khác hãng gác lên món mẫu
                    refs = [i for i, x in enumerate(sc.items) if x["cut"].cls is not None and not x["cut"].tall]
                    it = sp.place_over(sc, rng.choice(refs), [k]) if refs else None
                else:                                           # món mẫu mỏng gác lên món khác hãng
                    it = sp.place_free(sc, k)
                    if it is not None:
                        base = len(sc.items) - 1
                        thin = [c for c in refs_pool["thin"] if c.cls is not None]
                        top = sp.place_over(sc, base, sp.some(thin, rng), lo=0.15, hi=0.45)
                        if top is not None:
                            vis = sc.visible(base)
                            if vis < 0.5:
                                return []
            else:
                it = sp.place_free(sc, k)
            if it is not None:
                placed.append(it)
    return placed


def cmd_compose(args):
    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    ref_meta = json.loads((sp.LIB / "cutouts.json").read_text(encoding="utf-8"))
    excl = sp.read_list("exclude.txt")
    ref_meta = [m for m in ref_meta if m["kind"] == "ref" and m["file"] not in excl]
    refs = [sp.Cutout(m, sp.LIB / "cutouts", thin=m["cls"] in ("but_bi", "so_tay"),
                      platform=m["cls"] == "so_tay") for m in ref_meta]
    pool = {c: [k for k in refs if k.cls == c] for c in range(len(CLASSES))}
    pool["thin"] = [k for k in refs if k.thin]
    kmeta = json.loads((LIBK / "cutouts.json").read_text(encoding="utf-8"))
    kex = set()
    if (LIBK / "exclude.txt").exists():   # loại tay sau khi xem cutouts_sheet.jpg
        kex = {ln.split("#")[0].strip() for ln in (LIBK / "exclude.txt").read_text(encoding="utf-8").splitlines()}
    kmeta = [m for m in kmeta if m["file"] not in kex]
    kh = [sp.Cutout(m, LIBK / "cutouts", thin=m["giong"] == "but_bi", platform=m["giong"] == "so_tay")
          for m in kmeta]
    for k in kh:
        # sổ khác hãng to và hay bị cụt ở mép khung: xoay quanh tâm giữ bán kính thì không bao giờ vừa khay,
        # nên cho đặt tự do quanh giữa khay (camera nhìn gần thẳng xuống ở vùng giữa)
        if k.meta["giong"] == "so_tay" or k.size > 0.45 * FH:
            k.anchor = sp.PC.copy()
    if args.only:
        kh = [k for k in kh if k.meta["product"] in args.only]
    by_prod = {}
    for k in kh:
        by_prod.setdefault((k.meta["product"], k.meta["giong"]), []).append(k)
    groups = sorted(by_prod)
    print("món mẫu:", {CLASSES[c]: len(pool[c]) for c in range(len(CLASSES))},
          "khác hãng:", {f"{p}": len(v) for (p, _g), v in by_prod.items()})
    bgs = [cv2.imread(str(sp.RAW / sp.SRC_SESSION / "full" / b)) for b in sp.BG_IMAGES]
    levels = [im["bg_level"] for im in json.loads((sp.LIB / "candidates.json").read_text(encoding="utf-8"))["images"]
              if im["bg_level"]]
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    (OUT / "labels").mkdir(parents=True, exist_ok=True)
    old = json.loads((OUT / "meta.json").read_text(encoding="utf-8")) if args.append and (OUT / "meta.json").exists() else []
    meta, done, tries = [], 0, 0
    while done < args.n and tries < args.n * 20:
        tries += 1
        prod, giong = groups[tries % len(groups)]         # xoay vòng sản phẩm theo lượt thử, không kẹt ở món khó đặt
        kinds = ["roi", "sat", "che"] + (["tren_so"] if giong != "so_tay" else [])
        kind = rng.choice(kinds)
        d = rng.randint(4, 8) * S
        ang = math.radians(rng.uniform(25, 75))
        sc = sp.Scene(rng.choice(bgs), rng, (d * math.cos(ang), d * math.sin(ang)),
                      rng.choice(levels) * rng.uniform(0.95, 1.05))
        # mỗi ảnh chỉ lấy món khác hãng từ một bố cục gốc để chấm chéo theo bố cục không bị rò
        src_layout = rng.choice(sorted({k.meta["layout"] for k in by_prod[(prod, giong)]}))
        kh_pool = [k for k in by_prod[(prod, giong)] if k.meta["layout"] == src_layout]
        placed = build(sc, pool, kh_pool, kind)
        if not placed:
            continue
        ref_idx = [i for i, it in enumerate(sc.items) if it["cut"].cls is not None]
        if any(sc.visible(i) < sp.MIN_VISIBLE for i in ref_idx):
            continue
        kh_idx = [i for i, it in enumerate(sc.items) if it["cut"].cls is None]
        if any(sc.visible(i) < 0.5 for i in kh_idx):
            continue
        img = sc.finish(rng)
        name = f"KH05_{len(old) + done + 1:05d}"
        cv2.imwrite(str(OUT / "images" / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        lines = []
        for i in ref_idx:
            pts = np.clip(sp.visible_box(sc, i) / [sp.W, sp.H], 0, 1)
            lines.append(f"{sc.items[i]['cut'].cls} " + " ".join(f"{v:.6f}" for v in pts.reshape(-1)))
        (OUT / "labels" / f"{name}.txt").write_text("\n".join(lines))
        meta.append({"image": name, "kind": kind, "product": prod, "giong": giong, "src_layout": src_layout,
                     "khac_hang": [{"file": sc.items[i]["cut"].meta["file"], "src": sc.items[i]["cut"].meta["image"],
                                    "poly": poly800(sc.items[i]["mask"])} for i in kh_idx]})
        if done < 30 and not old:
            dbg = img.copy()
            for e in meta[-1]["khac_hang"]:
                cv2.polylines(dbg, [np.round(np.array(e["poly"])).astype(np.int32)], True, (0, 0, 255), 2)
            for ln in lines:
                v = np.array(ln.split()[1:], float).reshape(4, 2) * [sp.W, sp.H]
                cv2.polylines(dbg, [np.round(v).astype(np.int32)], True, (0, 200, 0), 1)
            cv2.imwrite(str(OUT / f"debug_{name}.jpg"), dbg)
        done += 1
        if done % 50 == 0:
            print(done, flush=True)
    (OUT / "meta.json").write_text(json.dumps(old + meta, ensure_ascii=False, indent=1), encoding="utf-8")
    cnt = {}
    for m in meta:
        cnt[(m["product"], m["kind"])] = cnt.get((m["product"], m["kind"]), 0) + 1
    print(f"{len(meta)} ảnh -> {OUT}", {f"{p}/{k}": v for (p, k), v in sorted(cnt.items())})


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    cu = sub.add_parser("cutout")
    cu.add_argument("--model", default="grabcut", help="grabcut (nhanh) hoặc tên model rembg; birefnet-general đẹp hơn nhưng ~40 s/món trên CPU")
    c = sub.add_parser("compose")
    c.add_argument("--n", type=int, default=600)
    c.add_argument("--seed", type=int, default=15)
    c.add_argument("--only", nargs="*", help="chỉ ghép các sản phẩm này")
    c.add_argument("--append", action="store_true", help="ghi nối vào KH05 đã có")
    a = ap.parse_args()
    {"cutout": cmd_cutout, "compose": cmd_compose}[a.cmd](a)


if __name__ == "__main__":
    main()
