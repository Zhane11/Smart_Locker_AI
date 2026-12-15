"""Chấm phát hiện VẬT LẠ trong khay ngăn 1, kèm các cấu hình so sánh (ablation) cho bài báo.

Chạy đúng mã của app: YOLO bằng onnx_obb.ObbDetector (như TrayCameraService) và phép so ảnh nền
bằng app/services/foreign_object_service.py. Chạy bằng venv của app (có onnxruntime):

    cd training/objects
    PYTHONUTF8=1 ../../venv/Scripts/python.exe eval_vat_la.py ^
        --model ../../app/static/models/tray_obb.onnx --sessions dataset/raw/S05 ^
        --out eval_results/obb_800_B/vat_la_S05.json --draw-dir eval_results/obb_800_B/vat_la_S05

Cấu hình (--configs, mặc định chạy hết):
    M1            chỉ YOLO, không so nền (không bao giờ báo vật lạ)
    M2            chỉ so nền, không dùng hộp YOLO (mọi món đều là "thay đổi")
    M3            YOLO + so nền, KHÔNG bù phơi sáng
    M4            YOLO + so nền có bù phơi sáng bền vững (cấu hình app đang chạy, phương pháp đề xuất)
    M4_no_shadow  M4 bỏ lọc bóng đổ
    M4_no_expand  M4 không phóng/nới hộp YOLO (known_scale 1, known_dilate 0)
    M4_mean_ratio M4 nhưng hệ số phơi sáng = trung bình L / trung bình R trên toàn khung
    M4_hist_match M4 nhưng khớp histogram kênh L thay cho hệ số phơi sáng
    M5            M4 + kiểm kích thước hộp YOLO (nới 10%; M5_tol0, M5_tol20 nới 0% và 20%). Hộp lệch
                  kích thước món mẫu đã đăng ký không được đếm và không che vùng thay đổi. Khoảng kích
                  thước ở app/static/models/tray_sizes.json, sinh bằng do_kich_thuoc_mau.py

Hai mức chấm:
1. Mức LƯỢT KIỂM KÊ (luôn có): đúng/sai lấy từ manifest.csv. Ảnh "có vật lạ" là ảnh có thẻ
   vatla=<tên1+tên2>; tên tra trong firmware/tray_cam/vat_la.json để biết cùng loại / khác loại /
   vật nhỏ. Báo động = có ít nhất một vùng lạ. Tính precision, recall, F1, tỉ lệ báo oan
   (trên ảnh không có vật lạ), kèm khoảng tin cậy Wilson 95%. "Lượt đúng hoàn toàn" = đếm đúng
   cả 5 lớp VÀ báo động đúng (có vật lạ thì báo, không có thì im).
2. Mức TỪNG VẬT (khi có --labels): file nhãn YOLO-OBB của phiên, ngoài 5 lớp có thêm class 5
   vat_la_khac_loai và 6 vat_la_cung_loai (xem classes.py). Một vật lạ được tính là phát hiện
   khi vùng báo động phủ ít nhất --min-cover diện tích của nó. Một vùng báo động là ĐÚNG nếu ít
   nhất --min-cover diện tích vùng nằm trên vật lạ; nằm trên món mẫu mà YOLO bỏ sót thì tính
   riêng ("món sót"); còn lại là báo oan.

Ảnh nền: mặc định lấy ảnh A01 (khay trống) chụp SỚM NHẤT của mỗi ngày quay trong phiên; ảnh đó
không được chấm.
Nhóm R (thử độ bền) chấm riêng, không gộp vào số chính.

Mọi tham số của phép so nền lấy từ code app; chỉ chỉnh chúng trên phiên phát triển (S03, S04,
S06), khoá lại, rồi mới chấm S05 đúng một lần.
"""
import argparse
import csv
import importlib.util
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from classes import CLASSES, FOREIGN_IDS, FOREIGN_LABELS
from onnx_obb import ObbDetector

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CATALOG = ROOT / "firmware" / "tray_cam" / "vat_la.json"


def load_fo_module():
    """Nạp thẳng file service (chỉ cần cv2, numpy), không kéo theo Flask của app."""
    path = ROOT / "app" / "services" / "foreign_object_service.py"
    spec = importlib.util.spec_from_file_location("foreign_object_service", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FO = load_fo_module()


def load_size_module():
    path = ROOT / "app" / "services" / "item_size_check.py"
    spec = importlib.util.spec_from_file_location("item_size_check", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SIZE = load_size_module()
SIZES_PATH = ROOT / "app" / "static" / "models" / "tray_sizes.json"
SIZES = SIZE.load_sizes(SIZES_PATH) if SIZES_PATH.exists() else {}
W, H = FO.ForeignObjectDetector.FRAME_SIZE

CONFIGS = {
    "M1": None,
    "M2": {"use_yolo": False},
    "M3": {"exposure": "none"},
    "M4": {},
    "M4_no_shadow": {"shadow": False},
    "M4_no_expand": {"known_scale": 1.0, "known_dilate": 0},
    "M4_mean_ratio": {"exposure": "mean_ratio"},
    "M4_hist_match": {"exposure": "hist_match"},
    # M4 + kiểm kích thước hộp YOLO so với món mẫu đã đăng ký (app/services/item_size_check.py):
    # hộp lệch kích thước không được đếm và không được che vùng thay đổi
    "M5": {"size_tol": 0.10},
    "M5_tol0": {"size_tol": 0.0},
    "M5_tol20": {"size_tol": 0.20},
}
SIZE_KEYS = ("use_yolo", "size_tol")


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def ratio(k, n):
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "ci95": wilson(k, n)}


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": round(p, 4) if p is not None else None,
            "recall": round(r, 4) if r is not None else None,
            "f1": round(f, 4) if f is not None else None,
            "precision_ci95": wilson(tp, tp + fp), "recall_ci95": wilson(tp, tp + fn)}


# ---------------------------------------------------------------------------------------------- #
# Dữ liệu

def load_catalog():
    return json.loads(CATALOG.read_text(encoding="utf-8"))["items"]


def parse_tags(text):
    return dict(t.split("=", 1) for t in (text or "").split(";") if "=" in t)


def load_rows(sessions, mode, catalog):
    rows, unknown = [], set()
    for s in sessions:
        s = Path(s)
        with open(s / "manifest.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if mode != "all" and r["mode"] != mode:
                    continue
                r["session"] = s.name
                r["path"] = s / r["image"]
                r["group"] = r.get("group") or r["scenario"][:1]
                r["tags_d"] = parse_tags(r.get("tags"))
                r["truth"] = tuple(int(r[c] or 0) for c in CLASSES)
                names = [v for v in r["tags_d"].get("vatla", "").split("+") if v]
                kinds = []
                for v in names:
                    item = catalog.get(v)
                    if item is None:
                        unknown.add(v)
                        kinds.append(("chua_phan_loai", "", False, False))
                    else:
                        kinds.append((item["loai"], item.get("giong", ""), bool(item.get("nho")),
                                      bool(item.get("moi"))))
                r["foreign_names"] = names
                r["foreign_kinds"] = kinds
                r["has_foreign"] = bool(names)
                # Ảnh chỉ có vật nhỏ hơn ngưỡng diện tích: tách riêng vì phương pháp không nhắm tới
                r["only_small"] = bool(names) and all(k[2] for k in kinds)
                rows.append(r)
    return rows, sorted(unknown)


def day_key(r):
    """(phiên, ngày quay): một phiên quay nhiều ngày thì mỗi ngày dùng ảnh nền của ngày đó, như
    khi vận hành thật người quản trị chụp lại nền mỗi lần đổi đèn hoặc dời camera."""
    t = float(r.get("unix_time") or 0)
    return (r["session"], time.strftime("%Y-%m-%d", time.localtime(t)) if t else "?")


def pick_references(rows, override):
    """Mỗi (phiên, ngày): ảnh A01 chụp sớm nhất trong ngày làm ảnh nền; ngày không có A01 thì lấy A01
    sớm nhất của phiên."""
    refs = {}
    for key in {day_key(r) for r in rows}:
        if override:
            refs[key] = Path(override)
            continue
        session = [r for r in rows if r["session"] == key[0] and r["scenario"] == "A01"]
        same_day = [r for r in session if day_key(r) == key]
        pool = same_day or session
        if not pool:
            raise SystemExit(f"Phiên {key[0]} không có ảnh A01 (khay trống) để làm nền; truyền --reference.")
        refs[key] = min(pool, key=lambda r: float(r.get("unix_time") or 0))["path"]
    return refs


def read_frame(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"Không đọc được ảnh {path}")
    if (img.shape[1], img.shape[0]) != (W, H):
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    return img


def read_label_polys(path):
    """Trả (known_polys, foreign_polys[(kind, poly)]) theo toạ độ ảnh 800×600."""
    known, foreign = [], []
    if not path.exists():
        return None
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 9:
            continue
        cls = int(float(parts[0]))
        poly = (np.array([float(v) for v in parts[1:]]).reshape(4, 2) * (W, H)).astype(np.float32)
        if cls in FOREIGN_IDS:
            foreign.append((FOREIGN_LABELS[cls - len(CLASSES)], poly))
        elif 0 <= cls < len(CLASSES):
            known.append(poly)
    return known, foreign


def poly_mask(poly):
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
    return m


# ---------------------------------------------------------------------------------------------- #
# Chấm

def run(rows, refs, yolo, conf, labels_dir, min_cover, min_area, configs):
    frames = {}
    dets = {}
    t_yolo = []
    for r in rows:
        img = read_frame(r["path"])
        frames[r["image"]] = img
        t0 = time.perf_counter()
        dets[r["image"]] = yolo.detect(img, conf=conf)
        t_yolo.append(time.perf_counter() - t0)

    out = {}
    for name in configs:
        cfg = CONFIGS[name]
        detectors = {}
        if cfg is not None:
            kw = {k: v for k, v in cfg.items() if k not in SIZE_KEYS}
            detectors = {k: FO.ForeignObjectDetector(read_frame(p), **kw) for k, p in refs.items()}
        per, t_fo = [], []
        for r in rows:
            d = dets[r["image"]]
            size_rejected = []
            if cfg is not None and cfg.get("size_tol") is not None:
                d, size_rejected = SIZE.check(d, SIZES, tol=cfg["size_tol"])
            got = tuple(sum(1 for x in d if x["cls"] == i) for i in range(len(CLASSES)))
            res = {"status": "off", "foreign": [], "mask": None}
            if cfg is not None:
                known = d if cfg.get("use_yolo", True) else ()
                t0 = time.perf_counter()
                res = detectors[day_key(r)].find(frames[r["image"]], known, min_area=min_area,
                                                   return_mask=True)
                t_fo.append(time.perf_counter() - t0)
            item = {"image": r["image"], "session": r["session"], "group": r["group"],
                    "scenario": r["scenario"], "door1_open": r.get("door1_open"),
                    "truth": r["truth"], "got": got, "count_ok": got == r["truth"],
                    "status": res["status"], "alarm": bool(res["foreign"]),
                    "size_rejected": [f"{x['name']} {x['size_reason']}" for x in size_rejected],
                    "regions": [{k: v for k, v in f.items()} for f in res["foreign"]],
                    "gain": res.get("gain"),
                    "has_foreign": r["has_foreign"], "only_small": r["only_small"],
                    "foreign_names": r["foreign_names"],
                    "foreign_kinds": [k[0] for k in r["foreign_kinds"]],
                    "foreign_like": [k[1] for k in r["foreign_kinds"]],
                    "foreign_new": any(k[3] for k in r["foreign_kinds"])}
            if labels_dir is not None and res.get("mask") is not None:
                item["objects"] = object_level(Path(labels_dir) / (Path(r["image"]).stem + ".txt"),
                                               res["mask"], min_cover)
            per.append(item)
        out[name] = {"images": per,
                     "ms_foreign_mean": round(1000 * float(np.mean(t_fo)), 1) if t_fo else None}
    return out, frames, dets, round(1000 * float(np.mean(t_yolo)), 1)


def object_level(label_path, pred_mask, min_cover):
    lab = read_label_polys(label_path)
    if lab is None:
        return None
    known, foreign = lab
    pred_any = pred_mask > 0
    gt_foreign = np.zeros((H, W), bool)
    gt_known = np.zeros((H, W), bool)
    objs = []
    for kind, poly in foreign:
        m = poly_mask(poly).astype(bool)
        gt_foreign |= m
        area = int(m.sum())
        cover = float((m & pred_any).sum() / area) if area else 0.0
        objs.append({"kind": kind, "area": area, "cover": round(cover, 3), "found": cover >= min_cover})
    for poly in known:
        gt_known |= poly_mask(poly).astype(bool)
    regions = []
    for rid in range(1, int(pred_mask.max()) + 1):
        m = pred_mask == rid
        area = int(m.sum())
        on_foreign = float((m & gt_foreign).sum() / area)
        on_known = float((m & gt_known).sum() / area)
        verdict = ("dung" if on_foreign >= min_cover
                   else "mon_sot" if on_known >= min_cover else "bao_oan")
        regions.append({"area": area, "on_foreign": round(on_foreign, 3),
                        "on_known": round(on_known, 3), "verdict": verdict})
    return {"foreign": objs, "regions": regions}


def summarize(per):
    """Tổng hợp một cấu hình trên một tập ảnh."""
    n = len(per)
    pos = [x for x in per if x["has_foreign"] and not x["only_small"]]
    neg = [x for x in per if not x["has_foreign"]]
    tp = sum(x["alarm"] for x in pos)
    fn = len(pos) - tp
    fp = sum(x["alarm"] for x in neg)
    s = {"images": n,
         "reference_mismatch": sum(x["status"] == "reference_mismatch" for x in per),
         "size_rejected_boxes": sum(len(x.get("size_rejected") or []) for x in per),
         "count_exact": ratio(sum(x["count_ok"] for x in per), n),
         "image_level": prf(tp, fp, fn),
         "false_alarm_rate": ratio(fp, len(neg)),
         "only_small_alarm": ratio(sum(x["alarm"] for x in per if x["only_small"]),
                                   sum(x["only_small"] for x in per))}
    # Lượt đúng hoàn toàn: đếm đúng và báo động đúng (ảnh chỉ có vật nhỏ không tính)
    full = [x for x in per if not x["only_small"]]
    s["inventory_correct"] = ratio(sum(x["count_ok"] and x["alarm"] == x["has_foreign"] for x in full),
                                   len(full))
    # Recall theo loại vật lạ: ảnh mà mọi vật lạ cùng một loại
    by_kind = defaultdict(list)
    for x in pos:
        kinds = set(x["foreign_kinds"])
        by_kind[kinds.pop() if len(kinds) == 1 else "tron"].append(x["alarm"])
    s["recall_by_kind"] = {k: ratio(sum(v), len(v)) for k, v in sorted(by_kind.items())}
    # Ảnh có ít nhất một vật lạ mới (chưa từng quay) so với ảnh chỉ có vật lạ đã gặp ở phiên cũ
    s["recall_by_new"] = {k: ratio(sum(x["alarm"] for x in pos if x.get("foreign_new") == v),
                                   sum(x.get("foreign_new") == v for x in pos))
                          for k, v in (("co_vat_moi", True), ("chi_vat_cu", False))}
    by_like = defaultdict(list)
    for x in pos:
        for like in set(x["foreign_like"]) or {""}:
            by_like[like or "khong_giong"].append(x["alarm"])
    s["recall_by_like_class"] = {k: ratio(sum(v), len(v)) for k, v in sorted(by_like.items())}
    by_sc = defaultdict(list)
    for x in per:
        by_sc[x["scenario"]].append(x)
    s["by_scenario"] = {k: {"n": len(v), "alarm": sum(x["alarm"] for x in v),
                            "has_foreign": sum(x["has_foreign"] for x in v),
                            "count_ok": sum(x["count_ok"] for x in v)} for k, v in sorted(by_sc.items())}
    by_door = defaultdict(list)
    for x in neg:
        by_door[f"cua_mo={x['door1_open']}"].append(x["alarm"])
    s["false_alarm_by_door"] = {k: ratio(sum(v), len(v)) for k, v in sorted(by_door.items())}

    objs = [x["objects"] for x in per if x.get("objects")]
    if objs:
        fo = [o for x in objs for o in x["foreign"]]
        rg = [g for x in objs for g in x["regions"]]
        found = sum(o["found"] for o in fo)
        right = sum(g["verdict"] == "dung" for g in rg)
        missed_known = sum(g["verdict"] == "mon_sot" for g in rg)
        wrong = sum(g["verdict"] == "bao_oan" for g in rg)
        def pr(good_regions):
            # Precision tính trên vùng báo động, recall tính trên vật lạ đã gán nhãn
            p = good_regions / len(rg) if rg else None
            r = found / len(fo) if fo else None
            f = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
            return {"regions": len(rg), "good_regions": good_regions, "objects": len(fo), "found": found,
                    "precision": None if p is None else round(p, 4),
                    "recall": None if r is None else round(r, 4), "f1": None if f is None else round(f, 4),
                    "precision_ci95": wilson(good_regions, len(rg)), "recall_ci95": wilson(found, len(fo))}

        s["object_level"] = {
            "labelled_images": len(objs),
            "strict": pr(right),                   # vùng trên món mẫu YOLO bỏ sót tính là sai
            "lenient": pr(right + missed_known),   # ... tính là đúng (người vẫn phải xem lại)
            "regions_wrong": wrong,
            "regions_on_missed_known": missed_known,
            "recall_by_kind": {k: ratio(sum(o["found"] for o in fo if o["kind"] == k),
                                        sum(o["kind"] == k for o in fo))
                               for k in FOREIGN_LABELS},
            "recall_by_size": {name: ratio(sum(o["found"] for o in fo if lo <= o["area"] < hi),
                                           sum(lo <= o["area"] < hi for o in fo))
                               for name, lo, hi in (("<5000px", 0, 5000), ("5000-15000px", 5000, 15000),
                                                    (">=15000px", 15000, 10 ** 9))},
        }
    return s


def draw(img, dets, item, path):
    out = img.copy()
    for d in dets:
        cv2.polylines(out, [np.round(d["poly"]).astype(np.int32)], True, (0, 200, 0), 2)
    for f in item["regions"]:
        x, y, w, h = f["bbox"]
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 0, 255), 2)
    head = (f"{item['scenario']} dem={'dung' if item['count_ok'] else 'sai'} "
            f"vatla_that={'+'.join(item['foreign_names']) or 'khong'} bao={len(item['regions'])}")
    cv2.rectangle(out, (0, 0), (W, 24), (0, 0, 0), -1)
    cv2.putText(out, head[:110], (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="file .onnx của YOLO (giống app)")
    ap.add_argument("--sessions", nargs="+", required=True)
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--mode", default="photo", choices=["photo", "video", "all"])
    ap.add_argument("--reference", default=None, help="ảnh khay trống dùng chung (mặc định: A01 sớm nhất mỗi phiên)")
    ap.add_argument("--labels", default=None, help="thư mục nhãn YOLO-OBB có class vật lạ 5, 6 (chấm mức từng vật)")
    ap.add_argument("--min-cover", type=float, default=0.3)
    ap.add_argument("--min-area", type=int, default=None, help="mặc định MIN_AREA của app")
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--robust-groups", nargs="*", default=["R"], help="nhóm chấm riêng, không gộp vào số chính")
    ap.add_argument("--out", default=None)
    ap.add_argument("--draw-dir", default=None, help="lưu ảnh M4 bị sai (đếm sai hoặc báo động sai)")
    args = ap.parse_args()

    catalog = load_catalog()
    rows, unknown = load_rows(args.sessions, args.mode, catalog)
    if unknown:
        print("CẢNH BÁO: tên vật lạ chưa có trong vat_la.json:", ", ".join(unknown))
    refs = pick_references(rows, args.reference)
    ref_paths = {str(p) for p in refs.values()}
    rows = [r for r in rows if str(r["path"]) not in ref_paths]
    yolo = ObbDetector(args.model, conf=args.conf)
    min_area = args.min_area or FO.ForeignObjectDetector.MIN_AREA

    results, frames, dets, ms_yolo = run(rows, refs, yolo, args.conf, args.labels, args.min_cover,
                                         min_area, args.configs)
    report = {"model": args.model, "conf": args.conf, "sessions": args.sessions,
              "references": {f"{k[0]} {k[1]}": str(v) for k, v in refs.items()}, "min_area": min_area,
              "min_cover": args.min_cover, "unknown_foreign_names": unknown,
              "ms_yolo_mean_this_machine": ms_yolo, "configs": {}}
    robust = set(args.robust_groups or [])
    print(f"{'cấu hình':15}{'ảnh':>5}{'đếm đúng':>10}{'P':>7}{'R':>7}{'F1':>7}{'báo oan':>9}"
          f"{'lượt đúng':>11}{'nền lệch':>9}")
    for name, res in results.items():
        main_imgs = [x for x in res["images"] if x["group"] not in robust]
        rob_imgs = [x for x in res["images"] if x["group"] in robust]
        s = summarize(main_imgs)
        report["configs"][name] = {"main": s, "robust": summarize(rob_imgs) if rob_imgs else None,
                                   "ms_foreign_mean_this_machine": res["ms_foreign_mean"],
                                   "images": res["images"]}
        il = s["image_level"]
        f = lambda v: "-" if v is None else f"{v:.3f}"
        print(f"{name:15}{s['images']:5d}{f(s['count_exact']['rate']):>10}{f(il['precision']):>7}"
              f"{f(il['recall']):>7}{f(il['f1']):>7}{f(s['false_alarm_rate']['rate']):>9}"
              f"{f(s['inventory_correct']['rate']):>11}{s['reference_mismatch']:>9}")
    print(f"YOLO trung bình {ms_yolo} ms/ảnh trên máy này (đo trên Pi riêng).")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str),
                                  encoding="utf-8")
        print("Đã ghi", args.out)
    if args.draw_dir and "M4" in results:
        d = Path(args.draw_dir)
        d.mkdir(parents=True, exist_ok=True)
        n = 0
        for item in results["M4"]["images"]:
            if not item["count_ok"] or item["alarm"] != item["has_foreign"]:
                draw(frames[item["image"]], dets[item["image"]], item, d / item["image"])
                n += 1
        print(f"Đã lưu {n} ảnh sai của M4 vào {d}")


if __name__ == "__main__":
    main()
