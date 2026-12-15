"""Phân tích bổ sung cho bài báo (chạy bằng venv_train, có onnxruntime):

    cd training/objects
    PYTHONUTF8=1 ./venv_train/Scripts/python.exe eval_baibao_bosung.py

1. Mốc so sánh kinh điển cho bước tìm thay đổi, giữ nguyên phần che hộp OBB của M4:
   B-MOG2: mô hình nền hỗn hợp Gauss (OpenCV MOG2, Zivkovic 2004) học từ ảnh khay trống;
   B-SSIM: vùng có SSIM cục bộ (ảnh xám) thấp hơn ngưỡng.
   Ngưỡng của hai mốc chọn trên tập phát triển S04+S06 (F1 mức lượt kiểm), rồi mới chấm S05 một lần,
   giống cách M4 được chốt.
2. Kiểm định McNemar (nhị thức chính xác, hai phía) giữa các cấu hình trên cùng ảnh/vật.
3. Độ nhạy của M4 theo từng ngưỡng (đổi một ngưỡng, giữ các ngưỡng khác) trên S05. Chỉ để xem kết
   quả có phụ thuộc vào một giá trị chọn khéo hay không; KHÔNG dùng để chọn lại ngưỡng.
"""
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

import eval_vat_la as ev
from onnx_obb import ObbDetector

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FO = ev.FO
BASE = FO.ForeignObjectDetector
OUT = HERE / "eval_results" / "obb_800_B" / "baibao_bosung_S05.json"
DEV = [HERE / "dataset/raw/S04", HERE / "dataset/raw/S06"]
TEST = [HERE / "dataset/raw/S05"]
LABELS = HERE / "dataset/labels_eval/S05"
MODEL = ROOT / "app/static/models/tray_obb.onnx"


class Mog2Detector(BASE):
    VAR_THRESHOLD = 32

    def __init__(self, reference_bgr, **kw):
        super().__init__(reference_bgr, **kw)
        self.mog = cv2.createBackgroundSubtractorMOG2(history=50, varThreshold=self.VAR_THRESHOLD,
                                                      detectShadows=True)
        ref = cv2.GaussianBlur(self.reference, (0, 0), 3)
        for _ in range(50):
            self.mog.apply(ref, learningRate=-1)

    def _analyse(self, frame_bgr):
        frame = cv2.GaussianBlur(self._prepare(frame_bgr), (0, 0), 3)
        fg = self.mog.apply(frame, learningRate=0)
        changed = (fg == 255).astype(np.uint8)
        changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        changed = cv2.morphologyEx(changed, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        shadow = (fg == 127).astype(np.uint8)
        return {"changed": changed, "shadow": shadow, "gain": 1.0, "inlier_fraction": 1.0}


class SsimDetector(BASE):
    SSIM_THRESHOLD = 0.5

    def __init__(self, reference_bgr, **kw):
        super().__init__(reference_bgr, **kw)
        self.ref_g = cv2.cvtColor(cv2.GaussianBlur(self.reference, (0, 0), 1.5), cv2.COLOR_BGR2GRAY).astype(np.float32)

    @staticmethod
    def ssim_map(a, b, sigma=3.0):
        c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
        g = lambda x: cv2.GaussianBlur(x, (0, 0), sigma)
        mu_a, mu_b = g(a), g(b)
        va, vb, cov = g(a * a) - mu_a ** 2, g(b * b) - mu_b ** 2, g(a * b) - mu_a * mu_b
        return ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))

    def _analyse(self, frame_bgr):
        cur = cv2.cvtColor(cv2.GaussianBlur(self._prepare(frame_bgr), (0, 0), 1.5), cv2.COLOR_BGR2GRAY).astype(np.float32)
        changed = (self.ssim_map(cur, self.ref_g) < self.SSIM_THRESHOLD).astype(np.uint8)
        changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        changed = cv2.morphologyEx(changed, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        return {"changed": changed, "shadow": np.zeros_like(changed), "gain": 1.0, "inlier_fraction": 1.0}


def variant(cls, **attrs):
    return type(cls.__name__ + "_v", (cls,), attrs)


def prepare(sessions):
    catalog = ev.load_catalog()
    rows, _ = ev.load_rows(sessions, "photo", catalog)
    refs = ev.pick_references(rows, None)
    ref_paths = {str(p) for p in refs.values()}
    rows = [r for r in rows if str(r["path"]) not in ref_paths]
    return rows, refs


def detect_all(rows, yolo):
    frames, dets = {}, {}
    for r in rows:
        key = (r["session"], r["image"])
        frames[key] = ev.read_frame(r["path"])
        dets[key] = yolo.detect(frames[key], conf=0.5)
    return frames, dets


def score(cls, rows, refs, frames, dets, labels=None, use_yolo=True, min_area=None):
    det_by_day = {k: cls(ev.read_frame(p)) for k, p in refs.items()}
    per = []
    for r in rows:
        key = (r["session"], r["image"])
        d = dets[key]
        got = tuple(sum(1 for x in d if x["cls"] == i) for i in range(len(ev.CLASSES)))
        res = det_by_day[ev.day_key(r)].find(frames[key], d if use_yolo else (), min_area=min_area,
                                             return_mask=True)
        item = {"image": r["image"], "group": r["group"], "scenario": r["scenario"],
                "door1_open": r.get("door1_open"), "count_ok": got == r["truth"], "status": res["status"],
                "alarm": bool(res["foreign"]), "has_foreign": r["has_foreign"], "only_small": r["only_small"],
                "foreign_kinds": [k[0] for k in r["foreign_kinds"]],
                "foreign_like": [k[1] for k in r["foreign_kinds"]],
                "foreign_new": any(k[3] for k in r["foreign_kinds"])}
        if labels is not None:
            item["objects"] = ev.object_level(Path(labels) / (Path(r["image"]).stem + ".txt"), res["mask"], 0.3)
        per.append(item)
    main = [x for x in per if x["group"] != "R"]
    return ev.summarize(main), main


def brief(s):
    il, ol = s["image_level"], (s.get("object_level") or {}).get("strict", {})
    out = {"P": il["precision"], "R": il["recall"], "F1": il["f1"], "false_alarm": s["false_alarm_rate"],
           "reference_mismatch": s["reference_mismatch"], "fully_correct": s["inventory_correct"]}
    if ol:
        out.update({"obj_regions": ol["regions"], "obj_good": ol["good_regions"], "obj_found": ol["found"],
                    "obj_P": ol["precision"], "obj_R": ol["recall"], "obj_F1": ol["f1"],
                    "obj_recall_by_kind": s["object_level"]["recall_by_kind"]})
    return out


def mcnemar(a, b):
    """a, b: list bool (đúng/sai) trên cùng mẫu. Trả b01 (a đúng, b sai), b10, p hai phía (nhị thức)."""
    n01 = sum(1 for x, y in zip(a, b) if x and not y)
    n10 = sum(1 for x, y in zip(a, b) if y and not x)
    n = n01 + n10
    if n == 0:
        return {"a_only": 0, "b_only": 0, "p": 1.0}
    k = min(n01, n10)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"a_only": n01, "b_only": n10, "p": round(p, 4)}


def main():
    yolo = ObbDetector(str(MODEL))
    t0 = time.time()
    report = {"note": __doc__}

    # 1. Chọn ngưỡng mốc kinh điển trên tập phát triển
    drows, drefs = prepare(DEV)
    dframes, ddets = detect_all(drows, yolo)
    dev = {"mog2": {}, "ssim": {}}
    for v in (8, 16, 32, 64, 128):
        s, _ = score(variant(Mog2Detector, VAR_THRESHOLD=v), drows, drefs, dframes, ddets)
        dev["mog2"][v] = s["image_level"]["f1"] or 0.0
    for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        s, _ = score(variant(SsimDetector, SSIM_THRESHOLD=t), drows, drefs, dframes, ddets)
        dev["ssim"][t] = s["image_level"]["f1"] or 0.0
    s, _ = score(BASE, drows, drefs, dframes, ddets)
    dev["M4"] = s["image_level"]["f1"]
    best_v = max(dev["mog2"], key=lambda k: dev["mog2"][k])
    best_t = max(dev["ssim"], key=lambda k: dev["ssim"][k])
    report["dev_selection"] = {"sessions": [p.name for p in DEV], "images": len(drows), "f1": dev,
                               "mog2_var_threshold": best_v, "ssim_threshold": best_t}
    print("dev", report["dev_selection"])

    # 2. Chấm S05
    rows, refs = prepare(TEST)
    frames, dets = detect_all(rows, yolo)
    hbb = ObbDetector(str(HERE / "export/tray_hbb_B.onnx"))
    hdets = {}
    for r in rows:
        key = (r["session"], r["image"])
        hdets[key] = hbb.detect(frames[key], conf=0.3)
    runs = {}
    for name, cls, kw in (("M4", BASE, {}), ("B_MOG2", variant(Mog2Detector, VAR_THRESHOLD=best_v), {}),
                          ("B_SSIM", variant(SsimDetector, SSIM_THRESHOLD=best_t), {}),
                          ("M3", variant(BASE, __init__=lambda self, ref: BASE.__init__(self, ref, exposure="none")), {}),
                          ("M2", BASE, {"use_yolo": False})):
        runs[name] = score(cls, rows, refs, frames, dets, labels=LABELS, **kw)
    runs["HBB_M4"] = score(BASE, rows, refs, frames, hdets, labels=LABELS)
    report["test"] = {k: brief(v[0]) for k, v in runs.items()}
    for k, v in report["test"].items():
        print(k, {x: v[x] for x in ("P", "R", "F1", "obj_F1", "reference_mismatch")})

    # 3. McNemar
    def alarm_ok(per):
        return [x["alarm"] == x["has_foreign"] for x in per]

    def found(per):
        return [o["found"] for x in per if x.get("objects") for o in x["objects"]["foreign"]]

    m4 = runs["M4"][1]
    tests = {}
    for other in ("HBB_M4", "M3", "M2", "B_MOG2", "B_SSIM"):
        o = runs[other][1]
        tests[f"M4_vs_{other}"] = {"alarm_correct": mcnemar(alarm_ok(m4), alarm_ok(o)),
                                   "object_found": mcnemar(found(m4), found(o))}
    # đếm đúng OBB vs HBB trên đủ 179 ảnh (lấy từ manifest eval đã lưu)
    obb_cnt = json.load(open(HERE / "eval_results/obb_800_B/manifest_S05.json", encoding="utf-8"))
    hbb_cnt = json.load(open(HERE / "eval_results/hbb_800_B/manifest_S05.json", encoding="utf-8"))
    wrong_o = {w["image"] for e in obb_cnt["by_conf"] if abs(e["conf"] - 0.5) < 1e-6 for w in e["wrong"]}
    wrong_h = {w["image"] for e in hbb_cnt["by_conf"] if abs(e["conf"] - 0.3) < 1e-6 for w in e["wrong"]}
    imgs = sorted(p.name for p in (HERE / "dataset/raw/S05").glob("S05_*.jpg"))
    tests["OBB_vs_HBB_exact_count_179"] = mcnemar([i not in wrong_o for i in imgs], [i not in wrong_h for i in imgs])
    report["mcnemar"] = tests
    print("mcnemar", json.dumps(tests))

    # 4. Độ nhạy
    sens = {}
    for attr, vals in (("L_THRESHOLD", (20, 25, 30, 35, 40)), ("CHROMA_THRESHOLD", (10, 13, 16, 20, 24)),
                       ("INLIER_TOL", (6, 9, 12, 16, 20)), ("KNOWN_SCALE", (1.0, 1.04, 1.08, 1.12, 1.16))):
        sens[attr] = {}
        for v in vals:
            s, _ = score(variant(BASE, **{attr: v}), rows, refs, frames, dets, labels=LABELS)
            sens[attr][str(v)] = brief(s)
    sens["MIN_AREA"] = {}
    for v in (2500, 3500, 5000, 7000, 10000):
        s, _ = score(BASE, rows, refs, frames, dets, labels=LABELS, min_area=v)
        sens["MIN_AREA"][str(v)] = brief(s)
    report["sensitivity"] = sens
    for a, d in sens.items():
        print(a, {k: (v["F1"], v["false_alarm"]["k"], v["obj_F1"]) for k, v in d.items()})
    report["seconds"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("Đã ghi", OUT)


if __name__ == "__main__":
    main()
