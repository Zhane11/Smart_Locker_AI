"""Kết quả phát hiện vật lạ theo vị trí trong khay (S05), dùng cho bài báo.

    cd training/objects
    PYTHONUTF8=1 ./venv_train/Scripts/python.exe eval_vitri_S05.py

Không chạy lại mô hình: đọc kết quả từng vật đã lưu (vat_la_S05_tungvat*.json) và ghép với toạ độ
nhãn vật lạ (labels_eval/S05). Hai cách chia, cả hai tính từ tâm hộp nhãn trên ảnh 800x600:
  - vùng theo khoảng cách tới mép khung: viền (tâm cách mép < 20% kích thước khung), giữa (20-30%), tâm (>= 30%);
  - quan hệ với món đã đăng ký: tách riêng, hoặc sát/đè (hộp nhãn nằm trong 15 px cạnh một món mẫu).
Nhãn món mẫu (lớp 0-4) cùng file nhãn. Bỏ nhóm R. Khoảng tin cậy Wilson 95%.
"""
import json
import math
from pathlib import Path

import cv2
import numpy as np

import eval_vat_la as ev

HERE = Path(__file__).resolve().parent
LABELS = HERE / "dataset/labels_eval/S05"
W, H = ev.W, ev.H
BORDER, MIDDLE = 0.20, 0.30
NEAR_PX = 15


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0, c - h), 4), round(min(1, c + h), 4)]


def zone(poly):
    cx, cy = poly[:, 0].mean() / W, poly[:, 1].mean() / H
    d = min(cx, 1 - cx, cy, 1 - cy)
    return "border" if d < BORDER else "middle" if d < MIDDLE else "centre", d


def relation(poly, known):
    m = ev.poly_mask(poly)
    near = np.zeros((H, W), np.uint8)
    for k in known:
        near |= ev.poly_mask(k)
    near = cv2.dilate(near, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * NEAR_PX + 1, 2 * NEAR_PX + 1)))
    return "adjacent" if (m & near).any() else "isolated"


def collect(cfg_images):
    rows = []
    for im in cfg_images:
        if im["group"] == "R" or not im.get("objects"):
            continue
        lab = ev.read_label_polys(LABELS / (Path(im["image"]).stem + ".txt"))
        if lab is None:
            continue
        known, foreign = lab
        objs = im["objects"]["foreign"]
        assert len(objs) == len(foreign), im["image"]
        for o, (kind, poly) in zip(objs, foreign):
            z, d = zone(poly)
            rows.append({"image": im["image"], "kind": o["kind"], "zone": z, "dist": round(float(d), 3),
                         "relation": relation(poly, known), "area": o["area"], "found": bool(o["found"])})
    return rows


def table(rows, key):
    out = {}
    for v in sorted({r[key] for r in rows}):
        sub = [r for r in rows if r[key] == v]
        k = sum(r["found"] for r in sub)
        out[v] = {"found": k, "n": len(sub), "rate": round(k / len(sub), 4), "ci95": wilson(k, len(sub))}
    return out


def main():
    o = json.load(open(HERE / "eval_results/obb_800_B/vat_la_S05_tungvat.json", encoding="utf-8"))["configs"]
    h = json.load(open(HERE / "eval_results/hbb_800_B/vat_la_S05_tungvat_conf0.3.json", encoding="utf-8"))["configs"]
    res = {"note": __doc__, "border_frac": BORDER, "middle_frac": MIDDLE, "near_px": NEAR_PX}
    for name, cfg in (("M4", o["M4"]), ("HBB_M4", h["M4"]), ("M2", o["M2"])):
        rows = collect(cfg["images"])
        res[name] = {"objects": len(rows), "by_zone": table(rows, "zone"), "by_relation": table(rows, "relation"),
                     "by_zone_kind": {z: table([r for r in rows if r["zone"] == z], "kind") for z in ("border", "middle", "centre")},
                     "by_relation_kind": {z: table([r for r in rows if r["relation"] == z], "kind") for z in ("isolated", "adjacent")}}
        if name == "M4":
            res["rows"] = rows
    out = HERE / "eval_results/obb_800_B/vat_la_S05_vitri.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for name in ("M4", "HBB_M4", "M2"):
        print(name, res[name]["objects"])
        for k in ("by_zone", "by_relation"):
            print("  ", k, {a: (b["found"], b["n"]) for a, b in res[name][k].items()})
        print("   zone x kind", {z: {a: (b["found"], b["n"]) for a, b in t.items()} for z, t in res[name]["by_zone_kind"].items()})
        print("   rel x kind", {z: {a: (b["found"], b["n"]) for a, b in t.items()} for z, t in res[name]["by_relation_kind"].items()})


if __name__ == "__main__":
    main()
