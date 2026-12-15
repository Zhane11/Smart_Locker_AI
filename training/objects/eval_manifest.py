"""Đo độ đúng khi ĐẾM trên các phiên quay bằng firmware/tray_cam/record_dataset.py.

Không cần gán nhãn hộp: manifest.csv của mỗi phiên đã ghi số món đúng của từng ảnh
(người quay nhập lúc chụp). Mặc định chỉ lấy ảnh chế độ "photo" (CAP 1600x1200 thu về
800x600, giống lúc app chạy thật).

    .\\venv_train\\Scripts\\python.exe eval_manifest.py --model runs/obb/obb_800_clean/weights/best.pt ^
        --sessions dataset/raw/S04 --out eval_results/obb_800_clean/manifest_S04.json ^
        --draw-dir eval_results/obb_800_clean/sai_S04

Báo cáo theo: toàn tập, nhóm (A/H/C/N/L/D/E), tình huống, thẻ (huong, che, vitri, sat...),
lớp; kèm khoảng tin cậy Wilson 95%, tỉ lệ đếm DƯ ở ảnh có vật lạ, và độ ổn định giữa các
ảnh cùng bố cục (E01 chụp 5 ảnh một bố cục). Xem KE_HOACH_CAI_THIEN_YOLO.md mục 6-7.

Chọn ngưỡng conf trên phiên val (S04). Số của phiên test (S05) chỉ dùng cho báo cáo khi
phiên đó KHÔNG đưa vào train và không dùng để chọn gì cả.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from classes import CLASSES


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def rate(k, n):
    return {"ok": k, "n": n, "rate": round(k / n, 4) if n else None, "ci95": wilson(k, n)}


def load_rows(sessions, mode):
    rows = []
    for s in sessions:
        s = Path(s)
        with open(s / "manifest.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if mode != "all" and r["mode"] != mode:
                    continue
                r["path"] = s / r["image"]
                r["group"] = r.get("group") or r["scenario"][:1]
                r["layout"] = r.get("layout") or ""
                r["tags"] = dict(t.split("=", 1) for t in (r.get("tags") or "").split(";") if "=" in t)
                r["truth"] = tuple(int(r[c] or 0) for c in CLASSES)
                rows.append(r)
    return rows


def evaluate(rows, preds, conf):
    got_all = [tuple(sum(1 for k, cf in p if cf >= conf and int(k) == i) for i in range(len(CLASSES)))
               for p in preds]
    ok_all = [g == r["truth"] for g, r in zip(got_all, rows)]
    n = len(rows)

    def by(keyfn):
        acc = defaultdict(lambda: [0, 0])
        for r, ok in zip(rows, ok_all):
            for k in keyfn(r):
                acc[k][0] += ok
                acc[k][1] += 1
        return {k: rate(a, b) for k, (a, b) in sorted(acc.items())}

    per_class = {}
    for i, c in enumerate(CLASSES):
        d = [g[i] - r["truth"][i] for g, r in zip(got_all, rows)]
        per_class[c] = {"exact": round(sum(x == 0 for x in d) / n, 4),
                        "mae": round(sum(abs(x) for x in d) / n, 4),
                        "bias": round(sum(d) / n, 4),
                        "under_imgs": sum(x < 0 for x in d), "over_imgs": sum(x > 0 for x in d)}

    # Vật lạ: ảnh nhóm L hoặc có thẻ vatla. "Báo dư" = có lớp nào đếm nhiều hơn số thật.
    foreign = [(r, g) for r, g in zip(rows, got_all) if r["group"] == "L" or "vatla" in r["tags"]]
    over = sum(any(gi > ti for gi, ti in zip(g, r["truth"])) for r, g in foreign)
    empty_fp = [(r, g) for r, g in foreign if sum(r["truth"]) == 0]

    # Ổn định: bố cục có từ 2 ảnh trở lên
    lay = defaultdict(list)
    for r, g in zip(rows, got_all):
        if r["layout"]:
            lay[r["layout"]].append((r["truth"], g))
    multi = {k: v for k, v in lay.items() if len(v) >= 2}
    stable = sum(len({g for _, g in v}) == 1 for v in multi.values())
    vote_ok = sum(Counter(g for _, g in v).most_common(1)[0][0] == v[0][0] for v in multi.values())

    wrong = [{"image": r["image"], "scenario": r["scenario"], "layout": r["layout"], "tags": r.get("tags"),
              "diff": {c: g[i] - r["truth"][i] for i, c in enumerate(CLASSES) if g[i] != r["truth"][i]}}
             for r, g, ok in zip(rows, got_all, ok_all) if not ok]
    return {
        "conf": conf,
        "exact_match": rate(sum(ok_all), n),
        "per_group": by(lambda r: [r["group"]]),
        "per_scenario": by(lambda r: [r["scenario"]]),
        "per_tag": by(lambda r: [f"{k}={v}" for k, v in r["tags"].items() if k != "vatla"]),
        "per_class": per_class,
        "foreign": {"images": len(foreign), "overcount_imgs": over,
                    "overcount_rate": rate(over, len(foreign)) if foreign else None,
                    "only_foreign_images": len(empty_fp),
                    "only_foreign_false_positive": sum(sum(g) > 0 for _, g in empty_fp)},
        "stability": {"layouts_multi": len(multi), "same_count_all_images": rate(stable, len(multi)) if multi else None,
                      "majority_vote_correct": rate(vote_ok, len(multi)) if multi else None},
        "wrong": wrong,
    }


def fmt(x):
    return "-" if not x or x["n"] == 0 else f"{x['ok']}/{x['n']} {x['rate']:.1%}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help=".pt (ultralytics) hoặc .onnx (onnx_obb)")
    ap.add_argument("--sessions", nargs="+", required=True, help="thư mục phiên có manifest.csv")
    ap.add_argument("--mode", default="photo", choices=["photo", "video", "all"])
    ap.add_argument("--imgsz", type=int, default=800)
    ap.add_argument("--conf", type=float, nargs="+", default=[0.3, 0.4, 0.5, 0.6])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    ap.add_argument("--draw-dir", default=None, help="lưu ảnh SAI đã vẽ hộp (ở --draw-conf)")
    ap.add_argument("--draw-conf", type=float, default=0.5)
    args = ap.parse_args()

    rows = load_rows(args.sessions, args.mode)
    if not rows:
        raise SystemExit("Không có ảnh nào khớp.")
    lo = min(args.conf + [args.draw_conf])
    preds = []
    if args.model.endswith(".onnx"):
        import cv2
        from onnx_obb import ObbDetector
        det = ObbDetector(args.model, conf=lo)
        for r in rows:
            dets = det.detect(cv2.imread(str(r["path"])), conf=lo)
            preds.append([(d["cls"], d["conf"]) for d in dets])
    else:
        from ultralytics import YOLO
        model = YOLO(args.model)
        for r in rows:
            res = model.predict(str(r["path"]), imgsz=args.imgsz, conf=lo, device=args.device, verbose=False)[0]
            preds.append(list(zip(res.obb.cls.tolist(), res.obb.conf.tolist())) if res.obb is not None else [])

    report = {"model": args.model, "sessions": args.sessions, "mode": args.mode, "images": len(rows),
              "layouts": len({r["layout"] for r in rows if r["layout"]}),
              "images_per_group": dict(sorted(Counter(r["group"] for r in rows).items())),
              "by_conf": [evaluate(rows, preds, c) for c in args.conf]}
    for e in report["by_conf"]:
        st = e["stability"]["same_count_all_images"]
        fo = e["foreign"]["overcount_rate"]
        print(f"conf {e['conf']:.2f}: đúng hết {fmt(e['exact_match'])} (CI95 {e['exact_match']['ci95']})"
              f" | vật lạ báo dư {fmt(fo)} | ổn định {fmt(st)}")
        print("   nhóm: " + "  ".join(f"{k} {fmt(v)}" for k, v in e["per_group"].items()))
    best = max(report["by_conf"], key=lambda e: e["exact_match"]["ok"])
    print(f"Conf tốt nhất trên tập này: {best['conf']} (chỉ chọn trên val, không chọn trên test)")

    if args.draw_dir:
        import cv2
        e = next((x for x in report["by_conf"] if x["conf"] == args.draw_conf), None) \
            or evaluate(rows, preds, args.draw_conf)
        out = Path(args.draw_dir)
        out.mkdir(parents=True, exist_ok=True)
        if args.model.endswith(".onnx"):
            from onnx_obb import draw
            plot = lambda path: draw(cv2.imread(str(path)), det.detect(cv2.imread(str(path)), conf=args.draw_conf))
        else:
            plot = lambda path: model.predict(str(path), imgsz=args.imgsz, conf=args.draw_conf,
                                              device=args.device, verbose=False)[0].plot()
        by_name = {r["image"]: r for r in rows}
        for w in e["wrong"]:
            r = by_name[w["image"]]
            img = plot(r["path"])
            txt = " ".join(f"{c}{d:+d}" for c, d in w["diff"].items())
            cv2.putText(img, f"{r['scenario']} {txt}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.imwrite(str(out / w["image"]), img)
        print(f"Đã lưu {len(e['wrong'])} ảnh sai vào {out}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
