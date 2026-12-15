"""Dùng model nháp gán nhãn sơ bộ cho ảnh mới, để trên CVAT chỉ cần sửa thay vì vẽ lại.

Quy trình: gán tay một mẻ ảnh, train, rồi chạy script này cho mẻ ảnh kế tiếp.
Script ghi ra:

    <out>/cvat_import.zip   nhãn nháp, nhập vào CVAT bằng "Upload annotations"
    <out>/review.csv        mỗi ảnh một dòng, ảnh nào đáng soát kỹ nhất nằm trên cùng
    <out>/images, labels    ảnh và nhãn YOLO OBB rời (dùng khi không đi qua CVAT)

    python prelabel.py --model runs/obb/obb_800_clean/weights/best.pt --images <thư mục ảnh>
    python prelabel.py --model runs/obb/obb_800_clean/weights/best.pt --images dataset/raw/S06         --manifest dataset/raw/S06/manifest.csv     # ảnh lệch số món đã ghi lên đầu review.csv

Cách nhập vào CVAT: tạo task với đúng bộ ảnh đó (đúng tên file), nhãn tạo đúng thứ tự
trong classes.py, rồi Menu của task > Upload annotations > chọn đúng định dạng đã dùng
lúc xuất nhãn ("Ultralytics YOLO Oriented Bounding Boxes") > chọn cvat_import.zip. Cấu trúc zip sao theo
zip CVAT đã xuất lần trước (labeled_bosung.zip). CVAT khớp nhãn theo TÊN nên --names phải trùng
tên nhãn đã tạo trong task: mặc định "vi" (bút bi, sổ tay, băng keo, kẹp giấy, hộp
ghim, giống zip đã xuất lần trước); nếu task dùng but_bi, so_tay... thì thêm --names ascii.

Nhãn do model đoán CHƯA phải nhãn đúng. Phải soát từng ảnh, nhất là các ảnh đầu
review.csv (có hộp độ tin cậy thấp, ngăn không hộp nào, hoặc hai hộp cùng lớp trùng nhau).
Cờ chỉ bắt được hộp thừa và hộp lưng chừng. Hộp bị SÓT (đồ vật có thật mà model không
thấy) không có tín hiệu nào, nên ảnh không bị cờ vẫn phải liếc qua. Model cũng chưa biết
phân biệt vật lạ (tay, thùng carton, hộp trắng...), nên đó là loại hộp thừa dễ gặp nhất.
"""
import argparse
import csv
import shutil
import zipfile
from pathlib import Path

from ultralytics import YOLO

from classes import CLASSES, VI_NAMES

HERE = Path(__file__).resolve().parent
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def class_names(style):
    if style == "ascii":
        return list(CLASSES)
    return [VI_NAMES[c].lower() for c in CLASSES]


def aabb(points):
    """Hộp bao song song trục của 4 điểm chuẩn hoá [(x, y) x 4]."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def overlap_fraction(a, b):
    """Phần diện tích của hộp nhỏ hơn bị hộp kia phủ (0-1), tính trên hộp bao."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return iw * ih / small if small > 0 else 0.0


def review_reasons(dets, review_conf, overlap_thr):
    """Lý do một ảnh cần soát kỹ (chuỗi rỗng = ít rủi ro)."""
    reasons = []
    if not dets:
        reasons.append("khong_co_hop")
    low = [d for d in dets if d["conf"] < review_conf]
    if low:
        reasons.append(f"conf_thap({len(low)})")
    # Chỉ xét hai hộp CÙNG lớp: hộp bao song song trục của hai vật xoay khác lớp gần như
    # luôn chồng nhau (đo trên val/test: cờ này bật ở 47/64 ảnh mà chỉ 13% ảnh sai).
    # Hai hộp cùng lớp phủ nhau thường là một vật bị khoanh hai lần.
    for i in range(len(dets)):
        for j in range(i + 1, len(dets)):
            if dets[i]["cls"] == dets[j]["cls"] and \
                    overlap_fraction(dets[i]["box"], dets[j]["box"]) >= overlap_thr:
                reasons.append("trung_hop")
                return reasons
    return reasons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--images", required=True, help="thư mục ảnh cần gán nhãn nháp")
    ap.add_argument("--out", default=None)
    ap.add_argument("--conf", type=float, default=0.25,
                    help="ngưỡng giữ hộp; thấp thì ít sót hộp nhưng nhiều hộp thừa phải xoá")
    ap.add_argument("--imgsz", type=int, default=800, help="phải trùng cỡ lúc train (800)")
    ap.add_argument("--names", choices=["vi", "ascii"], default="vi",
                    help="tên nhãn ghi vào data.yaml, phải trùng tên nhãn trong task CVAT")
    ap.add_argument("--label-names", default=None,
                    help='tên nhãn trong task CVAT, cách nhau dấu phẩy, đúng thứ tự classes.py; '
                         'ghi đè --names, ví dụ "bút bi,sổ tay,băng keo,kẹp giấy,hộp ghim"')
    ap.add_argument("--review-conf", type=float, default=0.5,
                    help="ảnh có hộp dưới mức này được đẩy lên đầu review.csv")
    ap.add_argument("--manifest", default=None,
                    help="manifest.csv của phiên quay: so số hộp đoán với số món đã ghi, ảnh lệch lên đầu")
    ap.add_argument("--overlap", type=float, default=0.5,
                    help="hai hộp CÙNG lớp phủ nhau từ mức này (theo hộp bao) bị đánh dấu trùng hộp")
    args = ap.parse_args()

    src = Path(args.images)
    out = Path(args.out) if args.out else HERE / "dataset" / "prelabels" / src.name
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    truth = {}
    if args.manifest:
        with open(args.manifest, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                truth[Path(r["image"]).stem] = {c: int(r[c] or 0) for c in CLASSES}

    model = YOLO(args.model)
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        raise SystemExit(f"Không có ảnh .jpg/.png trong {src}")

    rows = []
    total = 0
    for r in model.predict([str(p) for p in files], imgsz=args.imgsz, conf=args.conf,
                           stream=True, verbose=False):
        p = Path(r.path)
        shutil.copy2(p, out / "images" / p.name)
        lines, dets = [], []
        if r.obb is not None and len(r.obb):
            for cls, conf, pts in zip(r.obb.cls.int().tolist(), r.obb.conf.tolist(),
                                      r.obb.xyxyxyxyn.tolist()):
                flat = " ".join(f"{v:.6f}" for xy in pts for v in xy)
                lines.append(f"{cls} {flat}")
                dets.append({"cls": cls, "conf": float(conf), "box": aabb(pts)})
        (out / "labels" / (p.stem + ".txt")).write_text("\n".join(lines))
        total += len(lines)
        reasons = review_reasons(dets, args.review_conf, args.overlap)
        counts = [sum(1 for d in dets if d["cls"] == c) for c in range(len(CLASSES))]
        lech = ""
        if p.stem in truth:
            lech = ";".join(f"{c}{n - truth[p.stem][c]:+d}" for c, n in zip(CLASSES, counts)
                            if n != truth[p.stem][c])
            if lech:
                reasons.insert(0, "lech_manifest")
        rows.append({
            "image": p.name,
            "lech_manifest": lech,
            "boxes": len(dets),
            "min_conf": f"{min((d['conf'] for d in dets), default=0):.2f}",
            "need_review": ";".join(reasons),
            **{name: n for name, n in zip(CLASSES, counts)},
        })
        if not truth:
            rows[-1].pop("lech_manifest")

    # Ảnh có lý do cần soát lên đầu, rồi theo độ tin cậy thấp nhất tăng dần.
    # Ảnh lệch số món đã ghi lúc quay lên đầu, rồi ảnh có cờ, rồi theo độ tin cậy thấp nhất.
    rows.sort(key=lambda r: (not r.get("lech_manifest"), not r["need_review"],
                             float(r["min_conf"]), r["image"]))
    with open(out / "review.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    names = class_names(args.names)
    if args.label_names:
        names = [n.strip() for n in args.label_names.split(",")]
        if len(names) != len(CLASSES):
            raise SystemExit(f"--label-names cần đúng {len(CLASSES)} tên theo thứ tự {CLASSES}")
    yaml_text = "names:\n" + "".join(f'  {i}: "{n}"\n' for i, n in enumerate(names))
    yaml_text += "path: .\ntrain: train.txt\n"
    zip_path = out / "cvat_import.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("data.yaml", yaml_text)
        z.writestr("train.txt", "".join(f"data/images/train/{p.name}\n" for p in files))
        for p in files:  # file rỗng vẫn phải có: ảnh không hộp nào là ảnh âm hợp lệ
            z.write(out / "labels" / (p.stem + ".txt"), f"labels/train/{p.stem}.txt")

    flagged = sum(1 for r in rows if r["need_review"])
    if truth:
        nlech = sum(1 for r in rows if r.get("lech_manifest"))
        print(f"Lệch số món với manifest: {nlech}/{len(files)} ảnh (cột lech_manifest, '+' = thừa hộp)")
    print(f"{len(files)} ảnh, {total} hộp đoán sẵn -> {out}")
    print(f"Nhập vào CVAT: {zip_path}  (nhãn: {', '.join(names)})")
    print(f"Ảnh nên soát kỹ trước: {flagged}/{len(files)} (xem {out / 'review.csv'})")


if __name__ == "__main__":
    main()
