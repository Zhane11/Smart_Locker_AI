"""Gán nhãn nháp cho một phiên có vật lạ (S05) để gán nhãn trên CVAT, phục vụ chấm vật lạ mức từng vật.

Nhãn gồm 7 lớp: 5 món mẫu (classes.py) + 5 `vat_la_khac_loai`, 6 `vat_la_cung_loai`. Mỗi vật
một hộp xoay (OBB) ôm trọn phần nhìn thấy của vật. Nhãn này chỉ dùng để CHẤM (eval_vat_la.py
--labels, đếm/mAP trên tập test), KHÔNG đưa vào train.

Nguồn nhãn nháp (chỉ là gợi ý, người gán phải nhìn ảnh):
- món mẫu: YOLO (ONNX của app) ở --conf, thấp hơn ngưỡng app để ít sót hộp;
- vật lạ, chỉ ở ảnh manifest có thẻ `vatla`: hợp các vùng của M4 (cách của app) và vùng khác nền
  không có YOLO che (M2 bỏ vùng nằm trong hộp YOLO), ngưỡng diện tích nhỏ hơn app (--min-area).
  Lớp 5/6 lấy theo vat_la.json; ảnh trộn hai loại thì ghi 5 và gắn cờ để người gán sửa.
Vì nhãn nháp một phần lấy từ chính phương pháp được chấm, README nhắc người gán phải vẽ thêm mọi vật
lạ nhìn thấy mà nhãn nháp bỏ sót, và review.csv đưa các ảnh đáng ngờ lên đầu.

    PYTHONUTF8=1 ../../venv/Scripts/python.exe prelabel_vat_la.py --session dataset/raw/S05 ^
        --model ../../app/static/models/tray_obb.onnx --out dataset/cvat/S05_vatla

Ra: images.zip (tạo task), cvat_import.zip (Upload annotations, "Ultralytics YOLO Oriented Bounding
Boxes 1.0"), labels_cvat.json (dán vào Raw khi tạo nhãn), review.csv, README_CVAT.txt, preview/.
Ảnh trong --redact (mặc định S05_00057, thẻ nhân viên có ảnh mặt) được làm mờ vùng thẻ trong bản gửi
CVAT; toạ độ nhãn không đổi.
"""
import argparse
import csv
import json
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np

import eval_vat_la as EV
from classes import CLASSES, FOREIGN_LABELS
from onnx_obb import ObbDetector

W, H = EV.W, EV.H
NAMES = list(CLASSES) + list(FOREIGN_LABELS)
COLORS = ["#ff8c00", "#1e90ff", "#32cd32", "#8a2be2", "#ff1493", "#ff0000", "#ffd700"]
# Vùng làm mờ (x1, y1, x2, y2 theo ảnh 800×600): phần in của thẻ, giữ viền bao nhựa
REDACT = {"S05_00057": (402, 196, 632, 504)}


def obb_line(cls, poly):
    pts = np.asarray(poly, np.float64) / (W, H)
    pts = np.clip(pts, 0, 1)
    return f"{cls} " + " ".join(f"{v:.6f}" for v in pts.reshape(-1))


def region_polys(mask, min_area):
    """Mỗi mảng liền của mask (> 0) thành một hộp xoay nhỏ nhất."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    out = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        ys, xs = np.nonzero(lab == i)
        rect = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
        out.append((cv2.boxPoints(rect), int(stats[i, cv2.CC_STAT_AREA])))
    return out


def overlap(poly_a, poly_b):
    """Phần diện tích của hộp nhỏ hơn bị hộp kia phủ."""
    a, b = EV.poly_mask(poly_a).astype(bool), EV.poly_mask(poly_b).astype(bool)
    small = min(a.sum(), b.sum())
    return float((a & b).sum() / small) if small else 0.0


def known_mask(dets):
    m = np.zeros((H, W), bool)
    for d in dets:
        m |= EV.poly_mask(d["poly"]).astype(bool)
    return m


def foreign_candidates(det4, det2, img, dets, min_area):
    """Hợp vùng M4 và vùng M2 không bị hộp YOLO phủ quá nửa; bỏ hộp trùng nhau."""
    res4 = det4.find(img, dets, min_area=min_area, return_mask=True)
    res2 = det2.find(img, (), min_area=min_area, return_mask=True)
    cands = []
    if res4.get("mask") is not None:
        cands += [(p, a, "M4") for p, a in region_polys(res4["mask"], min_area)]
    if res2.get("mask") is not None:
        km = known_mask(dets)
        for p, a in region_polys(res2["mask"], min_area):
            m = EV.poly_mask(p).astype(bool)
            if (m & km).sum() / max(m.sum(), 1) < 0.5:
                cands.append((p, a, "M2"))
    kept = []
    for p, a, src in sorted(cands, key=lambda c: -c[1]):
        if all(overlap(p, q) < 0.6 for q, _a, _s in kept):
            kept.append((p, a, src))
    return kept, res4["status"]


def draw(img, items, path):
    vis = img.copy()
    for cls, poly, _src in items:
        c = COLORS[cls].lstrip("#")
        bgr = (int(c[4:6], 16), int(c[2:4], 16), int(c[0:2], 16))
        cv2.polylines(vis, [np.round(poly).astype(np.int32)], True, bgr, 2)
        x, y = np.min(poly, axis=0)
        cv2.putText(vis, NAMES[cls], (int(x), max(12, int(y) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, bgr, 1)
    cv2.imwrite(str(path), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])


def write_readme(out, catalog, n_images, flagged):
    def names(loai):
        return ", ".join(sorted(k for k, v in catalog.items() if v["loai"] == loai))
    text = f"""Gói gán nhãn S05 (tập test) cho chấm vật lạ mức từng vật. {n_images} ảnh 800x600.
Nhãn này chỉ để CHẤM, không train. Xuất xong gửi lại file zip, KHÔNG chép vào labeled_v2.

1. Tạo task trên CVAT
   - Labels: bấm "Raw", dán toàn bộ nội dung labels_cvat.json (7 nhãn, đúng thứ tự 0-6):
     0 but_bi, 1 so_tay, 2 bang_keo, 3 kep_giay, 4 hop_ghim, 5 vat_la_khac_loai, 6 vat_la_cung_loai
   - Select files: images.zip.
2. Nhập nhãn nháp: Menu của task > Upload annotations > "Ultralytics YOLO Oriented Bounding Boxes 1.0"
   > cvat_import.zip.
3. Sửa nhãn. Mỗi vật MỘT hộp xoay ôm trọn phần nhìn thấy của vật, không ôm bóng.
   - 5 món mẫu: chỉ đúng 5 món mẫu (mọi bản giống hệt đều vẽ). Món bị che một phần thì vẽ phần
     nhìn thấy. Món mẫu nằm dưới/trên vật lạ: vẽ cả hai hộp.
   - Lớp 6 vat_la_cung_loai: cùng loại với một lớp nhưng KHÁC MẪU. Theo danh mục đã quay:
     {names("cung_loai")}
   - Lớp 5 vat_la_khac_loai: mọi vật lạ còn lại:
     {names("khac_loai")}
   - Hộp model gán lớp món mẫu nhưng thực ra là vật lạ (bút khác mẫu, sổ cam mới, hộp kẹp khác hãng...):
     đổi lớp sang 5 hoặc 6, không xoá.
   - Hộp vật lạ nháp thường chỉ ôm một phần vật (phần trong suốt, tay cầm kẹp bướm, bao nhựa thẻ bị
     thiếu) hoặc tách một vật làm hai: sửa cho ôm trọn, gộp thành một hộp.
   - Nhãn vật lạ nháp lấy một phần từ chính phương pháp đang được chấm, nên PHẢI vẽ thêm mọi vật lạ
     nhìn thấy mà nhãn nháp không có, kể cả vật nhỏ và vật trong suốt. Không dựa vào nhãn nháp để
     quyết định có vật hay không.
   - Ảnh khay trống (A01): không có hộp nào.
   - S05_00057 đã làm mờ phần in của thẻ nhân viên (bảo vệ ảnh mặt); vẽ hộp quanh bao nhựa như thường.
4. Thứ tự soát: review.csv, {flagged} ảnh có cờ nằm trên cùng (lech_so_mon = model đếm khác số đã
   ghi lúc quay; thieu_vung_vat_la / du_vung_vat_la = số hộp vật lạ nháp khác số tên vật lạ đã ghi;
   tron_loai_sua_lop = ảnh có cả hai loại, nháp ghi hết lớp 5; nen_lech = ảnh khác nền nhiều).
   Ảnh không có cờ vẫn phải xem. Thư mục preview/ có ảnh nháp đã vẽ khung để xem nhanh.
5. Xuất: Export task dataset > "Ultralytics YOLO Oriented Bounding Boxes 1.0", KHÔNG tích Save images.
   Gửi file zip lại. Bên PC sẽ giải nén vào dataset/labels_eval/S05/, chạy
   check_labels_manifest.py --foreign rồi eval_vat_la.py --labels.
"""
    (out / "README_CVAT.txt").write_text(text, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.3, help="ngưỡng giữ hộp món mẫu (app dùng 0,5)")
    ap.add_argument("--min-area", type=int, default=1500, help="diện tích nhỏ nhất của vùng vật lạ nháp")
    ap.add_argument("--no-preview", action="store_true")
    args = ap.parse_args()

    session, out = Path(args.session), Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)
    (out / "labels").mkdir()
    if not args.no_preview:
        (out / "preview").mkdir()

    catalog = EV.load_catalog()
    rows, unknown = EV.load_rows([session], "all", catalog)
    if unknown:
        raise SystemExit(f"Tên vật lạ chưa có trong vat_la.json: {unknown}")
    refs = EV.pick_references(rows, None)
    det4 = {k: EV.FO.ForeignObjectDetector(EV.read_frame(p)) for k, p in refs.items()}
    det2 = det4  # M2 = cùng bộ dò, chỉ không đưa hộp YOLO vào
    yolo = ObbDetector(args.model)

    report = []
    for r in rows:
        stem = Path(r["image"]).stem
        img = EV.read_frame(r["path"])
        dets = yolo.detect(img, conf=args.conf)
        items = [(d["cls"], d["poly"], "yolo") for d in dets]
        flags = []

        got = [sum(1 for d in dets if d["cls"] == i) for i in range(len(CLASSES))]
        lech = [f"{c}{g - t:+d}" for c, g, t in zip(CLASSES, got, r["truth"]) if g != t]
        if lech:
            flags.append("lech_so_mon(" + ",".join(lech) + ")")

        if r["has_foreign"]:
            kinds = {k[0] for k in r["foreign_kinds"]}
            fcls = 6 if kinds == {"cung_loai"} else 5
            if len(kinds) > 1:
                flags.append("tron_loai_sua_lop")
            cands, status = foreign_candidates(det4[EV.day_key(r)], det2[EV.day_key(r)], img, dets,
                                               args.min_area)
            if status == "reference_mismatch":
                flags.append("nen_lech")
            items += [(fcls, p, src) for p, _a, src in cands]
            n_names = len(r["foreign_names"])
            if len(cands) < n_names:
                flags.append(f"thieu_vung_vat_la({len(cands)}/{n_names})")
            elif len(cands) > n_names:
                flags.append(f"du_vung_vat_la({len(cands)}/{n_names})")
        else:
            res = det4[EV.day_key(r)].find(img, dets)
            if res["foreign"]:
                flags.append("khong_the_vatla_nhung_M4_bao")

        lines = [obb_line(c, p) for c, p, _s in items]
        (out / "labels" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))

        send = img.copy()
        if stem in REDACT:
            x1, y1, x2, y2 = REDACT[stem]
            roi = send[y1:y2, x1:x2]
            small = cv2.resize(roi, (max(1, (x2 - x1) // 24), max(1, (y2 - y1) // 24)),
                               interpolation=cv2.INTER_AREA)
            send[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
            flags.append("da_lam_mo_the")
        cv2.imwrite(str(out / "images" / r["image"]), send, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not args.no_preview:
            draw(send, items, out / "preview" / r["image"])

        report.append({
            "image": r["image"], "scenario": r["scenario"], "group": r["group"],
            "vatla": "+".join(r["foreign_names"]),
            "hop_mon_mau": sum(got), "hop_vat_la": sum(1 for c, _p, _s in items if c >= len(CLASSES)),
            "can_soat": ";".join(flags), "ghi_chu_luc_quay": r.get("note", ""),
        })

    report.sort(key=lambda x: (not x["can_soat"], x["image"]))
    with open(out / "review.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(report[0]))
        w.writeheader()
        w.writerows(report)

    files = sorted(p.name for p in (out / "images").iterdir())
    with zipfile.ZipFile(out / "images.zip", "w", zipfile.ZIP_STORED) as z:
        for name in files:
            z.write(out / "images" / name, name)
    yaml_text = "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES))
    yaml_text += "path: .\ntrain: train.txt\n"
    with zipfile.ZipFile(out / "cvat_import.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("data.yaml", yaml_text)
        z.writestr("train.txt", "".join(f"data/images/train/{n}\n" for n in files))
        for n in files:
            z.write(out / "labels" / (Path(n).stem + ".txt"), f"labels/train/{Path(n).stem}.txt")
    (out / "labels_cvat.json").write_text(json.dumps(
        [{"name": n, "color": c, "type": "rectangle", "attributes": []} for n, c in zip(NAMES, COLORS)],
        ensure_ascii=False, indent=2), encoding="utf-8")

    flagged = sum(1 for x in report if x["can_soat"])
    write_readme(out, catalog, len(files), flagged)
    print(f"{len(files)} ảnh -> {out}")
    print(f"Hộp nháp: món mẫu {sum(x['hop_mon_mau'] for x in report)}, vật lạ {sum(x['hop_vat_la'] for x in report)}")
    print(f"Ảnh có cờ cần soát kỹ: {flagged}/{len(files)} (review.csv)")


if __name__ == "__main__":
    main()
