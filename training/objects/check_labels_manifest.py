"""So nhãn hộp (YOLO OBB .txt) với số món người quay đã ghi trong manifest.csv.

Bắt lỗi gán nhãn trước khi train: quên hộp cho món bị che, gộp hai món sát nhau thành
một hộp, gán hộp cho vật lạ, sai lớp.

    python check_labels_manifest.py --labels dataset/labeled_v2/S06/labels --sessions dataset/raw/S06

Ảnh không có file nhãn được tính là 0 hộp (ảnh âm). Lệch thì mở ảnh xem lại; có khi
người quay đếm sai, có khi nhãn sai (KE_HOACH_CAI_THIEN_YOLO.md mục 5).
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

from classes import CLASSES, FOREIGN_LABELS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True, help="thư mục chứa <tên ảnh>.txt (tìm cả thư mục con)")
    ap.add_argument("--sessions", nargs="+", required=True)
    ap.add_argument("--mode", default="photo", choices=["photo", "video", "all"])
    ap.add_argument("--foreign", action="store_true",
                    help="nhãn có lớp vật lạ 5, 6: so cả số hộp vật lạ với số tên trong thẻ vatla")
    args = ap.parse_args()

    files = {p.stem: p for p in Path(args.labels).rglob("*.txt")}
    total, bad, missing = 0, [], 0
    for s in args.sessions:
        with open(Path(s) / "manifest.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if args.mode != "all" and r["mode"] != args.mode:
                    continue
                total += 1
                stem = Path(r["image"]).stem
                lab = Counter()
                if stem in files:
                    for line in files[stem].read_text(encoding="utf-8").splitlines():
                        if line.strip():
                            k = int(float(line.split()[0]))
                            lab[(CLASSES + FOREIGN_LABELS)[k] if k < len(CLASSES) else "vat_la"] += 1
                else:
                    missing += 1
                diff = {c: lab[c] - int(r[c] or 0) for c in CLASSES if lab[c] != int(r[c] or 0)}
                # Nhãn có lớp vật lạ (5, 6): so số hộp vật lạ với số tên trong thẻ vatla
                tags = dict(t.split("=", 1) for t in (r.get("tags") or "").split(";") if "=" in t)
                n_vatla = len([v for v in tags.get("vatla", "").split("+") if v])
                if args.foreign and lab["vat_la"] != n_vatla:
                    diff["vat_la"] = lab["vat_la"] - n_vatla
                if diff:
                    bad.append((r["image"], r["scenario"], diff))
    for img, sc, d in bad:
        print(f"{img} ({sc}): " + ", ".join(f"{c} nhãn {'+' if v > 0 else ''}{v}" for c, v in d.items()))
    print(f"\n{total} ảnh, {len(bad)} ảnh lệch, {missing} ảnh không có file nhãn (coi là 0 hộp).")


if __name__ == "__main__":
    main()
