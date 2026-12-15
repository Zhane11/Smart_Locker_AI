"""Gom ảnh đã gán nhãn thành bộ dữ liệu YOLO-OBB, chia train/val/test THEO PHIÊN.

Đầu vào: mỗi phiên một thư mục, xuất từ CVAT/Roboflow ở định dạng YOLO OBB:

    dataset/labeled_v2/S03/images/S03-C01_g001.jpg
    dataset/labeled_v2/S03/labels/S03-C01_g001.txt   # mỗi dòng: cls x1 y1 x2 y2 x3 y3 x4 y4 (0..1)

Ảnh ngăn trống phải có file nhãn RỖNG. Ảnh không có file nhãn bị coi là lỗi,
vì không phân biệt được "ngăn trống" với "quên gán nhãn" (thêm --missing-as-empty
nếu chắc chắn thư mục đó toàn ảnh trống).

    python build_dataset.py --val S03-C03 pilot_val --test pilot_test
    python build_dataset.py --val S04 --test S05

Phiên nào không nằm trong --val / --test thì vào train. Không chia ngẫu nhiên
từng ảnh: ảnh cùng phiên giống nhau (cùng đèn, cùng đồ vật) nên trộn sẽ làm số đo
val/test đẹp giả. Bài học từ MiniFASNet: val cùng phân phối với train không phát
hiện được model hỏng.

Đầu ra: dataset/yolo/{images,labels}/{train,val,test}/, dataset/yolo/data.yaml và
split_summary.json (số ảnh, số đồ vật mỗi lớp của từng tập).
"""
import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

from classes import CLASSES, FOREIGN_IDS

HERE = Path(__file__).resolve().parent
IMG_EXT = {".jpg", ".jpeg", ".png"}


def read_label(path, errors):
    rows = []
    for ln, line in enumerate(path.read_text().splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 9:
            errors.append(f"{path}:{ln} cần 9 số (cls + 4 đỉnh), có {len(parts)}")
            continue
        try:
            cls = int(parts[0])
            pts = [float(v) for v in parts[1:]]
        except ValueError:
            errors.append(f"{path}:{ln} không đọc được số")
            continue
        if cls in FOREIGN_IDS:
            # Nhãn vùng vật lạ chỉ để chấm (eval_vat_la.py), không đưa vào train
            continue
        if not 0 <= cls < len(CLASSES):
            errors.append(f"{path}:{ln} class {cls} ngoài danh mục (0..{len(CLASSES) - 1}, "
                          f"vật lạ {min(FOREIGN_IDS)}..{max(FOREIGN_IDS)})")
        if any(v < -0.01 or v > 1.01 for v in pts):
            errors.append(f"{path}:{ln} toạ độ không nằm trong 0..1 (chưa chuẩn hoá?)")
        rows.append(cls)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labeled", default=str(HERE / "dataset" / "labeled_v2"))
    ap.add_argument("--out", default=str(HERE / "dataset" / "yolo"))
    ap.add_argument("--val", nargs="+", required=True, help="các phiên làm val")
    ap.add_argument("--test", nargs="+", required=True, help="các phiên làm test")
    ap.add_argument("--missing-as-empty", action="store_true")
    args = ap.parse_args()

    labeled = Path(args.labeled)
    sessions = sorted(p.name for p in labeled.iterdir() if p.is_dir())
    overlap = set(args.val) & set(args.test)
    if overlap:
        raise SystemExit(f"Phiên vừa ở val vừa ở test: {overlap}")
    for s in args.val + args.test:
        if s not in sessions:
            raise SystemExit(f"Không có phiên {s} trong {labeled} (đang có: {sessions})")
    split_of = {s: ("val" if s in args.val else "test" if s in args.test else "train")
                for s in sessions}
    if "train" not in split_of.values():
        raise SystemExit("Không còn phiên nào cho train")

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    errors, warnings = [], []
    summary = {sp: {"images": 0, "empty_images": 0, "sessions": [],
                    "instances": Counter()} for sp in ("train", "val", "test")}

    for s in sessions:
        sp = split_of[s]
        summary[sp]["sessions"].append(s)
        img_dir, lbl_dir = labeled / s / "images", labeled / s / "labels"
        if not img_dir.is_dir():
            errors.append(f"Thiếu thư mục {img_dir}")
            continue
        (out / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out / "labels" / sp).mkdir(parents=True, exist_ok=True)
        for img in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT):
            lbl = lbl_dir / (img.stem + ".txt")
            if lbl.exists():
                classes = read_label(lbl, errors)
            elif args.missing_as_empty:
                classes = []
                warnings.append(f"{img.name}: không có nhãn, coi là ngăn trống")
            else:
                errors.append(f"{img}: không có file nhãn {lbl.name}")
                continue
            # Giữ tiền tố phiên trong tên file để không trùng giữa các phiên
            name = img.stem if img.stem.startswith(s) else f"{s}_{img.stem}"
            shutil.copy2(img, out / "images" / sp / (name + img.suffix.lower()))
            dst = out / "labels" / sp / (name + ".txt")
            if lbl.exists():
                # Chép nhãn, bỏ các dòng vùng vật lạ (class 5, 6)
                keep = [ln for ln in lbl.read_text().splitlines()
                        if ln.split() and int(float(ln.split()[0])) not in FOREIGN_IDS]
                dst.write_text("".join(ln + "\n" for ln in keep))
            else:
                dst.write_text("")
            summary[sp]["images"] += 1
            summary[sp]["empty_images"] += int(not classes)
            summary[sp]["instances"].update(CLASSES[c] for c in classes if 0 <= c < len(CLASSES))

    for w in warnings[:20]:
        print("CẢNH BÁO:", w)
    if errors:
        for e in errors[:50]:
            print("LỖI:", e)
        raise SystemExit(f"{len(errors)} lỗi, chưa tạo bộ dữ liệu. Sửa nhãn rồi chạy lại.")

    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\n"
        "train: images/train\nval: images/val\ntest: images/test\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)),
        encoding="utf-8")

    print(f"{'Tập':<6}{'Phiên':<20}{'Ảnh':>6}{'Trống':>7}  " +
          "".join(f"{c:>11}" for c in CLASSES))
    for sp in ("train", "val", "test"):
        d = summary[sp]
        print(f"{sp:<6}{','.join(d['sessions']):<20}{d['images']:>6}{d['empty_images']:>7}  " +
              "".join(f"{d['instances'].get(c, 0):>11}" for c in CLASSES))
        thin = [c for c in CLASSES if d["instances"].get(c, 0) < (100 if sp == "train" else 20)]
        if thin:
            print(f"      ít mẫu ({'<100' if sp == 'train' else '<20'}): {', '.join(thin)}")
    json.dump({sp: {**d, "instances": dict(d["instances"])} for sp, d in summary.items()},
              open(out / "split_summary.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"Đã ghi {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
