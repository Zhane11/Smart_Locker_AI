"""Create a CVAT image archive by thinning the raw USB-camera frames.

Run from training/objects with the project's Python environment:
    python prepare_cvat_upload.py

This copies selected images; it never edits or deletes the raw recordings.
"""
import csv
import shutil
import zipfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
RAW_CANDIDATES = [HERE / "dataset" / "raw"]
RAW = next((path for path in RAW_CANDIDATES if path.is_dir()), RAW_CANDIDATES[0])
OUT = HERE / "dataset" / "cvat" / "pilot"
SAMPLE_EVERY = 64
EMPTY_SAMPLE_EVERY = 64

LABEL_ORDER = ["but_bi", "so_tay", "bang_keo", "kep_giay", "hop_ghim"]
SCENE_CLASSES = {
    "5_do": LABEL_ORDER,
    "bang_keo": ["bang_keo"],
    "butbi_ghimbam_kuka": ["but_bi", "hop_ghim", "so_tay"],
    "butbi_kepgiay_bangkeo": ["but_bi", "kep_giay", "bang_keo"],
    "butbi_mot": ["but_bi"],
    "hop_ghim_bam_mot": ["hop_ghim"],
    "hop_kep_giay_mot": ["kep_giay"],
    "kepgiay_ghimbam_bangkeo": ["kep_giay", "hop_ghim", "bang_keo"],
    "KuKa_mot": ["so_tay"],
    "ngan_trong": [],
    "s01": [],
    "sotay_ghimbam": ["so_tay", "hop_ghim"],
}


def main():
    if not RAW.is_dir():
        raise SystemExit(f"Không tìm thấy ảnh nguồn: {RAW}")
    if OUT.exists():
        raise SystemExit(f"Thư mục đích đã tồn tại, dừng để tránh ghi đè: {OUT}")

    image_dir = OUT / "images"
    image_dir.mkdir(parents=True)
    rows = []
    invalid = []

    # Chỉ các cảnh pilot khai báo trong SCENE_CLASSES. raw/ còn chứa các phiên S02/S03
    # (đã có gói riêng bằng prepare_cvat_bosung.py) và phiên mới, không được lẫn vào đây.
    for scene_dir in sorted(path for path in RAW.iterdir() if path.is_dir() and path.name in SCENE_CLASSES):
        log_path = scene_dir / "capture_log.csv"
        if not log_path.is_file():
            continue
        with log_path.open(newline="", encoding="utf-8-sig") as handle:
            captures = list(csv.DictReader(handle))

        step = EMPTY_SAMPLE_EVERY if scene_dir.name == "ngan_trong" else SAMPLE_EVERY
        indices = list(range(0, len(captures), step))
        if captures and indices[-1] != len(captures) - 1:
            indices.append(len(captures) - 1)

        candidates = SCENE_CLASSES.get(scene_dir.name, [])
        for index in indices:
            entry = captures[index]
            source = scene_dir / entry["image"]
            if not source.is_file():
                invalid.append(f"missing: {source}")
                continue
            data = source.read_bytes()
            if not (data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9")):
                invalid.append(f"invalid JPEG: {source}")
                continue

            name = f"{scene_dir.name}__{source.name}"
            shutil.copy2(source, image_dir / name)
            rows.append({
                "filename": name,
                "source_folder": scene_dir.name,
                "source_filename": source.name,
                "capture_unix_time": entry.get("unix_time", ""),
                "scene_class_candidates": ";".join(candidates),
                "review_note": (
                    "Tên thư mục chung; cần xác định vật thể trực tiếp trong ảnh."
                    if scene_dir.name == "s01"
                    else "Gợi ý theo tên kịch bản; kiểm tra từng ảnh và chỉ vẽ vật thể thực sự nhìn thấy."
                ),
            })

    with (OUT / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    (OUT / "labels_order.txt").write_text(
        "\n".join(f"{i}: {name}" for i, name in enumerate(LABEL_ORDER)) + "\n",
        encoding="utf-8",
    )
    (OUT / "README_CVAT.txt").write_text(
        "CVAT UPLOAD\n"
        "1. Create a new CVAT Task and upload images.zip as task data.\n"
        "2. Add these labels in this exact order (names are case-sensitive):\n"
        "   but_bi, so_tay, bang_keo, kep_giay, hop_ghim\n"
        "3. Draw one rotated rectangle (OBB) around each visible target object.\n"
        "   For hop_ghim, box the whole staples box/package.\n"
        "4. Leave truly empty scenes unlabeled. Do not infer labels from the filename.\n"
        "5. manifest.csv maps each upload image to its source scenario. Candidate classes\n"
        "   are only hints; inspect the image before drawing any box.\n"
        "6. This is an images-only archive, so it does not need a YAML file for task creation.\n"
        "   After annotation, export as Ultralytics YOLO Oriented Bounding Boxes.\n\n"
        f"Images selected: {len(rows)}\n"
        f"Sampling: every {SAMPLE_EVERY}th frame; empty scene every {EMPTY_SAMPLE_EVERY}th frame;\n"
        "also keeps the last frame of each capture folder. Raw images/videos were not changed.\n",
        encoding="utf-8",
    )

    with zipfile.ZipFile(OUT / "images.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for image in sorted(image_dir.iterdir()):
            archive.write(image, arcname=image.name)

    print(f"CVAT_DIR={OUT}")
    print(f"SELECTED_IMAGES={len(rows)}")
    print(f"INVALID_OR_MISSING={len(invalid)}")
    if invalid:
        print("\n".join(invalid[:20]))
    print(f"ZIP={OUT / 'images.zip'}")


if __name__ == "__main__":
    main()
