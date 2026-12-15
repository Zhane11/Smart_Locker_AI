"""Prepare one representative frame per recording segment from dataset_bosung.zip.

The original ZIP is read-only. Output is a flat CVAT image task package plus a
manifest that traces every selected image back to its capture log and source.
"""

from __future__ import annotations

import argparse
import csv
import io
import zipfile
from pathlib import Path

import cv2
import numpy as np


CLASSES = ["but_bi", "so_tay", "bang_keo", "kep_giay", "hop_ghim"]
SEGMENT_GAP_SECONDS = 1.0
MAX_OLD_DATASET_PHASH_DISTANCE = 4
# JPEG decoder banding confirmed during visual review of the source frames.
KNOWN_CORRUPT_IMAGES = {
    "S03-C02_00843.jpg",
    "S03-C02_01981.jpg",
}
def has_corrupt_color_bands(image) -> bool:
    """Detect the obvious saturated decoder bands seen in a few source JPEGs."""
    b, g, r = cv2.split(image)
    odd = ((b < 100) & (g > 210) & (r > 210)) | ((r > 200) & (b > 200) & (g < 190))
    return float(odd.mean()) > 0.02 or int((odd.mean(axis=1) > 0.10).sum()) > 20


def selected_rows(archive: zipfile.ZipFile):
    logs = sorted(
        name for name in archive.namelist()
        if name.endswith("/capture_log.csv")
        and ("/S02-" in name or "/S03-" in name)
    )
    result = []
    for log_name in logs:
        with io.TextIOWrapper(archive.open(log_name), encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        timestamps = [float(row["unix_time"]) for row in rows]
        starts = [0] + [i for i in range(1, len(rows)) if timestamps[i] - timestamps[i - 1] > SEGMENT_GAP_SECONDS]
        ends = starts[1:] + [len(rows)]
        session = log_name.split("/")[-2]
        for group_no, (start, end) in enumerate(zip(starts, ends), start=1):
            # Avoid transition frames: find the sharpest image in the middle
            # 60% of the clip, where the placement is most likely settled.
            inner_start = start + int((end - start) * 0.2)
            inner_end = max(inner_start + 1, start + int((end - start) * 0.8))
            best = None
            for i in range(inner_start, min(inner_end, end)):
                candidate = rows[i]
                if candidate["image"] in KNOWN_CORRUPT_IMAGES:
                    continue
                rel = f"dataset/raw/{session}/{candidate['image']}"
                raw = archive.read(rel)
                image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    continue
                if has_corrupt_color_bands(image):
                    continue
                score = float(cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
                if best is None or score > best[0]:
                    best = (score, candidate, rel, raw, image)
            if best is None:
                continue
            sharpness, row, rel_image, raw, data = best
            rel_image = f"dataset/raw/{session}/{row['image']}"
            result.append({
                "session": session,
                "group_no": group_no,
                "start_image": rows[start]["image"],
                "end_image": rows[end - 1]["image"],
                "source_image": rel_image,
                "capture_timestamp": row["unix_time"],
                "capture_group_frames": end - start,
                "selected_sharpness_score": round(sharpness, 2),
                "cv_at_filename": f"{session}_g{group_no:03d}.jpg",
                "_raw": raw,
                "_image": data,
            })
    return result


def write_package(source: Path, destination: Path, old_images: Path | None = None):
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {destination}")
    destination.mkdir(parents=True)
    image_dir = destination / "images"
    image_dir.mkdir()
    manifest_path = destination / "manifest.csv"
    with zipfile.ZipFile(source) as archive:
        bad_member = archive.testzip()
        if bad_member:
            raise RuntimeError(f"ZIP integrity check failed at {bad_member}")
        rows = selected_rows(archive)
        if not rows:
            raise RuntimeError("No S02/S03 capture-log segments found")
        old_hashes = set()
        old_phashes = []
        if old_images and old_images.exists():
            for old in old_images.glob("*.jpg"):
                raw_old = old.read_bytes()
                old_hashes.add(__import__("hashlib").sha256(raw_old).hexdigest())
                im = cv2.imdecode(np.frombuffer(raw_old, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                if im is not None:
                    dct = cv2.dct(cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))[:8, :8].flatten()[1:]
                    old_phashes.append(dct > np.median(dct))
        kept = []
        for row in rows:
            raw, data = row.pop("_raw"), row.pop("_image")
            digest = __import__("hashlib").sha256(raw).hexdigest()
            if digest in old_hashes:
                continue
            gray = cv2.cvtColor(data, cv2.COLOR_BGR2GRAY)
            dct = cv2.dct(cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))[:8, :8].flatten()[1:]
            phash = dct > np.median(dct)
            if old_phashes and min(int(np.count_nonzero(phash != old)) for old in old_phashes) <= MAX_OLD_DATASET_PHASH_DISTANCE:
                continue
            h, w = data.shape[:2]
            row["width"] = w
            row["height"] = h
            row["laplacian_blur_score"] = row["selected_sharpness_score"]
            row["qc_flag"] = "review_blurry" if row["selected_sharpness_score"] < 5 else ""
            (image_dir / row["cv_at_filename"]).write_bytes(raw)
            kept.append(row)
        rows = kept
        rows.sort(key=lambda row: (row["session"], row["group_no"]))

    fieldnames = [
        "cv_at_filename", "session", "group_no", "source_image", "start_image",
        "end_image", "capture_timestamp", "capture_group_frames", "width", "height",
        "selected_sharpness_score", "laplacian_blur_score", "qc_flag",
    ]
    with manifest_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    (destination / "labels_order.txt").write_text(
        "\n".join(f"{i}: {name}" for i, name in enumerate(CLASSES)) + "\n",
        encoding="utf-8",
    )
    (destination / "README_CVAT.txt").write_text(
        "CVAT upload package — Smart Locker, supplemental object dataset\n\n"
        f"Images: {len(rows)} (sharpest stable frame per recording segment).\n"
        "All selected images are from S02/S03 collection sessions and are intended for training.\n"
        "Image resolution in this capture set is 800x600. This package is not a validation/test split.\n"
        "Upload images.zip as an image task in CVAT. The manifest is provenance/QC metadata;\n"
        "it is not annotation and must not be imported as labels.\n\n"
        "Create these 5 labels in exactly this order (IDs 0–4):\n"
        + "\n".join(f"{i}: {name}" for i, name in enumerate(CLASSES))
        + "\n\nAnnotate only the five target object classes. Label each visible target once;\n"
        "leave distractors unlabeled. Use an oriented bounding box (CVAT rectangle rotated\n"
        "to the object's orientation). If a frame has no visible target, leave it empty.\n"
        "Inspect every image; the source session/scenario is not a substitute for looking\n"
        "at the image. Review small, blurry, partly occluded, and near-edge objects carefully.\n\n"
        "One representative frame is included from every available S02/S03 recording segment.\n"
        "Blur/glare is not a reason for exclusion; qc_flag=review_blurry is only a review cue.\n"
        "Visibly corrupted decoder-band frames and matches to the old 122-image CVAT set were\n"
        "excluded. Similar-looking arrangements from distinct clips are retained for coverage.\n"
        "The manifest maps each image to its original capture.\n\n"
        "After annotation, export Ultralytics YOLO OBB. Preserve empty annotation files for\n"
        "negative images and keep the class order above. Keep the original ZIP unchanged.\n",
        encoding="utf-8",
    )
    with zipfile.ZipFile(destination / "images.zip", "w", compression=zipfile.ZIP_STORED) as zf:
        for image in sorted(image_dir.glob("*.jpg")):
            zf.write(image, image.name)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path(__file__).parent / "dataset" / "archive" / "dataset_bosung.zip")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "dataset" / "cvat" / "bosung")
    parser.add_argument("--old-images", type=Path, default=Path(__file__).parent / "dataset" / "cvat" / "pilot" / "images")
    args = parser.parse_args()
    rows = write_package(args.source, args.output, args.old_images)
    by_session = {}
    for row in rows:
        by_session[row["session"]] = by_session.get(row["session"], 0) + 1
    print(f"Created {args.output} with {len(rows)} images")
    for session, count in sorted(by_session.items()):
        print(f"{session}: {count}")
    print("CVAT labels:", ", ".join(CLASSES))


if __name__ == "__main__":
    main()
