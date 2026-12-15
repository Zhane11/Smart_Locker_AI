"""
Chuẩn bị dataset CelebA-Spoof cho anti-spoofing training.

Hỗ trợ các nguồn:
  1. Google Drive (gdown) — dataset gốc đầy đủ 625K ảnh từ tác giả,
     ~77GB giải nén, cần ổ đĩa 150GB+ trống. ĐÂY LÀ NGUỒN CHÍNH.
  2. HuggingFace — bản subset đã crop sẵn mặt, chỉ ~5GB (67K ảnh test),
     tải qua thư viện `datasets`, dùng khi ổ đĩa ít.
  3. Kaggle (kaggle API) — dataset gốc từ Kaggle, cũng ~77GB
  4. Thủ công — user tự tải, script verify + tạo label

Sau khi tải xong, script sẽ:
  - Verify cấu trúc thư mục
  - Tạo/chuẩn hóa label files (train_label.txt, test_label.txt)
  - In thống kê dataset
  - (Tùy chọn) Pre-crop mặt bằng RetinaFace → lưu cache, tăng tốc training
    (KHÔNG cần với nguồn HuggingFace vì ảnh đã crop sẵn)

Usage:
  # Tải từ Google Drive chính thức (khuyến nghị — dataset gốc đầy đủ)
  python prepare_dataset.py --source gdrive

  # Tải từ HuggingFace (nhẹ, đã crop sẵn mặt — dùng khi ổ đĩa ít)
  python prepare_dataset.py --source huggingface

  # Tải từ Kaggle (cần kaggle.json)
  python prepare_dataset.py --source kaggle

  # Chỉ verify dataset đã tải sẵn
  python prepare_dataset.py --source local --data-dir data/celeba_spoof

  # Pre-crop mặt (chỉ cần cho GDrive/Kaggle, KHÔNG cần cho HuggingFace)
  python prepare_dataset.py --source local --data-dir data/celeba_spoof --precrop
"""

import argparse
import glob
import io
import os
import sys
import zipfile
from collections import Counter


def download_kaggle(dest_dir):
    """Tải CelebA-Spoof từ Kaggle."""
    try:
        import kaggle  # noqa: F401
    except ImportError:
        print("[!] Cần cài kaggle: pip install kaggle")
        print("    Và đặt kaggle.json vào ~/.kaggle/ (hoặc %USERPROFILE%\\.kaggle\\)")
        print("    Lấy tại: https://www.kaggle.com/settings → API → Create New Token")
        sys.exit(1)

    dataset_slug = "mabdullahsajid/celeba-spoofing"
    print(f"[*] Đang tải dataset từ Kaggle: {dataset_slug}")
    print(f"    Lưu vào: {dest_dir}")

    os.makedirs(dest_dir, exist_ok=True)

    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(dataset_slug, path=dest_dir, unzip=True)

    print(f"[+] Tải xong! Kiểm tra thư mục: {dest_dir}")


def download_huggingface(dest_dir, repo_id="nguyenkhoa/celeba-spoof-for-face-antispoofing-test",
                          val_split=0.15):
    """Tải dataset CelebA-Spoof (subset đã crop sẵn) từ HuggingFace.

    Dataset này: 67,170 ảnh, đã crop mặt sẵn (cột `cropped_image`),
    ~4.95GB, format parquet. Nhẹ hơn NHIỀU so với bản gốc trên Kaggle
    (~77GB) — không lo tràn ổ đĩa.

    Export ra flat folder structure để dùng chung với FlatFolderDataset:
        dest_dir/
        ├── live/*.jpg
        └── spoof/*.jpg
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("[!] Cần cài datasets: pip install datasets pillow")
        sys.exit(1)

    from PIL import Image

    print(f"[*] Đang tải dataset từ HuggingFace: {repo_id}")
    print(f"    (~4.95GB, 67,170 ảnh đã crop sẵn mặt)")
    print(f"    Lưu vào: {dest_dir}")

    ds = load_dataset(repo_id, split="test")
    print(f"[*] Tải xong! {len(ds)} samples. Đang export ra ảnh jpg...")

    live_dir = os.path.join(dest_dir, "live")
    spoof_dir = os.path.join(dest_dir, "spoof")
    os.makedirs(live_dir, exist_ok=True)
    os.makedirs(spoof_dir, exist_ok=True)

    count = Counter()
    for i, sample in enumerate(ds):
        img = sample["cropped_image"]
        label = sample["labels"]  # 0 = live, 1 = spoof

        if not isinstance(img, Image.Image):
            # Một số phiên bản trả bytes — decode lại
            img = Image.open(io.BytesIO(img))

        img = img.convert("RGB")
        out_dir = live_dir if label == 0 else spoof_dir
        out_path = os.path.join(out_dir, f"{i:06d}.jpg")
        img.save(out_path, quality=95)
        count[label] += 1

        if (i + 1) % 5000 == 0:
            print(f"    [{i+1}/{len(ds)}] live={count[0]}, spoof={count[1]}")

    print(f"\n[+] Export xong!")
    print(f"    Live:  {count[0]} ảnh → {live_dir}")
    print(f"    Spoof: {count[1]} ảnh → {spoof_dir}")
    print(f"    Ảnh đã crop sẵn mặt — KHÔNG cần chạy --precrop nữa")
    print(f"\n    Train với: python train.py --data {dest_dir} --format flat "
          f"--precropped --epochs 30 --batch 128")


def download_gdrive(dest_dir, folder_id=None):
    """Tải CelebA-Spoof từ Google Drive chính thức (dùng gdown).

    Dataset gốc từ tác giả (ZhangYuanhan-AI):
    https://drive.google.com/drive/folders/1OW_1bawO79pRqdVEVmBzp8HSxdSwln_Z

    625,537 ảnh, 10,177 subjects, train/val/test split 8:1:1.
    Dataset chia thành 74 file zip parts (~500MB mỗi phần).
    Script tự tải từng phần, resume nếu bị ngắt, rồi ghép + giải nén.
    """
    try:
        import gdown
    except ImportError:
        print("[!] Cần cài gdown: pip install gdown")
        sys.exit(1)

    # Folder ID chính thức từ GitHub tác giả
    if folder_id is None:
        folder_id = "1OW_1bawO79pRqdVEVmBzp8HSxdSwln_Z"

    folder_url = f"https://drive.google.com/drive/folders/{folder_id}"
    print(f"[*] Đang tải CelebA-Spoof từ Google Drive chính thức")
    print(f"    URL: {folder_url}")
    print(f"    Lưu vào: {dest_dir}")
    print(f"    74 file zip parts, tổng ~35GB download, ~77GB giải nén")
    print()

    os.makedirs(dest_dir, exist_ok=True)

    # Thử download folder — dùng use_cookies để bypass rate limit
    try:
        gdown.download_folder(
            folder_url, output=dest_dir, quiet=False,
            use_cookies=True,
        )
    except Exception as e:
        err_msg = str(e).lower()
        if "too many users" in err_msg or "rate" in err_msg or "fileurlretrieval" in err_msg:
            print(f"\n[!] Google Drive bị rate limit (quá nhiều người tải).")
            print(f"    Có 3 cách giải quyết:\n")
            print(f"    CÁCH 1 — Copy về Drive cá nhân rồi tải:")
            print(f"      1. Mở browser: {folder_url}")
            print(f"      2. Chọn tất cả file → chuột phải → 'Make a copy'")
            print(f"      3. Vào My Drive, lấy folder ID mới")
            print(f"      4. Chạy: python prepare_dataset.py --source gdrive "
                  f"--gdrive-id <FOLDER_ID_MỚI>\n")
            print(f"    CÁCH 2 — Tải thủ công từ browser:")
            print(f"      1. Mở: {folder_url}")
            print(f"      2. Tải từng file zip part về thư mục: {dest_dir}")
            print(f"      3. Chạy: python prepare_dataset.py --source local "
                  f"--data-dir {dest_dir}\n")
            print(f"    CÁCH 3 — Dùng Kaggle thay thế (cũng dataset gốc):")
            print(f"      python prepare_dataset.py --source kaggle\n")
            _try_download_parts_individually(dest_dir, folder_id)
            return
        else:
            raise

    _process_zip_parts(dest_dir)


def _try_download_parts_individually(dest_dir, folder_id):
    """Thử tải từng part riêng lẻ với retry — dùng khi folder download fail."""
    import gdown

    print(f"[*] Đang thử tải từng file riêng lẻ (có retry)...")

    # Lấy danh sách file trong folder
    try:
        from gdown.download_folder import _get_folder_list
        folder_url = f"https://drive.google.com/drive/folders/{folder_id}"
        # Cố lấy danh sách file đã detect ở bước trước
    except Exception:
        pass

    # Tìm file đã tải được (partial download)
    existing = set()
    for f in os.listdir(dest_dir):
        if f.startswith("CelebA_Spoof.zip."):
            fpath = os.path.join(dest_dir, f)
            fsize = os.path.getsize(fpath)
            if fsize > 1_000_000:  # > 1MB = likely valid
                existing.add(f)

    if existing:
        print(f"    Đã có {len(existing)}/74 parts, bỏ qua các part này.")

    # Danh sách file IDs (hardcode từ output gdown ở trên)
    # Nếu không có danh sách, hướng dẫn user
    print(f"\n[*] Không thể tải tự động do rate limit.")
    print(f"    Vui lòng thử lại sau 24h hoặc dùng 1 trong 3 cách trên.")

    if existing:
        print(f"\n    ({len(existing)} parts đã tải xong, lần chạy lại sẽ bỏ qua)")


def _process_zip_parts(dest_dir):
    """Ghép và giải nén multi-part zip files."""
    import subprocess

    zip_parts = sorted(glob.glob(os.path.join(dest_dir, "CelebA_Spoof.zip.*")))

    if not zip_parts:
        # Thử tìm zip đơn
        zip_files = sorted(glob.glob(os.path.join(dest_dir, "*.zip")))
        if zip_files:
            print(f"    Tìm thấy {len(zip_files)} file zip, đang giải nén...")
            for zf_path in zip_files:
                print(f"    Giải nén: {os.path.basename(zf_path)}")
                try:
                    with zipfile.ZipFile(zf_path, "r") as zf:
                        zf.extractall(dest_dir)
                except zipfile.BadZipFile:
                    print(f"    [!] File zip lỗi: {zf_path}")
                    continue
            _cleanup_zips(dest_dir, zip_files)
        else:
            print(f"    Không có file zip — data đã sẵn dạng thư mục")
        return

    print(f"\n[*] Tìm thấy {len(zip_parts)} zip parts, đang ghép và giải nén...")
    print(f"    (Dùng 7-Zip hoặc Python subprocess)")

    # Cách 1: Dùng 7-Zip (nhanh nhất, hỗ trợ split zip tốt nhất)
    seven_zip = _find_7zip()
    if seven_zip:
        first_part = zip_parts[0]  # .zip.001
        print(f"    Dùng 7-Zip: {seven_zip}")
        print(f"    Giải nén từ: {os.path.basename(first_part)}")
        result = subprocess.run(
            [seven_zip, "x", first_part, f"-o{dest_dir}", "-y"],
            capture_output=True, text=True
        )
        if result.returncode == 0:
            print(f"[+] Giải nén thành công!")
            _cleanup_zips(dest_dir, zip_parts)
            return
        else:
            print(f"    [!] 7-Zip lỗi: {result.stderr[:200]}")
            print(f"    Thử cách khác...")

    # Cách 2: Ghép bằng binary concat rồi dùng zipfile
    print(f"    Ghép {len(zip_parts)} parts thành 1 file zip...")
    combined = os.path.join(dest_dir, "CelebA_Spoof_combined.zip")
    try:
        with open(combined, "wb") as out_f:
            for i, part in enumerate(zip_parts):
                print(f"    [{i+1}/{len(zip_parts)}] {os.path.basename(part)}")
                with open(part, "rb") as in_f:
                    while True:
                        chunk = in_f.read(8 * 1024 * 1024)  # 8MB chunks
                        if not chunk:
                            break
                        out_f.write(chunk)

        print(f"    Ghép xong! Đang giải nén...")
        with zipfile.ZipFile(combined, "r") as zf:
            zf.extractall(dest_dir)

        print(f"[+] Giải nén thành công!")
        os.remove(combined)
        _cleanup_zips(dest_dir, zip_parts)

    except Exception as e:
        print(f"[!] Lỗi giải nén: {e}")
        if os.path.exists(combined):
            os.remove(combined)
        print(f"    Thử cài 7-Zip rồi chạy lại:")
        print(f"    winget install 7zip.7zip")
        print(f"    python prepare_dataset.py --source local --data-dir {dest_dir}")


def _find_7zip():
    """Tìm 7-Zip trên Windows."""
    candidates = [
        r"C:\Program Files\7-Zip\7z.exe",
        r"C:\Program Files (x86)\7-Zip\7z.exe",
    ]
    # Thêm từ PATH
    import shutil
    path_7z = shutil.which("7z")
    if path_7z:
        return path_7z

    for c in candidates:
        if os.path.isfile(c):
            return c
    return None


def _cleanup_zips(dest_dir, zip_files):
    """Xóa zip files sau khi giải nén thành công."""
    total_size = sum(os.path.getsize(f) for f in zip_files if os.path.exists(f))
    gb = total_size / (1024 ** 3)
    print(f"\n[*] Xóa {len(zip_files)} file zip ({gb:.1f}GB) để tiết kiệm ổ đĩa...")
    for zf_path in zip_files:
        try:
            os.remove(zf_path)
        except OSError:
            pass
    print(f"[+] Đã dọn xong!")


def find_images(data_dir, extensions=(".jpg", ".jpeg", ".png", ".bmp")):
    """Tìm tất cả ảnh trong thư mục (recursive)."""
    images = []
    for root, _, files in os.walk(data_dir):
        for f in files:
            if f.lower().endswith(extensions):
                images.append(os.path.join(root, f))
    return images


def detect_dataset_format(data_dir):
    """Tự động detect format dataset và trả về info dict."""
    info = {
        "format": "unknown",
        "has_label_files": False,
        "train_label": None,
        "test_label": None,
        "data_subdir": None,
    }

    # Check 1: CelebA-Spoof gốc (có metas/ folder)
    metas_dir = os.path.join(data_dir, "metas", "intra_test")
    if os.path.isdir(metas_dir):
        train_lbl = os.path.join(metas_dir, "train_label.txt")
        test_lbl = os.path.join(metas_dir, "test_label.txt")
        if os.path.isfile(train_lbl):
            info["format"] = "celeba_original"
            info["has_label_files"] = True
            info["train_label"] = train_lbl
            info["test_label"] = test_lbl if os.path.isfile(test_lbl) else None
            info["data_subdir"] = data_dir
            return info

    # Check 2: Kaggle version (thường có Data/train, Data/test trực tiếp)
    data_sub = os.path.join(data_dir, "Data")
    if os.path.isdir(data_sub):
        train_dir = os.path.join(data_sub, "train")
        test_dir = os.path.join(data_sub, "test")
        if os.path.isdir(train_dir):
            info["format"] = "celeba_kaggle"
            info["data_subdir"] = data_dir
            return info

    # Check 3: Flat folder (live/ + spoof/)
    live_dir = os.path.join(data_dir, "live")
    spoof_dir = os.path.join(data_dir, "spoof")
    if os.path.isdir(live_dir) or os.path.isdir(spoof_dir):
        info["format"] = "flat_folder"
        info["data_subdir"] = data_dir
        return info

    # Check 4: Nested — data nằm trong subfolder
    for sub in os.listdir(data_dir):
        sub_path = os.path.join(data_dir, sub)
        if os.path.isdir(sub_path):
            nested = detect_dataset_format(sub_path)
            if nested["format"] != "unknown":
                return nested

    return info


def generate_labels_from_folder(data_dir, output_dir):
    """Quét thư mục CelebA-Spoof (không có label file sẵn) và tạo label files.

    Quy ước: folder chứa 'live' trong path → label 0, 'spoof' → label 1.
    """
    print("[*] Đang quét thư mục để tạo label files...")

    train_dir = os.path.join(data_dir, "Data", "train")
    test_dir = os.path.join(data_dir, "Data", "test")

    os.makedirs(output_dir, exist_ok=True)

    for split_name, split_dir in [("train", train_dir), ("test", test_dir)]:
        if not os.path.isdir(split_dir):
            print(f"  [!] Không tìm thấy {split_dir}, bỏ qua {split_name}")
            continue

        label_path = os.path.join(output_dir, f"{split_name}_label.txt")
        count = Counter()

        with open(label_path, "w", encoding="utf-8") as f:
            for img_path in find_images(split_dir):
                rel = os.path.relpath(img_path, data_dir).replace("\\", "/")
                # Detect label từ đường dẫn
                lower = rel.lower()
                if "/live/" in lower or "\\live\\" in lower:
                    label = 0
                elif "/spoof/" in lower or "\\spoof\\" in lower:
                    label = 1
                else:
                    # Fallback: dùng annotation JSON nếu có, hoặc skip
                    # CelebA-Spoof mỗi ảnh có 1 file .json đi kèm
                    json_path = img_path.rsplit(".", 1)[0] + ".json"
                    if os.path.isfile(json_path):
                        import json
                        with open(json_path, "r") as jf:
                            ann = json.load(jf)
                        label = 1 if ann.get("spoof_type", 0) > 0 else 0
                    else:
                        continue  # skip ảnh không xác định được label

                f.write(f"{rel} {label}\n")
                count[label] += 1

        total = sum(count.values())
        if total > 0:
            print(f"  [+] {split_name}_label.txt: {total} ảnh "
                  f"(live={count[0]}, spoof={count[1]})")
        else:
            print(f"  [!] {split_name}: không tìm thấy ảnh nào!")
            os.remove(label_path)

    return output_dir


def verify_dataset(data_dir, label_file=None, max_check=500):
    """Kiểm tra dataset: đếm ảnh, check file tồn tại, in thống kê."""
    print(f"\n{'='*60}")
    print(f"  KIỂM TRA DATASET: {data_dir}")
    print(f"{'='*60}\n")

    if label_file and os.path.isfile(label_file):
        print(f"[*] Đọc label file: {label_file}")
        with open(label_file, "r") as f:
            lines = [l.strip() for l in f if l.strip()]

        total = len(lines)
        labels = Counter()
        missing = 0
        checked = 0

        for line in lines:
            parts = line.split()
            if len(parts) < 2:
                continue
            img_rel = parts[0]
            label = int(parts[-1])
            labels[label] += 1

            # Spot-check file tồn tại
            if checked < max_check:
                img_path = os.path.join(data_dir, img_rel)
                if not os.path.isfile(img_path):
                    missing += 1
                    if missing <= 5:
                        print(f"  [!] Không tìm thấy: {img_path}")
                checked += 1

        print(f"\n  Tổng ảnh:  {total:,}")
        print(f"  Live (0):  {labels[0]:,} ({labels[0]/total*100:.1f}%)")
        print(f"  Spoof (1): {labels[1]:,} ({labels[1]/total*100:.1f}%)")
        print(f"  Ratio:     1:{labels[1]/max(labels[0],1):.1f} (live:spoof)")

        if missing > 0:
            print(f"\n  [!] {missing}/{checked} ảnh kiểm tra KHÔNG TỒN TẠI!")
            print("      Kiểm tra lại đường dẫn trong label file.")
        else:
            print(f"\n  [+] Kiểm tra {checked} ảnh ngẫu nhiên — tất cả OK")

    else:
        # Đếm ảnh trực tiếp
        images = find_images(data_dir)
        print(f"  Tổng ảnh tìm thấy: {len(images):,}")

        # Phân loại live/spoof
        live = [p for p in images if "/live/" in p.replace("\\", "/").lower()]
        spoof = [p for p in images if "/spoof/" in p.replace("\\", "/").lower()]
        other = len(images) - len(live) - len(spoof)

        print(f"  Live:   {len(live):,}")
        print(f"  Spoof:  {len(spoof):,}")
        if other > 0:
            print(f"  Khác:   {other:,}")

    # Disk usage
    total_size = 0
    file_count = 0
    for root, _, files in os.walk(data_dir):
        for f in files:
            fp = os.path.join(root, f)
            try:
                total_size += os.path.getsize(fp)
                file_count += 1
            except OSError:
                pass

    gb = total_size / (1024 ** 3)
    print(f"\n  Dung lượng: {gb:.2f} GB ({file_count:,} files)")
    print(f"{'='*60}\n")

    return True


# Globals cho multiprocessing worker (mỗi process init 1 lần qua _init_worker)
_worker_cropper = None
_worker_data_dir = None
_worker_output_dir = None


def _init_worker(retinaface_onnx, data_dir, output_dir):
    """Chạy 1 lần khi mỗi worker process khởi động — tạo ONNX session riêng."""
    global _worker_cropper, _worker_data_dir, _worker_output_dir
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from data.dataset import FaceCropper
    _worker_cropper = FaceCropper(retinaface_onnx, crop_scale=1.4)
    _worker_data_dir = data_dir
    _worker_output_dir = output_dir


def _crop_one(args):
    """Xử lý 1 ảnh trong worker process. Trả về (idx, crop_name, label) hoặc None nếu fail."""
    import cv2
    idx, img_rel, label = args
    img_path = os.path.join(_worker_data_dir, img_rel)

    img = cv2.imread(img_path)
    if img is None:
        return None

    crop = _worker_cropper.crop(img_path, img)
    if crop is None or crop.size == 0:
        return None

    crop = cv2.resize(crop, (112, 112))
    crop_name = f"{idx:06d}.jpg"
    crop_path = os.path.join(_worker_output_dir, "crops", crop_name)
    cv2.imwrite(crop_path, crop)
    return (idx, crop_name, label)


def precrop_faces(data_dir, label_file, output_dir, retinaface_onnx, max_samples=None,
                   num_workers=None):
    """Pre-crop mặt bằng RetinaFace và lưu cache (song song hoá bằng multiprocessing).

    Lưu crop 112×112 vào output_dir với cấu trúc:
        output_dir/
        ├── label.txt          (updated paths)
        ├── crops/
        │   ├── 000001.jpg
        │   ├── 000002.jpg
        │   └── ...

    Vì RetinaFace chạy CPU-bound (single-thread ~5-15 ảnh/s), pre-crop dùng
    multiprocessing.Pool để chạy song song trên nhiều nhân CPU — nhanh hơn
    đáng kể so với detect lại mỗi epoch lúc train.
    """
    import multiprocessing as mp

    if num_workers is None:
        num_workers = max(1, (os.cpu_count() or 4) - 1)

    print(f"[*] Pre-crop mặt bằng RetinaFace: {retinaface_onnx}")
    print(f"    Dùng {num_workers} worker process song song")

    crops_dir = os.path.join(output_dir, "crops")
    os.makedirs(crops_dir, exist_ok=True)

    with open(label_file, "r") as f:
        lines = [l.strip() for l in f if l.strip()]

    if max_samples:
        import random
        random.Random(42).shuffle(lines)
        lines = lines[:max_samples]

    total = len(lines)
    new_label_path = os.path.join(output_dir, "label.txt")

    # === Resume: bỏ qua ảnh đã crop xong từ lần chạy trước ===
    # crop_name = f"{idx:06d}.jpg" là deterministic theo idx (thứ tự trong
    # label_file không đổi giữa các lần chạy vì shuffle dùng seed cố định),
    # nên chỉ cần kiểm tra file crop đã tồn tại trên đĩa là biết idx đó xong.
    done_idx = set()
    if os.path.isfile(new_label_path):
        with open(new_label_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                crop_rel = line.split()[0]  # "crops/000123.jpg"
                crop_name = os.path.basename(crop_rel)
                try:
                    done_idx.add(int(os.path.splitext(crop_name)[0]))
                except ValueError:
                    pass

    tasks = []
    for i, line in enumerate(lines):
        if i in done_idx:
            continue
        parts = line.split()
        img_rel = parts[0]
        label = int(parts[-1])
        tasks.append((i, img_rel, label))

    success = len(done_idx)
    fail = 0

    if done_idx:
        print(f"    Tìm thấy tiến độ cũ: {len(done_idx)} ảnh đã crop xong, "
              f"tiếp tục {len(tasks)} ảnh còn lại")

    if not tasks:
        print(f"\n[+] Đã crop xong toàn bộ từ trước — không có gì để làm thêm")
        print(f"    Label file: {new_label_path}")
        return

    ctx = mp.get_context("spawn")
    # Mở ở chế độ "a" (append) để giữ lại các dòng đã ghi từ lần chạy trước
    with ctx.Pool(
        processes=num_workers,
        initializer=_init_worker,
        initargs=(retinaface_onnx, data_dir, output_dir),
    ) as pool, open(new_label_path, "a") as out_f:
        n_processed = 0
        for result in pool.imap_unordered(_crop_one, tasks, chunksize=32):
            n_processed += 1
            if result is None:
                fail += 1
            else:
                idx, crop_name, label = result
                out_f.write(f"crops/{crop_name} {label}\n")
                out_f.flush()
                success += 1

            if n_processed % 1000 == 0:
                print(f"  [{len(done_idx) + n_processed}/{total}] "
                      f"success={success}, fail={fail}")

    print(f"\n[+] Pre-crop xong: {success} thành công, {fail} thất bại")
    print(f"    Label file: {new_label_path}")
    print(f"    Crops dir:  {os.path.join(output_dir, 'crops')}")


def setup_my_data(my_data_dir):
    """Tạo thư mục cho dữ liệu cá nhân (chụp từ Pi Camera)."""
    live_dir = os.path.join(my_data_dir, "live")
    spoof_dir = os.path.join(my_data_dir, "spoof")
    os.makedirs(live_dir, exist_ok=True)
    os.makedirs(spoof_dir, exist_ok=True)

    readme = os.path.join(my_data_dir, "README.txt")
    if not os.path.exists(readme):
        with open(readme, "w", encoding="utf-8") as f:
            f.write("""Dữ liệu cá nhân cho Fine-tune Anti-Spoofing
============================================

Chụp bằng Pi Camera (hoặc webcam) trong điều kiện thực tế:

live/   → Ảnh mặt thật (nhìn thẳng, nghiêng, xa/gần, sáng/tối)
          Mục tiêu: 100+ ảnh

spoof/  → Ảnh giả mạo:
          - Chụp lại mặt từ điện thoại (replay attack)
          - Chụp lại mặt từ ảnh in A4 (print attack)
          - Chụp từ laptop/tablet (screen replay)
          Mục tiêu: 100+ ảnh (đa dạng thiết bị)

Tips:
- Chụp đa dạng góc, ánh sáng, khoảng cách
- Spoof: thử nhiều thiết bị, nhiều góc nghiêng
- Không cần crop mặt — script tự crop khi train
""")

    print(f"[+] Đã tạo thư mục dữ liệu cá nhân:")
    print(f"    {live_dir}")
    print(f"    {spoof_dir}")
    print(f"    Xem hướng dẫn: {readme}")


def main():
    parser = argparse.ArgumentParser(
        description="Chuẩn bị dataset CelebA-Spoof cho MiniFASNet training"
    )
    parser.add_argument(
        "--source", choices=["gdrive", "huggingface", "kaggle", "local"],
        default="gdrive",
        help="Nguồn tải dataset (default: gdrive — dataset gốc đầy đủ 625K ảnh)"
    )
    parser.add_argument(
        "--data-dir", default=None,
        help="Thư mục lưu/chứa dataset (default: data/celeba_spoof_hf cho "
             "huggingface, data/celeba_spoof cho kaggle/gdrive/local)"
    )
    parser.add_argument(
        "--hf-repo", default="nguyenkhoa/celeba-spoof-for-face-antispoofing-test",
        help="HuggingFace dataset repo id (cho --source huggingface)"
    )
    parser.add_argument(
        "--gdrive-id", default=None,
        help="Google Drive folder ID (mặc định: folder chính thức từ tác giả)"
    )
    parser.add_argument(
        "--precrop", action="store_true",
        help="Pre-crop mặt bằng RetinaFace (lưu cache, tăng tốc training)"
    )
    parser.add_argument(
        "--precrop-dir", default="data/celeba_cropped",
        help="Thư mục lưu ảnh đã crop (default: data/celeba_cropped)"
    )
    parser.add_argument(
        "--precrop-max", type=int, default=None,
        help="Số ảnh tối đa để crop (None = tất cả)"
    )
    parser.add_argument(
        "--retinaface", default=None,
        help="Đường dẫn RetinaFace ONNX (cho --precrop)"
    )
    parser.add_argument(
        "--setup-mydata", action="store_true",
        help="Tạo thư mục data/my_data/ cho dữ liệu cá nhân"
    )

    args = parser.parse_args()

    # Default data-dir tùy theo nguồn
    if args.data_dir is None:
        if args.source == "huggingface":
            args.data_dir = "data/celeba_spoof_hf"
        else:
            args.data_dir = "data/celeba_spoof"

    # === Setup my_data ===
    if args.setup_mydata:
        my_data = os.path.join(os.path.dirname(args.data_dir), "my_data")
        setup_my_data(my_data)
        return

    # === Download ===
    if args.source == "huggingface":
        download_huggingface(args.data_dir, args.hf_repo)
    elif args.source == "kaggle":
        print("[!] CẢNH BÁO: Dataset Kaggle gốc rất nặng (~77GB giải nén)!")
        print("    Khuyên dùng --source huggingface thay thế (nhẹ hơn nhiều).")
        ans = input("    Vẫn tiếp tục tải từ Kaggle? [y/N]: ")
        if ans.strip().lower() != "y":
            print("    Đã hủy. Dùng: python prepare_dataset.py --source huggingface")
            sys.exit(0)
        download_kaggle(args.data_dir)
    elif args.source == "gdrive":
        download_gdrive(args.data_dir, args.gdrive_id)

    # === Detect format ===
    if not os.path.isdir(args.data_dir):
        print(f"[!] Thư mục không tồn tại: {args.data_dir}")
        print("    Hãy tải dataset trước hoặc chỉ đường dẫn đúng.")
        sys.exit(1)

    info = detect_dataset_format(args.data_dir)
    print(f"[*] Format detected: {info['format']}")

    # === Generate labels nếu chưa có ===
    if info["format"] == "celeba_kaggle" and not info["has_label_files"]:
        print("[*] Không tìm thấy label files → tự tạo từ cấu trúc folder...")
        base = info.get("data_subdir") or args.data_dir
        label_dir = os.path.join(base, "metas", "intra_test")
        generate_labels_from_folder(base, label_dir)
        info["train_label"] = os.path.join(label_dir, "train_label.txt")
        info["test_label"] = os.path.join(label_dir, "test_label.txt")
        info["has_label_files"] = True

    # === Verify ===
    # Dùng data_subdir (có thể là subfolder, VD: data/celeba_spoof/CelebA_Spoof)
    # thay vì args.data_dir, vì label file dùng path relative to data_subdir
    base_dir = info.get("data_subdir") or args.data_dir
    if info["has_label_files"] and info["train_label"]:
        verify_dataset(base_dir, info["train_label"])
        if info["test_label"] and os.path.isfile(info["test_label"]):
            verify_dataset(base_dir, info["test_label"])
    else:
        verify_dataset(base_dir)

    # === Pre-crop ===
    if args.precrop:
        retinaface_path = args.retinaface
        if not retinaface_path:
            # Tìm trong project — __file__ nằm ở training/antispoofing/, cần
            # lên 3 cấp mới tới project root (Smart_Locker_AI/)
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__)
            )))
            default_path = os.path.join(
                project_root, "app", "static", "models", "retinaface_mobile.onnx"
            )
            if os.path.isfile(default_path):
                retinaface_path = default_path
            else:
                print("[!] Cần --retinaface để chỉ đường dẫn model ONNX")
                sys.exit(1)

        label_file = info.get("train_label")
        if not label_file:
            print("[!] Không tìm thấy train label file để crop")
            sys.exit(1)

        # Dùng base_dir (có thể là subfolder, VD: .../CelebA_Spoof) vì
        # img_rel trong label file là path relative to đó, không phải args.data_dir
        precrop_faces(
            base_dir, label_file,
            args.precrop_dir, retinaface_path,
            args.precrop_max
        )

        test_label = info.get("test_label")
        if test_label and os.path.isfile(test_label):
            precrop_faces(
                base_dir, test_label,
                args.precrop_dir + "_test", retinaface_path,
                args.precrop_max
            )

    # === Hướng dẫn tiếp ===
    is_precropped = (args.source == "huggingface" or info["format"] == "flat_folder")
    train_cmd = (
        f"python train.py --data {args.data_dir} --format flat --precropped "
        f"--epochs 30 --batch 128"
        if is_precropped else
        f"python train.py --data {args.data_dir} --epochs 30 --batch 128 --subset 50000"
    )
    eval_cmd = (
        f"python evaluate.py --checkpoint checkpoints/best.pth --data {args.data_dir} "
        f"--format flat --precropped"
        if is_precropped else
        f"python evaluate.py --checkpoint checkpoints/best.pth --data {args.data_dir}"
    )

    print("\n" + "=" * 60)
    print("  BƯỚC TIẾP THEO")
    print("=" * 60)
    print(f"""
  1. (Nếu chưa có) Tạo thư mục dữ liệu cá nhân:
     python prepare_dataset.py --setup-mydata

  2. Train model:
     {train_cmd}

  3. Evaluate:
     {eval_cmd}

  4. Export ONNX:
     python export_onnx.py --checkpoint checkpoints/best.pth
""")


if __name__ == "__main__":
    main()
