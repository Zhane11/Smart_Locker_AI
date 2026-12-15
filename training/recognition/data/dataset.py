"""
Face recognition dataset loader.

Hỗ trợ 2 formats:
    1. Folder-based (CASIA-WebFace style):
        data/
        ├── 0000001/       ← mỗi folder = 1 identity
        │   ├── 001.jpg
        │   ├── 002.jpg
        │   └── ...
        ├── 0000002/
        └── ...

    2. MXNet RecordIO (InsightFace format):
        data/
        ├── train.rec
        ├── train.idx
        └── property      ← chứa num_classes

Download CASIA-WebFace:
    - Kaggle: search "CASIA-WebFace" (cleaned version ~490K images, ~10K identities)
    - InsightFace: https://github.com/deepinsight/insightface/tree/master/recognition
"""

import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image


# ── Augmentation for face recognition ────────────────────────


def get_train_transforms(img_size=112):
    """Training augmentation cho face recognition.

    Nhẹ hơn detection augmentation — chỉ cần:
    - Random horizontal flip
    - Nhẹ color jitter
    - Normalize
    """
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(
            brightness=0.125,
            contrast=0.125,
            saturation=0.125,
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5, 0.5, 0.5],
            std=[0.5, 0.5, 0.5],
        ),
    ])


def get_val_transforms(img_size=112):
    """Validation — chỉ resize + normalize."""
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5, 0.5, 0.5],
            std=[0.5, 0.5, 0.5],
        ),
    ])


# ── Dataset ──────────────────────────────────────────────────


class FaceDataset(Dataset):
    """Folder-based face recognition dataset.

    Mỗi subfolder trong root = 1 identity.
    Tự động gán label 0, 1, 2, ... theo thứ tự sorted folder names.

    Args:
        root: thư mục chứa identity folders
        transform: torchvision transforms
        min_images: bỏ qua identity có ít hơn min_images ảnh (default: 1)
    """

    EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    def __init__(self, root, transform=None, min_images=1):
        self.root = root
        self.transform = transform
        self.samples = []  # list of (path, label)
        self.num_classes = 0

        self._scan_folders(min_images)
        print(f"[FaceDataset] {len(self.samples)} images, "
              f"{self.num_classes} identities from {root}")

    def _scan_folders(self, min_images):
        """Scan identity folders."""
        folders = sorted([
            d for d in os.listdir(self.root)
            if os.path.isdir(os.path.join(self.root, d))
        ])

        label = 0
        for folder in folders:
            folder_path = os.path.join(self.root, folder)
            images = [
                f for f in os.listdir(folder_path)
                if os.path.splitext(f)[1].lower() in self.EXTENSIONS
            ]

            if len(images) < min_images:
                continue

            for img_name in images:
                self.samples.append((
                    os.path.join(folder_path, img_name),
                    label,
                ))
            label += 1

        self.num_classes = label

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]

        # Load ảnh bằng PIL (RGB)
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            # Fallback: ảnh lỗi → random khác
            return self[random.randint(0, len(self) - 1)]

        if self.transform is not None:
            img = self.transform(img)

        return img, label


# ── MXNet RecordIO loader (optional) ─────────────────────────


class MXFaceDataset(Dataset):
    """InsightFace MXNet RecordIO dataset loader.

    Dùng khi download dataset từ InsightFace ở format .rec/.idx.
    Cần cài: pip install mxnet (chỉ để đọc file, không dùng cho training).

    Nếu không muốn cài mxnet, dùng script convert_mxrec_to_folder() bên dưới
    để extract ra folder structure rồi dùng FaceDataset.
    """

    def __init__(self, rec_path, transform=None):
        import mxnet as mx

        self.transform = transform

        idx_path = rec_path.replace(".rec", ".idx")
        self.record = mx.recordio.MXIndexedRecordIO(idx_path, rec_path, "r")

        # Đọc header
        header, _ = mx.recordio.unpack(self.record.read_idx(0))
        self.num_classes = int(header.label[0])
        self.num_samples = int(header.label[1]) if len(header.label) > 1 else 0

        # Property file
        prop_path = os.path.join(os.path.dirname(rec_path), "property")
        if os.path.exists(prop_path):
            with open(prop_path, "r") as f:
                self.num_classes = int(f.read().strip().split(",")[0])

        # Index range: 1 → num_samples (0 is header)
        if self.num_samples == 0:
            self.num_samples = len(self.record.keys) - 1

        print(f"[MXFaceDataset] {self.num_samples} images, "
              f"{self.num_classes} classes")

    def __len__(self):
        return self.num_samples

    def __getitem__(self, index):
        import mxnet as mx

        header, img_bytes = mx.recordio.unpack(self.record.read_idx(index + 1))
        label = int(header.label)

        img = mx.image.imdecode(img_bytes).asnumpy()  # RGB
        img = Image.fromarray(img)

        if self.transform is not None:
            img = self.transform(img)

        return img, label


def convert_mxrec_to_folder(rec_path, output_dir):
    """Convert MXNet RecordIO → folder structure.

    Dùng 1 lần để extract dataset, sau đó dùng FaceDataset.

    Usage:
        python -c "
        from recognition.data.dataset import convert_mxrec_to_folder
        convert_mxrec_to_folder('data/train.rec', 'data/casia_folder')
        "
    """
    import mxnet as mx
    from tqdm import tqdm

    idx_path = rec_path.replace(".rec", ".idx")
    record = mx.recordio.MXIndexedRecordIO(idx_path, rec_path, "r")

    header, _ = mx.recordio.unpack(record.read_idx(0))
    n = len(record.keys) - 1

    os.makedirs(output_dir, exist_ok=True)

    for i in tqdm(range(1, n + 1), desc="Extracting"):
        try:
            header, img_bytes = mx.recordio.unpack(record.read_idx(i))
            label = int(header.label)
            label_dir = os.path.join(output_dir, f"{label:07d}")
            os.makedirs(label_dir, exist_ok=True)

            img_path = os.path.join(label_dir, f"{i:08d}.jpg")
            with open(img_path, "wb") as f:
                f.write(img_bytes)
        except Exception as e:
            print(f"Skip index {i}: {e}")
