"""
WIDER FACE dataset loader cho RetinaFace training.

Annotation format (RetinaFace-style label.txt):
    # image_path.jpg
    x1 y1 x2 y2 lm1x lm1y lm2x lm2y lm3x lm3y lm4x lm4y lm5x lm5y 1
    x1 y1 x2 y2 lm1x lm1y lm2x lm2y lm3x lm3y lm4x lm4y lm5x lm5y 1
    # next_image.jpg
    ...

Nếu landmark = -1 → face không có landmark annotation.

Download:
    1. WIDER FACE images: http://shuoyang1213.me/WIDERFACE/
    2. RetinaFace annotations (with landmarks):
       https://github.com/biubug6/Pytorch_Retinaface → data/widerface/
       hoặc InsightFace retinaface/ repo
"""

import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


# ── Augmentation helpers ────────────────────────────────────


def _intersect(box_a, box_b):
    """Area of intersection giữa box_a [N,4] và box_b [4]."""
    max_xy = np.minimum(box_a[:, 2:], box_b[2:])
    min_xy = np.maximum(box_a[:, :2], box_b[:2])
    inter = np.clip(max_xy - min_xy, 0, None)
    return inter[:, 0] * inter[:, 1]


def _jaccard_numpy(box_a, box_b):
    """IoU giữa box_a [N,4] và single box_b [4]."""
    inter = _intersect(box_a, box_b)
    area_a = (box_a[:, 2] - box_a[:, 0]) * (box_a[:, 3] - box_a[:, 1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return inter / (area_a + area_b - inter)


def _random_crop(img, boxes, landmarks, labels, img_dim):
    """Random crop ảnh, giữ lại face có IoU > 0.3 với crop region.

    Returns:
        img_cropped, boxes, landmarks, labels — hoặc None nếu crop không hợp lệ.
    """
    h, w, _ = img.shape

    # Nếu ảnh nhỏ hơn img_dim, pad trước
    if max(h, w) < img_dim:
        pad_h = max(0, img_dim - h)
        pad_w = max(0, img_dim - w)
        img = cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)
        h, w, _ = img.shape

    # Thử crop tối đa 250 lần
    for _ in range(250):
        # Random scale cho crop region
        short_side = min(h, w)
        crop_size = random.choice([
            short_side,
            int(short_side * 0.9),
            int(short_side * 0.75),
            int(short_side * 0.6),
            img_dim,
        ])
        crop_size = max(crop_size, img_dim)

        if w >= crop_size and h >= crop_size:
            x1 = random.randint(0, w - crop_size)
            y1 = random.randint(0, h - crop_size)
        else:
            continue

        crop_box = np.array([x1, y1, x1 + crop_size, y1 + crop_size], dtype=np.float32)

        # Tính IoU giữa face boxes và crop region
        ious = _jaccard_numpy(boxes, crop_box)

        # Giữ faces có center nằm trong crop region
        centers = (boxes[:, :2] + boxes[:, 2:]) / 2.0
        mask = (
            (centers[:, 0] > x1) & (centers[:, 0] < x1 + crop_size) &
            (centers[:, 1] > y1) & (centers[:, 1] < y1 + crop_size)
        )

        if not mask.any():
            continue

        # Crop image
        img_crop = img[y1:y1 + crop_size, x1:x1 + crop_size]
        boxes_crop = boxes[mask].copy()
        landmarks_crop = landmarks[mask].copy()
        labels_crop = labels[mask].copy()

        # Adjust coordinates
        boxes_crop[:, 0::2] -= x1
        boxes_crop[:, 1::2] -= y1
        boxes_crop[:, 0::2] = np.clip(boxes_crop[:, 0::2], 0, crop_size)
        boxes_crop[:, 1::2] = np.clip(boxes_crop[:, 1::2], 0, crop_size)

        # Adjust landmarks (skip invalid = -1)
        valid_ldm = landmarks_crop > 0
        landmarks_crop[:, 0::2] -= x1
        landmarks_crop[:, 1::2] -= y1
        landmarks_crop[~valid_ldm] = -1

        # Filter tiny faces (< 4px)
        bw = boxes_crop[:, 2] - boxes_crop[:, 0]
        bh = boxes_crop[:, 3] - boxes_crop[:, 1]
        keep = (bw > 4) & (bh > 4)
        if not keep.any():
            continue

        return img_crop, boxes_crop[keep], landmarks_crop[keep], labels_crop[keep]

    return None


def _random_horizontal_flip(img, boxes, landmarks):
    """Random horizontal flip (50% chance)."""
    if random.random() < 0.5:
        return img, boxes, landmarks

    _, w, _ = img.shape
    img = img[:, ::-1].copy()

    boxes_flip = boxes.copy()
    boxes_flip[:, 0::2] = w - boxes[:, 2::-2]  # swap x1, x2

    # Flip landmarks x-coords, giữ nguyên invalid (-1)
    ldm = landmarks.copy()
    valid = ldm > 0
    ldm[:, 0::2] = w - ldm[:, 0::2]  # flip tất cả x
    ldm[~valid] = -1                   # reset invalid về -1

    # Swap landmark pairs: left_eye ↔ right_eye, left_mouth ↔ right_mouth
    # Order: left_eye(0,1), right_eye(2,3), nose(4,5), left_mouth(6,7), right_mouth(8,9)
    ldm_out = ldm.copy()
    ldm_out[:, 0:2] = ldm[:, 2:4]    # right_eye → left_eye position
    ldm_out[:, 2:4] = ldm[:, 0:2]    # left_eye → right_eye position
    ldm_out[:, 6:8] = ldm[:, 8:10]   # right_mouth → left_mouth position
    ldm_out[:, 8:10] = ldm[:, 6:8]   # left_mouth → right_mouth position

    return img, boxes_flip, ldm_out


def _color_distort(img):
    """Random brightness, contrast, saturation."""
    img = img.astype(np.float32)

    # Brightness ±32
    if random.random() < 0.5:
        delta = random.uniform(-32, 32)
        img += delta

    # Contrast [0.5, 1.5]
    if random.random() < 0.5:
        alpha = random.uniform(0.5, 1.5)
        img *= alpha

    return np.clip(img, 0, 255).astype(np.uint8)


# ── Preprocessing pipeline ──────────────────────────────────


class preprocess:
    """Augmentation pipeline cho training RetinaFace.

    1. Random crop (giữ face, resize về img_dim)
    2. Color distort
    3. Random horizontal flip
    4. Normalize (subtract BGR mean)
    5. HWC → CHW tensor
    """

    def __init__(self, img_dim=640):
        self.img_dim = img_dim
        self.rgb_mean = np.array([104.0, 117.0, 123.0], dtype=np.float32)

    def __call__(self, img, targets):
        """
        Args:
            img: BGR uint8 [H, W, 3]
            targets: np.array [N, 15] — x1,y1,x2,y2, lm×10, label
        Returns:
            img_tensor [3, img_dim, img_dim], target_tensor [N, 15]
        """
        if targets.size == 0:
            # Ảnh không có face → resize + normalize
            img = cv2.resize(img, (self.img_dim, self.img_dim))
            img = img.astype(np.float32) - self.rgb_mean
            img = img.transpose(2, 0, 1)
            return torch.from_numpy(img), torch.zeros(0, 15)

        boxes = targets[:, :4].copy()
        landmarks = targets[:, 4:14].copy()
        labels = targets[:, 14].copy()

        # Random crop
        result = _random_crop(img, boxes, landmarks, labels, self.img_dim)
        if result is not None:
            img, boxes, landmarks, labels = result

        # Resize về img_dim × img_dim
        h, w, _ = img.shape
        img = cv2.resize(img, (self.img_dim, self.img_dim))
        scale_x = self.img_dim / w
        scale_y = self.img_dim / h

        boxes[:, 0::2] *= scale_x
        boxes[:, 1::2] *= scale_y
        valid_ldm = landmarks > 0
        landmarks[:, 0::2] *= scale_x
        landmarks[:, 1::2] *= scale_y
        landmarks[~valid_ldm] = -1

        # Color distort
        img = _color_distort(img)

        # Horizontal flip
        img, boxes, landmarks = _random_horizontal_flip(img, boxes, landmarks)

        # Normalize to [0,1] relative coords
        boxes[:, 0::2] /= self.img_dim
        boxes[:, 1::2] /= self.img_dim
        valid_ldm = landmarks > 0
        # Chia toàn bộ rồi reset invalid (tránh numpy boolean indexing copy bug)
        landmarks[:, 0::2] /= self.img_dim
        landmarks[:, 1::2] /= self.img_dim
        landmarks[~valid_ldm] = -1

        # Subtract mean + HWC → CHW
        img = img.astype(np.float32) - self.rgb_mean
        img = img.transpose(2, 0, 1).copy()

        # Combine targets: [x1, y1, x2, y2, lm×10, label]
        labels = np.ones(len(boxes), dtype=np.float32)
        targets_out = np.hstack([
            boxes, landmarks, labels[:, np.newaxis]
        ])

        return torch.from_numpy(img), torch.from_numpy(targets_out)


class preprocess_val:
    """Transform cho validation — CHỈ resize + normalize, KHÔNG random crop/
    flip/color jitter. Cần thiết để đo val loss ổn định, có thể so sánh
    được giữa các epoch (augment ngẫu nhiên sẽ làm val loss nhiễu vô nghĩa).

    Output format giống hệt `preprocess` (train) để dùng chung MultiBoxLoss.
    """

    def __init__(self, img_dim=640):
        self.img_dim = img_dim
        self.rgb_mean = np.array([104.0, 117.0, 123.0], dtype=np.float32)

    def __call__(self, img, targets):
        h, w, _ = img.shape
        img_r = cv2.resize(img, (self.img_dim, self.img_dim))

        if targets.size == 0:
            img_out = img_r.astype(np.float32) - self.rgb_mean
            img_out = img_out.transpose(2, 0, 1).copy()
            return torch.from_numpy(img_out), torch.zeros(0, 15)

        boxes = targets[:, :4].copy()
        landmarks = targets[:, 4:14].copy()
        labels = np.ones(len(boxes), dtype=np.float32)

        scale_x = self.img_dim / w
        scale_y = self.img_dim / h

        boxes[:, 0::2] *= scale_x
        boxes[:, 1::2] *= scale_y
        boxes[:, 0::2] /= self.img_dim
        boxes[:, 1::2] /= self.img_dim

        valid_ldm = landmarks > 0
        landmarks[:, 0::2] *= scale_x
        landmarks[:, 1::2] *= scale_y
        landmarks[:, 0::2] /= self.img_dim
        landmarks[:, 1::2] /= self.img_dim
        landmarks[~valid_ldm] = -1

        img_out = img_r.astype(np.float32) - self.rgb_mean
        img_out = img_out.transpose(2, 0, 1).copy()

        targets_out = np.hstack([boxes, landmarks, labels[:, np.newaxis]])
        return torch.from_numpy(img_out), torch.from_numpy(targets_out)


# ── Dataset ─────────────────────────────────────────────────


class WiderFaceDataset(Dataset):
    """WIDER FACE dataset với RetinaFace annotations.

    Cấu trúc thư mục mong đợi:
        data/
        ├── WIDER_train/images/        ← ảnh gốc
        ├── WIDER_val/images/
        ├── train/label.txt            ← RetinaFace annotation (with landmarks)
        └── val/label.txt

    Annotation format thực tế (biubug6/Pytorch_Retinaface style, mỗi dòng = 1 mặt):
        # 0--Parade/0_Parade_marchingband_1_849.jpg
        449 330 122 149 488.9 373.6 0.0 542.1 376.4 0.0 515.0 412.8 0.0 485.2 425.9 0.0 538.4 431.5 0.0 0.82
        ↑bbox: x,y,w,h    ↑landmark: (x,y,visibility) × 5              ↑blur/score

    Landmark invalid (không annotate được) đánh dấu bằng -1.0 ở cả 3 giá trị.
        ...
    """

    def __init__(self, label_path, img_dir, preproc=None):
        """
        Args:
            label_path: đường dẫn tới label.txt
            img_dir: thư mục chứa ảnh (WIDER_train/images hoặc WIDER_val/images)
            preproc: augmentation pipeline (instance của class `preprocess`)
        """
        self.img_dir = img_dir
        self.preproc = preproc
        self.imgs = []
        self.targets = []

        self._parse_annotations(label_path)
        print(f"[WiderFaceDataset] Loaded {len(self.imgs)} images from {label_path}")

    def _parse_annotations(self, path):
        """Parse RetinaFace-style label.txt (biubug6/Pytorch_Retinaface format).

        Mỗi dòng annotation có 20 giá trị:
            x, y, w, h,                                    ← bbox (top-left + kích thước)
            lm1x, lm1y, v1, lm2x, lm2y, v2, ..., lm5x, lm5y, v5,  ← 5 landmarks + visibility
            score                                          ← blur/confidence score (bỏ qua)

        Landmark invalid được đánh dấu bằng -1.0 (không phải NaN).
        Chuyển đổi sang format nội bộ: [x1, y1, x2, y2, lm1x..lm5y, label=1.0]
        """
        with open(path, "r") as f:
            lines = [l.strip() for l in f.readlines()]

        idx = 0
        while idx < len(lines):
            line = lines[idx]
            if line.startswith("#"):
                img_path = line[2:].strip()
                idx += 1
                faces = []
                while idx < len(lines) and not lines[idx].startswith("#"):
                    if lines[idx]:
                        vals = list(map(float, lines[idx].split()))

                        if len(vals) >= 19:
                            # Format chuẩn: x,y,w,h + 5×(lx,ly,vis) [+ score]
                            x, y, w, h = vals[0], vals[1], vals[2], vals[3]

                            # Bỏ qua box suy biến (w hoặc h <= 0) — lỗi thường gặp trong WIDER FACE
                            if w <= 0 or h <= 0:
                                idx += 1
                                continue

                            x1, y1, x2, y2 = x, y, x + w, y + h

                            # Lấy 5 landmark (x, y), bỏ cột visibility thứ 3
                            ldm_block = vals[4:19]  # 15 giá trị: (lx,ly,vis) × 5
                            ldm = []
                            for i in range(5):
                                lx, ly = ldm_block[i * 3], ldm_block[i * 3 + 1]
                                ldm.extend([lx, ly])  # giữ nguyên -1 nếu invalid

                            faces.append([x1, y1, x2, y2] + ldm + [1.0])

                        elif len(vals) >= 4:
                            # Fallback: chỉ có bbox x,y,w,h, không có landmark
                            x, y, w, h = vals[0], vals[1], vals[2], vals[3]
                            if w <= 0 or h <= 0:
                                idx += 1
                                continue
                            x1, y1, x2, y2 = x, y, x + w, y + h
                            ldm = [-1.0] * 10
                            faces.append([x1, y1, x2, y2] + ldm + [1.0])
                    idx += 1

                if faces:
                    self.imgs.append(img_path)
                    self.targets.append(np.array(faces, dtype=np.float32))
            else:
                idx += 1

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, index):
        img_path = os.path.join(self.img_dir, self.imgs[index])
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Không đọc được ảnh: {img_path}")

        target = self.targets[index].copy()

        if self.preproc is not None:
            img, target = self.preproc(img, target)

        return img, target


# ── Collate function ─────────────────────────────────────────


def detection_collate(batch):
    """Custom collate — targets có số face khác nhau mỗi ảnh.

    Returns:
        imgs: Tensor [B, 3, H, W]
        targets: list of Tensor [Ni, 15]
    """
    imgs = []
    targets = []
    for img, tgt in batch:
        imgs.append(img)
        targets.append(tgt)
    return torch.stack(imgs, 0), targets
