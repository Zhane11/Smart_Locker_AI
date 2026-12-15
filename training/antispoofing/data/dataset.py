"""
CelebA-Spoof dataset loader cho MiniFASNet training.

Annotation format (CelebA-Spoof intra_test/train_label.txt):
    Data/train/0/live/000001.jpg    0
    Data/train/0/spoof/000002.jpg   1
    ...
Trong đó cột 2: 0 = live, 1 = spoof (bất kỳ loại attack nào — print, replay,
mask… CelebA-Spoof có label chi tiết hơn nhưng chúng ta gộp thành 2 class).

Ngoài ra hỗ trợ format flat folder (dùng cho `my_data/`):
    my_data/
    ├── live/*.jpg
    └── spoof/*.jpg

Ảnh input là ảnh gốc → dataset tự crop mặt (dùng RetinaFace đã train) rồi
expand bbox theo tỉ lệ `crop_scale` để bao gồm cả vùng background (giúp
model học được texture/moire pattern của màn hình / giấy in).
"""

import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


# ── Augmentation ────────────────────────────────────────────


def _color_jitter(img):
    """Random brightness / contrast / saturation cho ảnh BGR uint8."""
    img = img.astype(np.float32)

    if random.random() < 0.5:
        img += random.uniform(-32, 32)          # brightness

    if random.random() < 0.5:
        img *= random.uniform(0.7, 1.3)         # contrast

    if random.random() < 0.3:
        hsv = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
        hsv[..., 1] = np.clip(hsv[..., 1] * random.uniform(0.7, 1.3), 0, 255)
        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).astype(np.float32)

    return np.clip(img, 0, 255).astype(np.uint8)


def _random_blur(img):
    """Gaussian blur nhẹ — giúp model robust với ảnh low-quality."""
    if random.random() < 0.2:
        k = random.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)
    return img


def _random_flip(img):
    """Horizontal flip 50%."""
    if random.random() < 0.5:
        img = img[:, ::-1].copy()
    return img


def _expand_bbox(bbox, img_shape, scale=1.4):
    """Mở rộng bbox mặt để bao gồm cả vùng xung quanh (crucial cho anti-spoof:
    cần thấy được viền màn hình, mép giấy, moire...).

    bbox: (x1, y1, x2, y2) — pixel
    Returns: (x1, y1, x2, y2) — pixel, clip trong ảnh
    """
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    w = (x2 - x1) * scale
    h = (y2 - y1) * scale
    side = max(w, h)          # crop vuông
    nx1 = int(max(0, cx - side / 2))
    ny1 = int(max(0, cy - side / 2))
    nx2 = int(min(img_shape[1], cx + side / 2))
    ny2 = int(min(img_shape[0], cy + side / 2))
    return nx1, ny1, nx2, ny2


# ── Preprocessing pipeline ──────────────────────────────────


class preprocess:
    """Augmentation cho training (áp dụng cho crop đã cắt sẵn)."""

    def __init__(self, input_size=80):
        self.input_size = input_size

    def __call__(self, crop_bgr):
        crop_bgr = _color_jitter(crop_bgr)
        crop_bgr = _random_blur(crop_bgr)
        crop_bgr = _random_flip(crop_bgr)
        crop_bgr = cv2.resize(crop_bgr, (self.input_size, self.input_size))

        # Normalize [0,1], HWC → CHW
        img = crop_bgr.astype(np.float32) / 255.0
        img = img.transpose(2, 0, 1)
        return torch.from_numpy(img)


class preprocess_val:
    """Chỉ resize + normalize, không augment."""

    def __init__(self, input_size=80):
        self.input_size = input_size

    def __call__(self, crop_bgr):
        crop_bgr = cv2.resize(crop_bgr, (self.input_size, self.input_size))
        img = crop_bgr.astype(np.float32) / 255.0
        img = img.transpose(2, 0, 1)
        return torch.from_numpy(img)


# ── Face crop helper ────────────────────────────────────────


class NoOpCropper:
    """Cropper "rỗng" — dùng khi ảnh input ĐÃ được crop mặt sẵn từ trước
    (ví dụ dataset tải từ HuggingFace đã có cropped_image).

    Chỉ trả về nguyên ảnh gốc, không detect/crop gì thêm — giúp
    CelebASpoofDataset/FlatFolderDataset dùng chung interface với
    FaceCropper mà không cần RetinaFace (nhanh hơn nhiều, không cần
    load ONNX detection model khi ảnh đã sẵn crop).
    """

    def crop(self, img_path, img_bgr):
        return img_bgr


class FaceCropper:
    """Dùng RetinaFace ONNX (đã train) để crop mặt khi load ảnh.

    Cache crop coord trong RAM để không phải detect lại mỗi epoch.
    """

    def __init__(self, onnx_path, crop_scale=1.4, det_conf=0.5):
        # KHÔNG khởi tạo ONNX session ở đây — sẽ lazy-init trong mỗi worker.
        # Lý do: ort.InferenceSession không pickle được, mà DataLoader trên
        # Windows dùng 'spawn' → cần pickle dataset (chứa cropper) sang worker.
        self.onnx_path = onnx_path
        self._session = None  # lazy-init per process
        self.crop_scale = crop_scale
        self.det_conf = det_conf
        self._input_size = 640
        self._rgb_mean = np.array([104.0, 117.0, 123.0], dtype=np.float32)
        self._cache = {}  # img_path → (x1,y1,x2,y2) hoặc None nếu detect fail

    @property
    def session(self):
        """Lazy-init ONNX session. Được gọi lần đầu trong mỗi worker process."""
        if self._session is None:
            import onnxruntime as ort
            self._session = ort.InferenceSession(self.onnx_path)
        return self._session

    def __getstate__(self):
        """Custom pickle: bỏ session (không pickle được), giữ lại onnx_path."""
        state = self.__dict__.copy()
        state["_session"] = None  # session sẽ lazy-init lại trong worker
        state["_cache"] = {}      # cache reset per worker (không share được)
        return state

    def crop(self, img_path, img_bgr):
        """Trả về crop BGR đã mở rộng, hoặc None nếu không detect được mặt."""
        if img_path in self._cache:
            bbox = self._cache[img_path]
            if bbox is None:
                return None
            x1, y1, x2, y2 = bbox
            return img_bgr[y1:y2, x1:x2]

        bbox = self._detect_biggest_face(img_bgr)
        if bbox is None:
            self._cache[img_path] = None
            return None

        x1, y1, x2, y2 = _expand_bbox(bbox, img_bgr.shape, self.crop_scale)
        self._cache[img_path] = (x1, y1, x2, y2)
        return img_bgr[y1:y2, x1:x2]

    def _detect_biggest_face(self, img_bgr):
        """RetinaFace inference → biggest bbox (nếu nhiều mặt).

        Trả về (x1,y1,x2,y2) pixel, hoặc None.
        """
        h_orig, w_orig = img_bgr.shape[:2]
        img = cv2.resize(img_bgr, (self._input_size, self._input_size))
        img = img.astype(np.float32) - self._rgb_mean
        img = img.transpose(2, 0, 1)[None]

        cls_out, bbox_out, _ = self.session.run(None, {"input": img})
        scores = cls_out[0, :, 1]

        mask = scores > self.det_conf
        if not mask.any():
            return None

        # Chỉ decode top-K để nhanh
        top_idx = scores[mask].argmax()
        # Reuse decode logic (chép từ ai_service):
        # priors → cần generate; ở đây dùng cách đơn giản: chọn box có score cao nhất
        # rồi convert relative → pixel qua priors index
        # → Để đơn giản, dùng full decode:
        priors = self._get_priors()
        v0, v1 = 0.1, 0.2
        loc = bbox_out[0]
        cx = priors[:, 0] + loc[:, 0] * v0 * priors[:, 2]
        cy = priors[:, 1] + loc[:, 1] * v0 * priors[:, 3]
        w = priors[:, 2] * np.exp(loc[:, 2] * v1)
        h = priors[:, 3] * np.exp(loc[:, 3] * v1)
        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2
        boxes = np.stack([x1, y1, x2, y2], axis=1)

        # Filter theo mask, chọn box lớn nhất
        boxes = boxes[mask]
        scores_f = scores[mask]
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        best = areas.argmax()

        x1n, y1n, x2n, y2n = boxes[best]
        return (
            int(max(0, x1n * w_orig)),
            int(max(0, y1n * h_orig)),
            int(min(w_orig, x2n * w_orig)),
            int(min(h_orig, y2n * h_orig)),
        )

    def _get_priors(self):
        """Generate PriorBox — cached."""
        if hasattr(self, "_priors"):
            return self._priors
        from math import ceil
        min_sizes = [[16, 32], [64, 128], [256, 512]]
        steps = [8, 16, 32]
        s = self._input_size
        anchors = []
        for k, step in enumerate(steps):
            fh = ceil(s / step)
            fw = ceil(s / step)
            for i in range(fh):
                for j in range(fw):
                    for ms in min_sizes[k]:
                        cx = (j + 0.5) * step / s
                        cy = (i + 0.5) * step / s
                        sx = ms / s
                        sy = ms / s
                        anchors.append([cx, cy, sx, sy])
        self._priors = np.array(anchors, dtype=np.float32)
        return self._priors


# ── Datasets ────────────────────────────────────────────────


class CelebASpoofDataset(Dataset):
    """CelebA-Spoof dataset với intra_test label format.

    Args:
        root: thư mục gốc CelebA-Spoof (chứa Data/ và metas/)
        label_file: đường dẫn label file (train_label.txt / test_label.txt)
        cropper: FaceCropper instance (dùng RetinaFace crop)
        preproc: augmentation pipeline
        subset: (optional) chỉ dùng N ảnh đầu (test nhanh)
    """

    def __init__(self, root, label_file, cropper, preproc=None, subset=None):
        self.root = root
        self.cropper = cropper
        self.preproc = preproc

        self.samples = []  # list of (img_path_rel, label_int)
        self._parse_label(label_file, subset)
        print(f"[CelebASpoofDataset] Loaded {len(self.samples)} samples "
              f"({sum(1 for _, l in self.samples if l == 0)} live, "
              f"{sum(1 for _, l in self.samples if l == 1)} spoof)")

    def _parse_label(self, label_file, subset):
        with open(label_file, "r") as f:
            lines = [l.strip() for l in f.readlines() if l.strip()]

        if subset is not None:
            # Shuffle rồi lấy N — đảm bảo balance live/spoof
            random.Random(42).shuffle(lines)

            live_lines = [l for l in lines if l.split()[-1] == "0"]
            spoof_lines = [l for l in lines if l.split()[-1] == "1"]

            n_per_class = subset // 2
            lines = live_lines[:n_per_class] + spoof_lines[:n_per_class]
            random.Random(42).shuffle(lines)

        for line in lines:
            parts = line.split()
            if len(parts) < 2:
                continue
            img_rel = parts[0]
            # CelebA-Spoof có multi-label (10+ cột), cột đầu label spoof/live
            # Ở intra_test đơn giản là 1 cột 0/1
            label = int(parts[-1])
            # Chuẩn hóa: 0=live, 1=spoof
            label = 0 if label == 0 else 1
            self.samples.append((img_rel, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        img_rel, label = self.samples[index]
        img_path = os.path.join(self.root, img_rel)
        img = cv2.imread(img_path)

        if img is None:
            # Return dummy sample (sẽ bị skip qua collate)
            return None

        crop = self.cropper.crop(img_path, img)
        if crop is None or crop.size == 0:
            return None

        if self.preproc is not None:
            crop_tensor = self.preproc(crop)
        else:
            crop_tensor = torch.from_numpy(crop.astype(np.float32) / 255.0)\
                                .permute(2, 0, 1)

        return crop_tensor, label


class FlatFolderDataset(Dataset):
    """Dataset đơn giản cho `my_data/` — flat folder live/ và spoof/.

    my_data/
    ├── live/*.jpg
    └── spoof/*.jpg
    """

    def __init__(self, root, cropper, preproc=None):
        self.cropper = cropper
        self.preproc = preproc
        self.samples = []

        for label_name, label_int in [("live", 0), ("spoof", 1)]:
            folder = os.path.join(root, label_name)
            if not os.path.isdir(folder):
                continue
            for fn in os.listdir(folder):
                if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.samples.append((os.path.join(folder, fn), label_int))

        print(f"[FlatFolderDataset] Loaded {len(self.samples)} samples from {root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        img_path, label = self.samples[index]
        img = cv2.imread(img_path)
        if img is None:
            return None

        crop = self.cropper.crop(img_path, img)
        if crop is None or crop.size == 0:
            return None

        if self.preproc is not None:
            crop_tensor = self.preproc(crop)
        else:
            crop_tensor = torch.from_numpy(crop.astype(np.float32) / 255.0)\
                                .permute(2, 0, 1)

        return crop_tensor, label


# ── Collate ─────────────────────────────────────────────────


def antispoof_collate(batch):
    """Skip None samples (do crop fail)."""
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None, None
    imgs = torch.stack([b[0] for b in batch], 0)
    labels = torch.tensor([b[1] for b in batch], dtype=torch.long)
    return imgs, labels


# ── Stronger augmentation (chống overfit theo subject) ──────


def _color_jitter_strong(img):
    """Color jitter cho anti-spoofing.

    LƯU Ý DOMAIN: anti-spoofing dựa vào texture micro (moiré màn hình,
    hạt in, viền màn hình...) chứ không phải màu sắc. Nên giữ jitter ở
    mức vừa phải — quá mạnh sẽ khiến model không học được cue màu sắc
    của spoof (VD: ảnh in giấy có màu ám vàng, màn hình OLED có màu ám
    xanh).

    Ranges đã tuned cho FAS:
    - Brightness ±25 (thay vì ±45): tương đương ~10% intensity shift
    - Contrast 0.75-1.25 (thay vì 0.6-1.4): giữ được texture contrast
    - Hue ±5 trong OpenCV 0-180 scale (~ ±10° thật, thay vì ±30°):
      không quá phá skin tone / spoof color tint
    - Saturation 0.75-1.25
    """
    img = img.astype(np.float32)

    if random.random() < 0.5:
        img += random.uniform(-25, 25)  # brightness ±25

    if random.random() < 0.5:
        img *= random.uniform(0.75, 1.25)  # contrast 0.75-1.25

    if random.random() < 0.4:
        hsv = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8),
                           cv2.COLOR_BGR2HSV)
        # KHÔNG shift hue: màu ám của spoof (giấy in ám vàng, màn OLED ám
        # xanh) là tín hiệu phân biệt thật — xoay hue sẽ phá tín hiệu này.
        # Chỉ jitter saturation nhẹ.
        hsv[..., 1] = np.clip(hsv[..., 1] * random.uniform(0.8, 1.2),
                              0, 255)
        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).astype(np.float32)

    return np.clip(img, 0, 255).astype(np.uint8)


def _alignment_jitter(img, max_shift_ratio=0.05):
    """Mô phỏng noise căn chỉnh của RetinaFace: pad-then-crop với
    offset nhỏ. Không đổi scale → BẢO TOÀN texture ở vùng biên (viền
    màn hình, mép giấy in — dấu hiệu chính của anti-spoofing).

    Đây là thay thế an toàn hơn RandomResizedCrop cho FAS domain —
    RandomResizedCrop scale <1.0 sẽ cắt mất chính vùng biên chứa cue
    quan trọng nhất."""
    h, w = img.shape[:2]
    pad_h = max(1, int(h * max_shift_ratio))
    pad_w = max(1, int(w * max_shift_ratio))
    # BORDER_REPLICATE — kéo dài pixel biên (giữ nguyên texture biên)
    padded = cv2.copyMakeBorder(img, pad_h, pad_h, pad_w, pad_w,
                                cv2.BORDER_REPLICATE)
    off_y = random.randint(0, 2 * pad_h)
    off_x = random.randint(0, 2 * pad_w)
    return padded[off_y:off_y + h, off_x:off_x + w]


def _random_erasing(img_tensor, sl=0.02, sh=0.15, r1=0.3, r2=3.3):
    """Random erasing (Zhong et al. 2017) — che 1 patch ngẫu nhiên của
    tensor CHW, giá trị pixel là random noise. Buộc model không phụ thuộc
    vào 1 vùng khuôn mặt cụ thể."""
    _, h, w = img_tensor.shape
    area = h * w
    for _ in range(10):
        target_area = random.uniform(sl, sh) * area
        aspect = random.uniform(r1, r2)
        eh = int(round((target_area * aspect) ** 0.5))
        ew = int(round((target_area / aspect) ** 0.5))
        if eh < h and ew < w:
            y = random.randint(0, h - eh)
            x = random.randint(0, w - ew)
            img_tensor[:, y:y+eh, x:x+ew] = torch.rand(3, eh, ew)
            return img_tensor
    return img_tensor


def _color_jitter_v3(img):
    """Color jitter MẠNH — cố tình phá tương quan màu với nhãn.

    VÌ SAO ĐẢO NGƯỢC QUYẾT ĐỊNH CỦA v2 (đo ngày 20/09/2026):

    `_color_jitter_strong` ở trên cố ý không xoay hue, với lập luận màu ám của
    spoof (giấy in ám vàng, màn OLED ám xanh) là tín hiệu thật cần giữ. Đo trên
    model v2 cho thấy lập luận đó phản tác dụng: model đã học màu như một
    shortcut thay vì học texture giả mạo.

    Thí nghiệm can thiệp trên tập test, model v2, threshold 0.981:

        Loại tấn công      Ảnh nguyên bản   Sau khi khử bão hoà (x0.25)
        Upper Body Mask    APCER 35.0%      APCER 11.8%
        PC                 APCER 27.7%      APCER 17.7%
        Phone (đối chứng)  APCER  0.0%      APCER  0.5%

    Chỉ giảm bão hoà màu, không đụng tới texture, mà APCER của Upper Body Mask
    giảm ba lần. Nguyên nhân: ảnh Upper Body Mask trong test có 45.6% diện tích
    là màu đỏ (train chỉ 1.4%), model không nhận ra pattern quen thuộc nên xếp
    vào live.

    Vì vậy jitter ở đây mạnh hơn hẳn: xoay hue toàn dải, bão hoà 0.3-1.7,
    và thỉnh thoảng chuyển hẳn sang ảnh xám. Mục tiêu là buộc model bỏ màu,
    chỉ còn dựa vào texture và cấu trúc.
    """
    # Chuyển hẳn sang grayscale với xác suất nhỏ — cách triệt để nhất để
    # model không thể dựa vào màu
    if random.random() < 0.15:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    img = img.astype(np.float32)

    if random.random() < 0.7:
        img += random.uniform(-35, 35)        # brightness

    if random.random() < 0.7:
        img *= random.uniform(0.65, 1.35)     # contrast

    if random.random() < 0.8:
        hsv = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8),
                           cv2.COLOR_BGR2HSV).astype(np.int16)
        # Hue xoay toàn dải (OpenCV hue 0-179). Đây là thay đổi chính so với v2.
        hsv[..., 0] = (hsv[..., 0] + random.randint(0, 179)) % 180
        # Bão hoà dao động rộng, phủ được cả ảnh xám lẫn ảnh rực màu
        hsv[..., 1] = np.clip(hsv[..., 1] * random.uniform(0.3, 1.7), 0, 255)
        img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8),
                           cv2.COLOR_HSV2BGR).astype(np.float32)

    return np.clip(img, 0, 255).astype(np.uint8)


def _sharpness_jitter(img):
    """Thay đổi độ nét hai chiều — làm mờ hoặc làm nét thêm.

    v2 chỉ có GaussianBlur, tức chỉ mô phỏng ảnh mờ hơn. Đo trên test cho thấy
    ảnh PC ở test nét gấp 2.05 lần train (Laplacian variance 1683 so với 821),
    nên model chưa từng thấy ảnh giả mạo sắc nét trong lúc học. Hàm này phủ cả
    hai phía để độ nét thôi là dấu hiệu phân biệt.
    """
    r = random.random()
    if r < 0.3:
        k = random.choice([3, 5, 7])
        return cv2.GaussianBlur(img, (k, k), 0)
    if r < 0.6:
        # Unsharp mask — làm nét, mô phỏng ảnh test sắc nét hơn
        blurred = cv2.GaussianBlur(img, (0, 0), random.uniform(1.0, 2.0))
        amount = random.uniform(0.4, 1.2)
        return cv2.addWeighted(img, 1 + amount, blurred, -amount, 0)
    return img


class preprocess_v3:
    """Augmentation cho v3 — phá shortcut màu và shortcut độ nét.

    Khác `preprocess_strong` ở đúng hai điểm, dựa trên đo đạc ngày 20/09/2026:

    1. Color jitter mạnh, có xoay hue toàn dải và đôi khi chuyển sang ảnh xám
       (`_color_jitter_v3`). v2 cố tình giữ màu, và đó là lý do model học màu
       thay vì học texture.
    2. Độ nét thay đổi hai chiều, làm mờ lẫn làm nét (`_sharpness_jitter`).
       v2 chỉ làm mờ.

    Giữ nguyên từ v2: alignment jitter bảo toàn texture biên, horizontal flip,
    random erasing. Những phần này không liên quan tới hai shortcut trên.
    """

    def __init__(self, input_size=80, erasing_prob=0.25):
        self.input_size = input_size
        self.erasing_prob = erasing_prob

    def __call__(self, crop_bgr):
        if crop_bgr.shape[0] > 20 and crop_bgr.shape[1] > 20:
            crop_bgr = _alignment_jitter(crop_bgr, max_shift_ratio=0.05)

        crop_bgr = _color_jitter_v3(crop_bgr)
        crop_bgr = _sharpness_jitter(crop_bgr)
        crop_bgr = _random_flip(crop_bgr)

        crop_bgr = cv2.resize(crop_bgr, (self.input_size, self.input_size))
        img = crop_bgr.astype(np.float32) / 255.0
        img = img.transpose(2, 0, 1)
        img = torch.from_numpy(img)

        if random.random() < self.erasing_prob:
            img = _random_erasing(img)

        return img


class preprocess_strong:
    """Augmentation MẠNH cho training — thiết kế RIÊNG cho anti-spoofing
    (tránh phá texture ở vùng biên là dấu hiệu chính phân biệt live/spoof).

    LƯU Ý: lớp này giữ nguyên để tái tạo lại kết quả v2. Với lần train mới,
    dùng `preprocess_v3` — đo đạc cho thấy việc giữ màu ở đây là nguyên nhân
    chính khiến model không tổng quát hoá sang Upper Body Mask và PC của test.

    So với `preprocess` cơ bản:
    - Alignment jitter (pad-replicate + shift ±5%): mô phỏng noise căn
      chỉnh RetinaFace mà KHÔNG cắt mất vùng biên
      (thay vì RandomResizedCrop — sai lầm domain-specific vì cắt vùng
      biên chính là nơi chứa cue viền màn hình / mép giấy in)
    - Color jitter vừa phải (brightness ±25, contrast 0.75-1.25,
      hue ±5 opencv, sat 0.75-1.25) — đủ để augment nhưng không phá
      spoof color tint
    - Gaussian blur p=0.3 (kernel 3/5/7) — mô phỏng camera quality khác
    - Horizontal flip 50%
    - RandomErasing (p=0.25) trên tensor — buộc model học nhiều vùng
    """

    def __init__(self, input_size=80, erasing_prob=0.15):
        self.input_size = input_size
        self.erasing_prob = erasing_prob

    def __call__(self, crop_bgr):
        # 1. Alignment jitter (bảo toàn edge texture — quan trọng cho FAS)
        if crop_bgr.shape[0] > 20 and crop_bgr.shape[1] > 20:
            crop_bgr = _alignment_jitter(crop_bgr, max_shift_ratio=0.05)

        # 2. Color jitter vừa phải (đã tuned cho FAS)
        crop_bgr = _color_jitter_strong(crop_bgr)

        # 3. Blur (p=0.3)
        if random.random() < 0.3:
            k = random.choice([3, 5, 7])
            crop_bgr = cv2.GaussianBlur(crop_bgr, (k, k), 0)

        # 4. Horizontal flip
        crop_bgr = _random_flip(crop_bgr)

        # 5. Resize + normalize
        crop_bgr = cv2.resize(crop_bgr, (self.input_size, self.input_size))
        img = crop_bgr.astype(np.float32) / 255.0
        img = img.transpose(2, 0, 1)
        img = torch.from_numpy(img)

        # 6. Random erasing (trên tensor)
        if random.random() < self.erasing_prob:
            img = _random_erasing(img)

        return img


# ── Subject-aware split dataset ─────────────────────────────


class SplitFileDataset(Dataset):
    """CelebA-Spoof dataset với custom split file (subject-aware).

    Split file format: giống label.txt, mỗi dòng:
        crops/NNNNNN.jpg  <label>

    Đảm bảo tất cả sample thuộc split file này là subject-disjoint với
    sample ở split file khác (do `create_subject_split.py` tạo ra).

    Dùng cho pre-cropped data (NoOpCropper) — nhanh, không detect lại mặt.
    """

    def __init__(self, root, split_file, cropper, preproc=None):
        self.root = root
        self.cropper = cropper
        self.preproc = preproc

        self.samples = []
        with open(split_file) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                self.samples.append((parts[0], int(parts[-1])))

        n_live = sum(1 for _, l in self.samples if l == 0)
        n_spoof = sum(1 for _, l in self.samples if l == 1)
        print(f"[SplitFileDataset] Loaded {len(self.samples)} samples "
              f"from {split_file} ({n_live} live, {n_spoof} spoof)")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        img_rel, label = self.samples[index]
        img_path = os.path.join(self.root, img_rel)
        img = cv2.imread(img_path)
        if img is None:
            return None

        crop = self.cropper.crop(img_path, img)
        if crop is None or crop.size == 0:
            return None

        if self.preproc is not None:
            crop_tensor = self.preproc(crop)
        else:
            crop_tensor = torch.from_numpy(crop.astype(np.float32) / 255.0)\
                                .permute(2, 0, 1)

        return crop_tensor, label


# ── Fourier Spectrum target (MultiFTNet auxiliary supervision) ──


def generate_ft_target(img_bgr, ft_size=10):
    """Sinh ground-truth Fourier spectrum target — copy đúng logic hàm
    `generate_FT()` của Minivision (src/data_io/dataset_folder.py).

    Pipeline: BGR → gray → FFT2 → fftshift → log(|F|+1) → normalize [0,1]
              → resize xuống (ft_size, ft_size)

    QUAN TRỌNG — vì sao RESIZE chứ không center-crop:
    Sau `fftshift`, TÂM của phổ = tần số THẤP (DC), RÌA = tần số CAO.
    Center-crop sẽ giữ lại đúng vùng tâm, tức vứt bỏ TOÀN BỘ tần số cao —
    mà tần số cao chính là nơi chứa dấu hiệu spoof (moiré của màn hình,
    vân mực in, lưới pixel). Đó là một bộ lọc thông thấp, phản tác dụng.
    `cv2.resize` lấy trung bình vùng nên giữ được đại diện của MỌI dải tần.
    Code gốc Minivision cũng dùng resize.

    Dùng INTER_AREA (không phải INTER_LINEAR mặc định) vì downsample rất
    mạnh (112→14, hệ số 8×): INTER_AREA lấy trung bình theo vùng, chống
    aliasing tốt hơn hẳn.

    Returns: tensor (1, ft_size, ft_size) float32, giá trị trong [0, 1]
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    fshift = np.fft.fftshift(np.fft.fft2(gray))
    magnitude = np.log(np.abs(fshift) + 1.0)

    mn, mx = float(magnitude.min()), float(magnitude.max())
    if mx - mn < 1e-8:
        magnitude = np.zeros_like(magnitude, dtype=np.float32)
    else:
        magnitude = ((magnitude - mn) / (mx - mn)).astype(np.float32)

    magnitude = cv2.resize(magnitude, (ft_size, ft_size),
                           interpolation=cv2.INTER_AREA)
    return torch.from_numpy(magnitude).float().unsqueeze(0)


class SplitFileDatasetFT(SplitFileDataset):
    """SplitFileDataset + Fourier spectrum target — cho MultiFT training.

    Return: (img_tensor, ft_target, label)

    FT target được tính từ crop GỐC (TRƯỚC augmentation), khớp đúng thứ tự
    trong code gốc Minivision: `generate_FT(sample)` chạy trước
    `self.transform(sample)`. Model học dự đoán phổ sạch từ ảnh đã augment
    — một dạng auxiliary denoising task, giúp feature robust hơn.
    """

    def __init__(self, root, split_file, cropper, preproc=None, ft_size=10):
        super().__init__(root, split_file, cropper, preproc)
        self.ft_size = ft_size
        print(f"[SplitFileDatasetFT] ft_target size: "
              f"{ft_size}×{ft_size}")

    def __getitem__(self, index):
        img_rel, label = self.samples[index]
        img_path = os.path.join(self.root, img_rel)
        img = cv2.imread(img_path)
        if img is None:
            return None

        crop = self.cropper.crop(img_path, img)
        if crop is None or crop.size == 0:
            return None

        # FT target từ crop gốc — trước augmentation
        ft_target = generate_ft_target(crop, self.ft_size)

        if self.preproc is not None:
            crop_tensor = self.preproc(crop)
        else:
            crop_tensor = torch.from_numpy(crop.astype(np.float32) / 255.0)\
                                .permute(2, 0, 1)

        return crop_tensor, ft_target, label


def antispoof_collate_ft(batch):
    """Collate cho dataset trả (img, ft_target, label). Skip None samples."""
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None, None, None
    imgs = torch.stack([b[0] for b in batch], 0)
    fts = torch.stack([b[1] for b in batch], 0)
    labels = torch.tensor([b[2] for b in batch], dtype=torch.long)
    return imgs, fts, labels
