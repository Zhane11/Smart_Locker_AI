"""Phát hiện vật lạ trong khay ngăn 1 bằng cách so ảnh khay với ảnh khay trống.

Tủ chỉ được phép chứa đúng 5 món cố định (bút, sổ, băng keo, kẹp giấy, hộp ghim).
YOLO chỉ biết gán nhãn trong 5 lớp đó, nên một món lạ có thể bị gán nhầm thành
món quen. Lớp này kiểm theo hướng ngược lại, không dựa vào việc model có nhận ra
vật hay không:

    ảnh khay hiện tại  -  ảnh khay trống  =  vùng có đồ
    vùng có đồ  -  vùng các hộp YOLO đã giải thích  =  vùng chưa giải thích được

Vùng chưa giải thích được đủ lớn thì là vật lạ (hoặc món quen bị YOLO bỏ sót;
cả hai đều cần người xem lại).

Giới hạn, phải nêu khi báo cáo:
  * Không phân biệt được một món lạ CÙNG LOẠI với món quen nếu YOLO đã gán nhãn
    nó (ví dụ cây bút khác bị gán nhãn bút bi). Phần đó cần lớp nhận dạng riêng.
  * Vật có màu và độ sáng giống hệt nền khay sẽ không lộ ra.
  * Ảnh khay trống phải chụp cùng đèn, cùng camera, không xê dịch. Camera bị dời
    hoặc đổi đèn thì phải chụp lại ảnh nền.
"""

import os

import cv2
import numpy as np


class ForeignStatus:
    OK = "ok"
    NO_REFERENCE = "no_reference"
    # Ảnh nền không còn khớp (camera bị dời, đổi đèn): không đủ tin để kết luận
    REFERENCE_MISMATCH = "reference_mismatch"


class ForeignObjectDetector:
    FRAME_SIZE = (800, 600)

    # Ngưỡng trên thang LAB của OpenCV (0-255). Bóng đổ làm tối L khoảng 10-25,
    # còn đồ vật (kể cả đen trên nền xám) lệch hơn thế nhiều.
    L_THRESHOLD = 30
    CHROMA_THRESHOLD = 16
    # Diện tích tối thiểu (pixel, ở ảnh 800×600) của một vùng lạ: khoảng 1% khung.
    # Chọn theo đo trên dữ liệu S03 (215 ảnh đúng 5 món, 8 ảnh vật lạ): 700 px báo
    # oan 41% số ảnh, 5000 px báo oan 2,4% mà vẫn bắt đủ 8/8 vật lạ (nhỏ nhất đo
    # được 7917 px, bấm móng tay). Vật nhỏ hơn ngưỡng sẽ lọt; mẫu vật lạ mới 8 ảnh.
    MIN_AREA = 5000
    # Nới vùng các hộp YOLO để bỏ qua viền mờ và bóng đổ quanh món đã nhận ra
    KNOWN_DILATE = 15
    # Hộp OBB của YOLO hay hụt mép món to (đo 1/12: hộp sổ tay hụt 25-30 px ở mép
    # trên, phần sổ thò ra bị báo là vật lạ). Phóng mỗi hộp quanh tâm thêm 8% trước
    # khi nới, nên món càng to thì biên chừa càng rộng.
    KNOWN_SCALE = 1.08
    # Bóng đổ: tối hơn nền nhưng không đổi màu. Gần đèn nền khay sáng (L 160-180)
    # nên bóng của cuốn sổ dày làm tối 20-22% đã lệch 35-40 đơn vị L, vượt
    # L_THRESHOLD (đo 1/12, ba ảnh đúng 5 món bị báo 2 vật lạ vì dải bóng bên phải
    # sổ). Điểm tối đi không quá SHADOW_MIN_RATIO lần và gần như không đổi màu thì
    # coi là bóng, CHỈ khi nằm trong SHADOW_REACH px quanh một món YOLO đã nhận: bóng
    # chỉ đổ sát cạnh đồ vật, còn vật lạ đứng riêng vẫn bị bắt dù màu xám.
    SHADOW_MIN_RATIO = 0.6
    SHADOW_MAX_CHROMA = 10
    SHADOW_REACH = 81
    # Ảnh nền không còn dùng được khi: quá nhiều điểm ảnh khác nền, hoặc quá ít điểm
    # còn khớp để ước lượng phơi sáng, hoặc phơi sáng lệch quá xa
    MISMATCH_FRACTION = 0.85
    MIN_INLIER_FRACTION = 0.25
    GAIN_RANGE = (0.55, 1.6)
    # Sai khác L (thang 0-255) để một điểm ảnh được coi là còn khớp nền khi ước lượng phơi sáng
    INLIER_TOL = 12

    # Cách bù phơi sáng. App luôn dùng "robust"; các cách còn lại chỉ để so sánh (ablation):
    #   robust     : đỉnh histogram tỉ số L/R rồi bình phương tối thiểu lặp trên điểm còn khớp nền
    #   none       : không bù (g = 1)
    #   mean_ratio : g = trung bình L / trung bình R trên toàn khung (gồm cả điểm của đồ vật)
    #   hist_match : khớp histogram kênh L của ảnh hiện tại về ảnh nền, rồi g = 1
    EXPOSURE_MODES = ("robust", "none", "mean_ratio", "hist_match")

    def __init__(self, reference_bgr, exposure="robust", shadow=True, known_scale=None,
                 known_dilate=None):
        """exposure, shadow, known_scale, known_dilate chỉ đổi khi chạy ablation; mặc định là cấu
        hình app đang chạy."""
        if exposure not in self.EXPOSURE_MODES:
            raise ValueError(f"exposure phải thuộc {self.EXPOSURE_MODES}")
        self.exposure = exposure
        self.shadow = shadow
        self.known_scale = self.KNOWN_SCALE if known_scale is None else known_scale
        self.known_dilate = self.KNOWN_DILATE if known_dilate is None else known_dilate
        self.reference = self._prepare(reference_bgr)
        self._ref_lab = self._to_lab(self.reference)

    # ------------------------------------------------------------------ #

    @classmethod
    def _prepare(cls, bgr):
        if bgr is None or bgr.ndim != 3:
            raise ValueError("Ảnh không hợp lệ.")
        if (bgr.shape[1], bgr.shape[0]) != cls.FRAME_SIZE:
            bgr = cv2.resize(bgr, cls.FRAME_SIZE, interpolation=cv2.INTER_AREA)
        return bgr

    @staticmethod
    def _to_lab(bgr):
        blurred = cv2.GaussianBlur(bgr, (0, 0), 3)
        return cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB).astype(np.float32)

    def _fit_exposure(self, lum):
        """Ước lượng hệ số phơi sáng so với ảnh nền: lum ≈ gain·ref.

        Camera tự chỉnh phơi sáng theo nội dung (một cuốn sổ màu cam to làm cả khung
        tối đi), và độ tối đổi theo tỉ lệ ở mọi góc khung chứ không cộng một lượng
        cố định. Chỉ dùng các điểm ảnh còn khớp (nền) để tính hệ số, lặp vài lần để
        loại dần điểm của món đồ. Không khớp thêm hệ số cộng: nền khay gần như đồng
        đều nên gain và bias không tách rời được (bài toán suy biến).
        """
        ref = self._ref_lab[:, :, 0].ravel()
        cur = lum.ravel()
        if self.exposure in ("none", "hist_match"):
            return 1.0, float((np.abs(cur - ref) < self.INLIER_TOL).mean())
        if self.exposure == "mean_ratio":
            gain = float(cur.mean() / max(ref.mean(), 1.0))
            return gain, float((np.abs(cur - gain * ref) < self.INLIER_TOL).mean())
        ratio = cur / np.maximum(ref, 1.0)
        hist, edges = np.histogram(ratio, bins=100, range=(0.4, 1.8))
        peak = int(np.argmax(np.convolve(hist, np.ones(3) / 3, mode="same")))
        gain = float((edges[peak] + edges[peak + 1]) / 2)
        inliers = np.ones(ref.shape, bool)
        for _ in range(4):
            inliers = np.abs(cur - gain * ref) < self.INLIER_TOL
            if inliers.sum() < 2000:
                break
            r = ref[inliers]
            gain = float(np.dot(cur[inliers], r) / np.dot(r, r))
        return gain, float(inliers.mean())

    def _analyse(self, frame_bgr):
        """Mặt nạ vùng khác nền, đã bù phơi sáng."""
        frame = self._prepare(frame_bgr)
        lab = self._to_lab(frame)
        if self.exposure == "hist_match":
            lab[:, :, 0] = self._match_histogram(lab[:, :, 0], self._ref_lab[:, :, 0])

        gain, inlier_fraction = self._fit_exposure(lab[:, :, 0])
        dl = lab[:, :, 0] - gain * self._ref_lab[:, :, 0]
        dchroma = np.hypot(lab[:, :, 1] - self._ref_lab[:, :, 1],
                           lab[:, :, 2] - self._ref_lab[:, :, 2])
        changed = ((np.abs(dl) > self.L_THRESHOLD)
                   | (dchroma > self.CHROMA_THRESHOLD)).astype(np.uint8)
        changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN,
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        changed = cv2.morphologyEx(changed, cv2.MORPH_CLOSE,
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        ratio = lab[:, :, 0] / np.maximum(gain * self._ref_lab[:, :, 0], 1.0)
        shadow = ((ratio < 1.0) & (ratio >= self.SHADOW_MIN_RATIO)
                  & (dchroma < self.SHADOW_MAX_CHROMA)).astype(np.uint8)
        if not self.shadow:
            shadow[:] = 0
        return {"changed": changed, "shadow": shadow, "gain": gain,
                "inlier_fraction": inlier_fraction}

    @staticmethod
    def _match_histogram(src, ref):
        """Đổi giá trị src sao cho phân bố giống ref (khớp hàm phân phối tích luỹ)."""
        s_vals, s_idx, s_cnt = np.unique(src.ravel(), return_inverse=True, return_counts=True)
        r_vals, r_cnt = np.unique(ref.ravel(), return_counts=True)
        s_cdf = np.cumsum(s_cnt) / src.size
        r_cdf = np.cumsum(r_cnt) / ref.size
        return np.interp(s_cdf, r_cdf, r_vals)[s_idx].reshape(src.shape).astype(np.float32)

    def find(self, frame_bgr, detections=(), min_area=None, return_mask=False):
        """Trả dict: status, foreign (list vùng lạ), changed_fraction, gain.

        detections: list dict có khoá "poly" (4×2, toạ độ ảnh 800×600) của các món
        YOLO đã nhận. Mỗi vùng lạ có bbox [x, y, w, h], area, center.
        min_area: diện tích tối thiểu của vùng lạ, mặc định MIN_AREA.
        return_mask: thêm khoá "mask" (uint8 800×600; điểm thuộc vùng lạ thứ i mang giá trị
        i + 1 theo thứ tự trong "foreign"), dùng khi chấm ở mức từng vật.
        """
        min_area = self.MIN_AREA if min_area is None else min_area
        a = self._analyse(frame_bgr)
        changed = a["changed"]
        fraction = float(changed.mean())
        result = {"status": ForeignStatus.OK, "foreign": [],
                  "changed_fraction": round(fraction, 4), "gain": round(a["gain"], 3),
                  "inlier_fraction": round(a["inlier_fraction"], 3)}
        if return_mask:
            result["mask"] = np.zeros(changed.shape, np.uint8)
            result["changed"] = changed.astype(np.uint8)   # mọi điểm khác nền, kể cả trong hộp YOLO
        if (fraction > self.MISMATCH_FRACTION
                or a["inlier_fraction"] < self.MIN_INLIER_FRACTION
                or not (self.GAIN_RANGE[0] <= a["gain"] <= self.GAIN_RANGE[1])):
            result["status"] = ForeignStatus.REFERENCE_MISMATCH
            return result

        known = np.zeros(changed.shape, np.uint8)
        for det in detections:
            poly = np.asarray(det["poly"], dtype=np.float64)
            center = poly.mean(axis=0)
            poly = center + (poly - center) * self.known_scale
            cv2.fillConvexPoly(known, np.round(poly).astype(np.int32), 1)
        near = np.zeros_like(known)
        if known.any():
            near = cv2.dilate(known, cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (self.SHADOW_REACH, self.SHADOW_REACH)))
            if self.known_dilate > 0:
                known = cv2.dilate(known, cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (self.known_dilate, self.known_dilate)))

        unexplained = (changed & (1 - known) & (1 - (a["shadow"] & near))).astype(np.uint8)
        # Bỏ các sợi mảnh dọc theo viền hộp YOLO
        unexplained = cv2.morphologyEx(unexplained, cv2.MORPH_OPEN,
                                       cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

        count, labels, stats, centroids = cv2.connectedComponentsWithStats(unexplained)
        kept = []
        for i in range(1, count):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            x, y, w, h = (int(stats[i, k]) for k in (
                cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
            kept.append((i, {
                "bbox": [x, y, w, h],
                "area": area,
                "center": [round(float(centroids[i][0]), 1), round(float(centroids[i][1]), 1)],
            }))
        kept.sort(key=lambda item: -item[1]["area"])
        result["foreign"] = [region for _i, region in kept]
        if return_mask:
            for rank, (i, _region) in enumerate(kept[:255], start=1):
                result["mask"][labels == i] = rank
        return result


# ---------------------------------------------------------------------- #
#  Lưu / nạp ảnh khay trống
# ---------------------------------------------------------------------- #

REFERENCE_DIR = "tray_reference"
REFERENCE_NAME = "empty_tray.png"


def reference_path(instance_path):
    return os.path.join(instance_path, REFERENCE_DIR, REFERENCE_NAME)


def save_reference(instance_path, frame_bgr):
    """Lưu ảnh khay trống (đã đưa về 800×600). Trả đường dẫn file."""
    frame = ForeignObjectDetector._prepare(frame_bgr)
    path = reference_path(instance_path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not cv2.imwrite(path, frame):
        raise OSError(f"Không ghi được ảnh khay trống: {path}")
    return path


def load_detector(instance_path):
    """ForeignObjectDetector từ ảnh khay trống đã lưu, hoặc None nếu chưa có."""
    path = reference_path(instance_path)
    if not os.path.isfile(path):
        return None
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        return None
    return ForeignObjectDetector(image)
