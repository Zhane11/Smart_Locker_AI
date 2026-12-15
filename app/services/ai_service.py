"""
AI Service — Face Detection (RetinaFace) + Recognition (MobileFaceNet).

Sử dụng 2 model tự train:
  - RetinaFace (MobileNetV1-0.25): detection + 5 landmarks
  - MobileFaceNet: 128-dim ArcFace embedding, cosine similarity matching

Cả 2 model đều ở dạng ONNX, lưu tại app/static/models/.
"""

import os
from math import ceil

import cv2
import numpy as np
import onnxruntime as ort

from app.extensions import db
from app.models.face_data import FaceData
from app.services.face_embedding import decode_embedding, encode_embedding


class AIService:
    """
    Core AI: RetinaFace detection + MobileFaceNet recognition.

    Pipeline: frame → RetinaFace detect (bbox + 5 landmarks)
            → align 112×112 (similarity transform)
            → MobileFaceNet encode (128-dim, L2-normalized)
            → cosine similarity matching với DB
    """

    # Thư mục lưu ảnh khuôn mặt đã đăng ký
    FACE_IMAGE_DIR = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "static", "faces"
    )

    # Thư mục chứa ONNX models
    MODEL_DIR = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "static", "models"
    )

    # Ngưỡng match — cosine similarity (lớn = giống)
    MATCH_THRESHOLD = 0.52

    # Ngưỡng detection confidence
    DET_CONF_THRESHOLD = 0.6
    DET_NMS_THRESHOLD = 0.4

    # --- Anti-spoofing (MiniFASNet v3 epoch 17) ---
    # P(live) >= ngưỡng này thì coi là người thật.
    # 0.870 đo trên mẫu 3.700 ảnh CelebA-Spoof, xác nhận lại trên đủ 66.990 ảnh:
    # ACER 7.02%, APCER 8.88%, BPCER 5.16%. KHÔNG dùng 0.5, cũng không dùng
    # 0.981 (ngưỡng của model v2 cũ đã bỏ).
    SPOOF_THRESHOLD = 0.870

    # MiniFASNet cần crop vuông quanh bbox nhân 1.4 (để thấy viền màn hình,
    # mép giấy, moire), KHÔNG phải ảnh đã align như MobileFaceNet. Hai con số
    # này phải khớp với lúc train — xem training/antispoofing/data/dataset.py
    # (_expand_bbox scale=1.4, preprocess_val input_size=112).
    ANTISPOOF_CROP_SCALE = 1.4
    ANTISPOOF_INPUT_SIZE = 112

    # RetinaFace input size (phải khớp với lúc train)
    _INPUT_SIZE = 640

    # RetinaFace decode variances
    _VARIANCE = [0.1, 0.2]

    # RGB mean (RetinaFace preprocessing)
    _RGB_MEAN = np.array([104.0, 117.0, 123.0], dtype=np.float32)

    # ArcFace reference landmarks 112×112
    # Thứ tự: right_eye, left_eye, nose, right_mouth, left_mouth (image-relative)
    # RetinaFace (WIDER FACE) output cùng thứ tự → KHÔNG cần reorder
    _REF_LANDMARKS = np.array([
        [38.2946, 51.6963],   # right eye (image-left)
        [73.5318, 51.5014],   # left eye (image-right)
        [56.0252, 71.7366],   # nose
        [41.5493, 92.3655],   # right mouth
        [70.7299, 92.2041],   # left mouth
    ], dtype=np.float32)

    # Cached ONNX sessions (lazy load)
    _det_session = None
    _rec_session = None
    _spoof_session = None
    _priors = None

    # Đặt env DISABLE_ANTISPOOF=1 để tắt hẳn khi demo hoặc dev trên PC không có
    # model. Tắt rồi thì check_liveness() luôn trả live.
    ANTISPOOF_DISABLED = os.environ.get("DISABLE_ANTISPOOF") == "1"

    # ------------------------------------------------------------------ #
    #  SETUP
    # ------------------------------------------------------------------ #

    @staticmethod
    def ensure_face_dir():
        os.makedirs(AIService.FACE_IMAGE_DIR, exist_ok=True)

    @classmethod
    def _get_detector(cls):
        """Lazy load RetinaFace ONNX session."""
        if cls._det_session is None:
            model_path = os.path.join(cls.MODEL_DIR, "retinaface_mobile.onnx")
            if not os.path.exists(model_path):
                raise RuntimeError(
                    f"Không tìm thấy RetinaFace ONNX tại: {model_path}. "
                    f"Copy từ training/detection/export/retinaface_mobile.onnx"
                )
            cls._det_session = ort.InferenceSession(model_path)
            cls._priors = cls._generate_priors()
            print(f"[AIService] Đã load RetinaFace ONNX "
                  f"(anchors={len(cls._priors)})")
        return cls._det_session

    @classmethod
    def _get_recognizer(cls):
        """Lazy load MobileFaceNet ONNX session."""
        if cls._rec_session is None:
            model_path = os.path.join(cls.MODEL_DIR, "mobilefacenet.onnx")
            if not os.path.exists(model_path):
                raise RuntimeError(
                    f"Không tìm thấy MobileFaceNet ONNX tại: {model_path}. "
                    f"Copy từ training/recognition/export/mobilefacenet.onnx"
                )
            cls._rec_session = ort.InferenceSession(model_path)
            print(f"[AIService] Đã load MobileFaceNet ONNX")
        return cls._rec_session

    @classmethod
    def _get_antispoof(cls):
        """Lazy load MiniFASNet ONNX session. Trả None nếu không nạp được."""
        if cls._spoof_session is None:
            model_path = os.path.join(cls.MODEL_DIR, "antispoof.onnx")
            if not os.path.exists(model_path):
                print(f"[AIService] KHÔNG tìm thấy MiniFASNet ONNX tại "
                      f"{model_path}. Mở khóa bằng khuôn mặt sẽ bị chặn "
                      f"(fail-closed). Copy từ "
                      f"training/antispoofing/export/antispoof_v3_epoch17.onnx")
                return None
            try:
                cls._spoof_session = ort.InferenceSession(model_path)
                print(f"[AIService] Đã load MiniFASNet ONNX "
                      f"(ngưỡng {cls.SPOOF_THRESHOLD})")
            except Exception as e:
                print(f"[AIService] Lỗi load MiniFASNet ONNX: {e}")
                return None
        return cls._spoof_session

    # ------------------------------------------------------------------ #
    #  RetinaFace — PriorBox + Decode
    # ------------------------------------------------------------------ #

    @classmethod
    def _generate_priors(cls):
        """Generate anchor boxes (PriorBox) cho RetinaFace."""
        min_sizes = [[16, 32], [64, 128], [256, 512]]
        steps = [8, 16, 32]
        s = cls._INPUT_SIZE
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
        return np.array(anchors, dtype=np.float32)

    @classmethod
    def _decode_boxes(cls, loc):
        """Decode bbox offsets → [x1,y1,x2,y2] normalized."""
        priors = cls._priors
        v0, v1 = cls._VARIANCE
        cx = priors[:, 0] + loc[:, 0] * v0 * priors[:, 2]
        cy = priors[:, 1] + loc[:, 1] * v0 * priors[:, 3]
        w = priors[:, 2] * np.exp(loc[:, 2] * v1)
        h = priors[:, 3] * np.exp(loc[:, 3] * v1)
        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2
        return np.stack([x1, y1, x2, y2], axis=1)

    @classmethod
    def _decode_landmarks(cls, ldm):
        """Decode landmark offsets → coords normalized."""
        priors = cls._priors
        v0 = cls._VARIANCE[0]
        pts = ldm.reshape(-1, 5, 2)
        pts = (pts * v0 * priors[:, 2:4].reshape(-1, 1, 2)
               + priors[:, :2].reshape(-1, 1, 2))
        return pts.reshape(-1, 10)

    @staticmethod
    def _nms(boxes, scores, nms_thresh):
        """Non-Maximum Suppression."""
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            if order.size == 1:
                break
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
            iou = inter / (areas[i] + areas[order[1:]] - inter)
            ids = np.where(iou <= nms_thresh)[0]
            order = order[ids + 1]
        return keep

    # ------------------------------------------------------------------ #
    #  1. DETECT — RetinaFace ONNX
    # ------------------------------------------------------------------ #

    @staticmethod
    def detect_faces(rgb_image, min_confidence=None):
        """
        Detect khuôn mặt bằng RetinaFace ONNX.

        Input: RGB numpy array (H, W, 3)
        Output: list of dict:
            [{"bbox": (top, right, bottom, left),
              "landmarks": np.array (5, 2),
              "score": float}]
        """
        if min_confidence is None:
            min_confidence = AIService.DET_CONF_THRESHOLD

        session = AIService._get_detector()
        h_orig, w_orig = rgb_image.shape[:2]

        # Preprocess: resize + mean subtract
        bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        img = cv2.resize(bgr, (AIService._INPUT_SIZE, AIService._INPUT_SIZE))
        img = img.astype(np.float32) - AIService._RGB_MEAN
        img = img.transpose(2, 0, 1)[None]  # [1, 3, H, W]

        # Inference
        cls_out, bbox_out, ldm_out = session.run(None, {"input": img})

        # cls đã softmax (từ _SoftmaxWrapper trong export)
        scores = cls_out[0, :, 1]

        mask = scores > min_confidence
        if not mask.any():
            return []

        # Decode TRƯỚC filter — cần broadcast với priors
        boxes = AIService._decode_boxes(bbox_out[0])
        landmarks = AIService._decode_landmarks(ldm_out[0])

        scores = scores[mask]
        boxes = boxes[mask]
        landmarks = landmarks[mask]

        # NMS
        keep = AIService._nms(boxes, scores, AIService.DET_NMS_THRESHOLD)
        boxes = boxes[keep]
        scores = scores[keep]
        landmarks = landmarks[keep]

        # Scale to pixel coords
        boxes[:, 0::2] *= w_orig
        boxes[:, 1::2] *= h_orig
        landmarks[:, 0::2] *= w_orig
        landmarks[:, 1::2] *= h_orig

        # Sort by score descending
        order = scores.argsort()[::-1]

        results = []
        for idx in order:
            x1, y1, x2, y2 = boxes[idx]
            lm = landmarks[idx].reshape(5, 2)
            results.append({
                "bbox": (
                    max(0, int(y1)),           # top
                    min(w_orig, int(x2)),      # right
                    min(h_orig, int(y2)),      # bottom
                    max(0, int(x1)),           # left
                ),
                "landmarks": lm,
                "score": float(scores[idx]),
            })

        return results

    # ------------------------------------------------------------------ #
    #  2. ALIGN + ENCODE — MobileFaceNet 128-dim
    # ------------------------------------------------------------------ #

    @staticmethod
    def _align_face(rgb_image, landmarks, output_size=112):
        """Align mặt về 112×112 (chuẩn ArcFace) qua similarity transform."""
        M, _ = cv2.estimateAffinePartial2D(
            landmarks.astype(np.float32),
            AIService._REF_LANDMARKS,
            method=cv2.LMEDS,
        )
        if M is None:
            return cv2.resize(rgb_image, (output_size, output_size))
        return cv2.warpAffine(
            rgb_image, M, (output_size, output_size), borderValue=0
        )

    @staticmethod
    def _encode_face(aligned_rgb):
        """Chạy MobileFaceNet → embedding 128-dim L2-normalized.

        Flip augmentation tăng accuracy ~0.3-0.5%.
        """
        img = (aligned_rgb.astype(np.float32) - 127.5) / 127.5
        img = img.transpose(2, 0, 1)[None]  # NCHW

        session = AIService._get_recognizer()
        emb1 = session.run(None, {"input": img})[0][0]
        emb2 = session.run(None, {"input": img[:, :, :, ::-1].copy()})[0][0]

        emb = emb1 + emb2
        return emb / np.linalg.norm(emb)

    @staticmethod
    def encode_face(rgb_image, face_location=None):
        """
        Detect + align + encode 1 khuôn mặt → vector 128 chiều.
        Nếu truyền face_location thì crop vùng đó (nhưng vẫn cần detect
        landmarks trong vùng crop).
        Output: numpy array 128-dim, hoặc None nếu không encode được.
        """
        if face_location is not None:
            top, right, bottom, left = face_location
            crop = rgb_image[top:bottom, left:right]
            detections = AIService.detect_faces(crop)
            if not detections:
                return None
            best = max(detections, key=lambda d: d["score"])
            aligned = AIService._align_face(crop, best["landmarks"])
        else:
            detections = AIService.detect_faces(rgb_image)
            if not detections:
                return None
            best = max(
                detections,
                key=lambda d: (d["bbox"][2] - d["bbox"][0]) *
                              (d["bbox"][1] - d["bbox"][3])
            )
            aligned = AIService._align_face(rgb_image, best["landmarks"])

        return AIService._encode_face(aligned)

    # ------------------------------------------------------------------ #
    #  2b. ANTI-SPOOFING — MiniFASNet v3
    # ------------------------------------------------------------------ #

    @staticmethod
    def _crop_for_antispoof(rgb_image, bbox):
        """Cắt vùng ảnh đúng như lúc train MiniFASNet.

        Khác hẳn _align_face: ở đây lấy crop VUÔNG quanh bbox nhân 1.4 rồi
        resize, không dùng similarity transform. Model cần nhìn thấy phần
        xung quanh mặt (viền màn hình, mép giấy in, moire) để phân biệt
        thật/giả. Dùng nhầm ảnh align là sai miền, model vẫn chạy nhưng
        kết quả vô nghĩa.

        Tham chiếu: training/antispoofing/data/dataset.py::_expand_bbox
        và preprocess_val.

        **bbox theo thứ tự `(top, right, bottom, left)`**, đúng như
        `detect_faces()` trả về. KHÔNG phải `(x1, y1, x2, y2)`. Giải nén nhầm
        thì tâm ngang và tâm dọc bị hoán đổi, crop rơi vào vùng vai ngực thay
        vì mặt, model vẫn chạy và vẫn ra số nhưng số đó vô nghĩa. Đã mắc đúng
        lỗi này một lần (22/9/2026), làm hỏng toàn bộ phép đo trên Pi Camera.

        Output: numpy NCHW float32, hoặc None nếu crop rỗng.
        """
        top, right, bottom, left = bbox
        h, w = rgb_image.shape[:2]

        cx = (left + right) / 2
        cy = (top + bottom) / 2
        side = max(right - left, bottom - top) * AIService.ANTISPOOF_CROP_SCALE

        nx1 = int(max(0, cx - side / 2))
        ny1 = int(max(0, cy - side / 2))
        nx2 = int(min(w, cx + side / 2))
        ny2 = int(min(h, cy + side / 2))

        if nx2 - nx1 < 2 or ny2 - ny1 < 2:
            return None

        crop = rgb_image[ny1:ny2, nx1:nx2]

        # Lúc train ảnh đọc bằng cv2.imread nên là BGR. Pipeline app dùng RGB.
        crop = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)

        size = AIService.ANTISPOOF_INPUT_SIZE
        crop = cv2.resize(crop, (size, size))

        # Chỉ chia 255, KHÔNG trừ mean (khớp preprocess_val)
        img = crop.astype(np.float32) / 255.0
        return img.transpose(2, 0, 1)[None]

    @staticmethod
    def check_liveness(rgb_image, bbox):
        """Kiểm tra mặt thật hay giả mạo.

        Output: (is_live: bool, live_prob: float)

        Fail-closed: không nạp được model, crop hỏng hay lỗi inference đều
        trả về (False, 0.0). Người dùng vẫn vào được bằng mật khẩu.
        Đặt env DISABLE_ANTISPOOF=1 để bỏ qua hoàn toàn.
        """
        if AIService.ANTISPOOF_DISABLED:
            return True, 1.0

        session = AIService._get_antispoof()
        if session is None:
            return False, 0.0

        img = AIService._crop_for_antispoof(rgb_image, bbox)
        if img is None:
            return False, 0.0

        try:
            logits = session.run(None, {session.get_inputs()[0].name: img})[0]
        except Exception as e:
            print(f"[AIService] Lỗi inference anti-spoofing: {e}")
            return False, 0.0

        # Softmax thủ công. Cột 0 = P(live), cột 1 = P(spoof).
        # Convention nhãn 0=live, 1=spoof — xem
        # training/antispoofing/data/dataset.py dòng 352. Rất dễ đảo nhầm.
        row = logits[0].astype(np.float64)
        exp = np.exp(row - row.max())
        live_prob = float(exp[0] / exp.sum())

        return live_prob >= AIService.SPOOF_THRESHOLD, round(live_prob, 4)

    # ------------------------------------------------------------------ #
    #  3. MATCH — cosine similarity với database
    # ------------------------------------------------------------------ #

    @staticmethod
    def find_match(encoding):
        """
        So khớp encoding với tất cả khuôn mặt trong DB.
        Cosine similarity, match khi sim >= MATCH_THRESHOLD.

        Output: (user_id, confidence 0..1)
        """
        if encoding is None:
            return None, 0.0

        all_faces = FaceData.query.filter(
            FaceData.face_encoding.isnot(None)
        ).all()

        if not all_faces:
            return None, 0.0

        best_user_id = None
        best_score = -1.0

        for face in all_faces:
            db_encoding = decode_embedding(face.face_encoding)
            if db_encoding is None or db_encoding.shape != np.shape(encoding):
                continue
            # Dot product = cosine similarity (cả 2 đã L2-normalize)
            sim = float(np.dot(db_encoding, encoding))
            if sim > best_score:
                best_score = sim
                best_user_id = face.user_id

        if best_score >= AIService.MATCH_THRESHOLD:
            return best_user_id, round(best_score, 4)
        return None, round(max(best_score, 0.0), 4)

    # ------------------------------------------------------------------ #
    #  4. REGISTER — đăng ký khuôn mặt mới
    # ------------------------------------------------------------------ #

    @staticmethod
    def register_face(user_id, rgb_image):
        """
        Đăng ký khuôn mặt cho user.
        Output: (success: bool, message: str)
        """
        AIService.ensure_face_dir()

        detections = AIService.detect_faces(rgb_image)
        if not detections:
            return False, "Không tìm thấy khuôn mặt trong ảnh."

        # Chọn mặt lớn nhất (gần camera nhất)
        best = max(
            detections,
            key=lambda d: (d["bbox"][2] - d["bbox"][0]) *
                          (d["bbox"][1] - d["bbox"][3])
        )
        aligned = AIService._align_face(rgb_image, best["landmarks"])
        encoding = AIService._encode_face(aligned)

        if encoding is None:
            return False, "Không thể mã hóa khuôn mặt."

        # Kiểm tra trùng — mặt này đã thuộc user khác chưa?
        matched_user, confidence = AIService.find_match(encoding)
        dup_threshold = 0.55
        if matched_user and matched_user != user_id and confidence >= dup_threshold:
            return False, "Khuôn mặt này đã được đăng ký cho người dùng khác."

        # Lưu ảnh
        filename = f"user_{user_id}_{len(os.listdir(AIService.FACE_IMAGE_DIR))}.jpg"
        filepath = os.path.join(AIService.FACE_IMAGE_DIR, filename)

        bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(filepath, bgr_image)

        # Lưu vào DB
        face_data = FaceData(
            user_id=user_id,
            image_path=f"faces/{filename}",
            face_encoding=encode_embedding(encoding),
        )

        db.session.add(face_data)
        db.session.commit()

        return True, "Đăng ký khuôn mặt thành công."

    # ------------------------------------------------------------------ #
    #  5. RECOGNIZE — pipeline hoàn chỉnh
    # ------------------------------------------------------------------ #

    @staticmethod
    def recognize(rgb_image):
        """
        Pipeline nhận diện: ảnh → user_id + confidence + kiểm tra mặt giả.

        Output: (user_id, confidence, face_location, live_prob)

        4 trường hợp:
          - Không có mặt:      (None, 0.0,  None, None)
          - Có mặt, không khớp:(None, conf, bbox, None)   ← không chạy anti-spoof
          - Khớp, mặt thật:    (user_id, conf, bbox, live_prob)
          - Khớp, mặt giả:     (None, conf, bbox, live_prob)  ← user_id ép về None

        Ở trường hợp cuối, user_id bị ép về None để caller nào quên xử lý
        live_prob cũng không thể mở tủ. Muốn phân biệt "mặt lạ" với "mặt giả"
        thì xem live_prob: khác None và nhỏ hơn SPOOF_THRESHOLD là giả mạo.

        Anti-spoofing chỉ chạy SAU khi đã khớp người, vừa đỡ tốn một lần
        inference cho mỗi khung hình trống, vừa không ảnh hưởng bảo mật vì
        mặt không khớp thì đằng nào cũng bị từ chối.
        """
        r = AIService.recognize_detail(rgb_image)
        return r["user_id"], r["confidence"], r["bbox"], r["live_prob"]

    @staticmethod
    def recognize_detail(rgb_image):
        """Như recognize() nhưng trả dict, thêm matched_user_id.

        matched_user_id là người mà khuôn mặt khớp TRƯỚC khi xét anti-spoofing.
        Chỉ dùng để ghi nhật ký ("ai đó cầm ảnh của X"), không bao giờ dùng để
        mở tủ. Mở tủ chỉ dựa vào user_id, vốn bị ép None khi nghi mặt giả.
        """
        result = {"user_id": None, "matched_user_id": None, "confidence": 0.0,
                  "bbox": None, "live_prob": None}

        detections = AIService.detect_faces(rgb_image)
        if not detections:
            return result

        best = max(
            detections,
            key=lambda d: (d["bbox"][2] - d["bbox"][0]) *
                          (d["bbox"][1] - d["bbox"][3])
        )
        aligned = AIService._align_face(rgb_image, best["landmarks"])
        encoding = AIService._encode_face(aligned)

        result["bbox"] = best["bbox"]
        if encoding is None:
            return result

        user_id, confidence = AIService.find_match(encoding)
        result["confidence"] = confidence
        if user_id is None:
            return result

        result["matched_user_id"] = user_id
        is_live, live_prob = AIService.check_liveness(rgb_image, best["bbox"])
        result["live_prob"] = live_prob
        if is_live:
            result["user_id"] = user_id
        return result

    # ------------------------------------------------------------------ #
    #  6. DELETE — xóa khuôn mặt đã đăng ký
    # ------------------------------------------------------------------ #

    @staticmethod
    def delete_faces(user_id):
        """Xóa tất cả FaceData + file ảnh của user. Trả về số ảnh đã xóa."""
        faces = FaceData.query.filter_by(user_id=user_id).all()
        count = len(faces)

        for face in faces:
            if face.image_path:
                filepath = os.path.join(
                    os.path.dirname(AIService.FACE_IMAGE_DIR),
                    face.image_path,
                )
                if os.path.exists(filepath):
                    os.remove(filepath)
            db.session.delete(face)

        db.session.commit()
        return count

    @staticmethod
    def get_face_count(user_id):
        """Đếm số ảnh khuôn mặt đã đăng ký của user."""
        return FaceData.query.filter_by(user_id=user_id).count()
