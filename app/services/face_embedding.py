"""Đọc/ghi vector khuôn mặt (embedding) trong cột face_data.face_encoding.

Lưu dạng byte float32 thô (128 chiều = 512 byte), đọc lại bằng np.frombuffer.

Trước 22/11/2026 cột này lưu bằng pickle và đọc bằng pickle.loads. pickle chạy
được mã tuỳ ý khi nạp, nên ai ghi được vào DB (ví dụ qua phpMyAdmin) là chạy được
mã trên Pi ở lần nhận diện mặt tiếp theo. Migration b7d9f1a3c5e7 đã đổi dữ liệu cũ
sang dạng thô; code ở đây KHÔNG bao giờ gọi pickle.
"""

import numpy as np

EMBEDDING_DTYPE = np.float32


def encode_embedding(vector):
    """numpy array (hoặc list) → bytes float32 thô để lưu DB."""
    return np.asarray(vector, dtype=EMBEDDING_DTYPE).reshape(-1).tobytes()


def decode_embedding(blob):
    """bytes trong DB → numpy array float32, hoặc None nếu không đúng định dạng.

    Không đúng định dạng (dữ liệu cũ chưa đổi, rác, hay bị sửa tay) thì bỏ qua
    dòng đó thay vì cố đoán, nên dữ liệu lạ không bao giờ được thực thi.
    """
    if not blob or len(blob) % np.dtype(EMBEDDING_DTYPE).itemsize:
        return None
    vector = np.frombuffer(blob, dtype=EMBEDDING_DTYPE)
    if not np.all(np.isfinite(vector)):
        return None
    return vector
