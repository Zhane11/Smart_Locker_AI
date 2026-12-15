"""face_data.face_encoding: doi tu pickle sang byte float32 tho

Code cu luu vector khuon mat bang pickle.dumps va doc bang pickle.loads. pickle
chay duoc ma tuy y khi nap, nen ai ghi duoc vao DB (vd qua phpMyAdmin) la chay
duoc ma tren Pi o lan nhan dien mat tiep theo. Tu ban nay app chi doc byte float32
tho (app/services/face_embedding.py).

Migration nay doc pickle cu bang bo nap CHI CHO PHEP cac lop numpy can thiet de
dung lai mang. Pickle chua bat ky thu gi khac (ma doc) thi khong nap, cot do dat
NULL va nguoi dung phai dang ky lai khuon mat.

Revision ID: b7d9f1a3c5e7
Revises: a6c8e0f2b4d6
Create Date: 2026-11-22

"""
import io
import pickle

import numpy as np
import sqlalchemy as sa
from alembic import op


revision = 'b7d9f1a3c5e7'
down_revision = 'a6c8e0f2b4d6'
branch_labels = None
depends_on = None


# Cac ham numpy dung de dung lai mot mang khi unpickle (numpy 1.x va 2.x,
# giao thuc pickle 2-5). Khong ham nao chay ma tuy y.
_ALLOWED = {
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy.core.numeric", "_frombuffer"),
    ("numpy._core.numeric", "_frombuffer"),
    # Giao thuc 2 ma hoa chuoi byte qua _codecs.encode (chi doi str -> bytes)
    ("_codecs", "encode"),
}


class _NumpyOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"khong cho phep {module}.{name}")


def _looks_like_pickle(blob):
    return len(blob) >= 2 and blob[0] == 0x80 and blob[1] in (2, 3, 4, 5)


def legacy_to_raw(blob):
    """Bytes cu trong DB -> bytes float32 tho, hoac None neu khong doi duoc."""
    if not blob:
        return None
    blob = bytes(blob)
    if _looks_like_pickle(blob):
        try:
            obj = _NumpyOnlyUnpickler(io.BytesIO(blob)).load()
            arr = np.asarray(obj, dtype=np.float32).reshape(-1)
        except Exception:
            arr = None
        if arr is not None and arr.size and np.all(np.isfinite(arr)):
            return arr.tobytes()
        return None   # trong nhu pickle ma khong nap duoc an toan: bo
    # Khong phai pickle: neu do dai hop voi float32 thi coi la dang tho san
    if len(blob) % 4 == 0 and np.all(np.isfinite(np.frombuffer(blob, np.float32))):
        return blob
    return None


def upgrade():
    bind = op.get_bind()
    rows = bind.execute(sa.text(
        "SELECT id, face_encoding FROM face_data WHERE face_encoding IS NOT NULL"
    )).fetchall()
    converted = dropped = 0
    for row_id, blob in rows:
        raw = legacy_to_raw(blob)
        if raw is None:
            dropped += 1
        elif raw == bytes(blob):
            continue
        else:
            converted += 1
        bind.execute(sa.text("UPDATE face_data SET face_encoding = :b WHERE id = :i"),
                     {"b": raw, "i": row_id})
    print(f"[b7d9f1a3c5e7] face_data: doi {converted} dong, bo {dropped} dong khong hop le")


def downgrade():
    # Tra ve pickle de code cu doc duoc. pickle.dumps chi GHI, khong chay ma.
    bind = op.get_bind()
    rows = bind.execute(sa.text(
        "SELECT id, face_encoding FROM face_data WHERE face_encoding IS NOT NULL"
    )).fetchall()
    for row_id, blob in rows:
        blob = bytes(blob)
        if _looks_like_pickle(blob) or len(blob) % 4:
            continue
        arr = np.frombuffer(blob, np.float32).copy()
        bind.execute(sa.text("UPDATE face_data SET face_encoding = :b WHERE id = :i"),
                     {"b": pickle.dumps(arr), "i": row_id})
