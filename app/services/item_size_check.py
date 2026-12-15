"""Kiểm kích thước hộp YOLO so với kích thước đã đăng ký của 5 món mẫu.

Camera khay gắn cố định nên mỗi món mẫu có kích thước pixel gần như không đổi. Một hộp YOLO có cạnh
dài hoặc cạnh ngắn nằm ngoài khoảng đã đăng ký của lớp đó (nới thêm `tol`) bị coi là KHÔNG phải món
mẫu: không đếm, và không được dùng để che vùng thay đổi trong phép so ảnh nền (nên vùng đó có thể bị báo
là vật lạ).

Khoảng đăng ký lấy từ nhãn tay của ảnh thật (training/objects/do_kich_thuoc_mau.py), phân vị 0,5 và
99,5 của cạnh dài và cạnh ngắn. Chưa dùng trong app: chỉ chạy trong eval_vat_la.py (cấu hình M5) để đo
xem có ích không.

Giới hạn đã biết (đo 8/12 trên dữ liệu phát triển): vật lạ cùng loại có kích thước gần món mẫu (bút khác
dài 487-500 px như bút mẫu; cạnh điện thoại bị nhận thành bút 351-387 px, trong khi bút mẫu bị che còn
314 px), nên kích thước một mình khó tách được.
"""
import json
import math

import numpy as np

LOW_PCT = "0.5"
HIGH_PCT = "99.5"


def load_sizes(path):
    return json.loads(open(path, encoding="utf-8").read())["classes"]


def obb_sides(poly):
    """Cạnh dài, cạnh ngắn của tứ giác 4 đỉnh (trung bình hai cạnh đối diện)."""
    p = np.asarray(poly, dtype=np.float64).reshape(4, 2)
    a = (np.linalg.norm(p[1] - p[0]) + np.linalg.norm(p[3] - p[2])) / 2
    b = (np.linalg.norm(p[2] - p[1]) + np.linalg.norm(p[0] - p[3])) / 2
    return max(a, b), min(a, b)


def size_range(sizes, name, tol):
    """((dài_min, dài_max), (ngắn_min, ngắn_max)) đã nới tol, hoặc None nếu lớp chưa đăng ký."""
    item = sizes.get(name)
    if item is None:
        return None
    return tuple((item[k][LOW_PCT] * (1 - tol), item[k][HIGH_PCT] * (1 + tol)) for k in ("long", "short"))


def check(detections, sizes, tol=0.1, names=None):
    """Tách hộp YOLO thành (hợp lệ, bị loại). Mỗi hộp cần "poly" và "name" (hoặc "cls" kèm names).

    Hộp bị loại được thêm khoá "size_reason" (cạnh nào lệch). Lớp chưa có trong sizes thì giữ nguyên.
    """
    kept, rejected = [], []
    for det in detections:
        name = det.get("name") or (names[det["cls"]] if names else None)
        rng = size_range(sizes, name, tol)
        if rng is None:
            kept.append(det)
            continue
        long_side, short_side = obb_sides(det["poly"])
        reasons = []
        for label, value, (lo, hi) in (("dai", long_side, rng[0]), ("ngan", short_side, rng[1])):
            if value < lo:
                reasons.append(f"{label} {value:.0f} < {math.floor(lo)}")
            elif value > hi:
                reasons.append(f"{label} {value:.0f} > {math.ceil(hi)}")
        if reasons:
            rejected.append({**det, "size_reason": "; ".join(reasons)})
        else:
            kept.append(det)
    return kept, rejected
