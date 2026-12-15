"""Bộ kiểm kích thước hộp YOLO (chỉ dùng trong eval_vat_la.py, chưa dùng trong app)."""
import numpy as np

from app.services import item_size_check as sc

SIZES = {"but_bi": {"long": {"0.5": 400.0, "99.5": 540.0}, "short": {"0.5": 25.0, "99.5": 50.0}}}


def _det(name, w, h, angle=0.0):
    c, s = np.cos(angle), np.sin(angle)
    pts = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    rot = pts @ np.array([[c, -s], [s, c]]).T + (400, 300)
    return {"name": name, "poly": rot}


def test_obb_sides_ignores_rotation():
    long_side, short_side = sc.obb_sides(_det("but_bi", 30, 480, angle=0.7)["poly"])
    assert abs(long_side - 480) < 1e-6 and abs(short_side - 30) < 1e-6


def test_box_inside_registered_range_is_kept():
    kept, rejected = sc.check([_det("but_bi", 480, 30)], SIZES, tol=0.0)
    assert len(kept) == 1 and not rejected


def test_box_too_short_or_too_wide_is_rejected_with_reason():
    kept, rejected = sc.check([_det("but_bi", 300, 30), _det("but_bi", 480, 80)], SIZES, tol=0.1)
    assert not kept
    assert "dai 300" in rejected[0]["size_reason"]
    assert "ngan 80" in rejected[1]["size_reason"]


def test_tolerance_widens_the_range():
    det = _det("but_bi", 570, 30)
    assert sc.check([det], SIZES, tol=0.0)[1]
    assert sc.check([det], SIZES, tol=0.1)[0]


def test_unregistered_class_is_kept():
    kept, rejected = sc.check([_det("so_tay", 10, 10)], SIZES, tol=0.0)
    assert len(kept) == 1 and not rejected
