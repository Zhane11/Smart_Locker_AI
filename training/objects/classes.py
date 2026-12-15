"""Danh mục đồ vật ngăn 1. Nơi DUY NHẤT định nghĩa lớp cho model YOLO.

Thứ tự trong CLASSES chính là class id trong file nhãn YOLO (0, 1, 2...).
Đổi thứ tự sau khi đã gán nhãn là hỏng hết nhãn, nên chỉ THÊM lớp mới vào cuối.

Khi gán nhãn trên CVAT/Roboflow phải tạo nhãn đúng tên và đúng thứ tự này.
"""

CLASSES = [
    "but_bi",      # 0 bút bi
    "so_tay",      # 1 sổ tay
    "bang_keo",    # 2 băng keo
    "kep_giay",    # 3 kẹp giấy
    "hop_ghim",    # 4 hộp ghim
]

# Tên tiếng Việt để hiện trên kiosk / web admin
VI_NAMES = {
    "but_bi": "Bút bi",
    "so_tay": "Sổ tay",
    "bang_keo": "Băng keo",
    "kep_giay": "Kẹp giấy",
    "hop_ghim": "Hộp ghim",
}

# Nhãn VÙNG VẬT LẠ, chỉ dùng để chấm phát hiện vật lạ (eval_vat_la.py), KHÔNG train.
# Trên CVAT thêm hai nhãn này SAU 5 lớp trên (id 5, 6). build_dataset.py tự bỏ các dòng này
# khi dựng bộ train/val/test cho YOLO.
FOREIGN_LABELS = [
    "vat_la_khac_loai",  # 5 không thuộc lớp nào (điện thoại, kéo, hộp giấy...)
    "vat_la_cung_loai",  # 6 cùng loại với một lớp nhưng khác mẫu (bút khác, sổ khác...)
]
FOREIGN_IDS = {len(CLASSES) + i for i in range(len(FOREIGN_LABELS))}
