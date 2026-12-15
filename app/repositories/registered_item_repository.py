"""Kho vật đăng ký (ngăn 1): một file JSON + thư mục ảnh trong instance/, không cần migration DB.

instance/registered_items/
    registry.json            danh sách vật (bản nháp, đang dùng, đã xoá) và yêu cầu train
    <key>/photos/NN_full.jpg ảnh chụp gốc của camera khay (1600×1200)
    <key>/photos/NN_crop.jpg ảnh cắt quanh vật (độ phân giải gốc)
    <key>/photos/NN_mask.png mặt nạ vật của ảnh cắt (0/255)
    <key>/enroll.npz         vector DINOv3 + điểm XFeat của bộ nhận tạm
instance/tray_models/
    current.json             model YOLO đang dùng (do laptop ghi sau khi qua kiểm tra)
    train_status.json        trạng thái lần train gần nhất của laptop (laptop ghi)
    train_request.json       yêu cầu train / huỷ train do admin bấm trên web (app ghi)
    laptop_agent.json        nhịp tim của chương trình trực trên laptop (laptop ghi)
    <thế hệ>/tray_obb.onnx   các model laptop gửi lên

Laptop đọc registry.json + ảnh, không bao giờ ghi registry.json (chỉ app ghi), nên không tranh ghi.
Mỗi file trong tray_models/ cũng chỉ có một bên ghi (ghi chú ở trên).
"""
import json
import os
import shutil
import threading

REG_DIR = "registered_items"
MODEL_DIR = "tray_models"

_lock = threading.RLock()


class RegisteredItemRepository:

    @staticmethod
    def root(instance_path):
        return os.path.join(instance_path, REG_DIR)

    @staticmethod
    def item_dir(instance_path, key):
        return os.path.join(instance_path, REG_DIR, key)

    @staticmethod
    def photo_dir(instance_path, key):
        return os.path.join(instance_path, REG_DIR, key, "photos")

    @staticmethod
    def models_root(instance_path):
        return os.path.join(instance_path, MODEL_DIR)

    @staticmethod
    def lock():
        return _lock

    @staticmethod
    def _read_json(path, default):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return default

    @staticmethod
    def _write_json(path, data):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)

    @classmethod
    def load(cls, instance_path):
        with _lock:
            data = cls._read_json(os.path.join(cls.root(instance_path), "registry.json"), {})
        data.setdefault("items", {})
        data.setdefault("next_id", 1)
        data.setdefault("train_requested_at", None)
        return data

    @classmethod
    def save(cls, instance_path, data):
        with _lock:
            cls._write_json(os.path.join(cls.root(instance_path), "registry.json"), data)

    @classmethod
    def remove_item_dir(cls, instance_path, key):
        path = cls.item_dir(instance_path, key)
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)

    @classmethod
    def model_manifest(cls, instance_path):
        return cls._read_json(os.path.join(cls.models_root(instance_path), "current.json"), None)

    @classmethod
    def save_model_manifest(cls, instance_path, data):
        path = os.path.join(cls.models_root(instance_path), "current.json")
        if data is None:
            if os.path.isfile(path):
                os.replace(path, path + ".off")
            return
        cls._write_json(path, data)

    @classmethod
    def train_status(cls, instance_path):
        return cls._read_json(os.path.join(cls.models_root(instance_path), "train_status.json"), None)

    @classmethod
    def train_request(cls, instance_path):
        return cls._read_json(os.path.join(cls.models_root(instance_path), "train_request.json"), None)

    @classmethod
    def save_train_request(cls, instance_path, data):
        cls._write_json(os.path.join(cls.models_root(instance_path), "train_request.json"), data)

    @classmethod
    def laptop_agent(cls, instance_path):
        return cls._read_json(os.path.join(cls.models_root(instance_path), "laptop_agent.json"), None)
