"""Đăng ký vật mới cho ngăn 1 (tính năng thêm, mặc định TẮT).

Luồng:
  1. Admin tạo bản nháp (tên vật), đặt MỘT vật vào khay trống, đóng cửa, bấm chụp; mỗi ảnh được kiểm
     (một vật, không chạm mép, đủ lớn, không trùng món đã có; loá đèn chỉ cảnh báo) rồi cắt ra theo ảnh khay trống.
  2. Đủ ảnh thì "Hoàn tất": dựng kho nhận tạm (DINOv3 + XFeat), thêm vật vào item_catalog
     (yolo_class = mã vật) nên kiosk khai báo và trang tồn kho tự có dòng cho vật mới, rồi ghi yêu cầu train.
  3. Mỗi lần chụp khay: vùng khác nền mà YOLO không giải thích được thì đưa qua bộ nhận tạm; khớp vật
     nào thì đếm là vật đó thay vì báo vật lạ.
  4. Laptop train xong (training/registration/train_registered.py) gửi model mới kèm tên lớp = mã vật;
     từ đó YOLO đếm vật mới như 5 món mẫu. Model chỉ được thay khi qua kiểm tra trên S04.
  5. Xoá vật có hiệu lực ngay: bỏ khỏi kho nhận tạm và bỏ mọi kết quả YOLO của lớp đó; vật mất khỏi kiosk
     (yolo_class = NULL) nhưng lịch sử lấy/bỏ vẫn giữ.

Bật/tắt: Cấu hình hệ thống, khoá `item_registration_enabled` = 1 (trang Đăng ký vật có nút bật/tắt).
Tắt thì app chạy y như trước khi có tính năng này (model gốc app/static/models/tray_obb.onnx).
"""
import hashlib
import os
import re
import threading
import time
from datetime import datetime

import cv2
import numpy as np
from flask import current_app

from app.repositories.registered_item_repository import RegisteredItemRepository as Repo

BASE_CLASSES = ("but_bi", "so_tay", "bang_keo", "kep_giay", "hop_ghim")
CONFIG_KEY = "item_registration_enabled"
CATEGORY = "Vật đăng ký"


class PhotoCheck:
    """Ngưỡng kiểm ảnh đăng ký (ảnh 800×600 như lúc so ảnh nền)."""
    MIN_AREA = 5000          # giống ngưỡng vật lạ của app; nhỏ hơn thì camera khó nhận
    PIECE_AREA = 1500        # mảnh nhỏ hơn bỏ qua (nhiễu)
    BORDER = 3               # px: vùng chạm mép khung
    FRAGMENT_RATIO = 0.25    # mảnh rời cạnh vật > 25% diện tích vật: cắt không trọn
    FRAGMENT_REACH = 40
    GLARE_LEVEL = 250
    GLARE_WARN = 0.08
    GLARE_HEAVY = 0.20       # trên mức này chỉ đổi câu cảnh báo, không từ chối ảnh
    LOW_TEXTURE_KP = 60      # ít điểm XFeat hơn thế: nhận tạm khó xác nhận
    SIMILAR_COS = 0.65       # cảnh báo "giống vật X"
    BASE_DUP_CONF = 0.5


class RegisteredItemService:
    MIN_PHOTOS = 6
    RECOMMENDED_PHOTOS = 10
    MAX_PHOTOS = 30
    MANY_ITEMS_WARN = 25
    CAPTURE_ACTIVE_SECONDS = 15 * 60
    LAPTOP_ONLINE_SECONDS = 60      # nhịp tim laptop cũ hơn thế: coi như laptop tắt / mất mạng
    TRAIN_LOST_SECONDS = 180        # đang train mà quá thế không có tin: mất liên lạc với laptop

    # Có thể thay khi test (không cần file model DINOv3/XFeat)
    recognizer_factory = None

    _rec_lock = threading.RLock()
    _recognizer = None
    _recognizer_error = None
    _gallery = None          # {key: enroll data} của vật đang dùng
    _gallery_sig = None

    GUIDE = [
        "Mặt trên, nằm ngang, giữa khay",
        "Mặt trên, nằm dọc",
        "Mặt trên, xoay chéo khoảng 45°",
        "Mặt trên, sát mép trái (không chạm mép khung)",
        "Mặt trên, sát mép phải",
        "Mặt trên, ở góc trên hoặc góc dưới khay",
        "Lật mặt dưới, nằm ngang",
        "Lật mặt dưới, xoay chéo",
        "Nằm nghiêng / dựng cạnh (nếu vật đặt được như vậy)",
        "Một tư thế khác người dùng hay đặt",
    ]

    # ------------------------------------------------------------------ #
    #  Bật / tắt
    # ------------------------------------------------------------------ #

    @staticmethod
    def enabled():
        if os.environ.get("DISABLE_ITEM_REGISTRATION") == "1":
            return False
        try:
            from app.services.system_config_service import SystemConfigService
            return str(SystemConfigService.get_value(CONFIG_KEY, "0")).strip() == "1"
        except Exception:
            return False

    @staticmethod
    def set_enabled(on):
        from app.services.system_config_service import SystemConfigService
        SystemConfigService.set_value(
            CONFIG_KEY, "1" if on else "0",
            "Bật (1) / tắt (0) tính năng đăng ký vật mới cho ngăn 1")

    # ------------------------------------------------------------------ #
    #  Đọc danh sách
    # ------------------------------------------------------------------ #

    @staticmethod
    def _ip():
        return current_app.instance_path

    @staticmethod
    def _now():
        return datetime.now().astimezone().isoformat(timespec="seconds")

    @classmethod
    def registry(cls):
        return Repo.load(cls._ip())

    @classmethod
    def get(cls, key):
        return cls.registry()["items"].get(key)

    @classmethod
    def active_items(cls):
        return {k: v for k, v in cls.registry()["items"].items() if v.get("status") == "active"}

    @classmethod
    def model_manifest(cls):
        return Repo.model_manifest(cls._ip())

    @classmethod
    def model_classes(cls):
        man = cls.model_manifest()
        return set(man.get("classes") or []) if man else set()

    @staticmethod
    def _age(stamp):
        """Số giây từ mốc ISO tới giờ (None nếu không đọc được)."""
        try:
            return max(0.0, time.time() - datetime.fromisoformat(stamp).timestamp())
        except (TypeError, ValueError):
            return None

    @classmethod
    def laptop_status(cls):
        """Chương trình trực trên laptop (training/registration/laptop_agent.py) có đang chạy không."""
        agent = Repo.laptop_agent(cls._ip()) or {}
        age = cls._age(agent.get("last_seen"))
        return {
            "online": age is not None and age <= cls.LAPTOP_ONLINE_SECONDS,
            "last_seen": agent.get("last_seen"),
            "age": age,
            "host": agent.get("host"),
            "busy": bool(agent.get("busy")),
            "gpu": agent.get("gpu"),
            "note": agent.get("note"),
        }

    @classmethod
    def train_status(cls, laptop=None):
        """Trạng thái lần train gần nhất do laptop ghi. Đang chạy mà lâu không có tin (cả trạng thái
        lẫn nhịp tim laptop) thì đổi thành "lost": laptop tắt, ngủ hoặc mất mạng giữa chừng."""
        st = Repo.train_status(cls._ip())
        if st and st.get("state") == "running":
            laptop = cls.laptop_status() if laptop is None else laptop
            ages = [a for a in (cls._age(st.get("heartbeat") or st.get("started_at")), laptop.get("age"))
                    if a is not None]
            if not ages or min(ages) > cls.TRAIN_LOST_SECONDS:
                st = dict(st, state="lost")
        return st

    @classmethod
    def train_request(cls):
        return Repo.train_request(cls._ip())

    @classmethod
    def train_view(cls):
        """Mọi thứ trang web cần để vẽ khung "Train trên laptop" (cũng trả cho /items/train.json)."""
        laptop = cls.laptop_status()
        st = cls.train_status(laptop) or {}
        req = cls.train_request() or {}
        reg = cls.registry()
        active = cls.active_items()
        manifest = cls.model_manifest()

        req_id = req.get("id")
        cancelled = bool(req_id) and req.get("cancel_id") == req_id
        picked = bool(req_id) and st.get("request_id") == req_id
        stop_running = bool(st.get("request_id")) and req.get("cancel_running") == st.get("request_id")
        waiting = bool(req_id) and not cancelled and not picked
        state = st.get("state")

        if state in ("running", "lost"):
            phase = state
        elif waiting:
            phase = "requested"
        elif state:
            phase = state
        else:
            phase = "none"

        prog = dict(st.get("progress") or {})
        percent = 100 if phase == "done" else prog.get("percent")

        # có thay đổi (đăng ký / xoá) sau lần train gần nhất mà chưa gửi yêu cầu
        changed_at = reg.get("train_requested_at")
        last_start = req.get("requested_at") if waiting or phase in ("running", "lost") else st.get("started_at")
        pending_change = bool(changed_at) and (not last_start or changed_at > last_start)
        in_model = cls.model_classes()
        untrained = sorted(k for k in active if k not in in_model)

        if phase == "requested":
            if laptop["online"]:
                message = "Laptop đã thấy yêu cầu, sắp bắt đầu."
            else:
                message = ("Đã gửi yêu cầu. Laptop đang tắt hoặc chưa chạy chương trình trực, "
                           "train sẽ tự bắt đầu khi laptop bật lên.")
        elif phase == "running":
            message = st.get("step") or "Đang train."
            if waiting:
                message += " Có yêu cầu mới: sẽ train lại ngay sau lượt này."
        elif phase == "lost":
            message = ("Mất liên lạc với laptop từ " + str(st.get("heartbeat") or st.get("started_at"))
                       + " (laptop tắt, ngủ hoặc mất mạng). Pi vẫn dùng model cũ và nhận tạm. "
                       "Laptop có mạng lại thì tự báo tiếp; laptop đã tắt thì bấm Gửi laptop train để làm lại.")
        elif phase == "done":
            message = st.get("reason") or "Đạt, đã gửi model mới lên Pi."
        elif phase == "failed":
            message = st.get("reason") or "Train chưa đạt."
        elif phase == "cancelled":
            message = st.get("reason") or "Đã huỷ train."
        else:
            message = "Chưa train lần nào."

        can_request = bool(active) or bool(manifest)
        return {
            "phase": phase,
            "message": message,
            "percent": percent,
            "progress": prog,
            "step": st.get("step"),
            "generation": st.get("generation"),
            "items": st.get("items") or [],
            "item_names": {k: (reg["items"].get(k) or {}).get("name", k) for k in (st.get("items") or [])},
            "per_item": st.get("per_item") or {},
            "started_at": st.get("started_at"),
            "finished_at": st.get("finished_at"),
            "heartbeat": st.get("heartbeat"),
            "request": req or None,
            "queued": waiting and phase in ("running", "lost"),
            "cancel_requested": (cancelled or stop_running) and state in ("running", "lost"),
            "laptop": laptop,
            "active_count": len(active),
            "untrained": untrained,
            "pending_change": pending_change,
            "can_request": can_request and phase not in ("requested",) and not (waiting and phase == "running"),
            "can_cancel": phase in ("requested", "running", "lost") and not cancelled and not stop_running,
        }

    @classmethod
    def request_train(cls, user):
        """Admin bấm "Gửi laptop train": ghi train_request.json, laptop tự nhận ở lần hỏi tới.
        Một lần train học MỌI vật đang dùng, nên đăng ký nhiều vật rồi bấm một lần là đủ."""
        if not cls.enabled():
            return False, "Tính năng đăng ký vật đang tắt."
        view = cls.train_view()
        if not view["active_count"] and not cls.model_manifest():
            return False, "Chưa có vật nào cần train."
        if view["phase"] == "requested":
            return False, "Đã có yêu cầu đang chờ laptop nhận."
        if view["queued"]:
            return False, "Đã có yêu cầu xếp hàng sau lượt đang chạy."
        req = {
            "id": "r" + datetime.now().strftime("%Y%m%d_%H%M%S"),
            "requested_at": cls._now(),
            "requested_by": getattr(user, "username", None),
            "items": sorted(cls.active_items()),
            "cancel_id": None,
        }
        with Repo.lock():
            Repo.save_train_request(cls._ip(), req)
        n = len(req["items"])
        what = f"{n} vật" if n else "bỏ các vật đã xoá khỏi model"
        if view["phase"] == "running":
            return True, f"Đã xếp hàng: laptop train xong lượt đang chạy sẽ train lại ({what})."
        if view["laptop"]["online"]:
            return True, f"Đã gửi yêu cầu train ({what}). Laptop sẽ bắt đầu trong vài giây."
        return True, (f"Đã gửi yêu cầu train ({what}). Laptop đang tắt hoặc chưa chạy chương trình trực: "
                      "bật laptop lên là tự train.")

    @classmethod
    def cancel_train(cls, user):
        with Repo.lock():
            req = cls.train_request()
            if not req or not req.get("id"):
                return False, "Không có yêu cầu train nào."
            if req.get("cancel_id") == req["id"]:
                return False, "Đã yêu cầu huỷ rồi."
            st = Repo.train_status(cls._ip()) or {}
            # huỷ cả lượt đang chạy (có thể là yêu cầu trước, khi yêu cầu này đang xếp hàng sau nó)
            running = st.get("request_id") if st.get("state") == "running" else None
            req.update(cancel_id=req["id"], cancel_running=running, cancelled_at=cls._now(),
                       cancelled_by=getattr(user, "username", None))
            Repo.save_train_request(cls._ip(), req)
        return True, "Đã yêu cầu huỷ. Laptop dừng train ở lần hỏi tới (vài giây); Pi giữ model đang dùng."

    @classmethod
    def check_train_events(cls):
        """Gọi định kỳ (luồng nền của app): tạo cảnh báo khi lượt train xong, không đạt, bị huỷ, mất
        liên lạc với laptop, hoặc laptop kết nối lại. Mỗi sự kiện báo đúng một lần."""
        view = cls.train_view()
        gen, phase = view.get("generation"), view["phase"]
        if not gen or phase not in ("running", "lost", "done", "failed", "cancelled"):
            return None
        mark = f"{gen}:{phase}"
        with Repo.lock():
            reg = cls.registry()
            last = reg.get("train_notified")
            if last == mark:
                return None
            if phase == "running" and last != f"{gen}:lost":
                return None   # đang chạy bình thường: không báo
            reg["train_notified"] = mark
            Repo.save(cls._ip(), reg)
        names = ", ".join(view["item_names"].values()) or "không còn vật nào"
        from app.enums.alert import AlertLevel
        if phase == "done":
            cls._alert("Laptop train xong", f"{view['message']} Vật: {names}.", AlertLevel.INFO)
        elif phase == "failed":
            extra = " ".join(f"{view['item_names'].get(k, k)}: {v}" for k, v in view["per_item"].items())
            cls._alert("Train trên laptop chưa đạt",
                       f"{view['message']} {extra} Pi giữ model cũ, vật mới vẫn được nhận tạm.".strip(),
                       AlertLevel.WARNING)
        elif phase == "cancelled":
            cls._alert("Đã huỷ train", f"Lượt train {gen} đã dừng. Pi giữ model đang dùng.", AlertLevel.INFO)
        elif phase == "lost":
            cls._alert("Mất liên lạc với laptop đang train", view["message"], AlertLevel.WARNING)
        else:
            cls._alert("Laptop kết nối lại", f"Lượt train {gen} chạy tiếp: {view['message']}", AlertLevel.INFO)
        return phase

    @classmethod
    def describe(cls, item, model_classes=None, train=None):
        """Trạng thái hiển thị cho admin: (mã, nhãn, giải thích)."""
        if item.get("status") == "draft":
            return "draft", "Đang chụp ảnh", "Chưa hoàn tất đăng ký."
        if item.get("status") == "deleted":
            return "deleted", "Đã xoá", "Không còn được nhận diện."
        key = item["key"]
        model_classes = cls.model_classes() if model_classes is None else model_classes
        train = cls.train_status() if train is None else train
        if key in model_classes:
            return "official", "Đã nhận chính thức", "Model YOLO trên Pi đã học vật này."
        if train and key in (train.get("items") or []):
            if train.get("state") == "running":
                return "training", "Laptop đang train", "Đang dùng nhận tạm trong lúc chờ."
            if train.get("state") == "lost":
                return "training", "Mất liên lạc với laptop", "Đang dùng nhận tạm trong lúc chờ."
            if train.get("state") == "failed":
                reason = (train.get("per_item") or {}).get(key) or train.get("reason") or ""
                return ("failed", "Train chưa đạt, vẫn dùng tạm",
                        reason + " Có thể chụp bổ sung rồi gửi train lại.")
        return "waiting", "Đang nhận tạm, chờ laptop train", "Bấm \"Gửi laptop train\" ở trang Đăng ký vật."

    @classmethod
    def list_items(cls, include_deleted=False):
        reg = cls.registry()
        classes, train = cls.model_classes(), cls.train_status()
        out = []
        for key, item in reg["items"].items():
            if item.get("status") == "deleted" and not include_deleted:
                continue
            code, label, note = cls.describe(item, classes, train)
            out.append(dict(item, state=code, state_label=label, state_note=note,
                            good_photos=len(cls._good_photos(item))))
        out.sort(key=lambda x: x.get("created_at") or "", reverse=True)
        return out

    @staticmethod
    def _good_photos(item):
        return [p for p in item.get("photos", []) if p.get("ok")]

    # ------------------------------------------------------------------ #
    #  Bản nháp
    # ------------------------------------------------------------------ #

    @staticmethod
    def _plain(text):
        from app.services.shared_stock_service import SharedStockService
        return SharedStockService._plain(text)

    @classmethod
    def start_draft(cls, name, description, user):
        name = re.sub(r"\s+", " ", (name or "").strip())
        if not name:
            return False, "Nhập tên vật.", None
        if len(name) > 80:
            return False, "Tên vật tối đa 80 ký tự.", None
        from app.repositories.shared_stock_repository import SharedStockRepository
        plain = cls._plain(name)
        for row in SharedStockRepository.get_all_catalog():
            if cls._plain(row.item_name) == plain:
                return False, f"Đã có món tên \"{row.item_name}\" trong danh mục. Đặt tên khác.", None
        with Repo.lock():
            reg = cls.registry()
            for it in reg["items"].values():
                if it.get("status") == "draft" and cls._plain(it["name"]) == plain:
                    return False, "Đang có bản nháp cùng tên, mở bản nháp đó để chụp tiếp.", it["key"]
            n = int(reg["next_id"])
            key = f"vat_{n:03d}"
            reg["next_id"] = n + 1
            reg["items"][key] = {
                "key": key, "name": name, "description": (description or "").strip()[:500],
                "status": "draft", "created_at": cls._now(),
                "created_by": getattr(user, "username", None),
                "photos": [], "last_attempt": None, "warnings": [],
                "seen_count": 0, "last_seen": None, "catalog_id": None,
            }
            Repo.save(cls._ip(), reg)
        os.makedirs(Repo.photo_dir(cls._ip(), key), exist_ok=True)
        return True, "Đã tạo bản nháp. Đặt vật vào khay và chụp ảnh đầu tiên.", key

    @classmethod
    def cancel_draft(cls, key):
        with Repo.lock():
            reg = cls.registry()
            item = reg["items"].get(key)
            if not item or item.get("status") != "draft":
                return False, "Không có bản nháp này."
            del reg["items"][key]
            Repo.save(cls._ip(), reg)
        Repo.remove_item_dir(cls._ip(), key)
        return True, f"Đã huỷ đăng ký \"{item['name']}\"."

    @classmethod
    def capture_active(cls):
        """Có admin đang chụp ảnh đăng ký trong 15 phút gần đây (để không báo vật lạ oan)."""
        try:
            limit = time.time() - cls.CAPTURE_ACTIVE_SECONDS
            for it in cls.registry()["items"].values():
                if it.get("status") != "draft":
                    continue
                at = it.get("touched_at") or it.get("created_at")
                if at and datetime.fromisoformat(at).timestamp() >= limit:
                    return True
        except Exception:
            pass
        return False

    # ------------------------------------------------------------------ #
    #  Kiểm và lưu một ảnh (chạy trong thread camera khay)
    # ------------------------------------------------------------------ #

    @classmethod
    def check_photo(cls, model_frame, detections, foreign_detector):
        """Kiểm một ảnh 800×600. Trả dict: ok, reason, warnings, mask (800×600, 0/1), area, bbox,
        base_dup (tên món mẫu YOLO thấy trùng vùng vật)."""
        res = {"ok": False, "reason": None, "warnings": [], "mask": None,
               "area": 0, "bbox": None, "base_dup": None}
        if foreign_detector is None:
            res["reason"] = ("Chưa có ảnh khay trống. Vào Trạng thái hệ thống, lấy hết đồ ra rồi bấm "
                             "\"Chụp nền khay trống\" trước.")
            return res
        found = foreign_detector.find(model_frame, (), min_area=PhotoCheck.PIECE_AREA, return_mask=True)
        if found["status"] != "ok":
            res["reason"] = ("Ảnh khay trống không còn khớp (camera bị dời hoặc đổi đèn). "
                             "Lấy vật ra, chụp lại nền khay trống rồi chụp tiếp.")
            return res
        regions = found["foreign"]
        big = [i for i, r in enumerate(regions) if r["area"] >= PhotoCheck.MIN_AREA]
        if not regions:
            res["reason"] = ("Không thấy vật nào trong khay. Vật có thể cùng màu với khay, trong suốt, "
                             "hoặc cửa chưa đóng kín.")
            return res
        if not big:
            res["reason"] = (f"Vật quá nhỏ ({regions[0]['area']} px, cần ít nhất "
                             f"{PhotoCheck.MIN_AREA:,} px ở ảnh 800×600). Camera khó nhận vật này.".replace(",", "."))
            return res
        if len(big) > 1:
            res["reason"] = (f"Máy thấy {len(big)} vật. Mỗi lần chỉ đặt MỘT vật cần đăng ký, lấy các vật "
                             "khác ra (kể cả 5 món mẫu). Nếu chỉ có một vật thì vật bị tách thành nhiều "
                             "mảnh: vật trong suốt hoặc có phần cùng màu khay.")
            return res
        main = big[0]
        r = regions[main]
        x, y, w, h = r["bbox"]
        H, W = model_frame.shape[:2]
        b = PhotoCheck.BORDER
        if x <= b or y <= b or x + w >= W - b or y + h >= H - b:
            res["reason"] = "Vật chạm mép khung hình. Đặt vật vào trong hơn một chút rồi chụp lại."
            return res
        # mảnh rời nằm sát vật: cắt không trọn
        reach = PhotoCheck.FRAGMENT_REACH
        near = 0
        for i, o in enumerate(regions):
            if i == main:
                continue
            ox, oy, ow, oh = o["bbox"]
            if ox < x + w + reach and ox + ow > x - reach and oy < y + h + reach and oy + oh > y - reach:
                near += o["area"]
        if near > PhotoCheck.FRAGMENT_RATIO * r["area"]:
            res["reason"] = ("Máy cắt không trọn vật (có phần trong suốt hoặc cùng màu khay). Vật kiểu này "
                             "camera khó nhận; thử đặt mặt khác lên trên.")
            return res
        mask = (found["mask"] == main + 1).astype(np.uint8)
        # loá đèn
        vmax = model_frame.max(axis=2)
        glare = float((vmax[mask > 0] >= PhotoCheck.GLARE_LEVEL).mean())
        # loá chỉ cảnh báo, không từ chối: vật bóng loáng vẫn đăng ký được (user chốt 10/12)
        if glare > PhotoCheck.GLARE_WARN:
            res["warnings"].append(f"Bề mặt hơi loá ({glare:.0%})." if glare <= PhotoCheck.GLARE_HEAVY
                                   else f"Bề mặt loá nhiều ({glare:.0%}), camera có thể khó nhận vật này.")
        # trùng 5 món mẫu: YOLO thấy món mẫu nằm trên vùng vật
        for det in detections or ():
            if det.get("name") not in BASE_CLASSES or float(det.get("conf", 0)) < PhotoCheck.BASE_DUP_CONF:
                continue
            cx, cy = (int(round(v)) for v in np.asarray(det["poly"], float).mean(axis=0))
            if 0 <= cy < H and 0 <= cx < W and mask[cy, cx]:
                res["base_dup"] = det["name"]
                break
        res.update(ok=True, mask=mask, area=int(r["area"]), bbox=[int(v) for v in r["bbox"]])
        return res

    @classmethod
    def process_photo(cls, key, full_frame, model_frame, detections, foreign_detector):
        """Gọi từ TrayCameraService (thread camera, đã có app context). Trả bản ghi ảnh."""
        ip = cls._ip()
        check = cls.check_photo(model_frame, detections, foreign_detector)
        attempt = {"at": cls._now(), "ok": check["ok"], "reason": check["reason"],
                   "warnings": list(check["warnings"])}
        names = cls._names()
        if check["ok"]:
            if check["base_dup"]:
                attempt["warnings"].append(
                    f"Camera nhận vật này là \"{names.get(check['base_dup'], check['base_dup'])}\" "
                    "(món mẫu đã có).")
                attempt["dup"] = check["base_dup"]
            sx = full_frame.shape[1] / model_frame.shape[1]
            sy = full_frame.shape[0] / model_frame.shape[0]
            mask_full = cv2.resize(check["mask"] * 255, (full_frame.shape[1], full_frame.shape[0]),
                                   interpolation=cv2.INTER_NEAREST)
            from app.services.item_recognizer import crop_region
            crop, cmask, origin = crop_region(full_frame, mask_full, with_origin=True)
            attempt["origin"] = list(origin)
            # trùng / giống vật đã đăng ký, và độ chi tiết
            rec = cls._get_recognizer()
            if rec is not None:
                try:
                    kp, _ = rec.local(crop)
                    attempt["kp"] = int(len(kp))
                    if len(kp) < PhotoCheck.LOW_TEXTURE_KP:
                        attempt["warnings"].append("Vật ít chi tiết, nhận tạm có thể không xác nhận được.")
                    gallery = {k: v for k, v in cls._gallery_data().items() if k != key}
                    if gallery:
                        res = rec.verify_all(crop, cmask, gallery)
                        best = max(res.items(), key=lambda kv: kv[1][1])
                        attempt["similar"] = [best[0], round(best[1][1], 3)]
                        if best[1][0]:
                            attempt["dup"] = best[0]
                            attempt["warnings"].append(
                                f"Trùng vật đã đăng ký \"{names.get(best[0], best[0])}\".")
                        elif best[1][1] >= PhotoCheck.SIMILAR_COS:
                            attempt["warnings"].append(
                                f"Giống \"{names.get(best[0], best[0])}\" (độ giống {best[1][1]:.2f}).")
                except Exception as exc:
                    print(f"[RegisteredItemService] Lỗi so vật đã đăng ký: {exc!r}")
        with Repo.lock():
            reg = cls.registry()
            item = reg["items"].get(key)
            if item is None or item.get("status") != "draft":
                return dict(attempt, ok=False, reason="Bản nháp không còn (đã huỷ hoặc đã hoàn tất).")
            item["touched_at"] = attempt["at"]
            if check["ok"] and len(cls._good_photos(item)) >= cls.MAX_PHOTOS:
                attempt.update(ok=False, reason=f"Đã đủ {cls.MAX_PHOTOS} ảnh, bấm Hoàn tất.")
            if attempt["ok"]:
                n = max([p["n"] for p in item["photos"]] + [0]) + 1
                pdir = Repo.photo_dir(ip, key)
                os.makedirs(pdir, exist_ok=True)
                stem = f"{n:02d}"
                cv2.imwrite(os.path.join(pdir, f"{stem}_full.jpg"), full_frame,
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
                cv2.imwrite(os.path.join(pdir, f"{stem}_crop.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                cv2.imwrite(os.path.join(pdir, f"{stem}_mask.png"), cmask)
                attempt.update(n=n, stem=stem, area=check["area"], bbox=check["bbox"])
                item["photos"].append(attempt)
                item["last_attempt"] = attempt
            else:
                item["last_attempt"] = attempt
            Repo.save(ip, reg)
        return attempt

    @classmethod
    def delete_photo(cls, key, n):
        with Repo.lock():
            reg = cls.registry()
            item = reg["items"].get(key)
            if not item or item.get("status") != "draft":
                return False, "Chỉ xoá được ảnh khi đang chụp."
            keep = [p for p in item["photos"] if p.get("n") != n]
            if len(keep) == len(item["photos"]):
                return False, "Không có ảnh này."
            item["photos"] = keep
            Repo.save(cls._ip(), reg)
        pdir = Repo.photo_dir(cls._ip(), key)
        for suf in ("_full.jpg", "_crop.jpg", "_mask.png"):
            path = os.path.join(pdir, f"{n:02d}{suf}")
            if os.path.isfile(path):
                os.remove(path)
        return True, "Đã xoá ảnh."

    # ------------------------------------------------------------------ #
    #  Hoàn tất / xoá
    # ------------------------------------------------------------------ #

    @classmethod
    def finish(cls, key, user):
        from app.models import ItemCatalog
        from app.repositories.shared_stock_repository import SharedStockRepository

        item = cls.get(key)
        if not item or item.get("status") != "draft":
            return False, "Không có bản nháp này."
        good = cls._good_photos(item)
        if len(good) < cls.MIN_PHOTOS:
            return False, f"Cần ít nhất {cls.MIN_PHOTOS} ảnh đạt (đang có {len(good)})."
        names = cls._names()
        # trùng món đã có: quá nửa số ảnh cùng bị nhận là một món
        dups = [p.get("dup") for p in good if p.get("dup")]
        if dups:
            top = max(set(dups), key=dups.count)
            if dups.count(top) * 2 > len(good):
                return False, (f"Không đăng ký được: {dups.count(top)}/{len(good)} ảnh bị nhận là "
                               f"\"{names.get(top, top)}\" đã có. Vật y hệt món đã có thì đã được đếm sẵn.")
        warnings = []
        sims = [p["similar"] for p in good if p.get("similar") and p["similar"][1] >= PhotoCheck.SIMILAR_COS]
        if sims:
            top = max({s[0] for s in sims}, key=lambda k: sum(1 for s in sims if s[0] == k))
            if sum(1 for s in sims if s[0] == top) * 2 >= len(good):
                warnings.append(f"Giống \"{names.get(top, top)}\", hai vật có thể bị nhầm với nhau.")
        kps = [p["kp"] for p in good if "kp" in p]
        if kps and sum(1 for k in kps if k < PhotoCheck.LOW_TEXTURE_KP) * 2 > len(kps):
            warnings.append("Vật ít chi tiết: nhận tạm có thể không nhận ra, sẽ nhận được sau khi laptop train.")
        if any("loá" in w for p in good for w in p.get("warnings", [])):
            warnings.append("Một số ảnh bị loá đèn.")

        rec = cls._get_recognizer()
        if rec is None:
            warnings.append("Pi chưa có model nhận tạm (" + (cls._recognizer_error or "không rõ lỗi")
                            + "): vật chỉ được nhận sau khi laptop train.")
        else:
            cls._build_enrollment(rec, key, good)

        catalog = ItemCatalog(item_name=item["name"], category=CATEGORY,
                              description=item.get("description") or None,
                              yolo_class=key, shared_quantity=0)
        SharedStockRepository.add(catalog)
        SharedStockRepository.commit()

        with Repo.lock():
            reg = cls.registry()
            it = reg["items"][key]
            it.update(status="active", finished_at=cls._now(),
                      finished_by=getattr(user, "username", None),
                      catalog_id=catalog.id, warnings=warnings)
            reg["train_requested_at"] = cls._now()
            Repo.save(cls._ip(), reg)
        cls._invalidate_gallery()
        cls._alert("Đăng ký vật mới",
                   f"Admin {getattr(user, 'username', '')} đã đăng ký \"{item['name']}\" ({len(good)} ảnh). "
                   "Đang nhận tạm, chờ laptop train.")
        msg = (f"Đã đăng ký \"{item['name']}\". Tủ nhận tạm vật này ngay. Đăng ký xong các vật cần thêm "
               "thì bấm \"Gửi laptop train\" ở trang Đăng ký vật (một lần train học mọi vật).")
        if len(cls.active_items()) > cls.MANY_ITEMS_WARN:
            msg += f" Lưu ý: đã có hơn {cls.MANY_ITEMS_WARN} vật, càng nhiều vật giống nhau càng dễ nhầm."
        return True, msg

    @classmethod
    def _build_enrollment(cls, rec, key, good):
        """Tạo kho nhận tạm (enroll.npz) của một vật từ các ảnh đạt đã chụp."""
        from app.services.item_recognizer import save_enrollment
        pdir = Repo.photo_dir(cls._ip(), key)
        crops = []
        for p in good:
            crops.append((cv2.imread(os.path.join(pdir, f"{p['stem']}_crop.jpg")),
                          cv2.imread(os.path.join(pdir, f"{p['stem']}_mask.png"), cv2.IMREAD_GRAYSCALE)))
        save_enrollment(os.path.join(Repo.item_dir(cls._ip(), key), "enroll.npz"), rec.enroll(crops))

    @classmethod
    def has_enrollment(cls, key):
        return os.path.isfile(os.path.join(Repo.item_dir(cls._ip(), key), "enroll.npz"))

    @classmethod
    def rebuild_enrollment(cls, key, user):
        """Tạo lại kho nhận tạm từ ảnh đã chụp. Dùng khi vật đăng ký lúc Pi chưa có model nhận tạm
        (hoặc file kho bị mất/hỏng): ảnh vẫn còn nên không phải chụp lại."""
        item = cls.get(key)
        if not item or item.get("status") != "active":
            return False, "Không có vật này."
        rec = cls._get_recognizer()
        if rec is None:
            return False, ("Pi chưa có model nhận tạm (" + (cls._recognizer_error or "không rõ lỗi")
                           + "). Chép đủ file model vào app/static/models/registration/ rồi thử lại.")
        good = [p for p in cls._good_photos(item)
                if os.path.isfile(os.path.join(Repo.photo_dir(cls._ip(), key), f"{p['stem']}_crop.jpg"))]
        if len(good) < cls.MIN_PHOTOS:
            return False, f"Chỉ còn {len(good)} ảnh đạt (cần ít nhất {cls.MIN_PHOTOS}); phải chụp lại vật này."
        try:
            cls._build_enrollment(rec, key, good)
        except Exception as exc:
            return False, f"Không tạo lại được kho nhận tạm: {exc}"
        with Repo.lock():
            reg = cls.registry()
            it = reg["items"][key]
            it["warnings"] = [w for w in it.get("warnings", []) if not w.startswith("Pi chưa có model nhận tạm")]
            Repo.save(cls._ip(), reg)
        cls._invalidate_gallery()
        cls._alert("Tạo lại kho nhận tạm",
                   f"Admin {getattr(user, 'username', '')} đã tạo lại kho nhận tạm của \"{item['name']}\" "
                   f"từ {len(good)} ảnh.")
        return True, f"Đã tạo lại kho nhận tạm của \"{item['name']}\" từ {len(good)} ảnh. Tủ nhận vật này ngay."

    @classmethod
    def delete_item(cls, key, user):
        from app.models import ItemCatalog
        from app.extensions import db

        item = cls.get(key)
        if not item or item.get("status") != "active":
            return False, "Không có vật này."
        stock = 0
        stamp = datetime.now().strftime("%d/%m/%Y %H:%M")
        row = db.session.get(ItemCatalog, item.get("catalog_id")) if item.get("catalog_id") else None
        if row is not None:
            stock = row.shared_quantity or 0
            row.yolo_class = None
            # tên trong danh mục là duy nhất: đổi để sau này đăng ký lại cùng tên được; lịch sử vẫn đọc được
            row.item_name = f"{item['name']} (đã xoá {stamp})"[:100]
            db.session.commit()
        with Repo.lock():
            reg = cls.registry()
            it = reg["items"][key]
            it.update(status="deleted", deleted_at=cls._now(),
                      deleted_by=getattr(user, "username", None), stock_at_delete=stock)
            reg["train_requested_at"] = cls._now()
            Repo.save(cls._ip(), reg)
        # bỏ kho nhận tạm (ảnh giữ lại để đối chiếu lịch sử)
        enroll = os.path.join(Repo.item_dir(cls._ip(), key), "enroll.npz")
        if os.path.isfile(enroll):
            os.remove(enroll)
        cls._invalidate_gallery()
        note = f" Sổ còn ghi {stock} cái trong ngăn chung; nếu vật còn trong tủ, camera sẽ báo vật lạ." if stock else ""
        cls._alert("Xoá vật đăng ký",
                   f"Admin {getattr(user, 'username', '')} đã xoá \"{item['name']}\".{note}")
        return True, f"Đã xoá \"{item['name']}\", tủ ngừng nhận vật này ngay.{note}"

    # ------------------------------------------------------------------ #
    #  Nhận diện khi chụp khay
    # ------------------------------------------------------------------ #

    @classmethod
    def filter_detections(cls, detections):
        """Giữ 5 món mẫu + vật đăng ký đang dùng mà model đã học đạt (có trong current.json);
        bỏ ô trống (slot_*), vật đã xoá và vật train chưa đạt (vật đó do nhận tạm lo)."""
        trusted = set(cls.active_items()) & cls.model_classes()
        return [d for d in detections if d.get("name") in BASE_CLASSES or d.get("name") in trusted]

    @classmethod
    def model_conf(cls):
        """Ngưỡng conf laptop chọn trên S04 cho model đã gửi (None nếu dùng model gốc)."""
        if cls.model_path() is None:
            return None
        try:
            return float(cls.model_manifest().get("conf"))
        except (TypeError, ValueError, AttributeError):
            return None

    @classmethod
    def recognition_ready(cls):
        return bool(cls._gallery_data()) and cls._get_recognizer() is not None

    @classmethod
    def identify(cls, full_frame, model_frame, region_mask):
        """Vùng (mặt nạ 800×600) có phải vật đăng ký nào không: (key, cos, inliers) hoặc None."""
        gallery = cls._gallery_data()
        rec = cls._get_recognizer()
        if not gallery or rec is None:
            return None
        from app.services.item_recognizer import crop_region
        mask_full = cv2.resize(region_mask.astype(np.uint8) * 255, (full_frame.shape[1], full_frame.shape[0]),
                               interpolation=cv2.INTER_NEAREST)
        crop, cmask = crop_region(full_frame, mask_full)
        if crop is None:
            return None
        res = rec.verify_all(crop, cmask, gallery)
        ok = [(k, v[1], v[2]) for k, v in res.items() if v[0]]
        if not ok:
            return None
        return max(ok, key=lambda x: (x[1], x[2]))

    @classmethod
    def score_region(cls, full_frame, region_mask, key):
        """Điểm của vùng (mặt nạ 800×600) so với một vật đăng ký: (đạt, cos, inliers) hoặc None."""
        gallery = cls._gallery_data()
        rec = cls._get_recognizer()
        if not gallery or rec is None or key not in gallery:
            return None
        from app.services.item_recognizer import crop_region
        mask_full = cv2.resize(region_mask.astype(np.uint8) * 255, (full_frame.shape[1], full_frame.shape[0]),
                               interpolation=cv2.INTER_NEAREST)
        crop, cmask = crop_region(full_frame, mask_full)
        if crop is None:
            return None
        ok, cos, inliers = rec.verify_all(crop, cmask, {key: gallery[key]})[key]
        return bool(ok), float(cos), int(inliers)

    @classmethod
    def note_seen(cls, counts):
        """Cộng số lần camera thấy mỗi vật đăng ký (hiện ở trang thông tin vật)."""
        keys = [k for k in counts if k not in BASE_CLASSES]
        if not keys:
            return
        with Repo.lock():
            reg = cls.registry()
            changed = False
            for k in keys:
                it = reg["items"].get(k)
                if it and it.get("status") == "active":
                    it["seen_count"] = int(it.get("seen_count") or 0) + 1
                    it["last_seen"] = cls._now()
                    changed = True
            if changed:
                Repo.save(cls._ip(), reg)

    # ------------------------------------------------------------------ #
    #  Model YOLO do laptop gửi
    # ------------------------------------------------------------------ #

    @classmethod
    def model_path(cls):
        """Đường dẫn model laptop gửi (đã kiểm sha256), hoặc None để dùng model gốc."""
        man = cls.model_manifest()
        if not man or not man.get("path"):
            return None
        root = os.path.normpath(Repo.models_root(cls._ip()))
        path = os.path.normpath(os.path.join(root, man["path"]))
        if not path.startswith(root + os.sep) or not os.path.isfile(path):
            return None
        sig = (path, os.path.getmtime(path))
        if cls._verified.get("sig") != sig:
            h = hashlib.sha256()
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            cls._verified = {"sig": sig, "ok": h.hexdigest() == man.get("sha256")}
        return path if cls._verified["ok"] else None

    _verified = {}

    @classmethod
    def rollback_model(cls, user):
        man = cls.model_manifest()
        if not man:
            return False, "Đang dùng model gốc rồi."
        Repo.save_model_manifest(cls._ip(), None)
        cls._alert("Quay về model gốc",
                   f"Admin {getattr(user, 'username', '')} đã bỏ model {man.get('generation')} do laptop gửi.")
        return True, "Đã quay về model gốc (5 món mẫu). Vật đăng ký vẫn được nhận tạm."

    # ------------------------------------------------------------------ #
    #  Nội bộ
    # ------------------------------------------------------------------ #

    @staticmethod
    def _names():
        try:
            from app.services.shared_stock_service import SharedStockService
            names = SharedStockService.names_by_class()
        except Exception:
            names = {}
        return names

    @staticmethod
    def _alert(title, message, level=None):
        try:
            from app.enums.alert import AlertLevel
            from app.services.alert_service import AlertService
            AlertService.create_alert(title, message, level or AlertLevel.INFO)
        except Exception as exc:
            print(f"[RegisteredItemService] Không tạo được cảnh báo: {exc!r}")

    @classmethod
    def _get_recognizer(cls):
        with cls._rec_lock:
            if cls._recognizer is not None:
                return cls._recognizer
            # nạp hỏng (file có nhưng lỗi) thì không thử lại mỗi lần gọi; thiếu file thì thử lại,
            # để chép model vào sau khi service đã chạy là dùng được ngay, không phải khởi động lại
            if cls._recognizer_load_failed and cls.recognizer_factory is None:
                return None
            try:
                if cls.recognizer_factory is not None:
                    cls._recognizer = cls.recognizer_factory()
                else:
                    from app.services.item_recognizer import ItemRecognizer, model_dir, models_available
                    if not models_available():
                        cls._recognizer_error = f"thiếu file model trong {model_dir()}"
                        return None
                    cls._recognizer = ItemRecognizer()
                cls._recognizer_error = None
                cls._recognizer_load_failed = False
            except Exception as exc:
                cls._recognizer_error = str(exc)
                cls._recognizer_load_failed = True
                print(f"[RegisteredItemService] Không nạp được bộ nhận tạm: {exc!r}")
                return None
            return cls._recognizer

    _recognizer_load_failed = False

    @classmethod
    def recognizer_status(cls):
        from app.services.item_recognizer import model_dir, models_available
        return {"loaded": cls._recognizer is not None,
                "models_available": cls.recognizer_factory is not None or models_available(),
                "model_dir": str(model_dir()), "error": cls._recognizer_error}

    @classmethod
    def _invalidate_gallery(cls):
        with cls._rec_lock:
            cls._gallery = None
            cls._gallery_sig = None

    @classmethod
    def _gallery_data(cls):
        """Kho nhận tạm của các vật đang dùng, nạp lại khi danh sách đổi."""
        from app.services.item_recognizer import load_enrollment
        ip = cls._ip()
        active = cls.active_items()
        files = {}
        for k in active:
            p = os.path.join(Repo.item_dir(ip, k), "enroll.npz")
            if os.path.isfile(p):
                files[k] = (p, os.path.getmtime(p))
        sig = tuple(sorted((k, m) for k, (_p, m) in files.items()))
        with cls._rec_lock:
            if cls._gallery is not None and cls._gallery_sig == sig:
                return cls._gallery
            gallery = {}
            for k, (p, _m) in files.items():
                try:
                    gallery[k] = load_enrollment(p)
                except Exception as exc:
                    print(f"[RegisteredItemService] Hỏng kho nhận tạm {k}: {exc!r}")
            cls._gallery, cls._gallery_sig = gallery, sig
            return gallery
