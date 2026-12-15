"""Tồn kho ngăn dùng chung (ngăn 1).

Số lượng do con người khai: sau khi đóng cửa, người dùng nhập ở kiosk mình đã
lấy ra hay bỏ vào bao nhiêu món mỗi loại. Camera khay chỉ nhận diện LOẠI đồ
đang có trong ngăn, dùng để đối chiếu, không dùng để đếm.
"""

import unicodedata

from app.models import ItemCatalog, SharedTransaction
from app.repositories.shared_stock_repository import SharedStockRepository


class SharedStockService:

    # (tên lớp YOLO, tên hiển thị). Thứ tự khớp training/objects/classes.py.
    DEFAULT_ITEMS = [
        ("but_bi", "Bút bi"),
        ("so_tay", "Sổ tay"),
        ("bang_keo", "Băng keo"),
        ("kep_giay", "Kẹp giấy"),
        ("hop_ghim", "Hộp ghim"),
    ]
    CATEGORY = "Văn phòng phẩm"

    # Một lần khai không quá ngần này món mỗi loại (chặn gõ nhầm)
    MAX_PER_DECLARE = 20
    MAX_QUANTITY = 999

    # ------------------------------------------------------------------ #
    #  Danh mục
    # ------------------------------------------------------------------ #

    @staticmethod
    def _plain(text):
        """Bỏ dấu, viết thường: "Bút bi" và "But bi" coi là một."""
        text = unicodedata.normalize("NFD", text or "")
        text = text.replace("đ", "d").replace("Đ", "D")
        return "".join(
            c for c in text if unicodedata.category(c) != "Mn").strip().lower()

    @staticmethod
    def ensure_default_items():
        """Tạo 5 món mặc định nếu chưa có (dùng cho seed). Trả số món đã thêm/sửa."""
        rows = SharedStockRepository.get_all_catalog()
        by_class = {r.yolo_class: r for r in rows if r.yolo_class}
        by_name = {SharedStockService._plain(r.item_name): r for r in rows}
        changed = 0
        for yolo_class, name in SharedStockService.DEFAULT_ITEMS:
            if yolo_class in by_class:
                continue
            existing = by_name.get(SharedStockService._plain(name))
            if existing is not None:
                existing.item_name = name
                existing.yolo_class = yolo_class
            else:
                SharedStockRepository.add(ItemCatalog(
                    item_name=name,
                    category=SharedStockService.CATEGORY,
                    yolo_class=yolo_class,
                    shared_quantity=0,
                ))
            changed += 1
        if changed:
            SharedStockRepository.commit()
        return changed

    @staticmethod
    def _visible(rows):
        """Vật đăng ký (yolo_class "vat_...") chỉ hiện khi tính năng đăng ký vật đang bật."""
        if not any((r.yolo_class or "").startswith("vat_") for r in rows):
            return rows
        from app.services.registered_item_service import RegisteredItemService
        if RegisteredItemService.enabled():
            return rows
        return [r for r in rows if not (r.yolo_class or "").startswith("vat_")]

    @staticmethod
    def items():
        return SharedStockService._visible(SharedStockRepository.get_items())

    @staticmethod
    def names_by_class():
        """{"but_bi": "Bút bi", ...} để hiện kết quả YOLO bằng tiếng Việt."""
        names = dict(SharedStockService.DEFAULT_ITEMS)
        for item in SharedStockRepository.get_items():
            names[item.yolo_class] = item.item_name
        return names

    # ------------------------------------------------------------------ #
    #  Khai báo ở kiosk
    # ------------------------------------------------------------------ #

    @staticmethod
    def already_declared(session_id):
        if not session_id:
            return False
        return SharedStockRepository.count_for_session(session_id) > 0

    @staticmethod
    def declare(user, session_id, deltas):
        """Ghi một lần khai lấy ra / bỏ vào.

        deltas: {catalog_id: số nguyên}, dương = bỏ vào, âm = lấy ra.
        Trả (ok, thông báo, danh sách SharedTransaction đã ghi).
        """
        if session_id and SharedStockService.already_declared(session_id):
            return False, "Lượt mở tủ này đã được khai báo rồi.", []

        allowed = {item.id: item for item in SharedStockService.items()}
        limit = SharedStockService.MAX_PER_DECLARE
        written = []

        try:
            for catalog_id, raw in (deltas or {}).items():
                try:
                    delta = int(raw)
                except (TypeError, ValueError):
                    continue
                item = allowed.get(catalog_id)
                if item is None or delta == 0:
                    continue
                delta = max(-limit, min(limit, delta))

                before = item.shared_quantity or 0
                after = before + delta
                note = None
                if after < 0:
                    # Khai lấy nhiều hơn số đang ghi nhận: sổ sách đã lệch từ
                    # trước. Vẫn ghi đúng điều người dùng khai, tồn về 0.
                    note = (f"Khai lấy {-delta} nhưng tồn kho chỉ ghi nhận "
                            f"{before}")
                    after = 0
                after = min(after, SharedStockService.MAX_QUANTITY)

                item.shared_quantity = after
                tx = SharedTransaction(
                    catalog_id=item.id,
                    user_id=user.id if user is not None else None,
                    user_name=user.full_name if user is not None else None,
                    session_id=session_id,
                    delta=delta,
                    balance_after=after,
                    kind=SharedTransaction.KIND_DECLARE,
                    note=note,
                )
                SharedStockRepository.add(tx)
                written.append(tx)
            SharedStockRepository.commit()
        except Exception as e:
            SharedStockRepository.rollback()
            print(f"[SharedStockService] Lỗi ghi khai báo: {e!r}")
            return False, "Không lưu được khai báo. Vui lòng báo quản trị viên.", []

        if not written:
            return True, "Đã ghi nhận: không lấy và không bỏ vào món nào.", []
        return True, "Đã ghi nhận. Cảm ơn bạn.", written

    @staticmethod
    def describe(transactions):
        """["lấy 2 Bút bi", "bỏ vào 1 Sổ tay"] cho màn kết quả."""
        parts = []
        for tx in transactions:
            name = tx.catalog.item_name if tx.catalog else "món"
            if tx.delta < 0:
                parts.append(f"lấy {-tx.delta} {name}")
            else:
                parts.append(f"bỏ vào {tx.delta} {name}")
        return parts

    # ------------------------------------------------------------------ #
    #  Admin
    # ------------------------------------------------------------------ #

    @staticmethod
    def adjust(admin, catalog_id, quantity, note=None):
        """Admin đặt lại số lượng tồn (kiểm kê). Trả (ok, thông báo)."""
        item = SharedStockRepository.get_item(catalog_id)
        if item is None or not item.yolo_class:
            return False, "Không tìm thấy món trong danh mục ngăn dùng chung."
        try:
            quantity = int(quantity)
        except (TypeError, ValueError):
            return False, "Số lượng không hợp lệ."
        if not 0 <= quantity <= SharedStockService.MAX_QUANTITY:
            return False, (f"Số lượng phải từ 0 đến "
                           f"{SharedStockService.MAX_QUANTITY}.")

        before = item.shared_quantity or 0
        if quantity == before:
            return True, f"{item.item_name} vẫn là {before}, không đổi."
        try:
            item.shared_quantity = quantity
            SharedStockRepository.add(SharedTransaction(
                catalog_id=item.id,
                user_id=admin.id if admin is not None else None,
                user_name=admin.full_name if admin is not None else None,
                delta=quantity - before,
                balance_after=quantity,
                kind=SharedTransaction.KIND_ADJUST,
                note=(note or "Admin chỉnh tồn kho")[:255],
            ))
            SharedStockRepository.commit()
        except Exception as e:
            SharedStockRepository.rollback()
            print(f"[SharedStockService] Lỗi chỉnh tồn kho: {e!r}")
            return False, "Không lưu được thay đổi."
        return True, f"Đã đặt {item.item_name} = {quantity} (trước đó {before})."

    @staticmethod
    def adjust_many(admin, quantities, note=None):
        """Admin kiểm kê nhiều món một lần. `quantities`: {catalog_id: số mới}.

        Kiểm hết trước rồi mới ghi, một lần commit: có một dòng sai thì không lưu
        dòng nào (tránh nửa bảng đã đổi, nửa chưa). Món không đổi thì bỏ qua.
        Trả (ok, thông báo).
        """
        if not quantities:
            return False, "Không có món nào để lưu."
        changes = []
        for catalog_id, raw in quantities.items():
            item = SharedStockRepository.get_item(catalog_id)
            if item is None or not item.yolo_class:
                return False, "Không tìm thấy món trong danh mục ngăn dùng chung."
            try:
                quantity = int(str(raw).strip())
            except (TypeError, ValueError):
                return False, f"Số lượng của {item.item_name} không hợp lệ."
            if not 0 <= quantity <= SharedStockService.MAX_QUANTITY:
                return False, (f"Số lượng của {item.item_name} phải từ 0 đến "
                               f"{SharedStockService.MAX_QUANTITY}.")
            before = item.shared_quantity or 0
            if quantity != before:
                changes.append((item, before, quantity))
        if not changes:
            return True, "Số lượng không đổi, không có gì để lưu."
        try:
            for item, before, quantity in changes:
                item.shared_quantity = quantity
                SharedStockRepository.add(SharedTransaction(
                    catalog_id=item.id,
                    user_id=admin.id if admin is not None else None,
                    user_name=admin.full_name if admin is not None else None,
                    delta=quantity - before,
                    balance_after=quantity,
                    kind=SharedTransaction.KIND_ADJUST,
                    note=(note or "Admin chỉnh tồn kho")[:255],
                ))
            SharedStockRepository.commit()
        except Exception as e:
            SharedStockRepository.rollback()
            print(f"[SharedStockService] Lỗi chỉnh tồn kho: {e!r}")
            return False, "Không lưu được thay đổi."
        parts = [f"{item.item_name} {before} → {quantity}" for item, before, quantity in changes]
        return True, f"Đã cập nhật {len(changes)} món: " + ", ".join(parts) + "."

    @staticmethod
    def history(limit=100):
        return SharedStockRepository.get_recent_transactions(limit)

    @staticmethod
    def compare_with_scan(scan):
        """Đối chiếu tồn kho (người khai) với loại đồ camera thấy.

        Trả list dict {item, stock, seen, issue}. issue là None nếu khớp,
        "missing" nếu sổ ghi còn mà camera không thấy, "extra" nếu camera
        thấy mà sổ ghi đã hết. Chỉ so có/không, không so số lượng.
        Trả None nếu lần chụp này YOLO chưa chạy.
        """
        if scan is None or scan.status != "counted":
            return None
        seen = scan.detected_counts()
        rows = []
        for item in SharedStockRepository.get_items():
            count = int(seen.get(item.yolo_class, 0) or 0)
            stock = item.shared_quantity or 0
            issue = None
            if stock > 0 and count == 0:
                issue = "missing"
            elif stock == 0 and count > 0:
                issue = "extra"
            rows.append({"item": item, "stock": stock, "seen": count,
                         "issue": issue})
        return rows
