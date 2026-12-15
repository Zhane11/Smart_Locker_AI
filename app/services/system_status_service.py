"""Gom trạng thái các phần của hệ thống cho trang quản trị."""

from app.models.base import now_vn


class SystemStatusService:

    @staticmethod
    def snapshot():
        from app import get_recognition_worker, get_tray_camera_service
        from app.services.alert_service import AlertService
        from app.services.door_monitor_service import DoorMonitorService
        from app.services.esp32_service import ESP32Service
        from app.services.shared_stock_service import SharedStockService
        from app.services.tray_scan_service import TrayScanService

        esp32 = ESP32Service().status()
        monitor = DoorMonitorService()

        worker = get_recognition_worker()
        # is_running của RecognitionWorker là property, không gọi như hàm.
        face_camera = {
            "running": bool(worker is not None and worker.is_running),
        }

        tray_service = get_tray_camera_service()
        if tray_service is not None:
            tray = tray_service.status()
        else:
            tray = {"running": False, "busy": False, "port": None,
                    "model_available": False, "model_path": None,
                    "model_error": None, "conf": None}

        latest = TrayScanService.latest()
        compare = SharedStockService.compare_with_scan(latest)
        mismatches = []
        if compare:
            for row in compare:
                if row["issue"] == "missing":
                    mismatches.append(
                        f"{row['item'].item_name}: còn {row['stock']} theo ghi nhận "
                        f"nhưng camera không thấy")
                elif row["issue"] == "extra":
                    mismatches.append(
                        f"{row['item'].item_name}: đã hết theo ghi nhận nhưng camera vẫn thấy")

        return {
            "time": now_vn().strftime("%d/%m/%Y %H:%M:%S"),
            "esp32": esp32,
            "door_monitor_running": monitor.running,
            "doors": monitor.snapshot() if monitor.running else {
                n: {"door_open": is_open, "phase": None, "authorized": None,
                    "user_name": None, "method": None, "open_seconds": 0,
                    "overdue": False}
                for n, is_open in esp32["doors"].items()},
            # Phiên đang mở: ngăn cá nhân song song, ngăn chung lần lượt
            "sessions": monitor.active_sessions() if monitor.running else [],
            "shared_turn": monitor.shared_turn_info() if monitor.running else None,
            "face_camera": face_camera,
            "tray": tray,
            "latest_scan": TrayScanService.summary(latest),
            "scan_mismatches": mismatches,
            "stock": [{"name": item.item_name, "quantity": item.shared_quantity or 0}
                      for item in SharedStockService.items()],
            "unread_alerts": AlertService.get_unread_count(),
        }
