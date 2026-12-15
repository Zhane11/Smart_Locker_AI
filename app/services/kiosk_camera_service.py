"""Cho trang kiosk dùng Pi Camera của backend thay vì webcam của trình duyệt.

Chromium trên Pi không mở được camera CSI qua getUserMedia, nên khi trang
kiosk chạy ngay trên màn hình của Pi, ảnh phải lấy từ CameraService (camera
đang được RecognitionWorker mở sẵn):
  - xem trước: MJPEG stream từ khung hình mới nhất
  - nhận diện: chạy AIService.recognize() trên khung hình mới nhất
  - đăng ký: lưu khung hình mới nhất làm ảnh khuôn mặt

Chỉ cho phép khi request đến từ chính Pi (localhost). Từ máy khác trong LAN
thì không xem được camera, và trang tự quay về dùng webcam của máy đó.
"""

import time

import cv2


class KioskCameraService:

    LOCAL_ADDRS = ("127.0.0.1", "::1")

    # Ảnh xem trước thu nhỏ còn chiều ngang này cho nhẹ (camera ra 1280×720).
    PREVIEW_WIDTH = 640
    PREVIEW_JPEG_QUALITY = 70
    PREVIEW_FPS = 10
    # Một kết nối stream tự đóng sau khoảng này, phòng khi trình duyệt treo
    # mà không đóng kết nối. Trang kiosk nào cũng quay về trang chủ sớm hơn.
    STREAM_MAX_SECONDS = 15 * 60

    @staticmethod
    def is_local(remote_addr):
        return (remote_addr or "") in KioskCameraService.LOCAL_ADDRS

    @staticmethod
    def worker_running():
        from app import get_recognition_worker
        worker = get_recognition_worker()
        return worker is not None and worker.is_running

    @staticmethod
    def available(remote_addr):
        """Trang kiosk có nên dùng camera backend không."""
        return (KioskCameraService.is_local(remote_addr)
                and KioskCameraService.worker_running())

    @staticmethod
    def current_frame():
        """Khung hình RGB mới nhất, hoặc None nếu camera chưa có ảnh."""
        from app.services.camera_service import CameraService
        return CameraService().get_frame()

    @staticmethod
    def mjpeg_stream():
        """Generator cho Response multipart/x-mixed-replace."""
        delay = 1.0 / KioskCameraService.PREVIEW_FPS
        deadline = time.time() + KioskCameraService.STREAM_MAX_SECONDS
        while time.time() < deadline:
            frame = KioskCameraService.current_frame()
            if frame is None:
                time.sleep(0.2)
                continue
            h, w = frame.shape[:2]
            if w > KioskCameraService.PREVIEW_WIDTH:
                new_h = int(h * KioskCameraService.PREVIEW_WIDTH / w)
                frame = cv2.resize(frame, (KioskCameraService.PREVIEW_WIDTH, new_h),
                                   interpolation=cv2.INTER_AREA)
            bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            ok, buf = cv2.imencode(
                ".jpg", bgr,
                [cv2.IMWRITE_JPEG_QUALITY, KioskCameraService.PREVIEW_JPEG_QUALITY])
            if ok:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                       + buf.tobytes() + b"\r\n")
            time.sleep(delay)
