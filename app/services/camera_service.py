import atexit
import os
import platform
import threading
import time

# Tắt OpenCV WARN logs (can't grab frame spam trên Windows)
# Phải đặt TRƯỚC import cv2
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

import cv2  # noqa: E402


class CameraService:
    """
    Abstraction layer cho camera.
    - PC/Windows: dùng opencv (webcam)
    - Raspberry Pi: dùng picamera2
    Chạy trên thread riêng, cung cấp frame mới nhất qua get_frame().
    """

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        """Singleton — chỉ có 1 instance camera trong toàn app."""
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True

        self._is_pi = self._detect_pi()
        self._camera = None
        self._current_frame = None
        self._frame_lock = threading.Lock()
        self._running = False
        self._thread = None

    @staticmethod
    def _detect_pi():
        """Phát hiện đang chạy trên Raspberry Pi hay không."""
        if platform.system() != "Linux":
            return False
        try:
            with open("/proc/device-tree/model", "r") as f:
                return "raspberry pi" in f.read().lower()
        except FileNotFoundError:
            return False

    def start(self):
        """Khởi động camera và bắt đầu capture liên tục."""
        if self._running:
            return

        if self._is_pi:
            self._start_picamera()
        else:
            self._start_opencv()

        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

        # Đảm bảo camera được giải phóng khi process thoát
        # (quan trọng cho Flask debug reloader)
        atexit.register(self._atexit_cleanup)

        print(f"[CameraService] Đã khởi động ({'picamera2' if self._is_pi else 'opencv'})")

    def _atexit_cleanup(self):
        """Cleanup khi process thoát — gọi bởi atexit."""
        try:
            self.stop()
        except Exception:
            pass

    def _start_opencv(self):
        """Mở webcam bằng opencv, tự retry nếu camera đang busy."""
        for attempt in range(5):
            self._camera = cv2.VideoCapture(0)
            if self._camera.isOpened():
                break
            self._camera.release()
            if attempt < 4:
                print(f"[CameraService] Camera đang busy, thử lại ({attempt + 1}/5)...")
                time.sleep(1.5)

        if not self._camera.isOpened():
            raise RuntimeError("Không mở được webcam")

        # Đặt độ phân giải 640x480 cho nhẹ
        self._camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self._camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    def _start_picamera(self):
        """Mở Pi Camera bằng picamera2.

        **Kích thước PHẢI giữ tỉ lệ 16:9.** Cảm biến IMX708 của Pi Camera v3 là
        16:9 (4608×2592, mode hay được chọn là 1536×864). Yêu cầu khung 4:3 như
        640×480 thì libcamera không co được, nó **cắt bỏ hai bên** rồi mới scale:
        giữ 1152/1536 = 75% chiều ngang, tức zoom 1,33 lần và mất 25% góc nhìn.
        Đó chính là lý do ảnh trông bị zoom (phát hiện 22/9/2026).

        Chọn 1280×720 thay vì 640×360 vì cùng giữ trọn góc nhìn nhưng khuôn mặt
        có gấp đôi số điểm ảnh theo mỗi chiều. Crop 112×112 đưa vào MiniFASNet
        nhờ vậy nét hơn, mà độ nét đang là chỗ model nhạy cảm nhất. RetinaFace
        đằng nào cũng resize về 640×640 nên chi phí thêm không đáng kể.

        Đổi bằng env `PICAM_SIZE`, ví dụ `PICAM_SIZE=640x360` nếu muốn nhẹ hơn.
        """
        from picamera2 import Picamera2

        size = (1280, 720)
        raw = os.environ.get("PICAM_SIZE")
        if raw:
            try:
                w, h = (int(v) for v in raw.lower().split("x"))
                size = (w, h)
            except ValueError:
                print(f"[CameraService] PICAM_SIZE='{raw}' không hợp lệ, "
                      f"dùng mặc định {size[0]}x{size[1]}")

        ratio = size[0] / size[1]
        if abs(ratio - 16 / 9) > 0.02:
            print(f"[CameraService] CẢNH BÁO: {size[0]}x{size[1]} tỉ lệ "
                  f"{ratio:.2f}, không phải 16:9. Ảnh sẽ bị cắt hai bên và "
                  f"trông như zoom vào.")

        self._camera = Picamera2()
        sensor_size = self._pick_full_fov_mode(size)

        kwargs = {"main": {"size": size, "format": "RGB888"}}
        if sensor_size:
            kwargs["raw"] = {"size": sensor_size}
        config = self._camera.create_preview_configuration(**kwargs)
        self._camera.configure(config)
        self._camera.start()
        focus_txt = self._setup_focus_and_exposure()
        mode_txt = (f"{sensor_size[0]}x{sensor_size[1]}" if sensor_size
                    else "tự chọn")
        print(f"[CameraService] Pi Camera {size[0]}x{size[1]} "
              f"(tỉ lệ {ratio:.2f}), mode cảm biến {mode_txt}, {focus_txt}")

    def _setup_focus_and_exposure(self):
        """Bật lấy nét tự động liên tục và giới hạn thời gian phơi sáng.

        Pi Camera v3 (IMX708) có motor lấy nét, nhưng picamera2 mặc định để
        AfMode = Manual: thấu kính đứng yên ở một vị trí, mặt người ở 40-80 cm
        trước kiosk thường nằm ngoài vùng nét nên ảnh mờ. Continuous cho camera
        tự lấy nét lại khi người đứng gần hay xa.

        Cấu hình preview mặc định cho phép mỗi khung phơi sáng tới ~83 ms; phòng
        tối thì camera kéo dài phơi sáng và mặt người cử động là nhoè. Giới hạn
        khung ở 1/30 s (camera bù bằng gain), đổi bằng env PICAM_MAX_EXPOSURE_US.
        Tắt lấy nét tự động: PICAM_AF=manual (thêm PICAM_LENS=<diop> nếu muốn).
        """
        try:
            available = self._camera.camera_controls
        except Exception:
            available = {}
        controls = {}
        parts = []

        max_us = 33333
        raw = os.environ.get("PICAM_MAX_EXPOSURE_US")
        if raw:
            try:
                max_us = max(1000, int(raw))
            except ValueError:
                print(f"[CameraService] PICAM_MAX_EXPOSURE_US='{raw}' không hợp lệ")
        if "FrameDurationLimits" in available:
            controls["FrameDurationLimits"] = (min(33333, max_us), max_us)
            parts.append(f"khung tối đa {max_us / 1000:.0f} ms")

        if "AfMode" in available:
            try:
                from libcamera import controls as lc
                if os.environ.get("PICAM_AF", "").lower() == "manual":
                    controls["AfMode"] = lc.AfModeEnum.Manual
                    lens = os.environ.get("PICAM_LENS")
                    if lens:
                        controls["LensPosition"] = float(lens)
                    parts.append(f"lấy nét tay {lens or 'mặc định'}")
                else:
                    controls["AfMode"] = lc.AfModeEnum.Continuous
                    if "AfSpeed" in available:
                        controls["AfSpeed"] = lc.AfSpeedEnum.Fast
                    parts.append("lấy nét tự động liên tục")
            except Exception as e:
                parts.append(f"không bật được lấy nét ({e})")
        else:
            parts.append("camera không có lấy nét tự động")

        if controls:
            try:
                self._camera.set_controls(controls)
            except Exception as e:
                parts.append(f"lỗi set_controls ({e})")
        return ", ".join(parts)

    def _pick_full_fov_mode(self, size):
        """Chọn mode cảm biến giữ TRỌN góc nhìn, không để libcamera tự chọn.

        Để libcamera tự chọn thì với ảnh 1280×720 nó lấy mode 1536×864 của
        IMX708 (mode gần nhất lớn hơn). Nhưng mode đó chỉ đọc vùng giữa
        3072×1728 của cảm biến 4608×2592, tức **zoom 1,5 lần**, người đứng xa
        vẫn thấy như đứng gần (phát hiện 29/9/2026). Mode 2304×1296 đọc hết
        cảm biến rồi gộp điểm ảnh 2×2 nên giữ trọn góc nhìn.

        Cách chọn: trong các mode có vùng đọc lớn nhất (crop_limits), lấy mode
        nhỏ nhất mà vẫn không nhỏ hơn ảnh đầu ra. Ép tay bằng env
        PICAM_SENSOR=2304x1296. Trả None nếu không đọc được danh sách mode.
        """
        raw = os.environ.get("PICAM_SENSOR")
        if raw:
            try:
                w, h = (int(v) for v in raw.lower().split("x"))
                return (w, h)
            except ValueError:
                print(f"[CameraService] PICAM_SENSOR='{raw}' không hợp lệ, bỏ qua")

        try:
            modes = self._camera.sensor_modes
            widest = max(m["crop_limits"][2] for m in modes)
            full = [m for m in modes if m["crop_limits"][2] >= widest]
            big_enough = [m for m in full
                          if m["size"][0] >= size[0] and m["size"][1] >= size[1]]
            pick = min(big_enough or full, key=lambda m: m["size"][0])
            return tuple(pick["size"])
        except Exception as e:
            print(f"[CameraService] Không đọc được mode cảm biến ({e}), "
                  f"để libcamera tự chọn")
            return None

    def _capture_loop(self):
        """Vòng lặp capture liên tục, ~10 FPS.
        Tự mở lại camera 1 lần nếu mất kết nối (Flask debug reload)."""
        consecutive_fails = 0
        retried = False

        while self._running:
            frame = self._read_frame()
            if frame is not None:
                with self._frame_lock:
                    self._current_frame = frame
                consecutive_fails = 0
                retried = False
            else:
                consecutive_fails += 1
                if consecutive_fails == 1:
                    print("[CameraService] Không đọc được frame từ camera")

                # Sau ~3 giây fail → thử mở lại camera 1 lần
                if consecutive_fails >= 30 and not retried and not self._is_pi:
                    retried = True
                    print("[CameraService] Thử mở lại camera...")
                    try:
                        self._camera.release()
                        time.sleep(2)
                        self._start_opencv()
                        consecutive_fails = 0
                        print("[CameraService] Đã mở lại camera thành công")
                    except Exception as e:
                        print(f"[CameraService] Không thể mở lại: {e}")

                # Sau retry mà vẫn fail → dừng hẳn
                if consecutive_fails >= 80:
                    print("[CameraService] Camera không phản hồi, dừng capture.")
                    self._running = False
                    with self._frame_lock:
                        self._current_frame = None
                    break

            time.sleep(0.1)  # ~10 FPS

    def _read_frame(self):
        """Đọc 1 frame từ camera. Luôn trả RGB."""
        if self._is_pi:
            frame = self._camera.capture_array()
            # picamera2 trên Pi 5 (PiSP) có thể trả BGR dù config RGB888
            # Chuyển BGR → RGB để thống nhất pipeline
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        else:
            ret, frame = self._camera.read()
            if ret:
                # opencv trả BGR, chuyển sang RGB cho AI pipeline
                return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return None

    def get_frame(self):
        """Lấy frame mới nhất (RGB numpy array). Thread-safe."""
        with self._frame_lock:
            return self._current_frame.copy() if self._current_frame is not None else None

    def capture_image(self):
        """Chụp 1 ảnh tại thời điểm gọi (dùng cho đăng ký khuôn mặt)."""
        return self.get_frame()

    def stop(self):
        """Dừng camera."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
            self._thread = None

        if self._is_pi and self._camera:
            try:
                self._camera.stop()
            except Exception:
                pass
        elif self._camera:
            try:
                self._camera.release()
            except Exception:
                pass

        self._camera = None
        self._current_frame = None
        print("[CameraService] Đã dừng camera")

    @property
    def is_running(self):
        return self._running
