"""Entry point cho chạy thật trên Pi (systemd gọi file này).

Khác `run.py` ở chỗ KHÔNG bật debug:
  - run.py bật FLASK_DEBUG=1, Werkzeug tạo 2 process (reloader cha + con).
    Camera và ESP32 chỉ chạy ở process con, reload code là mở lại camera.
    Hợp cho dev trên PC, không hợp cho kiosk chạy cả ngày.
  - serve.py chạy đúng 1 process, không reloader, không debugger. Camera
    worker và ESP32Service khởi động đúng 1 lần.

Chạy tay để thử:  python serve.py
Đổi cổng/host:    PORT=5000 HOST=0.0.0.0 python serve.py
"""

import os

from dotenv import load_dotenv

load_dotenv()

# create_app() đọc biến này để quyết định có start worker hay không.
# Đặt "0" để chắc chắn worker chạy ngay trong process duy nhất này.
os.environ["FLASK_DEBUG"] = "0"

from app import create_app  # noqa: E402

app = create_app()

if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "5000"))
    print(f"[serve] Smart Locker AI chạy tại http://{host}:{port} (không debug)")
    # threaded=True: MJPEG stream của kiosk giữ 1 luồng suốt lúc mở trang,
    # nên cần nhiều luồng để các request khác không bị chờ.
    app.run(host=host, port=port, debug=False, threaded=True,
            use_reloader=False)
